"""End-to-end Milestone 5 integration test exercising both MVP shards across the full CLI lifecycle."""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from kshard.cli import app
from kshard.container import validate_shard

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_full_two_shard_mvp_lifecycle_end_to_end(tmp_path: Path) -> None:
    """Build both `systems.rust-async` and `systems.linux-ebpf`, pack, compile LoRA, and run 4-mode eval."""
    cfg_data = yaml.safe_load((REPO_ROOT / "configs" / "mvp_local_8gb.yaml").read_text("utf-8"))
    cfg_data["extraction"]["max_depth"] = 1
    cfg_data["extraction"]["max_nodes_per_model"] = 30
    cfg_data["eval_generation"]["target_probes"] = 12
    cfg_path = tmp_path / "mvp_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    runner = CliRunner()
    shard_archives: list[Path] = []

    for seed_filename, shard_id in (
        ("rust_async.yaml", "systems.rust-async"),
        ("linux_ebpf.yaml", "systems.linux-ebpf"),
    ):
        seed_src = yaml.safe_load(
            (REPO_ROOT / "configs" / "seeds" / seed_filename).read_text("utf-8")
        )
        seed_src["seeds"] = seed_src["seeds"][:4]
        seed_file = tmp_path / seed_filename
        seed_file.write_text(yaml.safe_dump(seed_src), encoding="utf-8")

        raw_dir = tmp_path / f"raw_{shard_id}"
        shard_dir = tmp_path / f"{shard_id}.kshard"
        archive_path = tmp_path / f"{shard_id}.kshard.tar.zst"

        assert (
            runner.invoke(
                app,
                [
                    "extract",
                    "--config",
                    str(cfg_path),
                    "--seeds",
                    str(seed_file),
                    "--out",
                    str(raw_dir),
                    "--mock",
                ],
            ).exit_code
            == 0
        )
        assert (
            runner.invoke(
                app,
                [
                    "build",
                    "--raw",
                    str(raw_dir),
                    "--shard-id",
                    shard_id,
                    "--out",
                    str(shard_dir),
                    "--config",
                    str(cfg_path),
                    "--mock",
                ],
            ).exit_code
            == 0
        )
        assert runner.invoke(app, ["validate", "--no-orphans", str(shard_dir)]).exit_code == 0
        assert (
            runner.invoke(app, ["pack", str(shard_dir), "--out", str(archive_path)]).exit_code == 0
        )
        validate_shard(archive_path, require_no_orphans=True)
        shard_archives.append(archive_path)

    # Compile stacked multi-shard LoRA corpus directly from `.kshard.tar.zst` archives!
    stacked_dir = tmp_path / "adapters" / "stacked_lora"
    res_lora = runner.invoke(
        app,
        [
            "compile-lora",
            "--shards",
            str(shard_archives[0]),
            "--shards",
            str(shard_archives[1]),
            "--base-model",
            "Qwen/Qwen2.5-3B-Instruct",
            "--out",
            str(stacked_dir),
            "--config",
            str(cfg_path),
            "--dry-run",
        ],
    )
    assert res_lora.exit_code == 0, res_lora.output

    # Run 4-mode evaluation benchmark directly over packed `.kshard.tar.zst` bundles
    report_md = tmp_path / "reports" / "mvp_eval.md"
    res_eval = runner.invoke(
        app,
        [
            "eval",
            "--shards",
            str(shard_archives[0]),
            "--shards",
            str(shard_archives[1]),
            "--config",
            str(cfg_path),
            "--out",
            str(report_md),
            "--sanity-limit",
            "10",
            "--mock",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    md = report_md.read_text("utf-8")
    assert "`systems.rust-async`" in md
    assert "`systems.linux-ebpf`" in md
