"""Milestone 5 unit tests for the 30-problem sanity suite, fail-closed judge, and 4-mode report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from kshard.cli import app
from kshard.config import load_pipeline_config
from kshard.eval.report import render_eval_markdown, write_eval_reports
from kshard.eval.runner import (
    BaselineChatResponder,
    EvalMode,
    GraphRAGModeResponder,
    judge_probe_response,
    load_bundled_coding_sanity_suite,
    run_evaluation_suite,
    score_required_concepts_recall,
)
from kshard.llm_client import HashingEmbeddingClient, MockLLMClient
from kshard.pickup.graphrag import GraphRAGIndex
from tests.unit.test_container import _build_ten_node_fixture

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_coding_sanity_suite_and_fail_closed_self_grading_guard(tmp_path: Path) -> None:
    problems = load_bundled_coding_sanity_suite()
    assert len(problems) == 30
    langs = {p.language for p in problems}
    assert langs == {"python", "rust"}

    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    bundle = _build_ten_node_fixture(shard_dir)
    probe = bundle.eval_probes[0]

    assert score_required_concepts_recall(
        "The eBPF verifier rejects unbounded loop constructs.", probe.required_concepts
    ) == pytest.approx(1.0)

    # Self-grading must raise ValueError
    with pytest.raises(ValueError, match="Self-grading prohibited"):
        judge_probe_response(
            judge_client=MockLLMClient(),
            judge_model="qwen2.5:3b-instruct",
            target_model="qwen2.5:3b-instruct",
            probe=probe,
            candidate_answer="Answer",
        )

    # Valid distinct judge returns rubric score 2
    score = judge_probe_response(
        judge_client=MockLLMClient(),
        judge_model="qwen2.5-coder:14b",
        target_model="qwen2.5:3b-instruct",
        probe=probe,
        candidate_answer=probe.reference_answer,
    )
    assert score == 2

    # Malformed judge score fails closed to None
    class _BrokenJudge(MockLLMClient):
        def generate_json(self, **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            return {"score": 99}

    assert (
        judge_probe_response(
            judge_client=_BrokenJudge(),
            judge_model="qwen2.5-coder:14b",
            target_model="qwen2.5:3b-instruct",
            probe=probe,
            candidate_answer="Answer",
        )
        is None
    )


def test_four_mode_eval_runner_and_cli_report(tmp_path: Path) -> None:
    shard_1 = tmp_path / "systems.linux-ebpf.kshard"
    shard_2 = tmp_path / "systems.rust-async.kshard"
    b1 = _build_ten_node_fixture(shard_1)
    _build_ten_node_fixture(shard_2)

    cfg = load_pipeline_config(REPO_ROOT / "configs" / "mvp_local_8gb.yaml")

    # Also exercise non-mock BaselineChatResponder & GraphRAGModeResponder with MockLLMClient
    embedder = HashingEmbeddingClient()
    chat = MockLLMClient()
    idx = GraphRAGIndex([b1], embedder=embedder)
    base_resp = BaselineChatResponder(chat, "qwen2.5:3b-instruct")
    rag_resp = GraphRAGModeResponder({"systems.linux-ebpf": idx}, idx, chat, "qwen2.5:3b-instruct")
    assert "Baseline response" in base_resp.answer(shard_id="systems.linux-ebpf", question="Q?")
    assert "Grounded in shard context:" in rag_resp.answer(
        shard_id="systems.linux-ebpf", question="What does XDP bypass?"
    )

    non_mock_report = run_evaluation_suite(
        [shard_1],
        config=cfg,
        chat_client=chat,
        embedder=embedder,
        modes=[EvalMode.BASELINE, EvalMode.GRAPHRAG],
        sanity_limit=4,
        mock=False,
    )
    assert len(non_mock_report.mode_summaries) == 2

    # Full 4-mode CLI evaluation producing Markdown & JSON benchmark tables
    out_md = tmp_path / "reports" / "mvp_eval.md"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            "--shards",
            str(shard_1),
            "--shards",
            str(shard_2),
            "--config",
            str(REPO_ROOT / "configs" / "mvp_local_8gb.yaml"),
            "--out",
            str(out_md),
            "--mock",
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_md.is_file()
    out_json = out_md.with_suffix(".json")
    assert out_json.is_file()

    md_text = out_md.read_text("utf-8")
    assert "Baseline" in md_text
    assert "Mode A: Zero-Training 2-Hop GraphRAG" in md_text
    assert "Mode B: Single-Shard LoRA" in md_text
    assert "Mode B: Stacked Multi-Shard LoRA" in md_text
    assert "PASS" in md_text

    parsed_report = json.loads(out_json.read_text("utf-8"))
    summaries = {row["mode"]: row for row in parsed_report["mode_summaries"]}
    assert summaries["graphrag"]["overall_retention"] > summaries["baseline"]["overall_retention"]
    assert (
        summaries["lora_stacked"]["overall_retention"] > summaries["baseline"]["overall_retention"]
    )

    rendered = render_eval_markdown(non_mock_report)
    md2, js2 = write_eval_reports(non_mock_report, tmp_path / "r2.md")
    assert md2.is_file() and js2.is_file() and "Retention & Sanity Summary" in rendered
