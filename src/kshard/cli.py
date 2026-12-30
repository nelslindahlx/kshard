"""Typer CLI entrypoint for kshard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from kshard import __version__
from kshard.compose import (
    ShardComposeMode,
    compose_shards,
    diff_shards,
    render_shard_diff_markdown,
)
from kshard.config import LoRAConfig, PipelineConfig, load_pipeline_config, load_seed_pack
from kshard.container import (
    ShardValidationError,
    inspect_shard,
    pack_shard,
    unpack_shard,
    validate_shard,
)
from kshard.eval.hf_local import HFEngineResponder, SubprocessHFEngine
from kshard.eval.lora_responder import LivePEFTAdapterResponder
from kshard.eval.report import write_eval_reports
from kshard.eval.runner import EvalMode, ModeResponder, run_evaluation_suite
from kshard.extract.builder import build_shard_from_raw
from kshard.extract.prober import run_seeded_bfs_extraction
from kshard.interop import (
    KRShardFormatError,
    export_kr_json,
    export_kr_sharded,
    kr_layer_to_kshard,
    kshard_to_kr_layer,
    load_kr_layer_auto,
)
from kshard.llm_client import (
    ChatClient,
    EmbeddingClient,
    HashingEmbeddingClient,
    HFSubprocessEmbeddingClient,
    MockLLMClient,
    OllamaEmbeddingClient,
    OpenAICompatClient,
)
from kshard.mcp import KShardMCPServer
from kshard.pickup.graphrag import GraphRAGIndex
from kshard.pickup.lora_peft import compile_lora_from_shards, merge_peft_adapters_on_disk

app = typer.Typer(
    name="kshard",
    help=(
        "Portable Knowledge Graph Shard (.kshard) CLI — extract, build, validate, "
        "pack, and pick up knowledge shards."
    ),
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"kshard {__version__}")
        raise typer.Exit()


def _close_client_safely(client: object) -> None:
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        close_fn()


def _make_embedder(
    cfg: PipelineConfig | None,
    *,
    mock: bool,
    hf_local: bool = False,
    python_bin: Path | None = None,
) -> EmbeddingClient:
    if mock or cfg is None:
        return HashingEmbeddingClient()
    provider = cfg.embeddings.provider.strip().lower()
    if provider in {"huggingface", "hf"}:
        return HFSubprocessEmbeddingClient(
            cfg.embeddings.hf_fallback_model_id,
            python_bin=python_bin,
        )
    if provider == "hashing" or hf_local:
        return HashingEmbeddingClient()
    return OllamaEmbeddingClient(
        cfg.embeddings.ollama_model_id,
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        timeout_seconds=cfg.llm.timeout_seconds,
        allow_remote=cfg.llm.allow_remote,
    )


def _make_clients(
    cfg: PipelineConfig | None,
    *,
    mock: bool,
    hf_local: bool = False,
    python_bin: Path | None = None,
) -> tuple[ChatClient, EmbeddingClient]:
    embedder = _make_embedder(cfg, mock=mock, hf_local=hf_local, python_bin=python_bin)
    if mock or cfg is None or hf_local:
        return MockLLMClient(), embedder
    chat: ChatClient = OpenAICompatClient(
        cfg.llm.base_url,
        api_key=cfg.llm.api_key,
        timeout_seconds=cfg.llm.timeout_seconds,
        allow_remote=cfg.llm.allow_remote,
    )
    return chat, embedder


@app.callback()
def root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show kshard version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """kshard root CLI callback."""


@app.command()
def extract(
    config: Annotated[Path, typer.Option("--config", help="Path to pipeline YAML config.")],
    seeds: Annotated[Path, typer.Option("--seeds", help="Path to shard seed YAML.")],
    out: Annotated[Path, typer.Option("--out", help="Output directory for raw extractions.")],
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Use deterministic offline MockLLMClient."),
    ] = False,
) -> None:
    """Extract raw knowledge triples from configured source models via seeded BFS."""
    try:
        pipeline_cfg = load_pipeline_config(config)
        seed_pack = load_seed_pack(seeds)
        chat_client, _ = _make_clients(pipeline_cfg, mock=mock)
        meta = run_seeded_bfs_extraction(pipeline_cfg, seed_pack, out, client=chat_client)
    except (ValueError, OSError) as exc:
        err_console.print(f"[red]EXTRACT FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]EXTRACTED[/green] {meta['shard_id']} -> {out} (models={len(meta['sources'])})"
    )


@app.command()
def build(
    raw: Annotated[Path, typer.Option("--raw", help="Directory with raw extraction JSONLs.")],
    shard_id: Annotated[str, typer.Option("--shard-id", help="Canonical shard identifier.")],
    out: Annotated[Path, typer.Option("--out", help="Output .kshard directory path.")],
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional pipeline YAML config."),
    ] = None,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Use deterministic offline HashingEmbeddingClient & MockLLM."),
    ] = False,
) -> None:
    """Canonicalize, compute cross-model consensus, generate eval probes, and assemble a .kshard."""
    chat_client: object = None
    embedder: object = None
    try:
        pipeline_cfg = load_pipeline_config(config) if config is not None else None
        chat_client, embedder = _make_clients(pipeline_cfg, mock=mock or pipeline_cfg is None)
        bundle = build_shard_from_raw(
            raw,
            shard_id=shard_id,
            out_dir=out,
            embedder=embedder,
            config=pipeline_cfg,
            chat_client=chat_client,
        )
    except (ShardValidationError, ValueError, RuntimeError, OSError) as exc:
        err_console.print(f"[red]BUILD FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        _close_client_safely(chat_client)
        _close_client_safely(embedder)

    st = bundle.manifest.stats
    console.print(
        f"[green]BUILT[/green] {bundle.manifest.shard_id} -> {out} "
        f"({st.nodes} nodes, {st.edges} edges, {st.eval_probes} eval probes)"
    )


@app.command()
def validate(
    shard: Annotated[
        Path,
        typer.Argument(help="Path to a .kshard directory or .kshard.tar.zst archive."),
    ],
    no_orphans: Annotated[
        bool,
        typer.Option("--no-orphans", help="Fail if any node has degree 0."),
    ] = False,
) -> None:
    """Validate schemas, ontology constraints, referential integrity, and SHA-256 checksums."""
    try:
        bundle = validate_shard(shard, require_no_orphans=no_orphans)
    except (ShardValidationError, ValueError, OSError) as exc:
        err_console.print(f"[red]INVALID:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    stats = bundle.manifest.stats
    console.print(
        f"[green]VALID[/green] {bundle.manifest.shard_id} v{bundle.manifest.version} "
        f"({stats.nodes} nodes, {stats.edges} edges, {stats.eval_probes} eval probes; "
        f"ontology={bundle.manifest.ontology})"
    )


@app.command()
def pack(
    shard: Annotated[Path, typer.Argument(help="Path to an uncompressed .kshard directory.")],
    out: Annotated[Path, typer.Option("--out", help="Output .kshard.tar.zst archive path.")],
    level: Annotated[int, typer.Option("--level", min=1, max=19, help="Zstd level.")] = 3,
) -> None:
    """Pack a validated .kshard directory into a Zstandard-compressed tarball."""
    try:
        archive = pack_shard(shard, out, compression_level=level)
    except (ShardValidationError, ValueError, OSError) as exc:
        err_console.print(f"[red]PACK FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    size_kb = archive.stat().st_size / 1024.0
    console.print(f"[green]PACKED[/green] {archive} ({size_kb:.1f} KiB)")


@app.command()
def unpack(
    archive: Annotated[Path, typer.Argument(help="Path to a .kshard.tar.zst archive.")],
    out: Annotated[Path, typer.Option("--out", help="Destination .kshard directory path.")],
) -> None:
    """Unpack and verify a .kshard.tar.zst archive."""
    try:
        bundle = unpack_shard(archive, out)
    except (ShardValidationError, ValueError, OSError) as exc:
        err_console.print(f"[red]UNPACK FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]UNPACKED[/green] {bundle.manifest.shard_id} -> {out} "
        f"({bundle.manifest.stats.nodes} nodes, {bundle.manifest.stats.edges} edges)"
    )


@app.command()
def inspect(
    shard: Annotated[
        Path,
        typer.Argument(help="Path to a .kshard directory or .kshard.tar.zst archive."),
    ],
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON inspection summary."),
    ] = False,
) -> None:
    """Display manifest metadata, node/edge type distributions, and eval probe stats."""
    try:
        summary = inspect_shard(shard)
    except (ShardValidationError, ValueError, OSError) as exc:
        err_console.print(f"[red]INSPECT FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        console.print_json(json.dumps(summary))
        return

    meta_table = Table(title=f"kshard Inspect: {summary['shard_id']} (v{summary['version']})")
    meta_table.add_column("Field", style="cyan", no_wrap=True)
    meta_table.add_column("Value", style="white")
    meta_table.add_row("Title", str(summary["title"]))
    meta_table.add_row("Domain / Ontology", f"{summary['domain']} / {summary['ontology']}")
    meta_table.add_row("Spec / License", f"{summary['spec_version']} / {summary['license']}")
    meta_table.add_row("Created At", str(summary["created_at"]))
    stats = summary["stats"]
    meta_table.add_row(
        "Counts",
        f"{stats['nodes']} nodes | {stats['edges']} edges | {stats['eval_probes']} eval probes",
    )
    health = summary["graph_health"]
    meta_table.add_row(
        "Graph Health",
        f"orphans={health['orphan_node_count']}, mean_deg={health['mean_degree']}, "
        f"mean_conf={health['mean_confidence']}, min_consensus={health['min_consensus_count']}",
    )
    meta_table.add_row(
        "Node Types",
        ", ".join(f"{k}:{v}" for k, v in summary["node_types"].items()) or "none",
    )
    meta_table.add_row(
        "Relations",
        ", ".join(f"{k}:{v}" for k, v in summary["relation_types"].items()) or "none",
    )
    meta_table.add_row(
        "Eval Probes",
        ", ".join(f"{k}:{v}" for k, v in summary["probe_types"].items()) or "none",
    )
    console.print(meta_table)


@app.command()
def query(
    shard: Annotated[Path, typer.Option("--shard", help="Path to a .kshard bundle.")],
    model: Annotated[str, typer.Option("--model", help="Target model identifier.")],
    prompt: Annotated[str, typer.Option("--prompt", help="User query prompt.")],
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional pipeline YAML config."),
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", min=1, help="Seed nodes to retrieve.")] = 5,
    hops: Annotated[int, typer.Option("--hops", min=1, max=4, help="Graph traversal hops.")] = 2,
    max_context_tokens: Annotated[
        int, typer.Option("--max-context-tokens", min=64, help="Shard context token cap.")
    ] = 1500,
    show_context: Annotated[
        bool, typer.Option("--show-context", help="Print retrieved subgraph block.")
    ] = False,
    mock: Annotated[
        bool, typer.Option("--mock", help="Use deterministic offline MockLLMClient & embedder.")
    ] = False,
) -> None:
    """Answer a prompt using Mode A zero-training 2-hop GraphRAG pickup."""
    chat_client: object = None
    embedder: object = None
    try:
        pipeline_cfg = load_pipeline_config(config) if config is not None else None
        chat_client, embedder = _make_clients(pipeline_cfg, mock=mock)
        index = GraphRAGIndex.from_paths([shard], embedder=embedder)
        result = index.query(
            prompt,
            chat_client=chat_client,
            model_id=model,
            top_k=top_k,
            hops=hops,
            max_context_tokens=max_context_tokens,
        )
    except (ShardValidationError, ValueError, RuntimeError, OSError) as exc:
        err_console.print(f"[red]QUERY FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        _close_client_safely(chat_client)
        _close_client_safely(embedder)

    if show_context:
        console.print(result.subgraph.context_block)
        console.print("")
    console.print(result.answer)


@app.command("compile-lora")
def compile_lora(
    shards: Annotated[list[Path], typer.Option("--shards", help="One or more .kshard paths.")],
    base_model: Annotated[str, typer.Option("--base-model", help="Base target model identifier.")],
    out: Annotated[Path, typer.Option("--out", help="Output LoRA adapter directory.")],
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional pipeline YAML config."),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option("--backend", help="Override LoRA backend (auto | mlx | peft)."),
    ] = None,
    epochs: Annotated[
        int | None,
        typer.Option("--epochs", min=1, help="Override training epochs."),
    ] = None,
    max_train_samples: Annotated[
        int | None,
        typer.Option(
            "--max-train-samples",
            min=1,
            help="Optional cap on training rows for fast smoke runs.",
        ),
    ] = None,
    python_bin: Annotated[
        Path | None,
        typer.Option(
            "--python-bin",
            help="Optional GPU virtualenv Python binary for PEFT execution.",
        ),
    ] = None,
    load_in_4bit: Annotated[
        bool,
        typer.Option("--load-in-4bit", help="Enable 4-bit NF4 QLoRA for 8 GB VRAM GPUs."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Compile SFT corpus and training specs without GPU execution."
        ),
    ] = False,
) -> None:
    """Verbalize shard subgraphs and compile a Mode B LoRA adapter (MLX or PEFT)."""
    try:
        pipeline_cfg = load_pipeline_config(config) if config is not None else None
        lora_cfg = (
            pipeline_cfg.lora.model_copy(deep=True) if pipeline_cfg is not None else LoRAConfig()
        )
        if backend is not None:
            lora_cfg.backend = backend
        if epochs is not None:
            lora_cfg.epochs = epochs
        if max_train_samples is not None:
            lora_cfg.max_train_samples = max_train_samples
        if load_in_4bit:
            lora_cfg.load_in_4bit = True

        manifest = compile_lora_from_shards(
            shards,
            base_model=base_model,
            out_dir=out,
            lora_config=lora_cfg,
            dry_run=dry_run,
            python_bin=python_bin,
        )
    except (ShardValidationError, ValueError, RuntimeError, OSError) as exc:
        err_console.print(f"[red]COMPILE-LORA FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    mode_tag = "DRY-RUN COMPILED" if dry_run else "TRAINED"
    console.print(
        f"[green]{mode_tag}[/green] backend={manifest['backend']} shards={manifest['shard_ids']} "
        f"train={manifest['train_examples']} valid={manifest['valid_examples']} -> {out}"
    )


@app.command("merge-lora")
def merge_lora(
    adapters: Annotated[
        list[Path],
        typer.Option("--adapters", help="Two or more trained PEFT adapter directories."),
    ],
    out: Annotated[Path, typer.Option("--out", help="Output merged PEFT adapter directory.")],
    method: Annotated[
        str,
        typer.Option("--method", help="Adapter merge method (ties | linear)."),
    ] = "ties",
    density: Annotated[
        float,
        typer.Option("--density", min=0.05, max=1.0, help="TIES top-k magnitude density."),
    ] = 0.5,
    weights: Annotated[
        list[float] | None,
        typer.Option("--weight", help="Optional per-adapter scalar weights."),
    ] = None,
) -> None:
    """Merge 2+ trained PEFT `.safetensors` LoRA adapters on disk via TIES or linear weighting."""
    cleaned_method = method.strip().lower()
    if cleaned_method not in {"ties", "linear"}:
        err_console.print(f"[red]MERGE-LORA FAILED:[/red] Unsupported method {method!r}")
        raise typer.Exit(code=1)

    try:
        typed_method = "ties" if cleaned_method == "ties" else "linear"
        manifest = merge_peft_adapters_on_disk(
            adapters,
            out,
            method=typed_method,  # type: ignore[arg-type]
            density=density,
            weights=weights,
        )
    except (ValueError, OSError) as exc:
        err_console.print(f"[red]MERGE-LORA FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]MERGED-LORA[/green] method={manifest['method']} "
        f"sources={manifest['source_count']} tensors={manifest['tensor_count']} -> {out}"
    )


@app.command("eval")
def run_eval(
    shards: Annotated[list[Path], typer.Option("--shards", help="One or more .kshard paths.")],
    config: Annotated[Path, typer.Option("--config", help="Path to pipeline YAML config.")],
    out: Annotated[Path, typer.Option("--out", help="Output Markdown report path.")],
    modes: Annotated[
        str,
        typer.Option(
            "--modes",
            help="Comma-separated modes (baseline,graphrag,lora_single,lora_stacked).",
        ),
    ] = "baseline,graphrag,lora_single,lora_stacked",
    single_adapters: Annotated[
        list[Path] | None,
        typer.Option(
            "--single-adapter",
            help="Optional single-shard PEFT adapter dirs (ordered by --shards).",
        ),
    ] = None,
    stacked_adapter: Annotated[
        Path | None,
        typer.Option("--stacked-adapter", help="Optional multi-shard stacked PEFT adapter dir."),
    ] = None,
    hf_local: Annotated[
        bool,
        typer.Option(
            "--hf-local",
            help="Run all modes against a single persistent local HF 4-bit base + PEFT worker.",
        ),
    ] = False,
    no_judge: Annotated[
        bool,
        typer.Option("--no-judge", help="Disable optional LLM rubric judge (concept recall only)."),
    ] = False,
    python_bin: Annotated[
        Path | None,
        typer.Option("--python-bin", help="Optional GPU virtualenv Python binary for --hf-local."),
    ] = None,
    max_probes: Annotated[
        int | None,
        typer.Option("--max-probes", min=1, help="Optional cap on probes evaluated per shard."),
    ] = None,
    sanity_limit: Annotated[
        int | None,
        typer.Option("--sanity-limit", min=1, help="Optional cap on coding sanity problems."),
    ] = None,
    mock: Annotated[
        bool,
        typer.Option("--mock", help="Run deterministic offline 4-mode evaluation benchmark."),
    ] = False,
) -> None:
    """Evaluate baseline, GraphRAG, single-shard LoRA, and stacked LoRA retention & sanity."""
    hf_engine: SubprocessHFEngine | None = None
    chat_client: object = None
    embedder: object = None
    try:
        pipeline_cfg = load_pipeline_config(config)
        parsed_modes = [EvalMode(tok.strip()) for tok in modes.split(",") if tok.strip()]
        chat_client, embedder = _make_clients(
            pipeline_cfg,
            mock=mock,
            hf_local=hf_local,
            python_bin=python_bin,
        )

        custom_responders: dict[EvalMode, ModeResponder] = {}
        target_override: str | None = None

        if not mock and hf_local:
            loaded_bundles = [validate_shard(p) for p in shards]
            named_adapters: dict[str, Path] = {}
            single_name_by_shard: dict[str, str | None] = {}
            if single_adapters:
                for idx, b in enumerate(loaded_bundles):
                    ad_name = f"single_{idx}"
                    named_adapters[ad_name] = single_adapters[min(idx, len(single_adapters) - 1)]
                    single_name_by_shard[b.manifest.shard_id] = ad_name
            if stacked_adapter is not None:
                named_adapters["stacked"] = stacked_adapter

            hf_engine = SubprocessHFEngine(
                pipeline_cfg.target_model.hf_model_id,
                adapters=named_adapters,
                load_in_4bit=pipeline_cfg.lora.load_in_4bit,
                python_bin=python_bin,
            )
            rag_by_shard = {
                b.manifest.shard_id: GraphRAGIndex([b], embedder=embedder) for b in loaded_bundles
            }
            custom_responders[EvalMode.BASELINE] = HFEngineResponder(
                hf_engine, default_adapter=None
            )
            custom_responders[EvalMode.GRAPHRAG] = HFEngineResponder(
                hf_engine,
                default_adapter=None,
                graphrag_by_shard=rag_by_shard,
                top_k=pipeline_cfg.graphrag.top_k,
                hops=pipeline_cfg.graphrag.hops,
                max_context_tokens=pipeline_cfg.graphrag.max_context_tokens,
            )
            if single_adapters:
                custom_responders[EvalMode.LORA_SINGLE] = HFEngineResponder(
                    hf_engine,
                    adapter_by_shard=single_name_by_shard,
                    default_adapter="single_0",
                )
            if stacked_adapter is not None:
                custom_responders[EvalMode.LORA_STACKED] = HFEngineResponder(
                    hf_engine,
                    default_adapter="stacked",
                )
            target_override = pipeline_cfg.target_model.hf_model_id
        else:
            if not mock and single_adapters:
                loaded_bundles = [validate_shard(p) for p in shards]
                mapping = {
                    b.manifest.shard_id: single_adapters[min(i, len(single_adapters) - 1)]
                    for i, b in enumerate(loaded_bundles)
                }
                custom_responders[EvalMode.LORA_SINGLE] = LivePEFTAdapterResponder(
                    pipeline_cfg.target_model.hf_model_id,
                    mapping,
                    single_adapters[0],
                    load_in_4bit=pipeline_cfg.lora.load_in_4bit,
                )
            if not mock and stacked_adapter is not None:
                custom_responders[EvalMode.LORA_STACKED] = LivePEFTAdapterResponder(
                    pipeline_cfg.target_model.hf_model_id,
                    {},
                    stacked_adapter,
                    load_in_4bit=pipeline_cfg.lora.load_in_4bit,
                )

        report = run_evaluation_suite(
            shards,
            config=pipeline_cfg,
            chat_client=chat_client,
            embedder=embedder,
            modes=parsed_modes,
            custom_responders=custom_responders or None,
            max_probes_per_shard=max_probes,
            sanity_limit=sanity_limit,
            disable_judge=no_judge or (hf_local and not mock),
            target_model_override=target_override,
            mock=mock,
        )
        md_path, json_path = write_eval_reports(report, out)
    except (ShardValidationError, ValueError, RuntimeError, OSError) as exc:
        err_console.print(f"[red]EVAL FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        if hf_engine is not None:
            hf_engine.close()
        _close_client_safely(chat_client)
        _close_client_safely(embedder)

    console.print(
        f"[green]EVALUATED[/green] modes={len(report.mode_summaries)} "
        f"shards={report.shard_ids} -> {md_path} (+ {json_path.name})"
    )


@app.command("export-kr")
def export_kr(
    shard: Annotated[
        Path,
        typer.Argument(help="Path to a .kshard directory or .kshard.tar.zst archive."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output KR v1.6.1 JSON file or sharded directory path."),
    ],
    sharded: Annotated[
        bool,
        typer.Option("--sharded", help="Export as zero-padded JSONL shards + manifest.json."),
    ] = False,
    shard_size: Annotated[
        int,
        typer.Option("--shard-size", min=1, help="Records per JSONL shard when --sharded is set."),
    ] = 100,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite existing sharded output directory."),
    ] = False,
) -> None:
    """Export a .kshard bundle into a KnowledgeReduce v1.6.1 / BeliefAudit layer."""
    try:
        bundle = validate_shard(shard)
        kr_layer = kshard_to_kr_layer(bundle)
        if sharded:
            dest = export_kr_sharded(kr_layer, out, shard_size=shard_size, overwrite=overwrite)
        else:
            dest = export_kr_json(kr_layer, out)
    except (ShardValidationError, KRShardFormatError, ValueError, OSError) as exc:
        err_console.print(f"[red]EXPORT-KR FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    fmt = "sharded JSONL" if sharded else "JSON"
    console.print(
        f"[green]EXPORTED-KR[/green] ({fmt}) {kr_layer.layer.layer_id} -> {dest} "
        f"(entities={len(kr_layer.entities)}, relations={len(kr_layer.relations)}, "
        f"claims={len(kr_layer.claims)})"
    )


@app.command("import-kr")
def import_kr(
    source: Annotated[
        Path,
        typer.Argument(help="Path to a KR v1.6.1 / BeliefAudit JSON file or sharded directory."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output .kshard directory path."),
    ],
    shard_id: Annotated[
        str | None,
        typer.Option("--shard-id", help="Optional override shard_id."),
    ] = None,
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Optional override domain label."),
    ] = None,
    include_flagged: Annotated[
        bool,
        typer.Option(
            "--include-flagged",
            help="Include needs_review=True claims/relations (excluded by default).",
        ),
    ] = False,
    target_probes: Annotated[
        int,
        typer.Option("--target-probes", min=1, help="Bundled eval probes to generate."),
    ] = 30,
) -> None:
    """Import a KnowledgeReduce v1.6.1 or BeliefAudit shard into a validated .kshard bundle."""
    try:
        kr_layer = load_kr_layer_auto(source)
        bundle = kr_layer_to_kshard(
            kr_layer,
            out,
            shard_id=shard_id,
            domain=domain,
            include_flagged=include_flagged,
            target_eval_probes=target_probes,
        )
    except (ShardValidationError, KRShardFormatError, ValueError, OSError) as exc:
        err_console.print(f"[red]IMPORT-KR FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    st = bundle.manifest.stats
    console.print(
        f"[green]IMPORTED-KR[/green] {bundle.manifest.shard_id} -> {out} "
        f"({st.nodes} nodes, {st.edges} edges, {st.eval_probes} eval probes)"
    )


@app.command("diff")
def diff_cmd(
    left: Annotated[
        Path,
        typer.Argument(help="Baseline .kshard directory or .kshard.tar.zst archive."),
    ],
    right: Annotated[
        Path,
        typer.Argument(help="Comparison .kshard directory or .kshard.tar.zst archive."),
    ],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional output file path (.md or .json)."),
    ] = None,
    min_confidence_delta: Annotated[
        float,
        typer.Option("--min-confidence-delta", min=0.0, max=1.0, help="Confidence shift floor."),
    ] = 0.05,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON diff report."),
    ] = False,
) -> None:
    """Compare two .kshard bundles and report node, edge, confidence, and predicate deltas."""
    try:
        report = diff_shards(left, right, min_confidence_delta=min_confidence_delta)
        rendered_md = render_shard_diff_markdown(report)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            if as_json or out.suffix.lower() == ".json":
                out.write_text(
                    json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
                    encoding="utf-8",
                )
            else:
                out.write_text(rendered_md, encoding="utf-8")
    except (ShardValidationError, ValueError, OSError) as exc:
        err_console.print(f"[red]DIFF FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if as_json:
        console.print_json(json.dumps(report.model_dump(mode="json")))
    else:
        console.print(rendered_md)


@app.command("compose")
def compose_cmd(
    shards: Annotated[
        list[Path],
        typer.Option("--shards", help="Two or more .kshard directories or archives."),
    ],
    shard_id: Annotated[
        str,
        typer.Option("--shard-id", help="Canonical shard_id for composed bundle."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output .kshard directory path."),
    ],
    mode: Annotated[
        ShardComposeMode,
        typer.Option("--mode", help="Set composition mode (union | intersection | difference)."),
    ] = ShardComposeMode.UNION,
    title: Annotated[
        str | None,
        typer.Option("--title", help="Optional override title."),
    ] = None,
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Optional override domain."),
    ] = None,
    target_probes: Annotated[
        int,
        typer.Option("--target-probes", min=1, help="Bundled eval probes to generate."),
    ] = 50,
) -> None:
    """Compose 2+ .kshard bundles via union, intersection, or difference into a validated shard."""
    try:
        bundle = compose_shards(
            shards,
            out,
            shard_id=shard_id,
            title=title,
            domain=domain,
            mode=mode,
            target_eval_probes=target_probes,
        )
    except (ShardValidationError, ValueError, OSError) as exc:
        err_console.print(f"[red]COMPOSE FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    st = bundle.manifest.stats
    console.print(
        f"[green]COMPOSED[/green] ({mode.value}) {bundle.manifest.shard_id} -> {out} "
        f"({st.nodes} nodes, {st.edges} edges, {st.eval_probes} eval probes)"
    )


@app.command("mcp")
def run_mcp(
    workspace_root: Annotated[
        Path,
        typer.Option(
            "--workspace-root",
            help="Base directory sandboxing all MCP file & shard operations.",
        ),
    ] = Path("."),
) -> None:
    """Start the zero-dependency workspace-sandboxed JSON-RPC 2.0 stdio MCP server."""
    server = KShardMCPServer(workspace_root=workspace_root)
    server.serve_stdio()


def main() -> None:
    """CLI script entrypoint."""
    app()


if __name__ == "__main__":
    main()
