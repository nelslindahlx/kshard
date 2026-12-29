"""Typer CLI entrypoint for kshard."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from kshard import __version__

app = typer.Typer(
    name="kshard",
    help=(
        "Portable Knowledge Graph Shard (.kshard) CLI — extract, build, validate, "
        "pack, and pick up knowledge shards."
    ),
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"kshard {__version__}")
        raise typer.Exit()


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
) -> None:
    """Extract raw knowledge triples from configured source models via seeded BFS."""
    raise NotImplementedError("Implemented in Milestone 2.")


@app.command()
def build(
    raw: Annotated[Path, typer.Option("--raw", help="Directory with raw extraction JSONLs.")],
    shard_id: Annotated[str, typer.Option("--shard-id", help="Canonical shard identifier.")],
    out: Annotated[Path, typer.Option("--out", help="Output .kshard directory path.")],
) -> None:
    """Canonicalize, compute cross-model consensus, generate eval probes, and assemble a .kshard."""
    raise NotImplementedError("Implemented in Milestone 2.")


@app.command()
def validate(
    shard: Annotated[
        Path,
        typer.Argument(help="Path to a .kshard directory or .kshard.tar.zst archive."),
    ],
) -> None:
    """Validate schemas, ontology constraints, referential integrity, and SHA-256 checksums."""
    raise NotImplementedError("Implemented in Milestone 1.")


@app.command()
def pack(
    shard: Annotated[Path, typer.Argument(help="Path to an uncompressed .kshard directory.")],
    out: Annotated[Path, typer.Option("--out", help="Output .kshard.tar.zst archive path.")],
) -> None:
    """Pack a validated .kshard directory into a Zstandard-compressed tarball."""
    raise NotImplementedError("Implemented in Milestone 1.")


@app.command()
def unpack(
    archive: Annotated[Path, typer.Argument(help="Path to a .kshard.tar.zst archive.")],
    out: Annotated[Path, typer.Option("--out", help="Destination .kshard directory path.")],
) -> None:
    """Unpack and verify a .kshard.tar.zst archive."""
    raise NotImplementedError("Implemented in Milestone 1.")


@app.command()
def inspect(
    shard: Annotated[
        Path,
        typer.Argument(help="Path to a .kshard directory or .kshard.tar.zst archive."),
    ],
) -> None:
    """Display manifest metadata, node/edge type distributions, and eval probe stats."""
    raise NotImplementedError("Implemented in Milestone 1.")


@app.command()
def query(
    shard: Annotated[Path, typer.Option("--shard", help="Path to a .kshard bundle.")],
    model: Annotated[str, typer.Option("--model", help="Target model identifier.")],
    prompt: Annotated[str, typer.Option("--prompt", help="User query prompt.")],
) -> None:
    """Answer a prompt using Mode A zero-training 2-hop GraphRAG pickup."""
    raise NotImplementedError("Implemented in Milestone 3.")


@app.command("compile-lora")
def compile_lora(
    shards: Annotated[list[Path], typer.Option("--shards", help="One or more .kshard paths.")],
    base_model: Annotated[str, typer.Option("--base-model", help="Base target model identifier.")],
    out: Annotated[Path, typer.Option("--out", help="Output LoRA adapter directory.")],
) -> None:
    """Verbalize shard subgraphs and compile a Mode B LoRA adapter (MLX or PEFT)."""
    raise NotImplementedError("Implemented in Milestone 4.")


@app.command("eval")
def run_eval(
    shards: Annotated[list[Path], typer.Option("--shards", help="One or more .kshard paths.")],
    config: Annotated[Path, typer.Option("--config", help="Path to pipeline YAML config.")],
    out: Annotated[Path, typer.Option("--out", help="Output Markdown report path.")],
) -> None:
    """Evaluate baseline, GraphRAG, single-shard LoRA, and stacked LoRA retention & sanity."""
    raise NotImplementedError("Implemented in Milestone 5.")


def main() -> None:
    """CLI script entrypoint."""
    app()


if __name__ == "__main__":
    main()
