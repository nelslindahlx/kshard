"""Stage 6b: Markdown & JSON benchmark comparison report generator."""

from __future__ import annotations

import json
from pathlib import Path

from kshard.eval.runner import EvalSuiteReport


def render_eval_markdown(report: EvalSuiteReport) -> str:
    """Render a Markdown comparison table across Baseline, GraphRAG, Single LoRA, and Stacked LoRA."""
    shards_str = ", ".join(f"`{sid}`" for sid in report.shard_ids)
    judge_str = (
        f"`{report.judge_model}`" if report.judge_model else "disabled (concept-recall only)"
    )

    lines: list[str] = [
        "# `.kshard` v0.1 — Evaluation Benchmark Report",
        "",
        f"- **Target Model:** `{report.target_model}`",
        f"- **Judge Model (0-2 Rubric):** {judge_str}",
        f"- **Evaluated Shards:** {shards_str}",
        f"- **General Coding Sanity Suite:** `{report.sanity_problems_count}` Python/Rust problems (`< 2.0%` drop threshold)",
        "",
        "## Retention & Sanity Summary",
        "",
        "| Configuration | Probes | Overall | Single-Hop | Multi-Hop | Reverse-Dir | Concept Recall | Judge (0-2) | Coding Sanity | Delta vs Base | Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for row in report.mode_summaries:
        judge_cell = f"{row.mean_judge_score:.2f}" if row.mean_judge_score is not None else "n/a"
        gate_cell = "PASS" if row.coding_sanity_pass else "FAIL (>=2% drop)"
        lines.append(
            f"| **{row.label}** | {row.probes_evaluated} | "
            f"{row.overall_retention * 100:.1f}% | "
            f"{row.single_hop_retention * 100:.1f}% | "
            f"{row.multi_hop_retention * 100:.1f}% | "
            f"{row.reverse_direction_retention * 100:.1f}% | "
            f"{row.mean_concept_recall * 100:.1f}% | "
            f"{judge_cell} | "
            f"{row.coding_sanity_pct:.1f}% | "
            f"{row.coding_sanity_delta_pct:+.1f}% | "
            f"{gate_cell} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_eval_reports(
    report: EvalSuiteReport,
    out_markdown_path: Path,
) -> tuple[Path, Path]:
    """Write Markdown summary report and companion `.json` artifact."""
    out_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    md_text = render_eval_markdown(report)
    out_markdown_path.write_text(md_text, encoding="utf-8")

    json_path = out_markdown_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_markdown_path, json_path
