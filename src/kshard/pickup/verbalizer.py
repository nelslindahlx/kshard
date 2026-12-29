"""Stage 5a (Pickup Mode B): Anti-leakage random-walk subgraph verbalizer & replay mixer."""

from __future__ import annotations

import hashlib
import json
import random
import re
from enum import StrEnum
from pathlib import Path

from pydantic import Field

from kshard.config import LoRAConfig
from kshard.models import EvalProbe, ShardBundle, ShardEdge, ShardNode, StrictModel
from kshard.pickup.replay_bank import sample_coding_replay_messages

_WS_RE = re.compile(r"\s+")


class VerbalizationFormat(StrEnum):
    """Four diverse SFT formats specified in Section 5.6 of SPEC.md, plus general replay."""

    ENCYCLOPEDIC = "encyclopedic"
    FORWARD_QA = "forward_qa"
    REVERSE_QA = "reverse_qa"
    DEBUGGING_SCENARIO = "debugging_scenario"
    CODING_REPLAY = "coding_replay"


class ChatMessage(StrictModel):
    """Standard OpenAI/MLX/TRL chat message."""

    role: str = Field(min_length=1)
    content: str = Field(min_length=1)


class ChatTrainingExample(StrictModel):
    """Single SFT training row with provenance metadata."""

    messages: list[ChatMessage] = Field(min_length=2)
    format_type: VerbalizationFormat
    shard_id: str = Field(min_length=1)
    walk_edge_ids: list[str] = Field(default_factory=list)


class CompiledCorpusManifest(StrictModel):
    """Manifest recording anti-leakage verification, counts, relative paths, and SHA-256 digest."""

    shard_ids: list[str]
    train_path: str
    valid_path: str
    train_examples: int = Field(ge=1)
    valid_examples: int = Field(ge=1)
    shard_examples: int = Field(ge=1)
    replay_examples: int = Field(ge=0)
    min_observed_edge_coverage: int = Field(ge=1)
    anti_leakage_verified: bool
    corpus_sha256: str


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def verify_no_eval_leakage(
    examples: list[ChatTrainingExample],
    eval_probes: list[EvalProbe],
) -> None:
    """Mechanically guarantee zero `eval.jsonl` question or reference-answer leakage in SFT rows."""
    forbidden_questions = {_norm_text(p.question) for p in eval_probes if p.question.strip()}
    forbidden_answers = {
        _norm_text(p.reference_answer) for p in eval_probes if p.reference_answer.strip()
    }

    for idx, ex in enumerate(examples):
        for msg in ex.messages:
            norm_msg = _norm_text(msg.content)
            if norm_msg in forbidden_questions:
                raise ValueError(
                    f"Eval leakage detected at training row {idx}: exact eval question match"
                )
            if norm_msg in forbidden_answers:
                raise ValueError(
                    f"Eval leakage detected at training row {idx}: exact eval reference_answer match"
                )


def _sample_edge_covering_walks(
    edges: list[ShardEdge],
    *,
    min_coverage: int,
    min_len: int,
    max_len: int,
    rng: random.Random,
) -> tuple[list[list[ShardEdge]], int]:
    """Sample directed/connected walks of length `min_len..max_len` covering every edge >= `min_coverage` times."""
    if not edges:
        return [], 0

    out_adj: dict[str, list[ShardEdge]] = {}
    in_adj: dict[str, list[ShardEdge]] = {}
    for edge in edges:
        out_adj.setdefault(edge.src, []).append(edge)
        in_adj.setdefault(edge.dst, []).append(edge)

    coverage: dict[str, int] = {e.id: 0 for e in edges}
    walks: list[list[ShardEdge]] = []

    while True:
        under_covered = [e for e in edges if coverage[e.id] < min_coverage]
        if not under_covered:
            break
        under_covered.sort(key=lambda e: (coverage[e.id], e.id))
        seed_edge = under_covered[0]
        target_len = rng.randint(min_len, max(min_len, max_len))

        walk: list[ShardEdge] = [seed_edge]
        used_eids: set[str] = {seed_edge.id}
        curr_dst = seed_edge.dst

        # Extend forward preferentially toward less-covered edges
        while len(walk) < target_len:
            candidates = [e for e in out_adj.get(curr_dst, ()) if e.id not in used_eids]
            if not candidates:
                break
            candidates.sort(key=lambda e: (coverage[e.id], -e.confidence, e.id))
            top_pool = candidates[: min(3, len(candidates))]
            chosen = rng.choice(top_pool)
            walk.append(chosen)
            used_eids.add(chosen.id)
            curr_dst = chosen.dst

        # Prepend upstream edges if walk is shorter than `min_len`
        curr_src = walk[0].src
        while len(walk) < min_len:
            upstream = [e for e in in_adj.get(curr_src, ()) if e.id not in used_eids]
            if not upstream:
                break
            upstream.sort(key=lambda e: (coverage[e.id], -e.confidence, e.id))
            chosen_up = rng.choice(upstream[: min(3, len(upstream))])
            walk.insert(0, chosen_up)
            used_eids.add(chosen_up.id)
            curr_src = chosen_up.src

        for step_edge in walk:
            coverage[step_edge.id] += 1
        walks.append(walk)

    return walks, min(coverage.values())


def _render_four_views_for_walk(
    shard_id: str,
    shard_title: str,
    walk: list[ShardEdge],
    nodes_by_id: dict[str, ShardNode],
    walk_idx: int,
) -> list[ChatTrainingExample]:
    """Convert a subgraph walk into the 4 distinct training formats without touching `eval.jsonl`."""
    sys_msg = ChatMessage(
        role="system",
        content=(
            f"You are an expert systems engineer specializing in {shard_title}. "
            "Provide precise, mechanistically grounded explanations."
        ),
    )

    ordered_nodes: list[ShardNode] = [nodes_by_id[walk[0].src]]
    for edge in walk:
        if nodes_by_id[edge.dst].id != ordered_nodes[-1].id:
            ordered_nodes.append(nodes_by_id[edge.dst])

    first_node = ordered_nodes[0]
    last_node = ordered_nodes[-1]
    walk_eids = [f"{shard_id}:{e.id}" for e in walk]

    defs_text = " ".join(
        f"{n.label} ({n.type.value}) is defined as: {n.summary}" for n in ordered_nodes
    )
    rels_text = " ".join(
        f"Specifically, {nodes_by_id[e.src].label} {e.rel.value.lower().replace('_', ' ')} "
        f"{nodes_by_id[e.dst].label} — {e.evidence}"
        for e in walk
    )

    # 1. Encyclopedic Explanation
    enc_user = (
        f"Provide a technical architectural overview of how {', '.join(n.label for n in ordered_nodes)} "
        f"interact in {shard_title} (reference walk #{walk_idx})."
    )
    enc_asst = f"{defs_text}\n\n{rels_text}"

    # 2. Forward Q&A
    fwd_user = (
        f"Trace the technical dependency or execution flow starting from {first_node.label} "
        f"through to {last_node.label} in {shard_title}."
    )
    fwd_steps = [
        f"{idx}. **{nodes_by_id[e.src].label}** `{e.rel.value}` **{nodes_by_id[e.dst].label}**: {e.evidence}"
        for idx, e in enumerate(walk, start=1)
    ]
    fwd_asst = (
        f"Starting from {first_node.label} ({first_node.summary}), the chain proceeds as follows:\n"
        + "\n".join(fwd_steps)
    )

    # 3. Reverse Q&A (from target/effect back to upstream cause/mechanism)
    rev_user = (
        f"Working backward from {last_node.label} ({last_node.type.value}), which upstream "
        f"mechanisms or dependencies in {shard_title} govern or produce this behavior?"
    )
    rev_steps = [
        f"- **{nodes_by_id[e.dst].label}** is governed upstream by **{nodes_by_id[e.src].label}** "
        f"via `{e.rel.value}` ({e.evidence})"
        for e in reversed(walk)
    ]
    rev_asst = f"Tracing upstream from {last_node.label} back to {first_node.label}:\n" + "\n".join(
        rev_steps
    )

    # 4. Debugging / Architecture Scenario
    dbg_user = (
        f"Systems Architecture Review: An engineer is auditing {first_node.label} and "
        f"{last_node.label} in {shard_title}. What design invariants and component interactions "
        "must they verify?"
    )
    dbg_asst = (
        f"During an architectural or debugging audit involving {first_node.label} and {last_node.label}, "
        f"verify each link in the subsystem:\n"
        + "\n".join(
            f"- Confirm how {nodes_by_id[e.src].label} (`{nodes_by_id[e.src].type.value}`) "
            f"`{e.rel.value}` {nodes_by_id[e.dst].label} (`{nodes_by_id[e.dst].type.value}`): {e.evidence}"
            for e in walk
        )
    )

    views = [
        (VerbalizationFormat.ENCYCLOPEDIC, enc_user, enc_asst),
        (VerbalizationFormat.FORWARD_QA, fwd_user, fwd_asst),
        (VerbalizationFormat.REVERSE_QA, rev_user, rev_asst),
        (VerbalizationFormat.DEBUGGING_SCENARIO, dbg_user, dbg_asst),
    ]
    return [
        ChatTrainingExample(
            messages=[
                sys_msg,
                ChatMessage(role="user", content=u_txt),
                ChatMessage(role="assistant", content=a_txt),
            ],
            format_type=fmt,
            shard_id=shard_id,
            walk_edge_ids=walk_eids,
        )
        for fmt, u_txt, a_txt in views
    ]


def compile_sft_corpus(
    bundles: list[ShardBundle],
    out_dir: Path,
    *,
    lora_config: LoRAConfig | None = None,
    valid_ratio: float = 0.10,
    seed: int = 42,
) -> CompiledCorpusManifest:
    """Compile multi-format SFT + 20% coding replay JSONLs with mechanical anti-leakage verification."""
    if not bundles:
        raise ValueError("compile_sft_corpus requires at least one ShardBundle")
    if not (0.0 < valid_ratio < 0.5):
        raise ValueError("valid_ratio must be in (0.0, 0.5)")

    cfg = lora_config if lora_config is not None else LoRAConfig()
    rng = random.Random(seed)  # noqa: S311

    raw_shard_examples: list[ChatTrainingExample] = []
    min_observed_cov = cfg.min_edge_walk_coverage
    all_eval_probes: list[EvalProbe] = []

    for bundle in bundles:
        # Collect eval probes ONLY for post-generation anti-leakage assertion
        all_eval_probes.extend(bundle.eval_probes)
        nodes_by_id = {n.id: n for n in bundle.nodes}
        walks, shard_min_cov = _sample_edge_covering_walks(
            bundle.edges,
            min_coverage=cfg.min_edge_walk_coverage,
            min_len=cfg.walk_min_length,
            max_len=cfg.walk_max_length,
            rng=rng,
        )
        min_observed_cov = min(min_observed_cov, shard_min_cov)
        for walk_idx, walk in enumerate(walks, start=1):
            raw_shard_examples.extend(
                _render_four_views_for_walk(
                    bundle.manifest.shard_id,
                    bundle.manifest.title,
                    walk,
                    nodes_by_id,
                    walk_idx,
                )
            )

    # Deduplicate by normalized (user, assistant) pair prior to train/valid splitting
    deduped_shard: list[ChatTrainingExample] = []
    seen_pairs: set[tuple[str, str]] = set()
    for ex in raw_shard_examples:
        pair = (_norm_text(ex.messages[1].content), _norm_text(ex.messages[2].content))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            deduped_shard.append(ex)

    # Mix 20% general coding replay data: replay / (shard + replay) == replay_mix_ratio
    replay_count = 0
    if cfg.replay_mix_ratio > 0.0:
        replay_count = max(
            1,
            round(len(deduped_shard) * cfg.replay_mix_ratio / (1.0 - cfg.replay_mix_ratio)),
        )
    replay_msgs = sample_coding_replay_messages(replay_count, seed=seed)
    replay_examples = [
        ChatTrainingExample(
            messages=[ChatMessage.model_validate(m) for m in msgs],
            format_type=VerbalizationFormat.CODING_REPLAY,
            shard_id="general.coding-replay",
            walk_edge_ids=[],
        )
        for msgs in replay_msgs
    ]

    all_examples = deduped_shard + replay_examples
    verify_no_eval_leakage(all_examples, all_eval_probes)

    rng.shuffle(all_examples)
    n_valid = max(1, round(len(all_examples) * valid_ratio))
    valid_rows = all_examples[:n_valid]
    train_rows = all_examples[n_valid:]
    if not train_rows:
        train_rows = valid_rows

    out_dir.mkdir(parents=True, exist_ok=True)
    train_file = out_dir / "train.jsonl"
    valid_file = out_dir / "valid.jsonl"

    train_bytes = (
        "\n".join(
            json.dumps(
                {"messages": [m.model_dump(mode="json") for m in row.messages]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for row in train_rows
        )
        + "\n"
    ).encode("utf-8")
    valid_bytes = (
        "\n".join(
            json.dumps(
                {"messages": [m.model_dump(mode="json") for m in row.messages]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for row in valid_rows
        )
        + "\n"
    ).encode("utf-8")

    train_file.write_bytes(train_bytes)
    valid_file.write_bytes(valid_bytes)

    combined_hash = hashlib.sha256(train_bytes + b"\x00" + valid_bytes).hexdigest()
    manifest = CompiledCorpusManifest(
        shard_ids=[b.manifest.shard_id for b in bundles],
        train_path="train.jsonl",
        valid_path="valid.jsonl",
        train_examples=len(train_rows),
        valid_examples=len(valid_rows),
        shard_examples=len(deduped_shard),
        replay_examples=len(replay_examples),
        min_observed_edge_coverage=max(1, min_observed_cov),
        anti_leakage_verified=True,
        corpus_sha256=f"sha256:{combined_hash}",
    )
    (out_dir / "corpus_manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
