"""Core Systems Ontology (`core-systems-v1`) definitions and helpers."""

from __future__ import annotations

import re
from enum import StrEnum

from kshard._security import validate_node_id

CORE_SYSTEMS_ONTOLOGY_ID = "core-systems-v1"
SUPPORTED_ONTOLOGIES = frozenset({CORE_SYSTEMS_ONTOLOGY_ID})


class NodeType(StrEnum):
    """Allowed entity types in `core-systems-v1`."""

    CONCEPT = "Concept"
    TOOL = "Tool"
    PROTOCOL = "Protocol"
    MECHANISM = "Mechanism"
    DATA_STRUCTURE = "DataStructure"
    RUNTIME = "Runtime"
    ERROR_MODE = "ErrorMode"
    API = "API"


class RelationType(StrEnum):
    """Allowed directed relation predicates (`src` -> `dst`) in `core-systems-v1`."""

    DEPENDS_ON = "DEPENDS_ON"
    PART_OF = "PART_OF"
    IMPLEMENTS = "IMPLEMENTS"
    REPLACES = "REPLACES"
    PREVENTS = "PREVENTS"
    CAUSES = "CAUSES"
    EXECUTES_IN = "EXECUTES_IN"
    ALLOCATES = "ALLOCATES"
    BYPASSES = "BYPASSES"
    USES = "USES"
    GUARANTEES = "GUARANTEES"
    CONTRASTS_WITH = "CONTRASTS_WITH"
    EXTENDS = "EXTENDS"
    CONSTRAINS = "CONSTRAINS"
    OUTPUTS = "OUTPUTS"
    TRANSFORMS = "TRANSFORMS"


RELATION_MEANINGS: dict[RelationType, str] = {
    RelationType.DEPENDS_ON: "src requires dst to function",
    RelationType.PART_OF: "src is a component or subsystem of dst",
    RelationType.IMPLEMENTS: "src is a concrete implementation of spec/trait dst",
    RelationType.REPLACES: "src supersedes or is a drop-in alternative to dst",
    RelationType.PREVENTS: "src guards against or eliminates error/hazard dst",
    RelationType.CAUSES: "src triggers or results in state/error dst",
    RelationType.EXECUTES_IN: "src runs within execution context/layer dst",
    RelationType.ALLOCATES: "src creates or manages memory/resource dst",
    RelationType.BYPASSES: "src skips overhead or layer dst",
    RelationType.USES: "src invokes or utilizes dst",
    RelationType.GUARANTEES: "src enforces invariant or safety property dst",
    RelationType.CONTRASTS_WITH: "src is a key design alternative to dst",
    RelationType.EXTENDS: "src builds additional capabilities on top of dst",
    RelationType.CONSTRAINS: "src imposes limits or rules on dst",
    RelationType.OUTPUTS: "src produces artifact or data structure dst",
    RelationType.TRANSFORMS: "src converts or compiles dst",
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def to_snake_case_id(label: str) -> str:
    """Convert an arbitrary human-readable concept label into a valid snake_case node ID."""
    lowered = label.strip().lower()
    # Drop parenthetical clarifiers only if a clean prefix exists, e.g. "XDP (eXpress Data Path)" -> "xdp"
    if "(" in lowered:
        prefix = lowered.split("(", 1)[0].strip()
        if prefix and any(ch.isalpha() for ch in prefix):
            lowered = prefix
    slug = _NON_ALNUM_RE.sub("_", lowered).strip("_")
    if not slug:
        raise ValueError(
            f"Cannot derive snake_case node ID from empty/non-alphanumeric label: {label!r}"
        )
    if not slug[0].isalpha():
        slug = f"n_{slug}"
    return validate_node_id(slug)


def format_ontology_prompt_guide() -> str:
    """Render a compact ontology specification block for LLM extraction prompts."""
    node_types = ", ".join(nt.value for nt in NodeType)
    rel_lines = [f"- {rel.value}: {meaning}" for rel, meaning in RELATION_MEANINGS.items()]
    return (
        f"Ontology: {CORE_SYSTEMS_ONTOLOGY_ID}\n"
        f"Allowed NodeType values: {node_types}\n"
        "Allowed RelationType predicates (src -> dst):\n" + "\n".join(rel_lines)
    )
