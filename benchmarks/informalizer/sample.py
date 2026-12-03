"""The order in which declarations enter the quality evaluations.

The judge, the human review and the round trip each take a prefix of one
ordering, so that every declaration a person grades is also judged, and the
judge can be calibrated on those grades. The ordering interleaves the strata
of ``files.json`` round-robin, each shuffled with a fixed seed: every prefix
gives each fifth of Mathlib's declarations an equal share, as the cost
weighting does.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from benchmarks.informalizer.inputs import read_jsonl

PROVED_KINDS = frozenset({"theorem", "lemma"})
"""Kinds whose statement is a proposition, as the round trip needs."""


def evaluation_order(
    references: list[dict], selection: dict, seed: int = 0
) -> list[dict]:
    """Order the references for evaluation.

    Args:
        references: Records written by ``lean-informal statements``.
        selection: The contents of ``files.json``.
        seed: Seed of the per-stratum shuffles.

    Returns:
        All references, strata interleaved, each stratum in seeded order.
    """
    stratum_of = {item["module"]: item["stratum"] for item in selection["files"]}
    by_stratum: dict[int, list[dict]] = defaultdict(list)
    for reference in sorted(references, key=lambda r: r["name"]):
        by_stratum[stratum_of[reference["module"]]].append(reference)
    generator = random.Random(seed)
    queues = []
    for stratum in sorted(by_stratum):
        members = by_stratum[stratum]
        generator.shuffle(members)
        queues.append(members)
    ordered: list[dict] = []
    while any(queues):
        for queue in queues:
            if queue:
                ordered.append(queue.pop(0))
    return ordered


def load_order(statements_path, selection: dict, seed: int = 0) -> list[dict]:
    """Read ``statements.jsonl`` and return it in evaluation order."""
    return evaluation_order(list(read_jsonl(statements_path)), selection, seed)


def reference_text(reference: dict) -> str:
    """The Lean source a description is judged against, as one block."""
    lines = list(reference["scope"]) + [reference["statement"]]
    return "\n".join(lines)


def named_references(statements_path: Path, names_path: Path) -> list[dict]:
    """Load a frozen ordered sample and reject missing or duplicate names."""
    names = json.loads(names_path.read_text(encoding="utf-8"))
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n for n in names)
    ):
        raise ValueError("Sample names must be a nonempty list of strings")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate sample names")
    references = list(read_jsonl(statements_path))
    by_name = {r["name"]: r for r in references}
    if len(by_name) != len(references):
        raise ValueError("Duplicate reference names")
    missing = set(names) - by_name.keys()
    if missing:
        raise ValueError(f"Sample names have no reference: {sorted(missing)}")
    return [by_name[name] for name in names]
