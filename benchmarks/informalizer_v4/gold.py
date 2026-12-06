"""Gold items: descriptions with known seeded errors, to measure the graders.

Each seed names a real Mathlib declaration and gives its signature, the
definitions of the terms it uses, a faithful description, and a description
with one seeded error of a named type (dropped hypothesis, swapped
quantifier, stronger structure, wrong direction). Grading mixes both
descriptions of every seed, blind, into the queue of model descriptions. The
report gives the share of seeded errors each stage catches (recall) and the
share of faithful twins it flags, with exact intervals.

The seeds' signatures are written by hand; when the exact export holds the
declaration, its packet is built from the export instead.
"""

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.common import read_jsonl
from benchmarks.informalizer_v4.stats import clopper_pearson

SEEDS_FILE = Path(__file__).parent / "gold" / "seeds.jsonl"
ERROR_TYPES = (
    "dropped_hypothesis",
    "swapped_quantifier",
    "stronger_structure",
    "wrong_direction",
)
REQUIRED = (
    "id",
    "name",
    "kind",
    "signature",
    "faithful",
    "seeded",
    "error_type",
    "explanation",
)


def load_seeds(path: Path = SEEDS_FILE) -> list[dict[str, Any]]:
    """Read and check the seeds.

    Raises:
        ValueError: If a seed lacks a field, repeats an identifier, has an
            unknown error type, or its two descriptions are the same.
    """
    seeds = list(read_jsonl(path))
    seen = set()
    for seed in seeds:
        missing = [key for key in REQUIRED if not seed.get(key)]
        if missing:
            raise ValueError(f"seed {seed.get('id')} lacks {missing}")
        if seed["id"] in seen or seed["error_type"] not in ERROR_TYPES:
            raise ValueError(f"seed {seed['id']} is repeated or has an unknown type")
        if seed["faithful"].strip() == seed["seeded"].strip():
            raise ValueError(f"seed {seed['id']} has identical descriptions")
        seen.add(seed["id"])
    return seeds


def seed_packet(seed: Mapping[str, Any]) -> str:
    """Write a grading packet from a seed's own signature and terms."""
    parts = [
        f"Declaration: `{seed['name']}` (kind: {seed['kind']})",
        f"Exact signature, as Lean prints it:\n```lean\n{seed['signature']}\n```",
    ]
    if seed.get("value"):
        parts.append(
            f"Definition body, as Lean prints it:\n```lean\n:= {seed['value']}\n```"
        )
    terms = seed.get("terms") or []
    if terms:
        blocks = []
        for term in terms:
            block = f"-- {term['name']}\n{term['signature']}"
            if term.get("value"):
                block += f" :=\n  {term['value']}"
            blocks.append(block)
        listed = "\n\n".join(blocks)
        title = "Terms the statement uses, with their exact signatures"
        parts.append(f"{title}:\n```lean\n{listed}\n```")
    return "\n\n".join(parts)


def gold_report(
    assignments: Iterable[Mapping[str, Any]], outcomes: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Recall on seeded errors and false flags on faithful twins.

    Args:
        assignments: Grading assignments; gold ones carry a ``gold`` record.
        outcomes: Outcome of every item, by item identifier.

    Returns:
        For seeded errors, per error type and overall: how many the first
        pass flagged and how many ended as wrong or incomplete, with exact
        95% intervals; for faithful twins, how many were flagged and how many
        ended as not faithful.
    """
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in assignments:
        gold = row.get("gold")
        if gold and row.get("item") in outcomes:
            outcome = outcomes[row["item"]]
            key = (
                f"wrong:{gold['error_type']}" if gold["kind"] == "wrong" else "faithful"
            )
            groups[key].append(outcome)
            if gold["kind"] == "wrong":
                groups["wrong:all"].append(outcome)
    return {key: _rates(members) for key, members in sorted(groups.items())}


def _rates(outcomes: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts and intervals of flags and final non-faithful verdicts."""
    total = len(outcomes)
    flagged = sum(1 for o in outcomes if o["flagged"])
    caught = sum(
        1 for o in outcomes if o["final"] in ("wrong", "incomplete", "unresolved")
    )
    wrong = sum(1 for o in outcomes if o["final"] == "wrong")
    return {
        "items": total,
        "first_pass_flagged": flagged,
        "first_pass_flagged_interval": list(clopper_pearson(flagged, total))
        if total
        else None,
        "final_not_faithful": caught,
        "final_not_faithful_interval": list(clopper_pearson(caught, total))
        if total
        else None,
        "final_wrong": wrong,
    }


def main() -> None:
    """Check the seeds and print their count by error type."""
    parser = argparse.ArgumentParser(description="Check the gold seeds.")
    parser.add_argument("--seeds", type=Path, default=SEEDS_FILE)
    seeds = load_seeds(parser.parse_args().seeds)
    counts: dict[str, int] = defaultdict(int)
    for seed in seeds:
        counts[seed["error_type"]] += 1
    print(f"{len(seeds)} seeds: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
