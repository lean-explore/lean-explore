"""Grade every arm's descriptions against the exact Lean reference.

Identical descriptions of one declaration are graded once, whatever arms
produced them, and requests carry no arm label: the graders are blind to the
arm. Items are sent in a shuffled order. Gold items, descriptions with known
seeded errors and their faithful twins, are mixed into the same queue.
"""

import asyncio
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.calls import JournaledGenerator
from benchmarks.informalizer_v4.common import sha256_text, write_json, write_jsonl
from benchmarks.informalizer_v4.config import GradingConfig
from benchmarks.informalizer_v4.gold import seed_packet
from benchmarks.informalizer_v4.reference import Export, build_packet
from benchmarks.informalizer_v4.verdicts import (
    Outcome,
    audited,
    decide,
    needs_escalation,
    parse_verdict,
    render,
    template,
)

ASSIGNMENTS_FILE = "assignments.jsonl"
OUTCOMES_FILE = "outcomes.jsonl"
ITEMS_FILE = "items.jsonl"


def grading_directory(run_root: Path) -> Path:
    """Directory of the grading journals and verdicts."""
    return run_root / "grading"


def item_id(name: str, description: str) -> str:
    """Identifier of one (declaration, description) pair."""
    return sha256_text(f"{name}\x00{description.strip()}")[:24]


@dataclass(frozen=True)
class Item:
    """One description to grade, with the packet a grader sees."""

    id: str
    name: str
    description: str
    packet: str
    packet_sha256: str
    fixture: bool


def collect_items(
    descriptions: dict[str, dict[str, str | None]],
    export: Export,
    grading: GradingConfig,
    gold: Iterable[dict[str, Any]] = (),
) -> tuple[dict[str, Item], list[dict[str, Any]]]:
    """Pair every graded declaration of every arm with a grading item.

    Args:
        descriptions: Each arm's descriptions of its graded declarations.
        export: The grading reference.
        grading: Grading settings.
        gold: Gold records, each with ``arm``, ``name``, ``description`` and
            its own ``packet`` text.

    Returns:
        Items by identifier, and one assignment per (arm, declaration) that
        says which item grades it or why none does.
    """
    items: dict[str, Item] = {}
    assignments = []
    for arm, texts in sorted(descriptions.items()):
        for name, text in texts.items():
            row: dict[str, Any] = {"arm": arm, "name": name, "item": None}
            if not text or not text.strip():
                row["status"] = "undescribed"
            elif name not in export.constants:
                row["status"] = "no reference"
            else:
                packet = build_packet(name, export, grading.packet)
                identifier = item_id(name, text)
                item = Item(
                    identifier, name, text, packet.text, packet.sha256, packet.fixture
                )
                items.setdefault(identifier, item)
                row.update(status="graded", item=identifier)
            assignments.append(row)
    for record in gold:
        item, row = _gold_item(record)
        items.setdefault(item.id, item)
        assignments.append(row)
    return items, assignments


def _gold_item(record: dict[str, Any]) -> tuple[Item, dict[str, Any]]:
    """The item and assignment of one gold record."""
    name, text, packet = record["name"], record["description"], record["packet"]
    identifier = item_id(name, text)
    item = Item(identifier, name, text, packet, sha256_text(packet), False)
    row = {
        "arm": record["arm"],
        "name": name,
        "item": identifier,
        "status": "graded",
        "gold": record.get("gold"),
    }
    return item, row


async def _ask_all(
    generator: JournaledGenerator,
    requests: Sequence[tuple[str, str]],
    concurrency: int,
) -> dict[str, str | None]:
    """Send keyed prompts with bounded concurrency; return answers by key."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(key: str, prompt: str) -> tuple[str, str | None]:
        async with semaphore:
            return key, await generator.generate(prompt, key=key)

    tasks = [asyncio.create_task(one(key, prompt)) for key, prompt in requests]
    try:
        return dict(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _shuffled(items: Iterable[Item], seed: str) -> list[Item]:
    """Items in a reproducible random order."""
    ordered = sorted(items, key=lambda item: item.id)
    random.Random(seed).shuffle(ordered)
    return ordered


async def first_pass(
    items: dict[str, Item], generator: JournaledGenerator, grading: GradingConfig
) -> dict[str, list[dict[str, Any]]]:
    """Grade every item with the first-pass grader."""
    prompt = template("first_pass")
    requests = [
        (f"first:{item.id}:{vote}", render(prompt, item.packet, item.description))
        for item in _shuffled(items.values(), "first")
        for vote in range(grading.first_pass_votes)
    ]
    answers = await _ask_all(generator, requests, grading.first_pass.max_concurrent)
    votes: dict[str, list[dict[str, Any]]] = {identifier: [] for identifier in items}
    for key, answer in answers.items():
        parsed = parse_verdict(answer)
        if parsed is not None:
            votes[key.split(":")[1]].append(parsed)
    return votes


async def review(
    outcomes: dict[str, Outcome],
    items: dict[str, Item],
    generator: JournaledGenerator,
    grading: GradingConfig,
) -> None:
    """Review flagged and audited items, escalating those not passed."""
    prompt = template("review")
    queue = [items[o.item] for o in outcomes.values() if o.flagged or o.audited]
    rounds = [(0, queue)]
    for vote, members in rounds:
        requests = [
            (f"review:{item.id}:{vote}", render(prompt, item.packet, item.description))
            for item in _shuffled(members, f"review:{vote}")
        ]
        answers = await _ask_all(generator, requests, grading.reviewer.max_concurrent)
        for key, answer in answers.items():
            parsed = parse_verdict(answer)
            if parsed is not None:
                outcomes[key.split(":")[1]].review.append(parsed)
        if vote == 0:
            escalate = [
                item
                for item in members
                if needs_escalation(outcomes[item.id], grading.escalation_votes)
            ]
            rounds += [
                (extra, escalate) for extra in range(1, grading.escalation_votes)
            ]


async def grade_items(
    items: dict[str, Item],
    grading: GradingConfig,
    first: JournaledGenerator,
    reviewer: JournaledGenerator,
) -> dict[str, Outcome]:
    """Run both stages and decide every item."""
    votes = await first_pass(items, first, grading)
    outcomes = {}
    for identifier, item_votes in votes.items():
        outcome = Outcome(identifier, first_pass=item_votes)
        outcome.flagged = any(v["verdict"] != "faithful" for v in item_votes)
        outcome.audited = (
            bool(item_votes)
            and not outcome.flagged
            and audited(identifier, grading.audit_fraction, grading.audit_seed)
        )
        outcomes[identifier] = outcome
    await review(outcomes, items, reviewer, grading)
    for outcome in outcomes.values():
        decide(outcome, grading.escalation_votes)
    return outcomes


def write_grading(
    run_root: Path,
    items: dict[str, Item],
    assignments: list[dict[str, Any]],
    outcomes: dict[str, Outcome],
) -> dict[str, Any]:
    """Write items, assignments and outcomes; return counts."""
    directory = grading_directory(run_root)
    write_jsonl(
        directory / ITEMS_FILE,
        (
            {
                "item": i.id,
                "name": i.name,
                "description": i.description,
                "packet_sha256": i.packet_sha256,
                "fixture": i.fixture,
            }
            for i in sorted(items.values(), key=lambda item: item.id)
        ),
    )
    write_jsonl(directory / ASSIGNMENTS_FILE, assignments)
    write_jsonl(directory / OUTCOMES_FILE, (o.as_record() for o in outcomes.values()))
    counts: dict[str, int] = {}
    for outcome in outcomes.values():
        counts[outcome.final] = counts.get(outcome.final, 0) + 1
    summary = {
        "items": len(items),
        "assignments": len(assignments),
        "flagged": sum(o.flagged for o in outcomes.values()),
        "audited": sum(o.audited for o in outcomes.values()),
        "final": counts,
    }
    write_json(directory / "summary.json", summary)
    return summary


def gold_packets(
    seeds: Iterable[dict[str, Any]], export: Export | None, grading: GradingConfig
) -> list[dict[str, Any]]:
    """Turn gold seeds into grading records, one wrong and one faithful each.

    A seed's declaration is shown from the exact export when the export has
    it, and otherwise from the signature written in the seed.
    """
    records = []
    for seed in seeds:
        if export is not None and seed["name"] in export.constants:
            packet = build_packet(seed["name"], export, grading.packet).text
        else:
            packet = seed_packet(seed)
        for kind, text in (("wrong", seed["seeded"]), ("faithful", seed["faithful"])):
            records.append(
                {
                    "arm": f"gold:{kind}",
                    "name": seed["name"],
                    "description": text,
                    "packet": packet,
                    "gold": {
                        "seed": seed["id"],
                        "kind": kind,
                        "error_type": seed["error_type"],
                    },
                }
            )
    return records


GraderFactory = Callable[[str], JournaledGenerator]
"""Builds the journaled generator of a grading stage by stage name."""
