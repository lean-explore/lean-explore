"""Recompute every result from the saved evidence, offline.

The audit checks that:

1. the frozen sample matches its digest, and the databases given match the
   digests the sample recorded;
2. every journaled prompt matches the digest its calls were made under;
3. replaying each arm from its journal alone, through production's
   informalization step, gives the stored descriptions (needs the
   databases);
4. re-reading the journaled grader answers gives the stored outcomes;
5. every grading prompt is exactly the rubric, the reference packet and the
   description, so the graders saw the exact signature and never the
   generator's input (needs the reference);
6. recomputing the analysis gives the stored one.

It sends nothing: a prompt the journal lacks stops the replay.
"""

import asyncio
import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.analyze import (
    ANALYSIS_FILE,
    SETTINGS_FILE,
    analyze,
    load_arm_summaries,
)
from benchmarks.informalizer_v4.calls import ReplayMissing
from benchmarks.informalizer_v4.common import (
    read_json,
    read_jsonl,
    sha256_json,
    sha256_text,
    write_json,
)
from benchmarks.informalizer_v4.config import (
    Arm,
    ModelSettings,
    PacketSettings,
    Prices,
    TiersConfig,
)
from benchmarks.informalizer_v4.generate import (
    DESCRIPTIONS_FILE,
    arm_directory,
    generate_arm,
)
from benchmarks.informalizer_v4.gold import load_seeds, seed_packet
from benchmarks.informalizer_v4.grade import (
    ITEMS_FILE,
    OUTCOMES_FILE,
    grading_directory,
)
from benchmarks.informalizer_v4.journal import (
    JOURNAL_FILE,
    PROMPTS_FILE,
    CallJournal,
    Ledger,
)
from benchmarks.informalizer_v4.population import database_digests
from benchmarks.informalizer_v4.reference import Export, build_packet
from benchmarks.informalizer_v4.sample import load_sample
from benchmarks.informalizer_v4.verdicts import (
    audited,
    is_verdict,
    outcome_from_answers,
    render,
    template,
)

AUDIT_FILE = "audit.json"
STAGE_TEMPLATES = {"first": "first_pass", "review": "review"}


def check(name: str, problems: list[str], skipped: str | None = None) -> dict[str, Any]:
    """One check's result."""
    if skipped:
        return {"check": name, "ok": None, "skipped": skipped}
    return {"check": name, "ok": not problems, "problems": problems[:50]}


def journal_problems(journal: CallJournal) -> list[str]:
    """Calls whose prompt is missing or does not match its digest."""
    problems = []
    for start, _ in journal.calls():
        digest = start["prompt_sha256"]
        if (
            not journal.has_prompt(digest)
            or sha256_text(journal.prompt(digest)) != digest
        ):
            problems.append(
                f"{journal.path}: call {start['call']} has no matching prompt"
            )
    orphans = set(journal.finished) - set(journal.started)
    problems += [
        f"{journal.path}: finish without start {call}" for call in sorted(orphans)
    ]
    return problems


def all_journals(run_root: Path) -> list[CallJournal]:
    """Every journal under the run root."""
    return [
        CallJournal(path.parent) for path in sorted(run_root.glob(f"**/{JOURNAL_FILE}"))
    ]


def summary_arm(summary: Mapping[str, Any]) -> Arm:
    """Rebuild the arm a generation summary describes."""
    settings = ModelSettings(
        label=summary["arm"],
        provider=summary["provider"],
        model=summary["model"],
        price=summary["price"],
        reasoning_effort=None if summary["effort"] == "default" else summary["effort"],
        group_size=summary["group_size"],
    )
    return Arm(summary["input"], summary["model_key"], summary["effort"], settings)


def _descriptions(path: Path) -> dict[str, Any]:
    """Stored descriptions by name."""
    return (
        {row["name"]: row["description"] for row in read_jsonl(path)}
        if path.exists()
        else {}
    )


def _copy_journal(source: Path, target: Path) -> Path:
    """Copy an arm's journal and prompts into a fresh replay folder."""
    target.mkdir(parents=True, exist_ok=True)
    for name in (JOURNAL_FILE, PROMPTS_FILE):
        if (source / name).exists():
            shutil.copyfile(source / name, target / name)
    return target


async def replay_problems(
    run_root: Path,
    databases: Mapping[str, Path],
    prices: Prices,
    counter: Callable[[str], int],
) -> list[str]:
    """Replay every arm from a copy of its journal and compare descriptions."""
    sample = load_sample(run_root)
    replay_root = run_root / "audit-replay"
    problems = []
    for arm_id, summary in load_arm_summaries(run_root).items():
        arm = summary_arm(summary)
        if arm.input not in databases:
            problems.append(f"{arm_id}: no {arm.input} database given")
            continue
        source = arm_directory(run_root, arm_id)
        target = _copy_journal(source, arm_directory(replay_root, arm_id))
        ledger = Ledger({arm_id: 0.0}, 0.0)
        try:
            await generate_arm(
                arm,
                sample,
                databases[arm.input],
                replay_root,
                ledger,
                prices,
                counter,
                None,
                summary.get("through"),
            )
        except ReplayMissing as error:
            if not summary.get("stopped_by"):
                problems.append(
                    f"{arm_id}: replay needed an unjournaled prompt: {error}"
                )
        if _descriptions(target / DESCRIPTIONS_FILE) != _descriptions(
            source / DESCRIPTIONS_FILE
        ):
            problems.append(
                f"{arm_id}: replayed descriptions differ from the stored ones"
            )
    return problems


def answers(directory: Path) -> dict[str, str]:
    """Last answer holding a valid verdict for every key of a grading journal."""
    found: dict[str, str] = {}
    if not (directory / JOURNAL_FILE).exists():
        return found
    for start, finish in CallJournal(directory).calls():
        text = finish.get("text") if finish else None
        if isinstance(text, str) and is_verdict(text):
            found[start["key"]] = text
    return found


def outcome_problems(run_root: Path) -> list[str]:
    """Outcomes that the journaled answers do not reproduce."""
    directory = grading_directory(run_root)
    settings = read_json(directory / SETTINGS_FILE)
    known = answers(directory / "first_pass") | answers(directory / "reviewer")
    problems = []
    for stored in read_jsonl(directory / OUTCOMES_FILE):
        item = stored["item"]
        rebuilt = outcome_from_answers(
            item,
            known,
            settings["first_pass_votes"],
            settings["escalation_votes"],
            audited(item, settings["audit_fraction"], settings["audit_seed"]),
        ).as_record()
        for field in ("final", "flagged", "audited", "disputed"):
            if rebuilt[field] != stored[field]:
                problems.append(
                    f"{item}: {field} is {stored[field]}, answers give {rebuilt[field]}"
                )
    return problems


def expected_packet(
    item: Mapping[str, Any],
    export: Export,
    packet: PacketSettings,
    seeds: Mapping[str, Any],
) -> str | None:
    """The packet a grader should have been shown for an item."""
    seed = seeds.get(item["description"])
    if seed is not None and seed["name"] not in export.constants:
        return seed_packet(seed)
    if item["name"] in export.constants:
        return build_packet(item["name"], export, packet).text
    return None


def prompt_problems(run_root: Path, export: Export) -> list[str]:
    """Grading prompts that are not the rubric, the packet and the description."""
    directory = grading_directory(run_root)
    settings = read_json(directory / SETTINGS_FILE)
    packet = PacketSettings(**settings["packet"])
    seeds = {}
    for seed in load_seeds():
        seeds[seed["faithful"]] = seeds[seed["seeded"]] = seed
    expected: dict[str, str] = {}
    problems = []
    for item in read_jsonl(directory / ITEMS_FILE):
        shown = expected_packet(item, export, packet, seeds)
        if shown is None or sha256_text(shown) != item["packet_sha256"]:
            problems.append(f"{item['item']}: packet does not match the reference")
            continue
        for stage, name in STAGE_TEMPLATES.items():
            prompt = render(template(name), shown, item["description"])
            expected[f"{stage}:{item['item']}"] = sha256_text(prompt)
    for stage in ("first_pass", "reviewer"):
        if not (directory / stage / JOURNAL_FILE).exists():
            continue
        for start, _ in CallJournal(directory / stage).calls():
            prefix = start["key"].rsplit(":", 1)[0]
            if expected.get(prefix) != start["prompt_sha256"]:
                problems.append(
                    f"{start['key']}: prompt is not the expected grading prompt"
                )
    return problems


def run_audit(
    run_root: Path,
    prices: Prices,
    tiers: TiersConfig,
    counter: Callable[[str], int],
    databases: Mapping[str, Path] | None = None,
    export: Export | None = None,
) -> dict[str, Any]:
    """Run every check, write ``audit.json`` and return it."""
    sample = load_sample(run_root)
    checks = [check("sample digest", [])]
    if databases:
        recorded = read_json(run_root / "sample.json")["frame"]["databases"]
        given = database_digests(databases)
        mismatched = [k for k, v in given.items() if k in recorded and recorded[k] != v]
        checks.append(check("database digests", [f"{k} differs" for k in mismatched]))
    checks.append(
        check(
            "journal prompts",
            [p for j in all_journals(run_root) for p in journal_problems(j)],
        )
    )
    if databases:
        replayed = asyncio.run(replay_problems(run_root, databases, prices, counter))
        checks.append(check("generation replay", replayed))
    else:
        checks.append(check("generation replay", [], skipped="no databases given"))
    graded = (grading_directory(run_root) / OUTCOMES_FILE).exists()
    checks.append(
        check("grading outcomes", outcome_problems(run_root))
        if graded
        else check("grading outcomes", [], skipped="not graded")
    )
    if graded and export is not None:
        checks.append(check("grading prompts", prompt_problems(run_root, export)))
    else:
        checks.append(
            check("grading prompts", [], skipped="no reference or not graded")
        )
    checks.append(
        check("analysis", _analysis_problems(run_root, sample, prices, tiers))
    )
    result = {"ok": all(c["ok"] is not False for c in checks), "checks": checks}
    write_json(run_root / AUDIT_FILE, result)
    return result


def _analysis_problems(
    run_root: Path, sample: Any, prices: Prices, tiers: TiersConfig
) -> list[str]:
    """Whether recomputing the analysis gives the stored one."""
    path = run_root / ANALYSIS_FILE
    if not path.exists():
        return ["no stored analysis"]
    recomputed = analyze(run_root, sample, prices, tiers, write=False)
    stored = read_json(path)
    recomputed_json = read_back(recomputed)
    if sha256_json(recomputed_json) != sha256_json(stored):
        changed = sorted(k for k in stored if stored.get(k) != recomputed_json.get(k))
        return [f"recomputed analysis differs in {changed}"]
    return []


def read_back(value: Any) -> Any:
    """A value as it reads back from JSON, so tuples compare equal to lists."""
    return json.loads(json.dumps(value))
