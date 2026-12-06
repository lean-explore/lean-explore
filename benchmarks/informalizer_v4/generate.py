"""Generate an arm's descriptions through the production informalization step.

For each arm the input database is copied, every declaration outside the
arm's targets is marked as already described, and production's
``informalize_declarations`` describes the rest. Targets are whole files for
the files design, and the production request groups that hold a sampled
declaration for the declarations design, so every graded declaration is asked
for in exactly the request a full run would send. The run's cache lookup is
pointed at an empty directory, so no earlier description is reused.

A resumed run starts again from a fresh copy and answers journaled prompts
from the journal, which reproduces the same groups and the same prompts.
"""

import json
import shutil
import sqlite3
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import create_async_engine

from benchmarks.informalizer_v4.calls import JournaledGenerator, Pricing
from benchmarks.informalizer_v4.common import write_json, write_jsonl
from benchmarks.informalizer_v4.config import Arm, Prices
from benchmarks.informalizer_v4.journal import CallJournal, Ledger
from benchmarks.informalizer_v4.population import (
    Row,
    context_targets,
    module_targets,
    read_rows,
)
from benchmarks.informalizer_v4.providers import requested_names
from benchmarks.informalizer_v4.sample import Sample
from lean_explore.config import Config
from lean_explore.extract._cache import discover_database_files
from lean_explore.extract.informalize.pipeline import informalize_declarations
from lean_explore.util.text_generation import ProviderConfigurationError, TextGenerator

OUTSIDE_SAMPLE = "[outside the benchmark sample]"
"""Placeholder description that keeps a declaration out of the run."""

DESCRIPTIONS_FILE = "descriptions.jsonl"
SUMMARY_FILE = "summary.json"
DIAGNOSTICS_FILE = "diagnostics.jsonl"


def arm_directory(run_root: Path, arm_id: str) -> Path:
    """Directory of one arm's journal, descriptions and working database."""
    return run_root / "generation" / arm_id


def arm_targets(
    sample: Sample, rows: list[Row], group_size: int, through: int | None
) -> tuple[list[str], list[str], list[str]]:
    """Return an arm's targets, the graded declarations, and those not stored.

    Args:
        sample: The frozen sample.
        rows: Rows of the arm's input database, in file order.
        group_size: The arm's declarations per request.
        through: Graded prefix to cover; None for the whole sample.

    Returns:
        Declarations to describe, graded declarations stored in this input,
        and graded declarations this input does not store.
    """
    stored = {row.name for row in rows}
    wanted = sample.all_graded(through)
    graded = [name for name in wanted if name in stored]
    missing = [name for name in wanted if name not in stored]
    if sample.design == "files":
        targets = module_targets(rows, sample.files)
    else:
        targets = context_targets(rows, graded, group_size)
    return targets, graded, missing


def prepare_database(source: Path, work: Path, targets: Collection[str]) -> None:
    """Copy an input database and leave only ``targets`` without a description."""
    work.parent.mkdir(parents=True, exist_ok=True)
    for stale in work.parent.glob(f"{work.name}*"):
        stale.unlink()
    shutil.copyfile(source, work)
    connection = sqlite3.connect(work)
    try:
        connection.execute("CREATE TEMP TABLE targets (name TEXT PRIMARY KEY)")
        connection.executemany(
            "INSERT OR IGNORE INTO targets VALUES (?)", ((name,) for name in targets)
        )
        connection.execute(
            "UPDATE declarations SET informalization = CASE WHEN name IN "
            "(SELECT name FROM targets) THEN NULL ELSE ? END",
            (OUTSIDE_SAMPLE,),
        )
        connection.commit()
    finally:
        connection.close()


@contextmanager
def isolated_cache(directory: Path) -> Iterator[None]:
    """Point production's description cache at an empty directory."""
    directory.mkdir(parents=True, exist_ok=True)
    saved = (Config.DATA_DIRECTORY, Config.CACHE_DIRECTORY)
    Config.DATA_DIRECTORY = Config.CACHE_DIRECTORY = directory
    try:
        if discover_database_files():
            raise RuntimeError(f"{directory} must hold no extraction database")
        yield
    finally:
        Config.DATA_DIRECTORY, Config.CACHE_DIRECTORY = saved


async def run_production(work: Path, arm: Arm, generator: TextGenerator) -> None:
    """Describe the undescribed declarations of ``work`` with production code."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{work}")
    try:
        with isolated_cache(work.parent / "empty-cache"):
            await informalize_declarations(
                engine,
                provider=arm.model.provider,
                model=arm.model.model,
                reasoning_effort=arm.model.reasoning_effort,
                group_size=arm.model.group_size,
                max_concurrent=arm.model.max_concurrent,
                generator=generator,
            )
    finally:
        await engine.dispose()


def read_descriptions(work: Path, names: Collection[str]) -> dict[str, str | None]:
    """Read the descriptions production stored for ``names``."""
    connection = sqlite3.connect(f"file:{work}?mode=ro", uri=True)
    try:
        stored = dict(
            connection.execute("SELECT name, informalization FROM declarations")
        )
    finally:
        connection.close()
    return {name: stored.get(name) for name in names}


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, noting keys that occur more than once."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            result.setdefault("\x00duplicates", []).append(key)
        result[key] = value
    return result


def answer_diagnostics(prompt: str, answer: str | None) -> dict[str, Any]:
    """Check that an answer returns exactly the requested names.

    Production keeps the valid descriptions of a grouped answer and asks
    again for the rest; this records what each answer got wrong.
    """
    names = requested_names(prompt)
    report: dict[str, Any] = {"requested": len(names)}
    if len(names) <= 1:
        report["empty"] = not (answer and answer.strip())
        return report
    text = answer or ""
    start, end = text.find("{"), text.rfind("}")
    try:
        value = json.loads(text[start : end + 1], object_pairs_hook=_object_pairs)
    except (json.JSONDecodeError, ValueError):
        return report | {"invalid_json": True, "missing": names}
    if not isinstance(value, dict):
        return report | {"invalid_json": True, "missing": names}
    duplicates = value.pop("\x00duplicates", [])
    valid = {k for k, v in value.items() if isinstance(v, str) and v.strip()}
    return report | {
        "missing": [name for name in names if name not in valid],
        "extra": sorted(set(value) - set(names)),
        "duplicates": duplicates,
    }


def journal_diagnostics(journal: CallJournal) -> list[dict[str, Any]]:
    """Diagnostics of every journaled generation call."""
    rows = []
    for start, finish in journal.calls():
        prompt = journal.prompt(start["prompt_sha256"])
        answer = finish.get("text") if finish else None
        check = answer_diagnostics(prompt, answer)
        check.update(
            call=start["call"],
            attempt=start["attempt"],
            error=finish.get("error") if finish else "no finish record",
            finish_reason=finish.get("finish_reason") if finish else None,
        )
        rows.append(check)
    return rows


async def generate_arm(
    arm: Arm,
    sample: Sample,
    database: Path,
    run_root: Path,
    ledger: Ledger,
    prices: Prices,
    counter: Callable[[str], int],
    build: Callable[[], TextGenerator] | None,
    through: int | None = None,
) -> dict[str, Any]:
    """Generate one arm and write its descriptions and summary.

    Args:
        arm: The arm.
        sample: The frozen sample.
        database: The arm's input database.
        run_root: Root of the run.
        ledger: The run's spending ledger.
        prices: Prices file.
        counter: Token counter for reservations.
        build: Creates the provider; None replays the journal only.
        through: Graded prefix to cover; None for the whole sample.

    Returns:
        The arm's summary.

    Raises:
        SpendCapReached: If a cap stopped the run; what was described is kept
            and the same command resumes it.
    """
    directory = arm_directory(run_root, arm.id)
    targets, graded, not_stored = arm_targets(
        sample, read_rows(database), arm.model.group_size, through
    )
    journal = CallJournal(directory)
    pricing = Pricing(prices.price(arm.model.price), arm.model, counter)
    generator = JournaledGenerator(
        build() if build else None,
        journal,
        ledger,
        arm.id,
        pricing,
        replay_only=build is None,
    )
    work = directory / "work" / "lean_explore.db"
    prepare_database(database, work, targets)
    failure: ProviderConfigurationError | None = None
    try:
        await run_production(work, arm, generator)
    except ProviderConfigurationError as error:
        failure = error
    finally:
        await generator.close()
    summary = _write_outputs(directory, arm, work, targets, graded, not_stored, journal)
    summary["stopped_by"] = repr(failure) if failure else None
    summary["sample_sha256"] = sample.sha256
    summary["through"] = through
    write_json(directory / SUMMARY_FILE, summary)
    if failure:
        raise failure
    return summary


def _write_outputs(
    directory: Path,
    arm: Arm,
    work: Path,
    targets: list[str],
    graded: list[str],
    not_stored: list[str],
    journal: CallJournal,
) -> dict[str, Any]:
    """Write descriptions and diagnostics; return the summary counts."""
    descriptions = read_descriptions(work, targets)
    graded_set = set(graded)
    write_jsonl(
        directory / DESCRIPTIONS_FILE,
        (
            {"name": name, "description": text, "graded": name in graded_set}
            for name, text in descriptions.items()
        ),
    )
    diagnostics = journal_diagnostics(journal)
    write_jsonl(directory / DIAGNOSTICS_FILE, diagnostics)
    missing = [name for name in graded if not descriptions.get(name)]
    return {
        "arm": arm.id,
        "input": arm.input,
        "model_key": arm.model_key,
        "effort": arm.effort,
        "group_size": arm.model.group_size,
        "provider": arm.model.provider,
        "model": arm.model.model,
        "price": arm.model.price,
        "targets": len(targets),
        "described_targets": sum(1 for text in descriptions.values() if text),
        "graded": len(graded),
        "missing_graded": missing,
        "not_stored": not_stored,
        "calls": len(diagnostics),
        "answers_with_missing_names": sum(1 for d in diagnostics if d.get("missing")),
        "answers_with_extra_names": sum(1 for d in diagnostics if d.get("extra")),
        "answers_with_invalid_json": sum(
            1 for d in diagnostics if d.get("invalid_json")
        ),
        "failed_calls": sum(1 for d in diagnostics if d.get("error")),
    }


def load_descriptions(run_root: Path, arm_id: str) -> dict[str, str | None]:
    """Read an arm's descriptions of graded declarations."""
    path = arm_directory(run_root, arm_id) / DESCRIPTIONS_FILE
    descriptions: dict[str, str | None] = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                row = json.loads(line)
                if row["graded"]:
                    descriptions[row["name"]] = row["description"]
    return descriptions
