"""Tests for updating an extraction database in place."""

import json

import pytest
import sqlalchemy
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract import update
from lean_explore.extract.informalize.pipeline import informalize_declarations
from lean_explore.extract.types import Declaration
from lean_explore.extract.update import PROMPT_ENTRY, update_declarations
from lean_explore.models import InformalizationInput, PackageVersion, StatementContext
from tests.extract.builders import (
    FakeTextGenerator,
    create_database,
    describe,
    load_by_name,
    make_declaration,
)

VERSIONS = {"mathlib": "aaa", "flt": "bbb", PROMPT_ENTRY: "3"}


def parsed(name: str, module: str = "Mathlib.A", **fields) -> Declaration:
    """Build a declaration as extraction returns it."""
    values = {
        "docstring": None,
        "source_text": f"def {name} := 0",
        "source_link": f"https://example.com/aaa/{name}",
        "dependencies": None,
    }
    return Declaration(name=name, module=module, **(values | fields))


def stored(name: str, module: str = "Mathlib.A", **fields):
    """Build a stored row that matches ``parsed`` of the same name."""
    fields.setdefault("source_text", f"def {name} := 0")
    row = make_declaration(name, module=module, **fields)
    row.source_link = f"https://example.com/aaa/{name}"
    return row


@pytest.fixture
def sources(monkeypatch):
    """Set what the update finds: the parsed declarations and the versions."""
    found = {"declarations": [], "versions": dict(VERSIONS), "parses": 0}

    def extract(lean_root):
        found["parses"] += 1
        return list(found["declarations"])

    monkeypatch.setattr(update, "extract_all_packages", extract)
    monkeypatch.setattr(update, "current_versions", lambda root: found["versions"])
    return found


async def _database(tmp_path, rows, previous_runs):
    """Create a database whose described rows were described by the fake."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", rows)
    await informalize_declarations(engine, generator=FakeTextGenerator())
    return engine


async def _names(engine, model) -> set[str]:
    async with AsyncSession(engine) as session:
        return set((await session.execute(select(model.name))).scalars())


async def test_unchanged_declarations_keep_everything(tmp_path, previous_runs, sources):
    """Rows that still match keep their id, description and fingerprint."""
    engine = await _database(tmp_path, [stored("A"), stored("B")], previous_runs)
    before = await load_by_name(engine)
    sources["declarations"] = [parsed("A"), parsed("B")]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert summary == update.UpdateSummary()
    assert {name: row.id for name, row in after.items()} == {
        name: row.id for name, row in before.items()
    }
    assert after["A"].informalization == describe("A")
    assert await _names(engine, InformalizationInput) == {"A", "B"}
    await engine.dispose()


async def test_added_changed_and_removed(tmp_path, previous_runs, sources):
    """New rows are inserted, gone ones deleted, and a moved one replaced."""
    engine = await _database(
        tmp_path, [stored("A"), stored("B"), stored("Gone")], previous_runs
    )
    before = await load_by_name(engine)
    sources["declarations"] = [
        parsed("A", source_link="https://example.com/ccc/A"),
        parsed("B"),
        parsed("New", dependencies=["A"]),
    ]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert (summary.added, summary.changed, summary.removed) == (1, 1, 1)
    assert set(after) == {"A", "B", "New"}
    assert after["A"].id == before["A"].id
    assert after["A"].source_link == "https://example.com/ccc/A"
    # Only the link moved, so what the model was shown is the same.
    assert after["A"].informalization == describe("A")
    assert after["New"].dependencies == '["A"]'
    assert after["New"].informalization is None
    assert await _names(engine, InformalizationInput) == {"A", "B"}
    await engine.dispose()


async def test_changed_statement_clears_description_and_embedding(
    tmp_path, previous_runs, sources
):
    """A new statement loses its description, embedding and fingerprint."""
    rows = [stored("A", embedding=[1.0, 2.0]), stored("B", embedding=[3.0, 4.0])]
    engine = await _database(tmp_path, rows, previous_runs)
    sources["declarations"] = [parsed("A", source_text="def A := 1"), parsed("B")]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert (summary.changed, summary.stale) == (1, 1)
    assert after["A"].source_text == "def A := 1"
    assert after["A"].informalization is None
    assert after["A"].informalization_embedding is None
    assert after["B"].informalization == describe("B")
    assert after["B"].informalization_embedding == [3.0, 4.0]
    assert await _names(engine, InformalizationInput) == {"B"}
    await engine.dispose()


async def test_changed_definition_clears_the_descriptions_that_quote_it(
    tmp_path, previous_runs, sources
):
    """A description made with a term's old definition is cleared."""
    rows = [stored("Base"), stored("User", dependencies=["Base"])]
    engine = await _database(tmp_path, rows, previous_runs)
    sources["declarations"] = [
        parsed("Base", source_text="def Base := 1"),
        parsed("User", dependencies=["Base"]),
    ]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert summary.stale == 2
    assert after["User"].informalization is None
    await engine.dispose()


async def _quoted(engine) -> dict[str, str | None]:
    async with AsyncSession(engine) as session:
        rows = await session.execute(
            select(InformalizationInput.name, InformalizationInput.terms)
        )
        return {name: terms for name, terms in rows}


async def test_shift_in_which_terms_are_quoted_keeps_the_description(
    tmp_path, previous_runs, sources
):
    """A description is judged by the definitions it was shown, not today's.

    A prompt quotes the rarest fourteen of a declaration's terms. New uses
    of one of them elsewhere change which fourteen those are, though nothing
    that the description was made from has changed.
    """
    names = [f"T{i}" for i in range(15)]
    rows = [stored(name) for name in names]
    rows.append(stored("User", dependencies=names))
    engine = await _database(tmp_path, rows, previous_runs)
    before = json.loads((await _quoted(engine))["User"])
    crowd = [parsed(f"Crowd{i}", dependencies=[before[0]]) for i in range(5)]
    sources["declarations"] = [
        *(parsed(name) for name in names),
        parsed("User", dependencies=names),
        *crowd,
    ]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert len(before) == 14
    assert (summary.added, summary.stale) == (5, 0)
    assert after["User"].informalization == describe("User")
    assert json.loads((await _quoted(engine))["User"]) == before
    await engine.dispose()


async def test_removed_quoted_definition_clears_the_description(
    tmp_path, previous_runs, sources
):
    """A description that quoted a definition that is gone is cleared."""
    rows = [stored("Base"), stored("User", dependencies=["Base"])]
    engine = await _database(tmp_path, rows, previous_runs)
    sources["declarations"] = [parsed("User")]

    summary = await update_declarations(engine)

    assert (summary.removed, summary.changed, summary.stale) == (1, 1, 1)
    assert (await load_by_name(engine))["User"].informalization is None
    await engine.dispose()


async def test_fingerprint_without_quoted_names_is_checked_and_completed(
    tmp_path, previous_runs, sources
):
    """An earlier fingerprint is compared with a prompt made now.

    When they agree the names that prompt quotes are recorded, so that the
    next update no longer depends on which names a prompt would quote.
    """
    rows = [stored("Base"), stored("User", dependencies=["Base"]), stored("Odd")]
    engine = await _database(tmp_path, rows, previous_runs)
    async with AsyncSession(engine) as session, session.begin():
        await session.execute(
            sqlalchemy.update(InformalizationInput).values(terms=None)
        )
        await session.execute(
            sqlalchemy.update(InformalizationInput)
            .where(InformalizationInput.name == "Odd")
            .values(fingerprint="made from something else")
        )
    sources["declarations"] = [
        parsed("Base"),
        parsed("User", dependencies=["Base"]),
        parsed("Odd"),
    ]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert summary.stale == 1
    assert after["Odd"].informalization is None
    assert after["User"].informalization == describe("User")
    assert await _quoted(engine) == {"Base": "[]", "User": '["Base"]'}
    await engine.dispose()


async def test_description_without_a_fingerprint_is_cleared(
    tmp_path, previous_runs, sources
):
    """What an unfingerprinted description was made from is unknown."""
    engine = await create_database(
        tmp_path / "run" / "lean_explore.db", [stored("A", informalization="Old.")]
    )
    sources["declarations"] = [parsed("A")]

    summary = await update_declarations(engine)

    assert summary.stale == 1
    assert (await load_by_name(engine))["A"].informalization is None
    await engine.dispose()


async def test_statement_contexts_follow_the_sources(tmp_path, previous_runs, sources):
    """Contexts are added, replaced and dropped with the parsed declarations."""
    engine = await _database(
        tmp_path, [stored("A"), stored("B"), stored("C")], previous_runs
    )
    sources["declarations"] = [
        parsed("A", statement_context="variable (n : Nat)\ndef A"),
        parsed("B", statement_context="def B", statement_note="alias"),
        parsed("C"),
    ]
    await update_declarations(engine)
    sources["declarations"] = [
        parsed("A", statement_context="variable (m : Nat)\ndef A"),
        parsed("B"),
        parsed("C"),
    ]
    sources["versions"] = VERSIONS | {"mathlib": "ccc"}

    summary = await update_declarations(engine)

    async with AsyncSession(engine) as session:
        contexts = {
            row.name: (row.context, row.note)
            for row in (await session.execute(select(StatementContext))).scalars()
        }
    assert contexts == {"A": ("variable (m : Nat)\ndef A", None)}
    assert summary.changed == 0
    await engine.dispose()


async def test_package_without_sources_keeps_its_rows(tmp_path, previous_runs, sources):
    """Rows of a package that was not parsed are neither deleted nor replaced."""
    rows = [stored("A"), stored("F", module="FLT.Basic"), stored("Gone")]
    engine = await _database(tmp_path, rows, previous_runs)
    sources["declarations"] = [parsed("A"), parsed("F", source_text="def F := 9")]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert set(after) == {"A", "F"}
    assert after["F"].source_text == "def F := 0"
    assert after["F"].informalization == describe("F")
    assert (summary.changed, summary.removed) == (0, 1)
    await engine.dispose()


async def test_nothing_is_parsed_when_no_package_moved(
    tmp_path, previous_runs, sources
):
    """A second update at the same commits is skipped; a new commit is not."""
    engine = await _database(tmp_path, [stored("A")], previous_runs)
    sources["declarations"] = [parsed("A")]

    first = await update_declarations(engine)
    second = await update_declarations(engine)
    sources["versions"] = VERSIONS | {"mathlib": "ccc"}
    third = await update_declarations(engine)

    assert (first.skipped, second.skipped, third.skipped) == (False, True, False)
    assert sources["parses"] == 2
    async with AsyncSession(engine) as session:
        recorded = {
            row.package: row.commit
            for row in (await session.execute(select(PackageVersion))).scalars()
        }
    assert recorded == sources["versions"]
    await engine.dispose()


async def test_new_prompt_version_is_not_skipped(tmp_path, previous_runs, sources):
    """A new prompt version brings about an update at unchanged commits."""
    engine = await _database(tmp_path, [stored("A")], previous_runs)
    sources["declarations"] = [parsed("A")]
    await update_declarations(engine)
    sources["versions"] = VERSIONS | {PROMPT_ENTRY: "4"}

    assert not (await update_declarations(engine)).skipped
    await engine.dispose()


async def test_failed_update_changes_nothing(tmp_path, previous_runs, sources):
    """An error part-way leaves the rows and versions as they were."""
    engine = await _database(tmp_path, [stored("A"), stored("Gone")], previous_runs)
    sources["declarations"] = [parsed("A", source_text="def A := 1")]

    async def fail(session, versions):
        raise RuntimeError("disk full")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(update, "_record_versions", fail)
        with pytest.raises(RuntimeError, match="disk full"):
            await update_declarations(engine)

    after = await load_by_name(engine)
    assert set(after) == {"A", "Gone"}
    assert after["A"].source_text == "def A := 0"
    assert after["A"].informalization == describe("A")
    await engine.dispose()


def test_current_versions_reads_fetched_source_packages(tmp_path, monkeypatch):
    """Only packages with a checkout have a commit; the prompt always does."""
    (tmp_path / "mathlib" / "source" / ".git").mkdir(parents=True)
    monkeypatch.setattr(update, "read_commit", lambda directory: "abc123")

    versions = update.current_versions(tmp_path)

    assert versions == {
        "mathlib": "abc123",
        PROMPT_ENTRY: update.PROMPT_VERSION,
    }
