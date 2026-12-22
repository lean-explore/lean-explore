"""Tests for deciding which descriptions an update clears."""

import json

import pytest
import sqlalchemy
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.substance import code_of
from lean_explore.extract.staleness import clear_stale_descriptions
from lean_explore.extract.update import update_declarations
from lean_explore.models import InformalizationInput
from tests.extract.builders import create_database, describe, load_by_name
from tests.extract.update_builders import (
    VERSIONS,
    described_database,
    parsed,
    stored,
    stored_names,
)


async def test_changed_statement_clears_description_and_embedding(
    tmp_path, previous_runs, sources
):
    """A new statement loses its description, embedding and fingerprint."""
    rows = [stored("A", embedding=[1.0, 2.0]), stored("B", embedding=[3.0, 4.0])]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [parsed("A", source_text="def A := 1"), parsed("B")]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert (summary.changed, summary.stale) == (1, 1)
    assert after["A"].source_text == "def A := 1"
    assert after["A"].informalization is None
    assert after["A"].informalization_embedding is None
    assert after["B"].informalization == describe("B")
    assert after["B"].informalization_embedding == [3.0, 4.0]
    assert await stored_names(engine, InformalizationInput) == {"B"}
    await engine.dispose()


async def test_changed_definition_clears_its_own_description_only(
    tmp_path, previous_runs, sources
):
    """A popular definition does not cost every description that quotes it."""
    rows = [stored("Base"), stored("User", dependencies=["Base"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [
        parsed("Base", source_text="def Base := 1"),
        parsed("User", dependencies=["Base"]),
    ]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert summary.stale == 1
    assert after["Base"].informalization is None
    assert after["User"].informalization == describe("User")
    async with AsyncSession(engine) as session, session.begin():
        assert await clear_stale_descriptions(session) == 0
    await engine.dispose()


async def _quoted(engine) -> dict[str, str | None]:
    async with AsyncSession(engine) as session:
        rows = await session.execute(
            select(InformalizationInput.name, InformalizationInput.terms)
        )
        return {name: terms for name, terms in rows}


async def _fingerprints(engine) -> dict[str, str]:
    async with AsyncSession(engine) as session:
        rows = await session.execute(
            select(InformalizationInput.name, InformalizationInput.fingerprint)
        )
        return {name: fingerprint for name, fingerprint in rows}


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
    engine = await described_database(tmp_path, rows, previous_runs)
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


async def test_removed_quoted_definition_keeps_the_description(
    tmp_path, previous_runs, sources
):
    """The definition that is gone is no longer recorded as quoted."""
    rows = [stored("Base"), stored("User", dependencies=["Base"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [parsed("User")]

    summary = await update_declarations(engine)

    assert (summary.removed, summary.changed, summary.stale) == (1, 1, 0)
    assert (await load_by_name(engine))["User"].informalization == describe("User")
    assert (await _quoted(engine))["User"] == "[]"
    await engine.dispose()


async def test_fingerprint_without_quoted_names_is_checked_and_completed(
    tmp_path, previous_runs, sources
):
    """An earlier fingerprint is compared with a prompt made now.

    When they agree the names that prompt quotes are recorded, so that the
    next update no longer depends on which names a prompt would quote.
    """
    rows = [stored("Base"), stored("User", dependencies=["Base"]), stored("Odd")]
    engine = await described_database(tmp_path, rows, previous_runs)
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


async def test_reference_that_now_means_something_else_clears_the_description(
    tmp_path, previous_runs, sources
):
    """The same text can refer to another declaration, as a notation can.

    Neither the statement's text nor the definition that was quoted has
    changed, but what the statement says has.
    """
    rows = [stored("A"), stored("B"), stored("User", dependencies=["A"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [
        parsed("A"),
        parsed("B"),
        parsed("User", dependencies=["B"]),
    ]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert summary.stale == 1
    assert after["User"].informalization is None
    assert after["A"].informalization == describe("A")
    await engine.dispose()


async def test_references_in_another_order_clear_the_description(
    tmp_path, previous_runs, sources
):
    """Two notations that swap meanings refer to the same pair, reversed."""
    rows = [stored("A"), stored("B"), stored("User", dependencies=["A", "B"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [
        parsed("A"),
        parsed("B"),
        parsed("User", dependencies=["B", "A"]),
    ]

    summary = await update_declarations(engine)

    assert (summary.changed, summary.stale) == (1, 1)
    await engine.dispose()


async def test_comments_and_spacing_keep_the_descriptions(
    tmp_path, previous_runs, sources
):
    """An edit that no description depends on costs none, now or later."""
    rows = [
        stored("Base", source_text="/-- Old words. -/\ndef Base := 0"),
        stored("User", source_text="def User := Base", dependencies=["Base"]),
    ]
    engine = await described_database(tmp_path, rows, previous_runs)
    before = await _fingerprints(engine)
    sources["declarations"] = [
        parsed("Base", source_text="/-- Old  words. -/\ndef Base :=\n  0 -- zero"),
        parsed("User", source_text="def User :=\n  Base", dependencies=["Base"]),
    ]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert (summary.changed, summary.stale) == (2, 0)
    assert after["User"].informalization == describe("User")
    assert after["User"].source_text == "def User :=\n  Base"
    renewed = await _fingerprints(engine)
    assert renewed["Base"] != before["Base"], "the new text is what is recorded"
    async with AsyncSession(engine) as session, session.begin():
        assert await clear_stale_descriptions(session) == 0
    await engine.dispose()


async def test_new_documentation_keeps_the_descriptions(
    tmp_path, previous_runs, sources
):
    """New words in a doc comment, or another ``open`` line, change no code."""
    old = "open Nat\n/-- - Old words. -/\ndef Base := 0"
    rows = [stored("Base", source_text=old), stored("User", dependencies=["Base"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    new = "open Nat Int\n/-- * New words. -/\ndef Base := 0"
    sources["declarations"] = [
        parsed("Base", source_text=new),
        parsed("User", dependencies=["Base"]),
    ]

    summary = await update_declarations(engine)

    assert (summary.changed, summary.stale) == (1, 0)
    await engine.dispose()


async def test_reference_that_is_indexed_now_keeps_the_description(
    tmp_path, previous_runs, sources
):
    """The same statement gains a reference when its target is indexed."""
    rows = [stored("A"), stored("User", dependencies=["A"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [
        parsed("A"),
        parsed("B"),
        parsed("User", dependencies=["B", "A"]),
    ]

    summary = await update_declarations(engine)

    assert (summary.added, summary.changed, summary.stale) == (1, 1, 0)
    await engine.dispose()


async def test_replacement_by_a_declaration_that_was_there_clears(
    tmp_path, previous_runs, sources
):
    """A notation can come to mean another declaration that is named already."""
    rows = [stored("A"), stored("B"), stored("User", dependencies=["A", "B"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [
        parsed("A"),
        parsed("B"),
        parsed("User", dependencies=["A"]),
    ]

    summary = await update_declarations(engine)

    assert summary.stale == 1
    assert (await load_by_name(engine))["User"].informalization is None
    await engine.dispose()


async def test_replacement_in_two_updates_clears(tmp_path, previous_runs, sources):
    """A reference that is added first and removed later was replaced too."""
    rows = [stored("A"), stored("User", dependencies=["A"])]
    engine = await described_database(tmp_path, rows, previous_runs)
    cleared = []
    for dependencies in (["A", "B"], ["B"]):
        sources["versions"] = VERSIONS | {"mathlib": f"commit{len(cleared)}"}
        sources["declarations"] = [
            parsed("A"),
            parsed("B"),
            parsed("User", dependencies=dependencies),
        ]
        cleared.append((await update_declarations(engine)).stale)

    assert cleared == [0, 1]
    await engine.dispose()


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("@[simp] theorem a : x[0] = 1", "@[simp, grind =]\ntheorem a : x[0] = 1"),
        ("theorem a : p", "@[to_additive (attr := simp) /-- [b] -/] theorem a : p"),
        ("open Nat\ndef a := 1 -- one", "open Nat Int\n/-- One. -/\ndef a :=\n  1"),
    ],
)
def test_what_does_not_change_a_statement_is_left_out(before, after):
    """Attributes, comments, ``open`` lines and spacing are not its code."""
    assert code_of(before) == code_of(after)


@pytest.mark.parametrize("after", ["theorem a : x[1] = 1", 'def a := "-- no"'])
def test_code_is_kept(after):
    """An index is no attribute, and a string holds no comment."""
    assert code_of(after) == after
