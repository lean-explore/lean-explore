"""Tests for deciding which descriptions an update clears."""

import json

import sqlalchemy
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.update import update_declarations
from lean_explore.models import InformalizationInput
from tests.extract.builders import create_database, describe, load_by_name
from tests.extract.update_builders import (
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


async def test_changed_definition_clears_the_descriptions_that_quote_it(
    tmp_path, previous_runs, sources
):
    """A description made with a term's old definition is cleared."""
    rows = [stored("Base"), stored("User", dependencies=["Base"])]
    engine = await described_database(tmp_path, rows, previous_runs)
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


async def test_removed_quoted_definition_clears_the_description(
    tmp_path, previous_runs, sources
):
    """A description that quoted a definition that is gone is cleared."""
    rows = [stored("Base"), stored("User", dependencies=["Base"])]
    engine = await described_database(tmp_path, rows, previous_runs)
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
