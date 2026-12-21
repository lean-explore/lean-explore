"""Tests for updating an extraction database in place."""

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract import update
from lean_explore.extract.docgen.parser import Extraction
from lean_explore.extract.update import update_declarations
from lean_explore.extract.versions import PROMPT_KEY
from lean_explore.models import InformalizationInput, StatementContext
from tests.extract.builders import (
    describe,
    load_by_name,
)
from tests.extract.update_builders import (
    VERSIONS,
    described_database,
    parsed,
    stored,
    stored_names,
    stored_state,
)


async def test_unchanged_declarations_keep_everything(tmp_path, previous_runs, sources):
    """Rows that still match keep their id, description and fingerprint."""
    engine = await described_database(
        tmp_path, [stored("A"), stored("B")], previous_runs
    )
    before = await load_by_name(engine)
    sources["declarations"] = [parsed("A"), parsed("B")]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert summary == update.UpdateSummary(parsed=True)
    assert {name: row.id for name, row in after.items()} == {
        name: row.id for name, row in before.items()
    }
    assert after["A"].informalization == describe("A")
    assert await stored_names(engine, InformalizationInput) == {"A", "B"}
    await engine.dispose()


async def test_added_changed_and_removed(tmp_path, previous_runs, sources):
    """New rows are inserted, gone ones deleted, and a moved one replaced."""
    engine = await described_database(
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
    assert await stored_names(engine, InformalizationInput) == {"A", "B"}
    await engine.dispose()


async def test_statement_contexts_follow_the_sources(tmp_path, previous_runs, sources):
    """Contexts are added, replaced and dropped with the parsed declarations."""
    engine = await described_database(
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
    """Rows of a package that was not parsed are not deleted."""
    rows = [stored("A"), stored("F", module="FLT.Basic"), stored("Gone")]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [parsed("A")]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert set(after) == {"A", "F"}
    assert after["F"].informalization == describe("F")
    assert summary.removed == 1
    await engine.dispose()


async def test_package_read_to_nothing_is_refused(tmp_path, previous_runs, sources):
    """A fetched package with no declarations is taken for a broken checkout."""
    rows = [stored("A"), stored("F", module="FLT.Basic")]
    engine = await described_database(tmp_path, rows, previous_runs)
    sources["declarations"] = [parsed("A")]
    sources["versions"] = VERSIONS | {"flt": "bbb"}

    with pytest.raises(update.UpdateRefusedError, match="flt"):
        await update_declarations(engine)

    assert set(await load_by_name(engine)) == {"A", "F"}
    assert await stored_state(engine) == {}
    await engine.dispose()


async def test_package_without_its_dependency_is_refused(
    tmp_path, previous_runs, sources
):
    """A package cannot resolve references to one whose sources are missing."""
    engine = await described_database(tmp_path, [stored("A")], previous_runs)
    sources["declarations"] = [parsed("A")]
    sources["versions"] = {"mathlib": "aaa", PROMPT_KEY: "3"}

    with pytest.raises(update.UpdateRefusedError, match="lean, batteries.*mathlib"):
        await update_declarations(engine)

    await engine.dispose()


async def test_declaration_that_moved_to_another_package_follows_it(
    tmp_path, previous_runs, sources
):
    """A name is matched wherever it is now declared, and keeps its id."""
    engine = await described_database(
        tmp_path, [stored("A"), stored("M")], previous_runs
    )
    before = await load_by_name(engine)
    sources["declarations"] = [parsed("A"), parsed("M", module="FLT.Basic")]

    summary = await update_declarations(engine)

    after = await load_by_name(engine)
    assert (summary.changed, summary.added, summary.removed) == (1, 0, 0)
    assert after["M"].module == "FLT.Basic"
    assert after["M"].id == before["M"].id
    await engine.dispose()


async def test_id_of_a_deleted_declaration_is_not_given_out_again(
    tmp_path, previous_runs, sources
):
    """A new declaration never takes the id another one had."""
    engine = await described_database(
        tmp_path, [stored("A"), stored("Last")], previous_runs
    )
    last_id = (await load_by_name(engine))["Last"].id
    sources["declarations"] = [parsed("A")]
    await update_declarations(engine)
    sources["declarations"] = [parsed("A"), parsed("New")]
    sources["versions"] = VERSIONS | {"mathlib": "ccc"}

    await update_declarations(engine)

    assert (await load_by_name(engine))["New"].id == last_id + 1
    assert (await stored_state(engine))[update.NEXT_ID_KEY] == str(last_id + 2)
    await engine.dispose()


def _write_indices(directory) -> None:
    for name in update.INDEX_FILES:
        if name.startswith("bm25_name") or name == "text_index":
            (directory / name).mkdir()
            (directory / name / "data.npy").write_text("x")
        else:
            (directory / name).write_text("x")


@pytest.mark.parametrize(
    ("change", "removed"),
    [("none", False), ("link", False), ("added", True), ("stale", True)],
)
async def test_indices_are_removed_when_they_no_longer_match(
    tmp_path, previous_runs, sources, change, removed
):
    """Indices go when declarations or descriptions came or went."""
    engine = await described_database(tmp_path, [stored("A")], previous_runs)
    directory = tmp_path / "run"
    _write_indices(directory)
    sources["declarations"] = {
        "none": [parsed("A")],
        "link": [parsed("A", source_link="https://example.com/ccc/A")],
        "added": [parsed("A"), parsed("B")],
        "stale": [parsed("A", source_text="def A := 1")],
    }[change]

    await update_declarations(engine, index_directory=directory)

    left = [name for name in update.INDEX_FILES if (directory / name).exists()]
    assert left == ([] if removed else list(update.INDEX_FILES))
    assert (directory / "lean_explore.db").exists()
    await engine.dispose()


@pytest.mark.parametrize(
    "fields",
    [
        {"docstring": "Another docstring."},
        {"dependencies": ["B"]},
        {"source_text": "theorem A : True := by trivial"},
    ],
)
async def test_text_index_is_removed_when_only_its_inputs_changed(
    tmp_path, previous_runs, sources, fields
):
    """A change that keeps the description still outdates the text index."""
    engine = await described_database(tmp_path, [stored("A")], previous_runs)
    directory = tmp_path / "run"
    _write_indices(directory)
    sources["declarations"] = [parsed("A", **fields)]

    summary = await update_declarations(engine, index_directory=directory)

    left = [name for name in update.INDEX_FILES if (directory / name).exists()]
    if summary.stale:
        assert left == []
    else:
        assert summary.reindexed == 1
        assert left == [name for name in update.INDEX_FILES if name != "text_index"]
    await engine.dispose()


async def test_nothing_is_parsed_when_no_package_moved(
    tmp_path, previous_runs, sources
):
    """A second update at the same commits is skipped; a new commit is not."""
    engine = await described_database(tmp_path, [stored("A")], previous_runs)
    sources["declarations"] = [parsed("A")]

    first = await update_declarations(engine)
    second = await update_declarations(engine)
    sources["versions"] = VERSIONS | {"mathlib": "ccc"}
    third = await update_declarations(engine)

    assert (first.skipped, second.skipped, third.skipped) == (False, True, False)
    assert sources["parses"] == 2
    assert await stored_state(engine) == sources["versions"] | {update.NEXT_ID_KEY: "2"}
    await engine.dispose()


async def test_new_prompt_version_checks_descriptions_without_parsing(
    tmp_path, previous_runs, monkeypatch
):
    """At unchanged commits a new prompt version clears what it outdates."""
    from lean_explore.extract.informalize import prompt

    engine = await described_database(tmp_path, [stored("A")], previous_runs)
    parses = []
    monkeypatch.setattr(
        update,
        "extract_all_packages",
        lambda root: parses.append(1) or Extraction([parsed("A")]),
    )
    monkeypatch.setattr(update, "incomplete_checkouts", lambda *_: {})
    monkeypatch.setattr(
        update,
        "current_versions",
        lambda root: VERSIONS | {PROMPT_KEY: prompt.PROMPT_VERSION},
    )
    await update_declarations(engine)
    next_id = (await stored_state(engine))[update.NEXT_ID_KEY]
    monkeypatch.setattr(prompt, "PROMPT_VERSION", "next")
    _write_indices(tmp_path / "run")

    summary = await update_declarations(engine, index_directory=tmp_path / "run")

    state = await stored_state(engine)
    assert (summary.skipped, summary.stale, len(parses)) == (False, 1, 1)
    assert (await load_by_name(engine))["A"].informalization is None
    assert (state[PROMPT_KEY], state[update.NEXT_ID_KEY]) == ("next", next_id)
    assert not (tmp_path / "run" / "bm25_ids_map.json").exists()
    assert (await update_declarations(engine)).skipped
    await engine.dispose()


async def test_failed_update_changes_nothing(tmp_path, previous_runs, sources):
    """An error at the very end leaves rows, descriptions and state as they were."""
    engine = await described_database(
        tmp_path, [stored("A"), stored("Gone")], previous_runs
    )
    sources["declarations"] = [parsed("A"), parsed("Gone")]
    await update_declarations(engine)
    state = await stored_state(engine)
    sources["declarations"] = [parsed("A", source_text="def A := 1"), parsed("New")]
    sources["versions"] = VERSIONS | {"mathlib": "ccc"}

    def fail(directory):
        raise RuntimeError("disk full")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(update, "remove_search_indices", fail)
        with pytest.raises(RuntimeError, match="disk full"):
            await update_declarations(engine, index_directory=tmp_path)

    after = await load_by_name(engine)
    assert set(after) == {"A", "Gone"}
    assert after["A"].source_text == "def A := 0"
    assert after["A"].informalization == describe("A")
    assert await stored_state(engine) == state
    assert await stored_names(engine, InformalizationInput) == {"A", "Gone"}
    await engine.dispose()


async def test_incomplete_checkout_is_refused(tmp_path, previous_runs, sources):
    """A checkout that is not the whole commit is not read at all."""
    engine = await described_database(tmp_path, [stored("A")], previous_runs)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            update, "incomplete_checkouts", lambda *_: {"mathlib": "is sparse"}
        )
        with pytest.raises(update.UpdateRefusedError, match="mathlib"):
            await update_declarations(engine)

    assert sources["parses"] == 0
    assert await stored_state(engine) == {}
    await engine.dispose()
