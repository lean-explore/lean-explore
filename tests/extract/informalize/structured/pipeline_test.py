"""Tests for rewriting the long descriptions of a database."""

import pytest
from sqlalchemy import text

from lean_explore.extract.informalize.structured import (
    Outcome,
    rewrite_long_descriptions,
)
from lean_explore.extract.informalize.structured.library import Library
from lean_explore.extract.informalize.structured.material import gather_material
from lean_explore.models import InformalizationInput, StatementContext
from lean_explore.util.openrouter_spending import Spending
from lean_explore.util.text_generation import ProviderConfigurationError
from tests.extract.builders import create_database, load_by_name, make_declaration
from tests.extract.informalize.structured.helpers import (
    DESCRIPTION,
    FAULT,
    REWRITTEN,
    FakeRewriter,
)


def declarations() -> list:
    """Two long descriptions, a short one, one in the new form, and none."""
    code = "theorem {} (X : Type) (h : Flow.Minimal X) : Dense X := by\n  simp"
    texts = {
        "Orbit.first": DESCRIPTION,
        "Orbit.second": DESCRIPTION,
        "Orbit.short": "**Short.** Every orbit is dense.",
        "Orbit.done": f"{REWRITTEN}\n- {'It is minimal. ' * 40}",
        "Orbit.none": None,
    }
    return [
        make_declaration(
            name,
            informalization=description,
            source_text=code.format(name),
            dependencies=["Dense"],
        )
        for name, description in texts.items()
    ] + [
        make_declaration(
            "Dense",
            informalization="**Dense set.** Its closure is everything.",
            docstring="A dense set.",
            source_text="def Dense (s : Set X) := closure s = univ",
        ),
        make_declaration(
            "Flow.Minimal", source_text="structure Minimal where\n  dense : True"
        ),
    ]


@pytest.fixture
async def engine(tmp_path):
    """A database with these declarations."""
    engine = await create_database(tmp_path / "lean_explore.db", declarations())
    yield engine
    await engine.dispose()


async def descriptions(engine) -> dict[str, str | None]:
    """Return every description by name."""
    return {
        name: declaration.informalization
        for name, declaration in (await load_by_name(engine)).items()
    }


async def test_only_long_paragraphs_are_rewritten(engine):
    """A second run finds nothing left to do."""
    before = await descriptions(engine)
    done = await rewrite_long_descriptions(engine, FakeRewriter())
    assert done.outcomes == {Outcome.REWRITTEN: 2} and done.left == 0
    changed = {"Orbit.first": REWRITTEN, "Orbit.second": REWRITTEN}
    assert await descriptions(engine) == before | changed
    model = FakeRewriter()
    await rewrite_long_descriptions(engine, model)
    assert model.asked == []


async def test_named_declarations_and_a_limit_restrict_a_run(engine):
    """The nightly run names what it has just described."""
    names = {"Orbit.second", "Orbit.short"}
    await rewrite_long_descriptions(engine, FakeRewriter(), names=names)
    assert (await descriptions(engine))["Orbit.first"] == DESCRIPTION
    done = await rewrite_long_descriptions(engine, FakeRewriter(), limit=1)
    assert done.outcomes == {Outcome.REWRITTEN: 1}
    assert (await descriptions(engine))["Orbit.first"] == REWRITTEN


async def test_a_paragraph_that_stays_is_asked_for_again_once_it_changes(engine):
    """What could not be settled is not paid for every time."""
    unsettled = {"check": [FAULT], "repair": [None]}
    done = await rewrite_long_descriptions(engine, FakeRewriter(**unsettled))
    assert done.outcomes == {Outcome.UNSETTLED: 2}
    assert (await descriptions(engine))["Orbit.first"] == DESCRIPTION
    done = await rewrite_long_descriptions(engine, FakeRewriter())
    assert not done.outcomes
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE declarations SET informalization = informalization || 'New.' "
                "WHERE name = 'Orbit.first'"
            )
        )
    done = await rewrite_long_descriptions(engine, FakeRewriter())
    assert done.outcomes == {Outcome.REWRITTEN: 1}


async def test_no_answer_leaves_the_description_for_another_run(engine):
    """An outage settles nothing."""
    done = await rewrite_long_descriptions(engine, FakeRewriter(write=[None]))
    assert done.outcomes == {Outcome.UNANSWERED: 2}
    done = await rewrite_long_descriptions(engine, FakeRewriter())
    assert done.outcomes == {Outcome.REWRITTEN: 2}


async def test_the_spending_limit_ends_a_run_and_keeps_what_is_done(engine):
    """What was rewritten before is stored, and the rest is left."""

    class Limited(FakeRewriter):
        spending = Spending(limit=1.0)

        async def generate(self, prompt):
            if len(self.prompts) == 3:
                raise ProviderConfigurationError("Spent $1.00")
            return await super().generate(prompt)

    done = await rewrite_long_descriptions(engine, Limited(), max_concurrent=1)
    assert done.outcomes == {Outcome.REWRITTEN: 1}
    assert (done.left, done.failure) == (1, "Spent $1.00")
    stored = await descriptions(engine)
    assert [stored["Orbit.first"], stored["Orbit.second"]] == [REWRITTEN, DESCRIPTION]


async def test_the_material_shows_what_a_declaration_rests_on(tmp_path):
    """Its context, quoted and named definitions, dependencies in words, notes."""
    context = "variable [TopologicalSpace X]\ntheorem Orbit.first : Dense X"
    rows = [
        *declarations(),
        StatementContext(name="Orbit.first", context=context, note="From to_additive"),
        InformalizationInput(name="Orbit.first", fingerprint="f", terms='["Dense"]'),
    ]
    engine = await create_database(tmp_path / "context.db", rows)
    async with engine.connect() as connection:
        library = await connection.run_sync(Library.load)
        found = await connection.run_sync(
            lambda sync: [
                gather_material(library, sync, name)
                for name in ("Orbit.first", "Orbit.second", "Orbit.none", "Gone")
            ]
        )
    await engine.dispose()
    first, second, undescribed, missing = found
    assert undescribed is None and missing is None
    assert "Note: From to_additive" in first.text and context in first.text
    assert "-- Dense\n/-- A dense set. -/\ndef Dense" in first.text
    assert "- Dense: **Dense set.** Its closure is everything." in first.text
    assert "says nothing about continuity of the operations" in first.text
    assert [row.kind for row in first.rows] == ["variable", "conclusion"]
    assert "-- Flow.Minimal\nstructure Minimal where" in second.text
    assert "simp" not in second.text
