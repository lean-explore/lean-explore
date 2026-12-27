"""Tests for rewriting the long descriptions of a database."""

import asyncio
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from lean_explore.extract.informalize.structured import (
    Outcome,
    rewrite_long_descriptions,
)
from lean_explore.extract.informalize.structured.library import Library
from lean_explore.extract.informalize.structured.material import gather_material
from lean_explore.models import InformalizationInput, StatementContext
from lean_explore.util.openrouter_spending import LIMIT_VARIABLE
from lean_explore.util.text_generation import OpenRouterGenerator
from tests.extract.builders import (
    create_database,
    llm_response,
    load_by_name,
    make_declaration,
)
from tests.extract.informalize.structured.helpers import (
    DESCRIPTION,
    DRAFT,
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


class PricedRewriter:
    """An OpenRouter client whose every answer costs ten cents."""

    def __init__(self):
        """Start with no requests."""
        self.model = FakeRewriter()
        self.asked: list[dict] = []

    @property
    def sent(self) -> int:
        """How many requests were paid for."""
        return len(self.asked)

    async def generate(self, **request):
        """Answer one request."""
        self.asked.append(request)
        answer = await self.model.generate(request["messages"][0]["content"])
        response = llm_response(answer)
        response.usage = SimpleNamespace(cost=0.1)
        return response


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
    unsettled = {"check": [FAULT], "repair": [DRAFT]}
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


async def test_an_outage_ends_a_run(tmp_path):
    """Each description costs a wait, and a build waits for the run."""
    rows = [
        make_declaration(f"d{number}", informalization=DESCRIPTION)
        for number in range(30)
    ]
    engine = await create_database(tmp_path / "many.db", rows)
    done = await rewrite_long_descriptions(
        engine, FakeRewriter(write=[None]), max_concurrent=1
    )
    await engine.dispose()
    assert done.outcomes == {Outcome.UNANSWERED: 20} and done.left == 10
    assert done.failure == "The provider does not answer"


async def test_a_good_answer_during_the_test_of_a_provider_counts(tmp_path):
    """The provider recovered while the test request was failing."""

    class Recovering(FakeRewriter):
        good = asyncio.Event()

        async def generate(self, prompt):
            if prompt == "Answer with the word yes.":
                self.good.set()
                await asyncio.sleep(0.5)
                return None
            if "d00" in prompt or self.good.is_set():
                await self.good.wait()
                return await super().generate(prompt)
            return None

    rows = [
        make_declaration(
            f"d{number:02}",
            informalization=DESCRIPTION,
            source_text=f"theorem d{number:02} : True",
        )
        for number in range(30)
    ]
    engine = await create_database(tmp_path / "many.db", rows)
    done = await rewrite_long_descriptions(engine, Recovering(), max_concurrent=2)
    await engine.dispose()
    assert done.outcomes == {Outcome.UNANSWERED: 20, Outcome.REWRITTEN: 10}
    assert done.failure is None


async def test_failures_of_a_provider_that_works_do_not_end_a_run(tmp_path):
    """Quick failures can come in a row while good answers take their time."""

    class Moody(FakeRewriter):
        async def generate(self, prompt):
            if prompt == "Answer with the word yes.":
                return "yes"
            return await super().generate(prompt)

    rows = [
        make_declaration(f"d{number:02}", informalization=DESCRIPTION)
        for number in range(30)
    ]
    engine = await create_database(tmp_path / "many.db", rows)
    model = Moody(write=[None] * 75 + [DRAFT])
    done = await rewrite_long_descriptions(engine, model, max_concurrent=1)
    await engine.dispose()
    assert done.outcomes == {Outcome.UNANSWERED: 25, Outcome.REWRITTEN: 5}
    assert done.failure is None


@pytest.mark.parametrize("answer", [DRAFT, "<entry 1><keep/></entry>"])
async def test_a_declaration_that_changes_meanwhile_keeps_its_new_text(engine, answer):
    """The answer is about what the declaration was, and settles nothing."""

    class Slow(FakeRewriter):
        async def generate(self, prompt):
            async with engine.begin() as connection:
                await connection.execute(
                    text("UPDATE declarations SET source_text = 'new'")
                )
            return await super().generate(prompt)

    names = {"Orbit.first"}
    await rewrite_long_descriptions(engine, Slow(write=[answer]), names=names)
    assert (await descriptions(engine))["Orbit.first"] == DESCRIPTION
    done = await rewrite_long_descriptions(engine, FakeRewriter(), names=names)
    assert done.outcomes == {Outcome.REWRITTEN: 1}


async def test_a_text_that_cannot_be_stored_ends_a_run(engine):
    """Going on would pay for more of them."""
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "CREATE TRIGGER full BEFORE UPDATE ON declarations "
                "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
            )
        )
    model = FakeRewriter()
    done = await rewrite_long_descriptions(engine, model, max_concurrent=1)
    assert "disk full" in done.failure and done.left == 2
    assert model.asked.count("write") == 1


async def test_no_answer_leaves_the_description_for_another_run(engine):
    """An outage settles nothing."""
    done = await rewrite_long_descriptions(engine, FakeRewriter(write=[None]))
    assert done.outcomes == {Outcome.UNANSWERED: 2}
    done = await rewrite_long_descriptions(engine, FakeRewriter())
    assert done.outcomes == {Outcome.REWRITTEN: 2}


async def test_the_spending_limit_ends_a_run_and_keeps_what_is_done(
    engine, monkeypatch
):
    """Writer and comparer share one limit, with what was spent before."""
    monkeypatch.setenv(LIMIT_VARIABLE, "0.65")
    client = PricedRewriter()
    generator = OpenRouterGenerator("some/model", "none", client=client)
    await generator.generate("What the first pass asks")
    done = await rewrite_long_descriptions(engine, generator, max_concurrent=1)
    # Seven requests at ten cents: one before, three for each description.
    assert done.outcomes == {Outcome.REWRITTEN: 2} and client.sent == 7
    assert generator.spending.dollars == pytest.approx(0.7)
    efforts = [request["extra_body"]["reasoning"]["effort"] for request in client.asked]
    assert sorted(efforts[1:4]) == ["low", "medium", "medium"]


async def test_the_limit_leaves_the_rest_for_another_run(engine, monkeypatch):
    """What was rewritten before is stored."""
    monkeypatch.setenv(LIMIT_VARIABLE, "0.25")
    generator = OpenRouterGenerator("some/model", client=PricedRewriter())
    done = await rewrite_long_descriptions(engine, generator, max_concurrent=1)
    assert done.outcomes == {Outcome.REWRITTEN: 1} and done.left == 1
    assert "allows" in done.failure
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
