"""Tests for sending grouped requests and storing what the model returns."""

import asyncio

import pytest
from rich.progress import Progress
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.generation import (
    InformalizationRun,
    RunProgress,
    Target,
    process_groups,
)
from lean_explore.extract.informalize.terms import TermIndex
from tests.extract.builders import (
    FakeTextGenerator,
    create_database,
    describe,
    load_by_name,
    make_declaration,
)


def _target(name: str, identifier: int = 1, **fields) -> Target:
    return Target(
        id=identifier, name=name, module="Test", statement=f"def {name} := 0", **fields
    )


def _run(generator, session=None, *, commit_batch_size=1000, concurrent=4):
    return InformalizationRun(
        session=session,
        generator=generator,
        terms=TermIndex({"Base": "def Base := 0"}, {"Base": 1}),
        semaphore=asyncio.Semaphore(concurrent),
        commit_batch_size=commit_batch_size,
    )


class TestTarget:
    """Tests for the cache key of a target."""

    def test_key_is_name_and_statement(self):
        """Without a note the statement alone identifies what was shown."""
        target = _target("Foo")

        assert target.statement_key == "def Foo := 0"
        assert target.cache_key == ("Foo", "def Foo := 0")

    def test_note_is_part_of_the_key(self):
        """Two names for one statement do not share a description."""
        target = _target("Foo", note="`Foo` is another name for `Bar`.")

        assert target.statement_key == (
            "`Foo` is another name for `Bar`.\n\ndef Foo := 0"
        )


class TestDescribe:
    """Tests for one request."""

    async def test_single_declaration_gets_the_trimmed_answer(self):
        """One declaration is asked for as a paragraph."""
        generator = FakeTextGenerator()

        described = await _run(generator).describe([_target("Foo")])

        assert described == {"Foo": describe("Foo")}
        assert "Output only this paragraph" in generator.prompts["Foo"]

    async def test_group_is_one_request_with_shared_terms(self):
        """Several declarations share one prompt and one term block."""
        generator = FakeTextGenerator()
        group = [
            _target("Foo", 1, dependencies=("Base",)),
            _target("Bar", 2, dependencies=("Base",)),
        ]

        described = await _run(generator).describe(group)

        assert described == {"Foo": describe("Foo"), "Bar": describe("Bar")}
        assert generator.requests == [("Foo", "Bar")]
        assert generator.prompts["Foo"].count("-- Base") == 1

    async def test_note_is_shown_to_the_model(self):
        """A generated declaration's note reaches the prompt."""
        generator = FakeTextGenerator()

        await _run(generator).describe([_target("Foo", note="Additive version.")])

        assert "Requested declaration: Additive version." in generator.prompts["Foo"]

    async def test_empty_answer_describes_nothing(self):
        """An empty answer leaves the declaration without a description."""
        generator = FakeTextGenerator(empty_for={"Foo"})

        assert await _run(generator).describe([_target("Foo")]) == {}

    async def test_failed_request_is_logged_and_skipped(self, caplog):
        """A provider error does not end the run."""

        class FailingGenerator:
            async def generate(self, prompt):
                raise RuntimeError("rate limited")

        described = await _run(FailingGenerator()).describe([_target("Foo")])

        assert described == {}
        assert "Request for Foo failed: rate limited" in caplog.text

    async def test_semaphore_limits_concurrent_requests(self):
        """No more requests run at once than the semaphore allows."""
        generator = FakeTextGenerator(delay=0.01)
        run = _run(generator, concurrent=2)

        await asyncio.gather(*(run.describe([_target(f"D{i}", i)]) for i in range(6)))

        assert generator.max_active == 2


class TestInformalize:
    """Tests for retrying what a grouped answer leaves out."""

    async def test_missing_names_are_asked_for_again_alone(self, caplog):
        """A name left out of a grouped answer gets its own request."""
        caplog.set_level("INFO")
        generator = FakeTextGenerator(omit_from_groups={"Bar"})
        group = [_target("Foo", 1), _target("Bar", 2)]

        results = await _run(generator).informalize(group)

        assert [r.informalization for r in results] == [
            describe("Foo"),
            describe("Bar"),
        ]
        assert generator.requests == [("Foo", "Bar"), ("Bar",)]
        assert "1 of 2 declarations missing from a grouped answer" in caplog.text

    async def test_declaration_without_any_answer_is_reported(self, caplog):
        """A declaration the model never describes has no informalization."""
        generator = FakeTextGenerator(empty_for={"Bar"})
        group = [_target("Foo", 1), _target("Bar", 2)]

        results = await _run(generator).informalize(group)

        assert [(r.declaration_id, r.informalization) for r in results] == [
            (1, describe("Foo")),
            (2, None),
        ]
        assert "No description for declaration Bar" in caplog.text

    async def test_single_request_is_not_retried(self):
        """A lone declaration with an empty answer is asked for once."""
        generator = FakeTextGenerator(empty_for={"Foo"})

        results = await _run(generator).informalize([_target("Foo")])

        assert results[0].informalization is None
        assert generator.requests == [("Foo",)]


class TestProcessGroups:
    """Tests for storing results."""

    async def _process(self, tmp_path, generator, names, *, commit_batch_size=1000):
        engine = await create_database(
            tmp_path / "lean_explore.db", [make_declaration(name) for name in names]
        )
        stored = await load_by_name(engine)
        groups = [[_target(name, stored[name].id)] for name in names]
        async with AsyncSession(engine, expire_on_commit=False) as session:
            run = _run(generator, session, commit_batch_size=commit_batch_size)
            processed = await process_groups(run, groups)
        stored = await load_by_name(engine)
        await engine.dispose()
        return processed, stored

    async def test_descriptions_are_stored(self, tmp_path):
        """Every description is written to its declaration."""
        processed, stored = await self._process(
            tmp_path, FakeTextGenerator(), ["A", "B", "C"]
        )

        assert processed == 3
        assert {n: d.informalization for n, d in stored.items()} == {
            name: describe(name) for name in "ABC"
        }

    async def test_commits_in_batches(self, tmp_path, caplog):
        """Results are committed whenever a batch fills up."""
        caplog.set_level("INFO")
        processed, stored = await self._process(
            tmp_path, FakeTextGenerator(), ["A", "B", "C"], commit_batch_size=2
        )

        assert processed == 3
        assert all(d.informalization for d in stored.values())
        assert "Committed batch of 2 updates" in caplog.text
        assert "Committed batch of 1 updates" in caplog.text

    async def test_undescribed_declarations_stay_unset(self, tmp_path):
        """A declaration without an answer is not counted or written."""
        processed, stored = await self._process(
            tmp_path, FakeTextGenerator(empty_for={"B"}), ["A", "B"]
        )

        assert processed == 1
        assert stored["B"].informalization is None

    async def test_run_that_describes_nothing_fails(self, tmp_path):
        """A provider that never answers is an error, not a quiet success."""
        with pytest.raises(RuntimeError, match="described none"):
            await self._process(
                tmp_path, FakeTextGenerator(empty_for={"A", "B"}), ["A", "B"]
            )

    async def test_no_groups_is_not_an_error(self):
        """With nothing to do the run reports zero."""
        assert await process_groups(_run(FakeTextGenerator()), []) == 0


def test_progress_counts_several_declarations_at_once():
    """A finished group advances both bars by its size."""
    with Progress() as progress:
        total = progress.add_task("total", total=10)
        batch = progress.add_task("batch", total=5)
        run_progress = RunProgress(progress, total, batch)

        run_progress.advance(3)
        assert progress.tasks[total].completed == 3
        assert progress.tasks[batch].completed == 3

        run_progress.reset_batch()
        assert progress.tasks[batch].completed == 0
