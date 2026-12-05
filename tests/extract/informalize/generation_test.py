"""Tests for sending grouped requests and storing what the model returns."""

import asyncio

import pytest
from rich.progress import Progress
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize import generation
from lean_explore.extract.informalize.generation import (
    InformalizationResult,
    InformalizationRun,
    ProviderUnavailableError,
    RunProgress,
    Target,
    process_groups,
    store_informalizations,
)
from lean_explore.extract.informalize.terms import Term
from lean_explore.models import InformalizationInput
from lean_explore.util.text_generation import ProviderConfigurationError
from tests.extract.builders import (
    FakeTextGenerator,
    create_database,
    describe,
    load_by_name,
    make_declaration,
)


def _target(name: str, identifier: int = 1, **fields) -> Target:
    return Target(
        id=identifier,
        name=name,
        module="Test",
        statement=f"def {name} := 0",
        fingerprint=f"print-{name}",
        **fields,
    )


BASE = Term("Base", "def Base := 0")


def _run(generator, session=None, *, commit_batch_size=1000, concurrent=4):
    return InformalizationRun(
        session=session,
        generator=generator,
        max_concurrent=concurrent,
        commit_batch_size=commit_batch_size,
    )


class FailingGenerator:
    """A model whose every request raises."""

    def __init__(self, error: Exception):
        """Remember what to raise."""
        self.error = error
        self.calls = 0

    async def generate(self, prompt):
        """Fail the request."""
        self.calls += 1
        raise self.error


def test_cache_key_is_name_and_fingerprint():
    """An earlier description matches on what the model was shown."""
    assert _target("Foo").cache_key == ("Foo", "print-Foo")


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
        group = [_target("Foo", 1, terms=(BASE,)), _target("Bar", 2, terms=(BASE,))]

        described = await _run(generator).describe(group)

        assert described == {"Foo": describe("Foo"), "Bar": describe("Bar")}
        assert generator.requests == [("Foo", "Bar")]
        assert generator.prompts["Foo"].count("-- Base") == 1
        assert generator.prompts["Foo"].count("Terms it uses: Base") == 2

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
        """A provider error on one request does not end the run."""
        run = _run(FailingGenerator(RuntimeError("rate limited")))

        assert await run.describe([_target("Foo")]) == {}
        assert "Request for Foo failed: rate limited" in caplog.text

    async def test_configuration_error_ends_the_run(self):
        """A rejected credential is raised, not retried declaration by declaration."""
        generator = FailingGenerator(ProviderConfigurationError("bad key"))
        group = [_target("Foo", 1), _target("Bar", 2)]

        with pytest.raises(ProviderConfigurationError, match="bad key"):
            await _run(generator).informalize(group)

        assert generator.calls == 1

    async def test_requests_are_limited_and_prompts_built_inside_the_limit(self):
        """No more requests run, or prompts exist, than the limit allows."""
        generator = FakeTextGenerator(delay=0.01)
        run = _run(generator, concurrent=2)
        rendered = []
        original = generation.render_prompt

        def render(declarations, terms):
            rendered.append(generator.active)
            return original(declarations, terms)

        generation.render_prompt = render
        try:
            await asyncio.gather(
                *(run.describe([_target(f"D{i}", i)]) for i in range(6))
            )
        finally:
            generation.render_prompt = original

        assert generator.max_active == 2
        assert max(rendered) <= 1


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
        assert [r.fingerprint for r in results] == ["print-Foo", "print-Bar"]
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


class TestStartupCutoff:
    """Tests for giving up on a provider that never answers."""

    async def test_provider_that_never_answers_stops_early(self):
        """After the first few unanswered groups the run gives up."""
        generator = FailingGenerator(RuntimeError("down"))
        run = _run(generator)

        with pytest.raises(ProviderUnavailableError, match="first 4 requests"):
            for index in range(10):
                await run.informalize([_target(f"D{index}", index)])

        assert generator.calls == generation.MAX_INITIAL_FAILURES + 1

    async def test_failures_after_a_success_do_not_stop_the_run(self):
        """Once the provider has answered, later failures are only logged."""
        generator = FakeTextGenerator(empty_for={f"D{i}" for i in range(10)})
        run = _run(generator)

        await run.informalize([_target("Good")])
        for index in range(10):
            results = await run.informalize([_target(f"D{index}", index)])
            assert results[0].informalization is None

        assert (run.answered, run.unanswered) == (1, 10)

    async def test_a_group_and_its_retries_count_once(self):
        """A grouped failure with failed retries is one unanswered group."""
        run = _run(FakeTextGenerator(empty_for={"A", "B", "C"}))

        await run.informalize([_target("A", 1), _target("B", 2), _target("C", 3)])

        assert (run.answered, run.unanswered) == (0, 1)

    async def test_slow_success_among_fast_failures_keeps_the_run_going(self):
        """Groups in flight are left to finish before the provider is given up on."""

        class Mixed:
            def __init__(self):
                self.started = []

            async def generate(self, prompt):
                name = FakeTextGenerator.NAME_PATTERN.search(prompt).group(1)
                self.started.append(name)
                if name == "Slow":
                    await asyncio.sleep(0.05)
                    return "Text."
                return None

        generator = Mixed()
        run = _run(generator, concurrent=8)
        names = ["Slow"] + [f"F{i}" for i in range(6)]

        results = await asyncio.gather(
            *(run.informalize([_target(n, i)]) for i, n in enumerate(names))
        )
        later = await run.informalize([_target("After", 99)])

        assert results[0][0].informalization == "Text."
        assert later[0].informalization is None
        assert (run.answered, run.unanswered) == (1, 7)

    async def test_no_group_starts_while_the_provider_is_in_doubt(self):
        """After the threshold, a waiting group starts only once one is answered."""
        release = asyncio.Event()

        class Gated:
            def __init__(self):
                self.started = []

            async def generate(self, prompt):
                name = FakeTextGenerator.NAME_PATTERN.search(prompt).group(1)
                self.started.append(name)
                if name == "Slow":
                    await release.wait()
                    return "Text."
                return None

        generator = Gated()
        run = _run(generator, concurrent=8)
        first = [
            asyncio.create_task(run.informalize([_target(n, i)]))
            for i, n in enumerate(["Slow", "F0", "F1", "F2", "F3"])
        ]
        await asyncio.sleep(0.01)
        waiting = asyncio.create_task(run.informalize([_target("Next", 50)]))
        await asyncio.sleep(0.01)
        assert "Next" not in generator.started

        release.set()
        await asyncio.gather(*first, waiting)

        assert "Next" in generator.started


class TestFallbackOwnership:
    """Tests for single-name retries not outliving a failed run."""

    async def test_failed_retry_cancels_its_siblings(self):
        """When one retry fails for good, the others are stopped before raising."""
        finished = []

        class Generator:
            async def generate(self, prompt):
                names = FakeTextGenerator.NAME_PATTERN.findall(prompt)
                if len(names) > 1:
                    return "{}"
                if names[0] == "A":
                    raise ProviderConfigurationError("bad key")
                await asyncio.sleep(0.05)
                finished.append(names[0])
                return "Text."

        run = _run(Generator(), concurrent=1)
        group = [_target("A", 1), _target("B", 2), _target("C", 3)]

        with pytest.raises(ProviderConfigurationError):
            await run.informalize(group)
        await asyncio.sleep(0.1)

        assert finished == []
        assert run._in_flight == 0


class TestProcessGroups:
    """Tests for running the workers and storing results."""

    async def _process(self, tmp_path, generator, names, **settings):
        engine = await create_database(
            tmp_path / "lean_explore.db", [make_declaration(name) for name in names]
        )
        stored = await load_by_name(engine)
        groups = [[_target(name, stored[name].id)] for name in names]
        try:
            async with AsyncSession(engine, expire_on_commit=False) as session:
                run = _run(generator, session, **settings)
                processed = await process_groups(run, groups)
                result = await session.execute(select(InformalizationInput))
                fingerprints = {row.name: row.fingerprint for row in result.scalars()}
            return processed, await load_by_name(engine), fingerprints
        finally:
            await engine.dispose()

    async def test_descriptions_and_fingerprints_are_stored(self, tmp_path):
        """Every description is written with the fingerprint of its inputs."""
        processed, stored, fingerprints = await self._process(
            tmp_path, FakeTextGenerator(), ["A", "B", "C"]
        )

        assert processed == 3
        assert {n: d.informalization for n, d in stored.items()} == {
            name: describe(name) for name in "ABC"
        }
        assert fingerprints == {name: f"print-{name}" for name in "ABC"}

    async def test_commits_in_batches(self, tmp_path, caplog):
        """Results are committed whenever a batch fills up."""
        caplog.set_level("INFO")
        processed, stored, _ = await self._process(
            tmp_path, FakeTextGenerator(), ["A", "B", "C"], commit_batch_size=2
        )

        assert processed == 3
        assert all(d.informalization for d in stored.values())
        assert "Committed batch of 2 updates" in caplog.text
        assert "Committed batch of 1 updates" in caplog.text

    async def test_undescribed_declarations_stay_unset(self, tmp_path):
        """A declaration without an answer is not counted or written."""
        processed, stored, fingerprints = await self._process(
            tmp_path, FakeTextGenerator(empty_for={"B"}), ["A", "B"]
        )

        assert processed == 1
        assert stored["B"].informalization is None
        assert set(fingerprints) == {"A"}

    async def test_run_that_describes_nothing_fails(self, tmp_path):
        """A provider that never answers is an error, not a quiet success."""
        with pytest.raises(RuntimeError, match="described none"):
            await self._process(
                tmp_path, FakeTextGenerator(empty_for={"A", "B"}), ["A", "B"]
            )

    async def test_no_groups_is_not_an_error(self):
        """With nothing to do the run reports zero."""
        assert await process_groups(_run(FakeTextGenerator()), []) == 0

    async def test_workers_take_groups_only_as_they_are_free(self, tmp_path):
        """At most max_concurrent groups are in flight."""
        generator = FakeTextGenerator(delay=0.01)

        processed, _, _ = await self._process(
            tmp_path, generator, [f"D{i}" for i in range(7)], concurrent=3
        )

        assert processed == 7
        assert generator.max_active == 3

    async def test_descriptions_made_before_a_provider_failure_are_kept(self, tmp_path):
        """A run that the provider ends still writes what it had described."""

        class Generator:
            async def generate(self, prompt):
                if "Declaration name: Bad" in prompt:
                    raise ProviderConfigurationError("bad key")
                return "Text."

        engine = await create_database(
            tmp_path / "lean_explore.db",
            [make_declaration("Good"), make_declaration("Bad")],
        )
        stored = await load_by_name(engine)
        groups = [[_target(name, stored[name].id)] for name in ("Good", "Bad")]
        async with AsyncSession(engine, expire_on_commit=False) as session:
            run = _run(Generator(), session, concurrent=1, commit_batch_size=20)
            with pytest.raises(ProviderConfigurationError):
                await process_groups(run, groups)

        stored = await load_by_name(engine)
        await engine.dispose()
        assert stored["Good"].informalization == "Text."
        assert stored["Bad"].informalization is None

    async def test_failure_to_keep_does_not_hide_the_provider_failure(
        self, tmp_path, monkeypatch, caplog
    ):
        """The error that ended the run is the one raised."""
        caplog.set_level("ERROR")

        class Generator:
            async def generate(self, prompt):
                if "Declaration name: D1" in prompt:
                    raise ProviderConfigurationError("bad key")
                return "Text."

        async def fail(session, results):
            raise RuntimeError("disk full")

        monkeypatch.setattr(generation, "store_informalizations", fail)

        with pytest.raises(ProviderConfigurationError):
            await self._process(
                tmp_path, Generator(), ["D0", "D1"], concurrent=1, commit_batch_size=20
            )

        assert "Could not save" in caplog.text

    async def test_database_failure_stops_the_other_workers(
        self, tmp_path, monkeypatch
    ):
        """Once a commit fails, nothing more is sent or written."""
        generator = FakeTextGenerator(delay=0.01)
        attempts = []

        async def fail(session, results):
            attempts.append(len(results))
            raise RuntimeError("disk full" if len(attempts) == 1 else "second write")

        monkeypatch.setattr(generation, "store_informalizations", fail)

        with pytest.raises(RuntimeError, match="disk full"):
            await self._process(
                tmp_path,
                generator,
                [f"D{i}" for i in range(40)],
                concurrent=2,
                commit_batch_size=1,
            )

        assert len(generator.requests) <= 4
        assert attempts == [1]


async def test_store_replaces_an_earlier_fingerprint(tmp_path):
    """Describing a declaration again updates its fingerprint."""
    engine = await create_database(tmp_path / "db", [make_declaration("A")])
    identifier = (await load_by_name(engine))["A"].id
    async with AsyncSession(engine) as session:
        for fingerprint in ("old", "new"):
            await store_informalizations(
                session, [InformalizationResult(identifier, "A", "Text.", fingerprint)]
            )
        result = await session.execute(select(InformalizationInput.fingerprint))
        assert result.scalars().all() == ["new"]
    await engine.dispose()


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
