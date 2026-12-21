"""Tests for runs whose provider never answers or fails for good."""

import asyncio

import pytest

from lean_explore.extract.informalize import generation
from lean_explore.extract.informalize.generation import ProviderUnavailableError
from lean_explore.extract.informalize.pipeline import (
    InformalizationBudgetError,
    informalize_declarations,
)
from lean_explore.util.text_generation import ProviderConfigurationError
from tests.extract.builders import (
    FakeTextGenerator,
    create_database,
    load_by_name,
    make_declaration,
)
from tests.extract.informalize.generation_test import FailingGenerator, _run, _target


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


class TestGenerationLimit:
    """Tests for the limit on declarations sent to the model in one run."""

    async def _run(self, tmp_path, rows, model, **options):
        engine = await create_database(tmp_path / "run" / "lean_explore.db", rows)
        try:
            await informalize_declarations(engine, generator=model, **options)
        finally:
            stored = await load_by_name(engine)
            await engine.dispose()
        return stored

    async def test_run_above_the_limit_sends_nothing(self, tmp_path, previous_runs):
        """The limit is checked before the first request."""
        model = FakeTextGenerator()
        rows = [make_declaration(name) for name in "ABC"]

        with pytest.raises(InformalizationBudgetError, match="3 declarations"):
            await self._run(tmp_path, rows, model, max_generated=2)

        assert model.requests == []

    async def test_reused_descriptions_do_not_count(self, tmp_path, previous_runs):
        """Only declarations that need a request count against the limit."""
        data_directory, _ = previous_runs
        earlier = await create_database(
            data_directory / "lean_explore.db",
            [make_declaration(name) for name in "AB"],
        )
        await informalize_declarations(earlier, generator=FakeTextGenerator())
        await earlier.dispose()
        model = FakeTextGenerator()
        rows = [make_declaration(name) for name in "ABC"]

        stored = await self._run(tmp_path, rows, model, max_generated=1)

        assert model.order == ["C"]
        assert all(row.informalization for row in stored.values())

    async def test_limit_of_zero_allows_a_run_that_sends_nothing(
        self, tmp_path, previous_runs
    ):
        """A run with nothing to describe is within any limit."""
        model = FakeTextGenerator()
        rows = [make_declaration("A", informalization="Done.")]

        await self._run(tmp_path, rows, model, max_generated=0)

        assert model.requests == []

    async def test_each_request_is_reported_with_its_outcome(
        self, tmp_path, previous_runs
    ):
        """A request without an answer is told apart, a rejected one left out."""
        reported = []
        engine = await create_database(
            tmp_path / "lean_explore.db", [make_declaration(name) for name in "ABC"]
        )
        rejecting = FailingGenerator(ProviderConfigurationError("402"))

        for model in (FakeTextGenerator(empty_for={"B"}), rejecting):
            try:
                await informalize_declarations(
                    engine,
                    generator=model,
                    group_size=1,
                    on_request=lambda names, answered: reported.append(
                        (list(names), answered)
                    ),
                )
            except ProviderConfigurationError:
                pass
        await engine.dispose()

        assert sorted(reported) == [(["A"], True), (["B"], False), (["C"], True)]
