"""Tests that only a judgement removes a published package from the registry."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from lean_explore.extract.discovery.classify import build_prompts, classify_prompts
from lean_explore.extract.discovery.github import PROBES
from lean_explore.extract.discovery.records import MISSING_PROBE
from lean_explore.extract.discovery.report import (
    RegistryOutcome,
    Report,
    read_registry,
    write_report,
)
from lean_explore.extract.discovery.selection import evaluate
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SOURCES
from lean_explore.extract.discovery.storage import DiscoveryStore, FailureLog
from tests.extract.discovery.helpers import (
    FakeChat,
    add_repository,
    commit_id,
    probe_record,
    repository_record,
    sources_record,
    verdict_answer,
)

SETTINGS = DiscoverySettings(
    min_declarations=10,
    model="model-under-test",
    review_declarations=500,
    new_declaration_budget=100_000,
)
NOW = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
NEWER = "2026-12-14T00:00:00Z"
OLD, NEW = commit_id("old"), commit_id("new")


async def _classify(store, chat=None, settings=SETTINGS, now=NOW) -> None:
    prompts = build_prompts(evaluate(store, settings)[1], settings, now.date())
    await classify_prompts(store, prompts, settings, chat or FakeChat(), now=now)


class World:
    """A cache with a published package ``a/big`` among twenty others."""

    def __init__(self, directory):
        """Create the empty cache."""
        self.store = DiscoveryStore(directory / "cache.sqlite")
        self.output = directory / "report"

    async def publish(self) -> None:
        """Publish every package at its first commit."""
        add_repository(self.store, "a/Big", OLD, 400)
        for index in range(20):
            add_repository(self.store, f"b/Lib{index}", commit_id("c"), 50)
        await _classify(self.store)
        assert len(self.report().funnel) == 5 and len(self.registry()) == 21

    def report(self, today: date = NOW.date(), settings=SETTINGS) -> Report:
        """Write a report, which must replace the registry."""
        report = write_report(self.store, settings, self.output, today)
        assert report.registry.written, report.registry.problems
        return report

    def registry(self) -> dict:
        """Return the published entries by name."""
        return read_registry(self.output / "registry.json") or {}

    def push(self, through: str, **record) -> None:
        """Push a commit that grew the package past the review threshold.

        Args:
            through: Last stage that has a result for it: ``list``, ``probes``
                or ``sources``.
            record: Changed fields of the listed repository.
        """
        listed = repository_record("a/Big", pushed_at=NEWER, **record)
        self.store.save_repositories([listed], "run-2")
        if through != "list":
            self.store.save_result(PROBES, "a/big", NEWER, probe_record(NEW))
        if through == "sources":
            self.store.save_result(SOURCES, "a/big", NEW, sources_record(NEW, 600))


@pytest.fixture
async def world(tmp_path) -> World:
    """The published packages."""
    world = World(tmp_path)
    await world.publish()
    return world


STAGES = [
    ("list", "probes", NEWER, "probe-failed", "not-probed"),
    ("probes", "sources", NEW, "fetch-failed", "not-parsed"),
]


@pytest.mark.parametrize("failed", [True, False])
@pytest.mark.parametrize(
    ("through", "stage", "input_key", "failure", "waiting"), STAGES
)
async def test_unfinished_stage_carries_the_entry_over(
    world, through, stage, input_key, failure, waiting, failed
):
    """A stage that failed, or has not run, leaves the published entry as it was."""
    before = world.registry()
    world.push(through)
    if failed:
        log = FailureLog(world.store, stage, SETTINGS, NOW)
        log.failed("a/big", input_key, failure, "boom")
        log.close()
    report = world.report()
    assert world.registry() == before and before["a--big"]["ref"] == OLD
    assert report.registry.carried_over == {"a--big": 0}
    assert report.registry.selected == 20
    reasons: dict = {}
    for step in report.funnel:
        reasons.update(step.rejected)
    assert reasons == {failure if failed else waiting: 1}
    world.push("sources")
    await _classify(world.store)
    world.report()
    assert world.registry()["a--big"]["ref"] == NEW, "it returns as a known package"


async def test_carried_entry_follows_a_lower_cap(world):
    """Lowering the cap also limits packages that wait for a result."""
    world.push("list")
    world.report(settings=replace(SETTINGS, declaration_cap=100))
    entries = world.registry()
    assert entries["a--big"]["ref"] == OLD
    assert {entry["max_declarations"] for entry in entries.values()} == {100}


@pytest.mark.parametrize("answer", [RuntimeError("503"), "not JSON"])
async def test_failed_classification_carries_the_entry_over(world, answer):
    """The package is neither dropped nor held for review once the service is back."""
    before = world.registry()
    world.push("sources")
    await _classify(world.store, FakeChat({"a/Big": answer}))
    report = world.report()
    assert world.registry() == before
    assert report.registry.carried_over == {"a--big": 0}
    later = NOW + timedelta(days=3)
    await _classify(world.store, now=later)
    report = world.report(later.date())
    assert report.registry == RegistryOutcome(True, [], 21, {}, 0)
    entry = world.registry()["a--big"]
    assert (entry["ref"], entry["declarations"]) == (NEW, 600)


async def test_the_report_says_for_how_long(world):
    """The days are counted from the first report and end with a current result."""
    world.push("list")
    world.report()
    report = world.report(NOW.date() + timedelta(days=40))
    assert report.registry.carried_over == {"a--big": 40}
    assert "- a--big: 40 days" in (world.output / "summary.md").read_text()
    world.push("sources")
    await _classify(world.store)
    assert world.report().registry.carried_over == {}
    listed = repository_record("a/Big", pushed_at="2026-12-20T00:00:00Z")
    world.store.save_repositories([listed], "run-3")
    later = NOW.date() + timedelta(days=60)
    assert world.report(later).registry.carried_over == {"a--big": 0}


async def test_another_model_empties_nothing(world):
    """Until the new model has judged them, the packages stay published."""
    before = world.registry()
    other = replace(SETTINGS, model="another-model")
    report = world.report(settings=other)
    assert world.registry() == before
    assert len(report.registry.carried_over) == 21


async def test_a_licence_change_removes_a_package(world):
    """Even a push that no later stage has reached does not keep it."""
    world.push("list", licence=None)
    world.report()
    assert "a--big" not in world.registry()


async def test_a_deleted_repository_is_removed(world):
    """GitHub reporting it as missing, or listings without it, is a judgement."""
    world.push("list")
    world.store.save_result(PROBES, "a/big", NEWER, MISSING_PROBE)
    world.report()
    assert "a--big" not in world.registry()
    names = [repository_record(f"b/Lib{index}") for index in range(1, 20)]
    for run in ("full-1", "full-2"):
        world.store.save_repositories(names, run)
        world.store.forget_unseen(run)
    world.report()
    assert "b--lib0" not in world.registry() and len(world.registry()) == 19


async def test_a_declining_verdict_removes_a_package(world):
    """The model may change its mind about a new commit."""
    world.push("sources")
    chat = FakeChat({"a/Big": verdict_answer(category="toy", index=False)})
    await _classify(world.store, chat)
    world.report()
    assert "a--big" not in world.registry()


@pytest.mark.parametrize("table", ["repositories", "probes", "sources"])
@pytest.mark.parametrize("text", ["{ truncated", "[]", '{"revision": 3, "stars": "x"}'])
async def test_a_damaged_record_harms_nobody(world, table, text):
    """A stored record that cannot be read costs its own repository a result."""
    before = world.registry()
    with world.store.connection as connection:
        connection.execute(
            f"UPDATE {table} SET record = ? WHERE name = 'a/big'", (text,)
        )
    report = world.report()
    assert world.registry() == before
    assert report.registry.selected == 20
    assert report.registry.carried_over == {"a--big": 0}
