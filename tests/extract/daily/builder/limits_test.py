"""Tests for what a build sends to the model, and which descriptions it keeps."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from lean_explore.extract.daily.builder import (
    DescriptionsDisabledError,
    InformalizationBudgetError,
)
from lean_explore.extract.daily.builder.assembly import WorkLayout
from lean_explore.extract.daily.builder.state import load_state
from lean_explore.extract.daily.settings import InformalizeOptions
from lean_explore.extract.daily.versions import read_manifest
from lean_explore.util.text_generation import ProviderConfigurationError
from tests.extract.builders import FakeTextGenerator
from tests.extract.daily.builder.building import (
    build,
    change_package,
    define,
    described,
)
from tests.extract.daily.conftest import DECLARATIONS, lean_file
from tests.extract.source.fixtures import commit_files

pytestmark = pytest.mark.usefixtures("line_parser")

FIRST = "20261201_030000"


def query(settings, sql: str) -> list[tuple]:
    """Read from the working database."""
    layout = WorkLayout(settings.work_directory)
    with closing(sqlite3.connect(layout.extraction / "lean_explore.db")) as database:
        return database.execute(sql).fetchall()


def sent_per_day(settings) -> list[int]:
    """Return how many declarations each run sent, oldest first."""
    counts = query(settings, "SELECT sent FROM description_requests ORDER BY id")
    return [count for (count,) in counts]


class OutOfCredit(FakeTextGenerator):
    """A model whose provider rejects every request after the first few."""

    def __init__(self, answered: int = 0):
        """Answer this many requests before the credit runs out."""
        super().__init__()
        self.left = answered

    async def generate(self, prompt: str) -> str | None:
        """Describe, or reject the request for good."""
        if self.left <= 0:
            raise ProviderConfigurationError("402 out of credit")
        self.left -= 1
        return await super().generate(prompt)


async def test_limit_is_checked_before_a_changed_description_is_cleared(
    build_settings, package
):
    """A night over the limit leaves every description where it was."""
    await build(build_settings, 1)
    values = {index: index + 100 for index in range(DECLARATIONS)}
    commit_files(package, {"Demo.lean": lean_file(values)}, "Change all")
    capped = replace(build_settings, informalize=InformalizeOptions(max_generated=2))

    for day in (2, 3):
        with pytest.raises(InformalizationBudgetError, match="5 declarations"):
            await build(capped, day)

    assert all(described(build_settings).values())
    state = load_state(build_settings.work_directory / "state.json")
    assert state.version == FIRST and sent_per_day(build_settings) == [5]
    result = await build(build_settings, 4)
    assert result.status == "built" and result.counts["changed"] == DECLARATIONS
    assert all(described(build_settings).values())


async def test_limit_over_several_days_counts_what_earlier_runs_sent(
    build_settings, package
):
    """The runs of a window may together send only so much."""
    windowed = InformalizeOptions(
        max_generated=None, window_days=3, max_generated_in_window=6
    )
    settings = replace(build_settings, informalize=windowed)
    first = await build(settings, 1)
    change_package(package)

    with pytest.raises(InformalizationBudgetError) as raised:
        await build(settings, 3)

    assert first.counts["sent"] == DECLARATIONS
    assert (raised.value.needed, raised.value.allowed) == (2, 1)
    assert all(described(settings).values())
    later = await build(settings, 4)
    assert later.status == "built" and later.counts["sent"] == 2
    assert sent_per_day(settings) == [DECLARATIONS, 2]


async def test_partial_outage_holds_the_version_and_stops_asking(build_settings):
    """Too many undescribed declarations make no version, and cost three tries."""
    failing = {f"d{index}" for index in range(1, DECLARATIONS)}
    sent = []
    for day in (1, 2, 3, 4):
        model = FakeTextGenerator(empty_for=failing)
        result = await build(build_settings, day, model)
        sent.append(result.counts["sent"])
        assert result.status == "held" and result.version is None
        assert "4 of 5 declarations lack a description" in result.note

    assert sent == [5, 4, 4, 0] and result.counts["given_up"] == 4
    assert not (build_settings.work_directory / "builds").exists()
    assert described(build_settings) == {"d0": True} | dict.fromkeys(failing, False)

    shipped = await build(build_settings, 5, allow_undescribed=True)
    assert shipped.status == "built" and shipped.counts["undescribed"] == 4
    assert read_manifest(shipped.directory).counts["given_up"] == 4

    asked_again = FakeTextGenerator()
    recovered = await build(build_settings, 6, asked_again, retry_descriptions=True)
    assert sorted(asked_again.order) == sorted(failing)
    assert recovered.status == "built" and recovered.counts["undescribed"] == 0


async def test_few_undescribed_declarations_do_not_hold_a_version(build_settings):
    """Below the share the settings allow, the version is made."""
    lenient = InformalizeOptions(max_generated=None, max_undescribed_fraction=0.2)
    settings = replace(build_settings, informalize=lenient)

    result = await build(settings, 1, FakeTextGenerator(empty_for={"d4"}))

    assert result.status == "built"
    assert (result.counts["undescribed"], result.counts["described"]) == (1, 4)


async def test_silent_model_is_reported_and_does_not_stop_source_changes(
    build_settings, package
):
    """A model that answers nothing costs the new descriptions, not the version."""
    lenient = InformalizeOptions(max_generated=None, max_undescribed_fraction=0.5)
    settings = replace(build_settings, informalize=lenient)
    await build(settings, 1)
    change_package(package)
    silent = FakeTextGenerator(empty_for={"d3", "extra"})

    second = await build(settings, 2, silent)
    third = await build(settings, 3, FakeTextGenerator(empty_for={"d3", "extra"}))

    assert second.status == "built" and second.counts["added"] == 1
    assert "described none" in second.problems["descriptions"]
    details = read_manifest(second.directory).details
    assert "described none" in details["description_failure"]
    assert (second.counts["undescribed"], second.counts["sent"]) == (2, 2)
    assert third.status == "unchanged" and "descriptions" in third.problems


async def test_changed_source_is_asked_for_again_after_being_given_up(
    build_settings, package
):
    """Giving up is about one text; a new text gets its own attempts."""
    lenient = InformalizeOptions(
        max_generated=None, max_undescribed_fraction=1.0, max_attempts=1
    )
    settings = replace(build_settings, informalize=lenient)
    await build(settings, 1, FakeTextGenerator(empty_for={"d3"}))
    quiet = FakeTextGenerator()
    await build(settings, 2, quiet, force=True)
    assert quiet.requests == []

    change_package(package)
    model = FakeTextGenerator()
    result = await build(settings, 3, model)

    assert sorted(model.order) == ["d3", "extra"]
    assert result.counts["undescribed"] == 0 == result.counts["given_up"]


async def test_nights_without_a_provider_give_no_description_up(
    build_settings, package
):
    """An outage is reported each night, and costs no declaration an attempt."""
    lenient = InformalizeOptions(max_generated=None, max_undescribed_fraction=0.9)
    settings = replace(build_settings, informalize=lenient)
    await build(settings, 1)
    values = {index: index for index in range(DECLARATIONS)}

    for day in (2, 3, 4, 5):
        values[10 * day] = day
        define(package, values)
        result = await build(settings, day, OutOfCredit())
        assert result.status == "built" and result.counts["sent"] == 0
        assert "402 out of credit" in result.problems["descriptions"]
        failure = read_manifest(result.directory).details["description_failure"]
        assert "402 out of credit" in failure

    model = FakeTextGenerator()
    restored = await build(settings, 6, model)
    assert sorted(model.order) == ["d20", "d30", "d40", "d50"]
    assert restored.problems == {} and restored.counts["undescribed"] == 0
    assert sent_per_day(settings) == [DECLARATIONS, 0, 0, 0, 0, 4]


class Refusing(FakeTextGenerator):
    """A model that fails on some declarations, or on everything when down."""

    def __init__(self, refused: set[str], down: bool = False):
        """Fail on these declarations, or on every request."""
        super().__init__()
        self.refused, self.down, self.controls = refused, down, 0

    async def generate(self, prompt: str) -> str | None:
        """Describe, or fail the way a server error does."""
        names = self.NAME_PATTERN.findall(prompt)
        self.controls += not names
        if self.down or self.refused.intersection(names):
            self.requests.append(tuple(names))
            raise TimeoutError("503")
        return await super().generate(prompt)


async def test_declaration_that_fails_alone_is_given_up(build_settings, package):
    """With nothing else to describe, the model's other answers tell its fault."""
    lenient = InformalizeOptions(max_generated=None, max_undescribed_fraction=0.9)
    settings = replace(build_settings, informalize=lenient)
    await build(settings, 1, Refusing({"d3"}))
    attempts = "SELECT name, attempts FROM description_attempts WHERE name = 'd3'"
    before = query(settings, attempts)

    for day in (2, 3, 4, 5):
        down = Refusing({"d3"}, down=True)
        await build(settings, day, down, force=True)
        assert down.controls == 1
    assert query(settings, attempts) == before

    given_up = []
    for day in (6, 7, 8, 9):
        model = Refusing({"d3"})
        result = await build(settings, day, model, force=True)
        given_up.append(result.counts["given_up"])
    assert given_up[-1] == 1 and model.requests == []
    assert given_up[0] == 0


async def test_only_what_was_sent_before_an_outage_counts(build_settings, package):
    """Credit that runs out half way leaves the rest without an attempt."""
    one_by_one = InformalizeOptions(
        max_generated=None, group_size=1, max_concurrent=1, max_undescribed_fraction=1
    )
    settings = replace(build_settings, informalize=one_by_one)

    result = await build(settings, 1, OutOfCredit(answered=2))

    assert result.counts["sent"] == 2 == result.counts["described"]
    assert query(settings, "SELECT * FROM description_attempts") == []
    assert sent_per_day(settings) == [2]


async def test_changed_declaration_that_was_given_up_counts_against_the_limit(
    build_settings, package
):
    """What needs describing after the update decides, not what did before."""
    options = InformalizeOptions(
        max_generated=5, max_attempts=1, max_undescribed_fraction=1.0
    )
    settings = replace(build_settings, informalize=options)
    await build(settings, 1, FakeTextGenerator(empty_for={"d0", "d1", "d2"}))
    before = described(settings)
    assert sum(before.values()) == 2
    define(package, {index: index + 100 for index in range(DECLARATIONS)})
    model = FakeTextGenerator()

    low = replace(settings, informalize=replace(options, max_generated=2))
    with pytest.raises(InformalizationBudgetError, match="5 declarations"):
        await build(low, 2, model)

    assert described(settings) == before and model.requests == []


async def test_descriptions_are_not_cleared_while_none_can_be_made(
    build_settings, package
):
    """Turned off, a build may add declarations and not lose a description."""
    await build(build_settings, 1)
    off = InformalizeOptions(enabled=False, max_undescribed_fraction=0.5)
    settings = replace(build_settings, informalize=off)
    values = {index: index for index in range(DECLARATIONS)}
    define(package, values | {9: 9})
    added = await build(settings, 2)
    assert added.status == "built" and added.counts["undescribed"] == 1

    define(package, {**values, 9: 9, 0: 100})
    with pytest.raises(DescriptionsDisabledError, match="clear 1 descriptions"):
        await build(settings, 3, allow_undescribed=True)

    assert sum(described(settings).values()) == DECLARATIONS
    result = await build(build_settings, 4)
    assert result.status == "built" and all(described(settings).values())


async def test_window_does_not_depend_on_the_state_file(build_settings, package):
    """The count of what was sent is lost only with the descriptions."""
    windowed = InformalizeOptions(max_generated=None, max_generated_in_window=6)
    settings = replace(build_settings, informalize=windowed)
    await build(settings, 1)
    (settings.work_directory / "state.json").unlink()
    change_package(package)

    with pytest.raises(InformalizationBudgetError) as raised:
        await build(settings, 2)

    assert raised.value.allowed == 1 and all(described(settings).values())


async def test_run_that_dies_has_counted_all_it_was_about_to_send(build_settings):
    """The count is only lowered by a run that gets to its end."""

    class Death(BaseException):
        """Nothing in the run catches it, as nothing catches a kill."""

    class Dies(FakeTextGenerator):
        async def generate(self, prompt: str) -> str | None:
            raise Death

    with pytest.raises(Death):
        await build(build_settings, 1, Dies())

    assert sent_per_day(build_settings) == [DECLARATIONS]
