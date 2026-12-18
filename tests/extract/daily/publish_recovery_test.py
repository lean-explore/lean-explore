"""Tests for publish runs that die, and for what the next run makes of it."""

import pytest

from lean_explore.extract.daily import publish as publish_module
from lean_explore.extract.daily import switching as switching_module
from lean_explore.extract.daily.journal import failure_marker, read_journal
from lean_explore.extract.daily.publish import PublishError
from lean_explore.extract.daily.versions import (
    current_version,
    list_versions,
    previous_version,
)
from tests.extract.daily.publishing import (
    FIRST,
    SECOND,
    Killed,
    publish,
    switch_count,
    two_versions,
)


def _kill_at(monkeypatch, step: str) -> None:
    """Make the publish process die once it has completed a step."""

    def die(*arguments, **options):
        raise Killed

    targets = {
        "intent": (publish_module, "stage_received"),
        "staged": (publish_module, "embed_and_index"),
        "indexed": (switching_module, "move_into_versions"),
        "moved": (switching_module, "make_live"),
        "linked": (switching_module, "run_switch_command"),
    }
    monkeypatch.setattr(*targets[step], die)


@pytest.mark.parametrize("step", ["intent", "staged", "indexed", "moved"])
async def test_run_killed_before_the_links_moved_is_undone_and_repeated(
    settings, indexed, monkeypatch, step
):
    """Nothing was live yet, so the next run publishes the version."""
    root = await two_versions(settings)
    with monkeypatch.context() as patch:
        _kill_at(patch, step)
        with pytest.raises(Killed):
            await publish(settings)
    assert read_journal(root).step == step

    result = await publish(settings)

    assert result.status == "published" and read_journal(root) is None
    assert (current_version(root), previous_version(root)) == (SECOND, FIRST)
    assert switch_count(settings) == 1


async def test_run_killed_between_the_two_links_is_undone(
    settings, indexed, monkeypatch
):
    """A half made switch is put back from what the journal recorded."""
    root = await two_versions(settings)
    real = switching_module.make_live

    def make_live_and_die(root, version):
        real(root, version)
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(switching_module, "make_live", make_live_and_die)
        with pytest.raises(Killed):
            await publish(settings)
    assert current_version(root) == SECOND and read_journal(root).step == "moved"

    with pytest.raises(PublishError, match="interrupted at step moved"):
        await publish(settings)

    assert (current_version(root), previous_version(root)) == (FIRST, None)
    assert list_versions(root) == [FIRST]


@pytest.mark.parametrize("step", ["linked", "switched"])
async def test_run_killed_after_the_links_moved_is_rolled_back_and_marked(
    settings, indexed, monkeypatch, step
):
    """The backend may be on the new version, so it is made to go back."""
    root = await two_versions(settings)

    def die_on_new(settings, version, timeout):
        if version == SECOND:
            raise Killed

    with monkeypatch.context() as patch:
        if step == "linked":
            _kill_at(patch, step)
        with pytest.raises(Killed):
            await publish(settings, check=die_on_new)
    assert current_version(root) == SECOND and read_journal(root).step == step
    ran = switch_count(settings)

    with pytest.raises(PublishError, match=f"interrupted at step {step}") as raised:
        await publish(settings)

    assert raised.value.final and "backend serves again" in str(raised.value)
    assert (current_version(root), previous_version(root)) == (FIRST, None)
    assert list_versions(root) == [FIRST] and switch_count(settings) == ran + 1
    assert failure_marker(root, SECOND).exists() and read_journal(root) is None
    assert (await publish(settings)).status == "nothing"
    assert (await publish(settings, retry=True)).status == "published"


async def test_run_killed_every_time_is_given_up_on_and_reported_once(
    settings, indexed, monkeypatch
):
    """A run that leaves no result is still counted."""
    root = await two_versions(settings)
    _kill_at(monkeypatch, "staged")
    for _ in range(3):
        with pytest.raises(Killed):
            await publish(settings)

    with pytest.raises(PublishError, match="not published in 3 attempts") as raised:
        await publish(settings)

    assert raised.value.final and failure_marker(root, SECOND).exists()
    assert (await publish(settings)).status == "nothing"
    assert not (root / "staging").exists() and current_version(root) == FIRST
