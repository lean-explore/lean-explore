"""Helpers for the publish tests: received versions and stand-in backends.

A run that is killed is imitated by raising ``Killed``, which no handler of
the publish run catches, so what it leaves on disk is what a dead process
leaves; the next run is then made on that state.
"""

from pathlib import Path

from lean_explore.extract.daily.manifest import Manifest, write_manifest
from lean_explore.extract.daily.publish import (
    PublishError,
    PublishOptions,
    run_publish,
)
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import current_version
from tests.extract.builders import make_declaration, write_database

FIRST, SECOND, THIRD = "20261201_030000", "20261202_030000", "20261203_030000"


class Killed(BaseException):
    """Stands for the death of the publish process."""


def receive(incoming: Path, version: str, names: list[str], **counts: int) -> Manifest:
    """Put a version in the incoming directory, as a transfer leaves it."""
    directory = incoming / version
    rows = [make_declaration(n, informalization=f"About {n}.") for n in names]
    write_database(directory / "lean_explore.db", rows)
    manifest = Manifest(
        version=version,
        previous_version=None,
        created_at="2026-12-01T03:00:00+00:00",
        packages=[],
        counts={"declarations": len(names), **counts},
    )
    write_manifest(directory, manifest)
    return manifest


def switch_count(settings: PublishSettings) -> int:
    """Count how often the switch command ran."""
    log = settings.index_root.parent / "switches.log"
    return len(log.read_text()) if log.exists() else 0


def healthy(settings: PublishSettings, version: str | None, timeout: float) -> None:
    """A backend that serves whatever ``current`` names."""
    served = current_version(settings.index_root)
    if version is not None and served != version:
        raise PublishError(f"backend serves {served}, not {version}")


def down(settings: PublishSettings, version: str | None, timeout: float) -> None:
    """A backend that does not answer."""
    raise PublishError("backend did not answer")


def cannot_serve(bad: str):
    """Return a backend that serves every version but one."""

    def check(settings: PublishSettings, version: str | None, timeout: float) -> None:
        if current_version(settings.index_root) == bad:
            raise PublishError(f"backend fails on {bad}")
        healthy(settings, version, timeout)

    return check


async def publish(settings, check=healthy, **options):
    """Publish whatever was received."""
    return await run_publish(settings, PublishOptions(health_check=check, **options))


async def two_versions(settings, check=healthy, **options):
    """Publish a first version and receive a second."""
    receive(settings.incoming, FIRST, ["A", "B"])
    await publish(settings)
    receive(settings.incoming, SECOND, ["A", "B", "C"])
    return settings.index_root
