"""Helpers for the publish tests: received versions and publish runs."""

from pathlib import Path

from lean_explore.extract.daily.publisher import PublishOptions, run_publish
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    Manifest,
    current_version,
    write_manifest,
)
from tests.extract.builders import make_declaration, write_database
from tests.extract.daily.publisher.backend import Backend

FIRST, SECOND, THIRD = "20261201_030000", "20261202_030000", "20261203_030000"


def receive(
    incoming: Path, version: str, names: list[str], described: int | None = None
) -> Manifest:
    """Put a version in the incoming directory, as a transfer leaves it.

    Args:
        incoming: The incoming directory.
        version: The version's name.
        names: Its declarations.
        described: How many of them have a description; None for all.
    """
    directory = incoming / version
    count = len(names) if described is None else described
    rows = [
        make_declaration(n, informalization=f"About {n}." if i < count else None)
        for i, n in enumerate(names)
    ]
    write_database(directory / "lean_explore.db", rows)
    manifest = Manifest(
        version=version,
        previous_version=None,
        created_at="2026-12-01T03:00:00+00:00",
        packages=[],
        counts={"declarations": len(names)},
    )
    write_manifest(directory, manifest)
    return manifest


async def publish(settings: PublishSettings, **options):
    """Publish whatever was received."""
    return await run_publish(settings, PublishOptions(**options))


async def first_version(settings: PublishSettings, names=("A", "B")) -> Path:
    """Publish a first version and start the backend on it."""
    receive(settings.incoming, FIRST, list(names))
    await publish(settings)
    root = settings.index_root
    Backend.of(settings).load(current_version(root))
    return root


async def two_versions(settings: PublishSettings) -> Path:
    """Publish a first version, which the backend serves, and receive a second."""
    root = await first_version(settings)
    receive(settings.incoming, SECOND, ["A", "B", "C"])
    return root
