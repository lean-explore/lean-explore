"""Fixtures for the scheduled index update tests.

The tests read a small Lean package from a local git repository and build,
send and publish its versions in the test's temporary directory. The
build-free parser is an extension module that a test environment may lack,
so most build tests read the package with ``read_definition_lines`` instead;
``smoke_test.py`` runs the real parser when it is installed.
"""

import json
import re
import shutil
from collections.abc import Collection, Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

from lean_explore.extract import update as update_module
from lean_explore.extract.daily.publisher import health
from lean_explore.extract.daily.publisher import run as publish_module
from lean_explore.extract.daily.publisher import staging as staging_module
from lean_explore.extract.daily.settings import (
    BuildSettings,
    InformalizeOptions,
    PublishSettings,
)
from lean_explore.extract.docgen.parser import Extraction
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.source.fetch import read_commit, source_directory
from lean_explore.extract.source.reader import package_files, source_link_base
from lean_explore.extract.types import Declaration
from tests.extract.daily.publisher.backend import Backend
from tests.extract.source.fixtures import make_repository

requires_rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")

DECLARATIONS = 5
"""Declarations in the test package."""

_DEFINITION = re.compile(r"def (\S+) : Nat := \d+")


def lean_file(values: dict[int, int], extra: str = "") -> str:
    """Return a Lean file defining ``d<i> : Nat := <value>`` for each entry."""
    lines = [f"def d{index} : Nat := {value}" for index, value in values.items()]
    return "\n\n".join(lines) + "\n" + extra


def at(day: int) -> datetime:
    """Return a build time on a given day of December 2026."""
    return datetime(2026, 12, day, 3, 0, tzinfo=timezone.utc)


def read_definition_lines(
    lean_root: Path, names: Collection[str] | None = None
) -> Extraction:
    """Read every fetched package's one-line definitions, as the parser would.

    Stands in for ``extract_all_packages``: the rows have the module, source
    and source link that source extraction gives them.
    """
    declarations = []
    for name in get_extraction_order():
        if names is not None and name not in names:
            continue
        configuration = PACKAGE_REGISTRY[name]
        root = source_directory(lean_root, name)
        if not root.is_dir():
            continue  # Never fetched.
        base = source_link_base(configuration.git_url, read_commit(root))
        for path in package_files(root, configuration.should_include_file):
            relative = path.relative_to(root)
            for number, line in enumerate(path.read_text().splitlines(), 1):
                match = _DEFINITION.fullmatch(line)
                if match:
                    declarations.append(
                        Declaration(
                            name=match[1],
                            module=".".join(relative.with_suffix("").parts),
                            docstring=None,
                            source_text=line,
                            source_link=f"{base}{relative}#L{number}-L{number}",
                            dependencies=None,
                            package=name,
                        )
                    )
    return Extraction(declarations)


@pytest.fixture
def line_parser(monkeypatch) -> None:
    """Read packages with ``read_definition_lines`` in place of the parser."""
    monkeypatch.setattr(update_module, "extract_all_packages", read_definition_lines)


@pytest.fixture
def package(tmp_path) -> Path:
    """A repository of one Lean package, with its first commit."""
    files = {"Demo.lean": lean_file({i: i for i in range(DECLARATIONS)})}
    return make_repository(tmp_path / "origins" / "demo", files)


@pytest.fixture
def registry_file(tmp_path, package) -> Path:
    """A registry file that names the package's local repository."""
    path = tmp_path / "packages.json"
    entry = {"name": "demo", "repo": package.as_uri(), "ref": "HEAD", "licence": "MIT"}
    path.write_text(json.dumps({"version": 1, "packages": [entry]}))
    return path


@pytest.fixture
def build_settings(tmp_path, registry_file, registry, previous_runs) -> BuildSettings:
    """Build settings that read the package from its local repository."""
    return BuildSettings(
        work_directory=tmp_path / "work",
        registries=[registry_file, tmp_path / "discovered.json"],
        allow_file_urls=True,
        informalize=InformalizeOptions(max_generated=None),
    )


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Iterator[PublishSettings]:
    """Publish settings with a running backend that the switch command switches.

    The pauses between two questions to the backend are cut short.
    """
    monkeypatch.setattr(health, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(health, "CONFIRM_SECONDS", 0)
    monkeypatch.setattr(health, "NOTHING_SERVED_SECONDS", 0.1)
    with Backend(tmp_path / "index") as backend:
        yield PublishSettings(**backend.settings())


@pytest.fixture
def backend(settings) -> Backend:
    """The backend that ``settings`` names."""
    return Backend.of(settings)


@pytest.fixture
def indexed(monkeypatch) -> list[Path | None]:
    """Replace the embedding and index step; record the database it may reuse."""
    reused: list[Path | None] = []

    async def embed_and_index(staging, settings, live):
        reused.append(staging_module.reusable_database(settings, live))
        (staging / "indexed").write_text("yes")
        return staging_module.embedding_record(staging / "lean_explore.db", settings)

    def check_indices(staging, require_view=False):
        return {"names": 2}

    monkeypatch.setattr(publish_module, "embed_and_index", embed_and_index)
    monkeypatch.setattr(publish_module, "check_indices", check_indices)
    return reused
