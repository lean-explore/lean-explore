"""Tests for updating an extraction whose packages come from registry files.

Such a package can index every file of its repository, so its modules have
no prefix of their own, and two packages can declare one name or each have a
module ``Main``.
"""

import pytest

from lean_explore.extract.packages.registry_file import (
    install_registry,
    parse_package,
)
from lean_explore.extract.update import UpdateRefusedError, update_declarations
from lean_explore.extract.versions import PROMPT_KEY
from tests.extract.builders import create_database, load_by_name
from tests.extract.update_builders import parsed

FIRST = "https://example.org/owner/first"
SECOND = "https://example.org/owner/second"


def declared(name: str, repository: str, commit: str = "c1", **fields):
    """Build a declaration of module ``Main`` read from a repository."""
    link = f"{repository}/blob/{commit}/Main.lean#L1-L1"
    package = repository.rsplit("/", 1)[-1]
    return parsed(name, module="Main", source_link=link, package=package, **fields)


@pytest.fixture
def two_packages(registry, sources):
    """Install two packages that each index every file of their repository."""
    install_registry(
        [
            parse_package(
                {"name": name, "repo": repository, "ref": "HEAD", "licence": "MIT"}
            )
            for name, repository in (("first", FIRST), ("second", SECOND))
        ]
    )
    sources["versions"] = {"first": "c1 x", "second": "c1 x", PROMPT_KEY: "3"}
    return sources


async def _database(tmp_path):
    return await create_database(tmp_path / "run" / "lean_explore.db", [])


async def test_name_declared_by_two_packages_is_stored_once(tmp_path, two_packages):
    """The package extracted first keeps the name until it drops it."""
    engine = await _database(tmp_path)
    two_packages["declarations"] = [
        declared("shared", FIRST),
        declared("shared", SECOND, source_text="def shared := 2"),
        declared("only_second", SECOND),
    ]

    summary = await update_declarations(engine)

    rows = await load_by_name(engine)
    assert summary.added == 2
    assert rows["shared"].source_link.startswith(FIRST)
    identifier = rows["shared"].id

    two_packages["versions"] = {"first": "c2 x", "second": "c1 x", PROMPT_KEY: "3"}
    two_packages["declarations"] = [
        declared("kept", FIRST, commit="c2"),
        declared("shared", SECOND, source_text="def shared := 2"),
        declared("only_second", SECOND),
    ]

    summary = await update_declarations(engine)

    rows = await load_by_name(engine)
    assert (summary.added, summary.changed, summary.removed) == (1, 1, 0)
    assert rows["shared"].id == identifier
    assert rows["shared"].source_link.startswith(SECOND)
    assert rows["shared"].source_text == "def shared := 2"
    await engine.dispose()


async def test_modules_of_one_name_belong_to_their_own_package(tmp_path, two_packages):
    """A declaration that is gone is deleted from the package that had it."""
    engine = await _database(tmp_path)
    two_packages["declarations"] = [
        declared("First.a", FIRST),
        declared("Second.b", SECOND),
        declared("Second.c", SECOND),
    ]
    await update_declarations(engine)

    two_packages["versions"] = {"first": "c1 x", "second": "c2 x", PROMPT_KEY: "3"}
    two_packages["declarations"] = [
        declared("First.a", FIRST),
        declared("Second.c", SECOND, commit="c2"),
        declared("Second.d", SECOND, commit="c2"),
    ]

    summary = await update_declarations(engine)

    assert (summary.added, summary.changed, summary.removed) == (1, 1, 1)
    assert set(await load_by_name(engine)) == {"First.a", "Second.c", "Second.d"}
    await engine.dispose()


async def test_unfetched_package_keeps_the_rows_of_a_shared_module(
    tmp_path, two_packages
):
    """Rows of ``Main`` in a package that was not read are not the other's."""
    engine = await _database(tmp_path)
    two_packages["declarations"] = [
        declared("First.a", FIRST),
        declared("First.gone", FIRST),
        declared("Second.b", SECOND),
    ]
    await update_declarations(engine)

    two_packages["versions"] = {"first": "c2 x", PROMPT_KEY: "3"}
    two_packages["declarations"] = [declared("First.a", FIRST, commit="c2")]

    summary = await update_declarations(engine)

    assert summary.removed == 1
    assert set(await load_by_name(engine)) == {"First.a", "Second.b"}
    await engine.dispose()


async def test_package_read_to_nothing_is_refused(tmp_path, two_packages):
    """A package that has rows and yields none is not emptied."""
    engine = await _database(tmp_path)
    two_packages["declarations"] = [
        declared("First.a", FIRST),
        declared("Second.b", SECOND),
    ]
    await update_declarations(engine)

    two_packages["versions"] = {"first": "c1 x", "second": "c2 x", PROMPT_KEY: "3"}
    two_packages["declarations"] = [declared("First.a", FIRST)]

    with pytest.raises(UpdateRefusedError, match="No declarations were read from"):
        await update_declarations(engine)
    assert set(await load_by_name(engine)) == {"First.a", "Second.b"}
    await engine.dispose()
