"""Tests for whose rows an update speaks for, and what it does when unsure.

A curated package that cannot be trusted stops the update. A package that a
discovery tool found is left out on its own, a name stays with the package
that has it, and what belongs to a package that left the registry is kept
until the caller asks for it to be pruned.
"""

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract import update as update_module
from lean_explore.extract.docgen.parser import Extraction
from lean_explore.extract.informalize.pipeline import informalize_declarations
from lean_explore.extract.ownership import package_by_prefix
from lean_explore.extract.packages.registry import (
    REGISTRY_FILES,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.packages.registry_file import (
    install_registry,
    merge_packages,
    parse_package,
)
from lean_explore.extract.update import (
    Prune,
    UpdateRefusedError,
    update_declarations,
)
from lean_explore.extract.versions import PROMPT_KEY
from lean_explore.models import DeclarationPackage
from tests.extract.builders import FakeTextGenerator, create_database, load_by_name
from tests.extract.source.fixtures import make_repository
from tests.extract.update_builders import parsed, stored


def _entry(name: str, **fields) -> dict:
    repository = f"https://github.com/owner/{name}"
    return {"name": name, "repo": repository, "ref": "HEAD", "licence": "MIT", **fields}


def _install(curated: list[dict], found: list[dict] = ()) -> None:
    """Install a curated registry file and one that a tool wrote."""
    groups = [[parse_package(entry) for entry in group] for group in (curated, found)]
    install_registry(merge_packages(groups))
    REGISTRY_FILES[:] = ["curated.json", "found.json"]


def declared(name: str, package: str, text: str = "0"):
    """Build a declaration of module ``Main`` read from a package."""
    link = f"https://github.com/owner/{package}/blob/c/Main.lean#L1-L1"
    return parsed(
        name,
        module="Main",
        source_link=link,
        source_text=f"def {name} := {text}",
        package=package,
    )


def _versions(*packages: str, commit: str = "c1") -> dict[str, str]:
    return {name: f"{commit} x" for name in packages} | {PROMPT_KEY: "3"}


@pytest.fixture
def found(registry, sources):
    """One curated package and two that a discovery tool found."""
    _install([_entry("curated")], [_entry("one"), _entry("two")])
    sources["versions"] = _versions("curated", "one", "two")
    return sources


async def _database(tmp_path, rows=()):
    return await create_database(tmp_path / "run" / "lean_explore.db", list(rows))


async def _owners(engine) -> dict[str, str]:
    async with AsyncSession(engine) as session:
        rows = await session.execute(
            select(DeclarationPackage.name, DeclarationPackage.package)
        )
        return dict(rows.all())


async def test_package_is_recorded_with_each_declaration(tmp_path, found):
    """The table says which package a row was read from."""
    engine = await _database(tmp_path)
    found["declarations"] = [declared("C.a", "curated"), declared("main", "one")]

    await update_declarations(engine)

    assert await _owners(engine) == {"C.a": "curated", "main": "one"}
    await engine.dispose()


async def test_package_whose_every_name_another_has_is_not_empty(tmp_path, found):
    """What was read is counted before a shared name is given to one package."""
    engine = await _database(tmp_path)
    found["versions"] = _versions("two")
    found["declarations"] = [declared("main", "two")]
    await update_declarations(engine)

    found["versions"] = _versions("curated", "one", "two", commit="c2")
    found["declarations"] = [
        declared("C.a", "curated"),
        declared("main", "one", text="1"),
        declared("main", "two"),
    ]
    summary = await update_declarations(engine)

    rows = await load_by_name(engine)
    assert summary.refused == () and summary.added == 1
    assert rows["main"].source_text == "def main := 0"
    assert (await _owners(engine))["main"] == "two"
    await engine.dispose()


async def test_name_stays_with_its_package_whatever_the_order(
    tmp_path, registry, sources
):
    """Listing the packages the other way round moves no name."""
    engine = await _database(tmp_path)
    _install([_entry("curated")], [_entry("one"), _entry("two")])
    sources["versions"] = _versions("curated", "one", "two")
    both = [declared("main", "one", text="1"), declared("main", "two", text="2")]
    sources["declarations"] = [declared("C.a", "curated"), *both]
    await update_declarations(engine)

    _install([_entry("curated")], [_entry("two"), _entry("one")])
    sources["versions"] = _versions("curated", "one", "two", commit="c2")
    sources["declarations"] = [declared("C.a", "curated"), *reversed(both)]
    summary = await update_declarations(engine)

    assert (summary.changed, summary.stale) == (0, 0)
    assert (await load_by_name(engine))["main"].source_text == "def main := 1"

    sources["versions"] = _versions("curated", "one", "two", commit="c3")
    sources["declarations"] = [
        declared("C.a", "curated"),
        declared("one.left", "one"),
        both[1],
    ]
    await update_declarations(engine)

    assert (await load_by_name(engine))["main"].source_text == "def main := 2"
    assert (await _owners(engine))["main"] == "two"
    await engine.dispose()


async def test_found_package_read_to_nothing_is_left_out_alone(tmp_path, found):
    """Its rows stay, the other packages are updated, and the summary says so."""
    engine = await _database(tmp_path)
    found["declarations"] = [declared("C.a", "curated"), declared("One.a", "one")]
    await update_declarations(engine)

    found["versions"] = _versions("curated", "one", "two", commit="c2")
    found["declarations"] = [declared("C.a", "curated"), declared("C.new", "curated")]
    summary = await update_declarations(engine)

    assert set(await load_by_name(engine)) == {"C.a", "C.new", "One.a"}
    assert [name for name, _ in summary.refused] == ["one"]
    assert "no declarations were read" in summary.refused[0][1]
    assert (await update_declarations(engine)).skipped
    await engine.dispose()


async def test_curated_package_read_to_nothing_stops_the_update(tmp_path, found):
    """Somebody is expected to look, and nothing is written."""
    engine = await _database(tmp_path)
    found["declarations"] = [declared("C.a", "curated"), declared("One.a", "one")]
    await update_declarations(engine)

    found["versions"] = _versions("curated", "one", "two", commit="c2")
    found["declarations"] = [declared("One.a", "one"), declared("One.new", "one")]
    with pytest.raises(
        UpdateRefusedError, match="No declarations were read from curated"
    ):
        await update_declarations(engine)

    assert set(await load_by_name(engine)) == {"C.a", "One.a"}
    await engine.dispose()


async def test_found_package_with_a_bad_checkout_is_left_out_alone(
    tmp_path, found, monkeypatch
):
    """It is not parsed, and its rows are not touched."""
    engine = await _database(tmp_path)
    found["declarations"] = [declared("C.a", "curated"), declared("One.a", "one")]
    await update_declarations(engine)
    asked: list = []

    def extract(lean_root, packages=None):
        asked.append(packages)
        return Extraction([declared("C.b", "curated")])

    monkeypatch.setattr(
        update_module, "incomplete_checkouts", lambda *_: {"one": "is sparse"}
    )
    monkeypatch.setattr(update_module, "extract_all_packages", extract)
    found["versions"] = _versions("curated", "one", "two", commit="c2")

    summary = await update_declarations(engine)

    assert asked == [["curated", "two"]]
    assert set(await load_by_name(engine)) == {"C.b", "One.a"}
    assert dict(summary.refused)["one"].startswith("its checkout is sparse")

    monkeypatch.setattr(
        update_module, "incomplete_checkouts", lambda *_: {"curated": "is sparse"}
    )
    found["versions"] = _versions("curated", "one", "two", commit="c3")
    with pytest.raises(UpdateRefusedError, match="that of curated is sparse"):
        await update_declarations(engine)
    await engine.dispose()


async def test_found_package_without_its_dependency_is_left_out(
    tmp_path, registry, sources, monkeypatch
):
    """So is a package that depends on it; a curated one never is, for a found one."""
    _install(
        [_entry("curated", depends_on=["one"])],
        [
            _entry("one"),
            _entry("two", depends_on=["one"]),
            _entry("three", depends_on=["two"]),
        ],
    )
    engine = await _database(tmp_path)
    asked: list = []

    def extract(lean_root, packages=None):
        asked.append(packages)
        return Extraction([declared("C.a", "curated")])

    monkeypatch.setattr(update_module, "extract_all_packages", extract)
    sources["versions"] = _versions("curated", "two", "three")

    summary = await update_declarations(engine)

    assert asked == [["curated", "one"]]
    assert sorted(dict(summary.refused)) == ["three", "two"]
    assert set(await load_by_name(engine)) == {"C.a"}
    await engine.dispose()


async def test_moved_repository_keeps_its_rows_and_drops_what_is_gone(tmp_path, found):
    """A row belongs to its package by name, not by the address in its link."""
    engine = await _database(tmp_path)
    found["declarations"] = [
        declared("C.a", "curated"),
        declared("One.a", "one"),
        declared("One.gone", "one"),
    ]
    await update_declarations(engine)

    found["versions"] = _versions("curated", "one", "two", commit="c2")
    moved = declared("One.a", "one")
    moved.source_link = "https://github.com/renamed/elsewhere/blob/c/Main.lean#L1-L1"
    found["declarations"] = [declared("C.a", "curated"), moved]
    summary = await update_declarations(engine)

    assert summary.removed == 1
    assert set(await load_by_name(engine)) == {"C.a", "One.a"}
    await engine.dispose()


async def test_rows_from_before_packages_were_recorded_go_by_module_prefix(
    tmp_path, sources
):
    """A row that no prefix covers is kept, whatever repository its link names."""
    archive = stored("Archive.kept", module="Archive.X")
    archive.source_link = (
        "https://github.com/leanprover-community/mathlib4/blob/c/Archive/X.lean#L1-L1"
    )
    engine = await _database(
        tmp_path, [stored("a"), stored("gone"), stored("Other.kept", "Other"), archive]
    )
    sources["declarations"] = [parsed("a")]

    summary = await update_declarations(engine)

    assert summary.removed == 1
    assert set(await load_by_name(engine)) == {"a", "Archive.kept", "Other.kept"}
    assert await _owners(engine) == {"a": "mathlib"}
    assert package_by_prefix()("Archive.X") is None
    await engine.dispose()


@pytest.fixture
def removed(tmp_path, found):
    """A database with a package that has since left the registry."""

    async def make():
        engine = await _database(tmp_path)
        found["declarations"] = [declared(f"C.a{i}", "curated") for i in range(30)] + [
            declared("One.a", "one"),
            declared("Two.a", "two"),
        ]
        await update_declarations(engine)
        _install([_entry("curated")], [_entry("two")])
        found["versions"] = _versions("curated", "two", commit="c2")
        found["declarations"] = found["declarations"][:30] + [declared("Two.a", "two")]
        return engine

    return make


async def test_rows_of_a_removed_package_are_kept_and_counted(removed, caplog):
    """Nothing leaves the index unless the caller asks."""
    engine = await removed()

    with caplog.at_level("WARNING"):
        summary = await update_declarations(engine)

    assert (summary.pruned, summary.orphaned, summary.removed) == (0, 1, 0)
    assert "One.a" in await load_by_name(engine)
    assert "1 declarations of 1 packages" in caplog.text
    assert "--prune-removed would remove them" in caplog.text
    await engine.dispose()


async def test_pruning_removes_the_rows_and_the_clone(removed, tmp_path):
    """Asked to, the update deletes what the removed package had."""
    engine = await removed()
    lean_root = tmp_path / "lean"
    for name in ("one", "two"):
        make_repository(lean_root / name / "source", {"A.lean": ""})
    (lean_root / "workspace").mkdir()

    summary = await update_declarations(
        engine, lean_root, prune=Prune(enabled=True, after_days=0)
    )

    assert (summary.pruned, summary.orphaned) == (1, 0)
    assert summary.outdates_indices
    assert "One.a" not in await load_by_name(engine)
    assert "One.a" not in await _owners(engine)
    assert sorted(path.name for path in lean_root.iterdir()) == ["two", "workspace"]
    await engine.dispose()


async def test_name_of_an_absent_package_is_its_own_until_it_is_pruned(removed, found):
    """One night without its entry takes nothing from a package."""
    engine = await removed()
    before = (await load_by_name(engine))["One.a"]
    copy = declared("One.a", "two", text="copy")
    found["declarations"].append(copy)

    for prune in (Prune(), Prune(enabled=True)):
        assert (await update_declarations(engine, prune=prune)).changed == 0
        row = (await load_by_name(engine))["One.a"]
        assert (row.id, row.source_text) == (before.id, before.source_text)
        assert (await _owners(engine))["One.a"] == "one"
        found["versions"] = _versions("curated", "two", commit=f"c{prune.enabled}")

    # It is back on its list, with a statement that the copy did not touch.
    _install([_entry("curated")], [_entry("two"), _entry("one")])
    found["versions"] = _versions("curated", "one", "two", commit="c3")
    found["declarations"].append(declared("One.a", "one"))
    summary = await update_declarations(engine)
    assert (summary.changed, summary.stale) == (0, 0)

    _install([_entry("curated")], [_entry("two")])
    del found["declarations"][-1]
    for commit in ("c4", "c5"):
        found["versions"] = _versions("curated", "two", commit=commit)
        await update_declarations(engine, prune=Prune(enabled=True, after_days=0))
    assert (await _owners(engine))["One.a"] == "two"
    await engine.dispose()


async def test_pruning_happens_also_when_no_package_has_moved(removed, found):
    """Turning it on later removes what earlier updates kept."""
    engine = await removed()
    await update_declarations(engine)
    assert (await update_declarations(engine)).skipped

    summary = await update_declarations(engine, prune=Prune(enabled=True, after_days=0))

    assert summary.pruned == 1 and not summary.skipped
    assert "One.a" not in await load_by_name(engine)
    assert (
        await update_declarations(engine, prune=Prune(enabled=True, after_days=0))
    ).skipped
    await engine.dispose()


async def test_pruning_on_a_quiet_night_keeps_what_quoted_the_package(tmp_path, found):
    """A description stays when a definition it quoted is pruned."""
    engine = await _database(tmp_path)
    user = declared("C.user", "curated").model_copy(update={"dependencies": ["One.a"]})
    found["declarations"] = [user, declared("One.a", "one")]
    await update_declarations(engine)
    await informalize_declarations(engine, generator=FakeTextGenerator())
    _install([_entry("curated")], [_entry("two")])
    found["versions"] = _versions("curated", "two")
    found["declarations"] = [user]
    await update_declarations(engine)
    parses = found["parses"]

    prune = Prune(enabled=True, after_days=0, max_fraction=1.0)
    summary = await update_declarations(engine, prune=prune)

    assert (summary.pruned, summary.stale, found["parses"]) == (1, 0, parses)
    assert (await load_by_name(engine))["C.user"].informalization is not None
    await engine.dispose()


async def test_pruning_too_much_at_once_removes_nothing(removed, tmp_path, caplog):
    """A registry that lost a large part of the index is taken to be broken."""
    engine = await removed()
    lean_root = tmp_path / "lean"
    (lean_root / "one" / "source" / ".git").mkdir(parents=True)

    with caplog.at_level("ERROR"):
        summary = await update_declarations(
            engine,
            lean_root,
            prune=Prune(enabled=True, after_days=0, max_fraction=0.01),
        )

    assert (summary.pruned, summary.orphaned) == (0, 1)
    assert "One.a" in await load_by_name(engine)
    assert (lean_root / "one" / "source").exists()
    assert "Not pruning" in caplog.text
    await engine.dispose()


async def test_nothing_is_pruned_while_a_registry_file_is_unread(removed):
    """A package may be missing only because its file could not be read."""
    engine = await removed()
    UNREAD_REGISTRY_FILES.append("found.json")
    try:
        summary = await update_declarations(
            engine, prune=Prune(enabled=True, after_days=0)
        )
    finally:
        UNREAD_REGISTRY_FILES.clear()

    assert (summary.pruned, summary.orphaned) == (0, 1)
    await engine.dispose()


async def test_nothing_is_run_on_the_checkouts_when_nothing_moved(
    tmp_path, found, monkeypatch
):
    """An update that has nothing to read does not look at the checkouts."""
    engine = await _database(tmp_path)
    found["declarations"] = [declared("C.a", "curated")]
    await update_declarations(engine)

    def fail(*_):
        raise AssertionError("the checkouts were looked at")

    monkeypatch.setattr(update_module, "incomplete_checkouts", fail)

    assert (await update_declarations(engine)).skipped
    assert found["parses"] == 1
    await engine.dispose()
