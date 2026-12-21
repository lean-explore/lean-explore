"""Tests that a package a discovery tool found cannot harm anything but itself.

Everything is real here: repositories of this machine are fetched with git,
read by the build-free parser and written to a database, beside a curated
package whose rows and paid descriptions must stay as they are.
"""

import dataclasses
import json

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize import terms
from lean_explore.extract.informalize.pipeline import informalize_declarations
from lean_explore.extract.informalize.targets import load_term_index
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.registry_file import install_registry_files
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.source import parse_worker
from lean_explore.extract.source.fetch import fetch_sources
from lean_explore.extract.source.parse_worker import PARSE_SETTINGS
from lean_explore.extract.update import UpdateSummary, update_declarations
from tests.extract.builders import FakeTextGenerator, create_database, load_by_name
from tests.extract.source.fixtures import commit_files, git, make_repository

BASE = """structure Base where
  n : Nat

structure Other where
  m : Nat

def Other.toBase (o : Other) : Base := ⟨o.m⟩

theorem Base.eq (b : Base) : b.n = b.n := rfl
"""
"""A curated file with a definition that looks generated beside its copy."""

TOO_DEEP = "def Deep.a : Nat := " + "(" * 3000 + "1" + ")" * 3000 + "\n"
"""Source that ends the recursion of whatever reads it."""


class Index:
    """A registry, its repositories and the database made from them."""

    def __init__(self, directory, engine):
        """Keep where the repositories are and the engine of the database."""
        self.directory = directory
        self.engine = engine
        self.lean_root = directory / "lean"
        self.model = FakeTextGenerator()

    def write(self, name: str, files: dict[str, str]) -> None:
        """Commit files to a package's repository, made if it is new."""
        origin = self.directory / "origins" / name
        if origin.exists():
            commit_files(origin, files, "Change")
        else:
            make_repository(origin, files)

    def register(self, curated: dict[str, dict], found: dict[str, dict]) -> None:
        """Install a curated registry file and one that a tool wrote."""
        paths = []
        for file_name, group in (("curated", curated), ("found", found)):
            entries = [
                {
                    "name": name,
                    "repo": (self.directory / "origins" / name).as_uri(),
                    "ref": "HEAD",
                    "licence": "MIT",
                    **fields,
                }
                for name, fields in group.items()
            ]
            paths.append(self.directory / f"{file_name}.json")
            paths[-1].write_text(json.dumps({"version": 1, "packages": entries}))
        install_registry_files(paths, allow_file_urls=True, allowed_hosts=None)

    async def update(self) -> UpdateSummary:
        """Fetch every package and update the database."""
        packages = [PACKAGE_REGISTRY[name] for name in get_extraction_order()]
        fetch_sources(packages, self.lean_root)
        return await update_declarations(self.engine, self.lean_root)

    async def describe(self) -> list[str]:
        """Describe what has no description; return the names asked for."""
        before = len(self.model.order)
        await informalize_declarations(self.engine, generator=self.model)
        return sorted(self.model.order[before:])

    async def rows(self, prefix: str = "") -> dict[str, tuple]:
        """Return id, source and description of the rows with a name prefix."""
        rows = await load_by_name(self.engine)
        return {
            name: (row.id, row.source_link, row.source_text, row.informalization)
            for name, row in rows.items()
            if name.startswith(prefix)
        }


@pytest.fixture
async def index(tmp_path, registry, previous_runs):
    """A curated package, fetched, stored and described."""
    pytest.importorskip("lean_source_parser")
    engine = await create_database(tmp_path / "run" / "lean_explore.db", [])
    index = Index(tmp_path, engine)
    index.write("curated", {"Cur/A.lean": BASE})
    index.register({"curated": {}}, {})
    await index.update()
    await index.describe()
    yield index
    await engine.dispose()


async def test_copy_of_a_curated_file_changes_nothing(index):
    """The copy neither takes names nor makes a definition look generated."""
    before = await index.rows()
    assert "Other.toBase" in before
    index.write("fork", {"Vendored/A.lean": BASE, "Main.lean": "def Fork.x := 1\n"})
    index.register({"curated": {}}, {"fork": {}})

    summary = await index.update()

    assert summary.stale == summary.removed == summary.changed == 0
    assert await index.describe() == ["Fork.x"]
    after = await index.rows()
    assert {name: after[name] for name in before} == before


async def test_curated_package_gets_a_name_it_starts_to_declare(index):
    """It takes the row from the found package, whichever had it first."""
    index.write("found", {"Main.lean": "def Late.x : Nat := 1\n"})
    index.register({"curated": {}}, {"found": {}})
    await index.update()
    assert "/origins/found/" in (await index.rows("Late"))["Late.x"][1]

    index.write("curated", {"Cur/B.lean": "def Late.x : Nat := 2\n"})
    await index.update()
    link, source = (await index.rows("Late"))["Late.x"][1:3]
    assert "/origins/curated/" in link and source.strip().endswith("2")

    # Again when the curated package is left as it is and the found one moves.
    index.write("found", {"Main.lean": "def Late.x : Nat := 3\n"})
    await index.update()
    assert "/origins/curated/" in (await index.rows("Late"))["Late.x"][1]


@pytest.mark.parametrize("curated", [True, False])
async def test_package_missing_for_one_night_keeps_its_descriptions(index, curated):
    """A changed copy of its files gets neither its names nor its rows."""
    text = "def X.a : Nat := 1\n\ntheorem X.t : 1 = 1 := rfl\n"
    index.write("mine", {"A.lean": text})
    index.write("fork", {"A.lean": text.replace("Nat := 1", "Int := 2")})
    mine, no_entry = {"mine": {}}, {}
    listed = (mine, no_entry) if curated else (no_entry, mine)
    index.register({"curated": {}, **listed[0]}, listed[1])
    await index.update()
    await index.describe()
    before = await index.rows("X.")

    for night in (({}, {}), listed):
        index.register({"curated": {}, **night[0]}, {"fork": {}, **night[1]})
        summary = await index.update()
        assert (summary.changed, summary.stale) == (0, 0)
        assert await index.rows("X.") == before


async def test_uses_in_found_packages_do_not_change_curated_prompts(index, monkeypatch):
    """A term does not become too common to quote because others use it."""
    monkeypatch.setattr(terms, "COMMON_USE_COUNT", 100)

    async def quoted() -> list[str]:
        async with AsyncSession(index.engine) as session:
            term_index = await load_term_index(session, {})
        return [term.name for term in term_index.terms_for([["Base", "Other"]])]

    before = await index.rows()
    assert sorted(await quoted()) == ["Base", "Other"]
    uses = "import Cur.A\n" + "".join(
        f"theorem use{i} (b : Base) (o : Other) : b.n = o.toBase.n → True := by simp\n"
        for i in range(150)
    )
    index.write("found", {"Main.lean": uses})
    index.register({"curated": {}}, {"found": {"depends_on": ["curated"]}})

    summary = await index.update()

    assert summary.added == 150 and summary.stale == 0
    after = await index.rows()
    assert {name: after[name] for name in before} == before
    assert sorted(await quoted()) == ["Base", "Other"]


async def _refused_beside_an_update(index: Index, found: str) -> str:
    """Move a found package to something bad and another two to something good."""
    index.write("bad", {"Main.lean": "def Bad.a : Nat := 1\n"})
    index.write("good", {"Main.lean": "def Good.a : Nat := 1\n"})
    index.register({"curated": {}}, {"bad": {}, "good": {}})
    assert (await index.update()).refused == ()
    await index.describe()
    before = await index.rows("Bad")

    index.write("bad", {"Main.lean": found})
    index.write("good", {"Main.lean": "def Good.b : Nat := 1\n"})
    index.write("curated", {"Cur/B.lean": "def Cur.b : Nat := 1\n"})
    summary = await index.update()

    assert await index.rows("Bad") == before
    names = set(await index.rows())
    assert {"Good.b", "Cur.b", "Other.toBase"} <= names and "Good.a" not in names
    assert [name for name, _ in summary.refused] == ["bad"]
    # It is not parsed every night for nothing, and it comes back.
    assert (await index.update()).skipped
    index.write("bad", {"Main.lean": "def Bad.c : Nat := 1\n"})
    assert (await index.update()).refused == ()
    assert set(await index.rows("Bad")) == {"Bad.c"}
    return summary.refused[0][1]


async def test_package_the_parser_fails_on_is_left_out_alone(index):
    """Its rows stay, the others are updated, and the reason is reported."""
    reason = await _refused_beside_an_update(index, TOO_DEEP)
    assert "RecursionError" in reason or "signal" in reason


@pytest.mark.parametrize(
    ("limit", "value", "reason"),
    [("timeout_seconds", 0.0, "more than 0 s"), ("max_megabytes", 1, "1 MB")],
)
async def test_package_past_a_limit_is_left_out_alone(
    index, monkeypatch, limit, value, reason
):
    """Time and memory are bounded for each found package, and only for those."""
    index.write("found", {"Main.lean": "def Found.a : Nat := 1\n"})
    index.register({"curated": {}}, {"found": {}})
    index.write("curated", {"Cur/B.lean": "def Cur.b : Nat := 1\n"})
    with monkeypatch.context() as patch:
        patch.setattr(PARSE_SETTINGS, limit, value)
        patch.setattr(parse_worker, "_POLL_SECONDS", 0.01)
        summary = await index.update()

    assert reason in dict(summary.refused)["found"]
    assert "Cur.b" in await index.rows() and not await index.rows("Found")


async def test_package_that_needs_one_left_out_is_left_out_too(index):
    """Its references could not be resolved; one that needs neither is read."""
    index.write("bad", {"Bad.lean": TOO_DEEP})
    index.write("user", {"User.lean": "import Bad\ndef User.a : Nat := 1\n"})
    index.write("other", {"Main.lean": "def Lone.a : Nat := 1\n"})
    index.register(
        {"curated": {}}, {"bad": {}, "user": {"depends_on": ["bad"]}, "other": {}}
    )

    summary = await index.update()

    assert "bad, which it depends on" in dict(summary.refused)["user"]
    assert "Lone.a" in await index.rows() and not await index.rows("User")


async def test_package_over_its_cap_is_limited_and_reported(index, caplog):
    """The same declarations are kept from night to night."""

    def source(names) -> str:
        return "".join(f"def Many.{name} : Nat := 1\n" for name in names)

    names = [f"n{i}" for i in range(60)]
    index.write("many", {"Main.lean": source(names)})
    index.register({"curated": {}}, {"many": {"max_declarations": 25}})
    with caplog.at_level("WARNING"):
        summary = await index.update()

    before = await index.rows("Many")
    assert len(before) == 25
    assert dict(summary.limited) == {"many": "35 declarations over its cap"}
    assert "[many] Left out 35 declarations over its cap" in caplog.text

    index.write("many", {"Main.lean": source(["new", *reversed(names)])})
    summary = await index.update()
    after = await index.rows("Many")
    assert len(after) == 25 and len(set(before) - set(after)) <= 1
    assert (summary.added, summary.removed) in ((0, 0), (1, 1))


async def test_new_cap_is_applied_without_a_new_commit(index):
    """The registry says what is read, so a change to it is an update."""
    index.write("many", {"M.lean": "def M.a := 1\ndef M.b := 1\ndef M.c := 1\n"})
    index.register({"curated": {}}, {"many": {}})
    await index.update()
    assert len(await index.rows("M.")) == 3
    index.register({"curated": {}}, {"many": {"max_declarations": 2}})
    await index.update()
    assert len(await index.rows("M.")) == 2


async def test_damaged_checkout_is_tried_again_once_it_is_repaired(index):
    """A package that was not read is not recorded as read."""
    index.write("found", {"Main.lean": "def F.a : Nat := 1\n"})
    index.register({"curated": {}}, {"found": {}})
    fetch_sources(list(PACKAGE_REGISTRY.values()), index.lean_root)
    main = index.lean_root / "found" / "source" / "Main.lean"
    main.unlink()

    summary = await update_declarations(index.engine, index.lean_root)
    assert "missing or modified" in dict(summary.refused)["found"]

    git(main.parent, "checkout", "--", "Main.lean")
    summary = await update_declarations(index.engine, index.lean_root)
    assert summary.refused == () and set(await index.rows("F.")) == {"F.a"}


async def test_curated_package_ignores_what_a_found_one_declares(index):
    """Its notation comes from curated dependencies alone."""
    text = (
        "import Shared.N\ndef Cur.plus (a b : Nat) : Nat := a\n"
        "theorem Cur.t (a b : Nat) : a ⊞ b = a := x\n"
    )
    index.write("curated", {"Cur/B.lean": text})
    index.write("found", {"Shared/N.lean": 'infixl:65 " ⊞ " => Cur.plus\n'})
    index.register({"curated": {"depends_on": ["found"]}}, {"found": {}})

    await index.update()

    rows = await load_by_name(index.engine)
    assert "Cur.plus" not in (rows["Cur.t"].dependencies or "")
    # The same file does count when somebody chose the package it is in.
    index.register({"curated": {"depends_on": ["found"]}, "found": {}}, {})
    await index.update()
    rows = await load_by_name(index.engine)
    assert "Cur.plus" in (rows["Cur.t"].dependencies or "")


async def test_only_the_package_asked_for_is_described(index):
    """Two packages with one module name are told apart by what is recorded."""
    for name in ("one", "two"):
        index.write(name, {"Cur/A.lean": f"def {name}.x : Nat := 1\n"})
    index.register({"curated": {}}, {"one": {}, "two": {"module_prefixes": []}})
    await index.update()

    await informalize_declarations(
        index.engine, generator=index.model, packages=["two"]
    )

    rows = await index.rows()
    assert rows["two.x"][3] is not None and rows["one.x"][3] is None


async def test_failed_curated_package_without_a_checkout_stops_the_run(index):
    """What is left would pass for the whole index; a found one is passed over."""
    index.write("found", {"Main.lean": "def F.a : Nat := 1\n"})
    index.register({"curated": {}, "missing": {}}, {"found": {}})
    configurations = list(PACKAGE_REGISTRY.values())
    with pytest.raises(RuntimeError, match="Could not fetch missing"):
        fetch_sources(configurations, index.lean_root)

    # With a checkout from an earlier run it is read as it is.
    curated = dataclasses.replace(PACKAGE_REGISTRY["curated"], git_url="file:///gone")
    report = fetch_sources([curated, PACKAGE_REGISTRY["found"]], index.lean_root)
    assert set(report.failed) == {"curated"} and report.fetched == ("found",)
