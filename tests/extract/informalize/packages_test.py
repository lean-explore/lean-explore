"""Tests for describing selected packages only."""

import pytest

from lean_explore.extract.informalize.pipeline import informalize_declarations
from lean_explore.extract.packages.config import PackageConfig
from tests.extract.builders import (
    FakeTextGenerator,
    create_database,
    load_by_name,
    make_declaration,
)


@pytest.fixture
def model() -> FakeTextGenerator:
    """A fake model that describes whatever it is asked for."""
    return FakeTextGenerator()


async def _informalize(tmp_path, rows, generator=None, **kwargs) -> dict:
    """Run informalize_declarations on a fresh database; return stored rows."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", rows)
    try:
        await informalize_declarations(engine, generator=generator, **kwargs)
        return await load_by_name(engine)
    finally:
        await engine.dispose()


async def test_selected_packages_are_described_in_the_order_named(
    tmp_path, previous_runs, model
):
    """Only the named packages are described, the first named first."""
    declarations = [
        make_declaration("M", module="Mathlib.A"),
        make_declaration("C", module="Cslib.A"),
        make_declaration("F", module="FLT.A"),
        make_declaration("Other", module="Elsewhere"),
    ]

    stored = await _informalize(
        tmp_path, declarations, model, packages=["flt", "mathlib"], max_concurrent=1
    )

    assert model.order == ["F", "M"]
    assert stored["C"].informalization is None
    assert stored["Other"].informalization is None


async def test_limit_counts_within_the_selected_packages(
    tmp_path, previous_runs, model
):
    """The limit is applied after the packages are selected."""
    declarations = [make_declaration(f"C{i}", module="Cslib.A") for i in range(3)]
    declarations += [make_declaration(f"F{i}", module="FLT.A") for i in range(3)]

    await _informalize(tmp_path, declarations, model, packages=["flt"], limit=2)

    assert sorted(model.order) == ["F0", "F1"]


async def test_unknown_package_is_rejected(tmp_path, previous_runs):
    """A package that is not registered is an error before any request."""
    with pytest.raises(ValueError, match="nonesuch"):
        await _informalize(tmp_path, [make_declaration("Base")], packages=["nonesuch"])


async def test_requests_of_the_first_package_are_all_sent_first(
    tmp_path, previous_runs
):
    """With several requests in flight, the order is the order of sending.

    No request of the second package starts before every request of the
    first has started, though answers come back in any order.
    """

    class Recording(FakeTextGenerator):
        started: list[str] = []

        async def generate(self, prompt: str) -> str | None:
            self.started.extend(self.NAME_PATTERN.findall(prompt))
            return await super().generate(prompt)

    declarations = [
        make_declaration(f"M{i}", module=f"Mathlib.A{i}") for i in range(6)
    ] + [make_declaration(f"F{i}", module=f"FLT.A{i}") for i in range(6)]
    model = Recording(delay=0.01)

    await _informalize(
        tmp_path, declarations, model, packages=["flt", "mathlib"], max_concurrent=4
    )

    assert sorted(model.started[:6]) == [f"F{i}" for i in range(6)]
    assert sorted(model.started[6:]) == [f"M{i}" for i in range(6)]


async def test_prefix_is_matched_as_a_module_name(tmp_path, previous_runs, model):
    """``Lean`` selects ``Lean`` and ``Lean.Elab``, not ``LeanSearch``."""
    declarations = [
        make_declaration("A", module="Lean"),
        make_declaration("B", module="Lean.Elab"),
        make_declaration("C", module="LeanSearch.Basic"),
        make_declaration("D", module="Lean_Extra"),
        make_declaration("E", module="lean.Elab"),
    ]

    await _informalize(tmp_path, declarations, model, packages=["lean"])

    assert sorted(model.order) == ["A", "B"]


async def test_other_references_are_not_served_from_the_cache(
    tmp_path, previous_runs, model
):
    """The same text referring to other declarations is described anew.

    Neither name is quoted, so the fingerprints agree; what the statement
    says does not.
    """
    earlier = [
        make_declaration("Eq"),
        make_declaration("User", dependencies=["Eq"]),
    ]
    engine = await create_database(
        previous_runs[0] / "old" / "lean_explore.db", earlier
    )
    await informalize_declarations(engine, generator=model)
    await engine.dispose()
    asked_before = len(model.order)
    now = [
        make_declaration("Eq"),
        make_declaration("HAdd.hAdd"),
        make_declaration("User", dependencies=["HAdd.hAdd"]),
    ]

    stored = await _informalize(tmp_path, now, model)

    assert sorted(model.order[asked_before:]) == ["HAdd.hAdd", "User"]
    assert stored["Eq"].informalization is not None


async def test_package_without_module_prefixes_cannot_be_selected(
    tmp_path, previous_runs, model, registry
):
    """Its declarations are not told from others by their module."""
    registry["found"] = PackageConfig(
        name="found", git_url="https://example.org/f", module_prefixes=[]
    )

    with pytest.raises(ValueError, match="no module prefixes"):
        await _informalize(tmp_path, [make_declaration("A")], model, packages=["found"])
    assert model.order == []
