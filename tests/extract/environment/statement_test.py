"""Tests for the statements written from exported signatures."""

from lean_explore.extract.environment.statement import SourceBody, exact_statement
from tests.extract.environment.fixtures import constant

OPENS = ("open Function",)


def test_theorem_is_its_signature():
    """A theorem shows its signature alone, never its proof or scope."""
    theorem = constant("Pkg.t", signature="Pkg.t {α : Type} [Mul α] (a : α) : a = a")

    shown = exact_statement(theorem, SourceBody(":= rfl", "Pkg", OPENS))

    assert shown == "theorem Pkg.t {α : Type} [Mul α] (a : α) : a = a"


def test_docstring_comes_first():
    """Lean's docstring is shown before the signature."""
    theorem = constant("t", signature="t : True", docstring="Says so.\n")

    assert exact_statement(theorem, None) == "/-- Says so. -/\ntheorem t : True"


def test_definition_shows_its_source_body_in_its_scope():
    """A definition's body follows the signature, under the source's scope."""
    definition = constant(
        "Pkg.sq", kind="def", info="definition", signature="Pkg.sq (a : ℕ) : ℕ"
    )

    shown = exact_statement(definition, SourceBody(":= a * a", "Pkg", OPENS))

    assert shown == "namespace Pkg\nopen Function\ndef sq (a : ℕ) : ℕ := a * a"


def test_name_outside_the_namespace_starts_from_the_root():
    """A declaration written in a namespace it does not belong to keeps its name."""
    definition = constant(
        "Other.f", kind="def", info="definition", signature="Other.f : ℕ"
    )

    shown = exact_statement(definition, SourceBody(":= 1", "Pkg"))

    assert shown == "namespace Pkg\ndef _root_.Other.f : ℕ := 1"


def test_where_body_starts_a_line():
    """A body that is not introduced by := starts on its own line."""
    structure = constant(
        "P", kind="structure", info="inductive", signature="P : Type", extends="Q, R"
    )

    shown = exact_statement(structure, SourceBody("where\n  x : ℕ"))

    assert shown == "structure P : Type\n  extends Q, R\nwhere\n  x : ℕ"


def test_body_on_its_own_line_keeps_its_indentation():
    """Constructors written on their own lines stay aligned with each other."""
    inductive = constant("T", kind="inductive", info="inductive", signature="T : Type")

    shown = exact_statement(inductive, SourceBody("  | a\n  | b\n"))

    assert shown == "inductive T : Type\n  | a\n  | b"


def test_generated_definition_shows_lean_value():
    """Without a source body, the exported value is the definition."""
    definition = constant(
        "AddSubgroup.closure",
        kind="def",
        info="definition",
        signature=(
            "AddSubgroup.closure {G : Type u_1} [AddGroup G] (k : Set G) : "
            "AddSubgroup G"
        ),
        value="sInf\n  {K | k ⊆ (↑K : Set G)}",
    )

    shown = exact_statement(definition, None)

    assert shown.endswith(": AddSubgroup G :=\n  sInf\n    {K | k ⊆ (↑K : Set G)}")


def test_truncated_value_is_not_shown():
    """A value cut by the exporter's limit would mislead, so it is left out."""
    definition = constant(
        "d",
        kind="def",
        info="definition",
        signature="d : ℕ",
        value="1 + …",
        value_truncated=True,
    )

    assert exact_statement(definition, None) == "def d : ℕ"


def test_instance_of_a_proposition_shows_no_proof():
    """An instance whose body is a proof is shown as its signature."""
    instance = constant(
        "Pkg.inst", kind="instance", info="theorem", signature="Pkg.inst : Fact True"
    )

    shown = exact_statement(instance, SourceBody(":= ⟨trivial⟩", "Pkg", OPENS))

    assert shown == "instance Pkg.inst : Fact True"
