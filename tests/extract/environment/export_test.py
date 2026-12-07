"""Tests for reading statement exports and choosing the indexed constants."""

import pytest

from lean_explore.extract.environment.export import (
    exclusions,
    read_statement_export,
)
from tests.extract.environment.fixtures import (
    EXPORT,
    constant,
    include_pkg,
    write_export,
)

INDEXED = {
    "Pkg.sq",
    "Pkg.sq_def",
    "Pkg.Point",
    "Pkg.Point.ext",
    "Pkg.Point.ext_iff",
    "Pkg.instReprPoint",
    "Pkg.instInhabitedPoint",
    "Pkg.Point.add",
    "Pkg.Point.add_x",
    "Pkg.Point3",
    "Pkg.double",
    "Pkg.instNonemptyPoint",
    "Pkg.instInhabitedPoint3",
    "Pkg.addMul",
    "Pkg.Good",
    "Pkg.mul_eq_add",
    "Pkg.good_congr",
    "Pkg.Wrap",
    "Pkg.add_wrap",
    "Pkg.ulift_nonempty",
    "Pkg.refl_ok",
    "Pkg.Point.total",
    "Pkg.Point3.total",
    "Pkg.total_le",
    "Pkg.zeroOf",
    "Pkg.zeroOf_congr",
    "Pkg.seen",
    "Pkg.«term⟪_⟫»",
    "Pkg.unexpandSeen",
    "Pkg.seen_id",
    "Pkg.levels_same",
    "Pkg.shadowed",
    "Pkg.proof_sides",
    "Pkg.proof_inside",
    "Pkg.seen_add",
    "Pkg.Pos",
    "Pkg.half",
    "Pkg.half_proofs",
    "Pkg.sigma_domain",
}
"""The constants of the fixture package that are indexed."""


class TestReadStatementExport:
    """Reading an export file."""

    def test_reads_the_package_part(self):
        """Modules and constants of the package are kept, with their fields."""
        export = read_statement_export(EXPORT, include_pkg)

        assert export.lean_version == "4.32.0"
        assert export.modules == {"Pkg.Basic"}
        by_name = {c.name: c for c in export.constants}
        sq = by_name["Pkg.sq"]
        assert (sq.kind, sq.info, sq.range) == ("def", "definition", (5, 0, 6, 27))
        assert sq.signature == "Pkg.sq {α : Type} [Mul α] (a : α) : α"
        assert sq.value == "a * a"
        assert sq.docstring == "The square of an element. "
        assert by_name["Pkg.Point3"].extends == "Pkg.Point"
        assert "instance" in by_name["Pkg.instInhabitedPoint"].flags

    def test_scoped_and_local_instances(self):
        """A scoped instance is exported as one; Lean forgets a local one."""
        export = read_statement_export(EXPORT, include_pkg)
        by_name = {c.name: c for c in export.constants}

        scoped = by_name["Pkg.instNonemptyPoint"]
        local = by_name["Pkg.instInhabitedPoint3"]
        assert (scoped.kind, scoped.info, scoped.range) == (
            "instance",
            "theorem",
            (33, 0, 33, 45),
        )
        assert "instance" in scoped.flags
        assert (local.kind, local.range) == ("def", (36, 0, 36, 65))
        assert "instance" not in local.flags

    @pytest.mark.parametrize(
        ("name", "ambiguity", "disambiguation", "plain", "shown"),
        [
            (
                "Pkg.mul_eq_add",
                ("sides",),
                "named_argument",
                "a * b = a * b",
                "HMul.hMul (self := @instHMul Nat Pkg.addMul) a b = "
                "HMul.hMul (self := { hMul := Nat.add }) a b",
            ),
            (
                "Pkg.good_congr",
                ("hypothesis_conclusion",),
                "named_argument",
                "(h : Pkg.Good f) : Pkg.Good f",
                "(h : Pkg.Good (inst := Pkg.addMul) f) :\n"
                "  Pkg.Good (inst := { mul := Nat.add }) f",
            ),
            (
                "Pkg.add_wrap",
                ("sides",),
                "type_ascription",
                "a + b = a + b",
                "(a + b : Pkg.Wrap) = (a + b : Nat)",
            ),
            (
                "Pkg.ulift_nonempty",
                ("hypothesis_conclusion",),
                "universe_or_binder",
                "Nonempty (ULift Nat) → Nonempty (ULift Nat)",
                "Nonempty (ULift.{1, 0} Nat) → Nonempty (ULift.{2, 0} Nat)",
            ),
            (
                "Pkg.total_le",
                ("sides",),
                "function_name",
                "p.total ≤ p.total",
                "Pkg.Point.total p.toPoint ≤ Pkg.Point3.total p",
            ),
            (
                "Pkg.zeroOf_congr",
                ("sides",),
                "named_argument",
                "Pkg.zeroOf ⋯ = Pkg.zeroOf ⋯",
                "Pkg.zeroOf (p := p) ⋯ = Pkg.zeroOf (p := q) ⋯",
            ),
            (
                "Pkg.seen_id",
                ("hypothesis_conclusion",),
                "function_name",
                "(h : ⟪n⟫ = n) : ⟪n⟫ = n",
                "(h : Pkg.seen (fun k => k) n = n) : Pkg.seen id n = n",
            ),
            (
                "Pkg.proof_sides",
                ("sides",),
                "proof_term",
                "⋯ = ⋯",
                "congrArg f (Eq.refl a) = Eq.refl (f a)",
            ),
            (
                "Pkg.proof_inside",
                ("subterms",),
                "proof_term",
                "f ⋯ + 1 = (f ⋯).succ",
                "f (id h₁) + 1 = (f (id h₂)).succ",
            ),
            (
                "Pkg.seen_add",
                ("hypothesis_conclusion",),
                "explicit_path",
                "(h : ⟪n⟫ = n) : ⟪n⟫ = n",
                "Pkg.seen (fun (k : Nat) => "
                "@HAdd.hAdd Nat Nat Nat (@instHAdd Nat instAddNat) k k) n = n",
            ),
            (
                "Pkg.sigma_domain",
                ("subterms",),
                "type_ascription",
                "(h : [].length = 0) :\n"
                "  ((i : Fin [].length) × Fin (↑i : Nat)) = "
                "((i : Fin 0) × Fin (↑i : Nat))",
                "(h : ([] : List Nat).length = 0) :\n"
                "  ((i : Fin ([] : List Int).length) × Fin (↑i : Nat)) = "
                "((i : Fin 0) × Fin (↑i : Nat))",
            ),
        ],
    )
    def test_parts_that_print_the_same(
        self, name, ambiguity, disambiguation, plain, shown
    ):
        """A signature whose parts print alike is printed again to tell them apart."""
        export = read_statement_export(EXPORT, include_pkg)
        by_name = {c.name: c for c in export.constants}

        found = by_name[name]
        assert (found.ambiguity, found.disambiguation) == (ambiguity, disambiguation)
        assert found.signature_plain is not None
        assert found.signature_plain.endswith(plain)
        assert found.signature is not None
        assert found.signature.endswith(shown)

    @pytest.mark.parametrize(
        ("name", "signature"),
        [
            ("Pkg.refl_ok", "Pkg.refl_ok (n : Nat) : n = n"),
            (
                "Pkg.levels_same",
                "Pkg.levels_same (α : Sort u) (β : Sort v) : PUnit.unit = PUnit.unit",
            ),
            (
                "Pkg.shadowed",
                "Pkg.shadowed (n : Nat) (h : 0 = 0) : (∀ (n : Nat), 0 = 0) → 0 = 0",
            ),
            (
                "Pkg.half_proofs",
                "Pkg.half_proofs (n : Nat) (h₁ h₂ : Pkg.Pos n) : "
                "Pkg.half n = Pkg.half n",
            ),
        ],
    )
    def test_same_terms_are_not_ambiguous(self, name, signature):
        """Parts that are the same term are left as printed.

        So are parts whose universe levels are written differently, as
        ``max u v + 1`` and ``max (u + 1) (v + 1)``, parts that use
        different variables of one name, as the numerals of ``Fin (n + 1)``
        inside and outside ``∀ n``, and parts that differ only in a proof
        inside a hidden argument.
        """
        export = read_statement_export(EXPORT, include_pkg)
        by_name = {c.name: c for c in export.constants}

        found = by_name[name]
        assert (found.signature, found.disambiguation) == (signature, None)
        assert export.duplicates_dropped == 0

    def test_other_packages_are_left_out(self, tmp_path):
        """A module outside the package contributes nothing."""
        path = write_export(
            tmp_path / "e.jsonl",
            [
                {"name": "A.x", "module": "A", "kind": "theorem"},
                {"name": "B.y", "module": "B", "kind": "theorem"},
            ],
            ["A", "B"],
        )

        export = read_statement_export(path, lambda module: module == "A")

        assert export.modules == {"A"}
        assert [c.name for c in export.constants] == ["A.x"]

    @pytest.mark.parametrize(
        ("first_line", "message"),
        [
            ('{"name": "x"}', "not a statement export"),
            ('{"schema": "lean-explore-statements", "version": 99}', "version 99"),
        ],
    )
    def test_rejects_other_files(self, tmp_path, first_line, message):
        """A file without the expected header is refused."""
        path = tmp_path / "e.jsonl"
        path.write_text(first_line + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match=message):
            read_statement_export(path, include_pkg)


class TestExclusions:
    """Which constants are indexed, and why the others are not."""

    def test_fixture_package(self):
        """Lean's auxiliary constants, fields, mk and helpers are left out."""
        export = read_statement_export(EXPORT, include_pkg)

        reasons = exclusions(export.constants)

        assert {c.name for c in export.constants} - set(reasons) == INDEXED
        assert reasons["Pkg.Point.rec"] == "no declaration range"
        assert reasons["Pkg.Point.x"] == "structure field"
        assert reasons["Pkg.Point.mk"] == "mk constructor"
        assert reasons["_private.Pkg.Basic.0.Pkg.hidden"] == "private"
        assert reasons["Pkg.double.go"] == "auxiliary definition of Pkg.double"
        assert reasons["Pkg.instReprPoint.repr"] == (
            "auxiliary definition of Pkg.instReprPoint"
        )

    @pytest.mark.parametrize(
        ("flag", "reason"),
        [
            ("internal_detail", "internal name"),
            ("aux_recursor", "auxiliary recursor"),
            ("no_confusion", "noConfusion"),
            ("recursor", "recursor"),
            ("matcher", "matcher"),
            ("reserved", "reserved name"),
            ("projection", "structure field"),
        ],
    )
    def test_flags(self, flag, reason):
        """Each of Lean's predicates for auxiliary constants excludes one."""
        assert exclusions([constant("c", flags=frozenset({flag}))]) == {"c": reason}

    def test_indexed_kinds(self):
        """Instances, written constructors and deprecated aliases are indexed."""
        constants = [
            constant("i", kind="instance", flags=frozenset({"instance"})),
            constant("T.cons", kind="constructor"),
            constant("old", flags=frozenset({"deprecated"})),
        ]

        assert exclusions(constants) == {}

    def test_attribute_constant_inside_its_parent_is_indexed(self):
        """A constant recorded at an attribute before the name is no helper."""
        parent = constant(
            "S", kind="structure", range=(1, 0, 9, 0), selection=(2, 10, 2, 11)
        )
        generated = constant("S.ext", range=(1, 2, 1, 5), selection=(1, 2, 1, 5))
        helper = constant(
            "S.go", kind="def", range=(5, 2, 5, 9), selection=(5, 2, 5, 4)
        )

        assert exclusions([parent, generated, helper]) == {
            "S.go": "auxiliary definition of S"
        }
