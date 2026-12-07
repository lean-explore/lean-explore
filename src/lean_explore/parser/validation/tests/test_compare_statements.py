"""Check the pure functions that compare shown statements with Lean telescopes."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_statements import (  # noqa: E402
    Facts,
    Run,
    SourceBinder,
    Sources,
    _add_inductive_header,
    _add_structure_header,
    _declaration_record,
    _field_updates,
    _groups,
    after_colon_binders,
    apply_binder_updates,
    blank_comments,
    bound_in,
    compare_all,
    compare_declaration,
    compare_shape,
    constructor_parameters_implicit,
    identifiers,
    indexable_keys,
    instance_match_level,
    instance_shape,
    is_indexable,
    lean_key,
    match_instances,
    name_confidence,
    normalize_argument,
    normalize_type,
    own_binders,
    parse_binder_list,
    projection_parameters_implicit,
    provenance,
    redeclared_after,
    through_parent,
    type_mentions,
    user_name,
    variable_line,
)


def lean_binder(name, info, type_text, deps=(), hygienic=False, **extra):
    """Build a telescope binder as DumpStatements.lean writes it."""
    binder = {"name": name, "info": info, "type": type_text, "deps": list(deps)}
    if hygienic:
        binder["hygienic"] = True
    binder.update(extra)
    return binder


def names_and_brackets(binders):
    """Reduce binders to comparable tuples."""
    return [(binder.names, binder.type, binder.bracket) for binder in binders]


class ParsingTests(unittest.TestCase):
    """Read binders from variable lines, signatures and types."""

    def test_variable_line_spans_lines_inside_brackets(self):
        """A binder type may break a line; the line ends outside brackets."""
        statement = (
            "namespace Foo\nopen Bar\nvariable {α : Type*} (f : α →\n  α) [Group α]\n"
            "theorem t : f = f"
        )
        self.assertEqual(
            variable_line(statement), "{α : Type*} (f : α →\n  α) [Group α]"
        )
        self.assertIsNone(variable_line("namespace Foo\ntheorem t : True"))

    def test_binder_list_forms(self):
        """Typed, untyped, anonymous instance, strict and default-valued binders."""
        binders = parse_binder_list(
            "{M} (R : Type*) [Monoid M] [i : Fintype M] ⦃x y : M⦄ {{z : M}} "
            "(n : ℕ := 3) b",
            "variable",
        )
        self.assertEqual(
            names_and_brackets(binders),
            [
                (["M"], "", "{"),
                (["R"], "Type*", "("),
                ([], "Monoid M", "["),
                (["i"], "Fintype M", "["),
                (["x", "y"], "M", "⦃"),
                (["z"], "M", "{{"),
                (["n"], "ℕ", "("),
                (["b"], "", ""),
            ],
        )

    def test_comments_and_universes_are_not_binders(self):
        """Comments may hold brackets; ``.{u}`` is not a binder."""
        binders = own_binders(".{u} (x : α) -- (y : β)\n /- [Group α] -/ {z : α} :")
        self.assertEqual(
            names_and_brackets(binders), [(["x"], "α", "("), (["z"], "α", "{")]
        )

    def test_binder_updates(self):
        """``{t}`` after ``[t : T]`` declares ``{t : T}``; new names stay."""
        binders = apply_binder_updates(
            parse_binder_list("{R A : Type*} [t : T R] (A) {t} {M}", "variable")
        )
        self.assertEqual(
            names_and_brackets(binders),
            [
                (["R"], "Type*", "{"),
                (["A"], "Type*", "("),
                (["t"], "T R", "{"),
                (["M"], "", "{"),
            ],
        )

    def test_default_without_type(self):
        """``(simpOnly := false)`` binds one name."""
        binders = own_binders(" (cfg : Syntax) (simpOnly := false) : ")
        self.assertEqual([binder.names for binder in binders], [["cfg"], ["simpOnly"]])

    def test_own_binders_stop_at_structure_keywords(self):
        """``extends`` and ``where`` end a structure's parameters."""
        binders = own_binders(" (α : Type) [Preorder α] extends Bar α where")
        self.assertEqual(len(binders), 2)

    def test_after_colon_binders(self):
        """Pi binder lists, binder predicates, dependent and plain arrows."""
        binders = after_colon_binders("∀ x ∈ s, ∀ {y : α}, (h : x = y) → p x → q y")
        self.assertEqual(
            [(binder.names, binder.bracket) for binder in binders],
            [(["x"], "("), ([], "("), (["y"], "{"), (["h"], "("), ([], "(")],
        )

    def test_after_colon_respects_looser_operators(self):
        """``a → b ↔ c`` is an equivalence; a lambda's arrow binds nothing."""
        self.assertEqual(after_colon_binders("p → q ↔ r"), [])
        self.assertEqual(after_colon_binders("f = fun x ↦ x"), [])
        self.assertEqual(len(after_colon_binders("p → ∃ x, q x → r")), 1)
        self.assertEqual(after_colon_binders("α →+* β"), [])

    def test_blank_comments_keeps_offsets(self):
        """Comments and string contents become spaces."""
        text = 'a /- b /- c -/ d -/ e "x(y" -- f\ng'
        blanked = blank_comments(text)
        self.assertEqual(len(blanked), len(text))
        self.assertEqual(blanked.split(), ["a", "e", '"', '"', "g"])

    def test_mixed_pi_binder_list(self):
        """``∀ t (ht : p t), q`` binds a bare name and a typed group."""
        binders = after_colon_binders("∀ t (ht : p t), q t")
        self.assertEqual([binder.names for binder in binders], [["t"], ["ht"]])


class IdentifierTests(unittest.TestCase):
    """Read identifiers and binding sites the way Lean tokenizes them."""

    def test_postfix_notation_and_operator_tokens(self):
        """``αᵒᵈ`` mentions ``α``; ``L`` in ``→L[𝕜]`` belongs to the operator."""
        self.assertEqual(identifiers("Monoid αᵒᵈ"), ["Monoid", "α"])
        self.assertEqual(identifiers("E →L[𝕜] F"), ["E", "𝕜", "F"])
        self.assertEqual(identifiers("x₁ ≃ₗ[R] y"), ["x₁", "R", "y"])
        self.assertEqual(identifiers("f.comp g h.1"), ["f.comp", "g", "h.1"])
        self.assertEqual(identifiers("f : C(X, Y)"), ["f", "X", "Y"])
        self.assertEqual(identifiers("G ≃+c[a, b] H"), ["G", "a", "b", "H"])
        self.assertEqual(identifiers("v[i]"), ["v", "i"])
        self.assertEqual(identifiers("g : R[X]"), ["g", "R"])
        self.assertEqual(identifiers("p (.restrict s <| .id 𝕜)"), ["p", "s", "𝕜"])
        self.assertEqual(identifiers("(f x).comp g"), ["f", "x", "g"])
        self.assertEqual(identifiers("∫ x in a..b, f x"), ["x", "a", "b", "f", "x"])

    def test_bound_in(self):
        """Binder notation, anonymous constructor patterns and dependent arrows."""
        self.assertEqual(bound_in("∀ x ∈ s, ∃ y, f x = y"), {"x", "y"})
        self.assertEqual(bound_in("fun ⟨a, b⟩ ↦ a + b"), {"a", "b"})
        self.assertEqual(bound_in("(n : ℕ) → Fin n"), {"n"})
        self.assertEqual(bound_in("[Group G] → G"), set())
        self.assertEqual(bound_in("∀ᶠ j in l, p j"), {"j"})
        self.assertEqual(bound_in("s = {x | p x}"), {"x"})
        self.assertEqual(bound_in("{ x : M // 0 < x }"), {"x"})
        self.assertEqual(bound_in("F where\n  obj R := f R"), {"R"})
        self.assertEqual(bound_in("{x | p x} = ∀ y, q y", pi_only=True), {"y"})
        self.assertEqual(bound_in("Finset (Σ' (X Y : C), X ⟶ Y)"), {"X", "Y"})
        self.assertEqual(bound_in("⋃₀ {(s : Set X) | IsCompact s}"), {"s"})

    def test_type_mentions_skip_universes_and_bound_names(self):
        """A universe level and a bound name are not mentions of a variable."""
        candidates = {"u", "n", "α"}
        self.assertEqual(type_mentions("Type u", candidates), set())
        self.assertEqual(type_mentions("(n : ℕ) → Fin n → α", candidates), {"α"})


class NormalizationTests(unittest.TestCase):
    """Bring written and printed types to a common form."""

    def test_normalize_type(self):
        """Coercions, universes, lambdas and redundant parentheses."""
        self.assertEqual(normalize_type("Fintype ↑s"), "Fintype s")
        self.assertEqual(normalize_type("Type u_1"), normalize_type("Type*"))
        self.assertEqual(normalize_type("(Inhabited (α))"), "Inhabited α")
        self.assertEqual(normalize_type("λ x => f x"), normalize_type("fun x ↦ f x"))
        self.assertEqual(normalize_type("Category.{v} C"), "Category C")
        self.assertEqual(normalize_type("Type*"), normalize_type("Type u"))

    def test_normalize_argument_drops_ascription(self):
        """``(1 : α)`` is printed ``1``."""
        self.assertEqual(normalize_argument("(1 : α)"), "1")
        self.assertEqual(normalize_argument("f (x : α) y"), "f x y")

    def test_instance_shape(self):
        """Pi prefixes, field notation on a local and ``@``."""
        shape = instance_shape("∀ i, Fintype (β i)", frozenset({"β"}))
        self.assertEqual(
            (shape.pi, shape.head, shape.arguments), (1, "Fintype", ["β i"])
        )
        shape = instance_shape("p.IsPrime", frozenset({"p"}))
        self.assertEqual((shape.head, shape.arguments), ("IsPrime", ["p"]))
        shape = instance_shape("@Module R M _ _", frozenset())
        self.assertEqual(
            (shape.head, shape.arguments), ("Module", ["R", "M", "_", "_"])
        )

    def test_instance_levels(self):
        """Text, head and skeleton levels, and a head that does not resolve."""
        locals_ = frozenset({"R", "M", "p", "s"})
        module = lean_binder(
            "inst",
            "instImplicit",
            "Module R M",
            hygienic=True,
            **{"class": "Module", "args": ["R", "M"], "pi": 0},
        )
        written = SourceBinder([], "Module R M", "[", "variable")
        self.assertEqual(instance_match_level(written, module, locals_), 1)
        prime = lean_binder(
            "inst",
            "instImplicit",
            "Fact p.Prime",
            hygienic=True,
            **{"class": "Fact", "args": ["p.Prime"], "pi": 0},
        )
        written = SourceBinder([], "Fact (Nat.Prime p)", "[", "variable")
        self.assertEqual(instance_match_level(written, prime, locals_), 3)
        finite = lean_binder(
            "inst",
            "instImplicit",
            "Module.Finite R M",
            hygienic=True,
            **{"class": "Module.Finite", "args": ["R", "M"], "pi": 0},
        )
        written = SourceBinder([], "Finite  R M", "[", "variable")
        self.assertEqual(instance_match_level(written, finite, locals_), 2)
        written = SourceBinder([], "Finite R", "[", "variable")
        self.assertEqual(instance_match_level(written, finite, locals_), 0)
        module = lean_binder(
            "inst",
            "instImplicit",
            "Module R[X] M",
            hygienic=True,
            **{"class": "Module", "args": ["R[X]", "M"], "pi": 0},
        )
        written = SourceBinder([], "Module (Polynomial R) M", "[", "variable")
        self.assertEqual(instance_match_level(written, module, locals_), 4)
        written = SourceBinder([], "Module (Polynomial s) M", "[", "variable")
        self.assertEqual(instance_match_level(written, module, locals_), 0)
        decidable = lean_binder(
            "inst",
            "instImplicit",
            "DecidableRel Disjoint",
            hygienic=True,
            **{"class": "DecidableRel", "args": ["Disjoint"], "pi": 0},
        )
        written = SourceBinder([], "DecidableRel (@Disjoint s _ _)", "[", "variable")
        self.assertEqual(instance_match_level(written, decidable, locals_), 0)
        decidable["dep_names"] = ["s"]
        self.assertEqual(instance_match_level(written, decidable, locals_), 4)

    def test_explicit_named_and_projected_forms(self):
        """``@C α p``, ``C (α := α) p`` and ``w.1.C v.1`` match Lean's print."""
        locals_ = frozenset({"α", "L", "w", "v"})
        decidable = lean_binder(
            "inst",
            "instImplicit",
            "DecidableRel Disjoint",
            hygienic=True,
            **{"class": "DecidableRel", "args": ["Disjoint"], "pi": 0},
        )
        decidable["dep_names"] = ["α"]
        written = SourceBinder([], "DecidableRel (α := α) Disjoint", "[", "variable")
        self.assertEqual(instance_match_level(written, decidable, locals_), 2)
        lawson = lean_binder(
            "inst",
            "instImplicit",
            "Topology.IsLawson α",
            hygienic=True,
            **{"class": "Topology.IsLawson", "args": ["α"], "pi": 0},
        )
        lawson["dep_names"] = ["α", "L"]
        written = SourceBinder([], "@IsLawson α _ L", "[", "variable")
        self.assertEqual(instance_match_level(written, lawson, locals_), 4)
        lies = lean_binder(
            "inst",
            "instImplicit",
            "(↑w).LiesOver ↑v",
            hygienic=True,
            **{"class": "Valuation.LiesOver", "args": ["↑w", "↑v"], "pi": 0},
        )
        written = SourceBinder([], "w.1.LiesOver v.1", "[", "variable")
        self.assertEqual(instance_match_level(written, lies, locals_), 3)

    def test_trailing_lambda_and_pi_instance_group(self):
        """``fun`` and ``<|`` end the arguments; ``[∀ t : s, C t]`` is anonymous."""
        shape = instance_shape("DecidablePred fun x : H ↦ x = 0", frozenset())
        self.assertEqual(shape.arguments, ["fun x : H ↦ x = 0"])
        shape = instance_shape("Fintype <| stabilizer α b", frozenset())
        self.assertEqual(shape.arguments, ["stabilizer α b"])
        shape = instance_shape("e.inverse.IsDenseSubsite K J", frozenset({"e"}))
        self.assertEqual(
            (shape.head, shape.arguments), ("IsDenseSubsite", ["e.inverse", "K", "J"])
        )
        (group,) = parse_binder_list("[∀ t : s, Small.{u} t]", "own")
        self.assertEqual((group.names, group.type), ([], "∀ t : s, Small.{u} t"))
        (group,) = parse_binder_list("[DecidablePred fun x : H ↦ x = 0]", "own")
        self.assertEqual(group.names, [])
        self.assertEqual(
            normalize_argument("fun x : H ↦ x = 0"), normalize_argument("fun x ↦ x = 0")
        )
        (group,) = parse_binder_list("[inst : Group G]", "own")
        self.assertEqual((group.names, group.type), (["inst"], "Group G"))

    def test_field_notation_on_a_constant(self):
        """``Language.empty.Structure M`` is ``Language.Structure`` applied."""
        structure = lean_binder(
            "inst",
            "instImplicit",
            "FirstOrder.Language.empty.Structure M",
            hygienic=True,
            **{
                "class": "FirstOrder.Language.Structure",
                "args": ["FirstOrder.Language.empty", "M"],
                "pi": 0,
            },
        )
        written = SourceBinder([], "Language.empty.Structure M", "[", "own")
        self.assertEqual(instance_match_level(written, structure, frozenset({"M"})), 3)

    def test_after_colon_anonymous_pi_hypothesis(self):
        """``(∀ s, p s) →`` and ``∀ᵐ x, p x →`` open no named binder."""
        binders = after_colon_binders("∀ {d : D}, (∀ s : S, p s) → q d")
        self.assertEqual([binder.names for binder in binders], [["d"], []])
        self.assertEqual(after_colon_binders("∀ᵐ x, x ∈ s → ∀ c ∈ s, p c"), [])

    def test_field_notation_on_a_term(self):
        """``(shiftFunctor C n).Additive`` applies ``Additive`` to the term."""
        shape = instance_shape("∀ (n : ℤ), (shiftFunctor C n).Additive", frozenset())
        self.assertEqual(
            (shape.pi, shape.head, shape.arguments),
            (1, "Additive", ["shiftFunctor C n"]),
        )

    def test_match_instances_is_one_to_one(self):
        """Two equal written instances cannot both match; the later one does."""
        group = lean_binder(
            "inst",
            "instImplicit",
            "Group G",
            hygienic=True,
            **{"class": "Group", "args": ["G"], "pi": 0},
        )
        written = [SourceBinder([], "Group G", "[", "variable")] * 2
        pairs, extra, missing = match_instances(written, [group], frozenset({"G"}))
        self.assertEqual((len(pairs), extra, missing), (1, [0], []))


class DeclarationTests(unittest.TestCase):
    """Compare a whole shown statement with a telescope."""

    def telescope(self):
        """``{G : Type u_1} [Group G] (a b : G)``."""
        return [
            lean_binder("G", "implicit", "Type u_1"),
            lean_binder(
                "inst",
                "instImplicit",
                "Group G",
                deps=[0],
                hygienic=True,
                **{"class": "Group", "args": ["G"], "pi": 0},
            ),
            lean_binder("a", "default", "G", deps=[0]),
            lean_binder("b", "default", "G", deps=[0]),
        ]

    def test_exact(self):
        """Variables and own binders together give the telescope."""
        statement = (
            "variable {G : Type*} [Group G]\ntheorem t (a b : G) : a * b = b * a"
        )
        shown = {"binders_text": " (a b : G) : ", "type_text": "a * b = b * a"}
        comparison, _ = compare_declaration(statement, shown, self.telescope(), Facts())
        self.assertEqual(comparison.status, "exact")

    def test_missing_instance_and_extra_variable(self):
        """A dropped instance is missing; an unused variable is extra."""
        statement = "variable {G : Type*} (c : G)\ntheorem t (a b : G) : a * b = b * a"
        shown = {"binders_text": " (a b : G) : ", "type_text": "a * b = b * a"}
        comparison, _ = compare_declaration(statement, shown, self.telescope(), Facts())
        self.assertEqual(comparison.status, "mismatch")
        self.assertEqual(comparison.instances, "missing")
        self.assertEqual(comparison.extra_names, ["c"])

    def test_auto_bound_and_binder_info(self):
        """An undeclared mentioned name is auto-bound; a wrong bracket is reported."""
        statement = "theorem t [Group G] {a b : G} : a * b = b * a"
        shown = {
            "binders_text": " [Group G] {a b : G} : ",
            "type_text": "a * b = b * a",
        }
        comparison, _ = compare_declaration(statement, shown, self.telescope(), Facts())
        self.assertIn(("auto-bound", "G"), comparison.additions)
        self.assertEqual(
            sorted(comparison.info),
            [("a", "{", "default"), ("b", "{", "default")],
        )

    def test_declared_name_is_not_auto_bound(self):
        """A name some variable command declares is missing, not auto-bound."""
        statement = "theorem t [Group G] (a b : G) : a * b = b * a"
        shown = {
            "binders_text": " [Group G] (a b : G) : ",
            "type_text": "a * b = b * a",
        }
        facts = Facts(declared_names=frozenset({"G"}))
        comparison, _ = compare_declaration(statement, shown, self.telescope(), facts)
        self.assertEqual(comparison.missing_names, ["G"])

    def test_shown_type_using_other_variable(self):
        """A shown type that uses a variable Lean's type does not is a mismatch."""
        telescope = [
            lean_binder("n", "default", "ℕ"),
            lean_binder("m", "default", "ℕ"),
            lean_binder("v", "default", "Fin n", deps=[0]),
        ]
        statement = "variable (n m : ℕ) (v : Fin m)\ntheorem t : v = v"
        shown = {"binders_text": " : ", "type_text": "v = v"}
        comparison, _ = compare_declaration(statement, shown, telescope, Facts())
        self.assertEqual(comparison.types, [("v", ["m"], ["n"])])

    def test_constructor_parameters_are_implicit(self):
        """An explicit parameter of an inductive is implicit in a constructor."""
        telescope = [
            lean_binder("α", "implicit", "Type"),
            lean_binder("a", "default", "α", deps=[0]),
        ]
        statement = "variable (α : Type)\n| leaf (a : α)"
        shown = {"binders_text": " (a : α)", "type_text": None}
        comparison, binders = compare_declaration(statement, shown, telescope, Facts())
        self.assertEqual(comparison.status, "mismatch")
        constructor_parameters_implicit(comparison, binders)
        self.assertEqual(comparison.status, "lean-additions")
        self.assertEqual(
            comparison.additions, [("constructor-parameter-implicit", "α")]
        )

    def test_constructor_keeps_its_own_binders_after_the_header(self):
        """A constructor shown below its type's header has both sets of binders."""
        header = "inductive G (r : R) (a : A) : A → Prop"
        constructor = "| single {b : A} : r a b → G r a b"
        source = f"{header}\n{constructor}".encode()

        def span(text: str) -> list[int]:
            start = source.index(text.encode())
            return [start, 0, 0, start + len(text.encode()), 0, 0]

        parent = {
            "kind": "inductive",
            "signature": span(header),
            "selection": span("G"),
            "type": span("A → Prop"),
        }
        record = {
            "statement": f"{header}\n{constructor}",
            "binders_text": " {b : A} : ",
        }
        declaration = {"kind": "constructor", "parent": 0}
        _add_inductive_header(record, declaration, {0: parent}, source)
        self.assertEqual(
            [binder.names for binder in own_binders(record["binders_text"])],
            [["r"], ["a"], ["b"]],
        )
        self.assertEqual(
            [binder.names for binder in own_binders(record["parameters_text"])],
            [["r"], ["a"]],
        )

    @staticmethod
    def structure_records(source: bytes, header: str, kind: str):
        """Parser records of a structure ``S`` and its members in ``source``."""

        def span(text: str, after: int = 0) -> list[int]:
            start = source.index(text.encode(), after)
            return [start, 0, 0, start + len(text.encode()), 0, 0]

        parent = {
            "kind": kind,
            "name": "S",
            "parent": None,
            "signature": span(header),
            "selection": span("S"),
            "type": None,
        }
        group = source.index(b"(a b")
        field_a, field_b = (
            {
                "kind": "field",
                "name": f"S.{name}",
                "parent": 0,
                "signature": span("(a b : α)"),
                "selection": span(name, group),
                "type": span("α", group),
                "type_text": "α",
            }
            for name in ("a", "b")
        )
        field_f = {
            "kind": "field",
            "name": "S.f",
            "parent": 0,
            "signature": span("f (n : ℕ) : α"),
            "selection": span("f (n"),
            "type": span("α", source.index(b"f (n")),
            "type_text": "α",
        }
        field_f["selection"][3] = field_f["selection"][0] + 1
        parent_projection = {
            "kind": "parent_projection",
            "name": "S.toInhabited",
            "parent": 0,
            "signature": span("Inhabited α", source.index(b"extends")),
            "selection": span("Inhabited α", source.index(b"extends")),
            "type": None,
        }
        return {0: parent, 1: parent_projection, 2: field_a, 3: field_b, 4: field_f}

    def test_field_shown_under_its_structure_header(self):
        """A projection has the header's binders, then ``self``, then its own."""
        header = "structure S (α : Type) [Inhabited α] extends Inhabited α"
        source = f"{header} where\n  (a b : α)\n  f (n : ℕ) : α\n".encode()
        by_index = self.structure_records(source, header, "structure")
        record = {
            "statement": f"variable (m : ℕ)\n{header} where\n  f (n : ℕ) : α",
            "binders_text": " (n : ℕ) : ",
        }
        _add_structure_header(record, by_index[4], by_index, source)
        self.assertEqual(
            names_and_brackets(own_binders(record["binders_text"])),
            [
                (["α"], "Type", "("),
                ([], "Inhabited α", "["),
                (["self"], "S m α", "("),
                (["n"], "ℕ", "("),
            ],
        )
        self.assertEqual(record["parameters_text"].strip(), "(α : Type) [Inhabited α]")
        # A field in a group has no binders of its own.
        record = {"statement": f"{header} where\n  (a b : α)", "binders_text": " b : "}
        _add_structure_header(record, by_index[2], by_index, source)
        self.assertEqual(
            [binder.names for binder in own_binders(record["binders_text"])],
            [["α"], [], ["self"]],
        )

    def test_constructor_of_a_structure_takes_parents_and_fields(self):
        """A structure's constructor takes its parameters, parents and fields."""
        header = "class S (α : Type) [Inhabited α] extends Inhabited α"
        source = f"{header} where\n  (a b : α)\n  f (n : ℕ) : α\n".encode()
        by_index = self.structure_records(source, header, "class")
        record = {"statement": source.decode(), "binders_text": " :: "}
        constructor = {"kind": "constructor", "name": "S.mk", "parent": 0}
        _add_structure_header(record, constructor, by_index, source)
        self.assertEqual(
            names_and_brackets(own_binders(record["binders_text"])),
            [
                (["α"], "Type", "("),
                ([], "Inhabited α", "["),
                (["toInhabited"], "Inhabited α", "("),
                (["a"], "α", "("),
                (["b"], "α", "("),
                (["f"], "∀ (n : ℕ), α", "("),
            ],
        )

    def test_field_binder_update_gives_the_parameter_its_brackets(self):
        """``(f)`` in a field makes the header's ``f`` explicit; ``{x}`` is its own."""
        parameters, own = _field_updates(
            " {X Y : Scheme} {f : X ⟶ Y} [inst : Fact p]",
            " (f) [inst] {x} (U : Y.Opens) : ",
        )
        self.assertEqual(
            names_and_brackets(own_binders(parameters)),
            [
                (["X", "Y"], "Scheme", "{"),
                (["f"], "X ⟶ Y", "("),
                (["inst"], "Fact p", "["),
            ],
        )
        self.assertEqual(
            names_and_brackets(own_binders(own)),
            [(["x"], "", "{"), (["U"], "Y.Opens", "(")],
        )
        unchanged = (" (R : Type*)", " (n : ℕ) : ")
        self.assertEqual(_field_updates(*unchanged), unchanged)

    def test_class_projection_parameters_are_implicit(self):
        """A class's parameters, instances included, are implicit in a projection."""
        telescope = [
            lean_binder("R", "implicit", "Type u_1"),
            lean_binder("inst", "implicit", "Semiring R", deps=[0], hygienic=True),
            lean_binder(
                "self",
                "instImplicit",
                "C R",
                deps=[0, 1],
                **{"class": "C", "args": ["R"], "pi": 0},
            ),
            lean_binder("r", "strictImplicit", "R", deps=[0]),
        ]
        statement = "class C (R : Type*) [Semiring R] where\n  f ⦃r : R⦄ : r = r"
        parameters = " (R : Type*) [Semiring R]"
        shown = {
            "binders_text": f"{parameters} [self : C R]  ⦃r : R⦄ : ",
            "type_text": "r = r",
        }
        comparison, binders = compare_declaration(statement, shown, telescope, Facts())
        self.assertEqual(comparison.status, "mismatch")
        projection_parameters_implicit(
            comparison, binders, own_binders(parameters), True
        )
        self.assertEqual(comparison.status, "lean-additions")
        self.assertEqual(
            comparison.additions,
            [
                ("projection-parameter-implicit", "R"),
                ("class-parameter-implicit", "Semiring R"),
            ],
        )

    def test_priority_of_an_anonymous_instance_is_not_a_binder(self):
        """``(priority := …)`` after ``instance`` is not a binder; a default is."""

        def names(source: bytes, kind: str, selected: bytes) -> list[list[str]]:
            def span(text: bytes) -> list[int]:
                start = source.index(text)
                return [start, 0, 0, start + len(text), 0, 0]

            declaration = {
                "file": "A.lean",
                "module": "A",
                "index": 0,
                "name": "instFoo",
                "kind": kind,
                "generated": kind == "instance",
                "approximate": False,
                "origin": None,
                "parent": None,
                "modifiers": [],
                "range": span(source),
                "selection": span(selected),
                "signature": span(source),
                "type": span(b"Foo f"),
            }
            record = _declaration_record(declaration, source, True)
            return [binder.names for binder in own_binders(record["binders_text"])]

        tail = b" (priority := low + 1) (f : X) : Foo f := sorry"
        self.assertEqual(names(b"instance" + tail, "instance", b"instance"), [["f"]])
        self.assertEqual(names(b"def foo" + tail, "def", b"foo"), [["priority"], ["f"]])

    def test_instance_on_shadowed_variable(self):
        """An instance before a redeclaration of its variable is about the old one."""
        variables = parse_binder_list(
            "{R : Type*} [CommRing R] {R : Type*}", "variable"
        )
        self.assertTrue(redeclared_after(variables, variables[1]))
        variables = parse_binder_list(
            "{R : Type*} [CommRing R] {S : Type*}", "variable"
        )
        self.assertFalse(redeclared_after(variables, variables[1]))


class ShapeAndNameTests(unittest.TestCase):
    """Generated shapes, private names and doc-gen4's filter."""

    def test_compare_shape(self):
        """Same names and infos, added trailing binders, or a different shape."""
        parent = [
            lean_binder("M", "implicit", "Type u"),
            lean_binder("x", "default", "M"),
        ]
        extended = [*parent, lean_binder("y", "default", "M")]
        renamed = [parent[0], lean_binder("z", "default", "M")]
        self.assertEqual(compare_shape(parent, parent), "same")
        self.assertEqual(compare_shape(parent, extended), "extended")
        self.assertEqual(compare_shape(extended, parent), "shortened")
        strict = [parent[0], lean_binder("x", "strictImplicit", "M")]
        implicit = [parent[0], lean_binder("x", "implicit", "M")]
        self.assertEqual(compare_shape(strict, implicit), "same")
        self.assertEqual(compare_shape(implicit, strict), "differs")
        self.assertEqual(compare_shape(parent, renamed), "differs")

    def test_user_name(self):
        """Private names lose their module prefix."""
        self.assertEqual(user_name("_private.Mathlib.A.B.0.Foo.bar"), "Foo.bar")
        self.assertEqual(user_name("Foo.bar"), "Foo.bar")

    def test_is_indexable(self):
        """Ranges, internal flags, constructors and projections."""
        record = {"range": [1, 0, 1, 5], "flags": [], "kind": "theorem"}
        self.assertTrue(is_indexable(record))
        self.assertFalse(is_indexable({**record, "flags": ["matcher"]}))
        self.assertFalse(is_indexable({**record, "flags": ["internal_detail"]}))
        self.assertFalse(is_indexable({**record, "kind": "ctor"}))
        self.assertFalse(is_indexable({"flags": [], "kind": "theorem"}))

    def test_duplicate_parent_projection_is_not_indexable(self):
        """A ``toFoo`` constant on the lines of another kept constant is dropped."""
        base = {"module": "M", "flags": [], "kind": "def", "range": [3, 0, 5, 1]}
        structure = {**base, "name": "A", "kind": "inductive"}
        parent = {**base, "name": "A.toB"}
        alone = {**base, "name": "A.toC", "range": [7, 0, 7, 9]}
        keys = indexable_keys([structure, parent, alone])
        self.assertEqual(keys, {lean_key(structure), lean_key(alone)})

    def test_notations_before(self):
        """A notation's token and the names of its expansion, by line."""
        with tempfile.TemporaryDirectory() as root:
            source = 'variable (p : ℕ)\nlocal notation "𝕎" => WittVector p\n'
            (Path(root) / "A.lean").write_text(source, encoding="utf-8")
            sources = Sources(Path(root))
            self.assertEqual(sources.notations_before("A.lean", 2), ())
            self.assertEqual(
                sources.notations_before("A.lean", 3),
                (("𝕎", frozenset({"WittVector", "p"})),),
            )

    def test_groups_by_confidence(self):
        """A stored declaration counts under its confidence and each heuristic."""
        record = {"generated": False, "kind": "theorem", "stored": True}
        lean = {"kind": "theorem"}
        self.assertNotIn("stored-confidence:exact", _groups(record, lean))
        flagged = {
            **record,
            "confidence": "approximated",
            "heuristics": ["class-variable", "out-param"],
        }
        groups = _groups(flagged, lean)
        self.assertIn("stored-confidence:approximated", groups)
        self.assertIn("stored-heuristic:class-variable", groups)
        self.assertIn("stored-heuristic:out-param", groups)

    def test_groups_by_name_confidence(self):
        """A stored declaration counts under the confidence of its name."""
        lean = {"kind": "instance"}
        record = {"generated": True, "kind": "instance", "stored": True}
        low = {**record, "approximate": True, "low_confidence": True}
        self.assertIn("stored-name-confidence:exact", _groups(record, lean))
        self.assertIn("stored-name-confidence:low", _groups(low, lean))
        self.assertEqual(
            name_confidence({**record, "approximate": True}), "approximate"
        )

    def test_derived_instance_name_is_compared_as_written(self):
        """A derived instance name states itself; a generated constant does not."""
        derived = {"generated": True, "kind": "instance", "note": None}
        generated = {**derived, "kind": "theorem", "note": "From `f` by `simps`."}
        self.assertFalse(through_parent(None, derived, {}))
        self.assertTrue(through_parent(None, generated, {}))
        self.assertEqual(provenance(derived), "derived-name")
        self.assertEqual(provenance(generated), "generated")

    def test_stored_declaration_without_context_is_counted(self):
        """A stored declaration without a statement context is skipped visibly."""
        record = {"name": "A.b_ext", "stored": True, "generated": True}
        unstored = {**record, "name": "A.c", "stored": False}
        run = Run(
            {}, {("A.lean", 0): record, ("A.lean", 1): unstored}, {}, Sources(None)
        )
        metrics = compare_all(run, {}, [])
        self.assertEqual(metrics["skipped"], {"no-statement-context": 1})


if __name__ == "__main__":
    unittest.main()
