"""Tests for writing a declaration's statement with the scope it uses."""

from lean_explore.extract.source.free_names import free_names, mentioned_names
from lean_explore.extract.source.generated_notes import generated_note
from lean_explore.extract.source.scope import ScopeSnapshot, parse_binders
from lean_explore.extract.source.statement_context import (
    _statement_mentions,
    resolved_statement,
    used_binders,
)


def _scope(variables: str, *, included=(), omitted=(), omitted_positions=(), **more):
    return ScopeSnapshot(
        namespace=more.get("namespace", ""),
        opens=list(more.get("opens", ())),
        binders=parse_binders(variables),
        included=frozenset(included),
        omitted=frozenset(omitted),
        omitted_positions=frozenset(omitted_positions),
    )


def _used(variables: str, signature: str, body: str = "", proved=True, **scope) -> str:
    binders = used_binders(_scope(variables, **scope), signature, body, proved)
    return " ".join(binder.render() for binder in binders)


def test_mentioned_names_include_the_variable_a_field_is_read_from():
    """`e.symm x` mentions `e`; unicode names count; strings do not."""
    assert mentioned_names("e.symm x₁ = 𝕜 + α'") >= {"e.symm", "e", "x₁", "𝕜", "α'"}
    assert "2" not in mentioned_names("x + 2")
    assert "hidden" not in mentioned_names('f "hidden" y')


class TestFreeNames:
    """Tests for the names a term mentions without binding them."""

    def test_binder_notation_binds_to_the_end_of_its_region(self):
        """Names after `∀`, `∃`, `∑`, `fun` are bound from there on."""
        text = "∀ i j, f i = g j ∧ ∃ (k : ι) {l m : κ}, k = l ∧ ∑ x ∈ s, fun y ↦ y x"

        assert free_names(text) == {"f", "g", "ι", "κ", "s"}

    def test_binding_does_not_escape_its_brackets(self):
        """In `n = n ∧ (∀ n : Nat, n = n)` the first two `n` are free."""
        assert free_names("n = n ∧ (∀ n : Nat, n = n)") == {"n", "Nat"}

    def test_binder_type_is_read_before_the_name_is_bound(self):
        """`∀ (n : Fin n), …` and `∀ n : Fin n, …` mention the outer `n`."""
        assert free_names("∀ (n : Fin n), n = n") == {"Fin", "n"}
        assert free_names("∀ n : Fin n, n = m") == {"Fin", "n", "m"}
        assert free_names("∃ k : Fin m") == {"Fin", "m"}

    def test_type_ascription_binds_nothing(self):
        """`(n : Nat)` outside binder notation is a term."""
        assert free_names("(n : Nat) = n") == {"n", "Nat"}

    def test_set_builder_binds_its_variable(self):
        """`{x : α | p x}` and `{y | q y z}` bind `x` and `y`."""
        assert free_names("{x : α | p x} = {y | q y z}") == {"α", "p", "q", "z"}
        assert free_names("{a, b} ∪ {c || d}") == {"a", "b", "c", "d"}

    def test_already_bound_names_and_fields(self):
        """Outer bindings hide a name and fields read from it."""
        assert free_names("e.symm x + y.1", frozenset({"e"})) == {"x", "y.1", "y"}

    def test_binding_ends_with_the_term(self):
        """A comma that separates terms ends what the first one bound."""
        assert free_names("(fun n => n, n)") == {"n"}
        assert free_names("fun x : Nat => x") == {"Nat"}
        assert free_names("fun x : Nat ↦ x + y") == {"Nat", "y"}
        assert free_names("∑ i ∈ s, f i") == {"s", "f"}
        assert free_names("∀ x y, ∃ z, x = y ∧ z = w") == {"w"}

    def test_anonymous_constructors_and_patterns(self):
        """Commas inside `⟨…⟩` separate nothing; a pattern binds its names."""
        assert free_names("∃ x, ⟨x, h x⟩ = y") == {"h", "y"}
        assert free_names("fun ⟨a, b⟩ => a + b + c") == {"c"}
        assert free_names("⟨fun n => n, n⟩") == {"n"}
        assert free_names("fun ⟨a, b") == set()
        assert free_names("∀ p : (α × ⟨β, γ⟩), p = q") == {"α", "β", "γ", "q"}

    def test_type_and_body_are_separate_terms(self):
        """A name the type binds is not bound in the body of a definition."""
        mentions = _statement_mentions("def f : ∀ n : Nat, Nat", ":= fun _ => n")

        assert "n" in mentions

    def test_brackets_inside_a_binder_type_and_a_set_builder(self):
        """Commas and bars inside brackets do not end a type or start a set."""
        assert free_names("∀ n : Fin (f n, g), n = m") == {"Fin", "f", "n", "g", "m"}
        assert free_names("{x : (α | β) | p (x | y)}") == {"α", "β", "p", "y"}

    def test_unclosed_bracket_and_strings(self):
        """Malformed input ends quietly; strings hold no names."""
        assert free_names("f (a") == {"f", "a"}
        assert free_names('g "∀ x, y" w') == {"g", "w"}


class TestUsedBinders:
    """Tests for choosing the section variables a declaration uses."""

    def test_only_mentioned_variables_are_used(self):
        """An unmentioned variable and its instances are left out."""
        used = _used(
            "{α β : Type*} [Group α] [Group β] (a : α) (b : β)",
            "theorem t : a = a",
        )

        assert used == "{α : Type*} [Group α] (a : α)"

    def test_instance_needs_all_of_its_variables(self):
        """`[Module R M]` applies only when both R and M are used."""
        variables = "{R M : Type*} [Ring R] [AddCommGroup M] [Module R M] (r : R)"

        assert _used(variables, "theorem t : r = r") == "{R : Type*} [Ring R] (r : R)"
        assert _used(variables, "theorem t (m : M) : r • m = r • m") == variables

    def test_instance_about_no_variable_always_applies(self):
        """`[Nonempty Nat]` mentions no variable, so Lean always adds it."""
        assert _used("[Nonempty Nat] (n : Nat)", "theorem t : True") == (
            "[Nonempty Nat]"
        )

    def test_own_binder_hides_a_section_variable(self):
        """A name the declaration binds itself is not the section's."""
        used = _used("{α : Type*} (a : α) (n : Nat)", "theorem t (a : Nat) : a = n")

        assert used == "(n : Nat)"

    def test_own_binder_type_can_still_mention_the_variable(self):
        """In `(p : p → Prop)` the type refers to the section's `p`."""
        assert _used("(p : Prop)", "theorem t (p : p → Prop) : True") == "(p : Prop)"

    def test_type_ascription_is_not_a_binder(self):
        """`(n : Nat) = n` after the colon uses the section's `n`."""
        assert _used("(n : Nat)", "theorem t : (n : Nat) = n") == "(n : Nat)"

    def test_parenthesised_term_does_not_hide_a_variable(self):
        """`(f α)` in a statement is a term, not a binder of `f` and `α`."""
        used = _used("{α : Type*} [Field α]", "theorem t (b : α) : g (f α) b = b")

        assert used == "{α : Type*} [Field α]"

    def test_name_bound_in_the_statement_is_not_the_variable(self):
        """`∀ i, f i` does not use the section's `i`."""
        variables = "{ι : Type*} (i : ι) (f : ι → Nat)"

        assert _used(variables, "theorem t : ∀ i, f i = f i") == (
            "{ι : Type*} (f : ι → Nat)"
        )

    def test_free_occurrence_beside_a_bound_one_still_counts(self):
        """`n = n ∧ (∀ n : Nat, n = n)` uses the section's `n`."""
        assert _used("(n : Nat)", "theorem t : n = n ∧ (∀ n : Nat, n = n)") == (
            "(n : Nat)"
        )
        assert _used("(n : Nat)", "theorem t : ∀ (n : Fin n), n = n") == "(n : Nat)"

    def test_named_instance_mentioned_by_name(self):
        """Mentioning `val` pulls in what its type needs."""
        used = _used(
            "(L : Type*) [Field L] [val : Valued L] [Fintype L]",
            "theorem t : val.v = val.v",
        )

        assert used == "(L : Type*) [Field L] [val : Valued L] [Fintype L]"

    def test_include_adds_and_omit_removes(self):
        """`include h` adds a hypothesis; `omit` takes a variable out."""
        variables = "{α : Type*} (a b : α) (h : a = b)"

        assert _used(variables, "theorem t : True", included={"h"}) == variables
        assert (
            _used(variables, "theorem t : a = b", omitted={"h"})
            == "{α : Type*} (a b : α)"
        )

    def test_omitted_instances(self):
        """An instance is omitted by its name or by its type."""
        variables = "{α : Type*} [i : Inhabited α] [Fintype  α] (x : α)"
        signature = "theorem t : x = x"

        assert _used(variables, signature, omitted={"i"}) == (
            "{α : Type*} [Fintype  α] (x : α)"
        )
        assert _used(variables, signature, omitted_positions={2}) == (
            "{α : Type*} [i : Inhabited α] (x : α)"
        )

    def test_definition_body_counts(self):
        """A definition uses what its body mentions; a proof does not."""
        variables = "(n m : Nat)"
        signature = "def f : Nat"
        body = "def f : Nat := n + m"

        assert _used(variables, signature, body, proved=False) == variables
        assert _used(variables, signature, body, proved=True) == ""
        assert _used(variables, "def f", "@[simp] def f := n", proved=False) == (
            "(n : Nat)"
        )

    def test_typeless_variable(self):
        """`variable {M} [Monoid M]` is used like any other."""
        assert _used("{M} [Monoid M]", "theorem t (m : M) : m = m") == "{M} [Monoid M]"


class TestResolvedStatement:
    """Tests for the text written for one declaration."""

    def test_scope_lines_precede_the_statement(self):
        """Namespace, opens and used variables come first; the proof goes."""
        declaration = {
            "kind": "theorem",
            "text": "/-- Doc. -/\ntheorem t : a = a := rfl",
            "signature_text": "theorem t : a = a",
            "doc_text": "/-- Doc. -/",
        }
        scope = _scope("(a b : Nat)", namespace="Foo", opens=["open Set"])

        assert resolved_statement(declaration, scope) == (
            "namespace Foo\nopen Set\nvariable (a : Nat)\n"
            "/-- Doc. -/\ntheorem t : a = a"
        )

    def test_definition_keeps_its_body(self):
        """A definition is shown whole, without scope lines it does not need."""
        declaration = {"kind": "def", "text": "def f := 1", "signature_text": "def f"}

        assert resolved_statement(declaration, _scope("(a : Nat)")) == "def f := 1"

    def test_long_definition_is_cut(self):
        """A very long body ends with an ellipsis."""
        declaration = {"kind": "def", "text": "def f := " + "x" * 7000}

        statement = resolved_statement(declaration, _scope(""))

        assert statement.endswith(" …")
        assert len(statement) == 6002


def test_generated_notes():
    """The note names the parent and the attribute, and explains known ones."""
    assert generated_note("Add.x", "to_additive", "Mul.x").startswith(
        "`Add.x` is not written in the source. It is generated from `Mul.x`, "
        "the declaration shown, by the attribute `to_additive`: its additive"
    )
    assert "`simps!`: a simp lemma" in generated_note("x", "simps!", "y")
    assert generated_note("x", "odd", "y").endswith("by the attribute `odd`.")
    assert generated_note("x", None, "y").endswith("`y`, the declaration shown.")
    assert generated_note("x", "to_additive", None).startswith(
        "`x` is not written in the source. It is generated from the declaration "
        "shown, by"
    )
