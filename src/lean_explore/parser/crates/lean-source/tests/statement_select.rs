//! Choosing the section variables a declaration uses and writing its statement with them.

use lean_source::statement::binders::{parse_binders, render_binders};
use lean_source::statement::names::{free_names, mentioned_names};
use lean_source::statement::notes::generated_note;
use lean_source::statement::{Scope, resolve_statement, statement_mentions, used_binders};
use std::collections::HashSet;

fn set(names: &[&str]) -> HashSet<String> {
    names.iter().map(|name| name.to_string()).collect()
}

fn free(text: &str) -> HashSet<String> {
    free_names(text, &HashSet::new())
}

/// A scope at the root with the variables `variables` and nothing included or omitted.
fn scope(variables: &str) -> Scope {
    Scope {
        binders: parse_binders(variables),
        ..Scope::default()
    }
}

/// The variables of `scope` that a declaration uses, written as a `variable` command lists
/// them.
fn used_in(scope: &Scope, signature: &str, body: &str, proved: bool) -> String {
    render_binders(&used_binders(scope, signature, body, proved))
}

/// The variables a theorem with signature `signature` uses among `variables`.
fn used(variables: &str, signature: &str) -> String {
    used_in(&scope(variables), signature, "", true)
}

#[test]
fn mentioned_names_include_the_variable_a_field_is_read_from() {
    assert!(
        mentioned_names("e.symm x₁ = 𝕜 + α'").is_superset(&set(&["e.symm", "e", "x₁", "𝕜", "α'"]))
    );
    assert!(!mentioned_names("x + 2").contains("2"));
    assert!(!mentioned_names("f \"hidden\" y").contains("hidden"));
}

#[test]
fn binder_notation_binds_to_the_end_of_its_region() {
    let text = "∀ i j, f i = g j ∧ ∃ (k : ι) {l m : κ}, k = l ∧ ∑ x ∈ s, fun y ↦ y x";
    assert_eq!(free(text), set(&["f", "g", "ι", "κ", "s"]));
}

#[test]
fn binding_does_not_escape_its_brackets() {
    assert_eq!(free("n = n ∧ (∀ n : Nat, n = n)"), set(&["n", "Nat"]));
}

#[test]
fn dependent_arrows_bind_their_names() {
    // `SimplexCategoryGenRel.IsAdmissible`: `(m : ℕ) →` binds `m`, not a section variable.
    assert_eq!(
        free("(m : ℕ) → (L : List ℕ) → P m L"),
        set(&["ℕ", "List", "P"])
    );
    assert_eq!(free("{x : α} → [inst : C x] → f x"), set(&["α", "C", "f"]));
    // A type ascription binds nothing, and a subtype before an arrow is a type.
    assert_eq!(free("(m : ℕ) = m"), set(&["m", "ℕ"]));
    assert_eq!(free("{a : M // a ≠ 1} → f a"), set(&["M", "f", "a"]));
}

#[test]
fn binder_type_is_read_before_the_name_is_bound() {
    assert_eq!(free("∀ (n : Fin n), n = n"), set(&["Fin", "n"]));
    assert_eq!(free("∀ n : Fin n, n = m"), set(&["Fin", "n", "m"]));
    assert_eq!(free("∃ k : Fin m"), set(&["Fin", "m"]));
}

#[test]
fn type_ascription_binds_nothing() {
    assert_eq!(free("(n : Nat) = n"), set(&["n", "Nat"]));
}

#[test]
fn set_builder_binds_its_variable() {
    assert_eq!(
        free("{x : α | p x} = {y | q y z}"),
        set(&["α", "p", "q", "z"])
    );
    assert_eq!(free("{a, b} ∪ {c || d}"), set(&["a", "b", "c", "d"]));
}

#[test]
fn already_bound_names_and_fields() {
    // `.1` is a projection, not a component of the name.
    assert_eq!(free_names("e.symm x + y.1", &set(&["e"])), set(&["x", "y"]));
}

#[test]
fn binding_ends_with_the_term() {
    assert_eq!(free("(fun n => n, n)"), set(&["n"]));
    assert_eq!(free("fun x : Nat => x"), set(&["Nat"]));
    assert_eq!(free("fun x : Nat ↦ x + y"), set(&["Nat", "y"]));
    assert_eq!(free("∑ i ∈ s, f i"), set(&["s", "f"]));
    assert_eq!(free("∀ x y, ∃ z, x = y ∧ z = w"), set(&["w"]));
}

#[test]
fn anonymous_constructors_and_patterns() {
    assert_eq!(free("∃ x, ⟨x, h x⟩ = y"), set(&["h", "y"]));
    assert_eq!(free("fun ⟨a, b⟩ => a + b + c"), set(&["c"]));
    assert_eq!(free("⟨fun n => n, n⟩"), set(&["n"]));
    assert_eq!(free("fun ⟨a, b"), set(&[]));
    assert_eq!(
        free("∀ p : (α × ⟨β, γ⟩), p = q"),
        set(&["α", "β", "γ", "q"])
    );
}

#[test]
fn type_and_body_are_separate_terms() {
    let mentions = statement_mentions("def f : ∀ n : Nat, Nat", ":= fun _ => n");
    assert!(mentions.contains("n"));
}

#[test]
fn brackets_inside_a_binder_type_and_a_set_builder() {
    assert_eq!(
        free("∀ n : Fin (f n, g), n = m"),
        set(&["Fin", "f", "n", "g", "m"])
    );
    assert_eq!(
        free("{x : (α | β) | p (x | y)}"),
        set(&["α", "β", "p", "y"])
    );
}

#[test]
fn unclosed_bracket_and_strings() {
    assert_eq!(free("f (a"), set(&["f", "a"]));
    assert_eq!(free("g \"∀ x, y\" w"), set(&["g", "w"]));
}

#[test]
fn only_mentioned_variables_are_used() {
    let used = used(
        "{α β : Type*} [Group α] [Group β] (a : α) (b : β)",
        "theorem t : a = a",
    );
    assert_eq!(used, "{α : Type*} [Group α] (a : α)");
}

#[test]
fn instance_needs_all_of_its_variables() {
    let variables = "{R M : Type*} [Ring R] [AddCommGroup M] [Module R M] (r : R)";
    assert_eq!(
        used(variables, "theorem t : r = r"),
        "{R : Type*} [Ring R] (r : R)"
    );
    assert_eq!(
        used(variables, "theorem t (m : M) : r • m = r • m"),
        variables
    );
}

#[test]
fn instance_about_no_variable_always_applies() {
    assert_eq!(
        used("[Nonempty Nat] (n : Nat)", "theorem t : True"),
        "[Nonempty Nat]"
    );
}

#[test]
fn own_binder_hides_a_section_variable() {
    let used = used(
        "{α : Type*} (a : α) (n : Nat)",
        "theorem t (a : Nat) : a = n",
    );
    assert_eq!(used, "(n : Nat)");
}

#[test]
fn own_binder_type_can_still_mention_the_variable() {
    assert_eq!(
        used("(p : Prop)", "theorem t (p : p → Prop) : True"),
        "(p : Prop)"
    );
}

#[test]
fn type_ascription_is_not_a_binder() {
    assert_eq!(used("(n : Nat)", "theorem t : (n : Nat) = n"), "(n : Nat)");
}

#[test]
fn parenthesised_term_does_not_hide_a_variable() {
    let used = used("{α : Type*} [Field α]", "theorem t (b : α) : g (f α) b = b");
    assert_eq!(used, "{α : Type*} [Field α]");
}

#[test]
fn name_bound_in_the_statement_is_not_the_variable() {
    let variables = "{ι : Type*} (i : ι) (f : ι → Nat)";
    assert_eq!(
        used(variables, "theorem t : ∀ i, f i = f i"),
        "{ι : Type*} (f : ι → Nat)"
    );
}

#[test]
fn free_occurrence_beside_a_bound_one_still_counts() {
    assert_eq!(
        used("(n : Nat)", "theorem t : n = n ∧ (∀ n : Nat, n = n)"),
        "(n : Nat)"
    );
    assert_eq!(
        used("(n : Nat)", "theorem t : ∀ (n : Fin n), n = n"),
        "(n : Nat)"
    );
}

#[test]
fn named_instance_mentioned_by_name() {
    let used = used(
        "(L : Type*) [Field L] [val : Valued L] [Fintype L]",
        "theorem t : val.v = val.v",
    );
    assert_eq!(used, "(L : Type*) [Field L] [val : Valued L] [Fintype L]");
}

#[test]
fn include_adds_and_omit_removes() {
    let variables = "{α : Type*} (a b : α) (h : a = b)";
    let including = Scope {
        included: set(&["h"]),
        ..scope(variables)
    };
    assert_eq!(used_in(&including, "theorem t : True", "", true), variables);
    let omitting = Scope {
        omitted: set(&["h"]),
        ..scope(variables)
    };
    assert_eq!(
        used_in(&omitting, "theorem t : a = b", "", true),
        "{α : Type*} (a b : α)"
    );
}

#[test]
fn omitted_instances() {
    let variables = "{α : Type*} [i : Inhabited α] [Fintype  α] (x : α)";
    let signature = "theorem t : x = x";
    let by_name = Scope {
        omitted: set(&["i"]),
        ..scope(variables)
    };
    assert_eq!(
        used_in(&by_name, signature, "", true),
        "{α : Type*} [Fintype  α] (x : α)"
    );
    let by_type = Scope {
        omitted_positions: HashSet::from([2]),
        ..scope(variables)
    };
    assert_eq!(
        used_in(&by_type, signature, "", true),
        "{α : Type*} [i : Inhabited α] (x : α)"
    );
}

#[test]
fn include_and_omit_do_not_change_a_definition() {
    // Lean applies `include` and `omit` to theorems only: a definition keeps what its header
    // and body use.
    let variables = "{α : Type*} (s : Finset α) (h : s.Nonempty)";
    let including = Scope {
        included: set(&["h"]),
        ..scope(variables)
    };
    assert_eq!(
        used_in(&including, "def size : ℕ", " := s.card", false),
        "{α : Type*} (s : Finset α)"
    );
    let text = "def size : ℕ := s.card";
    let statement = resolve_statement(&including, false, text, "def size : ℕ", " := s.card", None);
    assert!(statement.included.is_empty());
    let omitting = Scope {
        omitted: set(&["h"]),
        ..scope(variables)
    };
    assert_eq!(
        used_in(&omitting, "def some : α", " := h.choose", false),
        variables
    );
}

#[test]
fn definition_body_counts() {
    let variables = "(n m : Nat)";
    let signature = "def f : Nat";
    let body = " := n + m";
    assert_eq!(
        used_in(&scope(variables), signature, body, false),
        variables
    );
    assert_eq!(used_in(&scope(variables), signature, body, true), "");
    assert_eq!(
        declared(&scope(variables), false, "@[simp] def f := n", "def", " :="),
        "(n : Nat)"
    );
}

/// The variables of a declaration whose source is `text` and whose signature runs from
/// `keyword` to the next `end`, both looked up in `text`; its body is the rest of the text.
fn declared(scope: &Scope, proved: bool, text: &str, keyword: &str, end: &str) -> String {
    let start = text.find(keyword).unwrap();
    let end = start + text[start..].find(end).unwrap();
    let statement = resolve_statement(scope, proved, text, &text[start..end], &text[end..], None);
    render_binders(&statement.variables)
}

#[test]
fn doc_comment_of_a_definition_mentions_nothing() {
    // `Submodule.mul`: the doc comment names `M`, which the instance does not use.
    let scope = scope(
        "{R : Type u} [Semiring R] {A : Type v} [Semiring A] [Module R A] {M : Type*} \
         [AddCommMonoid M] [Module R M] [Module A M]",
    );
    let text = "/-- The submodule `M * N` consists of sums of elements `m * n` for `m ∈ M` and \
                `n ∈ N`. -/\ninstance mul : Mul (Submodule R A) where\n  mul := (· • ·)";
    assert_eq!(
        declared(&scope, false, text, "instance", " where"),
        "{R : Type u} [Semiring R] {A : Type v} [Semiring A] [Module R A]"
    );
}

#[test]
fn attributes_of_a_definition_mention_nothing() {
    // The doc comment inside the attribute names `M`; the definition does not.
    let scope = scope("{M : Type*} [Monoid M] {G : Type*} [Group G]");
    let text = "@[to_additive (attr := simps) /-- The action of `M` on itself. -/]\n\
                instance Group.toMulAction : MulAction G G := Monoid.toMulAction G";
    assert_eq!(
        declared(&scope, false, text, "instance", " :="),
        "{G : Type*} [Group G]"
    );
}

#[test]
fn parents_of_a_structure_are_mentions() {
    // `MulSemiringActionHom`: `R` and `S` occur only in the `extends` clause, and `[φ]` there
    // is part of the notation `→ₑ+[φ]`, not a binder.
    let variables = "{M : Type*} [Monoid M] {N : Type*} [Monoid N] (φ : M →* N) (R : Type*) \
                     [Semiring R] [MulSemiringAction M R] (S : Type*) [Semiring S] \
                     [MulSemiringAction N S]";
    let text = "/-- Equivariant ring homomorphisms. -/\n\
                structure MulSemiringActionHom extends R →ₑ+[φ] S, R →+* S";
    let start = text.find("structure").unwrap();
    let statement = resolve_statement(&scope(variables), false, text, &text[start..], "", None);
    assert_eq!(render_binders(&statement.variables), variables);
}

#[test]
fn pipe_is_not_a_set_builder_bar() {
    // `Set.integer`: the structure instance holds `<|`, which is not the `|` of `{x | p x}`,
    // so the `S` before it is a mention.
    let body = "{ (⨅ (v) (_ : v ∉ S), (v.valuation K).valuationSubring.toSubring).copy\n        \
                {x : K | ∀ (v) (_ : v ∉ S), v.valuation K x ≤ 1} <|\n      Set.ext fun _ => by \
                simp [SetLike.mem_coe] with\n    algebraMap_mem' := fun x v _ => \
                v.valuation_le_one x }";
    assert!(free(body).contains("S"));
    // `toFun` labels a field and mentions nothing; the keyword `with` is read as a name.
    assert_eq!(
        free("{ s with toFun := f <| g }"),
        set(&["s", "with", "f", "g"])
    );
}

#[test]
fn field_doc_comments_mention_nothing() {
    // `Ideal.IsPrime`: a field's doc comment says "If a product lies", and `a` is a section
    // variable.
    let scope = scope("{α : Type u} [Semiring α] {a : α}");
    let text = "/-- An ideal `P` of a ring `R` is prime if `P ≠ R` and `xy ∈ P → x ∈ P ∨ y ∈ P` \
                -/\n@[wikidata Q863912]\nclass IsPrime (I : Ideal α) : Prop where\n  \
                /-- The prime ideal is not the entire ring. -/\n  ne_top' : I ≠ ⊤\n  \
                /-- If a product lies in the prime ideal, then at least one element lies in the \
                prime ideal. -/\n  mem_or_mem' : ∀ {x y : α}, x * y ∈ I → x ∈ I ∨ y ∈ I";
    assert_eq!(
        declared(&scope, false, text, "class", " where"),
        "{α : Type u} [Semiring α]"
    );
}

#[test]
fn comments_in_a_body_mention_nothing() {
    // `Matrix.repr`: "in a single place" is a comment, not the variable `a`.
    let body = "(List.finRange m).map fun i =>\n  Std.Format.fill <|  -- wrap line in a single \
                place rather than all at once\n    (List.finRange n).map fun j => repr (f i j)";
    assert!(!free(body).contains("a"));
    assert_eq!(
        free("f /- not x -/ y /- nested /- z -/ -/ ++ \"--\" ++ w"),
        set(&["f", "y", "w"])
    );
}

#[test]
fn postfix_notation_does_not_join_the_name_before_it() {
    // `AlgHom.toRingHom_unop`: `Aᵐᵒᵖ` mentions `A`. Modifier letters and superscripts are
    // notation, not identifier characters; subscripts and letter-like symbols are.
    let variables = "{R S A B : Type*} [CommSemiring R] [CommSemiring S] [Semiring A] \
                     [Semiring B] [Algebra R A] [Algebra R B]";
    assert_eq!(
        used(
            variables,
            "theorem toRingHom_unop (f : Aᵐᵒᵖ →ₐ[R] Bᵐᵒᵖ) :\n    f.unop.toRingHom = RingHom.unop \
             f.toRingHom"
        ),
        "{R A B : Type*} [CommSemiring R] [Semiring A] [Semiring B] [Algebra R A] [Algebra R B]"
    );
    assert_eq!(
        free("Xᵒᵈ ⊕ Yˣ → Mᵀ * x² + x₁ + 𝕜ᶜ + ℓ + ∫ x in a..b, f x"),
        set(&["X", "Y", "M", "x", "x₁", "𝕜", "ℓ", "a", "b", "f"])
    );
}

#[test]
fn binder_notations_with_a_suffix() {
    // The suffix is part of the notation's token: `∏ᶠ i ∈ s, f i` binds `i`, while `⋃₀ S` is
    // a union of sets and binds nothing.
    assert_eq!(free("∏ᶠ i ∈ s, f i"), set(&["s", "f"]));
    assert_eq!(free("∀ᵐ x ∂μ, p x"), set(&["μ", "p"]));
    assert_eq!(free("Π₀ i, β i"), set(&["β"]));
    assert_eq!(
        free("∃ᵉ (K : G.Sub r t) (s : Finset V), K = s"),
        set(&["G.Sub", "G", "r", "t", "Finset", "V"])
    );
    assert_eq!(free("⋃₀ S ∪ ⋂₀ T"), set(&["S", "T"]));
}

#[test]
fn group_without_a_type_after_binder_notation_binds() {
    // `Finpartition.sparsePairs` binds `u` and `v` with a tuple pattern; `εNFA.εClosure.step`
    // binds `s` with `∀ (s),`.
    let variables = "{α : Type*} [DecidableEq α] {A : Finset α} (P : Finpartition A) \
                     (G : SimpleGraph α) [DecidableRel G.Adj] {u v : Finset α}";
    assert_eq!(
        used_in(
            &scope(variables),
            "def sparsePairs (ε : 𝕜) : Finset (Finset α × Finset α)",
            " :=\n  P.parts.offDiag.filter fun (u, v) ↦ G.edgeDensity u v < ε",
            false
        ),
        "{α : Type*} [DecidableEq α] {A : Finset α} (P : Finpartition A) (G : SimpleGraph α) \
         [DecidableRel G.Adj]"
    );
    assert_eq!(
        free("∀ (s), ∀ t ∈ M.step s none, εClosure S s → εClosure S t"),
        set(&["M.step", "M", "none", "εClosure", "S"])
    );
    assert_eq!(free("⨆ (i) (_ : i ∈ s), f i"), set(&["s", "f"]));
    // `Module.End.exists_isNilpotent_isSemisimple`: an extended binder binds `n` and `s`
    // only; `adjoin K {f}` is a mention.
    assert_eq!(
        free("∃ᵉ (n ∈ adjoin K {f}) (s ∈ adjoin K {f}), IsNilpotent n ∧ f = n + s"),
        set(&["adjoin", "K", "f", "IsNilpotent"])
    );
    assert_eq!(free("∀ [Fact p], q"), set(&["Fact", "p", "q"]));
}

#[test]
fn terms_in_an_interpolated_string_are_mentions() {
    // Shaped like the `Repr` instance of quaternions: the terms in braces are elaborated, the
    // text around them and the escaped brace are not.
    let variables = "{R : Type*} [Repr R] (x : R)";
    assert_eq!(
        used_in(
            &scope(variables),
            "def show : String",
            " :=\n  s!\"\\{ re := {repr x}, im := 0 }\"",
            false
        ),
        variables
    );
    let names = free("throwError s!\"{e} is a TotalSpace {F} {V}, but {V} is not a pi type\"");
    assert!(names.is_superset(&set(&["e", "F", "V"])));
    assert!(names.is_disjoint(&set(&["is", "a", "TotalSpace", "but", "not"])));
}

#[test]
fn quote_in_a_character_literal_opens_no_string() {
    // As in the style linter's `line.contains '"'`. The keywords are read as names, which no
    // variable can be.
    assert_eq!(
        free("if line.contains '\"' then n else \"no quote\""),
        set(&["if", "line.contains", "line", "then", "n", "else"])
    );
}

#[test]
fn string_gap_continues_the_string() {
    // A backslash before a line break continues the string on the next line.
    assert_eq!(
        free("s ++ \"first line \\\n    of x\" ++ t"),
        set(&["s", "t"])
    );
}

#[test]
fn name_literal_mentions_no_variable() {
    // `` `n `` names a declaration, whatever variables are in scope.
    assert_eq!(
        free("mkConst `n ++ mkConst ``Nat.succ ++ m"),
        set(&["mkConst", "m"])
    );
}

#[test]
fn own_binders_without_a_type_hide_variables() {
    // `Polynomial.ofFinsupp_zsmul` and `Nat.testBit_bit_succ`: `(b)` and `(m b n)` are binders
    // whose types Lean infers, not mentions of the section variables.
    assert_eq!(
        used(
            "{R : Type u} {b : R} [Ring R]",
            "theorem ofFinsupp_zsmul (a : ℤ) (b) :\n    (⟨a • b⟩ : R[X]) = (a • ⟨b⟩ : R[X])"
        ),
        "{R : Type u} [Ring R]"
    );
    assert_eq!(
        used(
            "{m n : ℕ}",
            "lemma testBit_bit_succ (m b n) : testBit (bit b n) (succ m) = testBit n m"
        ),
        ""
    );
    // `BoundedContinuousFunction.instMetricSpace` binds its own `β`.
    let variables = "{α : Type u} {β : Type v} [TopologicalSpace α] [PseudoMetricSpace β] {x : α}";
    assert_eq!(
        used_in(
            &scope(variables),
            "instance instMetricSpace {β} [MetricSpace β] : MetricSpace (α →ᵇ β)",
            "",
            false
        ),
        "{α : Type u} [TopologicalSpace α]"
    );
}

#[test]
fn binder_defaults_and_tactics() {
    // A default value is part of the binder's type; a tactic is syntax and mentions nothing.
    assert_eq!(
        used(
            "(m n : ℕ) (h : 0 < m)",
            "theorem t (k : ℕ := m) (hk : k ≤ n := by omega [h]) : True"
        ),
        "(m n : ℕ)"
    );
    // `foo.{u}` names a universe, not a binder that hides a variable `u`.
    assert_eq!(used("(u : ℕ)", "theorem foo.{u} : u = u"), "(u : ℕ)");
}

#[test]
fn universe_names_are_not_variables() {
    // `Set.exists_finite_iff_finset`: the `u` of `Type u` is a universe, not the set `u`.
    assert_eq!(
        used(
            "{α : Type u} {u : Set α}",
            "theorem exists_finite_iff_finset {p : Set α → Prop} :\n    (∃ s : Set α, s.Finite ∧ \
             p s) ↔ ∃ s : Finset α, p ↑s"
        ),
        "{α : Type u}"
    );
    assert_eq!(
        free("Sort (max u v) → Category.{v, u + 1} C → Type w → Type*"),
        set(&["Sort", "Category", "C", "Type"])
    );
    // A name on the next line is not a level.
    assert_eq!(free("Type\n  x"), set(&["Type", "x"]));
    // `Mathlib.Tactic.Ring.evalCast`: in a quotation, `u` is a variable of type `Level`.
    assert_eq!(
        used(
            "{u : Level} {α : Q(Type u)}",
            "def evalCast (sα : Q(CommSemiring $α)) : Q(Type u) := sorry"
        ),
        "{u : Level} {α : Q(Type u)}"
    );
}

#[test]
fn binders_of_a_field_belong_to_the_field() {
    // `MeasureTheory.IsSetRing`: the field binds its own `s` and `t`.
    let variables = "{α : Type*} {s t : Set α}";
    let signature = "structure IsSetRing (C : Set (Set α)) : Prop";
    let body = " where\n  empty_mem : ∅ ∈ C\n  union_mem ⦃s t : Set α⦄ : s ∈ C → t ∈ C → \
                s ∪ t ∈ C\n  diff_mem ⦃s t : Set α⦄ :\n      s ∈ C → t ∈ C → s \\ t ∈ C";
    assert_eq!(
        used_in(&scope(variables), signature, body, false),
        "{α : Type*}"
    );
    // A field's name is not a mention, and its type and later lines still are.
    let body = " where\n  s : Set α\n  mem : t ⊆ s";
    assert_eq!(
        used_in(&scope(variables), "structure Pair", body, false),
        "{α : Type*} {t : Set α}"
    );
    // A constructor's binders and an auxiliary definition's binders are their own.
    let variables = "{α : Type*} {x : α} {n : ℕ}";
    let body = " where\n  | nil : L\n  | cons (x : α) (xs : L) : L\n  | single (x : α)";
    assert_eq!(
        used_in(&scope(variables), "inductive L : Type", body, false),
        "{α : Type*}"
    );
    let body = " :=\n  go 0\nwhere\n  go (n : ℕ) : ℕ := n + 1";
    assert_eq!(used_in(&scope(variables), "def f : ℕ", body, false), "");
    // `ENNReal.coe_ne_top`: a type ascription is not a field, even where it opens a group.
    assert_eq!(
        used("{r : ℝ≥0}", "theorem coe_ne_top : (r : ℝ≥0∞) ≠ ∞"),
        "{r : ℝ≥0}"
    );
}

#[test]
fn binders_closing_at_the_field_indentation() {
    // A binder group that closes on a line indented as far as the field, followed by the
    // field's type, once made the field end before its type started.
    let variables = "{n : ℕ}";
    let body = " where
  f (x :
  Nat) : n = n";
    assert_eq!(
        used_in(&scope(variables), "structure S", body, false),
        "{n : ℕ}"
    );
    let body = " where
  | mk (a :
  Nat) : T";
    assert_eq!(used_in(&scope(variables), "inductive T", body, false), "");
    let body = " := go n
where
  go (k :
  Nat) : Nat := k";
    assert_eq!(
        used_in(&scope(variables), "def f : Nat", body, false),
        "{n : ℕ}"
    );
}

#[test]
fn fields_keep_their_defaults_dotted_names_and_continued_types() {
    // `AlgebraicGeometry.WeaklyEtale`: a default value is not part of the field's type.
    let variables = "{X Y : Scheme} (f : X ⟶ Y)";
    let body = " where\n  flat : Flat f := by infer_instance\n  \
                diagonal : Flat (pullback.diagonal f) := by infer_instance";
    assert_eq!(
        used_in(&scope(variables), "class WeaklyEtale : Prop", body, false),
        variables
    );
    // `CommAlgCat.hasForgetToAlgCat`: a dotted field binds its own names.
    let variables = "{R : Type u} [CommRing R] {A : CommAlgCat R}";
    let signature = "instance hasForgetToAlgCat : HasForget₂ (CommAlgCat R) (AlgCat R)";
    let body = " where\n  forget₂.obj A := .of R A\n  forget₂.map f := AlgCat.ofHom f.hom";
    assert_eq!(
        used_in(&scope(variables), signature, body, false),
        "{R : Type u} [CommRing R]"
    );
    // A line that continues the type of the field above it is not a field.
    let variables = "{C : Type*} (W : MorphismProperty C)";
    let body = " where\n  flat_of\n    (J : Type) :\n    Flat W J := by infer_instance";
    assert_eq!(
        used_in(&scope(variables), "class FlatOf : Prop", body, false),
        variables
    );
    // `ext1` introduces the names of its pattern, and the number after `ext x :` is a depth.
    let body = " where\n  toFun := by\n    ext1 ⟨x, hx⟩\n    simpa using hx x";
    assert_eq!(
        used_in(
            &scope("{Z : Type*} {x : Z}"),
            "def extend : Bar",
            body,
            false
        ),
        ""
    );
    let body = " where\n  inv_hom_id := by\n    ext x : 3\n    rw [← cancel_mono (g x)]";
    assert_eq!(
        used_in(
            &scope("{Z : Type*} {x : Z}"),
            "def iso : F ≅ G",
            body,
            false
        ),
        ""
    );
}

#[test]
fn local_binders_and_fields_bind_only_what_they_name() {
    // `functor_category_isIso_coimageImageComparison`: `∀ X : C, …` inside the type of a
    // `have` binds its own `X`.
    let variables = "{C : Type*} {X : C} {p : C → Prop}";
    let body = " := by\n  have h : ∀ X : C, p X := sorry\n  obtain ⟨y, hy⟩ : ∃ X : C, p X := sorry\n  \
                exact h";
    assert_eq!(
        used_in(&scope(variables), "instance foo : Bar", body, false),
        "{C : Type*} {p : C → Prop}"
    );
    // `SSet.prodStdSimplex.pairingCore.IsType₂.type₁`: a value on the lines after `x :=` is
    // not a field with binders, and `d := d` mentions `d`.
    let variables = "{P : Prop} {hx : P} {d : ℕ}";
    let body = " where\n  x :=\n    Foo.mk (hx.val d)\n      (hx.prop)\n  d := d";
    assert_eq!(
        used_in(&scope(variables), "def type₁ : T", body, false),
        "{P : Prop} {hx : P} {d : ℕ}"
    );
    // `CategoryTheory.Enriched.HasConicalLimitsOfShape`: after the comma of a binder, a
    // default value is not a field.
    let variables = "{J V : Type*}";
    let body = " where\n  has : ∀ F : J, HasLimit V F := by infer_instance";
    assert_eq!(
        used_in(&scope(variables), "class HasLimits : Prop", body, false),
        "{J V : Type*}"
    );
    // `cfc_one`: a variable filled in by a tactic still depends on its type.
    let variables = "{A : Type*} {p : A → Prop} (a : A) (ha : p a := by cfc_tac)";
    assert_eq!(
        used(variables, "theorem foo : ha = ha"),
        "{A : Type*} {p : A → Prop} (a : A) (ha : p a := by cfc_tac)"
    );
}

#[test]
fn pi_instance_is_anonymous() {
    // `skyscraperPresheafStalkOfNotSpecializes`: `[∀ U : Opens X, Decidable (p₀ ∈ U)]` is an
    // anonymous instance about `X` and `p₀`, not a binder named `∀ U`.
    let variables = "{X : TopCat.{u}} (p₀ : X) [∀ U : Opens X, Decidable (p₀ ∈ U)] {C : Type v} \
                     [Category.{u} C] (A : C) [HasTerminal C]";
    assert!(parse_binders(variables)[2].names.is_empty());
    assert_eq!(
        used_in(
            &scope(variables),
            "def skyscraperPresheafStalkOfNotSpecializes [HasColimits C] {y : X} (h : ¬p₀ ⤳ y) \
             :\n    (skyscraperPresheaf p₀ A).stalk y ≅ terminal C",
            "",
            false
        ),
        variables
    );
}

#[test]
fn integrals_filters_and_other_binder_notations() {
    // `MeasureTheory.integral_Icc_eq_integral_Ico'`: `∫ t in s, f t ∂μ` binds `t`, and `in`
    // ends its binders.
    assert_eq!(
        free("∫ t in Icc x y, f t ∂μ = ∫ t in Ico x y, f t ∂μ"),
        set(&["Icc", "x", "y", "f", "μ", "Ico"])
    );
    assert_eq!(free("∀ᶠ x in l, p x"), set(&["l", "p"]));
    // `ModularForm.qExpansionRingHom` and `CochainComplex.mk'`.
    assert_eq!(
        free("(⨁ k, ModularForm Γ k) →+* R"),
        set(&["ModularForm", "Γ", "R"])
    );
    assert_eq!(
        free("∀ {X₀ X₁ : V} (f : X₀ ⟶ X₁), Σ' (X₂ : V) (d : X₁ ⟶ X₂), f ≫ d = 0"),
        set(&["V"])
    );
    assert_eq!(free("∑' i, f i + ∏' j, g j"), set(&["f", "g"]));
}

#[test]
fn subtypes_and_set_builders_bind_their_variable() {
    // `Subtype.instAlexandrovDiscrete`: `{a // p a}` binds `a`.
    assert_eq!(
        free("AlexandrovDiscrete {a // p a}"),
        set(&["AlexandrovDiscrete", "p"])
    );
    assert_eq!(free("{x : α // x ∈ s}"), set(&["α", "s"]));
    // `x ∈ s` binds `x` and mentions `s`; a pattern binds its names.
    assert_eq!(free("{x ∈ s | p x}"), set(&["s", "p"]));
    assert_eq!(free("{(m, n) : ℕ × ℕ | m < n}"), set(&["ℕ"]));
    // `CStarModule.norm_eq_csSup`: a term on the left has its binders on the right.
    assert_eq!(free("{f x | x ∈ s}"), set(&["f", "s"]));
    assert_eq!(
        free("{ ‖inner A w v‖ | (w : E) (_ : ‖w‖ ≤ 1) }"),
        set(&["inner", "A", "v", "E"])
    );
}

#[test]
fn definitions_bind_names_in_fields_alternatives_and_tactics() {
    // `Equiv.sigmaFiberFromRel`: the binders of a field in a `where` block, and the field's
    // name, mention nothing.
    let variables = "{α β : Type*} {z : Sym2 α} {r : α → α → Prop}";
    assert_eq!(
        used_in(
            &scope(variables),
            "def sigmaFiberFromRel : Sym2 α ≃ Σ b : β, Fin 2",
            " where\n  toFun z := z.val.fromRelNdrec z.prop\n  invFun z := ⟨z.snd.val.map (↑), \
             z.snd.prop⟩\n  left_inv z := by\n    cases z; rfl",
            false
        ),
        "{α β : Type*}"
    );
    // `ENat.floor`: a match alternative binds its pattern's names.
    assert_eq!(
        used_in(
            &scope("{r : ℝ≥0∞}"),
            "def floor : ℝ≥0∞ → ℕ∞",
            "\n  | ⊤ => ⊤\n  | (r : ℝ≥0) => ⌊r⌋₊",
            false
        ),
        ""
    );
    assert_eq!(
        free("{ toFun := f, map_add' x y := by simp [x, y, g] }"),
        set(&["f", "by", "simp", "g"])
    );
    // `intro`, `have` and `obtain` introduce names; what they are applied to is a mention.
    assert_eq!(
        free("by\n  rw [foo]; intro x u hu\n  have h := bar x n\n  obtain ⟨y, hy⟩ := h\n  exact y"),
        set(&["by", "rw", "foo", "bar", "n", "exact"])
    );
}

#[test]
fn names_bound_inside_an_instance_type_are_not_needed() {
    // `Pi.mulZeroClass`: `[∀ i, MulZeroClass (α i)]` is about `α`, not the variable `i`.
    let variables = "{ι : Type*} {α : ι → Type*} {i : ι} [∀ i, MulZeroClass (α i)]";
    assert_eq!(
        used_in(
            &scope(variables),
            "instance mulZeroClass : MulZeroClass (∀ i, α i)",
            "",
            false
        ),
        "{ι : Type*} {α : ι → Type*} [∀ i, MulZeroClass (α i)]"
    );
}

#[test]
fn typeless_variable() {
    assert_eq!(
        used("{M} [Monoid M]", "theorem t (m : M) : m = m"),
        "{M} [Monoid M]"
    );
}

#[test]
fn scope_lines_precede_the_statement() {
    let scope = Scope {
        namespace: "Foo".to_string(),
        opens: vec!["open Set".to_string()],
        ..scope("(a b : Nat)")
    };
    let statement = resolve_statement(
        &scope,
        true,
        "/-- Doc. -/\ntheorem t : a = a := rfl",
        "theorem t : a = a",
        " := rfl",
        Some("/-- Doc. -/"),
    );
    assert_eq!(
        statement.render(),
        "namespace Foo\nopen Set\nvariable (a : Nat)\n/-- Doc. -/\ntheorem t : a = a"
    );
}

#[test]
fn definition_keeps_its_body() {
    let statement = resolve_statement(
        &scope("(a : Nat)"),
        false,
        "def f := 1",
        "def f",
        " := 1",
        None,
    );
    assert_eq!(statement.render(), "def f := 1");
}

#[test]
fn long_definition_is_cut() {
    let text = format!("def f := {}", "x".repeat(7000));
    let statement = resolve_statement(&scope(""), false, &text, "", "", None).render();
    assert!(statement.ends_with(" …"));
    assert_eq!(statement.chars().count(), 6002);
}

#[test]
fn generated_notes() {
    assert!(
        generated_note("Add.x", Some("to_additive"), Some("Mul.x")).starts_with(
            "`Add.x` is not written in the source. It is generated from `Mul.x`, the declaration \
         shown, by the attribute `to_additive`: its additive"
        )
    );
    assert!(generated_note("x", Some("simps!"), Some("y")).contains("`simps!`: a simp lemma"));
    assert!(generated_note("x", Some("odd"), Some("y")).ends_with("by the attribute `odd`."));
    assert!(generated_note("x", None, Some("y")).ends_with("`y`, the declaration shown."));
    assert!(generated_note("x", Some("to_additive"), None).starts_with(
        "`x` is not written in the source. It is generated from the declaration shown, by"
    ));
}
