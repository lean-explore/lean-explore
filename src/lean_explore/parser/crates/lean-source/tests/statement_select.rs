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
    assert_eq!(
        free_names("e.symm x + y.1", &set(&["e"])),
        set(&["x", "y.1", "y"])
    );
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
fn definition_body_counts() {
    let variables = "(n m : Nat)";
    let signature = "def f : Nat";
    let body = "def f : Nat := n + m";
    assert_eq!(
        used_in(&scope(variables), signature, body, false),
        variables
    );
    assert_eq!(used_in(&scope(variables), signature, body, true), "");
    assert_eq!(
        used_in(&scope(variables), "def f", "@[simp] def f := n", false),
        "(n : Nat)"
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
        Some("/-- Doc. -/"),
    );
    assert_eq!(
        statement.render(),
        "namespace Foo\nopen Set\nvariable (a : Nat)\n/-- Doc. -/\ntheorem t : a = a"
    );
}

#[test]
fn definition_keeps_its_body() {
    let statement = resolve_statement(&scope("(a : Nat)"), false, "def f := 1", "def f", None);
    assert_eq!(statement.render(), "def f := 1");
}

#[test]
fn long_definition_is_cut() {
    let text = format!("def f := {}", "x".repeat(7000));
    let statement = resolve_statement(&scope(""), false, &text, "", None).render();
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
