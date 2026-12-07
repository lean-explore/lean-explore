//! Replaying a file's scope commands: binder groups, redeclared variables, `include` and
//! `omit`, and commands that wrap the next one.

use lean_source::statement::binders::{
    Binder, binder_groups, merge_binders, normalize, parse_binders, render_binders, split_binder,
    type_key,
};
use lean_source::statement::scope::{Scope, ScopeCommand, ScopeTracker, scopes_at_declarations};
use lean_source::statement::text::mask_strings;
use lean_source::{Command, CommandKind, Span};
use std::collections::HashSet;

/// Commands for the lines of a source text, one command per line, each with its kind and
/// namespace.
fn commands(lines: &[(CommandKind, &str, &str)]) -> (String, Vec<Command>, Vec<String>) {
    let mut source = String::new();
    let mut commands = Vec::new();
    let mut namespaces: Vec<String> = Vec::new();
    for (position, (kind, namespace, line)) in lines.iter().enumerate() {
        if position > 0 {
            source.push('\n');
        }
        let start = source.len() as u32;
        source.push_str(line);
        let index = match namespaces.iter().position(|known| known == namespace) {
            Some(index) => index,
            None => {
                namespaces.push(namespace.to_string());
                namespaces.len() - 1
            }
        };
        commands.push(Command {
            kind: *kind,
            range: Span {
                start,
                end: source.len() as u32,
            },
            head: Span::default(),
            namespace: index as u32,
        });
    }
    (source, commands, namespaces)
}

/// The scope at each declaration of a file, with the name it declares, in file order.
fn scopes_by_name(lines: &[(CommandKind, &str, &str)]) -> Vec<(String, Scope)> {
    let (source, commands, namespaces) = commands(lines);
    scopes_at_declarations(source.as_bytes(), &commands, &namespaces)
        .into_iter()
        .map(|(offset, scope)| {
            let name = source[offset as usize..].split_whitespace().nth(1).unwrap();
            (name.to_string(), scope)
        })
        .collect()
}

fn scope_of<'s>(scopes: &'s [(String, Scope)], name: &str) -> &'s Scope {
    &scopes.iter().find(|(found, _)| found == name).unwrap().1
}

fn rendered(binders: &[Binder]) -> String {
    render_binders(binders)
}

fn names(names: &[&str]) -> HashSet<String> {
    names.iter().map(|name| name.to_string()).collect()
}

fn positions(positions: &[usize]) -> HashSet<usize> {
    positions.iter().copied().collect()
}

fn tracker(commands: &[(ScopeCommand, &str)]) -> ScopeTracker {
    let mut tracker = ScopeTracker::new();
    for (kind, text) in commands {
        tracker.apply(*kind, text);
    }
    tracker
}

use CommandKind::{Declaration, End, Mutual, Namespace, Open, Other, Section, SetOption, Variable};
use ScopeCommand::{Include, Omit};

#[test]
fn groups_are_the_top_level_brackets() {
    let text = "{α : Type*} [Group α] (f : (a : α) → β a) ⦃x y : α⦄ stray)";
    assert_eq!(
        binder_groups(text),
        [
            ('{', "α : Type*"),
            ('[', "Group α"),
            ('(', "f : (a : α) → β a"),
            ('⦃', "x y : α"),
        ]
    );
}

#[test]
fn split_at_the_top_level_colon() {
    let none: Vec<&str> = Vec::new();
    assert_eq!(split_binder("a b : α"), (vec!["a", "b"], "α"));
    assert_eq!(split_binder("f : (a : α) → β"), (vec!["f"], "(a : α) → β"));
    assert_eq!(
        split_binder("Fact (p := 2)"),
        (none.clone(), "Fact (p := 2)")
    );
    assert_eq!(split_binder("n := 0"), (none, "n := 0"));
}

#[test]
fn parse_and_render() {
    let text = "{α : Type*} [Group α] [inst : Fintype α] (R) {a b}";
    let binders = parse_binders(text);
    let read: Vec<(Vec<&str>, &str, bool)> = binders
        .iter()
        .map(|b| {
            let names = b.names.iter().map(String::as_str).collect();
            (names, b.type_.as_str(), b.is_instance())
        })
        .collect();
    assert_eq!(
        read,
        [
            (vec!["α"], "Type*", false),
            (vec![], "Group α", true),
            (vec!["inst"], "Fintype α", true),
            (vec!["R"], "", false),
            (vec!["a", "b"], "", false),
        ]
    );
    assert_eq!(rendered(&binders), text);
}

#[test]
fn typed_redeclaration_replaces_the_earlier_one() {
    let merged = merge_binders(&parse_binders("{α β : Type*} (α : Type u)"));
    assert_eq!(rendered(&merged), "{β : Type*} (α : Type u)");
}

#[test]
fn second_of_two_same_names_hides_the_first() {
    // `{𝕜 E F F : Type*}` declares `F` twice; only the second can be used.
    let merged = merge_binders(&parse_binders("{𝕜 E F F : Type*} [NormedAddCommGroup F]"));
    assert_eq!(rendered(&merged), "{𝕜 E F : Type*} [NormedAddCommGroup F]");
}

#[test]
fn redeclaring_every_name_drops_the_old_binder() {
    // `[Group α]` is about the first `α`, which the second hides.
    let merged = merge_binders(&parse_binders("{α : Type*} [Group α] (α : Type u)"));
    assert_eq!(rendered(&merged), "(α : Type u)");
}

#[test]
fn typeless_binder_changes_the_bracket_in_place() {
    let merged = merge_binders(&parse_binders("{R S : Type*} [Ring R] (R)"));
    assert_eq!(rendered(&merged), "{S : Type*} (R : Type*) [Ring R]");
}

#[test]
fn typeless_binder_skips_unrelated_groups() {
    let merged = merge_binders(&parse_binders("{a : α} {b : β} (b)"));
    assert_eq!(rendered(&merged), "{a : α} (b : β)");
}

#[test]
fn typeless_binder_for_the_whole_group() {
    let merged = merge_binders(&parse_binders("{a b : α} (a b)"));
    assert_eq!(rendered(&merged), "(a b : α)");
}

#[test]
fn typeless_binder_of_a_new_name_declares_it() {
    let merged = merge_binders(&parse_binders("{M} [Monoid M]"));
    assert_eq!(rendered(&merged), "{M} [Monoid M]");
    assert_eq!(merged[0].type_, "");
}

#[test]
fn frames_are_merged_and_popped() {
    let mut tracker = tracker(&[
        (ScopeCommand::Variable, "variable {α : Type*}"),
        (ScopeCommand::Open, "open  Set   Function"),
    ]);
    tracker.push();
    tracker.apply(ScopeCommand::Variable, "variable [Group α]");
    tracker.apply(Include, "include h x");
    tracker.apply(Omit, "omit [Fintype α] y");

    let inner = tracker.snapshot("Foo");
    assert_eq!(inner.namespace, "Foo");
    assert_eq!(inner.opens, ["open Set Function"]);
    assert_eq!(rendered(&inner.binders), "{α : Type*} [Group α]");
    assert_eq!(inner.included, names(&["h", "x"]));
    assert_eq!(inner.omitted, names(&["y"]));
    assert!(inner.omitted_positions.is_empty());

    tracker.pop();
    let outer = tracker.snapshot("");
    assert_eq!(rendered(&outer.binders), "{α : Type*}");
    assert!(outer.included.is_empty());
}

#[test]
fn latest_include_or_omit_decides() {
    let snapshot = tracker(&[
        (Include, "include h k"),
        (Omit, "omit h"),
        (Include, "include h"),
        (Omit, "omit k"),
    ])
    .snapshot("");
    assert_eq!(snapshot.included, names(&["h"]));
    assert_eq!(snapshot.omitted, names(&["k"]));
}

#[test]
fn comments_inside_scope_commands_are_not_read() {
    let snapshot = tracker(&[
        (
            ScopeCommand::Variable,
            "variable {α : Type} -- (α is the carrier)\n  (a : α)",
        ),
        (
            ScopeCommand::Variable,
            "variable -- see [Foo]\n  {β : Type} -- unbalanced (\n  [Inhabited β]",
        ),
        (Include, "include /- p -/ a"),
        (Omit, "omit /- q -/ [Inhabited β]"),
    ])
    .snapshot("");
    assert_eq!(
        rendered(&snapshot.binders),
        "{α : Type} (a : α) {β : Type} [Inhabited β]"
    );
    assert_eq!(snapshot.included, names(&["a"]));
    assert!(snapshot.omitted.is_empty());
    assert_eq!(snapshot.omitted_positions, positions(&[3]));
}

#[test]
fn omit_selects_among_the_instances_declared_so_far() {
    let first = tracker(&[
        (ScopeCommand::Variable, "variable [i : C] [j : C]"),
        (Omit, "omit [i : C]"),
    ]);
    assert_eq!(first.snapshot("").omitted_positions, positions(&[0]));

    let second = tracker(&[
        (ScopeCommand::Variable, "variable [i : C]"),
        (Omit, "omit [C]"),
        (ScopeCommand::Variable, "variable [j : C]"),
    ]);
    assert_eq!(second.snapshot("").omitted_positions, positions(&[0]));
}

#[test]
fn omit_by_type_ignores_grouping() {
    let tracker = tracker(&[
        (
            ScopeCommand::Variable,
            "variable [DecidablePred (fun x ↦ x ∈ I)]",
        ),
        (Omit, "omit [DecidablePred fun x ↦ x ∈ I]"),
    ]);
    assert_eq!(tracker.snapshot("").omitted_positions, positions(&[0]));
}

#[test]
fn omit_keeps_grouping_that_matters() {
    let first = tracker(&[
        (
            ScopeCommand::Variable,
            "variable [Tag (1 + (2 * 3))] [Tag ((1 + 2) * 3)]",
        ),
        (Omit, "omit [Tag (1 + (2 * 3))]"),
    ]);
    assert_eq!(first.snapshot("").omitted_positions, positions(&[0]));

    let second = tracker(&[
        (
            ScopeCommand::Variable,
            "variable [base : Inhabited α] [extra : Inhabited (α)]",
        ),
        (Omit, "omit [Inhabited α]"),
    ]);
    assert_eq!(second.snapshot("").omitted_positions, positions(&[0, 1]));
}

#[test]
fn type_with_a_stray_parenthesis_is_left_as_written() {
    assert_eq!(type_key("Tag  x)"), "Tag x)");
    assert_eq!(type_key("P (fun x ↦ (q) x)"), "P fun x ↦ q x");
}

#[test]
fn which_parentheses_group_nothing() {
    assert_eq!(type_key("(Inhabited α)"), type_key("Inhabited α"));
    assert_ne!(
        type_key("TokenParser \"(ident)\""),
        type_key("TokenParser \"ident\"")
    );
    assert_ne!(
        type_key("NodeCount (1+(2*3))"),
        type_key("NodeCount ((1+2)*3)")
    );
    assert_eq!(type_key("Foo (a) (b.c)"), "Foo a b.c");
}

#[test]
fn omit_by_type_undoes_include_by_name() {
    let snapshot = tracker(&[
        (ScopeCommand::Variable, "variable [i : C]"),
        (Include, "include i"),
        (Omit, "omit [C]"),
    ])
    .snapshot("");
    assert!(snapshot.included.is_empty());
    assert_eq!(snapshot.omitted_positions, positions(&[0]));
}

#[test]
fn instances_are_omitted_by_type_or_by_name() {
    let snapshot = tracker(&[
        (
            ScopeCommand::Variable,
            "variable [i : Inhabited α] [Fintype  α] [j : Nonempty α]",
        ),
        (Omit, "omit [Fintype α] [j : Nonempty α]"),
    ])
    .snapshot("");
    assert_eq!(snapshot.omitted_positions, positions(&[1, 2]));
    assert_eq!(snapshot.omitted, names(&["j"]));
}

#[test]
fn include_restores_an_instance_omitted_by_type() {
    let snapshot = tracker(&[
        (ScopeCommand::Variable, "variable [i : Nonempty Nat]"),
        (Omit, "omit [Nonempty Nat]"),
        (Include, "include i"),
    ])
    .snapshot("");
    assert!(snapshot.omitted_positions.is_empty());
    assert_eq!(snapshot.included, names(&["i"]));
}

#[test]
fn pop_at_the_top_level_is_ignored() {
    let mut tracker = ScopeTracker::new();
    tracker.pop();
    tracker.apply(ScopeCommand::Variable, "variable");
    tracker.apply(Include, "include");
    assert!(tracker.snapshot("").binders.is_empty());
}

#[test]
fn other_wrappers_do_not_end_a_temporary_scope() {
    let scopes = scopes_by_name(&[
        (Open, "", "open A in"),
        (SetOption, "", "set_option maxHeartbeats 100 in"),
        (Declaration, "", "theorem t : True"),
        (Declaration, "", "theorem u : True"),
    ]);
    assert_eq!(scope_of(&scopes, "t").opens, ["open A"]);
    assert!(scope_of(&scopes, "u").opens.is_empty());
    let order: Vec<&str> = scopes.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(order, ["t", "u"]);
}

#[test]
fn scope_command_wrapped_by_an_option_changes_nothing() {
    let scopes = scopes_by_name(&[
        (SetOption, "", "set_option maxHeartbeats 100 in"),
        (Open, "", "open Nat"),
        (Declaration, "", "theorem after : True := trivial"),
    ]);
    assert!(scope_of(&scopes, "after").opens.is_empty());
}

#[test]
fn comment_in_a_namespace_command() {
    let scopes = scopes_by_name(&[
        (Variable, "", "variable (m : Nat)"),
        (Section, "", "section"),
        (Variable, "", "variable (k : Nat)"),
        (Namespace, "", "namespace /- note -/ A.B"),
        (End, "", "end A.B"),
        (Declaration, "", "theorem inside : True := trivial"),
    ]);
    assert_eq!(
        rendered(&scope_of(&scopes, "inside").binders),
        "(m : Nat) (k : Nat)"
    );
}

#[test]
fn wrapped_scope_command_ends_with_its_wrapper() {
    let scopes = scopes_by_name(&[
        (Variable, "", "variable (n : Nat)"),
        (Other, "", "include n in"),
        (Open, "", "open Nat"),
        (Declaration, "", "theorem t : True"),
        (Other, "", "include n in"),
        (Section, "", "section"),
        (Declaration, "", "theorem u : True"),
    ]);
    assert!(scope_of(&scopes, "t").included.is_empty());
    assert!(scope_of(&scopes, "t").opens.is_empty());
    assert!(scope_of(&scopes, "u").included.is_empty());
}

#[test]
fn dotted_namespace_opens_and_closes_two_scopes() {
    let scopes = scopes_by_name(&[
        (Namespace, "", "namespace A.B"),
        (Variable, "", "variable (a : Nat)"),
        (Declaration, "", "theorem t : True"),
        (End, "", "end A.B"),
        (Declaration, "", "theorem u : True"),
        (Namespace, "", "namespace C.D"),
        (Variable, "", "variable (c : Nat)"),
        (End, "", "end D"),
        (Declaration, "", "theorem v : True"),
    ]);
    assert_eq!(rendered(&scope_of(&scopes, "t").binders), "(a : Nat)");
    assert!(scope_of(&scopes, "u").binders.is_empty());
    assert!(scope_of(&scopes, "v").binders.is_empty());
}

#[test]
fn instances_about_a_redeclared_variable_are_dropped() {
    // `Submonoid.fg_of_divisive`: `[Monoid M]` is about the `M` declared first, which the
    // second `variable {M : Type*}` hides.
    let scopes = scopes_by_name(&[
        (
            Variable,
            "",
            "variable {M : Type*} [Monoid M] {N : Type*} [Monoid N]",
        ),
        (Section, "", "section"),
        (
            Variable,
            "",
            "variable {M : Type*} [CommMonoid M] [PartialOrder M]",
        ),
        (
            Declaration,
            "",
            "theorem fg_of_divisive {P : Submonoid M} : P.FG",
        ),
        (End, "", "end"),
        (Declaration, "", "theorem after : True"),
    ]);
    assert_eq!(
        rendered(&scope_of(&scopes, "fg_of_divisive").binders),
        "{N : Type*} [Monoid N] {M : Type*} [CommMonoid M] [PartialOrder M]"
    );
    assert_eq!(
        rendered(&scope_of(&scopes, "after").binders),
        "{M : Type*} [Monoid M] {N : Type*} [Monoid N]"
    );
}

#[test]
fn escaped_name_is_one_scope() {
    // `«A.B»` is one component. `end` closes as many scopes as its name has components, here
    // `«A.B»` and `X`, even though Lean then reports that the name does not match.
    let scopes = scopes_by_name(&[
        (Namespace, "", "namespace X"),
        (Variable, "", "variable (x : Nat)"),
        (Namespace, "", "namespace «A.B»"),
        (Variable, "", "variable (a : Nat)"),
        (Declaration, "", "theorem t : True"),
        (End, "", "end A.B"),
        (Declaration, "", "theorem u : True"),
    ]);
    assert_eq!(
        rendered(&scope_of(&scopes, "t").binders),
        "(x : Nat) (a : Nat)"
    );
    assert!(scope_of(&scopes, "u").binders.is_empty());
}

#[test]
fn wrapper_before_mutual_covers_the_block_and_end_closes_it() {
    let scopes = scopes_by_name(&[
        (Section, "", "section"),
        (Variable, "", "variable (h : True) (k : True)"),
        (Other, "", "include h in"),
        (Mutual, "", "mutual"),
        (Declaration, "", "theorem a : True"),
        (Declaration, "", "theorem b : True"),
        (End, "", "end"),
        (Declaration, "", "theorem c : True"),
        (End, "", "end"),
        (Declaration, "", "theorem d : True"),
    ]);
    assert_eq!(scope_of(&scopes, "a").included, names(&["h"]));
    assert_eq!(scope_of(&scopes, "b").included, names(&["h"]));
    assert!(scope_of(&scopes, "c").included.is_empty());
    assert_eq!(
        rendered(&scope_of(&scopes, "c").binders),
        "(h : True) (k : True)"
    );
    assert!(scope_of(&scopes, "d").binders.is_empty());
}

#[test]
fn raw_strings_are_strings() {
    assert_eq!(normalize("M  r#\"a  \"b\"#   x"), "M r#\"a  \"b\"# x");
    assert_eq!(mask_strings("f r#\"( \" [\"# (x)"), "f \"        \" (x)");
}

#[test]
fn normalize_keeps_whitespace_inside_strings() {
    assert_eq!(normalize("  Mark   \"a  b\"\n  x "), "Mark \"a  b\" x");
    assert_ne!(normalize("Mark \"a  b\""), normalize("Mark \"a b\""));
}

#[test]
fn brackets_inside_strings_are_not_brackets() {
    assert_eq!(mask_strings("f \"a)b\" \"\\\"\" x"), "f \"   \" \"  \" x");
    let binders = parse_binders("(h : text \")\" = \": x\") (n : Nat)");
    let read: Vec<(Vec<&str>, &str)> = binders
        .iter()
        .map(|b| {
            (
                b.names.iter().map(String::as_str).collect(),
                b.type_.as_str(),
            )
        })
        .collect();
    assert_eq!(
        read,
        [(vec!["h"], "text \")\" = \": x\""), (vec!["n"], "Nat"),]
    );
}

/// A file of every kind of scope command, by line.
fn declarations_file() -> Vec<(String, Scope)> {
    scopes_by_name(&[
        (Namespace, "", "namespace Foo"),
        (Variable, "Foo", "variable {α : Type*} (h : α)"),
        (Declaration, "Foo", "theorem first : True"),
        (Other, "Foo", "include h"),
        (Section, "Foo", "section"),
        (Variable, "Foo", "variable [Group α]"),
        (Declaration, "Foo", "theorem second : True"),
        (End, "Foo", "end"),
        (Other, "Foo", "omit h in"),
        (Variable, "Foo", "variable (β : Type*) in"),
        (Open, "Foo", "open Set in"),
        (Declaration, "Foo", "theorem third : True"),
        (Declaration, "Foo", "theorem fourth : True"),
        (End, "Foo", "end Foo"),
        (Declaration, "", "theorem fifth : True"),
    ])
}

#[test]
fn one_scope_per_declaration() {
    let scopes = declarations_file();
    let order: Vec<&str> = scopes.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(order, ["first", "second", "third", "fourth", "fifth"]);
}

#[test]
fn variables_and_namespace() {
    let scopes = declarations_file();
    let first = scope_of(&scopes, "first");
    assert_eq!(first.namespace, "Foo");
    assert_eq!(rendered(&first.binders), "{α : Type*} (h : α)");
    assert!(first.included.is_empty());
}

#[test]
fn include_and_section() {
    let scopes = declarations_file();
    assert_eq!(scope_of(&scopes, "second").included, names(&["h"]));
    assert_eq!(
        rendered(&scope_of(&scopes, "second").binders),
        "{α : Type*} (h : α) [Group α]"
    );
    assert_eq!(
        rendered(&scope_of(&scopes, "fourth").binders),
        "{α : Type*} (h : α)"
    );
}

#[test]
fn commands_ending_in_apply_to_one_declaration() {
    let scopes = declarations_file();
    let third = scope_of(&scopes, "third");
    assert_eq!(third.omitted, names(&["h"]));
    assert_eq!(third.opens, ["open Set"]);
    assert!(rendered(&third.binders).ends_with("(β : Type*)"));
    let fourth = scope_of(&scopes, "fourth");
    assert!(fourth.omitted.is_empty());
    assert!(fourth.opens.is_empty());
    assert_eq!(fourth.included, names(&["h"]));
}

#[test]
fn namespace_end_clears_its_scope() {
    let scopes = declarations_file();
    let fifth = scope_of(&scopes, "fifth");
    assert_eq!(fifth.namespace, "");
    assert!(fifth.binders.is_empty());
    assert!(fifth.included.is_empty());
}
