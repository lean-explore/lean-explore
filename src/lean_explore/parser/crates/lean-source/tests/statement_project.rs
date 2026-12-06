//! The statement contexts of a whole project: generated constants, aliases and their chains,
//! across files.

use lean_source::refs::{Project, SourceFile};
use lean_source::statement::{Declaration, File, statement_contexts};
use lean_source::{Command, CommandKind, DeclKind, Parsed, Span, parse};
use std::collections::BTreeMap;

/// A statement as shown, with its note.
type Shown = (String, Option<String>);

/// One declaration of a test file, given by the fields statement contexts read.
#[derive(Clone)]
struct Spec {
    name: Option<&'static str>,
    kind: DeclKind,
    text: &'static str,
    generated: bool,
    origin: Option<&'static str>,
    parent: Option<usize>,
    private: bool,
    references: Vec<&'static str>,
}

fn written(name: Option<&'static str>, kind: DeclKind, text: &'static str) -> Spec {
    Spec {
        name,
        kind,
        text,
        generated: false,
        origin: None,
        parent: None,
        private: false,
        references: Vec::new(),
    }
}

fn alias(name: &'static str, text: &'static str, references: &[&'static str]) -> Spec {
    Spec {
        references: references.to_vec(),
        ..written(Some(name), DeclKind::Alias, text)
    }
}

fn generated(
    name: &'static str,
    kind: DeclKind,
    origin: Option<&'static str>,
    parent: usize,
) -> Spec {
    Spec {
        generated: true,
        origin,
        parent: Some(parent),
        ..written(Some(name), kind, "")
    }
}

/// A test file: its source and commands, and each declaration with its range, the
/// position of its own name, and its signature.
struct TestFile {
    source: String,
    commands: Vec<Command>,
    namespaces: Vec<String>,
    declarations: Vec<(Spec, Span, Span, Span)>,
}

/// Appends `text` as a line of `source` and returns where it lies.
fn line(source: &mut String, text: &str) -> Span {
    if !source.is_empty() {
        source.push('\n');
    }
    let start = source.len() as u32;
    source.push_str(text);
    Span {
        start,
        end: source.len() as u32,
    }
}

fn command(kind: CommandKind, range: Span) -> Command {
    Command {
        kind,
        range,
        head: Span::default(),
        namespace: 0,
    }
}

/// A file in namespace `namespace`: the scope commands, then one command per declaration.
/// The names of `alias ⟨a, b⟩` share one command; a generated constant is written nowhere
/// and takes the place of its parent.
fn test_file(namespace: &str, scope: &[(CommandKind, &str)], specs: Vec<Spec>) -> TestFile {
    let mut source = String::new();
    let mut commands = Vec::new();
    for (kind, text) in scope {
        let range = line(&mut source, text);
        commands.push(command(*kind, range));
    }
    let mut declarations: Vec<(Spec, Span, Span, Span)> = Vec::new();
    for spec in specs {
        let shared = declarations
            .iter()
            .find(|(other, ..)| !spec.generated && !other.generated && other.text == spec.text);
        let range = if spec.generated {
            spec.parent
                .and_then(|parent| declarations.get(parent))
                .map_or(Span::default(), |(_, range, ..)| *range)
        } else if let Some((_, range, ..)) = shared {
            *range
        } else {
            let range = line(&mut source, spec.text);
            commands.push(command(CommandKind::Declaration, range));
            range
        };
        let last = spec.name.unwrap_or("").rsplit('.').next().unwrap_or("");
        let at = range.start + spec.text.find(last).unwrap_or(0) as u32;
        let selection = Span {
            start: at,
            end: at + last.len() as u32,
        };
        let signature_length = spec.text.split(" :=").next().unwrap_or("").len() as u32;
        let signature = Span {
            start: range.start,
            end: range.start + signature_length,
        };
        declarations.push((spec, range, selection, signature));
    }
    TestFile {
        source,
        commands,
        namespaces: vec![namespace.to_string()],
        declarations,
    }
}

fn files(test_files: &[TestFile]) -> Vec<File<'_>> {
    test_files
        .iter()
        .map(|file| File {
            source: file.source.as_bytes(),
            commands: &file.commands,
            namespaces: &file.namespaces,
            declarations: file
                .declarations
                .iter()
                .map(|(spec, range, selection, signature)| Declaration {
                    kind: spec.kind,
                    name: spec.name,
                    generated: spec.generated,
                    parent: spec.parent,
                    origin: spec.origin,
                    private: spec.private,
                    range: *range,
                    selection: *selection,
                    signature: *signature,
                    doc: None,
                    references: spec.references.clone(),
                })
                .collect(),
        })
        .collect()
}

/// The statement contexts of each file, by declaration index.
fn contexts(test_files: &[TestFile]) -> Vec<BTreeMap<usize, Shown>> {
    statement_contexts(&files(test_files))
        .into_iter()
        .map(|file| {
            file.into_iter()
                .map(|(index, context)| (index, (context.text(), context.note)))
                .collect()
        })
        .collect()
}

fn shown(statement: &str, note: Option<&str>) -> Shown {
    (statement.to_string(), note.map(String::from))
}

fn note(context: &Shown) -> &str {
    context.1.as_deref().unwrap_or("")
}

#[test]
fn plain_declaration() {
    let file = test_file(
        "Ns",
        &[(CommandKind::Variable, "variable (a : Nat)")],
        vec![written(
            Some("Ns.t"),
            DeclKind::Theorem,
            "theorem t : a = a := rfl",
        )],
    );
    let [contexts] = <[_; 1]>::try_from(contexts(&[file])).unwrap();
    assert_eq!(
        contexts,
        BTreeMap::from([(
            0,
            shown("namespace Ns\nvariable (a : Nat)\ntheorem t : a = a", None)
        )])
    );
}

#[test]
fn generated_declaration_shows_its_parent() {
    let file = test_file(
        "Ns",
        &[],
        vec![
            written(
                Some("Ns.mul"),
                DeclKind::Theorem,
                "theorem mul : True := trivial",
            ),
            generated("Ns.add", DeclKind::Theorem, Some("to_additive"), 0),
            generated("Ns.lost", DeclKind::Theorem, None, 9),
        ],
    );
    let [contexts] = <[_; 1]>::try_from(contexts(&[file])).unwrap();
    assert_eq!(contexts[&1].0, contexts[&0].0);
    assert!(note(&contexts[&1]).contains("generated from `Ns.mul`, the declaration shown"));
    assert!(!contexts.contains_key(&2));
}

#[test]
fn generated_from_an_unnamed_instance() {
    let file = test_file(
        "Ns",
        &[],
        vec![
            written(None, DeclKind::Instance, "instance : Mul Nat := ⟨Nat.mul⟩"),
            generated("Ns.addInst", DeclKind::Instance, Some("to_additive"), 0),
        ],
    );
    let [contexts] = <[_; 1]>::try_from(contexts(&[file])).unwrap();
    assert_eq!(contexts.keys().copied().collect::<Vec<_>>(), [1]);
    assert_eq!(
        contexts[&1].0,
        "namespace Ns\ninstance : Mul Nat := ⟨Nat.mul⟩"
    );
    assert!(note(&contexts[&1]).contains("generated from the declaration shown, by"));
}

#[test]
fn alias_shows_its_target() {
    let file = test_file(
        "Ns",
        &[],
        vec![
            written(
                Some("Ns.t"),
                DeclKind::Theorem,
                "theorem t : True := trivial",
            ),
            alias("Ns.u", "alias u := t", &["Ns.t"]),
            alias("Ns.w", "alias w := u", &["Ns.u"]),
            alias("Ns.v", "alias v := missing", &[]),
            alias("Ns.s", "alias s := s", &["Ns.s"]),
            alias("Ns.x", "alias x := y", &["Other.y"]),
        ],
    );
    let [contexts] = <[_; 1]>::try_from(contexts(&[file])).unwrap();
    let target = &contexts[&0].0;
    assert_eq!(
        contexts[&1],
        shown(
            target,
            Some("`Ns.u` is another name for `Ns.t`, the declaration shown.")
        )
    );
    assert_eq!(
        contexts[&2],
        shown(
            target,
            Some("`Ns.w` is another name for `Ns.t`, the declaration shown.")
        )
    );
    assert_eq!(
        contexts[&3],
        shown("namespace Ns\nalias v := missing", None)
    );
    assert_eq!(contexts[&4].1, None);
    assert_eq!(contexts[&5].1, None);
}

#[test]
fn alias_without_a_target_keeps_its_own_source() {
    let file = test_file("Ns", &[], vec![alias("Ns.x", "alias x", &[])]);
    let [contexts] = <[_; 1]>::try_from(contexts(&[file])).unwrap();
    assert_eq!(contexts[&0].1, None);
}

#[test]
fn paired_alias_states_its_direction() {
    let pair = "alias ⟨N.fwd, N.rev⟩ := t";
    let file = test_file(
        "Ns",
        &[],
        vec![
            written(Some("Ns.t"), DeclKind::Theorem, "theorem t : p ↔ q := h"),
            alias("Ns.N.fwd", pair, &["Ns.t"]),
            alias("Ns.N.rev", pair, &["Ns.t"]),
            alias("Ns.back", "alias ⟨_, back⟩ := t", &["Ns.t"]),
            alias("Ns.w", "alias w := N.rev", &["Ns.N.rev"]),
        ],
    );
    let [contexts] = <[_; 1]>::try_from(contexts(&[file])).unwrap();
    assert!(note(&contexts[&1]).contains("the forward implication, from its left-hand side"));
    assert!(note(&contexts[&2]).contains("the reverse implication, from its right-hand side"));
    assert!(note(&contexts[&3]).contains("the reverse implication"));
    assert_eq!(
        contexts[&4],
        shown(
            &contexts[&0].0,
            Some(
                "`Ns.w` is one direction of the equivalence `Ns.t`, the declaration shown: the \
                 reverse implication, from its right-hand side to its left-hand side."
            )
        )
    );
}

#[test]
fn alias_target_in_another_file() {
    let first = test_file(
        "A",
        &[],
        vec![written(
            Some("A.t"),
            DeclKind::Theorem,
            "theorem t : True := trivial",
        )],
    );
    let second = test_file("B", &[], vec![alias("B.u", "alias u := t", &["A.t"])]);
    let contexts = contexts(&[first, second]);
    assert!(note(&contexts[1][&0]).contains("another name for `A.t`"));
}

#[test]
fn two_declarations_of_one_name_keep_their_own_statements() {
    let private = Spec {
        private: true,
        ..written(
            Some("N.dup"),
            DeclKind::Theorem,
            "theorem dup : True := trivial",
        )
    };
    let first = test_file("N", &[], vec![private]);
    let second = test_file(
        "N",
        &[],
        vec![
            written(
                Some("N.dup"),
                DeclKind::Theorem,
                "theorem dup : False → False := id",
            ),
            alias("N.same", "alias same := dup", &["N.dup"]),
        ],
    );
    let contexts = contexts(&[first, second]);
    assert_eq!(contexts[0][&0].0, "namespace N\ntheorem dup : True");
    assert_eq!(
        contexts[1][&0].0,
        "namespace N\ntheorem dup : False → False"
    );
    assert_eq!(contexts[1][&1].0, contexts[1][&0].0);
}

#[test]
fn declaration_before_any_command_has_an_empty_scope() {
    let mut file = test_file(
        "",
        &[],
        vec![written(Some("t"), DeclKind::Def, "def t := 1")],
    );
    file.commands.clear();
    assert_eq!(
        contexts(&[file]),
        [BTreeMap::from([(0, shown("def t := 1", None))])]
    );
}

/// The statement contexts of a project parsed from `(module, source)` pairs, per file by
/// declaration name. Of two declarations with one name, the later one is kept.
fn parsed_contexts(sources: &[(&str, &str)]) -> Vec<BTreeMap<String, Shown>> {
    let parsed: Vec<Parsed> = sources.iter().map(|(_, s)| parse(s.as_bytes())).collect();
    let source_files: Vec<SourceFile> = sources
        .iter()
        .zip(&parsed)
        .map(|((module, source), parsed)| SourceFile {
            module,
            source: source.as_bytes(),
            parsed,
        })
        .collect();
    let known: [&str; 0] = [];
    let references = Project::new(&source_files, &known, false).detailed_references();
    let files: Vec<File> = sources
        .iter()
        .zip(&parsed)
        .zip(&references)
        .map(|(((_, source), parsed), references)| {
            File::new(source.as_bytes(), parsed, Some(references))
        })
        .collect();
    let contexts = statement_contexts(&files);
    files
        .iter()
        .zip(contexts)
        .map(|(file, contexts)| {
            contexts
                .into_iter()
                .filter_map(|(index, context)| {
                    let name = file.declarations[index].name?;
                    Some((name.to_string(), (context.text(), context.note)))
                })
                .collect()
        })
        .collect()
}

const ALIASES: &str = r#"theorem t : a ↔ b := sorry
namespace N
alias ⟨rev, Fwd.rev⟩ := t
alias w := Fwd.rev
alias ⟨_, _root_.RC.rev⟩ := t
private theorem p : True := trivial
alias q := p
@[to_additive] theorem m_one : (1 : M) = 1 := rfl
alias zero := m_zero
alias fromRoot := _root_.m_zero
@[deprecated (since := "2026-01-01")] alias old := p
structure S where
  x : Nat
alias injective := S.mk.injEq
/-- Like `alias ⟨x, y⟩ := t`. -/
alias /- both -/ ⟨going, back⟩ := t
alias ⟨/- outer /- inner -/ , -/ f, r⟩ := t
theorem «a b» : True := trivial
alias copy := «a b»
alias ⟨
  -- The forward direction uses `/-` openers.
  ahead,
  -- The reverse direction uses `-/` closers.
  behind⟩ := t
theorem lt : a < b := sorry
@[to_dual gt'] alias lt' := lt
@[to_additive my_add] theorem m_two : (2 : M) = 2 := rfl
alias named := my_add
alias c1 := p
alias c2 := c1
alias c3 := c2
alias c4 := c3
alias c5 := c4
alias c6 := c5
alias c7 := c6
alias c8 := c7
alias c9 := c8
end N
section
variable (m : Nat)
include m
namespace /- note -/ A.B
end A.B
set_option maxHeartbeats 100 in
open Nat
theorem keeps : True := trivial
end
"#;

#[test]
fn parsed_aliases_resolve_directions_targets_and_chains() {
    let [by_name] = <[_; 1]>::try_from(parsed_contexts(&[("Aliases", ALIASES)])).unwrap();
    let note = |name: &str| note(&by_name[name]).to_string();
    // A name that ends like both members is told apart by where it stands.
    assert!(note("N.rev").contains("forward implication"));
    assert!(note("N.Fwd.rev").contains("reverse implication"));
    assert!(note("N.w").contains("reverse implication"));
    assert!(note("RC.rev").contains("reverse implication"));
    // A private target in the same file, and a long chain down to it.
    assert_eq!(by_name["N.q"].0, "namespace N\ntheorem p : True");
    assert_eq!(
        by_name["N.c9"],
        shown(
            "namespace N\ntheorem p : True",
            Some("`N.c9` is another name for `N.p`, the declaration shown.")
        )
    );
    // An alias of a generated constant shows the written statement and says both steps.
    assert_eq!(by_name["N.zero"].0, by_name["N.m_one"].0);
    // `_root_.m_zero` is not the `N.m_zero` of this namespace, and a constructor is not the
    // theorem derived from it.
    assert_eq!(by_name["N.fromRoot"].1, None);
    assert!(note("N.old").contains("another name for `N.p`"));
    assert_eq!(by_name["N.injective"].1, None);
    assert!(note("N.going").contains("forward implication"));
    assert!(note("N.back").contains("reverse implication"));
    assert!(note("N.f").contains("forward implication"));
    assert!(note("N.ahead").contains("forward implication"));
    assert!(note("N.behind").contains("reverse implication"));
    assert!(note("N.copy").contains("another name for `N.«a b»`"));
    // A constant generated from an alias shows what the alias stands for.
    assert_eq!(by_name["N.gt'"].0, by_name["N.lt"].0);
    assert!(note("N.gt'").ends_with("`N.lt'` is another name for `N.lt`, the declaration shown."));
    assert_eq!(by_name["N.named"].0, by_name["N.m_two"].0);
    assert!(note("N.named").contains("another name for `N.my_add`"));
    assert!(note("N.zero").starts_with(
        "`N.zero` is another name for `N.m_zero`, the declaration shown. `N.m_zero` is not \
         written in the source."
    ));
    // A comment in `namespace … A.B` and an `open` wrapped by `set_option … in`.
    assert_eq!(
        by_name["keeps"].0,
        "variable (m : Nat)\ntheorem keeps : True"
    );
}

const DEMO: &str = "namespace Demo

variable {α : Type*} [Mul α] (a b : α) (h : a = b) [i : Inhabited α]

/-- Multiplication commutes here. -/
@[to_additive]
theorem mul_comm' : a * b = b * a := sorry

include h in
set_option maxHeartbeats 100 in
theorem uses_h : b = a := h.symm

omit [Mul α] i in
theorem bare : (a : α) = a := rfl

theorem both : a = b ↔ b = a := eq_comm

open Nat in
alias other := uses_h

alias ⟨Pair.fwd, Pair.rev⟩ := both

alias again := Pair.rev

@[to_additive addInst]
instance : Inhabited Nat := ⟨0⟩

end Demo
";

#[test]
fn parsed_scope_gives_variables_include_omit_generated_names_and_aliases() {
    let [by_name] = <[_; 1]>::try_from(parsed_contexts(&[("Demo", DEMO)])).unwrap();
    let statement = |name: &str| by_name[name].0.clone();
    let note = |name: &str| note(&by_name[name]).to_string();
    assert_eq!(
        statement("Demo.mul_comm'"),
        "namespace Demo\nvariable {α : Type*} [Mul α] (a b : α) [i : Inhabited α]\n\
         /-- Multiplication commutes here. -/\ntheorem mul_comm' : a * b = b * a"
    );
    assert_eq!(
        statement("Demo.uses_h"),
        "namespace Demo\nvariable {α : Type*} [Mul α] (a b : α) (h : a = b) [i : Inhabited α]\n\
         theorem uses_h : b = a"
    );
    assert_eq!(
        statement("Demo.bare"),
        "namespace Demo\nvariable {α : Type*} (a : α)\ntheorem bare : (a : α) = a"
    );
    assert_eq!(statement("Demo.other"), statement("Demo.uses_h"));
    assert!(note("Demo.other").contains("another name for `Demo.uses_h`"));
    assert!(note("Demo.Pair.fwd").contains("forward implication"));
    assert!(note("Demo.Pair.rev").contains("reverse implication"));
    assert_eq!(statement("Demo.again"), statement("Demo.both"));
    assert!(note("Demo.again").contains("`Demo.both`, the declaration shown: the reverse"));
    assert_eq!(
        statement("Demo.addInst"),
        "namespace Demo\n@[to_additive addInst]\ninstance : Inhabited Nat := ⟨0⟩"
    );
    assert!(note("Demo.addInst").contains("generated from the declaration shown"));
}

#[test]
fn each_step_of_a_chain_is_resolved_in_its_own_file() {
    let contexts = parsed_contexts(&[
        (
            "A",
            "private theorem helper : True := trivial\nalias middle := helper\n",
        ),
        (
            "B",
            "import A\nprivate theorem helper : 0 = 0 := rfl\nalias outer := middle\n",
        ),
    ]);
    assert_eq!(contexts[1]["outer"].0, "theorem helper : True");
}
