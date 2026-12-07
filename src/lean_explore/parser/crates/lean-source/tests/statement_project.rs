//! The statement contexts of a whole project: generated constants, aliases and their chains,
//! across files.

use lean_source::refs::{Project, SourceFile};
use lean_source::statement::{Declaration, File, statement_contexts, statement_contexts_with};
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
                    approximate: false,
                    low_confidence: false,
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

/// Notations of the file, as in `Mathlib/Analysis/InnerProductSpace/Calculus.lean` and
/// `Mathlib/Topology/UniformSpace/AbstractCompletion.lean`.
const NOTATIONS: &str = r#"variable {𝕜 E : Type*} [RCLike 𝕜] [SeminormedAddCommGroup E] [InnerProductSpace 𝕜 E]
variable (pkg : AbstractCompletion α)
section
local notation "⟪" x ", " y "⟫" => inner 𝕜 x y
local notation "hatα" => pkg.space
theorem inner_self (x : E) : ⟪x, x⟫ = ‖x‖ ^ 2 := sorry
theorem dense : Dense (Set.range (ι : α → hatα)) := sorry
theorem plain (x y : hatαβ) : x = y := sorry
end
theorem after (x : E) : ⟪x, x⟫ = 0 := sorry
"#;

#[test]
fn notations_of_the_file_mention_what_they_stand_for() {
    let [by_name] = <[_; 1]>::try_from(parsed_contexts(&[("Notations", NOTATIONS)])).unwrap();
    assert_eq!(
        by_name["inner_self"].0,
        "variable {𝕜 E : Type*} [RCLike 𝕜] [SeminormedAddCommGroup E] [InnerProductSpace 𝕜 E]\n\
         theorem inner_self (x : E) : ⟪x, x⟫ = ‖x‖ ^ 2"
    );
    assert_eq!(
        by_name["dense"].0,
        "variable (pkg : AbstractCompletion α)\ntheorem dense : Dense (Set.range (ι : α → hatα))"
    );
    // `hatαβ` is another identifier, and a local notation ends with its section.
    assert_eq!(by_name["plain"].0, "theorem plain (x y : hatαβ) : x = y");
    assert_eq!(
        by_name["after"].0,
        "variable {E : Type*} [SeminormedAddCommGroup E]\ntheorem after (x : E) : ⟪x, x⟫ = 0"
    );
}

/// Notations whose patterns or expansions mislead a reading by first token or by name, as in
/// `Mathlib/Analysis/InnerProductSpace/Basic.lean`, `Mathlib/Data/List/Sort.lean`,
/// `Mathlib/Algebra/BigOperators/Expect.lean` and `Mathlib/LinearAlgebra/Matrix/Notation.lean`.
const MISLEADING_NOTATIONS: &str = r#"variable {α β : Type*} (r : α → α → Prop) (s : β → β → Prop)
variable {𝕜 F : Type*} [RCLike 𝕜] [NormedAddCommGroup F] [InnerProductSpace ℝ F] {m n : ℕ}
notation:max "⟪" x ", " y "⟫_" 𝕜:max => inner 𝕜 x y
local notation "⟪" x ", " y "⟫" => inner 𝕜 x y
local infixl:50 " ≼ " => r
local infixl:50 " ≼ " => s
syntax (name := bigsum) "∑ " ident " ∈ " term ", " term:67 : term
macro_rules (kind := bigsum)
  | `(∑ $x ∈ $t, $v) => do
    let s ← pure t
    `(Finset.sum $s (fun $x ↦ $v))
macro_rules
  | `(!![$[$rows],*]) => `(@Matrix.of (Fin $(quote m)) (Fin $(quote n)) _ ![$rows,*])
theorem real_inner (x y : F) : ⟪x, y⟫_ℝ = 0 := sorry
theorem sorted {a b : α} (h : a ≼ b) : True := sorry
theorem sums (t : Finset α) (f : α → ℕ) : ∑ i ∈ t, f i = 0 := sorry
theorem eta (A : Matrix (Fin 2) (Fin 2) α) : A = !![A 0 0, A 0 1] := sorry
"#;

#[test]
fn notations_are_read_by_their_whole_pattern_and_their_expansion() {
    let [by_name] = <[_; 1]>::try_from(parsed_contexts(&[(
        "MisleadingNotations",
        MISLEADING_NOTATIONS,
    )]))
    .unwrap();
    // `⟫_` is a longer token than the `⟫` of the local notation, which is not written.
    assert_eq!(
        by_name["real_inner"].0,
        "variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]\n\
         theorem real_inner (x y : F) : ⟪x, y⟫_ℝ = 0"
    );
    // Two notations for `≼` overload each other; neither `r` nor `s` is certain.
    assert_eq!(
        by_name["sorted"].0,
        "variable {α : Type*}\ntheorem sorted {a b : α} (h : a ≼ b) : True"
    );
    // `$s` and `$(quote m)` are computed by the macro and name no variable.
    assert_eq!(
        by_name["sums"].0,
        "variable {α : Type*}\ntheorem sums (t : Finset α) (f : α → ℕ) : ∑ i ∈ t, f i = 0"
    );
    assert_eq!(
        by_name["eta"].0,
        "variable {α : Type*}\ntheorem eta (A : Matrix (Fin 2) (Fin 2) α) : A = !![A 0 0, A 0 1]"
    );
}

/// A scoped notation and a local one for the same tokens, as in
/// `Mathlib/Analysis/InnerProductSpace/Defs.lean`.
const SCOPED_NOTATIONS: &str = r#"variable {𝕜 F : Type*} [RCLike 𝕜] [AddCommGroup F] [Module 𝕜 F]
scoped[RealInnerProductSpace] notation "⟪" x ", " y "⟫" => inner ℝ x y
local notation "⟪" x ", " y "⟫" => inner 𝕜 x y
theorem inner_zero (x : F) : ⟪x, 0⟫ = 0 := sorry
open RealInnerProductSpace in
theorem real_zero (x : F) : ⟪x, 0⟫ = 0 := sorry
"#;

#[test]
fn scoped_notations_count_only_where_their_namespace_is_open() {
    let [by_name] =
        <[_; 1]>::try_from(parsed_contexts(&[("ScopedNotations", SCOPED_NOTATIONS)])).unwrap();
    assert_eq!(
        by_name["inner_zero"].0,
        "variable {𝕜 F : Type*} [RCLike 𝕜] [AddCommGroup F] [Module 𝕜 F]\n\
         theorem inner_zero (x : F) : ⟪x, 0⟫ = 0"
    );
    // With both in force, the two overload each other and neither scalar field is certain.
    assert_eq!(
        by_name["real_zero"].0,
        "open RealInnerProductSpace\nvariable {F : Type*} [AddCommGroup F]\n\
         theorem real_zero (x : F) : ⟪x, 0⟫ = 0"
    );
}

/// Constructors of inductive types, as in `Mathlib/Data/List/Palindrome.lean` and
/// `Mathlib/GroupTheory/Congruence/Defs.lean`.
const CONSTRUCTORS: &str = r#"variable {α β : Type*} {M : Type*}
inductive Palindrome : List α → Prop
  /-- The empty list. -/
  | nil : Palindrome []
  | cons_concat : ∀ (x) {l}, Palindrome l → Palindrome (x :: (l ++ [x]))
inductive ConGen.Rel [Mul M] (r : M → M → Prop) : M → M → Prop where
  | of : ∀ x y, r x y → ConGen.Rel r x y
structure Pair (β) where
  intro ::
  fst : β
  snd : β
"#;

#[test]
fn constructors_show_the_header_of_their_type() {
    let [by_name] = <[_; 1]>::try_from(parsed_contexts(&[("Constructors", CONSTRUCTORS)])).unwrap();
    assert_eq!(
        by_name["Palindrome.nil"].0,
        "variable {α : Type*}\ninductive Palindrome : List α → Prop\n\
         /-- The empty list. -/\n  | nil : Palindrome []"
    );
    assert_eq!(
        by_name["ConGen.Rel.of"].0,
        "variable {M : Type*}\ninductive ConGen.Rel [Mul M] (r : M → M → Prop) : M → M → Prop\n\
         | of : ∀ x y, r x y → ConGen.Rel r x y"
    );
    // The constructor of a structure takes its fields: it is shown the whole structure.
    assert_eq!(by_name["Pair.intro"].0, by_name["Pair"].0);
    assert!(note(&by_name["Pair.intro"]).starts_with(
        "`Pair.intro` is the constructor of the structure `Pair`, the declaration shown. It \
         takes the fields in order"
    ));
    assert!(
        note(&by_name["Palindrome.nil"]).ends_with(
            "The type's explicit parameters are implicit arguments of `Palindrome.nil`."
        )
    );
}

/// Structures, a class and their members, as `Mathlib/Order/CompleteLattice/
/// MulticoequalizerDiagram.lean`, `Mathlib/Algebra/Polynomial/Basic.lean` and
/// `Mathlib/Algebra/Module/Torsion/Free.lean` declare them.
const MEMBERS: &str = r#"namespace Lattice
variable {T : Type u} (x₁ x₂ x₃ x₄ : T) [Lattice T]
/-- A bicartesian square. -/
structure BicartSq : Prop where
  max_eq : x₂ ⊔ x₃ = x₄
  /-- The infimum. -/
  min_eq : x₂ ⊓ x₃ = x₁
alias BicartSq.sup_eq := BicartSq.max_eq
end Lattice
structure Polynomial (R : Type*) [Semiring R] where ofFinsupp ::
  toFinsupp : AddMonoidAlgebra R ℕ
structure Wrapper (α : Type) extends Inhabited α where
  (a b : Nat)
class Module.IsTorsionFree (R M : Type*) [Semiring R] [AddCommMonoid M] [Module R M] : Prop where
  isSMulRegular ⦃r : R⦄ : IsRegular r → IsSMulRegular M r
alias IsRegular.isSMulRegular := Module.IsTorsionFree.isSMulRegular
class IsClosedImmersion {X Y : Scheme} (f : X ⟶ Y) : Prop extends SurjectiveOnStalks f where
  isClosedEmbedding (f) : IsClosedEmbedding f
structure Subgroup (G : Type) [Group G] where
  carrier : Set G
  inv_mem' {x} : x ∈ carrier → x⁻¹ ∈ carrier
"#;

#[test]
fn fields_show_the_header_of_their_type_with_a_note() {
    let [by_name] = <[_; 1]>::try_from(parsed_contexts(&[("Members", MEMBERS)])).unwrap();
    // A projection takes every variable of its structure, and the field reads in the
    // structure's namespace.
    assert_eq!(
        by_name["Lattice.BicartSq.max_eq"],
        shown(
            "namespace Lattice\nvariable {T : Type u} (x₁ x₂ x₃ x₄ : T) [Lattice T]\n\
             structure BicartSq : Prop where\n  max_eq : x₂ ⊔ x₃ = x₄",
            Some(
                "`Lattice.BicartSq.max_eq` is the projection to the field `max_eq` of the \
                 structure `Lattice.BicartSq`, whose header is shown with the field: it takes \
                 `self : Lattice.BicartSq …` and the field's own arguments and gives the field \
                 `max_eq` of `self`. The structure's explicit parameters are implicit \
                 arguments of `Lattice.BicartSq.max_eq`."
            )
        )
    );
    assert!(
        by_name["Lattice.BicartSq.min_eq"]
            .0
            .ends_with("where\n  /-- The infimum. -/\n  min_eq : x₂ ⊓ x₃ = x₁")
    );
    assert_eq!(
        by_name["Polynomial.toFinsupp"].0,
        "structure Polynomial (R : Type*) [Semiring R] where\n  toFinsupp : AddMonoidAlgebra R ℕ"
    );
    assert_eq!(
        by_name["Wrapper.b"].0,
        "structure Wrapper (α : Type) extends Inhabited α where\n  (a b : Nat)"
    );
    assert!(
        note(&by_name["Module.IsTorsionFree.isSMulRegular"]).contains(
            "it takes an instance `[self : Module.IsTorsionFree …]` and the field's own arguments"
        )
    );
    // A constructor written after the header is shown the structure and its fields.
    assert_eq!(by_name["Polynomial.ofFinsupp"].0, by_name["Polynomial"].0);
    // Its note names no parent, since `Polynomial` extends none.
    assert_eq!(
        note(&by_name["Polynomial.ofFinsupp"]),
        "`Polynomial.ofFinsupp` is the constructor of the structure `Polynomial`, the \
         declaration shown. It takes the fields in order, each in the brackets it is written \
         with, and gives a term of `Polynomial`. The structure's explicit parameters are \
         implicit arguments of `Polynomial.ofFinsupp`."
    );
    // The constructor and parent projection that Lean adds say what they take.
    assert!(note(&by_name["Wrapper.mk"]).starts_with(
        "`Wrapper.mk` is not written in the source: it is the constructor that Lean gives the \
         structure `Wrapper`, the declaration shown."
    ));
    assert!(note(&by_name["Wrapper.mk"]).contains(
        "A structure that `Wrapper` extends comes before the fields as one argument, named as \
         its projection `toParent`"
    ));
    assert!(note(&by_name["Wrapper.toInhabited"]).contains("to `Inhabited α`, which it extends"));
    // An alias of a field is shown the field, and its note says both steps.
    assert_eq!(
        by_name["Lattice.BicartSq.sup_eq"].0,
        by_name["Lattice.BicartSq.max_eq"].0
    );
    assert!(note(&by_name["Lattice.BicartSq.sup_eq"]).starts_with(
        "`Lattice.BicartSq.sup_eq` is another name for `Lattice.BicartSq.max_eq`, the \
         declaration shown. `Lattice.BicartSq.max_eq` is the projection to the field `max_eq`"
    ));
    assert_eq!(
        by_name["IsRegular.isSMulRegular"].0,
        "class Module.IsTorsionFree (R M : Type*) [Semiring R] [AddCommMonoid M] [Module R M] \
         : Prop where\n  isSMulRegular ⦃r : R⦄ : IsRegular r → IsSMulRegular M r"
    );
    // A field that names a parameter again without a type gives it those brackets; a name
    // that is no parameter is a binder of the field's own.
    assert!(note(&by_name["IsClosedImmersion.isClosedEmbedding"]).ends_with(
        "are implicit arguments of `IsClosedImmersion.isClosedEmbedding`, except those that the \
         field writes again without a type, `(f)`, which take the brackets written there."
    ));
    assert!(
        note(&by_name["Subgroup.inv_mem'"])
            .ends_with("are implicit arguments of `Subgroup.inv_mem'`.")
    );
    // `extends` after the type counts as well.
    assert!(note(&by_name["IsClosedImmersion.mk"]).contains("A structure that"));
    assert!(!note(&by_name["Subgroup.mk"]).contains("A structure that"));
}

/// What a project file shows for each named declaration when the references resolve
/// against context files, as the command-line tool resolves them: the statement, its note,
/// its heuristics and the file index of the declaration shown.
type Resolved = (String, Option<String>, Vec<&'static str>, usize);

fn resolved_with_context(source: &str, context: &[&str]) -> BTreeMap<String, Resolved> {
    let parsed = parse(source.as_bytes());
    let context_parsed: Vec<Parsed> = context.iter().map(|s| parse(s.as_bytes())).collect();
    let sources = [SourceFile {
        module: "Main",
        source: source.as_bytes(),
        parsed: &parsed,
    }];
    let context_sources: Vec<SourceFile> = context
        .iter()
        .zip(&context_parsed)
        .map(|(source, parsed)| SourceFile {
            module: "Dependency",
            source: source.as_bytes(),
            parsed,
        })
        .collect();
    let known: [&str; 0] = [];
    let references =
        Project::with_context(&sources, &context_sources, &known, false).detailed_references();
    let files = [File::new(source.as_bytes(), &parsed, Some(&references[0]))];
    let context_files: Vec<File> = context
        .iter()
        .zip(&context_parsed)
        .map(|(source, parsed)| File::new(source.as_bytes(), parsed, None))
        .collect();
    let [contexts] = <[_; 1]>::try_from(statement_contexts_with(&files, &context_files)).unwrap();
    contexts
        .into_iter()
        .filter_map(|(index, context)| {
            let name = files[0].declarations[index].name?;
            let heuristics = context
                .statement
                .heuristics
                .iter()
                .map(|h| h.name())
                .collect();
            Some((
                name.to_string(),
                (context.text(), context.note, heuristics, context.shown.0),
            ))
        })
        .collect()
}

/// A dependency's theorem, as `Init/Data/Fin/Lemmas.lean` declares it.
const DEPENDENCY: &str = r#"namespace Fin
theorem le_or_lt (a b : Fin n) : a ≤ b ∨ b < a := sorry
end Fin
"#;

/// Aliases of a dependency's theorem and of an inherited field, as in
/// `Mathlib/Data/Fin/Basic.lean` and `Mathlib/CategoryTheory/Monoidal/Cartesian/
/// FunctorCategory.lean`, and aliases whose target is declared nowhere.
const ALIAS_TARGETS: &str = r#"namespace CategoryTheory
class MonoidalCategoryStruct (C : Type u) [Category C] where
  tensorObj : C → C → C
class MonoidalCategory (C : Type u) [Category C] extends MonoidalCategoryStruct C where
  tensor_id : True
end CategoryTheory
namespace Fin
protected alias le_or_gt := Fin.le_or_lt
end Fin
namespace CategoryTheory.Functor
@[deprecated (since := "2026-03-07")] alias chosenProd := MonoidalCategory.tensorObj
alias missing := NotDeclared.anywhere
alias ⟨left, right⟩ := missing
end CategoryTheory.Functor
"#;

#[test]
fn aliases_resolve_into_context_files_and_parents_or_say_they_do_not() {
    let by_name = resolved_with_context(ALIAS_TARGETS, &[DEPENDENCY]);
    // The target is a declaration of the first context file, after the one project file.
    assert_eq!(
        by_name["Fin.le_or_gt"],
        (
            "namespace Fin\ntheorem le_or_lt (a b : Fin n) : a ≤ b ∨ b < a".to_string(),
            Some(
                "`Fin.le_or_gt` is another name for `Fin.le_or_lt`, the declaration shown.".into()
            ),
            vec![],
            1,
        )
    );
    // `MonoidalCategory.tensorObj` is the field that `MonoidalCategory` inherits.
    let (statement, note, heuristics, file) = &by_name["CategoryTheory.Functor.chosenProd"];
    assert_eq!(
        statement,
        "namespace CategoryTheory\nclass MonoidalCategoryStruct (C : Type u) [Category C] \
         where\n  tensorObj : C → C → C"
    );
    assert!(note.as_deref().unwrap().starts_with(
        "`CategoryTheory.Functor.chosenProd` is another name for \
         `CategoryTheory.MonoidalCategoryStruct.tensorObj`, the declaration shown."
    ));
    assert_eq!((heuristics.len(), *file), (0, 0));
    // An alias whose target is found nowhere keeps its command, and so does one that stands
    // for it; both are approximations.
    let (statement, note, heuristics, _) = &by_name["CategoryTheory.Functor.missing"];
    assert_eq!(
        (statement.as_str(), note, heuristics.as_slice()),
        (
            "namespace CategoryTheory.Functor\nalias missing := NotDeclared.anywhere",
            &None,
            ["unresolved-alias"].as_slice()
        )
    );
    let (statement, note, heuristics, _) = &by_name["CategoryTheory.Functor.right"];
    assert!(statement.ends_with("alias missing := NotDeclared.anywhere"));
    assert!(note.as_deref().unwrap().contains("the reverse implication"));
    assert_eq!(heuristics, &["unresolved-alias"]);
}

/// Notation tokens with letters, as `Mathlib/Topology/Algebra/Module/LinearMap/Defs.lean`,
/// `Mathlib/Topology/ContinuousMap/Defs.lean` and `Mathlib/CategoryTheory/Monoidal/Mon.lean`
/// declare them.
const TOKENS: &str = r#"notation:25 M " →L[" R "] " M₂ => ContinuousLinearMap (RingHom.id R) M M₂
notation "C(" α ", " β ")" => ContinuousMap α β
namespace MonObj
scoped notation "μ[" M "]" => MonObj.mul (X := M)
end MonObj
"#;

const USES: &str = r#"variable {𝕜 E F : Type*} {L : Filter (E × E)} {C : ℝ} {μ : Measure E}
theorem uses_tokens {f : E →L[𝕜] F} (g : C(E, F)) : f = f := sorry
theorem scoped_closed (f : E → F) : μ[f] = f := sorry
open MonObj in
theorem scoped_open (X : Type*) : μ[X] = μ[X] := sorry
"#;

#[test]
fn letters_of_notation_tokens_mention_nothing() {
    let contexts = parsed_contexts(&[("Tokens", TOKENS), ("Uses", USES)]);
    assert_eq!(
        contexts[1]["uses_tokens"].0,
        "variable {𝕜 E F : Type*}\ntheorem uses_tokens {f : E →L[𝕜] F} (g : C(E, F)) : f = f"
    );
    // A scoped token is in force only where its namespace is open.
    assert!(
        contexts[1]["scoped_closed"]
            .0
            .starts_with("variable {E F : Type*} {μ : Measure E}")
    );
    assert!(!contexts[1]["scoped_open"].0.contains("μ :"));
}

/// The statement and heuristics of each named declaration of one file, with context files
/// whose classes and notation tokens count.
fn with_context(source: &str, context: &[&str]) -> BTreeMap<String, (String, Vec<&'static str>)> {
    let parsed = parse(source.as_bytes());
    let context_parsed: Vec<Parsed> = context.iter().map(|s| parse(s.as_bytes())).collect();
    let files = [File::new(source.as_bytes(), &parsed, None)];
    let context_files: Vec<File> = context
        .iter()
        .zip(&context_parsed)
        .map(|(source, parsed)| File::new(source.as_bytes(), parsed, None))
        .collect();
    let [contexts] = <[_; 1]>::try_from(statement_contexts_with(&files, &context_files)).unwrap();
    contexts
        .into_iter()
        .filter_map(|(index, context)| {
            let name = files[0].declarations[index].name?;
            let heuristics = context
                .statement
                .heuristics
                .iter()
                .map(|h| h.name())
                .collect();
            Some((name.to_string(), (context.text(), heuristics)))
        })
        .collect()
}

/// Classes as `Mathlib/Data/FunLike/Basic.lean`, `Mathlib/Algebra/AddTorsor/Defs.lean`,
/// `Mathlib/LinearAlgebra/AffineSpace/Defs.lean` and
/// `Mathlib/MeasureTheory/MeasurableSpace/Defs.lean` declare them.
const CLASSES: &str = r#"class DFunLike (F : Sort*) (α : outParam (Sort*)) (β : outParam <| α → Sort*) where
  coe : F → ∀ a : α, β a
abbrev FunLike F α β := DFunLike F α fun _ : α => β
class AddTorsor (G : outParam Type*) (P : Type*) [AddGroup G] extends AddAction G P where
  vsub : P → P → G
notation "AffineSpace" => AddTorsor
class MeasurableSpace (α : Type*) where
  MeasurableSet' : Set α → Prop
class Fact (p : Prop) : Prop where
  out : p
"#;

const OUT_PARAMS: &str = r#"variable {F α β : Type*} [DFunLike F α fun _ => β]
variable {G P : Type*} [AddGroup G] [AddTorsor G P]
theorem coe_eq (f g : F) (h : f = g) : g = f := sorry
theorem vsub_self (p : P) : p = p := sorry
"#;

#[test]
fn an_instance_with_outputs_comes_with_them() {
    let contexts = with_context(OUT_PARAMS, &[CLASSES]);
    assert_eq!(
        contexts["coe_eq"],
        (
            "variable {F α β : Type*} [DFunLike F α fun _ => β]\n\
             theorem coe_eq (f g : F) (h : f = g) : g = f"
                .to_string(),
            vec!["out-param"]
        )
    );
    assert_eq!(
        contexts["vsub_self"].0,
        "variable {G P : Type*} [AddGroup G] [AddTorsor G P]\ntheorem vsub_self (p : P) : p = p"
    );
    // Without the class table, the outputs are not known.
    let alone = with_context(OUT_PARAMS, &[]);
    assert_eq!(
        alone["coe_eq"],
        (
            "variable {F : Type*}\ntheorem coe_eq (f g : F) (h : f = g) : g = f".to_string(),
            vec![]
        )
    );
}

const ABBREVIATED: &str = r#"variable {F α β : Type*} [FunLike F α β]
variable {V P : Type*} [AddCommGroup V] [AffineSpace V P]
theorem coe_eq (f g : F) (h : f = g) : g = f := sorry
theorem vsub_self (p : P) : p = p := sorry
"#;

#[test]
fn abbreviations_of_classes_have_their_outputs() {
    // `FunLike F α β` is `DFunLike F α fun _ => β`, and `AffineSpace` is notation for
    // `AddTorsor`.
    let contexts = with_context(ABBREVIATED, &[CLASSES]);
    assert_eq!(
        contexts["coe_eq"],
        (
            "variable {F α β : Type*} [FunLike F α β]\n\
             theorem coe_eq (f g : F) (h : f = g) : g = f"
                .to_string(),
            vec!["out-param"]
        )
    );
    assert_eq!(
        contexts["vsub_self"],
        (
            "variable {V P : Type*} [AddCommGroup V] [AffineSpace V P]\n\
             theorem vsub_self (p : P) : p = p"
                .to_string(),
            vec!["out-param"]
        )
    );
}

/// Two instances with the same input, as `Mathlib/Algebra/Group/Hom/Defs.lean` declares them.
const AMBIGUOUS: &str = r#"variable {M N G H F : Type*} [Mul M] [Mul N] [FunLike F M N] [FunLike F G H]
theorem map_mul' [Mul G] [Mul H] (f : F) (x y : G) : f (x * y) = f x * f y := sorry
"#;

#[test]
fn instances_with_the_same_inputs_bring_no_outputs() {
    // Elaboration takes `[FunLike F G H]` or `[FunLike F M N]` from `F`; which one is not
    // written, and `G` and `H` are used anyway.
    let contexts = with_context(AMBIGUOUS, &[CLASSES]);
    assert_eq!(
        contexts["map_mul'"],
        (
            "variable {G H F : Type*} [FunLike F G H]\n\
             theorem map_mul' [Mul G] [Mul H] (f : F) (x y : G) : f (x * y) = f x * f y"
                .to_string(),
            vec!["out-param"]
        )
    );
}

const CLASS_VARIABLES: &str = r#"variable {α : Type*} {m : MeasurableSpace α} {p : Prop} {hp : Fact p}
theorem measurable_id (f : α → α) : f = f := sorry
theorem fact_out : p := sorry
def double (n : Nat) : Nat := n + n
open Manifold
theorem smooth (f : α → α) : MDiffAt f := sorry
theorem typed (β : Type*) : β = β := sorry
"#;

/// Elaborated syntax as `Mathlib/Geometry/Manifold/Notation.lean` and
/// `Mathlib/Tactic/TypeStar.lean` declare it.
const ELABORATED: &str = r#"namespace Manifold
scoped elab:max "MDiffAt" f:term:arg : term => elabMDiffAt f
end Manifold
elab "Type*" : term => elabTypeStar
"#;

#[test]
fn heuristics_are_reported() {
    let contexts = with_context(CLASS_VARIABLES, &[CLASSES, ELABORATED]);
    // `m` is an instance in braces: whether Lean uses it depends on elaboration.
    assert_eq!(contexts["measurable_id"].1, vec!["class-variable"]);
    assert_eq!(contexts["fact_out"].1, vec!["class-variable"]);
    assert_eq!(contexts["double"].1, Vec::<&str>::new());
    // Scoped syntax that an elaborator expands can use what is not written; global syntax
    // such as `Type*` is not taken to.
    assert_eq!(
        contexts["smooth"].1,
        vec!["class-variable", "elaborator-construct"]
    );
    assert_eq!(contexts["typed"].1, Vec::<&str>::new());
}

const OWN_INSTANCES: &str = r#"variable {α : Type*} {m0 : MeasurableSpace α} (m1 : MeasurableSpace α)
variable {p : Prop} {hp : Fact p}
theorem measure_le (f : α → α) : f = f := sorry
theorem measure_own {m0 : MeasurableSpace α} (f : α → α) : f = f := sorry
theorem measure_anonymous {_ : MeasurableSpace α} (f : α → α) : f = f := sorry
theorem fact_out : p := sorry
"#;

#[test]
fn class_variables_serve_as_instances_unless_the_declaration_binds_its_own() {
    let contexts = with_context(OWN_INSTANCES, &[CLASSES]);
    // A variable in braces whose class is not a proposition is taken; one in parentheses,
    // or whose class is a proposition, is not.
    assert_eq!(
        contexts["measure_le"].0,
        "variable {α : Type*} {m0 : MeasurableSpace α}\ntheorem measure_le (f : α → α) : f = f"
    );
    assert_eq!(
        contexts["fact_out"].0,
        "variable {p : Prop}\ntheorem fact_out : p"
    );
    // Elaboration finds the declaration's own instance before the section's.
    assert_eq!(
        contexts["measure_own"].0,
        "variable {α : Type*}\ntheorem measure_own {m0 : MeasurableSpace α} (f : α → α) : f = f"
    );
    assert_eq!(
        contexts["measure_anonymous"].0,
        "variable {α : Type*}\ntheorem measure_anonymous {_ : MeasurableSpace α} (f : α → α) : f = f"
    );
}
