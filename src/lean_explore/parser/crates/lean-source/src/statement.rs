//! What each declaration states, with the scope it relies on.
//!
//! A language model that describes a declaration needs its whole statement. The
//! declaration's own source leaves part of it out: the section variables it uses and the
//! hypotheses that `include` adds are written elsewhere in the file. Shown only
//! `theorem foo : a * b = b * a`, a model has to guess what `a` and `b` are.
//!
//! For every declaration of a project [`statement_contexts`] writes a statement context: the
//! namespace and the opened namespaces, a `variable` line with exactly the section variables
//! the declaration uses, then the declaration up to its proof. A declaration that the source
//! does not state itself (an alias, or a constant an attribute such as `to_additive`
//! generates) gets the statement it comes from and a sentence saying how it differs. A field
//! is shown under the header of its structure or class and a constructor under that of its
//! inductive type, with the type's variables and a sentence saying which arguments Lean gives
//! it; a constructor of a structure is shown the whole structure, whose fields it takes. An
//! alias may stand for a declaration of a context file; one whose target is not found keeps
//! its own command, marked [`Heuristic::UnresolvedAlias`].
//!
//! Which variables a declaration uses is decided on the text, following Lean's rule: a
//! variable is used when the statement mentions it, when a used variable mentions it, when
//! `include` names it, or when it is an instance all of whose variables are used; `omit`
//! removes it. For a definition the body counts as part of the statement, and `include` and
//! `omit` change nothing. A name bound inside the statement (`∀ i`, `fun i ↦`, `∑ i ∈ s`) is
//! not a mention of the section variable of the same name within the region that binds it.
//!
//! Lean decides on the elaborated statement, which uses some variables the text does not
//! name: a variable whose type is a class is an instance in any brackets, and an
//! instance fills the `outParam` arguments of its class. Those are approximated with the
//! classes of the project and its context files, together with the `abbrev`s and notations
//! that stand for a class (`FunLike`, `AffineSpace`). An instance whose class has `outParam`s
//! is used once its other arguments are, and brings its outputs, unless another instance of
//! the class has the same other arguments. A variable in `{}` or `⦃⦄` whose class is not a
//! proposition is used once the variables of its type are, unless the declaration binds a
//! variable of the same type itself. Each statement lists the [`Heuristic`]s it relies on.
//!
//! The steps are public for tools that check them: [`scope`] replays the scope commands,
//! [`binders`] reads binder groups, [`names`] finds free names, [`classes`] reads the
//! classes, [`tokens`] the notation tokens, [`aliases`] reads alias commands and [`notes`]
//! writes the notes.

pub mod aliases;
pub mod binders;
pub mod classes;
pub mod names;
pub mod notes;
mod project;
pub mod scope;
mod select;
pub mod text;
mod text_tables;
pub mod tokens;

pub use binders::{Binder, render_binders};
pub use project::{statement_contexts, statement_contexts_with};
pub use scope::Scope;
pub use select::{resolve_statement, split_signature, statement_mentions, used_binders};

use crate::keywords::Modifier;
use crate::refs::References;
use crate::scan::{Command, DeclKind, Parsed, Span};
use std::sync::Arc;

/// A declaration as statement contexts read it: the fields of [`crate::Decl`] they use, and
/// the names its signature refers to, which give the target of an alias.
#[derive(Clone, Debug)]
pub struct Declaration<'a> {
    pub kind: DeclKind,
    pub name: Option<&'a str>,
    pub generated: bool,
    /// Whether the name comes from a naming rule that may differ from Lean's result.
    pub approximate: bool,
    /// Whether an approximate name rests on a guess that is often wrong.
    pub low_confidence: bool,
    /// Index of the enclosing or generating declaration in the same file.
    pub parent: Option<usize>,
    /// The attribute that generates the declaration, as written.
    pub origin: Option<&'a str>,
    pub private: bool,
    pub range: Span,
    pub selection: Span,
    pub signature: Span,
    pub doc: Option<Span>,
    /// Full names the signature refers to, as [`crate::refs::Project`] resolves them.
    pub references: Vec<&'a str>,
}

impl Declaration<'_> {
    /// Whether the source states the declaration with a command of its own: it is not
    /// generated, or it is an anonymous instance whose name a naming rule derived. The
    /// selection of an anonymous instance is its `instance` keyword.
    pub fn states_itself(&self, source: &[u8]) -> bool {
        !self.generated
            || (self.kind == DeclKind::Instance
                && self.parent.is_none()
                && self.origin.is_none()
                && slice(source, self.selection) == "instance")
    }
}

/// One file of a project: its source, its commands and its declarations, each at the
/// position its index gives.
#[derive(Clone, Debug)]
pub struct File<'a> {
    pub source: &'a [u8],
    pub commands: &'a [Command],
    /// The namespaces that [`Command::namespace`] indexes.
    pub namespaces: &'a [String],
    pub declarations: Vec<Declaration<'a>>,
}

impl<'a> File<'a> {
    /// A file as the scanner parsed it, with the references of its declarations if they were
    /// resolved.
    pub fn new(
        source: &'a [u8],
        parsed: &'a Parsed,
        references: Option<&[References<'a>]>,
    ) -> File<'a> {
        let declarations = parsed
            .decls
            .iter()
            .enumerate()
            .map(|(index, decl)| Declaration {
                kind: decl.kind,
                name: decl.name.as_deref(),
                generated: decl.generated,
                approximate: decl.approximate,
                low_confidence: decl.low_confidence,
                parent: decl.parent.map(|parent| parent as usize),
                origin: decl.origin.map(|span| slice(source, span)),
                private: decl.modifiers & Modifier::Private.bit() != 0,
                range: decl.range,
                selection: decl.selection,
                signature: decl.signature,
                doc: decl.doc,
                references: references
                    .and_then(|all| all.get(index))
                    .map(|found| found.names.clone())
                    .unwrap_or_default(),
            })
            .collect();
        File {
            source,
            commands: &parsed.commands,
            namespaces: &parsed.namespaces,
            declarations,
        }
    }
}

/// The text of a span, or nothing if it does not lie in the source or is not UTF-8.
pub(crate) fn slice(source: &[u8], span: Span) -> &str {
    source
        .get(span.start as usize..span.end as usize)
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .unwrap_or("")
}

/// A rule that decides part of a statement's variables by approximation, where Lean decides
/// on the elaborated statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Heuristic {
    /// A variable whose type is a class, written in other brackets than `[]`: Lean uses it
    /// as an instance where elaboration needs one.
    ClassVariable,
    /// An instance of a class with `outParam`s, about variables the statement uses: Lean
    /// fills the outputs from it.
    OutParam,
    /// A definition: Lean keeps the variables that its elaborated header and body use, and
    /// no instance rule applies to it.
    DefinitionBody,
    /// A notation of the file, read as its expansion.
    LocalNotation,
    /// Syntax that an elaborator expands, such as `MDiffAt`: what it uses is not written.
    ElaboratorConstruct,
    /// An alias whose target is not found among the declarations of the project and of its
    /// context files: the `alias` command is shown in place of the target's statement.
    UnresolvedAlias,
}

impl Heuristic {
    /// The name the heuristic is reported by.
    pub fn name(self) -> &'static str {
        match self {
            Heuristic::ClassVariable => "class-variable",
            Heuristic::OutParam => "out-param",
            Heuristic::DefinitionBody => "definition-body",
            Heuristic::LocalNotation => "local-notation",
            Heuristic::ElaboratorConstruct => "elaborator-construct",
            Heuristic::UnresolvedAlias => "unresolved-alias",
        }
    }
}

/// What one declaration states, with the parts of its scope that it uses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Statement {
    /// The namespace in force, empty at the root.
    pub namespace: String,
    /// The `open` commands in force, each with its whitespace collapsed.
    pub opens: Vec<String>,
    /// The section variables the declaration uses, each binder with only its used names.
    pub variables: Vec<Binder>,
    /// The section variables that `include` adds, in the order the file declares them.
    pub included: Vec<String>,
    /// The declaration up to its proof, with its doc comment; a definition keeps its body.
    pub source: String,
    /// The heuristics the choice of variables relies on, in order and without repeats.
    /// Empty when Lean's rule decides every variable on the text.
    pub heuristics: Vec<Heuristic>,
}

impl Statement {
    /// How the variables were chosen: `exact` when Lean's rule decides each on the text,
    /// `approximated` when a heuristic decides some.
    pub fn confidence(&self) -> &'static str {
        match self.heuristics.is_empty() {
            true => "exact",
            false => "approximated",
        }
    }

    /// The statement as shown: a `namespace` line, the `open` lines, a `variable` line with
    /// the used variables, and the source, each line present only if it has content.
    pub fn render(&self) -> String {
        let mut out = String::with_capacity(self.source.len() + 64);
        if !self.namespace.is_empty() {
            out.push_str("namespace ");
            out.push_str(&self.namespace);
            out.push('\n');
        }
        for open in &self.opens {
            out.push_str(open);
            out.push('\n');
        }
        if !self.variables.is_empty() {
            out.push_str("variable ");
            out.push_str(&render_binders(&self.variables));
            out.push('\n');
        }
        out.push_str(&self.source);
        out
    }
}

/// What one named declaration is shown as.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatementContext {
    /// The file and declaration index whose statement is shown: the declaration itself, the
    /// declaration an alias stands for, or the one a generated constant comes from. A file
    /// index past the project's files is that of a context file, in the order given.
    pub shown: (usize, usize),
    pub statement: Arc<Statement>,
    /// How the declaration differs from the statement shown, when it is not its own, and
    /// which arguments Lean gives a field or a constructor.
    pub note: Option<String>,
}

impl StatementContext {
    /// The statement as shown; see [`Statement::render`].
    pub fn text(&self) -> String {
        self.statement.render()
    }
}
