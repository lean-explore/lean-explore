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
//! generates) gets the statement it comes from and a sentence saying how it differs.
//!
//! Which variables a declaration uses is decided on the text, following Lean's rule: a
//! variable is used when the statement mentions it, when a used variable mentions it, when
//! `include` names it, or when it is an instance all of whose variables are used; `omit`
//! removes it. For a definition the body counts as part of the statement. Assumptions that
//! Lean adds only after resolving instances cannot be seen without elaborating and are left
//! out. A name bound inside the statement (`∀ i`, `fun i ↦`, `∑ i ∈ s`) is not a mention of
//! the section variable of the same name within the region that binds it.
//!
//! The steps are public for tools that check them: [`scope`] replays the scope commands,
//! [`binders`] reads binder groups, [`names`] finds free names, [`aliases`] reads alias
//! commands and [`notes`] writes the notes.

pub mod aliases;
pub mod binders;
pub mod names;
pub mod notes;
mod project;
pub mod scope;
mod select;
pub mod text;
mod text_tables;

pub use binders::{Binder, render_binders};
pub use project::statement_contexts;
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
}

impl Statement {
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
    /// declaration an alias stands for, or the one a generated constant comes from.
    pub shown: (usize, usize),
    pub statement: Arc<Statement>,
    /// How the declaration differs from the statement shown, when it is not its own.
    pub note: Option<String>,
}

impl StatementContext {
    /// The statement as shown; see [`Statement::render`].
    pub fn text(&self) -> String {
        self.statement.render()
    }
}
