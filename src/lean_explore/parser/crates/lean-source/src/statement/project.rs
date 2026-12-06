//! The statement contexts of every declaration of a project.

use super::aliases::{alias_target, pair_direction};
use super::classes::Classes;
use super::notes::{alias_note, generated_note};
use super::scope::{Scope, scope_for, scopes_at_declarations};
use super::select::resolve_statement;
use super::tokens::{Tokens, assign};
use super::{Declaration, File, Statement, StatementContext, slice};
use crate::scan::{DeclKind, Span};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A declaration that can be shown, with where it stands: one the source states itself, or
/// a generated constant, which stands with its parent's statement and a note. An anonymous
/// instance whose name was derived states itself.
#[derive(Clone, Debug)]
struct Entry {
    file: usize,
    /// The declaration's own index.
    declaration: usize,
    /// The index of the declaration whose statement is shown.
    shown: usize,
    /// For a generated constant: how it differs from the statement shown.
    note: Option<String>,
}

impl Entry {
    fn written(file: usize, declaration: usize) -> Entry {
        Entry {
            file,
            declaration,
            shown: declaration,
            note: None,
        }
    }
}

/// The statements of a project's written declarations and the names they can be found by.
struct Project<'f, 'a> {
    files: &'f [File<'a>],
    /// Per file and declaration index, the statement of each declaration the source states.
    written: Vec<Vec<Option<Arc<Statement>>>>,
    /// Per file, its named declarations, the first of each name.
    named: Vec<HashMap<&'a str, Entry>>,
    /// The first declaration of each name that is not private, over all files in order.
    public: HashMap<&'a str, (usize, &'a str)>,
}

/// The name of a declaration, written as a missing name is.
fn shown_name(name: Option<&str>) -> &str {
    name.unwrap_or("None")
}

/// The statement of a constructor of an inductive type: the type's header, with the
/// variables the type uses, then the constructor. Lean gives every constructor the type's
/// parameters, and the type's variables are those of all its constructors.
fn constructor_statement(
    file: &File<'_>,
    parent: usize,
    own: Statement,
    inductive: &Statement,
) -> Statement {
    let header = slice(file.source, file.declarations[parent].signature);
    Statement {
        variables: inductive.variables.clone(),
        included: inductive.included.clone(),
        source: format!("{header}\n{}", own.source),
        heuristics: inductive.heuristics.clone(),
        ..own
    }
}

/// The statements of the declarations that a file states itself, by index.
fn written_statements(
    file: &File<'_>,
    index: usize,
    tokens: &Tokens,
    classes: &Arc<Classes>,
) -> Vec<Option<Arc<Statement>>> {
    let mut statements = own_statements(file, index, tokens, classes);
    for (position, declaration) in file.declarations.iter().enumerate() {
        let Some(parent) = declaration
            .parent
            .filter(|_| declaration.kind == DeclKind::Constructor)
        else {
            continue;
        };
        let is_inductive = matches!(
            file.declarations[parent].kind,
            DeclKind::Inductive | DeclKind::Coinductive | DeclKind::ClassInductive
        );
        let Some(Some(inductive)) = statements.get(parent).filter(|_| is_inductive).cloned() else {
            continue;
        };
        if let Some(own) = statements[position].take() {
            let own = Arc::unwrap_or_clone(own);
            statements[position] = Some(Arc::new(constructor_statement(
                file, parent, own, &inductive,
            )));
        }
    }
    statements
}

/// The statement of each declaration as its own source and scope give it.
fn own_statements(
    file: &File<'_>,
    index: usize,
    tokens: &Tokens,
    classes: &Arc<Classes>,
) -> Vec<Option<Arc<Statement>>> {
    let mut scopes = scopes_at_declarations(file.source, file.commands, file.namespaces);
    assign(tokens, classes, index, &mut scopes);
    let empty = Scope::default();
    file.declarations
        .iter()
        .map(|declaration| {
            if !declaration.states_itself(file.source) {
                return None;
            }
            let scope = scope_for(&scopes, declaration.range.start).unwrap_or(&empty);
            let is_proved = matches!(declaration.kind, DeclKind::Theorem | DeclKind::Lemma);
            let (range, signature) = (declaration.range, declaration.signature);
            // A field's range is its name, which its signature runs past: it has no body.
            let body = if range.start <= signature.end && signature.end <= range.end {
                slice(file.source, Span::new(signature.end, range.end))
            } else {
                ""
            };
            let statement = resolve_statement(
                scope,
                is_proved,
                slice(file.source, range),
                slice(file.source, signature),
                body,
                declaration.doc.map(|doc| slice(file.source, doc)),
            );
            Some(Arc::new(statement))
        })
        .collect()
}

/// A file's named declarations, the first of each name. A generated constant stands with
/// the statement of the declaration it is generated from and a note saying how it differs.
fn named_entries<'a>(
    index: usize,
    file: &File<'a>,
    written: &[Option<Arc<Statement>>],
) -> HashMap<&'a str, Entry> {
    let mut named = HashMap::new();
    for (position, declaration) in file.declarations.iter().enumerate() {
        let Some(name) = declaration.name else {
            continue;
        };
        if declaration.states_itself(file.source) {
            named
                .entry(name)
                .or_insert_with(|| Entry::written(index, position));
            continue;
        }
        let Some(parent) = written_parent(declaration, written) else {
            continue;
        };
        named.entry(name).or_insert_with(|| {
            let parent_name = file.declarations[parent].name;
            Entry {
                file: index,
                declaration: position,
                shown: parent,
                note: Some(generated_note(name, declaration.origin, parent_name)),
            }
        });
    }
    named
}

/// The index of the written declaration a generated constant comes from.
fn written_parent(
    declaration: &Declaration<'_>,
    written: &[Option<Arc<Statement>>],
) -> Option<usize> {
    declaration
        .parent
        .filter(|&parent| written.get(parent).is_some_and(Option::is_some))
}

impl<'f, 'a> Project<'f, 'a> {
    fn new(files: &'f [File<'a>], context: &[File<'_>]) -> Self {
        let tokens = Tokens::new(files, context);
        let classes = Arc::new(Classes::new(files, context));
        let written: Vec<_> = files
            .par_iter()
            .enumerate()
            .map(|(index, file)| written_statements(file, index, &tokens, &classes))
            .collect();
        let named: Vec<_> = files
            .iter()
            .zip(&written)
            .enumerate()
            .map(|(index, (file, written))| named_entries(index, file, written))
            .collect();
        let mut public = HashMap::new();
        for (index, entries) in named.iter().enumerate() {
            for (&name, entry) in entries {
                // A private declaration cannot be an alias target in another file.
                if !files[entry.file].declarations[entry.declaration].private {
                    public.entry(name).or_insert((index, name));
                }
            }
        }
        Project {
            files,
            written,
            named,
            public,
        }
    }

    fn declaration(&self, entry: &Entry) -> &Declaration<'a> {
        &self.files[entry.file].declarations[entry.declaration]
    }

    fn statement(&self, entry: &Entry) -> &Arc<Statement> {
        self.written[entry.file][entry.shown]
            .as_ref()
            .expect("an entry shows a written declaration")
    }

    /// The declaration that a name resolved in `file` refers to.
    fn lookup(&self, file: usize, name: &str) -> Option<&Entry> {
        self.named[file].get(name).or_else(|| {
            let (owner, name) = self.public.get(name)?;
            self.named[*owner].get(name)
        })
    }

    /// The declaration that the right-hand side of an alias names.
    ///
    /// The scanner's references include every name the command mentions: for
    /// `alias a := S.mk.injEq` also `S.mk`. Only a reference that is the whole right-hand
    /// side is the target. A name that an attribute derives, such as the `add_zero` that a
    /// bare `@[to_additive]` makes of `mul_one`, is not resolved by the references; such a
    /// target is looked for in the alias's namespaces, innermost first, or at the root when
    /// it is written with `_root_`.
    fn resolve(&self, entry: &Entry) -> Option<&Entry> {
        let declaration = self.declaration(entry);
        let source = self.files[entry.file].source;
        let (target, rooted) = alias_target(slice(source, declaration.range))?;
        for reference in &declaration.references {
            let whole = *reference == target
                || (!rooted
                    && reference.len() > target.len()
                    && reference.ends_with(target.as_str())
                    && reference.as_bytes()[reference.len() - target.len() - 1] == b'.');
            if let Some(found) = whole.then(|| self.lookup(entry.file, reference)).flatten() {
                return Some(found);
            }
        }
        let namespace = &self.statement(entry).namespace;
        let parts: Vec<&str> = if namespace.is_empty() || rooted {
            Vec::new()
        } else {
            namespace.split('.').collect()
        };
        for depth in (0..=parts.len()).rev() {
            let mut name = parts[..depth].join(".");
            if depth > 0 {
                name.push('.');
            }
            name.push_str(&target);
            if let Some(found) = self.lookup(entry.file, &name)
                && found.note.is_some()
            {
                return Some(found);
            }
        }
        None
    }

    /// The declaration an alias stands for, following alias chains, and the direction that
    /// a paired alias anywhere on the chain selects. Each step is resolved in the file of the
    /// alias it starts from, so a private declaration is found only from its own file.
    fn alias_target<'e>(&'e self, start: &'e Entry) -> (Option<&'e Entry>, Option<bool>) {
        let mut target = None;
        let mut reverse = None;
        let mut current = start;
        let mut seen = HashSet::from([(start.file, start.declaration)]);
        while self.declaration(current).kind == DeclKind::Alias && current.note.is_none() {
            let Some(found) = self.resolve(current) else {
                break;
            };
            if !seen.insert((found.file, found.declaration)) {
                break;
            }
            if reverse.is_none() {
                let declaration = self.declaration(current);
                let source = self.files[current.file].source;
                let text = slice(source, declaration.range);
                let offset = match declaration
                    .selection
                    .start
                    .checked_sub(declaration.range.start)
                {
                    Some(offset) => offset as usize,
                    None => text.len().saturating_sub(
                        (declaration.range.start - declaration.selection.start) as usize,
                    ),
                };
                reverse = pair_direction(text, offset);
            }
            target = Some(found);
            current = found;
        }
        (target, reverse)
    }

    fn context(&self, entry: &Entry, note: Option<String>) -> StatementContext {
        StatementContext {
            shown: (entry.file, entry.shown),
            statement: Arc::clone(self.statement(entry)),
            note,
        }
    }

    /// The statement context of the named declaration at `position` of file `file`.
    fn context_of(&self, file: usize, position: usize) -> Option<StatementContext> {
        let declaration = &self.files[file].declarations[position];
        let name = declaration.name?;
        if !declaration.states_itself(self.files[file].source) {
            let parent = written_parent(declaration, &self.written[file])?;
            let parent_name = self.files[file].declarations[parent].name;
            let note = generated_note(name, declaration.origin, parent_name);
            // `@[to_dual b] alias a := t`: the parent is an alias, and what it states is the
            // statement of `t`.
            let parent = Entry::written(file, parent);
            return Some(match self.alias_target(&parent) {
                (None, _) => self.context(&parent, Some(note)),
                (Some(stated), _) => {
                    let stated_name = shown_name(self.declaration(stated).name);
                    let note = format!(
                        "{note} `{}` is another name for `{stated_name}`, the declaration shown.",
                        shown_name(parent_name),
                    );
                    self.context(stated, Some(note))
                }
            });
        }
        let own = Entry::written(file, position);
        Some(match self.alias_target(&own) {
            (None, _) => self.context(&own, None),
            (Some(target), reverse) => {
                let target_name = shown_name(self.declaration(target).name);
                let mut note = alias_note(name, target_name, reverse);
                if let Some(generated) = &target.note {
                    // The target is itself generated: say both steps.
                    note.push(' ');
                    note.push_str(generated);
                }
                self.context(target, Some(note))
            }
        })
    }
}

/// The statement context of every named declaration of a project.
///
/// Returns, for each file, the context of each named declaration with its index, in file
/// order. Contexts are kept by position and not by name, so that two declarations with one
/// name each keep their own. A generated constant whose parent is missing has none. An alias
/// is resolved through the references of its declaration, to a declaration of any file of
/// the project that is not private, or a private one of its own file.
pub fn statement_contexts(files: &[File<'_>]) -> Vec<Vec<(usize, StatementContext)>> {
    statement_contexts_with(files, &[])
}

/// The statement context of every named declaration of a project, as
/// [`statement_contexts`] writes them, with the context files the project imports: their
/// classes and notation tokens count, their declarations get no context.
pub fn statement_contexts_with(
    files: &[File<'_>],
    context: &[File<'_>],
) -> Vec<Vec<(usize, StatementContext)>> {
    let project = Project::new(files, context);
    (0..files.len())
        .into_par_iter()
        .map(|file| {
            (0..files[file].declarations.len())
                .filter_map(|position| {
                    project
                        .context_of(file, position)
                        .map(|context| (position, context))
                })
                .collect()
        })
        .collect()
}
