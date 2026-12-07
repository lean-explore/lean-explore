//! The statement contexts of every declaration of a project.

use super::aliases::{alias_target, pair_direction};
use super::binders::{Binder, binder_groups, split_binder, top_level_colon};
use super::classes::Classes;
use super::notes::{Owner, alias_note, constructor_note, field_note, generated_note, parent_note};
use super::scope::{Scope, opened_namespaces, scope_for, scopes_at_declarations};
use super::select::{resolve_statement, split_extends, split_signature};
use super::text::{code_text, is_word};
use super::tokens::{Tokens, assign};
use super::{Declaration, File, Heuristic, Statement, StatementContext, slice};
use crate::scan::{DeclKind, Span};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

/// A declaration that can be shown, with where it stands: one the source states itself, or
/// a generated constant, which stands with its parent's statement and a note. An anonymous
/// instance whose name was derived states itself.
#[derive(Clone, Debug)]
struct Entry {
    /// The file's index: a file of the project, or past them a context file.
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

/// The statements of a project's written declarations and the names they can be found by,
/// with the declarations of its context files that an alias may stand for.
struct Project<'f, 'a> {
    files: &'f [File<'a>],
    context: &'f [File<'a>],
    tokens: Tokens,
    classes: Arc<Classes>,
    /// Per file and declaration index, the statement of each declaration the source states.
    written: Vec<Vec<Option<Arc<Statement>>>>,
    /// The same for each context file, read when an alias first stands for one of its
    /// declarations.
    context_written: Vec<OnceLock<Vec<Option<Arc<Statement>>>>>,
    /// Per file, its named declarations, the first of each name.
    named: Vec<HashMap<&'a str, Entry>>,
    /// The first declaration of each name that is not private, over all files in order.
    public: HashMap<&'a str, (usize, &'a str)>,
    /// The declarations of the context files that state themselves and are not private, the
    /// first of each name.
    context_public: HashMap<&'a str, Entry>,
}

/// The name of a declaration, written as a missing name is.
fn shown_name(name: Option<&str>) -> &str {
    name.unwrap_or("None")
}

/// The kind of type that has the fields or constructors whose parent is of kind `kind`.
fn owner(kind: DeclKind) -> Option<Owner> {
    match kind {
        DeclKind::Structure => Some(Owner::Structure),
        DeclKind::Class => Some(Owner::Class),
        DeclKind::Inductive | DeclKind::Coinductive | DeclKind::ClassInductive => {
            Some(Owner::Inductive)
        }
        _ => None,
    }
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

/// The start of the line that offset `at` is on when only spaces precede it there, so that
/// a member is shown with its indentation; otherwise `at`.
fn line_start(source: &[u8], at: u32) -> u32 {
    let Some(before) = source.get(..at as usize) else {
        return at;
    };
    let start = before
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |p| p + 1);
    match before[start..].iter().all(|&b| b == b' ' || b == b'\t') {
        true => start as u32,
        false => at,
    }
}

/// The statement of a field of a structure or class: the type's header, with the variables
/// the type uses, then the field as written. Lean gives every projection the type's
/// parameters, and the type's variables are those of all its fields.
fn field_statement(
    file: &File<'_>,
    parent: usize,
    field: &Declaration<'_>,
    structure: &Statement,
) -> Statement {
    let signature = file.declarations[parent].signature;
    let header = slice(file.source, signature);
    let start = field.signature.start.max(signature.end);
    let between = slice(file.source, Span::new(signature.end, start));
    let keyword = between
        .trim_start()
        .strip_prefix("where")
        .is_some_and(|rest| rest.chars().next().is_none_or(|c| !is_word(c)));
    let text = slice(
        file.source,
        Span::new(line_start(file.source, start), field.signature.end),
    );
    let keyword = if keyword { " where" } else { "" };
    Statement {
        source: format!("{header}{keyword}\n{text}"),
        ..structure.clone()
    }
}

/// The statements of the declarations that a file states itself, by index. A field is shown
/// under its type's header, a constructor of an inductive type under the type's header, and
/// a written constructor of a structure with the whole structure, whose fields it takes.
fn written_statements(
    file: &File<'_>,
    index: usize,
    tokens: &Tokens,
    classes: &Arc<Classes>,
) -> Vec<Option<Arc<Statement>>> {
    let mut statements = own_statements(file, index, tokens, classes);
    for (position, declaration) in file.declarations.iter().enumerate() {
        let Some(parent) = declaration.parent else {
            continue;
        };
        let Some(kind) = file.declarations.get(parent).and_then(|p| owner(p.kind)) else {
            continue;
        };
        let Some(Some(outer)) = statements.get(parent).cloned() else {
            continue;
        };
        let Some(own) = statements[position].take() else {
            continue;
        };
        statements[position] = Some(match (declaration.kind, kind) {
            (DeclKind::Constructor, Owner::Inductive) => Arc::new(constructor_statement(
                file,
                parent,
                Arc::unwrap_or_clone(own),
                &outer,
            )),
            (DeclKind::Constructor, _) => outer,
            (DeclKind::Field, Owner::Structure | Owner::Class) => {
                Arc::new(field_statement(file, parent, declaration, &outer))
            }
            _ => own,
        });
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

/// Whether the header of a structure or class extends another. The `extends` clause may come
/// before or after the type.
fn extends(file: &File<'_>, structure: &Declaration<'_>) -> bool {
    code_text(slice(file.source, structure.signature))
        .split_whitespace()
        .any(|word| word == "extends")
}

/// The binders of a field that name parameters of its structure again without a type, as
/// written: Lean gives the projection those parameters in these brackets, so `(f)` makes
/// `f` explicit. The parameters are those of the header and the structure's `variables`.
fn binder_updates(
    file: &File<'_>,
    field: &Declaration<'_>,
    structure: &Declaration<'_>,
    variables: &[Binder],
) -> Vec<String> {
    let header = code_text(slice(file.source, structure.signature));
    let (header, _) = split_extends(split_signature(&header).0);
    let mut parameters: HashSet<&str> = variables
        .iter()
        .flat_map(|binder| binder.names.iter().map(String::as_str))
        .collect();
    for (bracket, inner) in binder_groups(header) {
        match split_binder(inner) {
            (names, _) if !names.is_empty() => parameters.extend(names),
            _ if bracket != '[' => parameters.extend(inner.split_whitespace()),
            _ => {}
        }
    }
    if field.selection.end >= field.signature.end {
        return Vec::new();
    }
    let own = code_text(slice(
        file.source,
        Span::new(field.selection.end, field.signature.end),
    ));
    binder_groups(split_signature(&own).0)
        .into_iter()
        .filter(|(_, inner)| {
            top_level_colon(inner).is_none()
                && inner.split_whitespace().next().is_some()
                && inner
                    .split_whitespace()
                    .all(|name| parameters.contains(name))
        })
        .map(|(bracket, inner)| {
            let closing = match bracket {
                '{' => '}',
                '[' => ']',
                '⦃' => '⦄',
                _ => ')',
            };
            let names: Vec<&str> = inner.split_whitespace().collect();
            format!("{bracket}{}{closing}", names.join(" "))
        })
        .collect()
}

/// The note of a generated constant: what the attribute that generates it does or, for the
/// constructor and the parent projections that Lean adds to a structure, which arguments
/// they take.
fn derived_note(file: &File<'_>, declaration: &Declaration<'_>, parent: usize) -> String {
    let name = shown_name(declaration.name);
    let owner_declaration = &file.declarations[parent];
    let kind = owner(owner_declaration.kind);
    match (declaration.kind, kind, owner_declaration.name) {
        (DeclKind::Constructor, Some(kind), Some(owner_name)) if declaration.origin.is_none() => {
            constructor_note(
                name,
                owner_name,
                kind,
                true,
                extends(file, owner_declaration),
            )
        }
        (DeclKind::ParentProjection, Some(kind), Some(owner_name)) => {
            // A named parent, `toP : P`, has the projection's name as its selection.
            let written = slice(file.source, declaration.signature).trim();
            let parent = (!name.ends_with(&format!(".{written}"))).then_some(written);
            parent_note(name, owner_name, parent, kind)
        }
        _ => generated_note(name, declaration.origin, owner_declaration.name),
    }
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
        named.entry(name).or_insert_with(|| Entry {
            file: index,
            declaration: position,
            shown: parent,
            note: Some(derived_note(file, declaration, parent)),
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

/// The full names that `target`, written in namespace `namespace` with the `open` commands
/// `opens` in force, may stand for: in the namespace and each enclosing one, innermost
/// first, then in each opened namespace. A name written with `_root_` stands for itself.
fn candidates(namespace: &str, opens: &[String], target: &str, rooted: bool) -> Vec<String> {
    if rooted {
        return vec![target.to_string()];
    }
    let parts: Vec<&str> = match namespace.is_empty() {
        true => Vec::new(),
        false => namespace.split('.').collect(),
    };
    let within = |depth: usize, name: &str| match depth {
        0 => name.to_string(),
        _ => format!("{}.{name}", parts[..depth].join(".")),
    };
    let mut names: Vec<String> = (0..=parts.len())
        .rev()
        .map(|depth| within(depth, target))
        .collect();
    for opened in opened_namespaces(opens) {
        for depth in (0..=parts.len()).rev() {
            let name = within(depth, &format!("{opened}.{target}"));
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// The name of the structure that a parent projection's selection writes, as `P` in
/// `extends P α`, without `@` or universe levels.
fn parent_head(written: &str) -> Option<&str> {
    let head = written.split_whitespace().next()?.trim_start_matches('@');
    let head = head.split(".{").next().unwrap_or(head);
    let head = head
        .split(['(', ')', '[', ']', '{', '}'])
        .next()
        .unwrap_or(head);
    (!head.is_empty()).then_some(head)
}

fn is_structure(kind: DeclKind) -> bool {
    matches!(kind, DeclKind::Structure | DeclKind::Class)
}

impl<'f, 'a> Project<'f, 'a> {
    fn new(files: &'f [File<'a>], context: &'f [File<'a>]) -> Self {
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
        let mut context_public = HashMap::new();
        for (index, file) in context.iter().enumerate() {
            for (position, declaration) in file.declarations.iter().enumerate() {
                if let Some(name) = declaration.name
                    && !declaration.private
                    && !declaration.approximate
                    && declaration.states_itself(file.source)
                {
                    context_public
                        .entry(name)
                        .or_insert_with(|| Entry::written(files.len() + index, position));
                }
            }
        }
        Project {
            files,
            context,
            tokens,
            classes,
            written,
            context_written: context.iter().map(|_| OnceLock::new()).collect(),
            named,
            public,
            context_public,
        }
    }

    /// The file of index `index`: a file of the project, or past them a context file.
    fn file(&self, index: usize) -> &File<'a> {
        match index.checked_sub(self.files.len()) {
            None => &self.files[index],
            Some(index) => &self.context[index],
        }
    }

    /// The statements of the file of index `index`.
    fn written_of(&self, index: usize) -> &[Option<Arc<Statement>>] {
        match index.checked_sub(self.files.len()) {
            None => &self.written[index],
            Some(position) => self.context_written[position].get_or_init(|| {
                written_statements(&self.context[position], index, &self.tokens, &self.classes)
            }),
        }
    }

    fn declaration(&self, entry: &Entry) -> &Declaration<'a> {
        &self.file(entry.file).declarations[entry.declaration]
    }

    fn statement(&self, entry: &Entry) -> &Arc<Statement> {
        self.written_of(entry.file)[entry.shown]
            .as_ref()
            .expect("an entry shows a written declaration")
    }

    /// The declaration that a name resolved in `file` refers to: one of the file, one of the
    /// project that is not private, or one of a context file.
    fn lookup(&self, file: usize, name: &str) -> Option<&Entry> {
        self.named
            .get(file)
            .and_then(|named| named.get(name))
            .or_else(|| {
                let (owner, name) = self.public.get(name)?;
                self.named[*owner].get(name)
            })
            .or_else(|| self.context_public.get(name))
    }

    /// The declaration that the right-hand side of an alias names.
    ///
    /// The scanner's references include every name the command mentions: for
    /// `alias a := S.mk.injEq` also `S.mk`. Only a reference that is the whole right-hand
    /// side is the target. A name that an attribute derives, such as the `add_zero` that a
    /// bare `@[to_additive]` makes of `mul_one`, is not resolved by the references, and a
    /// context file has none; such a target is looked for in the alias's namespaces,
    /// innermost first, and in the namespaces it opens, or at the root when it is written
    /// with `_root_`. Last, `S.f` may name the field `f` of a structure that `S` extends.
    fn resolve(&self, entry: &Entry) -> Option<&Entry> {
        let declaration = self.declaration(entry);
        let source = self.file(entry.file).source;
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
        let statement = self.statement(entry);
        let names = candidates(&statement.namespace, &statement.opens, &target, rooted);
        let generated = names.iter().find_map(|name| {
            self.lookup(entry.file, name)
                .filter(|found| found.note.is_some())
        });
        generated
            .or_else(|| {
                names
                    .iter()
                    .find_map(|name| self.context_public.get(name.as_str()))
            })
            .or_else(|| self.inherited_field(entry.file, &names))
    }

    /// The field that `S.f`, among `names`, stands for when the structure `S` does not
    /// declare `f` but extends one that does, directly or through its own parents.
    fn inherited_field(&self, file: usize, names: &[String]) -> Option<&Entry> {
        let mut pending: Vec<&Entry> = Vec::new();
        let mut field = "";
        for name in names {
            let Some((structure, last)) = name.rsplit_once('.') else {
                continue;
            };
            if let Some(found) = self.lookup(file, structure)
                && is_structure(self.declaration(found).kind)
            {
                pending.push(found);
                field = last;
                break;
            }
        }
        let mut seen = HashSet::new();
        while let Some(structure) = pending.pop() {
            if !seen.insert((structure.file, structure.declaration)) {
                continue;
            }
            let owner = self.file(structure.file);
            let Some(full) = self.declaration(structure).name else {
                continue;
            };
            let namespace = full.rsplit_once('.').map_or("", |(prefix, _)| prefix);
            let opens = &self.statement(structure).opens;
            let parents = owner.declarations.iter().filter(|declaration| {
                declaration.parent == Some(structure.declaration)
                    && declaration.kind == DeclKind::ParentProjection
            });
            for projection in parents {
                let Some(head) = parent_head(slice(owner.source, projection.signature)) else {
                    continue;
                };
                let parent = candidates(namespace, opens, head, false)
                    .into_iter()
                    .find_map(|name| {
                        self.lookup(structure.file, &name)
                            .filter(|found| is_structure(self.declaration(found).kind))
                    });
                let Some(parent) = parent else {
                    continue;
                };
                let parent_name = shown_name(self.declaration(parent).name);
                let declared = self
                    .lookup(parent.file, &format!("{parent_name}.{field}"))
                    .filter(|found| self.declaration(found).kind == DeclKind::Field);
                if declared.is_some() {
                    return declared;
                }
                pending.push(parent);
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
                let source = self.file(current.file).source;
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

    /// For a field or constructor that the source writes, the note saying which arguments
    /// Lean gives it.
    fn member_note(&self, entry: &Entry) -> Option<String> {
        let file = self.file(entry.file);
        let declaration = &file.declarations[entry.declaration];
        let name = declaration.name?;
        let parent = file.declarations.get(declaration.parent?)?;
        let kind = owner(parent.kind)?;
        let owner_name = parent.name?;
        match declaration.kind {
            DeclKind::Field if kind != Owner::Inductive => {
                let variables = &self.statement(entry).variables;
                let updates = binder_updates(file, declaration, parent, variables);
                Some(field_note(name, owner_name, kind, &updates))
            }
            DeclKind::Constructor => Some(constructor_note(
                name,
                owner_name,
                kind,
                false,
                extends(file, parent),
            )),
            _ => None,
        }
    }

    fn context(&self, entry: &Entry, note: Option<String>) -> StatementContext {
        StatementContext {
            shown: (entry.file, entry.shown),
            statement: Arc::clone(self.statement(entry)),
            note,
        }
    }

    /// The context of an alias whose target is not found: its own command, marked as an
    /// approximation.
    fn unresolved(&self, entry: &Entry, note: Option<String>) -> StatementContext {
        let mut statement = Statement::clone(self.statement(entry));
        statement.heuristics.push(Heuristic::UnresolvedAlias);
        statement.heuristics.sort();
        statement.heuristics.dedup();
        StatementContext {
            shown: (entry.file, entry.shown),
            statement: Arc::new(statement),
            note,
        }
    }

    /// Whether an entry is an alias whose target is not found.
    fn is_unresolved(&self, entry: &Entry) -> bool {
        entry.note.is_none() && self.declaration(entry).kind == DeclKind::Alias
    }

    /// The statement context of the named declaration at `position` of file `file`.
    fn context_of(&self, file: usize, position: usize) -> Option<StatementContext> {
        let declaration = &self.files[file].declarations[position];
        let name = declaration.name?;
        if !declaration.states_itself(self.files[file].source) {
            let parent = written_parent(declaration, &self.written[file])?;
            let parent_name = self.files[file].declarations[parent].name;
            let mut note = derived_note(&self.files[file], declaration, parent);
            let parent = Entry::written(file, parent);
            if let Some(member) = self.member_note(&parent) {
                note.push(' ');
                note.push_str(&member);
            }
            // `@[to_dual b] alias a := t`: the parent is an alias, and what it states is the
            // statement of `t`.
            return Some(match self.alias_target(&parent) {
                (None, _) if self.is_unresolved(&parent) => self.unresolved(&parent, Some(note)),
                (None, _) => self.context(&parent, Some(note)),
                (Some(stated), _) => {
                    let stated_name = shown_name(self.declaration(stated).name);
                    let note = format!(
                        "{note} `{}` is another name for `{stated_name}`, the declaration shown.",
                        shown_name(parent_name),
                    );
                    match self.is_unresolved(stated) {
                        true => self.unresolved(stated, Some(note)),
                        false => self.context(stated, Some(note)),
                    }
                }
            });
        }
        let own = Entry::written(file, position);
        Some(match self.alias_target(&own) {
            (None, _) if self.is_unresolved(&own) => self.unresolved(&own, None),
            (None, _) => self.context(&own, self.member_note(&own)),
            (Some(target), reverse) => {
                let target_name = shown_name(self.declaration(target).name);
                let mut note = alias_note(name, target_name, reverse);
                // The target is generated or a member of a type: say both steps.
                if let Some(more) = target.note.clone().or_else(|| self.member_note(target)) {
                    note.push(' ');
                    note.push_str(&more);
                }
                match self.is_unresolved(target) {
                    true => self.unresolved(target, Some(note)),
                    false => self.context(target, Some(note)),
                }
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
/// classes and notation tokens count, and an alias may stand for one of their declarations,
/// which is then shown with the file index past the project's files. Their own
/// declarations get no context.
pub fn statement_contexts_with<'a>(
    files: &[File<'a>],
    context: &[File<'a>],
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
