//! What each declaration of a file states, with the scope it relies on.
//!
//! A declaration's own source leaves part of its statement out: the section variables it
//! uses and the hypotheses that `include` adds are written elsewhere in the file. A
//! statement context is the namespace and the opened namespaces, a `variable` line with
//! exactly the section variables the declaration uses, comments that point out what else it
//! may rely on, and the declaration up to its proof.
//!
//! Which variables are used is decided on the text, following Lean's rule: a variable is
//! used when the statement mentions it, when a used variable mentions it, when `include`
//! names it, or when it is an instance all of whose variables are used; `omit` removes it.
//! For a definition the body counts as part of the statement.

mod binders;
mod free_names;
mod hints;
mod scope;
mod text;
mod type_key;
mod unicode;
mod unicode_tables;
mod variables;

use crate::{Decl, DeclKind, Parsed, Span};
use binders::{Binder, binder_groups, split_binder, split_signature};
use free_names::{Bound, free_names};
use scope::{Scope, ScopeAt, visit_scopes};
use std::rc::Rc;
use text::strip;

/// A longer definition body is cut; the ellipsis says so.
const MAX_STATEMENT_CHARACTERS: usize = 6000;

/// What one declaration states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub text: String,
    /// The namespace it is declared in.
    pub namespace: String,
}

/// Writes the statement context of every declaration that a file states itself; those that
/// Lean or an attribute generates have none.
pub fn statements(source: &[u8], parsed: &Parsed) -> Vec<Option<Statement>> {
    let mut stated = vec![None; parsed.decls.len()];
    let mut waiting: Vec<usize> = (0..parsed.decls.len())
        .filter(|index| !parsed.decls[*index].generated)
        .collect();
    waiting.sort_by_key(|index| parsed.decls[*index].range.start);
    let mut waiting = waiting.into_iter().peekable();
    // Each scope holds for the declarations up to the next one.
    let mut state_until = |end: Option<u32>, at: &ScopeAt| {
        let is_before =
            |index: &usize| end.is_none_or(|end| parsed.decls[*index].range.start < end);
        while let Some(index) = waiting.next_if(is_before) {
            stated[index] = Some(Statement {
                text: statement(source, &parsed.decls[index], at),
                namespace: at.namespace.to_owned(),
            });
        }
    };
    let mut current = ScopeAt {
        start: 0,
        namespace: "",
        scope: Rc::default(),
    };
    visit_scopes(source, parsed, |next| {
        state_until(Some(next.start), &current);
        current = next;
    });
    state_until(None, &current);
    stated
}

fn slice(source: &[u8], span: Span) -> &str {
    std::str::from_utf8(&source[span.start as usize..span.end as usize]).unwrap_or("")
}

fn statement(source: &[u8], declaration: &Decl, at: &ScopeAt) -> String {
    let is_proved = matches!(declaration.kind, DeclKind::Theorem | DeclKind::Lemma);
    let text = slice(source, declaration.range);
    let signature = match slice(source, declaration.signature) {
        "" => text,
        signature => signature,
    };
    let body = match is_proved {
        true => "",
        false => text.strip_prefix(signature).unwrap_or(text),
    };
    let stated = if is_proved { signature } else { text };
    let variables = used_binders(&at.scope, signature, body);
    let mut lines = Vec::new();
    if !at.namespace.is_empty() {
        lines.push(format!("namespace {}", at.namespace));
    }
    lines.extend(at.scope.opens.iter().cloned());
    if !variables.is_empty() {
        let rendered: Vec<String> = variables.iter().map(Binder::render).collect();
        lines.push(format!("variable {}", rendered.join(" ")));
    }
    lines.extend(hints::scope_hints(&at.scope, &variables, stated));
    let doc = declaration.doc.map_or("", |doc| slice(source, doc));
    lines.push(shown(stated, strip(doc)));
    lines.join("\n")
}

/// The part of a declaration that states it, with its docstring.
fn shown(stated: &str, doc: &str) -> String {
    let mut shown = match stated.contains(doc) {
        true => stated.to_owned(),
        false => format!("{doc}\n{stated}"),
    };
    if let Some((end, _)) = shown.char_indices().nth(MAX_STATEMENT_CHARACTERS) {
        shown.truncate(end);
        shown.push_str(" …");
    }
    shown
}

/// Selects the section variables that a declaration uses, in source order, each group with
/// only its used names. `body` is what follows the signature and counts as part of the
/// statement.
fn used_binders(scope: &Scope, signature: &str, body: &str) -> Vec<Binder> {
    if scope.binders.is_empty() {
        return Vec::new();
    }
    let mut used = scope.included.clone();
    let mut mark = |name: &str| scope.variables.mark(name, &mut used);
    // A declaration's own binders hide section variables of the same name, but only from
    // where they are bound.
    let (binders, type_) = split_signature(signature);
    let mut bound = Bound::default();
    for (_, inner) in binder_groups(binders) {
        let (names, binder_type) = split_binder(inner);
        free_names(binder_type, &mut bound, &mut mark);
        bound.extend(names);
    }
    free_names(type_, &mut bound, &mut mark);
    free_names(body, &mut bound, &mut mark);
    let mut instances = vec![false; scope.binders.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (at, (binder, facts)) in scope.binders.iter().zip(&scope.facts).enumerate() {
            if !binder.is_instance() {
                if facts.names.meets(&used) && !facts.needs.is_within(&used) {
                    used.add(&facts.needs);
                    changed = true;
                }
                continue;
            }
            // Lean adds an instance once everything it mentions is used.
            let wanted = facts.names.meets(&used) || facts.needs.is_within(&used);
            if wanted && !instances[at] && !scope.is_omitted[at] {
                instances[at] = true;
                used.add(&facts.needs);
                used.add(&facts.names);
                changed = true;
            }
        }
    }
    let used = used.without(&scope.omitted);
    let mut selected = Vec::new();
    for (at, binder) in scope.binders.iter().enumerate() {
        let mut binder = Binder::clone(binder);
        if !binder.is_instance() {
            binder.names.retain(|name| scope.variables.has(name, &used));
        }
        if (binder.is_instance() && instances[at])
            || (!binder.is_instance() && !binder.names.is_empty())
        {
            selected.push(binder);
        }
    }
    selected
}
