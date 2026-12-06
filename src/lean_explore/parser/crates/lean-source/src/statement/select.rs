//! The section variables a declaration uses, and the statement written with them.

use super::Statement;
use super::binders::{Binder, CLOSING, OPENING, binder_groups, split_binder};
use super::names::{free_names, mentioned_names};
use super::scope::Scope;
use super::text::{mask_strings, strip};
use std::collections::HashSet;

/// A longer statement is cut; the model is told so by the ellipsis.
const MAX_STATEMENT_CHARACTERS: usize = 6000;

/// Separates a signature's binders from the type after its top-level colon. A `:=` at the
/// top level ends the signature without a type.
pub fn split_signature(signature: &str) -> (&str, &str) {
    let masked = mask_strings(signature);
    let mut depth = 0i64;
    for (at, c) in masked.char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
        } else if c == ':' && depth == 0 {
            if signature[at + 1..].starts_with('=') {
                return (&signature[..at], "");
            }
            return (&signature[..at], &signature[at + 1..]);
        }
    }
    (signature, "")
}

/// The outside names a declaration mentions: those of `signature`, the declaration up to its
/// body, and of `body`, what follows it and counts as part of the statement (the body of a
/// definition, nothing for a theorem).
///
/// A declaration's own binders hide section variables of the same name, but only from where
/// they are bound: in `(p : p → Prop)` the type still mentions the section's `p`, and so
/// does a type ascription such as `(n : Nat)` after the colon, which binds nothing. Names
/// that binder notation introduces inside the statement are hidden only within the region it
/// binds them in; see [`free_names`].
pub fn statement_mentions(signature: &str, body: &str) -> HashSet<String> {
    let (binders, type_text) = split_signature(signature);
    let mut mentioned = HashSet::new();
    let mut bound = HashSet::new();
    for (_, inner) in binder_groups(binders) {
        let (names, binder_type) = split_binder(inner);
        mentioned.extend(free_names(binder_type, &bound));
        bound.extend(names.into_iter().map(String::from));
    }
    // The type and the body are separate terms: a name the type binds, as in
    // `def f : ∀ n, T := … n …`, is not bound in the body.
    mentioned.extend(free_names(type_text, &bound));
    mentioned.extend(free_names(body, &bound));
    mentioned
}

/// Whether `omit` removes an instance, by its name or by its type.
fn is_omitted(position: usize, binder: &Binder, scope: &Scope) -> bool {
    scope.omitted_positions.contains(&position)
        || binder.names.iter().any(|name| scope.omitted.contains(name))
}

/// The section variables of `scope` that a declaration uses, in the order the file declares
/// them, each with only its used names.
///
/// `signature` is the declaration up to its body and `body` the whole declaration, which is
/// searched for a definition only: when `is_proved`, the body is a proof, which uses no
/// variable that the statement does not.
pub fn used_binders(scope: &Scope, signature: &str, body: &str, is_proved: bool) -> Vec<Binder> {
    let binders = &scope.binders;
    let variables: HashSet<&str> = binders
        .iter()
        .flat_map(|binder| binder.names.iter().map(String::as_str))
        .collect();
    let rest = if is_proved {
        ""
    } else {
        body.strip_prefix(signature).unwrap_or(body)
    };
    let mut used: HashSet<String> = statement_mentions(signature, rest)
        .into_iter()
        .filter(|name| variables.contains(name.as_str()))
        .collect();
    used.extend(
        scope
            .included
            .iter()
            .filter(|name| variables.contains(name.as_str()))
            .cloned(),
    );
    let needs: Vec<Vec<String>> = binders
        .iter()
        .map(|binder| {
            mentioned_names(&binder.type_)
                .into_iter()
                .filter(|name| variables.contains(name.as_str()))
                .collect()
        })
        .collect();
    let mut instances: HashSet<usize> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (position, binder) in binders.iter().enumerate() {
            let need = &needs[position];
            let needs_met = need.iter().all(|name| used.contains(name));
            let named = binder.names.iter().any(|name| used.contains(name));
            if binder.is_instance() {
                // Lean adds an instance once everything it mentions is used, which is at once
                // for an instance about no variable.
                if !instances.contains(&position)
                    && (named || needs_met)
                    && !is_omitted(position, binder, scope)
                {
                    instances.insert(position);
                    used.extend(need.iter().cloned());
                    used.extend(binder.names.iter().cloned());
                    changed = true;
                }
            } else if named && !needs_met {
                used.extend(need.iter().cloned());
                changed = true;
            }
        }
    }
    used.retain(|name| !scope.omitted.contains(name));
    let mut selected = Vec::new();
    for (position, binder) in binders.iter().enumerate() {
        if binder.is_instance() {
            if instances.contains(&position) {
                selected.push(binder.clone());
            }
            continue;
        }
        let names: Vec<String> = binder
            .names
            .iter()
            .filter(|name| used.contains(*name))
            .cloned()
            .collect();
        if !names.is_empty() {
            selected.push(Binder {
                names,
                ..binder.clone()
            });
        }
    }
    selected
}

/// The part of a declaration that states it, with its doc comment: the signature of a
/// theorem, the whole source of anything else.
fn shown_source(text: &str, signature: &str, doc: Option<&str>, is_proved: bool) -> String {
    let shown = if is_proved && !signature.is_empty() {
        signature
    } else {
        text
    };
    let doc = strip(doc.unwrap_or(""));
    let mut shown = if !doc.is_empty() && !shown.contains(doc) {
        format!("{doc}\n{shown}")
    } else {
        shown.to_string()
    };
    if let Some((cut, _)) = shown.char_indices().nth(MAX_STATEMENT_CHARACTERS) {
        shown.truncate(cut);
        shown.push_str(" …");
    }
    shown
}

/// The statement of a declaration whose source is `text`, signature `signature` (the source
/// is used when it is empty) and doc comment `doc`, in the scope where it is declared.
/// `is_proved` is true for a theorem or lemma, whose body is a proof and not part of the
/// statement.
pub fn resolve_statement(
    scope: &Scope,
    is_proved: bool,
    text: &str,
    signature: &str,
    doc: Option<&str>,
) -> Statement {
    let signature_or_text = if signature.is_empty() {
        text
    } else {
        signature
    };
    let variables = used_binders(scope, signature_or_text, text, is_proved);
    let mut included = Vec::new();
    for binder in &scope.binders {
        for name in &binder.names {
            if scope.included.contains(name) && !included.contains(name) {
                included.push(name.clone());
            }
        }
    }
    Statement {
        namespace: scope.namespace.clone(),
        opens: scope.opens.clone(),
        variables,
        included,
        source: shown_source(text, signature, doc, is_proved),
    }
}
