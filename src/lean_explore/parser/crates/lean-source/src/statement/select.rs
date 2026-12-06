//! The section variables a declaration uses, and the statement written with them.

use super::binders::{Binder, CLOSING, OPENING, binder_groups, split_binder, split_default};
use super::classes::class_application;
use super::names::{binder_names, free_in, free_names};
use super::scope::{Notation, Scope};
use super::text::{char_at, char_before, code_text, is_space, mask_strings, strip};
use super::tokens::reads_token;
use super::{Heuristic, Statement};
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

/// Separates the parents of a structure or class, which follow a top-level `extends`, from
/// the binders before them. `binders` is code text, read by [`code_text`].
pub(super) fn split_extends(binders: &str) -> (&str, &str) {
    let mut depth = 0i64;
    for (at, c) in binders.char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
        } else if depth == 0
            && binders[at..].starts_with("extends")
            && char_before(binders, at).is_none_or(is_space)
            && char_at(binders, at + "extends".len()).is_none_or(is_space)
        {
            return (&binders[..at], &binders[at + "extends".len()..]);
        }
    }
    (binders, "")
}

/// The outside names a declaration mentions: those of `signature`, the declaration up to its
/// body, and of `body`, what follows it and counts as part of the statement (the body of a
/// definition, nothing for a theorem).
///
/// A declaration's own binders hide section variables of the same name, but only from where
/// they are bound: in `(p : p → Prop)` the type still mentions the section's `p`, and so
/// does a type ascription such as `(n : Nat)` after the colon, which binds nothing. The
/// parents of a structure, after `extends`, are terms and not binders. Names that binder
/// notation introduces inside the statement are hidden only within the region it binds them
/// in; see [`free_names`](super::names::free_names). Comments mention nothing.
pub fn statement_mentions(signature: &str, body: &str) -> HashSet<String> {
    let (signature, body) = (code_text(signature), code_text(body));
    let (binders, type_text) = split_signature(&signature);
    let (binders, parents) = split_extends(binders);
    let mut mentioned = HashSet::new();
    let mut bound = HashSet::new();
    for (bracket, inner) in binder_groups(binders) {
        let start = inner.as_ptr() as usize - binders.as_ptr() as usize;
        if bracket == '{' && binders[..start - 1].ends_with('.') {
            // `foo.{u}` lists universe names.
            continue;
        }
        let (names, binder_type) = split_binder(inner);
        if names.is_empty() && bracket != '[' {
            let (written, default) = split_default(inner);
            if let Some(names) = binder_names(written) {
                // `(x n)` and `{β}` bind their names; Lean infers their types.
                mentioned.extend(free_in(default, &bound));
                bound.extend(names);
                continue;
            }
        }
        let (binder_type, default) = split_default(binder_type);
        mentioned.extend(free_in(binder_type, &bound));
        mentioned.extend(free_in(default, &bound));
        bound.extend(names.into_iter().map(String::from));
    }
    // The parents, the type and the body are separate terms: a name the type binds, as in
    // `def f : ∀ n, T := … n …`, is not bound in the body.
    mentioned.extend(free_in(parents, &bound));
    mentioned.extend(free_in(type_text, &bound));
    mentioned.extend(free_in(&body, &bound));
    mentioned
}

/// Where code text writes `atom` as a token at or after byte `from`, and where the token
/// ends. An atom is not written inside a longer identifier (`hatα` in `hatαβ`) or inside a
/// longer token of `tokens`, which Lean reads instead (`⟫` in `⟪x, y⟫_ℝ`).
fn find_atom(code: &str, atom: &str, from: usize, tokens: &[(usize, usize)]) -> Option<usize> {
    code[from..].match_indices(atom).find_map(|(offset, _)| {
        let (at, end) = (from + offset, from + offset + atom.len());
        let in_longer = tokens
            .iter()
            .any(|&(start, stop)| start <= at && end <= stop && stop - start > atom.len());
        (reads_token(code, at, atom) && !in_longer).then_some(end)
    })
}

/// Whether code text writes the tokens of a notation's pattern in order.
fn writes_pattern(code: &str, atoms: &[String], tokens: &[(usize, usize)]) -> bool {
    atoms
        .iter()
        .try_fold(0, |from, atom| find_atom(code, atom, from, tokens))
        .is_some()
}

/// The names that the notations written in `code` mention through their expansions.
///
/// Notations with the same patterns overload each other, and Lean takes the one whose
/// expansion elaborates: `local infixl:50 " ≼ " => r` and `local infixl:50 " ≼ " => s` give
/// `r` for some statements and `s` for others. Only the names that all of them mention are
/// taken.
fn notation_names(code: &str, scope: &Scope) -> Vec<String> {
    let tokens = scope.tokens.spans(code);
    let notations = &scope.notations;
    let mut names: Vec<String> = Vec::new();
    for notation in notations {
        if !notation
            .patterns
            .iter()
            .any(|atoms| writes_pattern(code, atoms, &tokens))
        {
            continue;
        }
        let overloads: Vec<&Notation> = notations
            .iter()
            .filter(|other| other.patterns == notation.patterns)
            .collect();
        let shared = notation
            .names
            .iter()
            .filter(|name| overloads.iter().all(|other| other.names.contains(name)));
        names.extend(shared.cloned());
    }
    names.sort();
    names.dedup();
    names
}

/// A type with its whitespace collapsed, to compare binder types as written.
fn collapsed(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The types of a declaration's own binders, as written. A section variable whose type is a
/// class is not used where the declaration binds a variable of the same type itself:
/// elaboration finds the declaration's own instance first.
fn own_binder_types(signature: &str) -> HashSet<String> {
    let code = code_text(signature);
    let (binders, _) = split_signature(&code);
    let (binders, _) = split_extends(binders);
    binder_groups(binders)
        .into_iter()
        .map(|(_, inner)| collapsed(split_default(split_binder(inner).1).0))
        .filter(|binder_type| !binder_type.is_empty())
        .collect()
}

/// Whether `omit` removes an instance, by its name or by its type.
fn is_omitted(position: usize, binder: &Binder, scope: &Scope) -> bool {
    scope.omitted_positions.contains(&position)
        || binder.names.iter().any(|name| scope.omitted.contains(name))
}

/// What the class table says about a section variable.
#[derive(Default)]
struct ClassUse {
    /// For a variable outside `[]` whose type is a class: whether the class is a proposition.
    class_variable: Option<bool>,
    /// For an instance of a class with `outParam`s: the variables its other arguments
    /// mention, when there are any.
    inputs: Option<Vec<String>>,
    /// For such an instance: its class and other arguments, as written.
    key: Option<String>,
}

/// Reads a section variable's type against the classes of the project.
fn class_use(binder: &Binder, scope: &Scope, variables: &HashSet<&str>) -> ClassUse {
    let mut found = ClassUse::default();
    if scope.classes.is_empty() {
        return found;
    }
    let type_text = code_text(&binder.type_);
    let Some((head, arguments)) = class_application(&type_text) else {
        return found;
    };
    if variables.contains(head) {
        return found;
    }
    let Some(info) = scope.classes.get(head) else {
        return found;
    };
    if !binder.is_instance() {
        found.class_variable = Some(info.is_prop);
        return found;
    }
    if !info.outputs.contains(&true) {
        return found;
    }
    let mut inputs: Vec<String> = Vec::new();
    let mut key = head.to_string();
    for (argument, &output) in arguments.iter().zip(&info.outputs) {
        if output {
            continue;
        }
        key.push(' ');
        key.push_str(&collapsed(argument));
        let names = free_names(&scope.tokens.blank(argument), &HashSet::new());
        for name in names {
            if variables.contains(name.as_str()) && !inputs.contains(&name) {
                inputs.push(name);
            }
        }
    }
    found.inputs = (!inputs.is_empty()).then_some(inputs);
    found.key = Some(key);
    found
}

/// Whether a section variable outside `[]` whose type is a class, a proposition when
/// `is_prop`, is taken for an instance once the variables of its type are used: one in `{}`
/// or `⦃⦄` whose class is not a proposition, as `{m : MeasurableSpace α}`.
///
/// Lean uses such a variable where elaboration needs an instance of its class, which the
/// text does not show. Measured on Mathlib against the variables Lean records, this choice
/// leaves fewer mismatches than taking also those in `()` or those whose class is a
/// proposition, such as `{hp : Fact p}`.
fn takes_class_variable(bracket: char, is_prop: bool) -> bool {
    matches!(bracket, '{' | '⦃') && !is_prop
}

/// The section variables a declaration uses, and the heuristics the choice relies on.
struct Selection {
    binders: Vec<Binder>,
    heuristics: Vec<Heuristic>,
}

/// The section variables of `scope` that a declaration uses, in the order the file declares
/// them, each with only its used names.
///
/// `signature` is the declaration from its keyword up to its body and `body` what follows
/// it in the declaration. The body counts for a definition only: when `is_proved`, it is a
/// proof, which uses no variable that the statement does not. The doc comment and the
/// attributes before the keyword are part of neither and mention nothing.
///
/// `include` and `omit` apply to theorems only. Lean keeps the variables that a
/// definition's header and body use, whatever `include` and `omit` say
/// (`Lean/Elab/MutualDef.lean`, which applies `withHeaderSecVars` to theorems alone).
pub fn used_binders(scope: &Scope, signature: &str, body: &str, is_proved: bool) -> Vec<Binder> {
    select(scope, signature, body, is_proved).binders
}

fn select(scope: &Scope, signature: &str, body: &str, is_proved: bool) -> Selection {
    let binders = &scope.binders;
    let variables: HashSet<&str> = binders
        .iter()
        .flat_map(|binder| binder.names.iter().map(String::as_str))
        .collect();
    let rest = if is_proved { "" } else { body };
    let tokens = &scope.tokens;
    let (signature_text, rest_text) = (tokens.blank(signature), tokens.blank(rest));
    let mentioned = |signature: &str, rest: &str| -> HashSet<String> {
        statement_mentions(signature, rest)
            .into_iter()
            .filter(|name| variables.contains(name.as_str()))
            .collect()
    };
    let mut used = mentioned(&signature_text, &rest_text);
    let mut heuristics = Vec::new();
    let code = format!("{} {}", code_text(signature), code_text(rest));
    if !is_proved && !rest.trim().is_empty() && !used.is_subset(&mentioned(&signature_text, "")) {
        heuristics.push(Heuristic::DefinitionBody);
    }
    if scope.elaborated.is_written(&code) {
        heuristics.push(Heuristic::ElaboratorConstruct);
    }
    if !scope.notations.is_empty() {
        // A notation of the file stands for its expansion, whose names the statement then
        // mentions.
        let before = used.len();
        used.extend(
            notation_names(&code, scope)
                .into_iter()
                .filter(|name| variables.contains(name.as_str())),
        );
        if used.len() > before {
            heuristics.push(Heuristic::LocalNotation);
        }
    }
    if is_proved {
        used.extend(
            scope
                .included
                .iter()
                .filter(|name| variables.contains(name.as_str()))
                .cloned(),
        );
    }
    let omitted =
        |position: usize, binder: &Binder| is_proved && is_omitted(position, binder, scope);
    let needs: Vec<Vec<String>> = binders
        .iter()
        .map(|binder| {
            // What a binder's type mentions freely: `[∀ x, AddCommMonoid (E x)]` needs `E`,
            // not a variable `x`. A default value is read apart from the type, and a tactic
            // that fills the variable in, as in `(ha : p a := by cfc_tac)`, mentions nothing.
            let (type_text, default) = split_default(&binder.type_);
            let mut need: Vec<String> = free_names(&tokens.blank(type_text), &HashSet::new())
                .into_iter()
                .chain(free_names(&tokens.blank(default), &HashSet::new()))
                .filter(|name| variables.contains(name.as_str()))
                .collect();
            need.sort();
            need.dedup();
            if !scope.notations.is_empty() {
                let code = code_text(&binder.type_);
                need.extend(
                    notation_names(&code, scope)
                        .into_iter()
                        .filter(|name| variables.contains(name.as_str()) && !need.contains(name))
                        .collect::<Vec<_>>(),
                );
            }
            need
        })
        .collect();
    let own_types = own_binder_types(signature);
    let uses: Vec<ClassUse> = binders
        .iter()
        .map(|binder| class_use(binder, scope, &variables))
        .collect();
    // Two instances of one class with the same other arguments, as `[FunLike F M N]` and
    // `[FunLike F G H]`: which one elaboration fills the outputs from is not written.
    let ambiguous: Vec<bool> = uses
        .iter()
        .map(|found| {
            found.key.as_ref().is_some_and(|key| {
                uses.iter()
                    .filter(|other| other.key.as_ref() == Some(key))
                    .count()
                    > 1
            })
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
                if instances.contains(&position) || omitted(position, binder) {
                    continue;
                }
                // Lean adds an instance once everything it mentions is used, which is at once
                // for an instance about no variable. An instance whose class has outputs is
                // taken once its other arguments are used: elaboration finds it from them and
                // fills the outputs.
                let inputs_met = uses[position]
                    .inputs
                    .as_ref()
                    .is_some_and(|inputs| inputs.iter().all(|name| used.contains(name)));
                let inputs_used = inputs_met && !ambiguous[position];
                if inputs_met && !inputs_used && !named && !needs_met {
                    heuristics.push(Heuristic::OutParam);
                }
                if named || needs_met || inputs_used {
                    if !named && !needs_met {
                        heuristics.push(Heuristic::OutParam);
                    }
                    instances.insert(position);
                    used.extend(need.iter().cloned());
                    used.extend(binder.names.iter().cloned());
                    changed = true;
                }
            } else if named {
                if !needs_met {
                    used.extend(need.iter().cloned());
                    changed = true;
                }
            } else if let Some(is_prop) = uses[position].class_variable
                && !need.is_empty()
                && needs_met
                && !omitted(position, binder)
            {
                // A variable whose type is a class is an instance in any brackets; Lean uses
                // it where elaboration needs one, which the text does not show.
                if !heuristics.contains(&Heuristic::ClassVariable) {
                    heuristics.push(Heuristic::ClassVariable);
                }
                if takes_class_variable(binder.bracket, is_prop)
                    && !own_types.contains(&collapsed(&code_text(&binder.type_)))
                {
                    used.extend(binder.names.iter().cloned());
                    changed = true;
                }
            }
        }
    }
    if is_proved {
        used.retain(|name| !scope.omitted.contains(name));
    }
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
    if !is_proved && !instances.is_empty() {
        // Lean keeps a definition's instances only where its elaborated header or body uses
        // them.
        heuristics.push(Heuristic::DefinitionBody);
    }
    heuristics.sort();
    heuristics.dedup();
    Selection {
        binders: selected,
        heuristics,
    }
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
/// is used when it is empty), body `body` (what follows the signature in the source) and doc
/// comment `doc`, in the scope where it is declared. `is_proved` is true for a theorem or
/// lemma, whose body is a proof and not part of the statement.
pub fn resolve_statement(
    scope: &Scope,
    is_proved: bool,
    text: &str,
    signature: &str,
    body: &str,
    doc: Option<&str>,
) -> Statement {
    let selection = if signature.is_empty() {
        select(scope, text, "", is_proved)
    } else {
        select(scope, signature, body, is_proved)
    };
    let mut included = Vec::new();
    for binder in scope.binders.iter().filter(|_| is_proved) {
        for name in &binder.names {
            if scope.included.contains(name) && !included.contains(name) {
                included.push(name.clone());
            }
        }
    }
    Statement {
        namespace: scope.namespace.clone(),
        opens: scope.opens.clone(),
        variables: selection.binders,
        included,
        source: shown_source(text, signature, doc, is_proved),
        heuristics: selection.heuristics,
    }
}
