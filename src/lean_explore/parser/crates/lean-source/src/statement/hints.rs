//! Comments that point out what a statement may rely on without naming it.
//!
//! Lean uses some section variables that the text of a declaration never names, which it
//! finds by resolving instances. The assumptions attached to the variables that are used
//! are listed, and so is the local notation of the file that the statement uses.

use super::binders::{Binder, is_closing, is_opening};
use super::free_names::{Bound, free_names};
use super::scope::{Scope, mentioned};
use super::text::{blank_comments, mask_strings, mentioned_names, normalize, strip};
use super::unicode::{is_alnum, is_word};
use super::variables::{NameSet, Variables};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Starts the line that lists assumptions the declaration does not name.
pub const ALSO_IN_SCOPE: &str = "-- Also in scope, applies only where the statement needs it:";

/// Starts each line that gives a local notation the declaration uses.
pub const SHORTHAND: &str = "-- Shorthand in this file:";

/// At most this many binders are listed, those found first.
const MAX_HINTED_BINDERS: usize = 32;

/// Type of the variables that manifold notation fills in without naming.
const FOUND_BY_LEAN: &str = "ModelWithCorners";

/// What the binder at one position of a scope is about.
pub struct BinderFacts {
    /// Variables that its type mentions. A name that the type binds itself is none:
    /// `[∀ i, Group (G i)]` does not wait for a section variable `i`.
    pub needs: NameSet,
    /// The names it declares.
    pub names: NameSet,
    /// The variables an instance is about: `M` in `Module R M`.
    subject: NameSet,
    /// Whether it is about a variable that was declared again since.
    shadowed: bool,
}

impl BinderFacts {
    /// Describes every binder of a scope. `declared` gives the key of each name.
    pub fn of(
        binders: &[Rc<Binder>],
        variables: &Variables,
        declared: &HashMap<&str, u32>,
    ) -> Vec<Self> {
        let facts = |binder: &Binder| {
            // Keys grow in the order of declaration.
            let mut shadowed = false;
            let mut needs = variables.set([]);
            free_names(&binder.type_, &mut Bound::default(), &mut |name| {
                shadowed |= declared.get(name).is_some_and(|key| *key > binder.key);
                variables.mark(name, &mut needs);
            });
            BinderFacts {
                subject: subject(&binder.type_, variables).within(&needs),
                needs,
                names: variables.set(binder.names.iter().map(String::as_str)),
                shadowed,
            }
        };
        binders.iter().map(|binder| facts(binder)).collect()
    }
}

/// Splits an application at the spaces outside its brackets.
fn arguments(text: &str) -> Vec<String> {
    let mut pieces = vec![String::new()];
    let mut depth = 0;
    for c in mask_strings(&normalize(text)).chars() {
        depth += i32::from(is_opening(c)) - i32::from(is_closing(c));
        if c == ' ' && depth == 0 {
            pieces.push(String::new());
        } else {
            pieces.last_mut().expect("there is a piece").push(c);
        }
    }
    pieces
}

fn subject(class_type: &str, variables: &Variables) -> NameSet {
    let pieces = arguments(class_type);
    // `FunLike F α β` is about its first argument, `Module R M` about its last.
    let about_first = ["Like", "HomClass", "EquivClass", "MemClass"]
        .iter()
        .any(|ending| pieces[0].ends_with(ending));
    let about = if about_first {
        pieces.get(1)
    } else {
        pieces.last()
    };
    match about {
        Some(argument) if pieces.len() > 1 => mentioned(argument, variables),
        _ => variables.set([]),
    }
}

/// The tokens a notation is written with, from the string literals before its arrow.
fn tokens(notation: &str) -> Vec<&str> {
    let left = notation.split("=>").next().unwrap_or(notation);
    let mut tokens = Vec::new();
    let mut from = 0;
    while let Some(open) = left[from..].find('"').map(|at| from + at) {
        match super::text::ordinary_end(left.as_bytes(), open) {
            Ok(end) => {
                tokens.push(strip(&left[open + 1..end - 1]));
                from = end;
            }
            Err(at) => from = at,
        }
    }
    tokens.retain(|token| !token.is_empty());
    tokens
}

/// Whether a token occurs in a text, one that is a word not as part of a longer word.
fn occurs(token: &str, text: &str) -> bool {
    let starts_word = token.chars().next().is_some_and(is_alnum);
    let ends_word = token.chars().next_back().is_some_and(is_alnum);
    let mut from = 0;
    while let Some(at) = text[from..].find(token).map(|at| from + at) {
        let before = text[..at].chars().next_back();
        let after = text[at + token.len()..].chars().next();
        let joined_before = before.is_some_and(|c| is_word(c) || c == '.' || c == '\'');
        let joined_after = after.is_some_and(|c| is_word(c) || c == '\'');
        if !(starts_word && joined_before || ends_word && joined_after) {
            return true;
        }
        from = at + text[at..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Selects the local notations a statement uses, itself or through another used one.
fn used_notations<'s>(notations: &'s [String], shown: &str) -> Vec<&'s str> {
    if notations.is_empty() {
        return Vec::new();
    }
    let mut text = mask_strings(&blank_comments(shown)).into_owned();
    let tokens: Vec<_> = notations.iter().map(|notation| tokens(notation)).collect();
    let mut used = vec![false; notations.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (at, tokens) in tokens.iter().enumerate() {
            if used[at] || tokens.is_empty() || !tokens.iter().all(|token| occurs(token, &text)) {
                continue;
            }
            used[at] = true;
            changed = true;
            let notation = &notations[at];
            let meaning = notation
                .split_once("=>")
                .map_or(notation.as_str(), |(_, right)| right);
            text.push('\n');
            text.push_str(&mask_strings(meaning));
        }
    }
    let used = notations.iter().zip(used).filter(|(_, used)| *used);
    used.map(|(notation, _)| notation.as_str()).collect()
}

/// The variables that a notation stands for, its own parameters left out.
fn notation_variables(notation: &str, variables: &Variables) -> NameSet {
    let mut found = variables.set([]);
    if let Some((left, right)) = notation.split_once("=>") {
        let mut parameters = Bound::default();
        mentioned_names(left, |name| parameters.extend([name]));
        free_names(right, &mut parameters, &mut |name| {
            variables.mark(name, &mut found)
        });
    }
    found
}

/// Finds the variables in scope that a declaration may use unnamed, in source order: the
/// instances about a used variable that also involve an unused one, the variables those
/// bring in, and the assumptions on them.
fn attached_binders(scope: &Scope, selected: &[Binder], mentioned: &NameSet) -> Vec<Binder> {
    let names = selected.iter().flat_map(|binder| &binder.names);
    let known = scope.variables.set(names.map(String::as_str));
    let chosen: HashSet<u32> = selected
        .iter()
        .filter(|binder| binder.is_instance())
        .map(|binder| binder.key)
        .collect();
    let mut reached = known.clone();
    reached.add(mentioned);
    let mut hinted: Vec<usize> = Vec::new();
    let mut changed = true;
    while changed && hinted.len() < MAX_HINTED_BINDERS {
        changed = false;
        for (at, (binder, facts)) in scope.binders.iter().zip(&scope.facts).enumerate() {
            if hinted.contains(&at) || chosen.contains(&binder.key) {
                continue;
            }
            let found_by_lean = binder.type_.starts_with(FOUND_BY_LEAN);
            let wanted = if binder.is_instance() {
                if scope.is_omitted[at] || facts.shadowed {
                    continue;
                }
                let about_reached = facts.subject.is_within(&reached);
                facts.needs.is_within(&reached) || !facts.subject.is_empty() && about_reached
            } else if facts.names.is_within(&known) {
                continue;
            } else {
                found_by_lean && facts.subject.is_within(&reached)
                    || facts.names.meets(&reached.without(&known))
            };
            if wanted {
                hinted.push(at);
                reached.add(&facts.needs);
                if binder.is_instance() || found_by_lean {
                    reached.add(&facts.names);
                }
                changed = true;
            }
        }
    }
    hinted.truncate(MAX_HINTED_BINDERS);
    hinted.sort_unstable();
    let unnamed = reached.without(&known);
    let shown = |at: usize| {
        let mut binder = Binder::clone(&scope.binders[at]);
        if !binder.is_instance() {
            binder
                .names
                .retain(|name| scope.variables.has(name, &unnamed));
        }
        binder
    };
    hinted.into_iter().map(shown).collect()
}

/// Joins the lines of a text with spaces: a line break in a string would end a comment.
fn on_one_line(text: &str) -> String {
    let is_break =
        |c: char| matches!(c, '\n'..='\r' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}');
    let text = text.replace("\r\n", "\n");
    text.strip_suffix(is_break)
        .unwrap_or(&text)
        .replace(is_break, " ")
}

/// Writes the hints for one declaration, none if there is nothing to point out.
///
/// `selected` are the section variables its text uses and `shown` is the part of it that
/// states it.
pub fn scope_hints(scope: &Scope, selected: &[Binder], shown: &str) -> Vec<String> {
    let notations = used_notations(&scope.notations, shown);
    let mut mentioned = scope.variables.set([]);
    let mut lines = Vec::new();
    for notation in notations {
        mentioned.add(&notation_variables(notation, &scope.variables));
        lines.push(format!("{SHORTHAND} {}", normalize(notation)));
    }
    let attached = attached_binders(scope, selected, &mentioned);
    let rendered: Vec<String> = attached.iter().map(|b| normalize(&b.render())).collect();
    // An assumption can be declared twice; it is listed once, where it comes last.
    let listed: Vec<&str> = (0..rendered.len())
        .filter(|at| !rendered[at + 1..].contains(&rendered[*at]))
        .map(|at| rendered[at].as_str())
        .collect();
    if !listed.is_empty() {
        lines.push(format!("{ALSO_IN_SCOPE} {}", listed.join(" ")));
    }
    lines.iter().map(|line| on_one_line(line)).collect()
}
