//! The names a piece of Lean source mentions without binding them.
//!
//! Whether a declaration uses a section variable depends on whether its statement mentions
//! the variable's name freely. `∀ i, f i` does not mention a section variable `i`: the
//! binder introduces its own. Nothing is elaborated; the text is read with the binding rules
//! of the notations Lean code commonly uses.

use super::binders::{CLOSING, OPENING, split_binder};
use super::text::{char_at, char_before, is_decimal, is_space, is_word, mask_strings, words};
use std::collections::HashSet;

/// The end of the identifier that starts at `at`: a word character that is not a decimal
/// digit, then word characters, primes, `!`, `?` and dots.
fn identifier_end(masked: &str, at: usize) -> Option<usize> {
    let first = char_at(masked, at).filter(|&c| is_word(c) && !is_decimal(c))?;
    let rest = &masked[at + first.len_utf8()..];
    let length = rest
        .find(|c: char| !(is_word(c) || matches!(c, '\'' | '!' | '?' | '.')))
        .unwrap_or(rest.len());
    Some(at + first.len_utf8() + length)
}

/// The end of the binder notation that starts at `at`, after which the names up to a comma
/// or an arrow are bound: `∀`, `∃`, `∃!`, `fun`, `λ`, `∑`, `∏`, `⨆`, `⨅`, `⋃`, `⋂`, `Π`, `Σ`.
fn binder_notation_end(masked: &str, at: usize) -> Option<usize> {
    let rest = &masked[at..];
    if let Some(after) = rest.strip_prefix('∃') {
        let bang = usize::from(after.starts_with('!'));
        return Some(at + '∃'.len_utf8() + bang);
    }
    if rest.starts_with("fun")
        && !char_before(masked, at).is_some_and(is_word)
        && !rest[3..].chars().next().is_some_and(is_word)
    {
        return Some(at + 3);
    }
    let c = rest.chars().next()?;
    matches!(c, '∀' | 'λ' | '∑' | '∏' | '⨆' | '⨅' | '⋃' | '⋂' | 'Π' | 'Σ')
        .then(|| at + c.len_utf8())
}

/// The identifiers of masked text, as written.
fn identifiers(masked: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(c) = char_at(masked, at) {
        match identifier_end(masked, at) {
            Some(end) => {
                found.push(&masked[at..end]);
                at = end;
            }
            None => at += c.len_utf8(),
        }
    }
    found
}

/// The first component of a dotted name.
fn head(name: &str) -> &str {
    name.split('.').next().unwrap_or(name)
}

/// The identifiers a piece of Lean source mentions outside string literals, and for a dotted
/// one such as `e.symm` also its first component, since that is the variable a field is
/// accessed on.
pub fn mentioned_names(text: &str) -> HashSet<String> {
    let masked = mask_strings(text);
    let mut names = HashSet::new();
    for identifier in identifiers(&masked) {
        let identifier = identifier.trim_end_matches('.');
        names.insert(identifier.to_string());
        names.insert(head(identifier).to_string());
    }
    names
}

/// The byte offset of the bracket that closes the one at `at`, or the end of the text.
fn closing(masked: &str, at: usize) -> usize {
    let mut depth = 0i64;
    for (offset, c) in masked[at..].char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
            if depth == 0 {
                return at + offset;
            }
        }
    }
    masked.len()
}

/// Where a binder's type ends: a comma or an arrow outside brackets, or the end of the text.
fn binder_type_end(masked: &str, at: usize) -> usize {
    let mut depth = 0i64;
    for (offset, c) in masked[at..].char_indices() {
        if OPENING.contains(&c) || c == '⟨' {
            depth += 1;
        } else if CLOSING.contains(&c) || c == '⟩' {
            depth -= 1;
        } else if depth == 0 && (c == ',' || c == '↦' || masked[at + offset..].starts_with("=>"))
        {
            return at + offset;
        }
    }
    masked.len()
}

/// The byte offset of the `⟩` that closes the `⟨` at `at`, or the end of the text.
fn pattern_end(masked: &str, at: usize) -> usize {
    let mut depth = 0i64;
    for (offset, c) in masked[at..].char_indices() {
        depth += i64::from(c == '⟨') - i64::from(c == '⟩');
        if depth == 0 {
            return at + offset;
        }
    }
    masked.len()
}

/// The offset after the character at `at`, or past the end when there is none.
fn after(masked: &str, at: usize) -> usize {
    at + char_at(masked, at).map_or(1, char::len_utf8)
}

/// The free names of set-builder notation `{x : α | p x}`, or `None` if `inner` is not one.
fn set_builder(inner: &str, bound: &HashSet<String>) -> Option<HashSet<String>> {
    let masked = mask_strings(inner);
    let mut depth = 0i64;
    for (at, c) in masked.char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
        } else if c == '|'
            && depth == 0
            && char_before(&masked, at) != Some('|')
            && char_at(&masked, at + 1) != Some('|')
        {
            let (mut names, mut type_text) = split_binder(&inner[..at]);
            if names.is_empty() {
                names = words(&inner[..at]).collect();
                type_text = "";
            }
            let mut inside = bound.clone();
            inside.extend(names.into_iter().map(String::from));
            let mut free = free_names(type_text, bound);
            free.extend(free_names(&inner[at + 1..], &inside));
            return Some(free);
        }
    }
    None
}

/// The free names of a bracketed group. After binder notation, as in `∀ (x : α)`, a group
/// with names binds them in `scope`.
fn group(
    inner: &str,
    bracket: char,
    binding: bool,
    scope: &mut HashSet<String>,
) -> HashSet<String> {
    let (names, type_text) = split_binder(inner);
    if binding && !names.is_empty() {
        let free = free_names(type_text, scope);
        scope.extend(names.into_iter().map(String::from));
        return free;
    }
    let built = if bracket == '{' {
        set_builder(inner, scope)
    } else {
        None
    };
    built.unwrap_or_else(|| free_names(inner, scope))
}

/// Where a scan of one bracketed region stands.
struct Scan {
    /// Names bound at this point.
    scope: HashSet<String>,
    /// Names of the binder list being read, not yet bound.
    introduced: Vec<String>,
    /// Whether a binder list is being read.
    binding: bool,
    /// Whether a binder list that a predicate ended, as in `∑ i ∈ s, …`, still has its comma
    /// to come.
    awaiting_comma: bool,
}

impl Scan {
    /// Binds the names read so far.
    fn bind(&mut self) {
        self.scope.extend(self.introduced.drain(..));
    }

    /// Handles a character that is neither a name, a bracket nor whitespace.
    fn punctuation(&mut self, masked: &str, at: usize, c: char, outer: &HashSet<String>) {
        let ends_binders = c == ',' || c == '↦' || masked[at..].starts_with("=>");
        if self.binding {
            // A comma or an arrow ends the list; so does a predicate such as `∈`, whose comma
            // is still to come.
            self.bind();
            self.binding = false;
            self.awaiting_comma = !ends_binders;
        } else if c == ',' && self.awaiting_comma {
            self.awaiting_comma = false;
        } else if c == ',' {
            // A comma that belongs to no binder separates terms, as in `(fun n => n, n)`:
            // what the first one bound is no longer bound.
            self.scope = outer.clone();
        }
    }

    /// Reads what stands between `⟨` and `⟩`: an anonymous constructor, each field of which
    /// is a term of its own, or after binder notation a pattern, as in `fun ⟨a, b⟩ => …`,
    /// which binds its names and mentions none.
    fn angle(&mut self, inner: &str) -> HashSet<String> {
        if self.binding {
            let masked = mask_strings(inner);
            self.introduced
                .extend(identifiers(&masked).into_iter().map(String::from));
            return HashSet::new();
        }
        free_names(inner, &self.scope)
    }
}

/// The names a term mentions without binding them itself, and for a dotted one also its
/// first component.
///
/// Binder notation (`∀`, `∃`, `fun`, `∑` and the like) and set-builder notation bind names
/// from where they are introduced to the end of the term they stand in: the bracketed region,
/// or the next comma that separates terms. So in `n = n ∧ (∀ n : Nat, n = n)` the first two
/// `n` are free and the last two are not, and in `(fun n => n, n)` the last one is free. A
/// binder's own type is read before its name is bound, so `∀ (n : Fin n), …` mentions the
/// outer `n`. A type ascription such as `(n : Nat)` binds nothing. `bound` holds the names
/// already bound where the term stands.
pub fn free_names(text: &str, bound: &HashSet<String>) -> HashSet<String> {
    let masked = mask_strings(text);
    let mut free = HashSet::new();
    let mut scan = Scan {
        scope: bound.clone(),
        introduced: Vec::new(),
        binding: false,
        awaiting_comma: false,
    };
    let mut at = 0;
    while let Some(c) = char_at(&masked, at) {
        if OPENING.contains(&c) {
            let end = closing(&masked, at);
            let inner = &text[at + c.len_utf8()..end];
            free.extend(group(inner, c, scan.binding, &mut scan.scope));
            at = after(&masked, end);
        } else if let Some(end) = binder_notation_end(&masked, at) {
            scan.binding = true;
            at = end;
        } else if let Some(end) = identifier_end(&masked, at) {
            let name = masked[at..end].trim_end_matches('.');
            if scan.binding {
                scan.introduced.push(name.to_string());
            } else if !scan.scope.contains(head(name)) {
                free.insert(name.to_string());
                free.insert(head(name).to_string());
            }
            at = end;
        } else if c == '⟨' {
            let end = pattern_end(&masked, at);
            free.extend(scan.angle(&text[at + c.len_utf8()..end]));
            at = after(&masked, end);
        } else if scan.binding && c == ':' {
            // `∀ n : Fin n, …`: the type is read before `n` is bound.
            let end = binder_type_end(&masked, at + 1);
            free.extend(free_names(&text[at + 1..end], &scan.scope));
            scan.bind();
            at = end;
        } else {
            if !is_space(c) {
                scan.punctuation(&masked, at, c, bound);
            }
            at += c.len_utf8();
        }
    }
    free
}
