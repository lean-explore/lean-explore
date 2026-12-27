//! The bracketed binder groups of `variable` commands and signatures.

use super::text::{cut, mask_strings, strip, words};
use std::rc::Rc;

pub fn is_opening(c: char) -> bool {
    matches!(c, '(' | '[' | '{' | '⦃')
}

pub fn is_closing(c: char) -> bool {
    matches!(c, ')' | ']' | '}' | '⦄')
}

/// One group of a `variable` command. An anonymous instance has no names, and a group
/// that states no type, as `variable (R)` after `{R : Type*}`, has an empty one.
#[derive(Clone, Debug)]
pub struct Binder {
    pub names: Vec<String>,
    pub type_: Rc<str>,
    pub bracket: char,
    /// Which declared group this comes from, growing in the order of declaration. It
    /// survives the splitting that merging does.
    pub key: u32,
}

impl Binder {
    pub fn is_instance(&self) -> bool {
        self.bracket == '['
    }

    /// The binder as Lean source.
    pub fn render(&self) -> String {
        let closing = match self.bracket {
            '(' => ')',
            '[' => ']',
            '{' => '}',
            _ => '⦄',
        };
        let names = self.names.join(" ");
        let inner = match (names.is_empty(), self.type_.is_empty()) {
            (false, false) => format!("{names} : {}", self.type_),
            (false, true) => names,
            (true, _) => self.type_.to_string(),
        };
        format!("{}{inner}{closing}", self.bracket)
    }
}

/// The top-level groups of a binder list: the opening bracket and the text inside.
pub fn binder_groups(text: &str) -> Vec<(char, &str)> {
    let mut groups = Vec::new();
    let mut depth = 0;
    let (mut bracket, mut start) = ('(', 0);
    for (at, c) in mask_strings(text).char_indices() {
        if is_opening(c) {
            if depth == 0 {
                (bracket, start) = (c, at + c.len_utf8());
            }
            depth += 1;
        } else if is_closing(c) && depth > 0 {
            depth -= 1;
            if depth == 0 {
                groups.push((bracket, cut(text, start, at)));
            }
        }
    }
    groups
}

/// Finds the first colon outside brackets that `accept`s what follows it.
fn top_level_colon(text: &str, accept: impl Fn(bool) -> bool) -> Option<usize> {
    let masked = mask_strings(text);
    let mut depth = 0;
    for (at, c) in masked.char_indices() {
        if is_opening(c) {
            depth += 1;
        } else if is_closing(c) {
            depth -= 1;
        } else if c == ':' && depth == 0 && accept(masked.as_bytes().get(at + 1) == Some(&b'=')) {
            return Some(at);
        }
    }
    None
}

/// Separates the names of a group from its type. A group without a colon has no names, and
/// neither has one whose colon belongs to its type, as in `[∀ i : ι, Group (G i)]`.
pub fn split_binder(inner: &str) -> (Vec<&str>, &str) {
    let starts_notation = |word: &str| word == "fun" || word.starts_with(['∀', '∃', 'Π', 'λ']);
    match top_level_colon(inner, |assigns| !assigns) {
        Some(at) if !words(&inner[..at]).any(starts_notation) => {
            (words(&inner[..at]).collect(), strip(&inner[at + 1..]))
        }
        _ => (Vec::new(), strip(inner)),
    }
}

/// Separates a signature's binders from the type after its colon.
pub fn split_signature(signature: &str) -> (&str, &str) {
    match top_level_colon(signature, |_| true) {
        Some(at) if signature.as_bytes().get(at + 1) == Some(&b'=') => (&signature[..at], ""),
        Some(at) => (&signature[..at], &signature[at + 1..]),
        None => (signature, ""),
    }
}

/// Reads the groups of a `variable` command, numbering them from `next_key` on.
pub fn parse_binders(text: &str, next_key: &mut u32) -> Vec<Binder> {
    let mut binders = Vec::new();
    for (bracket, inner) in binder_groups(text) {
        let (mut names, mut type_) = split_binder(inner);
        if names.is_empty() && bracket != '[' {
            (names, type_) = (words(inner).collect(), "");
        }
        binders.push(Binder {
            names: names.into_iter().map(str::to_owned).collect(),
            type_: type_.into(),
            bracket,
            key: *next_key,
        });
        *next_key += 1;
    }
    binders
}

/// Adds a binder to those in force. A name declared again with a type replaces its earlier
/// declaration; one listed again without a type keeps its type and place and takes the new
/// bracket.
pub fn declare(merged: &mut Vec<Rc<Binder>>, binder: Binder) {
    if binder.is_instance() {
        return merged.push(Rc::new(binder));
    }
    if binder.type_.is_empty() {
        return rebracket(merged, &binder);
    }
    merged.retain_mut(|existing| {
        if existing.is_instance() {
            return true;
        }
        if existing
            .names
            .iter()
            .any(|name| binder.names.contains(name))
        {
            let existing = Rc::make_mut(existing);
            existing.names.retain(|name| !binder.names.contains(name));
        }
        !existing.names.is_empty()
    });
    merged.push(Rc::new(binder));
}

/// Applies a group without a type: changes brackets, or adds new variables.
fn rebracket(merged: &mut Vec<Rc<Binder>>, update: &Binder) {
    let mut fresh = update.names.clone();
    let mut at = 0;
    while at < merged.len() {
        let shared = &mut merged[at];
        at += 1;
        if shared.is_instance() || !shared.names.iter().any(|name| update.names.contains(name)) {
            continue;
        }
        let existing = Rc::make_mut(shared);
        fresh.retain(|name| !existing.names.contains(name));
        let (moved, kept): (Vec<String>, Vec<String>) = existing
            .names
            .iter()
            .cloned()
            .partition(|name| update.names.contains(name));
        if kept.is_empty() {
            existing.bracket = update.bracket;
            continue;
        }
        existing.names = kept;
        let split = Binder {
            names: moved,
            type_: existing.type_.clone(),
            bracket: update.bracket,
            key: existing.key,
        };
        merged.insert(at, Rc::new(split));
        at += 1;
    }
    if !fresh.is_empty() {
        merged.push(Rc::new(Binder {
            names: fresh,
            ..update.clone()
        }));
    }
}
