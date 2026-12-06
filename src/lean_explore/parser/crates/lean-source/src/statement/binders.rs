//! Binder groups of `variable` commands and signatures.
//!
//! A `variable` command is read as a list of bracketed binder groups, which is how Mathlib
//! and most Lean code write it. Nothing is elaborated: a group is split at its top-level
//! colon into names and type.

use super::names::{binder_names, free_names};
use super::text::{
    char_at, is_space, is_word, mask_strings, push_collapsed, string_literals, strip, words,
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

/// The brackets that open a binder group.
pub const OPENING: [char; 4] = ['(', '[', '{', '⦃'];
/// The brackets that close a binder group, in the order of [`OPENING`].
pub const CLOSING: [char; 4] = [')', ']', '}', '⦄'];

/// Source of [`Binder::key`].
static NEXT_KEY: AtomicU64 = AtomicU64::new(0);

/// One bracketed group of a `variable` command.
///
/// `names` is empty for an anonymous instance such as `[Group G]`. `type_` is empty for a
/// group that states no type: `variable {M}` introduces `M` without one, and `variable (R)`
/// after `{R : Type*}` only makes `R` explicit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binder {
    pub names: Vec<String>,
    pub type_: String,
    /// The opening bracket, one of [`OPENING`].
    pub bracket: char,
    /// Identity of the group this binder comes from. Copies made by [`merge_binders`] keep
    /// it, so `omit` can name one binder among several of the same type.
    pub key: u64,
}

impl Binder {
    /// A binder with a fresh key.
    pub fn new(names: Vec<String>, type_: String, bracket: char) -> Self {
        let key = NEXT_KEY.fetch_add(1, Ordering::Relaxed);
        Binder {
            names,
            type_,
            bracket,
            key,
        }
    }

    /// Whether the binder is an instance argument, `[...]`.
    pub fn is_instance(&self) -> bool {
        self.bracket == '['
    }

    /// The closing bracket.
    pub fn closing(&self) -> char {
        OPENING
            .iter()
            .position(|&open| open == self.bracket)
            .map_or(')', |index| CLOSING[index])
    }

    /// Appends the binder to `out` as Lean source.
    pub fn render(&self, out: &mut String) {
        out.push(self.bracket);
        let names = self.names.join(" ");
        if !names.is_empty() && !self.type_.is_empty() {
            out.push_str(&names);
            out.push_str(" : ");
            out.push_str(&self.type_);
        } else if names.is_empty() {
            out.push_str(&self.type_);
        } else {
            out.push_str(&names);
        }
        out.push(self.closing());
    }
}

/// Writes binders as Lean source, separated by spaces.
pub fn render_binders(binders: &[Binder]) -> String {
    let mut out = String::new();
    for (index, binder) in binders.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        binder.render(&mut out);
    }
    out
}

/// The top-level bracketed groups of a binder list such as `{α : Type*} [Group α] (a b : α)`:
/// the opening bracket and the text between the brackets of each. A closing bracket outside
/// every group is ignored.
pub fn binder_groups(text: &str) -> Vec<(char, &str)> {
    let masked = mask_strings(text);
    let mut groups = Vec::new();
    let mut depth = 0usize;
    let mut start = (0, '(');
    for (at, c) in masked.char_indices() {
        if OPENING.contains(&c) {
            if depth == 0 {
                start = (at, c);
            }
            depth += 1;
        } else if CLOSING.contains(&c) && depth > 0 {
            depth -= 1;
            if depth == 0 {
                let (open_at, open) = start;
                groups.push((open, &text[open_at + open.len_utf8()..at]));
            }
        }
    }
    groups
}

/// Separates the names of a binder group from its type: the words before the top-level colon
/// and the text after it. A colon inside brackets, or of a `:=`, does not split. A group
/// without such a colon has no names; its text is returned as the type. So does a group
/// whose words before the colon are not all names: `[∀ i : ι, Fintype (β i)]` is an
/// anonymous instance whose type binds `i`.
pub fn split_binder(inner: &str) -> (Vec<&str>, &str) {
    match top_level_colon(inner) {
        Some(at) if binder_names(&inner[..at]).is_some() => {
            (words(&inner[..at]).collect(), strip(&inner[at + 1..]))
        }
        _ => (Vec::new(), strip(inner)),
    }
}

/// The byte offset of the top-level colon of a group, not one of a `:=`, if there is one.
pub(super) fn top_level_colon(inner: &str) -> Option<usize> {
    let masked = mask_strings(inner);
    let mut depth = 0i64;
    for (at, c) in masked.char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
        } else if c == ':' && depth == 0 && !inner[at + 1..].starts_with('=') {
            return Some(at);
        }
    }
    None
}

/// Separates a binder's default from what precedes it, at the top-level `:=`. A default value,
/// as in `(n : ℕ := 0)`, is a term the binder's type contains. A tactic, as in
/// `(h : p := by simp)`, is kept as syntax and elaborated only where the argument is
/// omitted, so it mentions nothing and is returned as empty.
pub fn split_default(text: &str) -> (&str, &str) {
    let masked = mask_strings(text);
    let mut depth = 0i64;
    for (at, c) in masked.char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
        } else if c == ':' && depth == 0 && masked[at + 1..].starts_with('=') {
            let default = &text[at + 2..];
            let tactic = words(default).next() == Some("by");
            return (&text[..at], if tactic { "" } else { default });
        }
    }
    (text, "")
}

/// The binder groups of a `variable` command or a signature, without the keyword. A group
/// without a colon is an anonymous instance when it is bracketed with `[]`, and otherwise a
/// list of names without a type.
pub fn parse_binders(text: &str) -> Vec<Binder> {
    binder_groups(text)
        .into_iter()
        .map(|(bracket, inner)| {
            let (names, type_) = split_binder(inner);
            if names.is_empty() && bracket != '[' {
                Binder::new(
                    words(inner).map(String::from).collect(),
                    String::new(),
                    bracket,
                )
            } else {
                let names = names.into_iter().map(String::from).collect();
                Binder::new(names, type_.to_string(), bracket)
            }
        })
        .collect()
}

/// `text` with runs of whitespace collapsed to one space and the ends stripped, to compare
/// two ways of writing a type. Whitespace inside a string literal is part of the type.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    for (start, end) in string_literals(text) {
        push_collapsed(&mut out, &text[copied..start]);
        out.push_str(&text[start..end]);
        copied = end;
    }
    push_collapsed(&mut out, &text[copied..]);
    strip(&out).to_string()
}

/// The end of a single name in parentheses at `at`, which groups nothing, with the span of
/// the name: `(` and spaces, then names, dots, primes and `«»`-escaped parts, then spaces and
/// `)`.
fn atom_in_parentheses(key: &str, at: usize) -> Option<(usize, usize, usize)> {
    let skip_spaces = |mut i: usize| {
        while let Some(c) = char_at(key, i).filter(|&c| is_space(c)) {
            i += c.len_utf8();
        }
        i
    };
    let start = skip_spaces(at + 1);
    let mut i = start;
    while let Some(c) = char_at(key, i) {
        if c == '«' {
            match key[i + c.len_utf8()..].find('»') {
                Some(found) => i += c.len_utf8() + found + '»'.len_utf8(),
                None => break,
            }
        } else if is_word(c) || c == '.' || c == '\'' {
            i += c.len_utf8();
        } else {
            break;
        }
    }
    if i == start {
        return None;
    }
    let end = skip_spaces(i);
    key[end..].starts_with(')').then_some((start, i, end + 1))
}

/// `key` with every single name in parentheses replaced by the name.
fn unwrap_atoms(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    let mut copied = 0;
    let mut at = 0;
    while let Some(c) = char_at(key, at) {
        if c == '('
            && let Some((start, end, after)) = atom_in_parentheses(key, at)
        {
            out.push_str(&key[copied..at]);
            out.push_str(&key[start..end]);
            copied = after;
            at = after;
            continue;
        }
        at += c.len_utf8();
    }
    out.push_str(&key[copied..]);
    out
}

/// The `(` of the parenthesised group that ends `text`.
fn trailing_group(text: &str) -> Option<usize> {
    let mut depth = 0i64;
    for (at, c) in text.char_indices().rev() {
        depth += i64::from(c == ')') - i64::from(c == '(');
        if depth == 0 {
            return Some(at);
        }
    }
    None
}

/// Whether binder notation (`fun`, `λ`, `∀`, `∃`) starts `text`, after whitespace.
fn starts_binder_notation(text: &str) -> bool {
    let text = text.trim_start_matches(is_space);
    if let Some(rest) = text.strip_prefix("fun") {
        return !rest.chars().next().is_some_and(is_word);
    }
    text.starts_with(['λ', '∀', '∃'])
}

/// A type reduced to what two spellings of it share.
///
/// Parentheses that group nothing are dropped: around the whole type, around a single name,
/// as in `Inhabited (α)`, and around a final argument that binder notation opens, as in
/// `DecidablePred (fun x ↦ p x)`, which Lean also reads without them. Other parentheses are
/// part of the type, and so is everything inside a string literal.
pub fn type_key(text: &str) -> String {
    let normalized = normalize(text);
    let mut literals = Vec::new();
    let mut key = String::with_capacity(normalized.len());
    let mut copied = 0;
    for (start, end) in string_literals(&normalized) {
        key.push_str(&normalized[copied..start]);
        key.push('\0');
        key.push_str(&literals.len().to_string());
        key.push('\0');
        literals.push(&normalized[start..end]);
        copied = end;
    }
    key.push_str(&normalized[copied..]);
    loop {
        let previous = key.clone();
        key = strip(&unwrap_atoms(&key)).to_string();
        if key.ends_with(')')
            && let Some(opening) = trailing_group(&key)
            && (opening == 0 || starts_binder_notation(&key[opening + 1..]))
        {
            key = format!("{}{}", &key[..opening], &key[opening + 1..key.len() - 1]);
        }
        if key == previous {
            break;
        }
    }
    let mut collapsed = String::with_capacity(key.len());
    push_collapsed(&mut collapsed, &key);
    restore_literals(strip(&collapsed), &literals)
}

/// Puts the string literals that [`type_key`] set aside back in place of their markers.
fn restore_literals(key: &str, literals: &[&str]) -> String {
    let mut out = String::with_capacity(key.len());
    let mut rest = key;
    while let Some(open) = rest.find('\0') {
        let after = &rest[open + 1..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        let literal = after[digits..]
            .starts_with('\0')
            .then(|| after[..digits].parse::<usize>().ok())
            .flatten()
            .and_then(|index| literals.get(index));
        match literal {
            Some(literal) if digits > 0 => {
                out.push_str(&rest[..open]);
                out.push_str(literal);
                rest = &after[digits + 1..];
            }
            _ => {
                out.push_str(&rest[..open + 1]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The variables in force after a sequence of `variable` binders, in the order the file
/// declares them.
///
/// A name declared again with a type replaces its earlier declaration; a name listed again
/// without a type keeps its type and position and takes the new bracket; a name listed
/// without a type for the first time is a new variable. Instances are kept as declared,
/// except that an instance about a name declared again is dropped: it is about the earlier
/// variable, which the name no longer refers to, so no declaration can use it. After
/// `variable {R} [CommRing R]` and `variable {R : Type*} [Field R]`, only `[Field R]` is
/// about the `R` in force.
pub fn merge_binders<'b>(declared: impl IntoIterator<Item = &'b Binder>) -> Vec<Binder> {
    let mut merged: Vec<Binder> = Vec::new();
    for binder in declared {
        if binder.is_instance() {
            merged.push(binder.clone());
        } else if !binder.type_.is_empty() {
            let mut redeclared = false;
            for existing in merged.iter_mut().filter(|b| !b.is_instance()) {
                let before = existing.names.len();
                existing.names.retain(|name| !binder.names.contains(name));
                redeclared |= existing.names.len() < before;
            }
            merged.retain(|b| {
                if !b.is_instance() {
                    return !b.names.is_empty();
                }
                !redeclared || {
                    let about = free_names(&b.type_, &HashSet::new());
                    !binder.names.iter().any(|name| about.contains(name))
                }
            });
            // Of two names that are the same, as in `{𝕜 E F F : Type*}`, the second hides
            // the first.
            let mut binder = binder.clone();
            let mut seen = HashSet::new();
            let mut names: Vec<String> = binder
                .names
                .drain(..)
                .rev()
                .filter(|name| seen.insert(name.clone()))
                .collect();
            names.reverse();
            binder.names = names;
            merged.push(binder);
        } else {
            rebracket(&mut merged, binder);
        }
    }
    merged
}

/// Applies a binder without a type: changes the bracket of the names it lists, and adds
/// those that are not declared yet as new variables.
fn rebracket(merged: &mut Vec<Binder>, update: &Binder) {
    let mut known: HashSet<String> = HashSet::new();
    let mut position = 0;
    while position < merged.len() {
        let existing = &mut merged[position];
        position += 1;
        if existing.is_instance() {
            continue;
        }
        known.extend(existing.names.iter().cloned());
        let (moved, kept): (Vec<String>, Vec<String>) = existing
            .names
            .iter()
            .cloned()
            .partition(|name| update.names.contains(name));
        if moved.is_empty() {
            continue;
        }
        if kept.is_empty() {
            existing.bracket = update.bracket;
        } else {
            existing.names = kept;
            let split = Binder {
                names: moved,
                type_: existing.type_.clone(),
                bracket: update.bracket,
                key: existing.key,
            };
            merged.insert(position, split);
            position += 1;
        }
    }
    let fresh: Vec<String> = update
        .names
        .iter()
        .filter(|name| !known.contains(*name))
        .cloned()
        .collect();
    if !fresh.is_empty() {
        merged.push(Binder {
            names: fresh,
            type_: String::new(),
            bracket: update.bracket,
            key: update.key,
        });
    }
}
