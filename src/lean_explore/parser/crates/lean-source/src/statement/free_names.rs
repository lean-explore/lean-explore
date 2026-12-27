//! The names a piece of Lean source mentions without binding them.
//!
//! Nothing is elaborated: the text is read with the binding rules of the notations Lean
//! code commonly uses. `∀ i, f i` does not mention a section variable `i`.

use super::binders::{is_closing, is_opening, split_binder};
use super::text::{
    char_at, cut, first_component, identifier_end, identifiers, mask_strings, words,
};
use super::unicode::{is_space, is_word};

/// Brackets nested deeper than this are not read: no written statement is.
const MAX_DEPTH: usize = 400;

/// Finds the end of binder notation at an offset: names up to a comma or an arrow are bound.
fn notation_end(masked: &str, at: usize, c: char) -> Option<usize> {
    let end = at + c.len_utf8();
    match c {
        '∃' if masked[end..].starts_with('!') => Some(end + 1),
        '∀' | '∃' | 'λ' | '∑' | '∏' | '⨆' | '⨅' | '⋃' | '⋂' | 'Π' | 'Σ' => {
            Some(end)
        }
        'f' if masked[at..].starts_with("fun") => {
            let before = masked[..at].chars().next_back();
            let after = masked[at + 3..].chars().next();
            (!before.is_some_and(is_word) && !after.is_some_and(is_word)).then_some(at + 3)
        }
        _ => None,
    }
}

/// Finds the first offset from `from` on where `ends` holds, given the depth of brackets
/// with that character counted; the end of the text if there is none.
fn find_at_depth(
    masked: &str,
    from: usize,
    step: impl Fn(char) -> i32,
    ends: impl Fn(char, usize, i32) -> bool,
) -> usize {
    let mut depth = 0;
    for (offset, c) in masked[from.min(masked.len())..].char_indices() {
        depth += step(c);
        if ends(c, from + offset, depth) {
            return from + offset;
        }
    }
    masked.len()
}

fn bracket_step(c: char) -> i32 {
    i32::from(is_opening(c)) - i32::from(is_closing(c))
}

fn angle_step(c: char) -> i32 {
    i32::from(c == '⟨') - i32::from(c == '⟩')
}

fn ends_binders(masked: &str, at: usize, c: char) -> bool {
    c == ',' || c == '↦' || masked[at..].starts_with("=>")
}

/// Finds where a binder's type ends: a comma or an arrow outside brackets.
fn binder_type_end(masked: &str, from: usize) -> usize {
    let step = |c| bracket_step(c) + angle_step(c);
    find_at_depth(masked, from, step, |c, at, depth| {
        depth == 0 && step(c) == 0 && ends_binders(masked, at, c)
    })
}

/// Finds the `|` of set-builder notation, `{x : α | p x}`.
fn set_builder_bar(inner: &str) -> Option<usize> {
    let masked = mask_strings(inner);
    let bytes = masked.as_bytes();
    let bar = find_at_depth(&masked, 0, bracket_step, |c, at, depth| {
        let doubled = bytes.get(at + 1) == Some(&b'|') || at > 0 && bytes[at - 1] == b'|';
        c == '|' && depth == 0 && !doubled
    });
    (bar < masked.len()).then_some(bar)
}

/// Where the reading of one bracketed region stands.
struct Scan<'a> {
    /// Names bound at this point.
    scope: Vec<&'a str>,
    /// Names of the binder list being read, not yet bound.
    introduced: Vec<&'a str>,
    /// Whether a binder list is being read.
    binding: bool,
    /// Whether a list that a predicate ended, as in `∑ i ∈ s, …`, still has its comma to
    /// come.
    awaiting_comma: bool,
}

impl<'a> Scan<'a> {
    fn bind(&mut self) {
        self.scope.append(&mut self.introduced);
    }

    /// Handles a character that is neither a name, a bracket nor a space.
    fn punctuation(&mut self, c: char, ends_binders: bool, outer: &[&'a str]) {
        if self.binding {
            // A comma or an arrow ends the list, and so does a predicate such as `∈`.
            self.bind();
            self.binding = false;
            self.awaiting_comma = !ends_binders;
        } else if c == ',' && self.awaiting_comma {
            self.awaiting_comma = false;
        } else if c == ',' {
            // This comma separates terms: what the first one bound is no longer bound.
            self.scope.clear();
            self.scope.extend_from_slice(outer);
        }
    }
}

/// Reports the names a term mentions without binding them itself, each identifier with its
/// first component.
///
/// Binder notation and set-builder notation bind names to the end of the term they stand
/// in: the bracketed region, or the next comma that separates terms. A binder's own type is
/// read before its name is bound. `bound` are the names bound where the term stands.
pub fn free_names<'a>(text: &'a str, bound: &[&'a str], found: &mut dyn FnMut(&'a str)) {
    read_term(text, bound, found, 0);
}

fn read_term<'a>(text: &'a str, bound: &[&'a str], found: &mut dyn FnMut(&'a str), depth: usize) {
    if text.is_empty() || depth > MAX_DEPTH {
        return;
    }
    let masked = mask_strings(text);
    let mut scan = Scan {
        scope: bound.to_vec(),
        introduced: Vec::new(),
        binding: false,
        awaiting_comma: false,
    };
    let mut at = 0;
    while let Some(c) = char_at(&masked, at) {
        let next = at + c.len_utf8();
        if is_opening(c) {
            let end = find_at_depth(&masked, at, bracket_step, |c, _, depth| {
                is_closing(c) && depth == 0
            });
            read_group(cut(text, next, end), c, &mut scan, found, depth + 1);
            at = after(&masked, end);
        } else if let Some(end) = notation_end(&masked, at, c) {
            scan.binding = true;
            at = end;
        } else if let Some(end) = identifier_end(&masked, at) {
            let name = cut(text, at, end).trim_end_matches('.');
            let first = first_component(name);
            if scan.binding {
                scan.introduced.push(name);
            } else if !scan.scope.contains(&first) {
                found(name);
                found(first);
            }
            at = end;
        } else if c == '⟨' {
            let end = find_at_depth(&masked, at, angle_step, |_, _, depth| depth == 0);
            let inner = cut(text, next, end);
            if scan.binding {
                // A pattern, as in `fun ⟨a, b⟩ => …`, binds its names.
                identifiers(inner, |name| scan.introduced.push(name));
            } else {
                read_term(inner, &scan.scope, found, depth + 1);
            }
            at = after(&masked, end);
        } else if scan.binding && c == ':' {
            // `∀ n : Fin n, …`: the type is read before `n` is bound.
            let end = binder_type_end(&masked, next);
            read_term(cut(text, next, end), &scan.scope, found, depth + 1);
            scan.bind();
            at = end;
        } else {
            if !is_space(c) {
                scan.punctuation(c, ends_binders(&masked, at, c), bound);
            }
            at = next;
        }
    }
}

/// The offset after the character at `at`.
fn after(text: &str, at: usize) -> usize {
    at + char_at(text, at).map_or(1, char::len_utf8)
}

/// Reads a bracketed group. After binder notation, as in `∀ (x : α)`, it binds its names.
fn read_group<'a>(
    inner: &'a str,
    bracket: char,
    scan: &mut Scan<'a>,
    found: &mut dyn FnMut(&'a str),
    depth: usize,
) {
    if scan.binding {
        let (names, type_) = split_binder(inner);
        if !names.is_empty() {
            // `∀ i j (h : i ≤ j), …`: the names before the group are bound in its type.
            scan.bind();
            read_term(type_, &scan.scope, found, depth);
            scan.scope.extend(names);
            return;
        }
    }
    let bar = (bracket == '{').then(|| set_builder_bar(inner)).flatten();
    let Some(bar) = bar else {
        return read_term(inner, &scan.scope, found, depth);
    };
    let (mut names, mut type_) = split_binder(&inner[..bar]);
    if names.is_empty() {
        (names, type_) = (words(&inner[..bar]).collect(), "");
    }
    read_term(type_, &scan.scope, found, depth);
    names.extend_from_slice(&scan.scope);
    read_term(&inner[bar + 1..], &names, found, depth);
}

#[cfg(test)]
mod tests {
    use super::free_names;
    use std::collections::BTreeSet;

    fn check(text: &str, bound: &[&str], expected: &[&str]) {
        let mut found = BTreeSet::new();
        free_names(text, bound, &mut |name| {
            found.insert(name.to_owned());
        });
        let expected: BTreeSet<String> = expected.iter().map(|name| name.to_string()).collect();
        assert_eq!(found, expected, "{text}");
    }

    #[test]
    fn binder_notation_binds_to_the_end_of_its_region() {
        let text = "∀ i j, f i = g j ∧ ∃ (k : ι) {l m : κ}, k = l ∧ ∑ x ∈ s, fun y ↦ y x";
        check(text, &[], &["f", "g", "ι", "κ", "s"]);
        check("n = n ∧ (∀ n : Nat, n = n)", &[], &["n", "Nat"]);
        check("∀ (n : Fin n), n = n", &[], &["Fin", "n"]);
        check("∀ n : Fin n, n = m", &[], &["Fin", "n", "m"]);
        check("∃ k : Fin m", &[], &["Fin", "m"]);
        check("∀ i j (h : i ≤ k j), G h", &[], &["k", "G"]);
        check("(n : Nat) = n", &[], &["n", "Nat"]);
        check(
            "∀ n : Fin (f n, g), n = m",
            &[],
            &["Fin", "f", "n", "g", "m"],
        );
    }

    #[test]
    fn binding_ends_with_the_term() {
        check("(fun n => n, n)", &[], &["n"]);
        check("fun x : Nat ↦ x + y", &[], &["Nat", "y"]);
        check("∑ i ∈ s, f i", &[], &["s", "f"]);
        check("∀ x y, ∃ z, x = y ∧ z = w", &[], &["w"]);
        check("funny fun' x", &[], &["funny", "x"]);
    }

    #[test]
    fn set_builders_constructors_and_patterns() {
        check("{x : α | p x} = {y | q y z}", &[], &["α", "p", "q", "z"]);
        check("{a, b} ∪ {c || d}", &[], &["a", "b", "c", "d"]);
        check("{x : (α | β) | p (x | y)}", &[], &["α", "β", "p", "y"]);
        check("∃ x, ⟨x, h x⟩ = y", &[], &["h", "y"]);
        check("fun ⟨a, b⟩ => a + b + c", &[], &["c"]);
        check("⟨fun n => n, n⟩", &[], &["n"]);
        check("∀ p : (α × ⟨β, γ⟩), p = q", &[], &["α", "β", "γ", "q"]);
    }

    #[test]
    fn fields_strings_digits_and_unclosed_brackets() {
        check("e.symm x + y.1", &["e"], &["x", "y.1", "y"]);
        check(
            "e.symm x₁ = 𝕜 + α' + 𝟙 + 2",
            &[],
            &["e.symm", "e", "x₁", "𝕜", "α'"],
        );
        check("g \"∀ x, y\" w", &[], &["g", "w"]);
        check("f (a", &[], &["f", "a"]);
        check("fun ⟨a, b", &[], &[]);
    }
}
