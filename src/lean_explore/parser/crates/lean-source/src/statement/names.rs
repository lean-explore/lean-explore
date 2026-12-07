//! The names a piece of Lean source mentions without binding them.
//!
//! Whether a declaration uses a section variable depends on whether its statement mentions
//! the variable's name freely. `∀ i, f i` does not mention a section variable `i`: the
//! binder introduces its own. Nothing is elaborated; the text is read with the binding rules
//! of the notations Lean code commonly uses.

use super::binders::{CLOSING, OPENING, split_binder, top_level_colon};
use super::text::{char_at, char_before, code_text, is_space, words};
use crate::chars::starts_ident;
use crate::lexer::ident_end;
use std::collections::HashSet;

/// The end of the identifier that starts at `at`, read as Lean reads it (`isIdFirst` and
/// `isIdRest` in `Init/Meta/Defs.lean`): an ASCII letter, `_`, a letter-like character or a
/// `«»`-escaped part, then those, digits, `'`, `!`, `?` and subscripts, with more components
/// after a dot. Modifier letters and superscripts are not part of it: `Aᵒᵖ` is `A` followed
/// by the notation `ᵒᵖ`.
fn identifier_end(code: &str, at: usize) -> Option<usize> {
    let bytes = code.as_bytes();
    starts_ident(bytes, at).then(|| ident_end(bytes, at))
}

/// Binder notations other than `fun`, longest first where one begins another. Some are a
/// symbol with a suffix, which is part of the notation's token: `∀ᶠ x in l, p x` (filters),
/// `∀ᵐ x ∂μ, p x` (almost everywhere), `∏ᶠ i, f i` (finite products), `∑' i, f i` (infinite
/// sums), `∫⁻ x, f x ∂μ` (lower integrals), `Π₀ i, β i` (finitely supported functions), `Πʳ`
/// (restricted products), `Πₗ` and `Σₗ` (lexicographic orders), `∃ᵉ` and `∀ᵉ` (extended
/// binders). A suffix not listed is not part of the notation: `⋃₀ S` is a union of sets and
/// binds nothing.
const BINDER_NOTATIONS: [&str; 41] = [
    "Σₗ'", "∀ᶠ", "∀ᵐ", "∀ᵉ", "∀ᵇ", "∀*", "∃ᶠ", "∃ᵐ", "∃ᵉ", "∃ᵇ", "∃!", "∏ᶠ", "∑ᶠ", "∑'", "∏'",
    "Σ'", "Π₀", "Πʳ", "Πₗ", "Σₗ", "∫ᵛ", "∫ᶜ", "∫⁻", "⨍⁻", "∀", "∃", "λ", "∑", "∏", "⨆", "⨅", "⋃",
    "⋂", "Π", "Σ", "∫", "⨍", "∮", "∯", "⨁", "⨂",
];

/// The end of the binder notation that starts at `at`, after which the names up to a comma
/// or an arrow are bound: `fun` and the [`BINDER_NOTATIONS`].
fn binder_notation_end(code: &str, at: usize) -> Option<usize> {
    let rest = &code[at..];
    if rest.starts_with("fun") && identifier_end(code, at) == Some(at + 3) {
        return Some(at + 3);
    }
    BINDER_NOTATIONS
        .iter()
        .find(|notation| rest.starts_with(*notation))
        .map(|notation| at + notation.len())
}

/// The identifiers of code text, as written.
fn identifiers(code: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut at = 0;
    while let Some(c) = char_at(code, at) {
        match identifier_end(code, at) {
            Some(end) => {
                found.push(&code[at..end]);
                at = end;
            }
            None => at += c.len_utf8(),
        }
    }
    found
}

/// The names of a binder group written without a type, as in `(x n)` or `{β}`: every word an
/// identifier or `_`. `None` when the text holds anything else, or nothing.
pub fn binder_names(text: &str) -> Option<Vec<String>> {
    let names: Vec<String> = words(text).map(String::from).collect();
    let valid = |name: &String| name == "_" || identifier_end(name, 0) == Some(name.len());
    (!names.is_empty() && names.iter().all(valid)).then_some(names)
}

/// The first component of a dotted name.
fn head(name: &str) -> &str {
    name.split('.').next().unwrap_or(name)
}

/// The identifiers a piece of Lean source mentions outside comments and string literals, and
/// for a dotted one such as `e.symm` also its first component, since that is the variable a
/// field is accessed on.
pub fn mentioned_names(text: &str) -> HashSet<String> {
    let code = code_text(text);
    let mut names = HashSet::new();
    for identifier in identifiers(&code) {
        names.insert(identifier.to_string());
        names.insert(head(identifier).to_string());
    }
    names
}

/// The byte offset of the bracket that closes the one at `at`, or the end of the text.
fn closing(code: &str, at: usize) -> usize {
    let mut depth = 0i64;
    for (offset, c) in code[at..].char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
            if depth == 0 {
                return at + offset;
            }
        }
    }
    code.len()
}

/// Where a binder's type ends: a comma, an arrow or a `:=` outside brackets, or the end of
/// the text. Binder notation inside the type takes the next comma or arrow for its own, as in
/// `have h : ∀ x, p x := …`.
fn binder_type_end(code: &str, at: usize) -> usize {
    let mut depth = 0i64;
    let mut inner_binders = 0usize;
    let mut i = at;
    while let Some(c) = char_at(code, i) {
        let rest = &code[i..];
        if let Some(end) = identifier_end(code, i) {
            if depth == 0 && &code[i..end] == "fun" {
                inner_binders += 1;
            }
            i = end;
            continue;
        }
        if depth == 0
            && let Some(end) = binder_notation_end(code, i)
        {
            inner_binders += 1;
            i = end;
            continue;
        }
        if OPENING.contains(&c) || c == '⟨' {
            depth += 1;
        } else if CLOSING.contains(&c) || c == '⟩' {
            depth -= 1;
        } else if depth == 0 && rest.starts_with(":=") {
            return i;
        } else if depth == 0 && (c == ',' || c == '↦' || rest.starts_with("=>")) {
            if inner_binders == 0 {
                return i;
            }
            inner_binders -= 1;
        }
        i += c.len_utf8();
    }
    code.len()
}

/// The byte offset of the `⟩` that closes the `⟨` at `at`, or the end of the text.
fn pattern_end(code: &str, at: usize) -> usize {
    let mut depth = 0i64;
    for (offset, c) in code[at..].char_indices() {
        depth += i64::from(c == '⟨') - i64::from(c == '⟩');
        if depth == 0 {
            return at + offset;
        }
    }
    code.len()
}

/// The offset after the character at `at`, or past the end when there is none.
fn after(code: &str, at: usize) -> usize {
    at + char_at(code, at).map_or(1, char::len_utf8)
}

/// Binder predicates, which bind the name before them in `{x ∈ s | p x}` and `∀ x ∈ s, p x`.
const BINDER_PREDICATES: [char; 11] = ['∈', '∉', '⊆', '⊂', '⊇', '⊃', '<', '≤', '>', '≥', '≠'];

/// The names that the left side of a set-builder or subtype binds, and the text after them
/// that mentions names: `x : α` binds `x`, `x ∈ s` binds `x` and mentions `s`, and a pattern
/// such as `(a, b) : α × β` binds `a` and `b`. `None` for anything else, such as the term
/// `f x`.
fn bound_by(left: &str) -> Option<(Vec<String>, &str)> {
    let one_name = |text: &str| binder_names(text).filter(|names| names.len() == 1);
    if let Some(colon) = top_level_colon(left)
        && let Some(names) = one_name(&left[..colon])
    {
        return Some((names, &left[colon + 1..]));
    }
    if let Some(names) = one_name(left) {
        return Some((names, ""));
    }
    let trimmed = left.trim_start_matches(is_space);
    let start = left.len() - trimmed.len();
    let first = char_at(trimmed, 0)?;
    if first == '(' || first == '⟨' {
        let close = if first == '(' {
            closing(left, start)
        } else {
            pattern_end(left, start)
        };
        let names = identifiers(&left[start..close])
            .into_iter()
            .map(String::from)
            .collect();
        let rest = left[after(left, close).min(left.len())..].trim_start_matches(is_space);
        return match rest.strip_prefix(':') {
            Some(type_text) => Some((names, type_text)),
            None if rest.is_empty() => Some((names, "")),
            None => None,
        };
    }
    let end = identifier_end(left, start)?;
    let rest = left[end..].trim_start_matches(is_space);
    rest.starts_with(BINDER_PREDICATES)
        .then(|| (vec![left[start..end].to_string()], rest))
}

/// The free names of set-builder notation `{x : α | p x}`, or `None` if `inner` is not one.
/// The `|` of `<|`, `|>` and `||` is another token and does not separate.
fn set_builder(inner: &str, bound: &HashSet<String>) -> Option<HashSet<String>> {
    let mut depth = 0i64;
    for (at, c) in inner.char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
        } else if c == '|'
            && depth == 0
            && !matches!(char_before(inner, at), Some('|' | '<'))
            && !matches!(char_at(inner, at + 1), Some('|' | '>'))
        {
            let left = &inner[..at];
            let Some((names, type_text)) = bound_by(left) else {
                // `{f x | x ∈ s}` and `{‖f w‖ | (w : E) (_ : ‖w‖ ≤ 1)}` have their binders on
                // the right, which bind their names on both sides: read as `∀ binders, (term)`.
                return Some(free_in(&format!("∀ {}, ({left})", &inner[at + 1..]), bound));
            };
            let mut inside = bound.clone();
            inside.extend(names);
            let mut free = free_in(type_text, bound);
            free.extend(free_in(&inner[at + 1..], &inside));
            return Some(free);
        }
    }
    None
}

/// The free names of a subtype `{x : α // p x}`, or `None` if `inner` is not one.
fn subtype(inner: &str, bound: &HashSet<String>) -> Option<HashSet<String>> {
    let mut depth = 0i64;
    for (at, c) in inner.char_indices() {
        if OPENING.contains(&c) {
            depth += 1;
        } else if CLOSING.contains(&c) {
            depth -= 1;
        } else if c == '/' && depth == 0 && inner[at..].starts_with("//") {
            let (names, type_text) = bound_by(&inner[..at])?;
            let mut inside = bound.clone();
            inside.extend(names);
            let mut free = free_in(type_text, bound);
            free.extend(free_in(&inner[at + 2..], &inside));
            return Some(free);
        }
    }
    None
}

/// The free names of a bracketed group. After binder notation a group binds its names in
/// `scope` once the rest of it is read: the names before the colon of `∀ (x : α)`, and in a
/// group without a type the names it starts with, as in `∀ (x), p x`, the pattern of
/// `fun (a, b) ↦ a + b`, or `∃ᵉ (x ∈ s), p x`, where what follows them mentions names. An
/// instance group `[C α]` without a name holds a type. Braces may hold a subtype or a
/// set-builder, which bind names of their own.
fn group(
    inner: &str,
    bracket: char,
    binding: bool,
    scope: &mut HashSet<String>,
) -> HashSet<String> {
    let (names, type_text) = split_binder(inner);
    if binding && !names.is_empty() {
        let free = free_in(type_text, scope);
        scope.extend(names.into_iter().map(String::from));
        return free;
    }
    if binding && bracket != '[' {
        let mut names = Vec::new();
        let mut at = 0;
        while let Some(c) = char_at(inner, at) {
            if let Some(end) = identifier_end(inner, at) {
                names.push(inner[at..end].to_string());
                at = end;
            } else if is_space(c) || c == ',' {
                at += c.len_utf8();
            } else {
                break;
            }
        }
        let free = free_in(&inner[at..], scope);
        scope.extend(names);
        return free;
    }
    let built = if bracket == '{' {
        subtype(inner, scope).or_else(|| set_builder(inner, scope))
    } else {
        None
    };
    built.unwrap_or_else(|| free_in(inner, scope))
}

/// What ends the binder list being read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Until {
    /// Binder notation: a comma or an arrow, or a predicate such as `∈` or `in` whose comma
    /// is still to come.
    Punctuation,
    /// The pattern of a match alternative, `| a, n + 1 => …`: only `=>`.
    FatArrow,
    /// The binders of a field defined in a structure instance, `toFun x := …`: only `:=`.
    Assign,
    /// The names a tactic such as `intro x y` introduces: the end of the line or a `;`.
    LineEnd,
}

/// Where a scan of one bracketed region stands.
struct Scan {
    /// Names bound at this point.
    scope: HashSet<String>,
    /// Names of the binder list being read, not yet bound.
    introduced: Vec<String>,
    /// Whether a binder list is being read.
    binding: bool,
    /// What ends the binder list being read.
    until: Until,
    /// Whether a binder list that a predicate ended, as in `∑ i ∈ s, …`, still has its comma
    /// to come.
    awaiting_comma: bool,
}

impl Scan {
    /// Binds the names read so far.
    fn bind(&mut self) {
        self.scope.extend(self.introduced.drain(..));
    }

    /// Starts reading a binder list that `until` ends.
    fn start(&mut self, until: Until) {
        self.bind();
        self.binding = true;
        self.until = until;
        self.awaiting_comma = false;
    }

    /// Binds the names read so far and stops reading binders.
    fn stop(&mut self) {
        self.bind();
        self.binding = false;
        self.until = Until::Punctuation;
    }

    /// Handles a character that is neither a name, a bracket nor whitespace.
    fn punctuation(&mut self, code: &str, at: usize, c: char, outer: &HashSet<String>) {
        let rest = &code[at..];
        if self.binding {
            match self.until {
                Until::Punctuation => {
                    // A comma or an arrow ends the list; so does a predicate such as `∈`,
                    // whose comma is still to come.
                    let ends_binders = c == ',' || c == '↦' || rest.starts_with("=>");
                    self.stop();
                    self.awaiting_comma = !ends_binders;
                }
                Until::FatArrow if rest.starts_with("=>") => self.stop(),
                Until::Assign if rest.starts_with(":=") => self.stop(),
                Until::LineEnd if c == ';' => self.stop(),
                _ => {}
            }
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
            self.introduced
                .extend(identifiers(inner).into_iter().map(String::from));
            return HashSet::new();
        }
        free_in(inner, &self.scope)
    }
}

/// Keywords after which the names up to `:` or `:=` are bound for the rest of the term:
/// `let x := v`, `have h : p := …`, `obtain ⟨x, hx⟩ := h`.
const LOCAL_BINDERS: [&str; 6] = ["let", "have", "haveI", "letI", "obtain", "suffices"];

/// Tactics whose arguments up to the end of the line are names they introduce.
const INTRODUCING_TACTICS: [&str; 6] = ["intro", "intros", "rintro", "ext", "ext1", "funext"];

/// Keywords that are never the name of a field.
const KEYWORDS: [&str; 16] = [
    "let", "have", "show", "from", "fun", "if", "then", "else", "match", "with", "do", "by", "at",
    "calc", "return", "in",
];

/// The previous character that is not a space or a tab, if any.
fn previous_visible(code: &str, at: usize) -> Option<char> {
    code[..at].chars().rev().find(|&c| c != ' ' && c != '\t')
}

/// The word that ends just before `at`, after whitespace.
fn previous_word(code: &str, at: usize) -> &str {
    let before = code[..at].trim_end_matches(is_space);
    let start = before
        .char_indices()
        .rev()
        .find(|&(_, c)| is_space(c) || OPENING.contains(&c) || CLOSING.contains(&c))
        .map_or(0, |(offset, c)| offset + c.len_utf8());
    &before[start..]
}

/// Whether a tactic can start at `at`: first on its line, or after `by`, `;`, `·` or `<;>`.
fn tactic_position(code: &str, at: usize) -> bool {
    matches!(
        previous_visible(code, at),
        None | Some('\n' | ';' | '·' | '>')
    ) || previous_word(code, at) == "by"
}

/// Whether the `|` at `at` starts a match alternative: first on its line or after `with` or
/// `fun`, with its `=>` on the same line.
fn is_alternative(code: &str, at: usize) -> bool {
    let starts = matches!(previous_visible(code, at), None | Some('\n'))
        || matches!(previous_word(code, at), "with" | "fun");
    if !starts || matches!(char_at(code, at + 1), Some('|' | '>')) {
        return false;
    }
    let line_end = code[at..].find('\n').map_or(code.len(), |found| at + found);
    let mut depth = 0i64;
    for (offset, c) in code[at + 1..line_end].char_indices() {
        if OPENING.contains(&c) || c == '⟨' {
            depth += 1;
        } else if CLOSING.contains(&c) || c == '⟩' {
            depth -= 1;
        } else if depth == 0 && code[at + 1 + offset..].starts_with("=>") {
            return true;
        }
    }
    false
}

/// Whether the line that starts at `at` continues the line before it, which ends with a
/// colon, an `=` or an arrow: in `foo (J : Type) :` followed by `P.Closed J := by simp`, the
/// second line is the type of `foo`.
fn continues_line(code: &str, at: usize) -> bool {
    matches!(
        code[..at].trim_end().chars().next_back(),
        Some(':' | '=' | '→' | '↔')
    )
}

/// Whether the name between `at` and `end` defines a field of a structure instance with
/// binders, as `toFun x := …` or `unit.app X := …` does in a `where` block or within
/// `{ … }`: a name that starts a line which does not continue the one before, or that follows
/// `{`, `where`, `with`, or a comma after an earlier field, and names, `_`, bracketed groups
/// or patterns follow it on its line up to `:=`.
fn is_field(code: &str, at: usize, end: usize) -> bool {
    let starts = match previous_visible(code, at) {
        None | Some('{') => true,
        Some('\n') => !continues_line(code, at),
        // `{ a := 1, b := 2 }`, but not `∀ x, p x := …`.
        Some(',') => code[..at].contains(":="),
        _ => matches!(previous_word(code, at), "where" | "with"),
    };
    if !starts {
        return false;
    }
    let mut i = end;
    while let Some(c) = char_at(code, i) {
        if c == '\n' {
            return false;
        } else if is_space(c) {
            i += c.len_utf8();
        } else if let Some(name_end) = identifier_end(code, i) {
            if KEYWORDS.contains(&&code[i..name_end]) {
                // `{ s with toFun := f }` names its source, not a field.
                return false;
            }
            i = name_end;
        } else if OPENING.contains(&c) {
            i = after(code, closing(code, i));
        } else if c == '⟨' {
            i = after(code, pattern_end(code, i));
        } else {
            return code[i..].starts_with(":=");
        }
    }
    false
}

/// Where the field declared at `at` ends: before the next line that is indented no deeper
/// than the field's own line, or at the end of the text.
fn field_end(code: &str, at: usize) -> usize {
    let line_start = code[..at].rfind('\n').map_or(0, |found| found + 1);
    let indent = code[line_start..at]
        .chars()
        .take_while(|&c| c == ' ')
        .count();
    let mut start = code[at..]
        .find('\n')
        .map_or(code.len(), |found| at + found + 1);
    while start < code.len() {
        let line_end = code[start..]
            .find('\n')
            .map_or(code.len(), |found| start + found);
        let line = &code[start..line_end];
        let depth = line.chars().take_while(|&c| c == ' ').count();
        if !line.trim().is_empty() && depth <= indent {
            return start;
        }
        start = line_end + 1;
    }
    code.len()
}

/// For a field declared with its own binders, the end of the binders: `union_mem ⦃s t : Set
/// α⦄ : s ∈ C → …` in a structure, `go (n : ℕ) : ℕ := …` in a `where` block, or a constructor
/// `| cons (x : α) (xs : L α) : L α`. The name is a plain name that starts a line which does
/// not continue the one before, or follows a `|` that starts a line; names, `_`, bracketed
/// groups and patterns follow it on that line up to a colon. A constructor needs no colon. The
/// binders bind their names in the field only, and the field's name is not a mention.
fn field_binders_end(code: &str, at: usize, end: usize) -> Option<usize> {
    // A line break, not the start of the text: the inside of `(r : ℝ≥0∞)` is read as a text
    // of its own, and `r :` there is a type ascription.
    let constructor = previous_visible(code, at) == Some('|') && {
        let bar = code[..at].rfind('|').unwrap_or(0);
        previous_visible(code, bar) == Some('\n')
    };
    let first = previous_visible(code, at) == Some('\n') && !continues_line(code, at);
    if !(first || constructor) || code[at..end].contains('.') {
        return None;
    }
    let mut i = end;
    while let Some(c) = char_at(code, i) {
        if c == '\n' {
            break;
        } else if is_space(c) {
            i += c.len_utf8();
        } else if let Some(name_end) = identifier_end(code, i) {
            if KEYWORDS.contains(&&code[i..name_end]) {
                return None;
            }
            i = name_end;
        } else if OPENING.contains(&c) {
            i = after(code, closing(code, i));
        } else if c == '⟨' {
            i = after(code, pattern_end(code, i));
        } else if c == ':' && !matches!(char_at(code, i + 1), Some(':' | '=')) {
            return Some(i);
        } else {
            return None;
        }
    }
    constructor.then_some(i.min(code.len()))
}

/// Whether an arrow is the next thing after `at`, as after the binder of `(x : α) → β x`.
fn arrow_follows(code: &str, at: usize) -> bool {
    let rest = code.get(at..).unwrap_or("").trim_start_matches(is_space);
    rest.starts_with('→') || rest.starts_with("->")
}

/// Where the default value of a field starts: the first `:=` outside brackets between `from`
/// and `to`, if there is one.
fn default_start(code: &str, from: usize, to: usize) -> Option<usize> {
    let mut i = from;
    while i < to {
        let c = char_at(code, i)?;
        if OPENING.contains(&c) {
            i = after(code, closing(code, i));
        } else if c == '⟨' {
            i = after(code, pattern_end(code, i));
        } else if code[i..].starts_with(":=") {
            return Some(i);
        } else {
            i += c.len_utf8();
        }
    }
    None
}

/// The names a term mentions without binding them itself, and for a dotted one also its
/// first component.
///
/// Binder notation (`∀`, `∃`, `fun`, `∑` and the like) and set-builder notation bind names
/// from where they are introduced to the end of the term they stand in: the bracketed region,
/// or the next comma that separates terms. So in `n = n ∧ (∀ n : Nat, n = n)` the first two
/// `n` are free and the last two are not, and in `(fun n => n, n)` the last one is free. A
/// binder's own type is read before its name is bound, so `∀ (n : Fin n), …` mentions the
/// outer `n`. A type ascription such as `(n : Nat)` binds nothing, but the binder of a
/// dependent arrow, `(n : Nat) → Fin n`, binds its names in what follows. `bound` holds the
/// names already bound where the term stands. Comments mention nothing.
///
/// Definitions bind names in more ways, each read the same way: `let` and `have`, the
/// pattern of a match alternative, the binders of a field defined in a structure instance or
/// a `where` block (`toFun x := …`, whose name is not a mention either), the binders of a
/// field or constructor declared with its own (`union_mem ⦃s t : Set α⦄ : …`, `| cons (x : α)
/// : …`), whose name later fields refer to, a subtype `{x // p x}`, and the names that
/// `intro`, `rintro` and `ext` introduce.
pub fn free_names(text: &str, bound: &HashSet<String>) -> HashSet<String> {
    free_in(&code_text(text), bound)
}

/// [`free_names`] of text that [`code_text`] has read.
pub(super) fn free_in(code: &str, bound: &HashSet<String>) -> HashSet<String> {
    let mut free = HashSet::new();
    let mut scan = Scan {
        scope: bound.clone(),
        introduced: Vec::new(),
        binding: false,
        until: Until::Punctuation,
        awaiting_comma: false,
    };
    let mut at = 0;
    while let Some(c) = char_at(code, at) {
        if OPENING.contains(&c) {
            let end = closing(code, at);
            let inner = &code[at + c.len_utf8()..end];
            let (names, type_text) = split_binder(inner);
            // A subtype or a set-builder before an arrow is a type, not a binder.
            let is_set = |inner: &str| {
                subtype(inner, &scan.scope).is_some() || set_builder(inner, &scan.scope).is_some()
            };
            if !scan.binding
                && !names.is_empty()
                && arrow_follows(code, after(code, end))
                && !(c == '{' && is_set(inner))
            {
                // `(m : ℕ) → P m`: a dependent arrow binds its names in what follows.
                free.extend(free_in(type_text, &scan.scope));
                scan.scope.extend(names.into_iter().map(String::from));
            } else {
                free.extend(group(inner, c, scan.binding, &mut scan.scope));
            }
            at = after(code, end);
        } else if let Some(end) = binder_notation_end(code, at) {
            scan.start(Until::Punctuation);
            at = end;
        } else if let Some(end) = identifier_end(code, at) {
            let name = &code[at..end];
            if !scan.binding
                && !KEYWORDS.contains(&name)
                && !LOCAL_BINDERS.contains(&name)
                && !INTRODUCING_TACTICS.contains(&name)
                && let Some(binders_end) = field_binders_end(code, at, end)
            {
                // A field with binders of its own: read as `∀ binders, (type) (default)`, in
                // which the type and the default are terms of their own. In one pair of
                // brackets, `flat : Flat f := by infer_instance` would read as the named
                // argument `(Flat f := …)`. Later fields refer to the field by its name.
                let rest_start = binders_end + usize::from(code[binders_end..].starts_with(':'));
                // Binders that close on a line indented no deeper than the field run past
                // where the field seems to end.
                let field_end = field_end(code, at).max(rest_start);
                let binders = &code[end..binders_end];
                let field = match default_start(code, rest_start, field_end) {
                    Some(default) => format!(
                        "∀ {binders}, ({}) ({})",
                        &code[rest_start..default],
                        &code[default + 2..field_end]
                    ),
                    None => format!("∀ {binders}, ({})", &code[rest_start..field_end]),
                };
                free.extend(free_in(&field, &scan.scope));
                scan.scope.insert(name.to_string());
                at = field_end;
                continue;
            }
            if scan.binding {
                if name == "in" && scan.until == Until::Punctuation {
                    // `∀ᶠ x in l, p x`: `in` ends the names, and its comma is to come.
                    scan.stop();
                    scan.awaiting_comma = true;
                } else {
                    scan.introduced.push(name.to_string());
                }
            } else if LOCAL_BINDERS.contains(&name) {
                scan.start(Until::Punctuation);
            } else if INTRODUCING_TACTICS.contains(&name) && tactic_position(code, at) {
                scan.start(Until::LineEnd);
            } else if !KEYWORDS.contains(&name) && is_field(code, at, end) {
                // A new field is a term of its own, and its name is not a mention.
                scan.scope = bound.clone();
                scan.start(Until::Assign);
            } else if !scan.scope.contains(head(name)) {
                free.insert(name.to_string());
                free.insert(head(name).to_string());
            }
            at = end;
        } else if c == '⟨' {
            let end = pattern_end(code, at);
            free.extend(scan.angle(&code[at + c.len_utf8()..end]));
            at = after(code, end);
        } else if scan.binding && code[at..].starts_with(":=") {
            scan.stop();
            at += 2;
        } else if scan.binding && scan.until == Until::LineEnd && c == ':' {
            // `ext x : 2`: the number after the colon is a depth, not a type.
            scan.stop();
            at += 1;
        } else if scan.binding && c == ':' {
            // `∀ n : Fin n, …`: the type is read before `n` is bound.
            let end = binder_type_end(code, at + 1);
            free.extend(free_in(&code[at + 1..end], &scan.scope));
            scan.bind();
            at = end;
        } else if c == '|' && is_alternative(code, at) {
            // Each alternative is a term of its own, whose pattern binds its names.
            scan.introduced.clear();
            scan.scope = bound.clone();
            scan.start(Until::FatArrow);
            at += 1;
        } else {
            if c == '\n' && scan.binding && scan.until == Until::LineEnd {
                scan.stop();
            } else if !is_space(c) {
                scan.punctuation(code, at, c, bound);
            }
            at += c.len_utf8();
        }
    }
    free
}
