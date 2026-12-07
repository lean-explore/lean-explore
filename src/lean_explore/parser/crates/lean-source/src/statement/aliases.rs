//! What the right-hand side of an `alias` command names, read from its text.
//!
//! `alias a := b` states nothing itself: its statement is that of `b`. The text is read with
//! its comments blanked, since a comment may quote another alias. An attribute before the
//! command may hold a `:=` of its own, as `@[deprecated (since := "…")]` does, so the
//! right-hand side is looked for after the `alias` keyword.

use super::text::{blank_comments, char_at, char_before, is_space, is_word};

/// The right-hand side of an alias command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliasTarget<'t> {
    /// The name as written, `«»` escapes included and `_root_.` left out.
    pub name: &'t str,
    /// Whether the name is written with `_root_.`.
    pub rooted: bool,
}

/// Whether the keyword `alias` stands at `at`: preceded by no word character and followed by
/// whitespace. Returns the offset after the whitespace.
fn keyword_at(text: &str, at: usize) -> Option<usize> {
    if !text[at..].starts_with("alias") || char_before(text, at).is_some_and(is_word) {
        return None;
    }
    let after = at + "alias".len();
    let rest = text[after..].trim_start_matches(is_space);
    let spaces = text.len() - after - rest.len();
    (spaces > 0).then_some(after + spaces)
}

fn skip_spaces(text: &str, at: usize) -> usize {
    text.len() - text[at..].trim_start_matches(is_space).len()
}

/// The end of a target name at `at`: `«»`-escaped parts and characters other than
/// whitespace, `⟩`, `)` and `«`. Returns `None` if there is not one character.
fn name_end(text: &str, at: usize) -> Option<usize> {
    let mut i = at;
    while let Some(c) = char_at(text, i) {
        if c == '«' {
            match text[i + c.len_utf8()..].find('»') {
                Some(found) => i += c.len_utf8() + found + '»'.len_utf8(),
                None => break,
            }
        } else if is_space(c) || matches!(c, '⟩' | ')') {
            break;
        } else {
            i += c.len_utf8();
        }
    }
    (i > at).then_some(i)
}

/// What follows the alias names at `at`: `:=`, then the target name.
fn assignment_at(text: &str, at: usize) -> Option<AliasTarget<'_>> {
    let at = skip_spaces(text, at);
    if !text[at..].starts_with(":=") {
        return None;
    }
    let at = skip_spaces(text, at + 2);
    if text[at..].starts_with("_root_.")
        && let Some(end) = name_end(text, at + "_root_.".len())
    {
        let name = &text[at + "_root_.".len()..end];
        return Some(AliasTarget { name, rooted: true });
    }
    name_end(text, at).map(|end| AliasTarget {
        name: &text[at..end],
        rooted: false,
    })
}

/// The target of the alias command at `at`, whose names start after the keyword: a pair
/// `⟨…⟩`, or a run of characters other than whitespace, of which the longest prefix that
/// `:=` and a name follow is taken.
fn target_after(text: &str, at: usize) -> Option<AliasTarget<'_>> {
    if text[at..].starts_with('⟨')
        && let Some(close) = text[at..].find('⟩')
        && let Some(target) = assignment_at(text, at + close + '⟩'.len_utf8())
    {
        return Some(target);
    }
    let run = text[at..].find(is_space).unwrap_or(text.len() - at);
    let mut ends: Vec<usize> = text[at..at + run]
        .char_indices()
        .map(|(offset, c)| at + offset + c.len_utf8())
        .collect();
    ends.reverse();
    ends.into_iter().find_map(|end| assignment_at(text, end))
}

/// The target of the first alias command in `text`, a declaration's source.
pub fn alias_target(text: &str) -> Option<(String, bool)> {
    let blanked = blank_comments(text);
    let mut at = 0;
    while let Some(found) = blanked[at..].find("alias") {
        let start = at + found;
        if let Some(names) = keyword_at(&blanked, start)
            && let Some(target) = target_after(&blanked, names)
        {
            return Some((target.name.to_string(), target.rooted));
        }
        at = start + 1;
    }
    None
}

/// Which implication a name of `alias ⟨a, b⟩ := t` is, from the declaration's source and the
/// byte offset of its own name in it: true for the reverse implication, false for the
/// forward one, and `None` for an alias that is not written with a pair.
///
/// The scanner reports one declaration per name, each with the place its own name is
/// written. Names are told apart by that place and not by their spelling, which namespaces
/// and `_root_` change. Comments, which may quote another alias, are not read.
pub fn pair_direction(text: &str, name_offset: usize) -> Option<bool> {
    let mut prefix = name_offset.min(text.len());
    while !text.is_char_boundary(prefix) {
        prefix -= 1;
    }
    let prefix_chars = text[..prefix].chars().count();
    let blanked = blank_comments(text);
    let cut = blanked
        .char_indices()
        .nth(prefix_chars)
        .map_or(blanked.len(), |(at, _)| at);
    let before_name = &blanked[..cut];
    let mut last_pair = None;
    let mut at = 0;
    while let Some(found) = before_name[at..].find("alias") {
        let start = at + found;
        match keyword_at(before_name, start) {
            Some(names) if before_name[names..].starts_with('⟨') => {
                let end = names + '⟨'.len_utf8();
                last_pair = Some(end);
                at = end;
            }
            _ => at = start + 1,
        }
    }
    last_pair.map(|end| before_name[end..].contains(','))
}
