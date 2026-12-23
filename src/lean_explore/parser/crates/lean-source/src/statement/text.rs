//! Lean source as text: string literals, comments and white space.
//!
//! Text that is blanked out keeps its length in bytes, so an offset into one form of a
//! text is an offset into the other.

use super::unicode::{is_space, is_word, is_word_start};
use memchr::{memchr, memmem};
use std::borrow::Cow;

/// The character that starts at a byte offset.
#[inline]
pub fn char_at(text: &str, at: usize) -> Option<char> {
    text.get(at..).and_then(|rest| rest.chars().next())
}

/// The text between two offsets, empty when they do not enclose any.
#[inline]
pub fn cut(text: &str, start: usize, end: usize) -> &str {
    text.get(start..end).unwrap_or("")
}

pub fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// The white-space separated words of a text.
pub fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

/// Finds the end of an ordinary string literal that opens at `open`. If it is never closed
/// the error is the offset where that shows; no literal starts before it.
pub fn ordinary_end(bytes: &[u8], open: usize) -> Result<usize, usize> {
    let mut at = open + 1;
    loop {
        match bytes.get(at) {
            None => return Err(bytes.len()),
            Some(b'"') => return Ok(at + 1),
            Some(b'\\') => {
                if matches!(bytes.get(at + 1), None | Some(b'\n')) {
                    return Err(at);
                }
                at += 2;
            }
            Some(_) => at += 1,
        }
    }
}

/// Finds the first string literal at or after `from`, ordinary or raw (`r#"…"#`).
///
/// `unclosed` is the least number of hashes that is known not to close a raw string in the
/// rest of the text, so that it is searched for once.
fn next_literal(text: &str, mut from: usize, unclosed: &mut usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    loop {
        let quote = from + memchr(b'"', bytes.get(from..)?)?;
        let hashes = bytes[from..quote]
            .iter()
            .rev()
            .take_while(|byte| **byte == b'#')
            .count();
        let before = quote - hashes;
        if before > from && bytes[before - 1] == b'r' && hashes < *unclosed {
            let closing = format!("\"{}", "#".repeat(hashes));
            if let Some(end) = memmem::find(&bytes[quote + 1..], closing.as_bytes()) {
                return Some((before - 1, quote + 1 + end + closing.len()));
            }
            *unclosed = hashes;
        }
        match ordinary_end(bytes, quote) {
            Ok(end) => return Some((quote, end)),
            Err(at) => from = at,
        }
    }
}

/// The string literals of a text, in order.
pub fn literals(text: &str) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut from = 0;
    let mut unclosed = usize::MAX;
    std::iter::from_fn(move || {
        let found = next_literal(text, from, &mut unclosed)?;
        from = found.1;
        Some(found)
    })
}

/// Blanks out the contents of string literals, so that a bracket or a colon in a string is
/// not taken for syntax. Byte offsets stay the same.
pub fn mask_strings(text: &str) -> Cow<'_, str> {
    let mut bytes = Vec::new();
    for (start, end) in literals(text) {
        if bytes.is_empty() {
            bytes = text.as_bytes().to_vec();
        }
        bytes[start..end].fill(b' ');
        bytes[start] = b'"';
        bytes[end - 1] = b'"';
    }
    if bytes.is_empty() {
        return Cow::Borrowed(text);
    }
    // Whole characters were replaced, so the bytes are still valid.
    Cow::Owned(String::from_utf8_lossy(&bytes).into_owned())
}

fn string_end(bytes: &[u8], open: usize) -> usize {
    let mut at = open + 1;
    while at < bytes.len() && bytes[at] != b'"' {
        at += if bytes[at] == b'\\' { 2 } else { 1 };
    }
    (at + 1).min(bytes.len())
}

fn block_end(bytes: &[u8], open: usize) -> usize {
    let mut depth = 0;
    let mut at = open;
    while at + 1 < bytes.len() {
        match (bytes[at], bytes[at + 1]) {
            (b'/', b'-') => depth += 1,
            (b'-', b'/') => depth -= 1,
            _ => {
                at += 1;
                continue;
            }
        }
        at += 2;
        if depth == 0 {
            return at;
        }
    }
    bytes.len()
}

/// Replaces every comment with a space per character. Delimiters in strings start nothing.
pub fn blank_comments(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let next = bytes.get(at + 1);
        match bytes[at] {
            b'"' => at = string_end(bytes, at),
            b'-' if next == Some(&b'-') => {
                let end = memchr(b'\n', &bytes[at..]).map_or(bytes.len(), |line| at + line);
                spans.push((at, end));
                at = end;
            }
            b'/' if next == Some(&b'-') => {
                let end = block_end(bytes, at);
                spans.push((at, end));
                at = end;
            }
            _ => at += 1,
        }
    }
    if spans.is_empty() {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for (start, end) in spans {
        out.push_str(&text[from..start]);
        out.extend(text[start..end].chars().map(|_| ' '));
        from = end;
    }
    Cow::Owned(out + &text[from..])
}

fn collapse_into(text: &str, out: &mut String) {
    let mut in_space = false;
    for c in text.chars() {
        let space = is_space(c);
        if !space {
            out.push(c);
        } else if !in_space {
            out.push(' ');
        }
        in_space = space;
    }
}

/// Collapses runs of white space outside string literals, and drops them at the ends.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for (start, end) in literals(text) {
        collapse_into(&text[from..start], &mut out);
        out.push_str(&text[start..end]);
        from = end;
    }
    collapse_into(&text[from..], &mut out);
    strip(&out).to_owned()
}

/// Finds the end of the identifier, dotted or not, that starts at an offset.
pub fn identifier_end(masked: &str, at: usize) -> Option<usize> {
    let rest = masked.get(at..)?;
    let mut characters = rest.char_indices();
    if !is_word_start(characters.next()?.1) {
        return None;
    }
    let end = characters
        .find(|(_, c)| !(is_word(*c) || matches!(c, '\'' | '!' | '?' | '.')))
        .map_or(rest.len(), |(offset, _)| offset);
    Some(at + end)
}

/// The identifiers of a text as written, those in string literals left out.
pub fn identifiers<'a>(text: &'a str, mut found: impl FnMut(&'a str)) {
    let masked = mask_strings(text);
    let mut at = 0;
    while let Some(c) = char_at(&masked, at) {
        if let Some(end) = identifier_end(&masked, at) {
            found(cut(text, at, end));
            at = end;
        } else {
            at += c.len_utf8();
        }
    }
}

/// An identifier's first component: the variable that a field is accessed on.
pub fn first_component(name: &str) -> &str {
    name.split('.').next().unwrap_or(name)
}

/// The names a text mentions, bound or not: each identifier and its first component.
pub fn mentioned_names<'a>(text: &'a str, mut found: impl FnMut(&'a str)) {
    identifiers(text, |identifier| {
        let name = identifier.trim_end_matches('.');
        found(name);
        found(first_component(name));
    });
}

#[cfg(test)]
mod tests {
    use super::{blank_comments, mask_strings, normalize};
    use crate::statement::type_key::type_key;

    #[test]
    fn strings_are_kept_or_masked_whole() {
        assert_eq!(normalize("M  r#\"a  \"b\"#   x"), "M r#\"a  \"b\"# x");
        assert_eq!(mask_strings("f r#\"( \" [\"# (x)"), "f \"        \" (x)");
        assert_eq!(mask_strings("f \"a)b\" \"\\\"\" x"), "f \"   \" \"  \" x");
        assert_eq!(mask_strings("f \"a)"), "f \"a)");
        assert_eq!(normalize("  Mark   \"a  b\"\n  x "), "Mark \"a  b\" x");
        assert_eq!(mask_strings("\"é\"").len(), "\"é\"".len());
    }

    #[test]
    fn unclosed_strings_are_read_in_linear_time() {
        // Quadratic scanning would take minutes on these.
        let raw = format!("{}\"a(\"", "r#\"x ".repeat(400_001));
        assert!(mask_strings(&raw).ends_with("a(\""));
        let escaped = format!("\"{}\\\n \"(\"", "\\\"".repeat(1_000_000));
        assert!(mask_strings(&escaped).ends_with("\n \" \""));
    }

    #[test]
    fn comments_nest_and_strings_hold_none() {
        let blanked = format!("a {}  e {}\ng", " ".repeat(16), " ".repeat(4));
        assert_eq!(blank_comments("a /- b /- c -/ d -/ e -- f\ng"), blanked);
        assert_eq!(blank_comments("a /-é-/ b"), "a       b");
        assert_eq!(blank_comments("\"-- a\" /-- b"), "\"-- a\"      ");
    }

    #[test]
    fn which_parentheses_group_nothing() {
        assert_eq!(type_key("Tag  x)"), "Tag x)");
        assert_eq!(type_key("P (fun x ↦ (q) x)"), "P fun x ↦ q x");
        assert_eq!(type_key("(Inhabited α)"), "Inhabited α");
        assert_eq!(type_key("Foo (a) ( b.c )"), "Foo a b.c");
        assert_eq!(type_key("P (1+(2*3))"), "P (1+(2*3))");
        assert_eq!(type_key("K \"(a)\" (x)"), "K \"(a)\" x");
    }
}
