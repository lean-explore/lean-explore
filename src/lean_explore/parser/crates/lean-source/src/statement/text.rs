//! Character-level reading of Lean source: string literals, comments and whitespace.
//!
//! Statement contexts read signatures as text. A bracket, colon or name inside a string
//! literal is not syntax, so literals are masked before anything else is looked at. The
//! character classes come from [`text_tables`](super::text_tables), which fixes them
//! independently of the toolchain's Unicode version. Masked text keeps the byte offsets of
//! the original, and text with its comments blanked keeps its character offsets.

use super::text_tables::{DECIMAL, SPACE, WORD};
use std::cmp::Ordering;

fn in_table(table: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    table
        .binary_search_by(|&(low, high)| {
            if high < c {
                Ordering::Less
            } else if low > c {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// Whether `c` is whitespace.
pub fn is_space(c: char) -> bool {
    if c.is_ascii() {
        matches!(c, '\t'..='\r' | '\x1c'..=' ')
    } else {
        in_table(SPACE, c)
    }
}

/// Whether `c` is a word character: a letter, a digit, a numeral or `_`.
pub fn is_word(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric() || c == '_'
    } else {
        in_table(WORD, c)
    }
}

/// Whether `c` is a decimal digit.
pub fn is_decimal(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_table(DECIMAL, c)
    }
}

/// The words of `text`: its maximal runs of characters that are not whitespace.
pub fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

/// `text` without leading and trailing whitespace.
pub fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// `text` without trailing whitespace.
pub fn strip_end(text: &str) -> &str {
    text.trim_end_matches(is_space)
}

/// The first word of `text`, and what follows the whitespace after it, if anything does.
pub fn first_word(text: &str) -> Option<(&str, Option<&str>)> {
    let text = text.trim_start_matches(is_space);
    if text.is_empty() {
        return None;
    }
    let end = text.find(is_space).unwrap_or(text.len());
    let rest = text[end..].trim_start_matches(is_space);
    Some((&text[..end], (!rest.is_empty()).then_some(rest)))
}

/// Appends `text` to `out` with every run of whitespace replaced by one space.
pub fn push_collapsed(out: &mut String, text: &str) {
    let mut in_space = false;
    for c in text.chars() {
        if is_space(c) {
            if !in_space {
                out.push(' ');
            }
            in_space = true;
        } else {
            out.push(c);
            in_space = false;
        }
    }
}

/// The character at byte offset `at`, if there is one.
pub(crate) fn char_at(text: &str, at: usize) -> Option<char> {
    text.get(at..).and_then(|rest| rest.chars().next())
}

/// The character before byte offset `at`, if there is one.
pub(crate) fn char_before(text: &str, at: usize) -> Option<char> {
    text.get(..at).and_then(|before| before.chars().next_back())
}

/// The end of the string literal that starts at byte offset `at`, if one does.
///
/// A raw literal is `r`, any number of `#`, a quote, and everything up to the first quote
/// followed by as many `#`. An ordinary literal is a quote, characters other than a quote or
/// backslash and backslash escapes, and a closing quote. An escape is a backslash and any
/// character but a newline, so a literal with a line continuation is not a literal.
fn literal_end(bytes: &[u8], at: usize) -> Option<usize> {
    match bytes[at] {
        b'r' => {
            let quote = at + 1 + bytes[at + 1..].iter().take_while(|&&b| b == b'#').count();
            if bytes.get(quote) != Some(&b'"') {
                return None;
            }
            let hashes = quote - at - 1;
            let mut from = quote + 1;
            while let Some(found) = memchr::memchr(b'"', &bytes[from..]) {
                let close = from + found;
                let after = &bytes[close + 1..];
                if after.len() >= hashes && after[..hashes].iter().all(|&b| b == b'#') {
                    return Some(close + 1 + hashes);
                }
                from = close + 1;
            }
            None
        }
        b'"' => {
            let mut i = at + 1;
            loop {
                match *bytes.get(i)? {
                    b'"' => return Some(i + 1),
                    b'\\' => match *bytes.get(i + 1)? {
                        b'\n' => return None,
                        next => i += 1 + crate::chars::utf8_len(next),
                    },
                    other => i += crate::chars::utf8_len(other),
                }
            }
        }
        _ => None,
    }
}

/// The byte spans of the string literals of `text`, found from left to right.
pub fn string_literals(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        match literal_end(bytes, at) {
            Some(end) => {
                spans.push((at, end));
                at = end;
            }
            None => at += crate::chars::utf8_len(bytes[at]),
        }
    }
    spans
}

/// `text` with every string literal blanked: its first and last byte become a quote and the
/// bytes between them spaces, so that nothing inside it is taken for syntax.
pub fn mask_strings(text: &str) -> String {
    let mut masked = String::with_capacity(text.len());
    let mut copied = 0;
    for (start, end) in string_literals(text) {
        masked.push_str(&text[copied..start]);
        masked.push('"');
        masked.extend(std::iter::repeat_n(' ', end - start - 2));
        masked.push('"');
        copied = end;
    }
    masked.push_str(&text[copied..]);
    masked
}

/// The byte spans of the comments of `text`, in order: line comments, and block comments
/// with the ones nested in them, doc comments included.
///
/// A quote starts a string that runs to the next quote that no backslash escapes, and a
/// comment delimiter inside it starts nothing; so does a delimiter inside a comment of the
/// other kind. An unclosed block comment or string runs to the end.
pub fn comment_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'"' {
            i += 1;
            while i < n && bytes[i] != b'"' {
                i += match bytes[i] {
                    b'\\' if i + 1 < n => 1 + crate::chars::utf8_len(bytes[i + 1]),
                    b'\\' => 2,
                    other => crate::chars::utf8_len(other),
                };
            }
            i = (i + 1).min(n);
        } else if bytes[i..].starts_with(b"--") {
            let end = memchr::memchr(b'\n', &bytes[i..]).map_or(n, |found| i + found);
            spans.push((i, end));
            i = end;
        } else if bytes[i..].starts_with(b"/-") {
            let end = block_comment_end(bytes, i);
            spans.push((i, end));
            i = end;
        } else {
            i += crate::chars::utf8_len(bytes[i]);
        }
    }
    spans
}

/// The end of the block comment that opens at `at`. Block comments nest.
fn block_comment_end(bytes: &[u8], at: usize) -> usize {
    let mut depth = 0usize;
    let mut i = at;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"/-") {
            depth += 1;
            i += 2;
        } else if bytes[i..].starts_with(b"-/") {
            depth = depth.saturating_sub(1);
            i += 2;
            if depth == 0 {
                return i;
            }
        } else {
            i += crate::chars::utf8_len(bytes[i]);
        }
    }
    bytes.len()
}

/// `text` with every character of every comment replaced by one space.
///
/// The result has as many characters as `text`, which keeps character offsets; byte offsets
/// move where a comment holds characters outside ASCII.
pub fn blank_comments(text: &str) -> String {
    let mut blanked = String::with_capacity(text.len());
    let mut copied = 0;
    for (start, end) in comment_spans(text) {
        blanked.push_str(&text[copied..start]);
        blanked.extend(std::iter::repeat_n(' ', text[start..end].chars().count()));
        copied = end;
    }
    blanked.push_str(&text[copied..]);
    blanked
}
