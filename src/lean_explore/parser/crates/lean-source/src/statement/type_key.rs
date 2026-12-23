//! What two spellings of one type share.

use super::text::{char_at, cut, normalize, strip};
use super::unicode::{is_space, is_word};

/// Skips white space from an offset on.
fn skip_space(text: &str, mut at: usize) -> usize {
    while let Some(c) = char_at(text, at).filter(|c| is_space(*c)) {
        at += c.len_utf8();
    }
    at
}

/// Finds a single name in parentheses at an offset: its span and the end of the group.
fn atom_in_parentheses(text: &str, open: usize) -> Option<(usize, usize, usize)> {
    let start = skip_space(text, open + 1);
    let mut end = start;
    while let Some(c) = char_at(text, end) {
        if is_word(c) || matches!(c, '.' | '\'') {
            end += c.len_utf8();
        } else if c == '«' {
            match text[end..].find('»') {
                Some(close) => end += close + '»'.len_utf8(),
                None => break,
            }
        } else {
            break;
        }
    }
    let close = skip_space(text, end);
    (end > start && text.as_bytes().get(close) == Some(&b')')).then_some((start, end, close + 1))
}

fn without_atom_parentheses(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    let mut at = 0;
    while let Some(open) = text[at..].find('(').map(|found| at + found) {
        at = open + 1;
        if let Some((start, end, after)) = atom_in_parentheses(text, open) {
            out.push_str(&text[from..open]);
            out.push_str(&text[start..end]);
            from = after;
            at = after;
        }
    }
    out.push_str(&text[from..]);
    out
}

/// A longer type is compared as written.
const MAX_TYPE_BYTES: usize = 10_000;

/// Finds the `(` of a parenthesised group that ends the text.
fn trailing_group(text: &str) -> Option<usize> {
    let mut depth = 0;
    for (at, byte) in text.bytes().enumerate().rev() {
        depth += i32::from(byte == b')') - i32::from(byte == b'(');
        if depth == 0 {
            return Some(at);
        }
    }
    None
}

fn starts_binder_notation(text: &str, at: usize) -> bool {
    let rest = &text[skip_space(text, at)..];
    let fun = rest.strip_prefix("fun");
    rest.starts_with(['λ', '∀', '∃'])
        || fun.is_some_and(|after| !after.chars().next().is_some_and(is_word))
}

/// Reduces a type to a key: parentheses that group nothing are dropped, around the whole
/// type, around a single name and around a final argument that binder notation opens.
pub fn type_key(text: &str) -> String {
    // String literals are put aside, as brackets in them are not brackets.
    let normalized = normalize(text);
    if normalized.len() > MAX_TYPE_BYTES || normalized.contains('\0') {
        return normalized;
    }
    let (mut key, mut shelf) = (String::new(), Vec::new());
    let mut from = 0;
    for (start, end) in super::text::literals(&normalized) {
        key.push_str(&normalized[from..start]);
        key.push_str(&format!("\0{}\0", shelf.len()));
        shelf.push(&normalized[start..end]);
        from = end;
    }
    key.push_str(&normalized[from..]);
    loop {
        let mut next = strip(&without_atom_parentheses(&key)).to_owned();
        let opening = next.ends_with(')').then(|| trailing_group(&next)).flatten();
        if let Some(open) = opening
            && (open == 0 || starts_binder_notation(&next, open + 1))
        {
            next = format!("{}{}", &next[..open], cut(&next, open + 1, next.len() - 1));
        }
        if next == key {
            break;
        }
        key = next;
    }
    let mut key = normalize(&key);
    for (index, literal) in shelf.iter().enumerate() {
        key = key.replacen(&format!("\0{index}\0"), literal, 1);
    }
    key
}
