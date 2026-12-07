//! Character-level reading of Lean source: string literals, comments and whitespace.
//!
//! Statement contexts read signatures as text. A bracket, colon or name inside a string
//! literal is not syntax, so literals are masked before anything else is looked at. The
//! character classes come from [`text_tables`](super::text_tables), which fixes them
//! independently of the toolchain's Unicode version. Masked text keeps the byte offsets of
//! the original, and text with its comments blanked keeps its character offsets.

use super::text_tables::{DECIMAL, SPACE, WORD};
use crate::lexer::{self, Kind, Token};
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
/// Comments are what the lexer reads between tokens, so a comment delimiter inside a string
/// or character literal or a `«»`-escaped name starts nothing, and neither does one inside a
/// comment of the other kind. An unclosed block comment runs to the end.
pub fn comment_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    lexer::lex(bytes, &mut tokens);
    let tokens = tokens.iter().map(|token| {
        let doc = matches!(token.kind, Kind::Doc | Kind::ModDoc);
        (token.start as usize, token.end as usize, doc)
    });
    let mut spans = Vec::new();
    let mut from = 0;
    for (start, end, doc) in tokens.chain(std::iter::once((bytes.len(), bytes.len(), false))) {
        // Between two tokens there is only whitespace and ordinary comments.
        let mut i = from;
        while i < start {
            let comment_end = if bytes[i..].starts_with(b"--") {
                memchr::memchr(b'\n', &bytes[i..start]).map_or(start, |found| i + found)
            } else if bytes[i..].starts_with(b"/-") {
                lexer::comment_end(bytes, i + 2).min(start)
            } else {
                i += 1;
                continue;
            };
            spans.push((i, comment_end));
            i = comment_end;
        }
        if doc {
            spans.push((start, end));
        }
        from = end;
    }
    spans
}

/// `text` as Lean reads it, with the same byte length so that offsets are kept.
///
/// Every byte of a comment, doc comments included, becomes a space. A string or character
/// literal keeps a quote at each end and spaces between them, and a name literal such as
/// `` `foo `` becomes spaces: nothing inside a literal is syntax or a mention. An interpolated
/// string, as in `s!"{n} items"`, keeps the terms between its braces, which Lean elaborates.
/// Comments and literals are found by the lexer, so a comment delimiter inside a string, a
/// quote inside a character literal and a line break after a backslash are read as Lean
/// reads them. Universe levels are not terms and become spaces too; see [`blank_universes`].
pub fn code_text(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    lexer::lex(bytes, &mut tokens);
    let mut code: Vec<u8> = bytes
        .iter()
        .map(|&b| if b.is_ascii_whitespace() { b } else { b' ' })
        .collect();
    let mut previous: Option<Token> = None;
    for &token in &tokens {
        let (start, end) = (token.start as usize, token.end as usize);
        let interpolated = previous.is_some_and(|before| {
            before.kind == Kind::Ident && lexer::takes_interpolated_string(before.text(bytes))
        });
        match token.kind {
            Kind::Doc | Kind::ModDoc | Kind::NameLit => {}
            Kind::Str if interpolated => {
                let mut at = start + 1;
                while at < end {
                    match bytes[at] {
                        b'\\' => at += 2,
                        b'{' => {
                            let close = lexer::term_in_braces_end(bytes, at + 1).min(end);
                            code[at..close].copy_from_slice(code_text(&text[at..close]).as_bytes());
                            at = close;
                        }
                        _ => at += 1,
                    }
                }
            }
            Kind::Str | Kind::Char => {
                code[start] = b'"';
                code[end - 1] = b'"';
            }
            _ => code[start..end].copy_from_slice(&bytes[start..end]),
        }
        previous = Some(token);
    }
    blank_universes(bytes, &tokens, &mut code);
    String::from_utf8(code).expect("tokens start and end at character boundaries")
}

/// Words that cannot be a universe level after `Type` or `Sort`.
const NOT_LEVELS: [&[u8]; 12] = [
    b"where",
    b"extends",
    b"with",
    b"then",
    b"else",
    b"in",
    b"deriving",
    b"from",
    b"at",
    b"by",
    b"fun",
    b"do",
];

/// Blanks the universe levels of `code`, the code text of `bytes` lexed as `tokens`: the level
/// after `Type` or `Sort`, as in `Type u` and `Sort (max u v)`, and the explicit universes of
/// a constant, as in `Category.{v} C`. A universe name is not a variable, so it mentions none.
///
/// A quotation `Q(…)` or `q(…)` is the exception: there `Type u` is a term in which `u` is a
/// variable of type `Level`, which the quotation refers to.
fn blank_universes(bytes: &[u8], tokens: &[Token], code: &mut [u8]) {
    let mut quoted = vec![false; tokens.len()];
    for (index, token) in tokens.iter().enumerate() {
        let opens_quotation = token.kind == Kind::Ident
            && matches!(token.text(bytes), b"Q" | b"q")
            && tokens.get(index + 1).is_some_and(|open| {
                open.kind == Kind::Open && open.start == token.end && open.text(bytes) == b"("
            });
        if !opens_quotation {
            continue;
        }
        let mut depth = 0usize;
        for (inside, token) in tokens.iter().enumerate().skip(index + 1) {
            quoted[inside] = true;
            match token.kind {
                Kind::Open => depth += 1,
                Kind::Close => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    let blank = |code: &mut [u8], start: u32, end: u32| {
        for byte in &mut code[start as usize..end as usize] {
            if !byte.is_ascii_whitespace() {
                *byte = b' ';
            }
        }
    };
    // The index of the token that closes the bracket opened at `open`, if the tokens between
    // them can form a level: names, numbers, `+` and parentheses.
    let level_close = |open: usize, inside_braces: bool| -> Option<usize> {
        let mut depth = 0usize;
        for (index, token) in tokens.iter().enumerate().skip(open) {
            match token.kind {
                Kind::Open => depth += 1,
                Kind::Close => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(index);
                    }
                }
                Kind::Ident | Kind::Num => {}
                Kind::Comma if inside_braces => {}
                Kind::Sym if token.text(bytes) == b"+" => {}
                _ => return None,
            }
        }
        None
    };
    for (index, token) in tokens.iter().enumerate() {
        if quoted[index] {
            continue;
        }
        let next = tokens.get(index + 1);
        let text = token.text(bytes);
        if token.kind == Kind::Ident && matches!(text, b"Type" | b"Sort") {
            // A level follows on the same line.
            let next = next
                .filter(|level| !bytes[token.end as usize..level.start as usize].contains(&b'\n'));
            match next {
                Some(level) if level.kind == Kind::Ident => {
                    if !NOT_LEVELS.contains(&level.text(bytes)) {
                        blank(code, level.start, level.end);
                    }
                }
                Some(level) if level.kind == Kind::Open && level.text(bytes) == b"(" => {
                    if let Some(close) = level_close(index + 1, false) {
                        blank(code, level.start, tokens[close].end);
                    }
                }
                _ => {}
            }
        } else if token.kind == Kind::Ident
            && let Some(dot) = next.filter(|dot| dot.kind == Kind::Dot && dot.start == token.end)
            && let Some(brace) = tokens.get(index + 2)
            && brace.kind == Kind::Open
            && brace.start == dot.end
            && brace.text(bytes) == b"{"
            && let Some(close) = level_close(index + 2, true)
        {
            blank(code, brace.start + 1, tokens[close].start);
        }
    }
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
