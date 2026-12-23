//! Python's character classes, which the statement contexts were first defined with.
//!
//! Descriptions are kept as long as the text they were made from is the same, so these
//! must agree with `str.isspace`, `\w` and `\d` of Python's `re`.

/// `str.isspace`, which is also `\s`.
#[inline]
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// `str.isalnum`.
#[inline]
pub fn is_alnum(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric();
    }
    c.is_alphanumeric() && !is_alphabetic_mark(c)
}

/// `\w`.
#[inline]
pub fn is_word(c: char) -> bool {
    c == '_' || is_alnum(c)
}

/// `[^\W\d]`: what an identifier starts with.
#[inline]
pub fn is_word_start(c: char) -> bool {
    is_word(c) && !is_decimal(c)
}

/// Characters that Rust counts as alphabetic and Python does not: circled letters, and
/// vowel signs and other marks of scripts that Lean sources quote at most in comments.
fn is_alphabetic_mark(c: char) -> bool {
    in_ranges(c as u32, super::unicode_tables::ALPHABETIC_MARKS)
}

/// `\d`: a decimal digit of any script, such as `𝟙`.
fn is_decimal(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_ranges(c as u32, super::unicode_tables::DECIMAL_DIGITS)
}

fn in_ranges(c: u32, ranges: &[(u32, u32)]) -> bool {
    let after = ranges.partition_point(|range| range.0 <= c);
    after > 0 && c <= ranges[after - 1].1
}
