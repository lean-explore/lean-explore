"""Tests for telling Lean comments and string literals from code."""

from lean_explore.extract.source.comments import (
    blank_comments,
    comment_spans,
    mask_strings,
)


def test_line_block_and_doc_comments():
    """Each kind of comment is found, with its nested comments."""
    text = "a -- one\nb /- two /- in -/ -/ c /-- doc -/ d"

    assert [text[start:end] for start, end in comment_spans(text)] == [
        "-- one",
        "/- two /- in -/ -/",
        "/-- doc -/",
    ]
    assert blank_comments(text).split() == ["a", "b", "c", "d"]
    assert len(blank_comments(text)) == len(text)


def test_delimiters_in_strings_and_in_other_comments():
    """A delimiter inside a string or a comment of the other kind is text."""
    text = 'x "/- no -/" -- has /- one\ny "a\\"--b" /- has -- two -/ z'

    assert blank_comments(text).split() == [
        "x",
        '"/-',
        "no",
        '-/"',
        "y",
        '"a\\"--b"',
        "z",
    ]


def test_unclosed_comment_and_string():
    """An unclosed block comment or string runs to the end."""
    assert blank_comments("a /- b").strip() == "a"
    assert comment_spans('a "-- b') == []


def test_string_literals_are_masked():
    """String contents become spaces, raw strings whole, escapes included."""
    assert mask_strings('f r#"( " ["# (x)') == 'f "        " (x)'
    assert mask_strings('f "a)b" "\\"" x') == 'f "   " "  " x'
