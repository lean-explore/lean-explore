//! Telling Lean comments from code in the text that statement contexts read.

use lean_source::statement::text::{blank_comments, comment_spans};

#[test]
fn line_block_and_doc_comments() {
    let text = "a -- one\nb /- two /- in -/ -/ c /-- doc -/ d";
    let comments: Vec<&str> = comment_spans(text)
        .into_iter()
        .map(|(start, end)| &text[start..end])
        .collect();
    assert_eq!(comments, ["-- one", "/- two /- in -/ -/", "/-- doc -/"]);
    let blanked = blank_comments(text);
    assert_eq!(
        blanked.split_whitespace().collect::<Vec<_>>(),
        ["a", "b", "c", "d"]
    );
    assert_eq!(blanked.chars().count(), text.chars().count());
}

#[test]
fn delimiters_in_strings_and_in_other_comments() {
    let text = "x \"/- no -/\" -- has /- one\ny \"a\\\"--b\" /- has -- two -/ z";
    assert_eq!(
        blank_comments(text).split_whitespace().collect::<Vec<_>>(),
        ["x", "\"/-", "no", "-/\"", "y", "\"a\\\"--b\"", "z"]
    );
}

#[test]
fn delimiters_in_character_literals_and_escaped_names() {
    // The quote of `'"'` opens no string, so the comment after it is one.
    let text = "if c = '\"' then a -- the quote\nelse b /- and «x--y» -/ «a--b» c";
    assert_eq!(
        blank_comments(text).split_whitespace().collect::<Vec<_>>(),
        [
            "if", "c", "=", "'\"'", "then", "a", "else", "b", "«a--b»", "c"
        ]
    );
}

#[test]
fn unclosed_comment_and_string() {
    assert_eq!(blank_comments("a /- b").trim(), "a");
    assert!(comment_spans("a \"-- b").is_empty());
}
