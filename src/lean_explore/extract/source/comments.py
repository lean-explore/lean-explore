"""Tell Lean comments and string literals from code.

Comments may quote code, and code may quote comment delimiters in a string,
so neither can be found with a pattern: the text is read from the start.
"""

import re

STRING_LITERAL = re.compile(
    r'''r(?P<hashes>#*)"(?s:.*?)"(?P=hashes)|"(?:\\.|[^"\\])*"'''
)
"""A string literal, ordinary or raw (``r"…"``, ``r#"…"#``)."""


def mask_strings(text: str) -> str:
    """Blank out string literals, keeping every offset.

    Args:
        text: Lean source.

    Returns:
        The text with the contents of each string literal replaced by spaces,
        so that a bracket or colon inside a string is not taken for syntax.
    """
    return STRING_LITERAL.sub(lambda match: '"' + " " * (len(match[0]) - 2) + '"', text)


def _string_end(text: str, position: int) -> int:
    """Find the index after the string literal that opens at a position."""
    index = position + 1
    while index < len(text) and text[index] != '"':
        index += 2 if text[index] == "\\" else 1
    return min(index + 1, len(text))


def _block_end(text: str, position: int) -> int:
    """Find the index after the block comment that opens at a position.

    Block comments nest.
    """
    depth = 0
    index = position
    while index < len(text):
        if text.startswith("/-", index):
            depth += 1
            index += 2
        elif text.startswith("-/", index):
            depth -= 1
            index += 2
            if depth == 0:
                return index
        else:
            index += 1
    return len(text)


def comment_spans(text: str) -> list[tuple[int, int]]:
    """Find the comments of a piece of Lean source.

    Args:
        text: Lean source.

    Returns:
        The start and end of each comment in order: line comments, and block
        comments with the ones nested in them, doc comments included. A
        delimiter inside a string literal or inside a comment of the other
        kind starts nothing.
    """
    spans = []
    index = 0
    while index < len(text):
        if text[index] == '"':
            index = _string_end(text, index)
        elif text.startswith("--", index):
            end = text.find("\n", index)
            end = len(text) if end < 0 else end
            spans.append((index, end))
            index = end
        elif text.startswith("/-", index):
            end = _block_end(text, index)
            spans.append((index, end))
            index = end
        else:
            index += 1
    return spans


def blank_comments(text: str) -> str:
    """Replace every comment with spaces, keeping every offset.

    Args:
        text: Lean source.

    Returns:
        The text with the same length and without its comments.
    """
    pieces = []
    position = 0
    for start, end in comment_spans(text):
        pieces += [text[position:start], " " * (end - start)]
        position = end
    return "".join(pieces) + text[position:]
