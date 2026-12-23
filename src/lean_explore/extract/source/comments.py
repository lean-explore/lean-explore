"""Tell Lean comments from code.

Comments may quote code, and code may quote comment delimiters in a string,
so neither can be found with a pattern: the text is read from the start.
"""

import re

_OPENING = re.compile(r'"|--|/-')
"""What a string literal, a line comment and a block comment start with."""

_BLOCK_DELIMITER = re.compile(r"/-|-/")


def _string_end(text: str, position: int) -> int:
    """Find the index after the string literal that opens at a position."""
    index = position + 1
    while index < len(text) and text[index] != '"':
        index += 2 if text[index] == "\\" else 1
    return min(index + 1, len(text))


def block_comment_end(text: str, position: int) -> int:
    """Find the index after the block comment that opens at a position.

    Block comments nest. One that is never closed ends with the text.
    """
    depth = 0
    for delimiter in _BLOCK_DELIMITER.finditer(text, position):
        depth += 1 if delimiter.group() == "/-" else -1
        if depth == 0:
            return delimiter.end()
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
    while opening := _OPENING.search(text, index):
        start = opening.start()
        if opening.group() == '"':
            index = _string_end(text, start)
            continue
        if opening.group() == "--":
            end = text.find("\n", start)
            index = len(text) if end < 0 else end
        else:
            index = block_comment_end(text, start)
        spans.append((start, index))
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
