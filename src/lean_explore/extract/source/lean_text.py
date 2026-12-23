"""Read and compare pieces of Lean source as text."""

import re

_STRING_LITERAL = re.compile(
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
    return _STRING_LITERAL.sub(
        lambda match: '"' + " " * (len(match[0]) - 2) + '"', text
    )
