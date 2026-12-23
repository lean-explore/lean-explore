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


def normalize(text: str) -> str:
    """Collapse runs of whitespace, to compare two ways of writing a type.

    Whitespace inside a string literal is part of the type and is kept.
    """
    pieces = []
    position = 0
    for literal in _STRING_LITERAL.finditer(text):
        pieces.append(re.sub(r"\s+", " ", text[position : literal.start()]))
        pieces.append(literal[0])
        position = literal.end()
    pieces.append(re.sub(r"\s+", " ", text[position:]))
    return "".join(pieces).strip()


_ATOM_IN_PARENTHESES = re.compile(r"\(\s*((?:«[^»]*»|[\w.'])+)\s*\)")
"""A single name in parentheses, which group nothing."""

_BINDER_NOTATION_START = re.compile(r"\s*(?:fun\b|λ|∀|∃)")


def _trailing_group(text: str) -> int | None:
    """Find the ``(`` of a parenthesised group that ends the text."""
    depth = 0
    for index in range(len(text) - 1, -1, -1):
        depth += (text[index] == ")") - (text[index] == "(")
        if depth == 0:
            return index
    return None


def type_key(text: str) -> str:
    """Reduce a type to what two spellings of it share.

    Parentheses that group nothing are dropped: around the whole type, around
    a single name, as in ``Inhabited (α)``, and around a final argument that
    binder notation opens, as in ``DecidablePred (fun x ↦ p x)``, which Lean
    also reads without them. Other parentheses are part of the type, and so
    is everything inside a string literal.
    """
    literals: list[str] = []

    def shelve(literal: re.Match[str]) -> str:
        literals.append(literal[0])
        return f"\x00{len(literals) - 1}\x00"

    key = _STRING_LITERAL.sub(shelve, normalize(text))
    previous = None
    while key != previous:
        previous = key
        key = _ATOM_IN_PARENTHESES.sub(r"\1", key).strip()
        opening = _trailing_group(key) if key.endswith(")") else None
        if opening is not None and (
            opening == 0 or _BINDER_NOTATION_START.match(key, opening + 1)
        ):
            key = f"{key[:opening]}{key[opening + 1 : -1]}"
    key = re.sub(r"\s+", " ", key).strip()
    return re.sub(r"\x00(\d+)\x00", lambda mark: literals[int(mark[1])], key)
