"""Where the statement of a Lean declaration ends and its body begins.

Shared by the texts that models read (embedding views and deciders). The text
index keeps its own, simpler rule (``text_base.statement``): the tree ranker's
features must stay exactly as they were in training.
"""

import re

# A string or quoted name that is cut off runs to the end of the source. Every
# alternative therefore matches where it starts, which keeps the scan linear.
_TOKEN = re.compile(
    r"""
    (?P<comment>/-)
    | (?P<skip>--[^\n]*                              # line comment
        | (?<!\w)r(?P<hashes>\#*)".*?(?:"(?P=hashes)|\Z)  # raw string
        | "(?:\\.|[^"\\])*(?:"|\\?\Z)                 # string
        | (?<![\w'!?])'(?:\\.|[^'\\])'                 # character, not a prime
        | «[^»]*(?:»|\Z))                            # quoted name
    | (?P<attribute>@\[)
    | (?P<open>[(\[{⟨⦃])
    | (?P<close>[)\]}⟩⦄])
    | (?P<body>:=)
    """,
    re.VERBOSE | re.DOTALL,
)
_COMMENT_EDGE = re.compile(r"/-|-/")


def _comment_end(source: str, position: int) -> int:
    """The end of the block comment opened just before ``position``.

    Block comments nest. One that is never closed runs to the end of the source.
    """
    depth = 1
    for edge in _COMMENT_EDGE.finditer(source, position):
        depth += 1 if edge.group() == "/-" else -1
        if depth == 0:
            return edge.end()
    return len(source)


def _body_start(source: str) -> int:
    """The position of the ``:=`` that starts the body, or the source's length."""
    depth = position = 0
    in_attribute = False
    fallback = len(source)
    while token := _TOKEN.search(source, position):
        position = token.end()
        kind = token.lastgroup
        if kind == "comment":
            position = _comment_end(source, position)
        elif kind in ("open", "attribute"):
            in_attribute = in_attribute or (kind == "attribute" and depth == 0)
            depth += 1
        elif kind == "close":
            depth = max(depth - 1, 0)
            in_attribute = in_attribute and depth > 0
        elif kind == "body" and depth == 0:
            return token.start()
        elif kind == "body" and not in_attribute:
            fallback = min(fallback, token.start())
    # Brackets left open hide the body, so the first ``:=`` is the best guess.
    return fallback if depth > 0 else len(source)


def statement_text(source: str | None) -> str:
    """A declaration's source up to its body.

    The body starts at the first ``:=`` outside brackets, comments and strings.
    One inside an attribute, as in ``@[to_additive (attr := simp)]``, or inside
    a binder, as in ``(x : Nat := 0)``, belongs to the statement. Source with
    no body is returned whole; extraction often stores only the signature.

    Args:
        source: The declaration's Lean source.

    Returns:
        The statement, with its doc comment and attributes, stripped.
    """
    source = source or ""
    return source[: _body_start(source)].strip()
