"""Take no more declarations from a package than its cap allows."""

import hashlib
from collections.abc import Sequence

from lean_explore.extract.types import Declaration


def _rank(name: str) -> bytes:
    """Give a name its fixed place among all names."""
    return hashlib.sha256(name.encode("utf-8", "surrogatepass")).digest()


def _length(declaration: Declaration) -> int:
    """Count the characters of a declaration's texts."""
    texts = (
        declaration.source_text,
        declaration.statement_context,
        declaration.docstring,
    )
    return sum(len(text or "") for text in texts)


def _names_within(
    declarations: Sequence[Declaration], cap: int | None, max_characters: int | None
) -> frozenset[str]:
    """Take declarations by the rank of their names until a limit is reached."""
    names: set[str] = set()
    characters = 0
    for declaration in sorted(declarations, key=lambda row: _rank(row.name)):
        characters += _length(declaration)
        if cap is not None and len(names) >= cap:
            break
        if max_characters is not None and characters > max_characters:
            break
        names.add(declaration.name)
    return frozenset(names)


def limit_declarations(
    declarations: Sequence[Declaration],
    cap: int | None,
    max_characters: int | None = None,
) -> tuple[list[Declaration], int]:
    """Keep at most ``cap`` declarations, the same ones from day to day.

    The names are ranked by their digest and the first ones are kept. A new
    declaration therefore takes the place of at most one other, wherever in
    the package it is written, so a package over its cap does not have its
    rows exchanged, and described again, whenever it changes.

    Args:
        declarations: A package's declarations, each name once.
        cap: The most to keep; None for no limit on their number.
        max_characters: The most characters that the sources, statements and
            docstrings kept may have together; None for no limit on that.

    Returns:
        The declarations kept, in their order, and how many were left out.
        A name that was left out is no dependency of the others.
    """
    if (cap is None or len(declarations) <= cap) and max_characters is None:
        return list(declarations), 0
    names = _names_within(declarations, cap, max_characters)
    dropped = frozenset(row.name for row in declarations) - names
    kept = [row for row in declarations if row.name in names]
    for declaration in kept if dropped else ():
        references = declaration.dependencies or ()
        declaration.dependencies = [n for n in references if n not in dropped] or None
    return kept, len(dropped)
