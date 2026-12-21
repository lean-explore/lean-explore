"""Take no more declarations from a package than its cap allows."""

import hashlib
from collections.abc import Sequence

from lean_explore.extract.types import Declaration


def _rank(name: str) -> bytes:
    """Give a name its fixed place among all names."""
    return hashlib.sha256(name.encode("utf-8", "surrogatepass")).digest()


def limit_declarations(
    declarations: Sequence[Declaration], cap: int | None
) -> tuple[list[Declaration], int]:
    """Keep at most ``cap`` declarations, the same ones from day to day.

    The names are ranked by their digest and the first ones are kept. A new
    declaration therefore takes the place of at most one other, wherever in
    the package it is written, so a package over its cap does not have its
    rows exchanged, and described again, whenever it changes.

    Args:
        declarations: A package's declarations, each name once.
        cap: The most to keep; None keeps all.

    Returns:
        The declarations kept, in their order, and how many were left out.
        A name that was left out is no dependency of the others.
    """
    if cap is None or len(declarations) <= cap:
        return list(declarations), 0
    names = sorted((declaration.name for declaration in declarations), key=_rank)
    dropped = frozenset(names[cap:])
    kept = [row for row in declarations if row.name not in dropped]
    for declaration in kept:
        references = declaration.dependencies or ()
        declaration.dependencies = [n for n in references if n not in dropped] or None
    return kept, len(dropped)
