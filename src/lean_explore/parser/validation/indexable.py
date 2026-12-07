"""The Lean constants an index should hold, shared by the validation scripts.

``coverage.py`` (over ``DumpFacts.lean``) and ``compare_statements.py`` (over
``DumpStatements.lean``) count against one set. A constant is indexable when
doc-gen4 renders it and LeanExplore keeps it:

* it has a declaration range;
* it is not a recursor or a constructor; doc-gen4 lists constructors on the
  page of their type;
* its name is not an internal detail (``Name.isInternalDetail``, which covers
  private names), and it is not an auxiliary recursor, a ``noConfusion``
  declaration, a matcher or a projection;
* its last name component is not ``to`` and a capital (``toMonoid``, and
  lemmas such as ``toPerm_apply`` too) while its source lines (module, first
  and last line) are those of another constant the rules above keep; the
  pipeline drops such rows as duplicates (``docgen/projection_filter.py``,
  which compares source text).

The two dumps name the flags differently; ``FLAG_NAMES`` maps them to one
vocabulary. ``DumpFacts.lean`` marks as ``projfn`` what doc-gen4's
``isProjFn`` accepts, which includes projections to parents that are not
subobjects; ``DumpStatements.lean`` marks as ``projection`` only what
``Environment.isProjectionFn`` accepts, so those parent projections stay in
its set unless the duplicate rule drops them.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterable
from typing import TypeVar

EXCLUDED_KINDS = frozenset({"rec", "ctor"})
EXCLUDED_FLAGS = frozenset(
    {"internal", "aux_recursor", "no_confusion", "recursor", "matcher", "projection"}
)
FLAG_NAMES = {
    "internal_detail": "internal",
    "auxrec": "aux_recursor",
    "noconf": "no_confusion",
    "projfn": "projection",
}
"""Flag names of either dump, mapped to those of ``EXCLUDED_FLAGS``."""

Place = tuple[str, int, int]
"""A constant's module with the first and last line of its range."""

T = TypeVar("T")


def kept(kind: str, flags: Iterable[str], has_range: bool) -> bool:
    """Whether a constant passes every rule but the duplicate ``toFoo`` one."""
    flags = {FLAG_NAMES.get(flag, flag) for flag in flags}
    return has_range and kind not in EXCLUDED_KINDS and not flags & EXCLUDED_FLAGS


def is_to_name(name: str) -> bool:
    """Whether the last component of a name has the form ``toFoo``."""
    short = name.rsplit(".", 1)[-1]
    return len(short) > 2 and short.startswith("to") and short[2].isupper()


def indexable(
    constants: Iterable[T],
    facts: Callable[[T], tuple[str, str, Iterable[str], Place | None]],
) -> list[T]:
    """Keep the indexable constants, in order.

    Args:
        constants: The constants of a dump.
        facts: The name, kind, flags and place of a constant; the place is
            None when the constant has no declaration range.
    """
    candidates = []
    for constant in constants:
        name, kind, flags, place = facts(constant)
        if kept(kind, flags, place is not None):
            candidates.append((constant, name, place))
    lines = collections.Counter(place for _, _, place in candidates)
    return [
        constant
        for constant, name, place in candidates
        if not (is_to_name(name) and lines[place] > 1)
    ]
