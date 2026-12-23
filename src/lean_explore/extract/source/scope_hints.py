"""Point out what a statement may rely on without naming it.

The ``variable`` line of a statement context lists the section variables the
text of a declaration uses. Lean also uses some that the text never names. In

    variable {F α β : Type*} [SupHomClass F α β] …
    lemma image_sups (f : F) (s t : Set α) : f '' (s ⊻ t) = f '' s ⊻ f '' t

nothing mentions ``β``, and yet ``f`` maps to it and preserves suprema. Lean
finds that out by resolving instances, which cannot be done on text. What can
be done is to say which assumptions are attached to the variables that are
used, and let the reader of the statement decide. The same goes for local
notation: a file can define ``m`` to stand for a quantity.

Hints are written as Lean comments. A description depends on the code of a
statement and not on its comments (see ``informalize.substance``), so adding
or changing a hint does not make existing descriptions stale. The parser writes
them (``lean_source::statement``); this module knows them again.
"""

ALSO_IN_SCOPE = "-- Also in scope, applies only where the statement needs it:"
"""Starts the line that lists assumptions the declaration does not name."""

SHORTHAND = "-- Shorthand in this file:"
"""Starts each line that gives a local notation the declaration uses."""


def without_hints(statement: str) -> str:
    """Remove the hints from a statement context."""
    return "\n".join(
        line
        for line in statement.split("\n")
        if not line.startswith((ALSO_IN_SCOPE, SHORTHAND))
    )
