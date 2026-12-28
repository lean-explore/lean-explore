"""Rewrite long descriptions into a statement, its notation and its hypotheses.

The first pass (``informalize.pipeline``) writes one paragraph for each
declaration, several to a request. A long paragraph is hard to read, so this
step takes those over ``LONG_WORDS`` words one at a time: a model fills in a
sheet of what each part of the Lean code says, writes the description from it,
and has it checked against the code (see ``rewriting``). A description that
the check cannot settle keeps its paragraph.
"""

from lean_explore.extract.informalize.structured.pipeline import (
    LONG_WORDS,
    Rewritten,
    rewrite_long_descriptions,
)
from lean_explore.extract.informalize.structured.rewriting import Outcome

__all__ = ["LONG_WORDS", "Outcome", "Rewritten", "rewrite_long_descriptions"]
