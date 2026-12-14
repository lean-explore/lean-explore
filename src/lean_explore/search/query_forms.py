"""Sort a query into one of eight forms by its surface alone.

The tree ranker uses the form as a feature. The rules and word lists are
copied from LeanExplore Bench (``lean_explore_bench.features`` and
``lean_explore_bench.forms``), which labelled the ranker's training queries, so
a query gets the same form here as it did in training. Change them only
together with a retrained ranker.

- ``name``: one Lean name and nothing else.
- ``names``: several Lean names and nothing else.
- ``names+keywords``: Lean names with other words, not a sentence.
- ``keywords``: words only, not a sentence.
- ``prose``: natural language without Lean names or code.
- ``prose+names``: natural language with Lean names or code.
- ``formal``: a Lean statement, signature or pattern.
- ``goal``: a proof state.
"""

import re
from dataclasses import dataclass

FORMS = (
    "name",
    "names",
    "names+keywords",
    "keywords",
    "prose",
    "prose+names",
    "formal",
    "goal",
)
"""Every form, in the order whose index is the ranker's ``query_form`` code."""

FUNCTION_WORDS = frozenset(
    """
    a an the of in on for to from with without by at as is are was be been
    that which who whose what when where how why if then than and or but not
    no nor so such this these those there it its any every each all some
    does do can could should would will we you my our me iff
    """.split()
)
"""English function words; a standard stop-word style list."""

_TOKEN = re.compile(
    r"\?[A-Za-z][\w']*|[^\W\d][\w'.₀-₉]*[\w'₀-₉]|[^\W\d]|\d+(?:\.\d+)?|[^\w\s]"
)
_IDENTIFIER = re.compile(
    r"[^\W\d_][\w']*(?:[._][\w']+)+|[a-z]+[A-Z][\w']*|[A-Z][a-z]+[A-Z][\w']*"
)

_SYNTAX = (
    r"[∀∃λ→↔≤≥≠∈∉⊆∣∘×∑∏⁻¹]|:=|<->|->|\bfun\b|\bforall\b"
    r"|\(\w+ : [^)]+\)|\{\w+ : [^}]+\}|\[\w+ [^\]]+\]"
)
_LEAN = re.compile(_SYNTAX)
"""Syntax that only Lean code uses."""
_LEAN_LOOSE = re.compile(_SYNTAX + r"|\([^()]*\)|=|[<>+*^]")
"""Lean syntax plus operators and bracketed groups, which prose also uses."""
_HOLE = re.compile(r"(?<![\w.])_(?![\w.])|\?[A-Za-z]")
"""A placeholder in a pattern: ``_`` on its own, or ``?a``."""
_QUESTION = re.compile(
    r"^(is there|are there|how|does|do we|what|where|which|why|can|is it|do)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Shares:
    """The two surface shares the form rules read."""

    function_word_share: float
    symbol_share: float


def _token_kind(token: str) -> str:
    """Return ``HOLE``, ``NUM``, ``ID``, ``W``, a function word, or the symbol."""
    if token == "_" or token.startswith("?"):
        return "HOLE"
    if token[0].isdigit():
        return "NUM"
    if not (token[0].isalpha() or token[0] == "_"):
        return token
    if _IDENTIFIER.fullmatch(token.strip(".")):
        return "ID"
    lowered = token.casefold()
    if len(lowered) > 1 and lowered in FUNCTION_WORDS:
        return lowered
    return "W"


def _shares(text: str) -> _Shares:
    """Measure the share of function words and of symbol characters."""
    kinds = [_token_kind(token) for token in _TOKEN.findall(text)]
    words = [kind for kind in kinds if kind[0].isalpha()]
    visible = [char for char in text if not char.isspace()]
    symbols = sum(not (char.isalnum() or char in "_.'") for char in visible)
    n_words = len(words)
    return _Shares(
        function_word_share=(
            sum(kind.islower() for kind in words) / n_words if n_words else 0.0
        ),
        symbol_share=symbols / len(visible) if visible else 0.0,
    )


def _word_kinds(text: str) -> list[str]:
    """Return ``ID``, ``W``, ``NUM`` or ``F`` (function word) for every word."""
    kinds = []
    for token in _TOKEN.findall(text):
        kind = _token_kind(token)
        if kind in {"ID", "W", "NUM"}:
            kinds.append(kind)
        elif kind in FUNCTION_WORDS:
            kinds.append("F")
    return kinds


def is_question(text: str) -> bool:
    """Whether the query is phrased as a question."""
    stripped = text.strip()
    return stripped.endswith("?") or _QUESTION.search(stripped) is not None


def classify(text: str) -> str:
    """Return the form of a query.

    Rules, applied in order:

    1. A goal marker (``⊢`` or ``|-``) makes a ``goal``.
    2. Lean syntax without sentence structure makes a ``formal`` query.
    3. Function words making up at least 10% of the words, or a question,
       make ``prose+names`` when a Lean name or code appears, else ``prose``.
    4. What remains is ``name``, ``names``, ``names+keywords`` or ``keywords``.

    Args:
        text: The query.

    Returns:
        One of FORMS.
    """
    stripped = text.strip()
    if "⊢" in stripped or "|-" in stripped:
        return "goal"
    shares = _shares(stripped)
    kinds = _word_kinds(stripped)
    names = kinds.count("ID")
    functions = kinds.count("F")
    holes = len(_HOLE.findall(stripped))
    loose = len(_LEAN_LOOSE.findall(stripped)) + holes
    if shares.function_word_share < 0.08 and (loose >= 2 or shares.symbol_share > 0.12):
        return "formal"
    code = len(_LEAN.findall(stripped)) + holes
    sentence = functions >= 1 and shares.function_word_share >= 0.1
    if sentence or is_question(stripped):
        coded = names > 0 or "`" in stripped or code > 0
        return "prose+names" if coded else "prose"
    if names == 0:
        return "keywords"
    if names == len(kinds):
        return "name" if names == 1 else "names"
    return "names+keywords"
