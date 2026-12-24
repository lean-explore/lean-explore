"""Training queries made from the declarations themselves, without a model.

A *title* query is the bold title of a definition's description ("noetherian
ring"), answered by the most used declaration with that title. A *docstring*
query is the first sentence of a docstring, answered by its declaration.
"""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Sequence

from lean_explore.search.text_base import DeclarationText, kind_of, title
from lean_explore.train.queries import JudgedQuery

ANSWER_GRADE = 3
MINIMUM_DEPENDENTS = 2
"""Uses that a definition needs before its title is a worthwhile query."""

_CONCEPT_KINDS = (1, 3)  # Definitions and types, as text_base.kind_of numbers them.
_GENERATED = re.compile(r"(^|\.)(_|match_\d|proof_\d|eq_\d)|_private")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_SENTENCE = re.compile(r"(.+?[.?!])(\s|$)")


def _first_sentence(docstring: str) -> str:
    """The first sentence of a docstring, without its markup."""
    paragraph = docstring.strip().split("\n\n")[0]
    text = " ".join(_LINK.sub(r"\1", paragraph.replace("`", "")).split())
    match = _SENTENCE.match(text)
    return match.group(1) if match else text


def _is_prose(sentence: str) -> bool:
    """Whether a sentence reads like a query: 4 to 20 words, mostly letters."""
    letters = sum(character.isalpha() or character == " " for character in sentence)
    return 4 <= len(sentence.split()) <= 20 and letters >= 0.8 * len(sentence)


def _dependents(rows: Iterable[DeclarationText]) -> Counter[str]:
    """How many declarations use each declaration."""
    counts: Counter[str] = Counter()
    for row in rows:
        try:
            counts.update(set(json.loads(row.dependencies or "[]") or []))
        except ValueError:  # As in the text index: unreadable means none.
            continue
    return counts


def _title_queries(rows: Sequence[DeclarationText]) -> dict[str, str]:
    """The answer of each title: the most used definition that has it."""
    dependents = _dependents(rows)
    by_title: defaultdict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in rows:
        words = title(row.informalization)
        if kind_of(row.source_text) in _CONCEPT_KINDS and 1 <= len(words.split()) <= 5:
            by_title[words].append((dependents[row.name], row.name))
    best = {words: max(found) for words, found in by_title.items()}
    return {
        words: name
        for words, (uses, name) in best.items()
        if uses >= MINIMUM_DEPENDENTS
    }


def _docstring_queries(rows: Sequence[DeclarationText]) -> dict[str, str]:
    """The answer of each first sentence that only one docstring has."""
    owners: defaultdict[str, list[str]] = defaultdict(list)
    for row in rows:
        sentence = _first_sentence(row.docstring or "")
        if _is_prose(sentence):
            owners[sentence].append(row.name)
    return {sentence: names[0] for sentence, names in owners.items() if len(names) == 1}


def synthetic_queries(
    rows: Iterable[DeclarationText],
    count: int,
    *,
    exclude: Collection[str] = (),
    seed: int = 0,
) -> list[JudgedQuery]:
    """Make training queries, half from titles and half from docstrings.

    Args:
        rows: The declarations of the index.
        count: Queries to make. Fewer come back when there are too few sources.
        exclude: Declarations that may not be an answer, such as the answers
            of a benchmark that the model will be scored on.
        seed: Seed of the choice.

    Returns:
        The queries, all in the "train" split.
    """
    kept = [row for row in rows if not _GENERATED.search(row.name)]
    excluded = set(exclude)
    generator = random.Random(seed)
    queries: list[JudgedQuery] = []
    sources = {"title": _title_queries(kept), "docstring": _docstring_queries(kept)}
    for kind, answers in sources.items():
        pool = sorted(
            (text, name) for text, name in answers.items() if name not in excluded
        )
        share = count // 2 if kind == "title" else count - len(queries)
        for text, name in generator.sample(pool, min(share, len(pool))):
            digest = hashlib.sha256(f"{kind}:{name}".encode()).hexdigest()[:12]
            queries.append(
                JudgedQuery(
                    id=f"synthetic-{kind}-{digest}",
                    query=text,
                    judgments={name: ANSWER_GRADE},
                    query_type=f"synthetic-{kind}",
                )
            )
    generator.shuffle(queries)
    return queries
