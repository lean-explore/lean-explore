"""The two forms of a stored description, and what is embedded of each.

A description is one paragraph, or a title and statement followed by a list
of notation, a list of hypotheses, or both. ``embedded_text`` is what the
embedding model reads. Lists make a text rank lower than the same words in
sentences, so their entries are written as sentences.
"""

import re

NOTATION_HEADING = "**Notation**"
HYPOTHESES_HEADING = "**Hypotheses**"

EMBEDDED_TEXT_VERSION = 2
"""Raise this when ``embedded_text`` gives another text for some description.

Only descriptions with lists differ between version 1, which embedded every
description as it is stored, and version 2.
"""

_LABEL = re.compile(r"\A((?:\$[^$]*\$|[^$:])+): ")
"""A symbol, with the words of its label and the colon after it."""

_LIST = re.compile(r"\n\n(\*\*(?:Notation|Hypotheses)\*\*)\n\n(?=- )")


def is_structured(description: str) -> bool:
    """Whether a stored description has a list of notation or hypotheses."""
    return _LIST.search(description) is not None


def embedded_text(description: str) -> str:
    """Return the text of a stored description that is embedded.

    A paragraph is embedded as it is. Lists follow the statement as
    sentences: first what each symbol is, then the hypotheses.
    """
    text, *lists = _LIST.split(description)
    for heading, lines in zip(lists[::2], lists[1::2]):
        entries = [" ".join(entry.split()) for entry in f"\n{lines}".split("\n- ")[1:]]
        if heading == NOTATION_HEADING:
            meanings = [_LABEL.sub(r"\1 is ", entry) for entry in entries]
            text += f" Here {'; '.join(meanings)}."
        else:
            text += f" {' '.join(entries)}"
    return text
