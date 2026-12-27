"""Find by rule what a draft may have left out or written badly.

These checks cost nothing and are often wrong, so what they find is handed to
the model beside what a reviewer found, to be judged there.
"""

import re
from collections.abc import Sequence

from lean_explore.extract.informalize.structured.entry import Entry, word_count
from lean_explore.extract.informalize.structured.material import Material
from lean_explore.extract.informalize.structured.rows import (
    IN_SCOPE,
    Row,
    named_rows,
)
from lean_explore.extract.informalize.structured.vocabulary import (
    CLASS_WORDS,
    OTHER_WORDS,
    QUALIFIERS,
)

_MAX_HYPOTHESES = 8
_MAX_HYPOTHESIS_WORDS = 30
_MAX_SHORT_WORDS = 90
_MAX_SENTENCE_WORDS = 50
_MAX_LOST_WORDS = 6

_WITH_NOUN = re.compile(
    r"(?<![\w-])(left|right|two-sided|upper|lower|strictly|weakly|relatively|locally"
    r"|open|closed|finite|normal|proper|maximal|minimal|principal|prime|positive"
    r"|nonzero)\s+([a-z]{4,})"
)


def unsaid_assumptions(rows: Sequence[Row], text: str) -> list[str]:
    """Report class assumptions of which a description says no usual word."""
    found = []
    for number, row in enumerate(rows, 1):
        if row.kind == IN_SCOPE:
            continue
        if row.text.startswith("[Fact"):
            if "Prime" in row.text and "prime" not in text:
                found.append((number, row.text, "prime"))
            continue
        lean_class = re.match(r"\[(?:[^\s:\]]+ : )?(?:∀ [^,]+, )?@?([\w.]+)", row.text)
        if not lean_class:
            continue
        found += [
            (number, row.text, words)
            for pattern, said, words in CLASS_WORDS
            if re.fullmatch(pattern, lean_class[1]) and not re.search(said, text, re.I)
        ]
    return [
        f'Row R{number} ({row}): the entry nowhere says "{words}".'
        for number, row, words in found
    ]


def unlisted_rows(entry: Entry, rows: Sequence[Row]) -> list[str]:
    """Report the rows that the entry does not claim to say anywhere."""
    in_notation = "" if "::" in entry.in_notation else entry.in_notation
    lists = [entry.in_statement, in_notation, entry.routine]
    lists += [hypothesis.rows for hypothesis in entry.hypotheses]
    listed = named_rows(" ".join(lists), len(rows))
    missing = [f"R{k}" for k in range(1, len(rows) + 1) if k not in listed]
    if not missing:
        return []
    return [
        "These rows are not listed anywhere; make sure each is said: "
        + ", ".join(missing)
    ]


def _long_parts(entry: Entry, code: str) -> list[str]:
    """Report what is too long to read."""
    found = []
    if len(entry.hypotheses) > _MAX_HYPOTHESES:
        found.append("There are more than eight hypothesis lines.")
    long = [
        hypothesis.name
        for hypothesis in entry.hypotheses
        if word_count(hypothesis.text) > _MAX_HYPOTHESIS_WORDS
    ]
    if long:
        found.append(f"These hypothesis lines are too long: {', '.join(long)}.")
    words = word_count(entry.statement)
    is_short = not entry.notation and not entry.hypotheses
    if is_short and words > _MAX_SHORT_WORDS and "theorem" in code:
        found.append(
            f"This is in the short form but has about {words} words. Shorten it to "
            "80 or use the long form."
        )
    prose = re.sub(r"\$\$[\s\S]+?\$\$", " . ", entry.statement)
    for sentence in re.split(r"(?<=[.;:])\s", prose):
        if word_count(sentence) > _MAX_SENTENCE_WORDS:
            start = sentence[:90]
            found.append(f'This sentence is too long to follow: "{start}..."')
            break
    return found


def unclear_writing(entry: Entry, code: str) -> list[str]:
    """Report breaches of the rules on form."""
    code = re.sub(r"/-[\s\S]*?-/", "", code.split(":= by")[0])
    found = [] if entry.title else ["The title is missing."]
    found += _long_parts(entry, code)
    if re.search(r"(?:^|[.:]\s+)\$(?!\$)", entry.statement):
        found.append("A sentence begins with a symbol.")
    equivalence = (
        r"if and only if|exactly when|equivalent|[lL](ong)?eftrightarrow|\\iff"
    )
    if "↔" in code and not re.search(equivalence, entry.statement):
        found.append(
            'The code says ↔ but the statement does not say "if and only if". If the '
            "claim itself is the equivalence, state both directions."
        )
    text = "\n".join([entry.statement, *(h.text for h in entry.hypotheses)])
    if re.search(r"\\(forall|exists|land|Rightarrow|implies)\b", text):
        found.append(
            "Logic symbols such as \\forall or \\exists are used; write them as words."
        )
    if text.count("$") % 2:
        found.append("A dollar sign is missing.")
    return found


def check_by_rule(
    entry: Entry, text: str, material: Material, is_first: bool
) -> list[str]:
    """Report what the rules find in a draft.

    Args:
        entry: The draft.
        text: The draft as a reader sees it.
        material: What the model was shown.
        is_first: Whether the draft was not checked before. The form and the
            list of rows are looked at only then.
    """
    found = unsaid_assumptions(material.rows, text)
    if is_first and not entry.kept:
        found += unlisted_rows(entry, material.rows)
        found += unclear_writing(entry, material.code)
    return found


def _around(text: str, start: int, end: int) -> str:
    return " ".join(text[max(0, start - 60) : end + 50].split())


def lost_qualifiers(before: str, after: str) -> list[str]:
    """Report words such as "closed" that only the earlier description has.

    Args:
        before: The description that was rewritten.
        after: The new one.
    """
    before, after = (re.sub(r"\\(left|right)\b", "", text) for text in (before, after))
    lost: dict[str, str] = {}
    for word in QUALIFIERS:
        found = re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", before, re.I)
        said = OTHER_WORDS.get(word) or re.escape(word[: max(5, len(word) - 3)])
        if found and not re.search(said, after, re.I):
            lost[word] = _around(before, found.start(), found.end())
    for found in _WITH_NOUN.finditer(before):
        word, noun = found[1], re.escape(found[2][: max(4, len(found[2]) - 2)])
        near = rf"{word}[^.;$]{{0,40}}{noun}|{noun}[^.;$]{{0,40}}{word}"
        if word in lost or not re.search(noun, after) or re.search(near, after):
            continue
        lost[word] = _around(before, found.start(), found.end())
    return [
        f'WORD | "... {context} ..." | - | The word "{word}" is gone. Put it back if '
        "it is a condition or changes what is meant."
        for word, context in list(lost.items())[:_MAX_LOST_WORDS]
    ]
