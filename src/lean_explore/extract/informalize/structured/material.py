"""Put together what a model is shown about one declaration.

That is its code, the definitions it rests on, what its dependencies are in
words, and notes on how to read the notation. The first pass shows much less,
since it describes several declarations at a time.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import Connection

from lean_explore.extract.informalize.structured.library import (
    Library,
    Stored,
    is_theorem,
    without_proof,
)
from lean_explore.extract.informalize.structured.notes import reading_notes
from lean_explore.extract.informalize.structured.related import (
    named_definitions,
    surrounding_sources,
)
from lean_explore.extract.informalize.structured.rows import Row, split_rows

_WELL_KNOWN = frozenset(
    "Eq Real Nat Int Prod Ne And Or Not Iff Exists True False HEq Complex Rat Fin "
    "Unit PUnit Set Finset List Option Bool String".split()
)
_CODE_CHARACTERS = 20_000
_QUOTED_CHARACTERS, _ALL_QUOTED = 5000, 22_000
_NAMED_CHARACTERS, _ALL_NAMED = 1500, 9000
_WORDS_CHARACTERS, _ALL_WORDS = 450, 9000
_ALL_DIRECT, _ALL_INDIRECT = 16_000, 9000
_SOURCE_READ, _CONTEXT_READ = 2500, 3000
_NOTED_CHARACTERS = 2500


@dataclass(frozen=True)
class Material:
    """What a model is shown about a declaration, and its rows."""

    name: str
    description: str
    """The present description."""

    source: str
    """Its source, as stored."""

    code: str
    rows: list[Row]
    text: str


def _cut(text: str, length: int) -> str:
    if len(text) <= length:
        return text
    return text[:length].rsplit(" ", 1)[0] + " ... (cut here, the rest is not shown)"


def _definition(name: str, code: str) -> str:
    return f"-- {name}\n{code}"


def _quoted(definitions: Iterable[Stored]) -> str:
    """Write the definitions that the first pass quoted."""
    written: list[str] = []
    length = 0
    for each in definitions:
        code = _cut(each.documented_code(), _QUOTED_CHARACTERS)
        if length + len(code) > _ALL_QUOTED:
            break
        length += len(code)
        written.append(_definition(each.name, code))
    return "\n\n".join(written) or "(none)"


def _named(definitions: Iterable[Stored]) -> str:
    """Write the definitions that were found by their names in the code."""
    written: list[str] = []
    length = 0
    for each in definitions:
        code = (each.context or "")[:_CONTEXT_READ] or each.source[:_SOURCE_READ]
        code = without_proof(code)
        if each.docstring and "/--" not in code:
            code = f"/-- {each.docstring.strip()} -/\n{code}"
        code = re.sub(r"^(?:open|universe|set_option)[^\n]*\n", "", code, flags=re.M)
        code = _cut(code, _NAMED_CHARACTERS)
        if length + len(code) <= _ALL_NAMED:
            length += len(code)
            written.append(_definition(each.name, code))
    return "\n\n".join(written)


def _in_words(dependencies: Iterable[Stored]) -> str:
    """Write what the dependencies are, from their descriptions."""
    written: list[str] = []
    length = 0
    for each in dependencies:
        if not each.description:
            continue
        words = _cut(" ".join(each.description.split()), _WORDS_CHARACTERS)
        line = f"- {each.name}: {words}"
        if length + len(line) > _ALL_WORDS:
            break
        length += len(line)
        written.append(line)
    return "\n".join(written) or "(none)"


def _further(sources: list[tuple[str, str]], shown: str, most: int) -> str:
    """Write sources that are not shown yet, definitions before theorems."""
    written = ""
    proofless = [(name, without_proof(source)) for name, source in sources]
    for name, source in sorted(proofless, key=lambda each: is_theorem(each[1])):
        if name in _WELL_KNOWN or name.split(".")[-1] in _WELL_KNOWN:
            continue
        if f"-- {name}\n" not in shown and len(written) + len(source) < most:
            written += f"\n{_definition(name, source)}\n"
    return written


def _own_definitions(entry: Stored, sources: list[tuple[str, str]]) -> str:
    """Join the short definitions of the entry's own library."""
    root = entry.name.split(".")[0]
    codes = [without_proof(source) for name, source in sources if _root(name) == root]
    return "".join(
        code for code in codes if not is_theorem(code) and len(code) < _NOTED_CHARACTERS
    )


def _root(name: str) -> str:
    return name.split(".")[0]


def _section(title: str, code: str) -> str:
    return f"{title}\n```lean\n{code}\n```"


def gather_material(
    library: Library, connection: Connection, name: str
) -> Material | None:
    """Collect what a model is shown about a declaration.

    Args:
        library: The declarations of the database.
        connection: Where they are read from.
        name: The declaration.

    Returns:
        The material, or None if the declaration has no description.
    """
    entry = library.find(connection, name)
    if entry is None or not entry.description:
        return None
    code = without_proof(entry.code)
    if len(code) >= _CODE_CHARACTERS:
        code = f"{code[:_CODE_CHARACTERS]}\n..."
    terms = library.quoted_terms(connection, name)
    quoted = _quoted(terms)
    named = _named(named_definitions(library, connection, entry, terms))
    needed = (x for x in entry.dependencies if x not in _WELL_KNOWN)
    dependencies = (library.find(connection, each) for each in needed)
    heading = f"Name: {name}" + (f"\nNote: {entry.note}" if entry.note else "")
    sections = [
        heading,
        _section("Lean code, with the variables in force above it:", code),
        _section("Lean definitions of terms it uses:", quoted),
    ]
    if named:
        title = "Further definitions, used inside those above or in the code:"
        sections.append(_section(title, named))
    sections.append(
        "What the declarations it depends on are, in words (helpful, not always "
        "exact; the Lean code decides):\n"
        + _in_words(each for each in dependencies if each)
    )
    text = "\n\n".join(sections)
    direct, indirect = surrounding_sources(library, connection, entry)
    further = _further(direct, text, _ALL_DIRECT)
    further += _further(indirect, text, _ALL_INDIRECT)
    if further:
        title = "More Lean definitions, of what it depends on:"
        text += f"\n\n{title}\n```lean{further}```"
    notes = reading_notes(code + quoted + named + _own_definitions(entry, direct))
    text += "\n\nHow to read the code (reliable):\n"
    text += "\n".join(f"- {note}" for note in notes)
    return Material(name, entry.description, entry.source, code, split_rows(code), text)
