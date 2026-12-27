"""Find the definitions that a declaration's code rests on.

The recorded dependencies leave out much of what a reader needs: what a
notation or a structure in the statement is made of, and fields and functions
written after a dot. These are found by name in the code.
"""

import re
from collections.abc import Iterable

from sqlalchemy import Connection

from lean_explore.extract.informalize.structured.library import (
    Library,
    Stored,
    without_proof,
)
from lean_explore.extract.informalize.structured.rows import without_comments

_NAME = re.compile(
    r"(?<![\w.'])[A-Za-zα-ωΑ-Ω𝒜-𝓩_][\w'₀-₉!?α-ωΑ-Ω]*(?:\.[A-Za-zα-ω_][\w'₀-₉!?]*)*"
)
_KEYWORDS = frozenset(
    "theorem lemma def structure class instance abbrev where variable open "
    "namespace scoped by fun let have show if then else match with do return in "
    "from Type Prop Sort noncomputable private protected end at exact simp rw "
    "intro".split()
)
_DIRECT_USES = 3000
_INDIRECT_USES = 300
"""A name that at least this many declarations use is not looked up."""
_MAX_NAMED = 25
_MAX_INDIRECT = 40
_SHOWN_CHARACTERS = 3000
_MAX_NAMESAKES = 3
"""A name after a dot that more declarations end in is not looked up."""


def _prefixes(code: str) -> list[str]:
    """List the namespaces that a name in the code can be meant in."""
    enclosing = ".".join(re.findall(r"^namespace (\S+)", code, re.M))
    prefixes = []
    while enclosing:
        prefixes.append(enclosing)
        enclosing = enclosing.rpartition(".")[0]
    for line in re.findall(r"^open (?!scoped)([^\n]*)", code, re.M):
        line = re.sub(r" (in|hiding|renaming).*", "", re.sub(r"\([^)]*\)", "", line))
        for opened in line.split():
            prefixes.append(opened)
            prefixes += [f"{prefix}.{opened}" for prefix in prefixes[:4]]
    return [*prefixes, ""]


def _resolve(library: Library, written: str, prefixes: list[str]) -> str | None:
    """Return the declaration that a name in the code may mean."""
    candidates = [written]
    if "." in written:
        candidates.append(written.split(".", 1)[1])
    for candidate in candidates:
        for prefix in prefixes:
            name = f"{prefix}.{candidate}" if prefix else candidate
            if name in library.names:
                return name
    return None


def _named_in(
    library: Library,
    connection: Connection,
    code: str,
    seen: set[str],
    max_uses: int,
    also: Iterable[str] = (),
) -> list[Stored]:
    """Find the definitions named in the code that were not seen yet."""
    prefixes = _prefixes(code)
    found = []
    written = [*also, *_NAME.findall(without_comments(without_proof(code)))]
    for each in dict.fromkeys(written):
        if each in _KEYWORDS or len(each) < 2:
            continue
        name = _resolve(library, each, prefixes)
        if name is None or name in seen or library.uses[name] >= max_uses:
            continue
        seen.add(name)
        stored = library.find(connection, name)
        if stored and stored.source and stored.is_definition:
            found.append(stored)
    return found


def named_definitions(
    library: Library, connection: Connection, entry: Stored, quoted: list[Stored]
) -> list[Stored]:
    """Find definitions named in an entry, and in those it names.

    Args:
        library: The declarations.
        connection: Where they are read from.
        entry: The declaration to describe.
        quoted: Definitions that are shown anyway, which are looked through
            and not returned.

    Returns:
        The definitions, those the entry itself names first.
    """
    seen = {entry.name, *(each.name for each in quoted)}
    in_description = re.findall(r"`([^`\s]+)`", entry.description or "")
    direct = _named_in(
        library, connection, entry.code, seen, _DIRECT_USES, in_description
    )
    found = list(direct)
    for each in [*quoted, *direct]:
        found += _named_in(library, connection, each.code, seen, _INDIRECT_USES)
    return found[:_MAX_NAMED]


def _after_dots(library: Library, code: str, root: str) -> list[str]:
    """Find what is written after a dot, as in ``h.isCompact``."""
    found = []
    for part in sorted(set(re.findall(r"[\w)\]]\.([a-z]\w{4,})", code))):
        namesakes = library.by_last_part.get(part, [])
        if len(namesakes) > _MAX_NAMESAKES:
            namesakes = [name for name in namesakes if name.split(".")[0] == root]
        if len(namesakes) <= _MAX_NAMESAKES:
            found += namesakes
    return found


def _shown_source(stored: Stored) -> str:
    if len(stored.source) <= _SHOWN_CHARACTERS:
        return stored.source
    cut = stored.source[:_SHOWN_CHARACTERS]
    return f"{cut}\n-- (cut here: the rest of this definition is NOT shown)"


def surrounding_sources(
    library: Library, connection: Connection, entry: Stored
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return what an entry depends on, and what those depend on in turn.

    Args:
        library: The declarations.
        connection: Where they are read from.
        entry: The declaration to describe.

    Returns:
        Name and source of the dependencies, and of the definitions of the
        same library that those definitions use.
    """
    root = entry.name.split(".")[0]
    statement = entry.code.split(" := by\n")[0]
    names = [*_after_dots(library, statement, root), *entry.dependencies]
    found = (library.find(connection, name) for name in dict.fromkeys(names))
    direct = {each.name: _shown_source(each) for each in found if each and each.source}
    further: list[str] = []
    for name, source in direct.items():
        if not _defines(source):
            continue
        further += _after_dots(library, source, name.split(".")[0])
        stored = library.find(connection, name)
        further += [
            other
            for other in (stored.dependencies if stored else ())
            if "." in other and other.split(".")[0] == root
        ]
    indirect: dict[str, str] = {}
    for name in dict.fromkeys(further):
        stored = library.find(connection, name)
        if name in direct or not stored or not stored.source:
            continue
        if _defines(source := _shown_source(stored)):
            indirect[name] = source
        if len(indirect) == _MAX_INDIRECT:
            break
    return list(direct.items()), list(indirect.items())


def _defines(source: str) -> bool:
    """Whether a source is not that of a theorem."""
    theorem = r"^(?:@\[[^\n]*\]\s*)?(?:\w+ )*(?:theorem|lemma)\b"
    return not re.search(theorem, source, re.M)
