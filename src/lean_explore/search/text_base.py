"""What the text index is made of: its tokens, columns and files.

Part of lean_explore.search.text_index, which re-exports these names.
"""

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

TEXT_INDEX_DIRNAME = "text_index"
"""Directory of the text index inside a data directory."""

FORMAT_VERSION = 3
K1, B, NAME_WEIGHT, SOURCE_CHARS = 1.2, 0.75, 3, 1500

_WORD = re.compile(r"[A-Za-z][a-z]*|[A-Z]+(?![a-z])|\d+|[^\sA-Za-z\d_.()\[\]{},:]")
_TITLE = re.compile(r"^\s*\*\*(.+?)\*\*")
_DOC = re.compile(r"^\s*/--.*?-/\s*", re.S)
_ATTR = re.compile(r"^\s*@\[[^\]]*\]\s*", re.S)
_MODIFIERS = frozenset(
    {"private", "protected", "noncomputable", "partial", "unsafe", "nonrec", "scoped"}
    | {"local"}
)
_KINDS = {
    "theorem": 0,
    "lemma": 0,
    "def": 1,
    "abbrev": 1,
    "instance": 2,
    "structure": 3,
    "class": 3,
    "inductive": 3,
}
OTHER_KIND = 4

TOKEN_SETS = ("name", "statement", "informal", "docstring", "title")
"""Token sets stored per declaration, in matrix order."""

STATIC_COLUMNS = (
    "name_depth",
    "statement_chars",
    "informal_chars",
    "has_docstring",
    "kind",
    "log_dependents",
)


def declarations_fingerprint(rows: Iterable[Sequence[object]]) -> str:
    """A digest of everything the text index is built from.

    It covers each declaration's id, name, module, docstring, source,
    description and dependencies, in full, so any change to what the index
    read gives another fingerprint. SearchEngine recomputes it from the
    database to tell whether an index still fits (a few seconds for 400,000
    declarations, once, off the event loop).

    Args:
        rows: ``(id, name, module, docstring, source, description,
            dependencies)`` per declaration, in ascending id order.

    Returns:
        A hex digest.
    """
    digest = hashlib.blake2b(digest_size=32)
    for row in rows:
        for value in row:
            if value is None:
                digest.update(b"\x00")
            else:
                data = str(value).encode("utf-8", "surrogatepass")
                digest.update(b"\x01%d:" % len(data))
                digest.update(data)
        digest.update(b"\n")
    return digest.hexdigest()


def tokens(text: str) -> list[str]:
    """Lowercase word, number and symbol tokens, splitting camelCase."""
    return [match.group().lower() for match in _WORD.finditer(text)]


def strip_header(source: str | None) -> str:
    """Source without a leading doc comment, attributes and modifiers."""
    text = source or ""
    while True:
        stripped = _ATTR.sub("", _DOC.sub("", text, count=1), count=1)
        if stripped == text:
            break
        text = stripped
    return text.lstrip()


def statement(source: str | None) -> str:
    """The declaration's header up to ``:=``, without doc comment or attributes."""
    text = strip_header(source)
    cut = text.find(":=")
    return (text if cut < 0 else text[:cut]).strip()


def kind_of(source: str | None) -> int:
    """0 theorem, 1 definition, 2 instance, 3 type, 4 anything else."""
    for word in strip_header(source).split()[:6]:
        if word in _KINDS:
            return _KINDS[word]
        if word not in _MODIFIERS:
            break
    return OTHER_KIND


def title(informalization: str | None) -> str:
    """The bold title that starts a description, lowercased, or ""."""
    match = _TITLE.match(informalization or "")
    return match.group(1).strip(" .:").lower() if match else ""


@dataclass
class DeclarationText:
    """The columns of one declaration that the text index reads."""

    id: int
    name: str
    module: str | None
    docstring: str | None
    source_text: str | None
    informalization: str | None
    dependencies: str | None


TEXT_INDEX_FILES = (
    "meta.json",
    "declaration_ids.npy",
    "bm25_weights.npz",
    "bm25_idf.npy",
    "static.npy",
    "package_codes.npy",
    "vocabulary.json",
    "strings.json",
    *(f"tokens_{key}.npz" for key in TOKEN_SETS),
)
"""The files of a text index."""
