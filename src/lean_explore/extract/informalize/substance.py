"""Tell a change that matters to a description from one that does not.

The fingerprint stored with a description covers every character the model was
shown, the definitions quoted for it included. Redoing a description whenever
one of those characters changes would be wasteful: an edit to the comment of a
popular definition would cost thousands. What a description says depends on the
code of its own statement, so that is what is digested here.
"""

import hashlib
import json
import re

from lean_explore.extract.informalize.prompt import PROMPT_VERSION
from lean_explore.extract.informalize.targets import (
    Contexts,
    DeclarationRow,
    shown_declaration,
)
from lean_explore.extract.source.comments import blank_comments
from lean_explore.extract.source.scope_hints import without_hints

_ATTRIBUTES = re.compile(r"@\[(?:[^\[\]]|\[[^\[\]]*\])*\]")
"""Attributes such as ``@[simp, grind =]``, which direct tactics."""


def code_of(text: str) -> str:
    """Return Lean source without what does not change what it states.

    That is comments, attributes, ``open`` lines and extra spacing.
    An ``open`` line only says where names are looked up. What the names of a
    statement mean is recorded in the declaration's references.
    """
    if "--" in text or "/-" in text:
        text = blank_comments(text)
    lines = (line for line in text.splitlines() if not line.startswith("open "))
    return " ".join(_ATTRIBUTES.sub(" ", " ".join(lines)).split())


def substance_digest(row: DeclarationRow, contexts: Contexts) -> bytes:
    """Digest what a declaration's description depends on.

    Args:
        row: The declaration.
        contexts: Statement context and note of each declaration, by name.

    Returns:
        A digest that changes with the prompt version, the note, and the code
        of the statement.
    """
    shown = shown_declaration(row, contexts)
    code = code_of(without_hints(shown.statement))
    substance = [PROMPT_VERSION, shown.note, code]
    encoded = json.dumps(substance, ensure_ascii=False).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=16).digest()
