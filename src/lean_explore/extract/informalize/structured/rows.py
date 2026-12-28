"""Split a declaration into the numbered rows that a model accounts for.

Every variable, assumption and part of the conclusion is one row. A model
that has to say what each row means, and where its description says it, does
not pass over an assumption.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

_OPENING, _CLOSING = "([{⦃⟨", ")]}⦄⟩"
_MODIFIERS = (
    r"(?:(?:private|protected|noncomputable|public|unsafe|partial|nonrec|scoped"
    r"|local|meta)\s+)*"
)
_DECLARATION = re.compile(
    rf"^(?:@\[[^\n]*\]\s*)?{_MODIFIERS}"
    r"(theorem|lemma|def|structure|abbrev|class inductive|class|instance"
    r"|inductive|opaque|axiom|example)",
    re.M,
)
_VARIABLES = re.compile(r"^\s*variable\b([\s\S]*?)(?=^\S|\Z)", re.M)
_ALSO_IN_SCOPE = re.compile(r"^-- Also in scope[^:]*:([^\n]*)", re.M)
_NAME = re.compile(r"^\s*(?:\(priority[^)]*\)\s*)?[^\s:({\[⦃]+(?:\.\{[^}]*\})?", re.S)
_MAX_ROW_CHARACTERS = 3000

IN_SCOPE = "in scope, counts only if the statement needs it"


@dataclass(frozen=True)
class Row:
    """One part of a declaration."""

    kind: str
    text: str


def without_comments(code: str) -> str:
    """Remove block comments and line comments."""
    kept, position = [], 0
    while (start := code.find("/-", position)) >= 0:
        # Searched for once: a package can hold any number of openings that
        # nothing closes.
        end = code.find("-/", start + 2)
        if end < 0:
            break
        kept.append(code[position:start])
        position = end + 2
    return re.sub(r"--[^\n]*", "", "".join(kept) + code[position:])


def _group_end(text: str, start: int) -> int:
    """Return where the bracket that opens at ``start`` is closed."""
    depth = 0
    for position in range(start, len(text)):
        depth += (text[position] in _OPENING) - (text[position] in _CLOSING)
        if depth == 0:
            return position + 1
    return len(text)


def _binders(text: str) -> tuple[list[str], str]:
    """Split the binder groups that a text begins with from the rest of it."""
    groups = []
    position = 0
    while position < len(text):
        if text[position].isspace():
            position += 1
        elif text[position] in "([{⦃":
            end = _group_end(text, position)
            groups.append(" ".join(text[position:end].split()))
            position = end
        else:
            break
    return groups, text[position:]


def _parts(kind: str, rest: str) -> Iterator[Row]:
    """Split what follows the binders: a conclusion, or the parts of a type."""
    if kind in ("theorem", "lemma", "axiom"):
        rest = re.sub(r"\s*:=\s*(by)?\s*$", "", rest.lstrip(":").strip())
        yield Row("conclusion", " ".join(rest.split())[:_MAX_ROW_CHARACTERS])
        return
    fields = (
        re.split(r"\n(?=  \S[^\n]*? : )", rest)
        if kind in ("structure", "class")
        else [rest]
    )
    for each in fields:
        if each.strip():
            yield Row("part", " ".join(each.split())[:_MAX_ROW_CHARACTERS])


def split_rows(code: str) -> list[Row]:
    """Split a declaration, with the variables above it, into rows.

    Args:
        code: The declaration without its proof.

    Returns:
        Its rows in order, each once.
    """
    also = [
        binder
        for found in _ALSO_IN_SCOPE.finditer(code)
        for binder in _binders(found[1])[0]
    ]
    code = without_comments(code)
    declaration = _DECLARATION.search(code)
    before, body, kind = code, "", ""
    if declaration:
        before, body = code[: declaration.start()], code[declaration.end() :]
        kind = declaration[1]
    rows = [
        Row("variable", binder)
        for found in _VARIABLES.finditer(before)
        for binder in _binders(found[1])[0]
    ]
    rows += [Row(IN_SCOPE, binder) for binder in also]
    if not re.match(r"\s*[:({\[⦃]", body):
        body = _NAME.sub("", body, count=1)
    assumptions, rest = _binders(body)
    rows += [Row("assumption", binder) for binder in assumptions]
    rows += _parts(kind, rest.strip())
    return list(dict.fromkeys(rows))


def render_sheet(rows: list[Row]) -> str:
    """Write the rows with their numbers."""
    return "\n".join(
        f"R{number} ({row.kind}): {row.text}" for number, row in enumerate(rows, 1)
    )


def named_rows(text: str, count: int) -> set[int]:
    """Read row numbers and ranges such as ``R1, R3-R5``.

    Args:
        text: The text that names rows.
        count: How many rows there are; higher numbers are left out.
    """
    named: set[int] = set()
    for first, last in re.findall(r"[AR]?(\d+)(?:\s*[-–]\s*[AR]?(\d+))?", text):
        end = min(int(last or first), count)
        named.update(range(int(first), end + 1))
    return named
