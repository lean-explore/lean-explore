"""Compare reconstructed statement contexts with the telescopes of a built environment.

Usage:
    python compare_statements.py contexts LEAN_ROOT OUT_DIR [--code SRC]
        [--known-names NAMES.txt] [--package mathlib] [--no-derive-names]
    python compare_statements.py compare STATEMENTS.jsonl OUT_DIR [--contexts DIR]

``contexts`` runs the extraction code under test the way the pipeline does
(``reader._read_rows``): it lists the package's files and context files from
the package root, calls ``lean_source_parser.parse_files`` with the same
arguments and passes the result to ``statement_contexts``. It writes every
parser declaration, its statement context and the scope it was resolved in
to ``contexts.jsonl`` and ``scopes.jsonl``. ``--code`` (or the environment
variable ``LEAN_EXPLORE_SRC``) selects the ``src`` directory to import the
Python code from; ``lean_source_parser`` comes from the running interpreter.
Names are derived as the pipeline derives them by default;
``--no-derive-names`` reads the files without derived names, as earlier
revisions did.

``compare`` joins those files with the output of ``DumpStatements.lean`` and
writes ``metrics.json`` and one JSON Lines file per mismatch category.

What is compared
================

The *telescope* of a constant is the list of leading Pi binders of its type,
as Lean stores it. The *shown statement* is the text the description step
receives: the declaration itself, the target of an alias, or the parent of a
generated constant, preceded by a ``variable`` line. Three binder lists are
read from it:

* V, the binders of the ``variable`` line, with binder updates such as
  ``{x}`` after ``(x : α)`` applied;
* O, the binders the shown declaration writes between its name and its colon;
* T, the binders its type opens with: ``∀``/``Π`` binder lists (a binder
  predicate such as ``∀ x ∈ s`` adds an anonymous hypothesis), dependent
  arrows ``(x : α) →`` and anonymous arrows ``p →``.

Instance assumptions
    The multiset of instance-implicit telescope binders against the ``[...]``
    binders of V, O and T. A source binder matches a Lean binder at level 1
    when the normalized types are equal, at level 2 when the written head
    resolves to Lean's class (equal, or a suffix at a dot) and the explicit
    arguments are equal after normalization, at level 3 when the head
    resolves and the arguments name the same identifiers, and at level 4
    when the head resolves, the arguments are as many (any number after
    ``@``) and Lean's arguments or the binder's dependencies use every local
    variable the written ones use (notation and coercions differ). Field
    notation (``p.IsPrime``, ``Language.empty.Structure M``) is read as the
    class applied to the receiver, and named arguments are dropped.
    Matching is one to one, best level first. The result is
    ``exact``, ``missing`` (a Lean instance is not shown), ``extra`` (a shown
    instance is not in Lean) or ``both``.

Named variables
    The multiset of names of non-instance binders that are not hygienic,
    against the names of the non-instance binders of V, O and T. A name in
    Lean only is missing, a name shown only is extra. For a name that occurs
    once on each side, the binder info and the type's dependencies on other
    binders are compared too.

What Lean adds that the source cannot show
    A missing name is not counted as a mismatch, and the declaration is not
    exact either, when it is an auto-bound implicit (no ``variable`` in scope
    declares it and the shown text uses it), or a binder of the type after
    the colon that T does not list (the name is bound there). A constructor's
    parameter written explicitly and implicit in Lean is such an addition too,
    and so is a projection's, or a class's instance parameter, which Lean
    makes implicit in its projections. The number of anonymous non-instance
    binders (arrows, ``_``) is compared as a count.

Fields and constructors
    A field shown under its structure's header has the header's binders,
    then ``self`` (``[self : C …]`` for a class), then its own binders. A
    field that names a header parameter again without a type, as ``(f)``,
    gives that parameter its brackets. A constructor of a structure has the
    header's binders, one binder per parent, then the fields. An alias may be
    shown a declaration of a context file, whose binders are read from that
    file.

Generated constants
    A constant an attribute generates is shown its parent's statement with a
    note, and so is an alias of one or of one direction of an equivalence;
    these are compared through the declaration shown. It is exact when the
    shown declaration
    is exact and the generated telescope has the shown declaration's shape
    (binder infos and names, position by position). Adding trailing binders,
    as ``simps`` and ``reassoc`` do, or dropping them, as ``ext_iff`` does,
    is a Lean addition; any other shape is a mismatch. A constant shown a
    declaration of a context file, which the environment dump may lack, is
    compared on its own telescope.

An anonymous instance named by a derived name states itself and is
compared as a written declaration.

A declaration is ``exact`` when every comparison agrees, ``lean-additions``
when the only differences are the additions above, and ``mismatch`` otherwise.
Each mismatch carries cause labels: the source pattern that produced it.
Only declarations the pipeline stores (``reader.is_stored``) are compared. A
stored declaration without a statement context is counted under
``skipped["no-statement-context"]``.

Normalization removes comments, coercion arrows (``↑ ⇑ ↥``), guillemets,
universe levels of ``Sort``/``Type`` and explicit universes, writes
``fun x ↦`` for ``λ x =>``, collapses whitespace and drops parentheses around
an atom or around the whole text.
"""

from __future__ import annotations

import argparse
import collections
import functools
import gzip
import importlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import indexable as rules

OPENING = "([{⦃⟨"
CLOSING = ")]}⦄⟩"

BRACKET_INFO = {
    "(": "default",
    "{": "implicit",
    "⦃": "strictImplicit",
    "{{": "strictImplicit",
    "[": "instImplicit",
    "": "default",
}
"""The binder info Lean gives each kind of bracket."""

_SUBSCRIPTS = "₀₁₂₃₄₅₆₇₈₉ₐₑₒₓₔₕₖₗₘₙₚₛₜᵢᵣᵤᵥᵦᵧᵨᵩᵪⱼ"
"""Subscripts, which Lean allows in identifiers."""


def _not_identifier_characters() -> str:
    """Letters Python counts as word characters that Lean does not.

    These are the modifier letters other than subscripts, which postfix
    notation such as ``αᵒᵈ``, ``Mˣ`` and ``Aᵀ`` uses, and ``λ``, ``Π``, ``Σ``.
    """
    modifiers = (
        chr(code)
        for code in range(0x80, 0x30000)
        if unicodedata.category(chr(code)) == "Lm" and chr(code) not in _SUBSCRIPTS
    )
    return re.escape("".join(modifiers) + "λΠΣ")


_NOT_IDENTIFIER = _not_identifier_characters()
_IDENTIFIER_PART = (
    rf"(?:(?![{_NOT_IDENTIFIER}{_SUBSCRIPTS}])[^\W\d])"
    rf"(?:(?![{_NOT_IDENTIFIER}])[\w'!?])*"
)
_IDENTIFIER = re.compile(
    rf"(?<![→≃↪⟶↠↣⇒]){_IDENTIFIER_PART}(?:\.{_IDENTIFIER_PART}|\.\d+)*"
    rf"(?!(?![{_NOT_IDENTIFIER}])[\w'!?]|\()"
)
"""A Lean identifier. One glued to an arrow, as ``L`` in ``→L[𝕜]``, is part
of the operator, and so is one directly before ``(``, as ``C`` in ``C(X, Y)``:
an argument must be preceded by whitespace (``argument`` in
``Lean/Parser/Term.lean``)."""

_LITERAL_TOKEN = re.compile(r"(?<=[^\s(\[{⟨,])(?:\[X\]|⟦X⟧|⸨X⸩|\[ε\]|\[T;T⁻¹\])")
"""Notation tokens that contain a letter: ``R[X]``, ``R⟦X⟧``, ``R[ε]``."""

_BINDER_KEYWORD = re.compile(
    r"(?:[∀∃][ᶠᵐ]|∀|Π₀|Πʳ|Π|Σ'|Σ|forall\b|∃!?|exists\b|fun\b|λ|∑'|∏'|∑ᶠ|∏ᶠ|∑|∏|⨆|⨅"
    r"|⋃(?!₀)|⋂(?!₀)|∫⁻|∫|∮|⨁|∐)(?![\w])"
)
"""Notation that binds names up to a comma or an arrow and extends right."""

_PI_KEYWORD = re.compile(r"(?:∀|Π|forall\b)(?![ᶠ\w])")

_LOW_PRECEDENCE = re.compile(r"(?<!\S)(?:↔|⟶|≅|≌|⊣|<\||\$|\|>|⟹)(?!\S)")
"""Infix operators that bind more loosely than ``→``: a top-level one means
the type is not an arrow."""

_ARROW = re.compile(r"(?<![\w'])→(?=\s|$)")

_BINDER_PREDICATE = re.compile(r"\s*(?:∈|∉|⊆|⊂|⊇|⊃|>|<|≥|≤|≠|∣)\s")

_UNIVERSE = re.compile(
    r"\b(Type|Sort)\b(?:\s*\*|\s+(?:\([^()]*\)|_|\d+|[^\W\d][\w'.]*))?"
)

_NOTATION_COMMAND = re.compile(
    r"\s*(?:@\[[^\]]*\]\s*)?(?:(?:local|scoped)\s+)?"
    r"(?:notation3?|macro|prefix|postfix|infixl?|infixr)\b"
)

_ATOM_IN_PARENTHESES = re.compile(r"\(\s*([^\s()\[\]{}⟨⟩,:]+)\s*\)")

KEYWORDS = frozenset(
    "fun λ let have show from by at with in if then else do match return "
    "Type Sort Prop forall exists".split()
)


# --------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------


def blank_comments(text: str) -> str:
    """Replace comments and string literals by spaces, keeping every offset.

    Block comments nest. A string literal keeps its quotes so that it still
    reads as a term.
    """
    out = list(text)
    index = 0
    length = len(text)
    while index < length:
        if text.startswith("/-", index):
            depth = 0
            start = index
            while index < length:
                if text.startswith("/-", index):
                    depth += 1
                    index += 2
                elif text.startswith("-/", index):
                    depth -= 1
                    index += 2
                    if depth == 0:
                        break
                else:
                    index += 1
            for position in range(start, min(index, length)):
                if out[position] != "\n":
                    out[position] = " "
        elif text.startswith("--", index):
            while index < length and text[index] != "\n":
                out[index] = " "
                index += 1
        elif text[index] == '"':
            index += 1
            while index < length and text[index] != '"':
                if text[index] != "\n":
                    out[index] = " "
                index += 2 if text[index] == "\\" else 1
            index += 1
        else:
            index += 1
    return "".join(out)


def closing_index(text: str, position: int) -> int:
    """Find the bracket that closes the one at ``position``, or the text's end."""
    depth = 0
    for index in range(position, len(text)):
        if text[index] in OPENING:
            depth += 1
        elif text[index] in CLOSING:
            depth -= 1
            if depth == 0:
                return index
    return len(text)


def top_level_positions(text: str) -> Iterator[int]:
    """Yield the offsets of characters outside every bracket."""
    depth = 0
    for index, character in enumerate(text):
        if character in OPENING:
            depth += 1
        elif character in CLOSING:
            depth = max(depth - 1, 0)
        elif depth == 0:
            yield index


def split_top_level(text: str) -> list[str]:
    """Split a term at whitespace outside brackets."""
    pieces: list[str] = []
    start = None
    depth = 0
    for index, character in enumerate(text):
        if character in OPENING:
            depth += 1
            start = index if start is None else start
        elif character in CLOSING:
            depth = max(depth - 1, 0)
        elif character.isspace() and depth == 0:
            if start is not None:
                pieces.append(text[start:index])
                start = None
            continue
        if start is None:
            start = index
    if start is not None:
        pieces.append(text[start:])
    return pieces


def find_top_level(text: str, pattern: re.Pattern[str]) -> re.Match[str] | None:
    """Find the first match of ``pattern`` that starts outside every bracket."""
    allowed = set(top_level_positions(text))
    for match in pattern.finditer(text):
        if match.start() in allowed:
            return match
    return None


def strip_outer_parentheses(text: str) -> str:
    """Remove parentheses that enclose the whole text."""
    text = text.strip()
    while text.startswith("(") and closing_index(text, 0) == len(text) - 1:
        text = text[1:-1].strip()
    return text


def identifiers(text: str) -> list[str]:
    """List the identifiers of a term, keywords excluded.

    A name between an operator symbol and ``[``, as ``c`` in ``≃+c[a, b]``,
    is part of the operator's token, and so is ``X`` in ``R[X]``. A name
    right after a dot, as in ``(f x).comp`` or ``.id 𝕜``, is a field or a
    constant, never a local; ``b`` in ``a..b`` is a local.
    """
    text = _LITERAL_TOKEN.sub(lambda match: " " * len(match[0]), text)
    found = []
    for match in _IDENTIFIER.finditer(text):
        name = match[0]
        if name in KEYWORDS:
            continue
        start = match.start()
        if text[start - 1 : start] == "." and text[start - 2 : start - 1] != ".":
            continue
        before = text[match.start() - 1] if match.start() else " "
        if (
            text.startswith("[", match.end())
            and not before.isspace()
            and not before.isalnum()
            and before not in "([{⟨,_'"
        ):
            continue
        found.append(name)
    return found


# --------------------------------------------------------------------------
# Source binders
# --------------------------------------------------------------------------


@dataclass
class SourceBinder:
    """One binder group as the shown statement writes it."""

    names: list[str]
    type: str
    bracket: str
    origin: str
    """``variable``, ``own`` or ``after``."""

    @property
    def is_instance(self) -> bool:
        """Whether the group is instance-implicit."""
        return self.bracket == "["


def _split_names_type(inner: str) -> tuple[list[str], str]:
    """Separate a binder group's names from its type at the top-level colon."""
    for index in top_level_positions(inner):
        if inner[index] == ":" and inner[index + 1 : index + 2] != "=":
            if index > 0 and inner[index - 1] == ":":
                continue
            return inner[:index].split(), inner[index + 1 :].strip()
    return [], inner.strip()


def _strip_default(type_text: str) -> str:
    """Remove a default value, ``(x : α := v)``, from a binder type."""
    for index in top_level_positions(type_text):
        if type_text.startswith(":=", index):
            return type_text[:index].strip()
    return type_text


def _instance_name(names: list[str]) -> bool:
    """Whether the text before an instance binder's colon is its one name."""
    return (
        len(names) == 1
        and names[0] not in KEYWORDS
        and _IDENTIFIER.fullmatch(names[0]) is not None
    )


def binder_group(bracket: str, inner: str, origin: str) -> SourceBinder:
    """Read one bracketed binder group."""
    if bracket == "{" and inner.startswith("{") and inner.endswith("}"):
        bracket, inner = "{{", inner[1:-1]
    names, type_text = _split_names_type(inner)
    if bracket == "[" and names and not _instance_name(names):
        # `[∀ t : s, Small t]` and `[DecidablePred fun x : α ↦ p x]` are
        # anonymous: the colon belongs to the `∀` or the `fun`.
        names, type_text = [], inner.strip()
    if not names and bracket != "[":
        # `{M}`, `(R)`, `(simpOnly := false)`: names without a type.
        return SourceBinder(_strip_default(inner).split(), "", bracket, origin)
    return SourceBinder(names, _strip_default(type_text), bracket, origin)


def parse_binder_list(text: str, origin: str) -> list[SourceBinder]:
    """Read the binders of a ``variable`` command or a declaration signature.

    Bracketed groups and bare identifiers outside brackets are binders;
    anything else (``.{u}``, a stray keyword) is skipped.
    """
    text = blank_comments(text)
    binders = []
    index = 0
    while index < len(text):
        character = text[index]
        if character in "([{⦃":
            end = closing_index(text, index)
            binders.append(binder_group(character, text[index + 1 : end], origin))
            index = end + 1
        elif character == "." and text.startswith(".{", index):
            index = closing_index(text, index + 1) + 1
        else:
            match = _IDENTIFIER.match(text, index)
            if match and match[0] not in KEYWORDS:
                binders.append(SourceBinder([match[0]], "", "", origin))
                index = match.end()
            else:
                index += 1
    return binders


def variable_line(statement: str) -> str | None:
    """Return the binders of the ``variable`` line of a statement context.

    The statement is the namespace line, the open lines, the variable line
    and the declaration. The variable line ends at the first line break
    outside brackets.
    """
    offset = 0
    for line in statement.split("\n"):
        if line.startswith(("namespace ", "open ")):
            offset += len(line) + 1
            continue
        break
    if not statement.startswith("variable ", offset):
        return None
    start = offset + len("variable ")
    masked = blank_comments(statement)
    for index in top_level_positions(masked[start:]):
        if masked[start + index] == "\n":
            return statement[start : start + index]
    return statement[start:]


_REGION_END = re.compile(r"(?<![\w.])(?:extends|where|deriving)(?![\w'])|:=|\|")


def own_binders(region: str) -> list[SourceBinder]:
    """Read the binders a declaration writes between its name and its type.

    ``region`` runs from the end of the name to the start of the type; a
    trailing colon, ``extends`` clause, ``where`` or ``:=`` ends it.
    """
    masked = blank_comments(region)
    end = find_top_level(masked, _REGION_END)
    if end is not None:
        region = region[: end.start()]
        masked = masked[: end.start()]
    colon = None
    for index in top_level_positions(masked):
        if masked[index] == ":" and masked[index + 1 : index + 2] != "=":
            colon = index
            break
    if colon is not None:
        region = region[:colon]
    return parse_binder_list(region, "own")


def _binder_list_end(text: str) -> int:
    """Find the comma that ends the binder list of ``∀ … ,``."""
    for index in top_level_positions(text):
        if text[index] == ",":
            return index
    return len(text)


def _pi_binders(binder_text: str) -> list[SourceBinder]:
    """Read the binders of one ``∀``/``Π`` binder list.

    The list is names with a binder predicate (``x y ∈ s``), names with one
    type (``x y : α``), or bare names and bracketed groups in any mix
    (``x (h : p x)``).
    """
    stripped = binder_text.strip()
    predicate = find_top_level(stripped, _BINDER_PREDICATE)
    if predicate is not None and re.fullmatch(
        r"(?:\s*[^\W\d][\w'!?]*)+\s*", stripped[: predicate.start()]
    ):
        names = identifiers(stripped[: predicate.start()])
        binders = [SourceBinder([name], "", "(", "after") for name in names]
        return binders + [SourceBinder([], "", "(", "after") for _ in names]
    names, type_text = _split_names_type(stripped)
    if names and not any(character in "([{⦃" for character in stripped.split(":")[0]):
        return [SourceBinder(names, type_text, "(", "after")]
    binders = parse_binder_list(stripped, "after")
    for binder in binders:
        if binder.bracket == "":
            binder.bracket = "("
    return binders


def after_colon_binders(type_text: str) -> list[SourceBinder]:
    """Read the binders a declaration's type opens with.

    These are the binders of leading ``∀``/``Π`` lists, of dependent arrows
    such as ``(x : α) →`` and of anonymous arrows ``p →``. An arrow is only
    read where no operator that binds more loosely (``↔``, ``⟶``, ``≅``,
    ``<|``, ``$``) stands at the top level, and only up to the first binder
    notation, which extends to the end.
    """
    text = strip_outer_parentheses(blank_comments(type_text or ""))
    binders: list[SourceBinder] = []
    for _ in range(200):
        keyword = _PI_KEYWORD.match(text)
        if keyword is not None:
            rest = text[keyword.end() :]
            end = _binder_list_end(rest)
            binders.extend(_pi_binders(rest[:end]))
            text = strip_outer_parentheses(rest[end + 1 :])
            continue
        scope_end = find_top_level(text, _BINDER_KEYWORD)
        head = text[: scope_end.start()] if scope_end else text
        if find_top_level(head, _LOW_PRECEDENCE) is not None:
            break
        arrow = find_top_level(head, _ARROW)
        if arrow is None:
            break
        domain = text[: arrow.start()].strip()
        if (
            domain
            and domain[0] in "([{⦃"
            and closing_index(domain, 0) == len(domain) - 1
        ):
            group = binder_group(domain[0], domain[1:-1], "after")
            # `(∀ s, p s) →` is an anonymous hypothesis, not a binder named `∀`.
            named = all(_IDENTIFIER.fullmatch(name) for name in group.names)
            if group.names and group.type and named:
                binders.append(group)
            elif domain[0] == "[":
                binders.append(group)
            else:
                binders.append(SourceBinder([], domain, "(", "after"))
        else:
            binders.append(SourceBinder([], domain, "(", "after"))
        text = strip_outer_parentheses(text[arrow.end() :])
    return binders


def expand(binders: Iterable[SourceBinder]) -> list[tuple[str | None, SourceBinder]]:
    """List each name of each binder; an anonymous binder counts once."""
    expanded: list[tuple[str | None, SourceBinder]] = []
    for binder in binders:
        if binder.names:
            expanded.extend((name, binder) for name in binder.names)
        else:
            expanded.append((None, binder))
    return expanded


# --------------------------------------------------------------------------
# Normalization and instance matching
# --------------------------------------------------------------------------


@functools.lru_cache(maxsize=1 << 18)
def normalize_type(text: str) -> str:
    """Reduce a type to what its source and its pretty-printed form share.

    See the module documentation for the rules.
    """
    text = blank_comments(text)
    text = re.sub(r"[↑⇑↥«»]", "", text)
    # Universe arguments, `Category.{v, u}`, and Mathlib's `Category*`.
    text = re.sub(r"\.\{[^{}]*\}", "", text)
    text = re.sub(r"(?<=[\w'])\*(?=[\s)\]}]|$)", "", text)
    text = re.sub(r"λ", "fun ", text)
    text = text.replace("=>", "↦")
    text = _UNIVERSE.sub(r"\1 _", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([(\[{⦃⟨]) ", r"\1", text)
    text = re.sub(r" ([)\]}⦄⟩,])", r"\1", text)
    previous = None
    while previous != text:
        previous = text
        text = _ATOM_IN_PARENTHESES.sub(r"\1", text)
        text = strip_outer_parentheses(text)
    return text.strip()


def normalize_argument(text: str) -> str:
    """Normalize one argument of a class; a type ascription is dropped.

    Source writes ``NeZero (1 : α)`` where Lean prints ``NeZero 1``, and
    ``fun x : α ↦ p x`` where Lean prints ``fun x ↦ p x``.
    """
    text = normalize_type(text)
    if text.startswith("fun "):
        text = re.sub(r"^fun ([^:↦]+?) : [^↦]+↦", r"fun \1 ↦", text)
        return re.sub(r"\(([^\s():]+) : [^()]+\)", r"\1", text)
    for index in top_level_positions(text):
        if text[index] == ":" and text[index + 1 : index + 2] != "=":
            return text[:index].strip()
    return re.sub(r"\(([^\s():]+) : [^()]+\)", r"\1", text)


@dataclass
class InstanceShape:
    """An instance type read as Pi binders, a head and explicit arguments."""

    pi: int
    head: str
    arguments: list[str]
    explicit: bool = False
    """Whether the head is written with ``@``, so implicit arguments appear."""


_NAMED_ARGUMENT = re.compile(r"\(\s*[^\W\d][\w'!?]*\s*:=")


def instance_shape(type_text: str, local_names: frozenset[str]) -> InstanceShape:
    """Read a written instance type as Lean's class application.

    Leading ``∀``/``Π`` binders and dependent arrows are counted. A head
    written with field notation on a local, as ``p.IsPrime`` or
    ``e.inverse.IsDenseSubsite``, is the last component applied to what
    precedes it. Named arguments, ``(α := α)``, are dropped: Lean prints them
    only when they are explicit.
    """
    text = normalize_type(type_text)
    pi = 0
    for _ in range(50):
        keyword = _PI_KEYWORD.match(text)
        if keyword is not None:
            rest = text[keyword.end() :]
            end = _binder_list_end(rest)
            pi += sum(max(len(binder.names), 1) for binder in _pi_binders(rest[:end]))
            text = strip_outer_parentheses(rest[end + 1 :])
            continue
        arrow = find_top_level(text, _ARROW)
        if arrow is None:
            break
        domain = text[: arrow.start()].strip()
        names = []
        if domain[:1] in "({⦃[":
            names, _ = _split_names_type(domain[1:-1])
        pi += max(len(names), 1)
        text = strip_outer_parentheses(text[arrow.end() :])
    pieces = split_top_level(text)
    if not pieces:
        return InstanceShape(pi, "", [])
    for index, piece in enumerate(pieces[1:], start=1):
        # `fun x ↦ …` and `<| t` run to the end: they are the last argument.
        if piece in ("<|", "$"):
            pieces = [*pieces[:index], " ".join(pieces[index + 1 :])]
            break
        if _BINDER_KEYWORD.fullmatch(piece):
            pieces = [*pieces[:index], " ".join(pieces[index:])]
            break
    explicit = pieces[0].startswith("@")
    head = pieces[0].lstrip("@")
    arguments = [
        strip_outer_parentheses(piece)
        for piece in pieces[1:]
        if not _NAMED_ARGUMENT.match(piece)
    ]
    parts = head.split(".")
    if len(parts) > 1 and parts[0] in local_names:
        # `x.f.C` is `C` applied to `x.f`: the last component is the field.
        arguments.insert(0, ".".join(parts[:-1]))
        head = parts[-1]
    elif head.startswith("(") and closing_index(head, 0) + 1 < len(head):
        # Field notation on a term, `(shiftFunctor C n).Additive`.
        end = closing_index(head, 0)
        if head[end + 1 : end + 2] == ".":
            arguments.insert(0, head[1:end].strip())
            head = head[end + 2 :]
    return InstanceShape(pi, head, arguments, explicit)


def head_matches(written: str, class_name: str | None) -> bool:
    """Whether a written head can name Lean's class: equal, or a suffix at a dot."""
    if not class_name or not written:
        return False
    written = written.removeprefix("_root_.")
    return class_name == written or class_name.endswith("." + written)


def skeleton(text: str, local_names: frozenset[str]) -> collections.Counter[str]:
    """Count the identifiers of a term the way two spellings share them.

    A dotted identifier on a local is the local and its field names, without
    numeric projections, which Lean may print as coercions (``↑w`` for
    ``w.1``); any other dotted identifier is its last component.
    """
    counter: collections.Counter[str] = collections.Counter()
    for name in identifiers(normalize_argument(text)):
        parts = name.split(".")
        if parts[0] in local_names:
            counter.update(part for part in parts if not part.isdigit())
        else:
            counter[parts[-1]] += 1
    return counter


def instance_match_level(
    written: SourceBinder, lean: dict[str, Any], local_names: frozenset[str]
) -> int:
    """Rate how well a written instance binder matches a Lean one.

    Returns:
        1 for equal normalized types, 2 for an equal head and arguments, 3
        for an equal head and argument identifiers, 4 for an equal head and
        as many arguments (any number after ``@``) whose local variables
        Lean's arguments or the binder's dependencies all use, and 0 for no
        match. Level 4 covers notation (``R[X]`` for
        ``Polynomial R``) and elaborated coercions (``Arborescence T`` for
        ``Arborescence (WideSubquiver.toType _ T)``).
    """
    if normalize_type(written.type) == normalize_type(lean.get("type", "")):
        return 1
    shape = instance_shape(written.type, local_names)
    class_name = lean.get("class")
    prefix, _, last = shape.head.rpartition(".")
    if prefix and not head_matches(shape.head, class_name):
        # Field notation on a constant: `Language.empty.Structure M` is
        # `Language.Structure Language.empty M`.
        shape = InstanceShape(
            shape.pi, last, [prefix, *shape.arguments], shape.explicit
        )
    if not head_matches(shape.head, class_name) or shape.pi != lean.get("pi", 0):
        return 0
    lean_arguments = [normalize_argument(argument) for argument in lean.get("args", [])]
    written_arguments = [normalize_argument(argument) for argument in shape.arguments]
    if written_arguments == lean_arguments:
        return 2
    lean_skeleton = collections.Counter()
    for argument in lean.get("args", []):
        lean_skeleton += skeleton(argument, local_names)
    written_skeleton = collections.Counter()
    for argument in shape.arguments:
        written_skeleton += skeleton(argument, local_names)
    written_skeleton.pop("_", None)
    if written_skeleton == lean_skeleton:
        return 3
    written_locals = {name for name in written_skeleton if name in local_names}
    # Implicit arguments are not printed: `DecidableRel Disjoint` stands for
    # `DecidableRel (@Disjoint α _ _)`. The binder's dependencies hold them.
    lean_locals = {name for name in lean_skeleton if name in local_names} | set(
        lean.get("dep_names", ())
    )
    same_count = len(shape.arguments) == len(lean_arguments)
    if (same_count or shape.explicit) and written_locals <= lean_locals:
        return 4
    return 0


def match_instances(
    written: list[SourceBinder],
    lean: list[dict[str, Any]],
    local_names: frozenset[str],
) -> tuple[list[tuple[int, int, int]], list[int], list[int]]:
    """Pair written and Lean instance binders one to one, best level first.

    Of two equal written binders the later is paired: a later ``variable``
    redeclares the names an earlier instance mentions, and Lean's instance is
    about the later ones.

    Returns:
        The pairs as (written index, Lean index, level), the unmatched
        written indices and the unmatched Lean indices.
    """
    levels = {
        (i, j): instance_match_level(binder, lean_binder, local_names)
        for i, binder in enumerate(written)
        for j, lean_binder in enumerate(lean)
    }
    pairs = []
    free_written = set(range(len(written)))
    free_lean = set(range(len(lean)))
    for level in (1, 2, 3, 4):
        for i in sorted(free_written, reverse=True):
            for j in sorted(free_lean):
                if levels[(i, j)] == level:
                    pairs.append((i, j, level))
                    free_written.discard(i)
                    free_lean.discard(j)
                    break
    return pairs, sorted(free_written), sorted(free_lean)


# --------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------


def user_name(name: str) -> str:
    """Drop Lean's private-name prefix ``_private.<module>.0.``."""
    if name.startswith("_private."):
        parts = name.split(".")
        if "0" in parts[1:]:
            return ".".join(parts[parts.index("0", 1) + 1 :])
    return name


def normalize_name(name: str) -> str:
    """Remove guillemets and a leading ``_root_.`` from a name."""
    return name.replace("«", "").replace("»", "").removeprefix("_root_.")


def lean_named(binders: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """List the non-instance Lean binders whose names were written."""
    return [
        (index, binder["name"])
        for index, binder in enumerate(binders)
        if binder["info"] != "instImplicit" and not binder.get("hygienic")
    ]


def source_named(expanded: list[tuple[str | None, SourceBinder]]) -> list[str]:
    """List the names of the non-instance source binders."""
    return [
        name
        for name, binder in expanded
        if name is not None and name != "_" and not binder.is_instance
    ]


def dependency_names(
    binders: list[dict[str, Any]], index: int, closure: bool = False
) -> set[str]:
    """Names of the non-instance, written binders a Lean binder's type uses."""
    seen: set[int] = set()
    waiting = list(binders[index].get("deps", []))
    while waiting:
        position = waiting.pop()
        if position in seen:
            continue
        seen.add(position)
        if closure:
            waiting.extend(binders[position].get("deps", []))
    return {
        binders[position]["name"]
        for position in seen
        if binders[position]["info"] != "instImplicit"
        and not binders[position].get("hygienic")
    }


_LOCAL_BINDING = re.compile(
    r"(?<![\w'])(?:let|have|set|obtain|rcases|intro|rintro)\s+(⟨[^⟩]*⟩|[^\W\d][\w'!?]*)"
)
"""``let x``, ``have h``, ``obtain ⟨a, b⟩``: tactic and term forms that bind."""

_FIELD_BINDING = re.compile(
    r"(?m)^[ \t]*[^\W\d][\w'!?.]*((?:[ \t]+[^\s:=()]+)+)[ \t]*:="
)
"""A field of a ``where`` structure instance with arguments, ``obj R := …``."""

_MATCH_ALTERNATIVE = re.compile(r"\|\s*([^|]*?)\s*=>")
"""A ``match`` alternative, ``| a, .some b => …``, which binds its pattern."""

_SET_BUILDER = re.compile(
    r"\{\s*(?:\(\s*([^\W\d][\w'!?]*)\s*:[^()]*\)|([^\W\d][\w'!?]*|⟨[^⟩]*⟩))"
    r"[^{}|/]*(?:\||//)"
)
"""Set-builder and subtype notation, ``{x | p x}``, ``{x ∈ s | p x}``,
``{(x : α) | p x}`` and ``{x : α // p x}``, which bind ``x``."""


def bound_in(text: str, pi_only: bool = False) -> set[str]:
    """Names that binder notation binds somewhere in a term.

    With ``pi_only``, only ``∀``/``Π`` binders count: the binders a
    telescope can hold.
    """
    bound: set[str] = set()
    for keyword in (_PI_KEYWORD if pi_only else _BINDER_KEYWORD).finditer(text):
        rest = text[keyword.end() :]
        end = len(rest)
        for index in top_level_positions(rest):
            if rest[index] in ",↦" or rest.startswith("=>", index):
                end = index
                break
        # `∀ᶠ x in l`, `∫ x in s`: the filter or set is not bound.
        segment = re.split(r"\s+in\s+", rest[:end], maxsplit=1)[0]
        for binder in _pi_binders(segment):
            bound.update(name for name in binder.names if not name.startswith("⟨"))
        if segment.strip().startswith("⟨"):
            # `fun ⟨a, b⟩ ↦ …` binds the names of the pattern.
            bound.update(identifiers(segment))
    # A dependent arrow, `(n : ℕ) → …`, binds its names too.
    for match in re.finditer(r"[({⦃\[]", text):
        end = closing_index(text, match.start())
        if re.match(r"\s*→", text[end + 1 :]):
            names, type_text = _split_names_type(text[match.start() + 1 : end])
            if type_text:
                bound.update(names)
    if not pi_only:
        for pattern in (
            _LOCAL_BINDING,
            _FIELD_BINDING,
            _MATCH_ALTERNATIVE,
            _SET_BUILDER,
        ):
            for match in pattern.finditer(text):
                bound.update(identifiers(next(filter(None, match.groups()), "")))
    return bound


def type_mentions(type_text: str, candidates: set[str]) -> set[str]:
    """Names among ``candidates`` that a written type mentions freely.

    Universe levels, as ``u`` in ``Type u``, are not mentions.
    """
    text = normalize_type(type_text)
    mentioned = {name.split(".")[0] for name in identifiers(text)}
    return (mentioned - bound_in(text)) & candidates


# --------------------------------------------------------------------------
# Comparing one declaration
# --------------------------------------------------------------------------


@dataclass
class Shown:
    """The binders a shown statement gives a declaration."""

    variables: list[SourceBinder]
    own: list[SourceBinder]
    after: list[SourceBinder]

    @property
    def all(self) -> list[SourceBinder]:
        """V, O and T in order."""
        return self.variables + self.own + self.after


BINDER_KINDS = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "instance",
        "structure",
        "class",
        "class_abbrev",
        "class_inductive",
        "inductive",
        "coinductive",
        "constructor",
        "irreducible_def",
        "opaque",
        "axiom",
        "alias",
        "field",
        "parent_projection",
        "example",
    }
)
"""Parser kinds whose signature is a binder list and a type. Commands such as
``syntax``, ``macro``, ``notation`` and ``simproc`` write other syntax there."""


def shown_binders(statement: str, shown: dict[str, Any]) -> Shown:
    """Read V, O and T from a statement context and its shown declaration."""
    line = variable_line(statement)
    has_binders = shown.get("kind", "theorem") in BINDER_KINDS
    return Shown(
        apply_binder_updates(parse_binder_list(line, "variable")) if line else [],
        own_binders(shown.get("binders_text") or "") if has_binders else [],
        after_colon_binders(shown.get("type_text") or "") if has_binders else [],
    )


def apply_binder_updates(binders: list[SourceBinder]) -> list[SourceBinder]:
    """Apply binder updates, as ``{x}`` after ``(x : α)``, to the declarations.

    A bracketed group without a type whose names were all declared earlier
    changes those declarations' brackets (``replaceBinderAnnotation`` in
    ``Lean/Elab/BuiltinCommand.lean``): ``[t : T] {t}`` declares ``{t : T}``.
    """
    result: list[SourceBinder] = []
    for binder in binders:
        declared = {
            name for earlier in result if earlier.type for name in earlier.names
        }
        if (
            binder.type
            or not binder.bracket
            or not binder.names
            or not set(binder.names) <= declared
        ):
            result.append(binder)
            continue
        for name in binder.names:
            index = max(
                position
                for position, earlier in enumerate(result)
                if earlier.type and name in earlier.names
            )
            earlier = result[index]
            updated = SourceBinder([name], earlier.type, binder.bracket, earlier.origin)
            rest = [other for other in earlier.names if other != name]
            result[index : index + 1] = [
                *(
                    [SourceBinder(rest, earlier.type, earlier.bracket, earlier.origin)]
                    if rest
                    else []
                ),
                updated,
            ]
    return result


@dataclass
class Comparison:
    """How a shown statement's assumptions differ from Lean's telescope."""

    status: str = "exact"
    instances: str = "exact"
    missing_instances: list[int] = field(default_factory=list)
    """Positions in the telescope of instance binders that are not shown."""
    extra_instances: list[SourceBinder] = field(default_factory=list)
    instance_levels: list[int] = field(default_factory=list)
    missing_names: list[str] = field(default_factory=list)
    extra_names: list[str] = field(default_factory=list)
    info: list[tuple[str, str, str]] = field(default_factory=list)
    """Names whose binder info differs: name, shown bracket, Lean info."""
    types: list[tuple[str, list[str], list[str]]] = field(default_factory=list)
    """Names whose shown type mentions a variable Lean's type does not use:
    name, variables shown, variables in Lean."""
    type_text: list[str] = field(default_factory=list)
    """Names whose shown type names other constants than Lean's; reported,
    not counted, since notation differs."""
    additions: list[tuple[str, str]] = field(default_factory=list)
    """What Lean adds that the source cannot show: label and name."""
    anonymous: tuple[int, int] = (0, 0)
    """Anonymous non-instance binders: in Lean, shown."""

    def finish(self) -> Comparison:
        """Set the statuses from the differences found."""
        if self.missing_instances and self.extra_instances:
            self.instances = "both"
        elif self.missing_instances:
            self.instances = "missing"
        elif self.extra_instances:
            self.instances = "extra"
        if (
            self.instances != "exact"
            or self.missing_names
            or self.extra_names
            or self.info
            or self.types
        ):
            self.status = "mismatch"
        elif self.additions or self.anonymous[0] != self.anonymous[1]:
            self.status = "lean-additions"
        return self


@dataclass
class Facts:
    """What is known about a declaration's surroundings in the source."""

    scope_names: frozenset[str] = frozenset()
    """Names of every variable in the scope the code under test records."""
    declared_names: frozenset[str] = frozenset()
    """Names that some ``variable`` command earlier in the file declares."""
    notations: tuple[tuple[str, frozenset[str]], ...] = ()
    """Earlier notation commands of the file: a token and the names its
    expansion uses."""


def _compare_names(
    result: Comparison,
    lean: list[dict[str, Any]],
    expanded: list[tuple[str | None, SourceBinder]],
    statement: str,
    type_text: str,
    facts: Facts,
) -> None:
    """Compare the named variables and sort out what Lean adds."""
    lean_names = collections.Counter(name for _, name in lean_named(lean))
    shown_names = collections.Counter(source_named(expanded))
    mentioned = {name.split(".")[0] for name in identifiers(blank_comments(statement))}
    after_bound = bound_in(blank_comments(type_text or ""), pi_only=True) | {
        name for binder in after_colon_binders(type_text or "") for name in binder.names
    }
    for name, count in (lean_names - shown_names).items():
        for _ in range(count):
            if name in after_bound:
                result.additions.append(("after-colon-binder", name))
            elif (
                name not in facts.scope_names
                and name not in facts.declared_names
                and name in mentioned
            ):
                result.additions.append(("auto-bound", name))
            else:
                result.missing_names.append(name)
    for name, count in (shown_names - lean_names).items():
        result.extra_names.extend([name] * count)
    lean_anonymous = sum(
        1
        for binder in lean
        if binder["info"] != "instImplicit" and binder.get("hygienic")
    )
    shown_anonymous = sum(
        1
        for name, binder in expanded
        if (name is None or name == "_") and not binder.is_instance
    )
    result.anonymous = (lean_anonymous, shown_anonymous)


def _compare_unique(
    result: Comparison,
    lean: list[dict[str, Any]],
    expanded: list[tuple[str | None, SourceBinder]],
) -> None:
    """Compare binder info and type dependencies of names unique on both sides."""
    lean_positions: dict[str, list[int]] = collections.defaultdict(list)
    for index, name in lean_named(lean):
        lean_positions[name].append(index)
    shown_binder: dict[str, list[SourceBinder]] = collections.defaultdict(list)
    for name, binder in expanded:
        if name is not None and not binder.is_instance:
            shown_binder[name].append(binder)
    candidates = set(lean_positions) & set(shown_binder)
    for name in sorted(candidates):
        if len(lean_positions[name]) != 1 or len(shown_binder[name]) != 1:
            continue
        index, binder = lean_positions[name][0], shown_binder[name][0]
        lean_info = lean[index]["info"]
        if (
            binder.bracket in ("(", "{", "⦃", "{{")
            and BRACKET_INFO[binder.bracket] != lean_info
        ):
            result.info.append((name, binder.bracket, lean_info))
        if not binder.type:
            continue
        # A variable the shown type mentions must occur in Lean's type: if it
        # does not, the type shown is not the one Lean elaborated.
        written = type_mentions(binder.type, candidates - {name})
        direct = dependency_names(lean, index) & candidates
        if not written <= direct:
            result.types.append((name, sorted(written), sorted(direct)))
        if normalized_constants(binder.type) != normalized_constants(
            lean[index]["type"]
        ):
            result.type_text.append(name)


def normalized_constants(text: str) -> set[str]:
    """Last components of the identifiers of a type that are not single letters."""
    found = set()
    for name in identifiers(normalize_type(text)):
        last = name.split(".")[-1]
        if len(last) > 1 and not last[-1].isdigit():
            found.add(last)
    return found


def with_dependency_names(lean: list[dict[str, Any]], index: int) -> dict[str, Any]:
    """A Lean binder with the names of the binders its type depends on."""
    names = [lean[position]["name"] for position in lean[index].get("deps", [])]
    return {**lean[index], "dep_names": names}


def compare_declaration(
    statement: str,
    shown: dict[str, Any],
    lean: list[dict[str, Any]],
    facts: Facts,
) -> tuple[Comparison, Shown]:
    """Compare a shown statement's assumptions with a Lean telescope."""
    binders = shown_binders(statement, shown)
    everything = binders.all
    expanded = expand(everything)
    local_names = frozenset(name for name, _ in expanded if name) | frozenset(
        binder["name"] for binder in lean
    )
    written_instances = [binder for binder in everything if binder.is_instance]
    lean_instance_positions = [
        index for index, binder in enumerate(lean) if binder["info"] == "instImplicit"
    ]
    pairs, extra, missing = match_instances(
        written_instances,
        [with_dependency_names(lean, index) for index in lean_instance_positions],
        local_names,
    )
    result = Comparison(
        missing_instances=[lean_instance_positions[index] for index in missing],
        extra_instances=[written_instances[index] for index in extra],
        instance_levels=[level for _, _, level in pairs],
    )
    _compare_names(
        result, lean, expanded, statement, shown.get("type_text") or "", facts
    )
    _compare_unique(result, lean, expanded)
    return result.finish(), binders


def compare_shape(shown: list[dict[str, Any]], generated: list[dict[str, Any]]) -> str:
    """Compare a generated constant's telescope with its shown declaration's.

    Returns:
        ``same`` when binder infos and names agree position by position,
        ``extended`` when the generated telescope adds trailing binders,
        ``shortened`` when it drops trailing binders, and ``differs``
        otherwise. Hygienic names agree with each other, and any binder may
        have become implicit: ``ext`` and ``simps``
        lemmas take a structure's parameters implicitly, and an ``ext_iff``
        lemma states the hypotheses of its ``ext`` lemma after the colon.
    """
    for left, right in zip(shown, generated, strict=False):
        relaxed = left["info"] != "implicit" and right["info"] in (
            "implicit",
            "strictImplicit",
        )
        if left["info"] != right["info"] and not relaxed:
            return "differs"
        if left.get("hygienic") != right.get("hygienic"):
            return "differs"
        if not left.get("hygienic") and left["name"] != right["name"]:
            return "differs"
    if len(generated) < len(shown):
        return "shortened"
    return "same" if len(generated) == len(shown) else "extended"


# --------------------------------------------------------------------------
# The contexts stage: run the extraction code under test
# --------------------------------------------------------------------------


@dataclass
class Pipeline:
    """The modules of the extraction code under test."""

    parser: Any
    reader: Any
    statement_context: Any
    context: Any
    registry: Any


def load_pipeline(code_root: Path | None) -> Pipeline:
    """Import the extraction code from ``code_root``, the ``src`` directory."""
    if code_root is not None:
        sys.path.insert(0, str(code_root))
    reader = importlib.import_module("lean_explore.extract.source.reader")
    parser = reader.load_parser()
    if not hasattr(parser, "scopes"):
        # The recorded scope decides which missing names are auto-bound.
        raise RuntimeError(
            f"{parser.__file__} has no `scopes`: build lean_source_parser from "
            "this revision"
        )
    return Pipeline(
        parser=parser,
        reader=reader,
        statement_context=importlib.import_module(
            "lean_explore.extract.source.statement_context"
        ),
        context=importlib.import_module("lean_explore.extract.source.context"),
        registry=importlib.import_module("lean_explore.extract.packages.registry"),
    )


def _span(span: list[int] | None) -> list[int] | None:
    """Keep the line and column fields of a parser span."""
    return None if span is None else [span[1], span[2], span[4], span[5]]


def _file_scopes(pipeline: Pipeline, source: bytes) -> dict[int, dict[str, Any]]:
    """The scope at each command of a file, as the parser under test replays it.

    Keyed by the byte offset where the command starts.
    """
    return {
        entry["offset"]: {
            "namespace": entry["namespace"],
            "opens": list(entry["opens"]),
            "binders": [
                [list(variable["names"]), variable["type"], variable["bracket"]]
                for variable in entry["variables"]
            ],
            "included": list(entry["included"]),
            "omitted": list(entry["omitted"]),
            "omitted_positions": list(entry["omitted_positions"]),
        }
        for entry in pipeline.parser.scopes(source)
    }


_PRIORITY = re.compile(rb"\s*\(\s*priority\s*:=")


def _after_priority(source: bytes, start: int) -> int:
    """Skip the ``(priority := …)`` that may follow the ``instance`` keyword.

    An anonymous instance has no name before it, so it would otherwise read
    as a binder with a default value.
    """
    match = _PRIORITY.match(source, start)
    if match is None:
        return start
    depth = 0
    for index in range(source.index(b"(", start), len(source)):
        depth += {40: 1, 41: -1}.get(source[index], 0)
        if depth == 0:
            return index + 1
    return start


def _declaration_record(
    declaration: dict[str, Any], source: bytes, stored: bool
) -> dict[str, Any]:
    """Keep what the comparison needs of one parser declaration."""
    selection, signature, type_span = (
        declaration["selection"],
        declaration["signature"],
        declaration["type"],
    )
    region = ""
    if declaration["name"] and signature is not None:
        end = type_span[0] if type_span else signature[3]
        begin = selection[3]
        if source[selection[0] : selection[3]] == b"instance":
            begin = _after_priority(source, begin)
        region = source[begin:end].decode("utf-8", "replace")
    return {
        "file": declaration["file"],
        "module": declaration["module"],
        "index": declaration["index"],
        "name": declaration["name"],
        "kind": declaration["kind"],
        "generated": declaration["generated"],
        "approximate": declaration["approximate"],
        "low_confidence": declaration.get("low_confidence", False),
        "origin": declaration["origin"],
        "parent": declaration["parent"],
        "modifiers": declaration["modifiers"],
        "attributes": declaration.get("attributes") or [],
        "range": _span(declaration["range"]),
        "selection": _span(selection),
        "stored": stored,
        "binders_text": region,
        "type_text": declaration.get("type_text"),
    }


def _own_statements(
    parsed: list[list[dict[str, Any]]], contexts: list[dict[int, Any]]
) -> dict[str, tuple[str, int]]:
    """Map each statement a declaration states itself to that declaration.

    An alias or a generated constant is shown another declaration's
    statement; this finds which one.
    """
    own: dict[str, tuple[str, int]] = {}
    for declarations, file_contexts in zip(parsed, contexts, strict=True):
        for declaration in declarations:
            context = file_contexts.get(declaration["index"])
            if context is not None and context.note is None:
                own.setdefault(
                    context.statement, (declaration["file"], declaration["index"])
                )
    return own


INDUCTIVE_KINDS = frozenset({"inductive", "coinductive", "class_inductive"})


def _add_inductive_header(
    record: dict[str, Any],
    declaration: dict[str, Any],
    by_index: dict[int, dict[str, Any]],
    source: bytes,
) -> None:
    """Read a constructor's parameters from its type's header when it is shown.

    A constructor shown below its inductive type's header has the header's
    binders as its parameters, before its own binders. They are kept in
    ``parameters_text`` as well, since Lean makes them implicit.
    """
    parent = by_index.get(declaration["parent"])
    if declaration["kind"] != "constructor" or parent is None:
        return
    if parent["kind"] not in INDUCTIVE_KINDS or parent["signature"] is None:
        return
    signature = parent["signature"]
    header = source[signature[0] : signature[3]].decode("utf-8", "replace")
    if header not in (record.get("statement") or ""):
        return
    end = parent["type"][0] if parent["type"] else signature[3]
    parameters = source[parent["selection"][3] : end].decode("utf-8", "replace")
    # Without the colon before the header's type, which would end the
    # constructor's own binders as well.
    parameters = re.sub(r":\s*$", "", parameters)
    record["parameters_text"] = parameters
    record["binders_text"] = parameters + " " + record["binders_text"]


STRUCTURE_KINDS = frozenset({"structure", "class"})


def _header_parameters(parent: dict[str, Any], source: bytes) -> str:
    """The binders a structure's header writes between its name and its type.

    The ``extends`` clause and the colon before the type are left out.
    """
    end = parent["type"][0] if parent["type"] else parent["signature"][3]
    region = source[parent["selection"][3] : end].decode("utf-8", "replace")
    found = find_top_level(blank_comments(region), _REGION_END)
    if found is not None:
        region = region[: found.start()]
    return re.sub(r":\s*$", "", region)


def _in_group(declaration: dict[str, Any], source: bytes) -> str | None:
    """The bracket of a field written in a group, ``(a b : T)``, or None.

    Such a field's own region is the rest of the group, not binders.
    """
    before = source[declaration["signature"][0] : declaration["selection"][0]]
    opened: list[str] = []
    for character in blank_comments(before.decode("utf-8", "replace")):
        if character in "([{⦃":
            opened.append(character)
        elif character in ")]}⦄" and opened:
            opened.pop()
    return opened[-1] if opened else None


def _field_binder(declaration: dict[str, Any], source: bytes) -> str | None:
    """A field as the argument of its structure's constructor, ``(f : T)``."""
    type_text = declaration.get("type_text")
    if not type_text:
        return None
    name = (declaration["name"] or "").rsplit(".", 1)[-1]
    bracket = _in_group(declaration, source)
    if bracket is None:
        end = declaration["type"][0] if declaration["type"] else declaration["selection"][3]
        region = source[declaration["selection"][3] : end].decode("utf-8", "replace")
        own = own_binders(region)
        if own:
            written = " ".join(render_binder(binder) for binder in own)
            type_text = f"∀ {written}, {type_text}"
        bracket = "("
    closing = {"(": ")", "{": "}", "[": "]", "⦃": "⦄"}[bracket]
    return f"{bracket}{name} : {type_text}{closing}"


def _field_updates(parameters: str, own: str) -> tuple[str, str]:
    """Apply a field's binder updates to its structure's header binders.

    A field may name parameters of the header again without a type, as
    ``(f)`` or ``[inst]``; the projection then takes them in those brackets.
    Returns the header binders and the field's own binders, both updated.
    """
    header = own_binders(parameters)
    declared = {name for binder in header if binder.type for name in binder.names}
    updates, kept = [], []
    for binder in own_binders(own):
        names = binder.names or (
            [binder.type] if binder.is_instance and binder.type in declared else []
        )
        if (binder.names and binder.type) or not names or not set(names) <= declared:
            kept.append(binder)
        else:
            updates.append(SourceBinder(names, "", binder.bracket, binder.origin))
    if not updates:
        return parameters, own
    updated = apply_binder_updates(header + updates)
    return (
        " " + " ".join(render_binder(binder) for binder in updated),
        " ".join(render_binder(binder) for binder in kept),
    )


def _add_structure_header(
    record: dict[str, Any],
    declaration: dict[str, Any],
    by_index: dict[int, dict[str, Any]],
    source: bytes,
) -> None:
    """Read the binders of a field or constructor shown under its structure's header.

    A projection takes the structure's parameters, then ``self``, then the
    field's own binders; a class's ``self`` is instance-implicit. A
    constructor takes the parameters, one binder for each parent the
    structure extends, then the fields. The parameters are kept in
    ``parameters_text`` as well, since Lean makes them implicit.
    """
    parent = by_index.get(declaration["parent"])
    if parent is None or parent["kind"] not in STRUCTURE_KINDS:
        return
    if declaration["kind"] not in ("field", "constructor"):
        return
    if parent["signature"] is None or not parent["name"]:
        return
    signature = parent["signature"]
    header = source[signature[0] : signature[3]].decode("utf-8", "replace")
    if header not in (record.get("statement") or ""):
        return
    parameters = _header_parameters(parent, source)
    record["parameters_text"] = parameters
    if declaration["kind"] == "field":
        explicit = [
            name
            for binder in parse_binder_list(
                variable_line(record["statement"]) or "", "variable"
            )
            + own_binders(parameters)
            if binder.bracket == "("
            for name in binder.names
        ]
        applied = " ".join([parent["name"], *explicit])
        own = "" if _in_group(declaration, source) else record["binders_text"]
        parameters, own = _field_updates(parameters, own)
        self_binder = (
            f"[self : {applied}]" if parent["kind"] == "class" else f"(self : {applied})"
        )
        record["self_text"] = self_binder
        record["binders_text"] = f"{parameters} {self_binder} {own}"
        return
    members = [
        other
        for other in by_index.values()
        if other["parent"] == declaration["parent"]
        and other["kind"] in ("parent_projection", "field")
    ]
    arguments = []
    for member in sorted(members, key=lambda other: other["kind"] == "field"):
        if member["kind"] == "parent_projection":
            name = (member["name"] or "").rsplit(".", 1)[-1]
            written = source[member["signature"][0] : member["signature"][3]]
            arguments.append(f"({name} : {written.decode('utf-8', 'replace')})")
        elif (binder := _field_binder(member, source)) is not None:
            arguments.append(binder)
    record["binders_text"] = " ".join([parameters, *arguments])


class _ScopeWriter:
    """Write each distinct scope once and hand out its identifier."""

    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self._ids: dict[str, int] = {}

    def identify(self, scope: dict[str, Any]) -> int:
        text = json.dumps(scope, ensure_ascii=False)
        if text not in self._ids:
            self._ids[text] = len(self._ids)
            self._handle.write(f'{{"id": {self._ids[text]}, "scope": {text}}}\n')
        return self._ids[text]


def _context_flags(
    pipeline: Pipeline,
    paths: list[Path],
    parsed: list[list[dict[str, Any]]],
    context_paths: list[Path],
) -> list[dict[int, tuple[str, list[str], list[Any]]]] | None:
    """The confidence, heuristics and shown declaration of each statement context.

    By file and index; the shown declaration is its file name and index, the
    path of a context file for a declaration of a dependency. None when the
    parser under test does not report them.
    """
    try:
        written = pipeline.parser.statement_contexts(
            [str(path) for path in paths],
            declarations=parsed,
            context_paths=[str(path) for path in context_paths],
            structured=True,
        )
    except TypeError:
        return None
    if not written or "confidence" not in next(
        (entry for file in written for entry in file.values()), {}
    ):
        return None
    names = [
        declarations[0]["file"] if declarations else None for declarations in parsed
    ] + [str(path) for path in context_paths]
    return [
        {
            index: (
                entry["confidence"],
                list(entry["heuristics"]),
                [names[entry["shown"][0]], entry["shown"][1]],
            )
            for index, entry in file.items()
        }
        for file in written
    ]


def _write_file_records(
    pipeline: Pipeline,
    path: Path,
    declarations: list[dict[str, Any]],
    file_contexts: dict[int, Any],
    own: dict[str, tuple[str, int]],
    state: dict[str, Any],
) -> None:
    """Write the records of one file's declarations."""
    source = path.read_bytes()
    scopes = _file_scopes(pipeline, source)
    counts, seen, scopes_writer = state["counts"], state["seen"], state["scopes"]
    by_index = {declaration["index"]: declaration for declaration in declarations}
    for declaration in declarations:
        name = declaration["name"]
        stored = bool(name) and pipeline.reader.is_stored(declaration, False)
        if stored and name in seen:
            # The pipeline keeps the first declaration of a name.
            stored = False
            counts["duplicate_name"] += 1
        if stored:
            seen.add(name)
        record = _declaration_record(declaration, source, stored)
        context = file_contexts.get(declaration["index"])
        if context is not None:
            record["statement"] = context.statement
            record["note"] = context.note
            _add_inductive_header(record, declaration, by_index, source)
            _add_structure_header(record, declaration, by_index, source)
            shown = (
                (declaration["file"], declaration["index"])
                if context.note is None
                else own.get(context.statement)
            )
            record["shown"] = list(shown) if shown else None
            flags = state.get("flags", {}).get(declaration["index"])
            if flags is not None:
                record["confidence"], record["heuristics"], record["shown"] = flags
        states_itself = context is not None and context.note is None
        if scopes and (states_itself or not declaration["generated"]):
            start = declaration["range"][0]
            earlier = [offset for offset in scopes if offset <= start]
            if earlier:
                record["scope"] = scopes_writer.identify(scopes[max(earlier)])
        state["out"].write(json.dumps(record, ensure_ascii=False) + "\n")
        counts["declarations"] += 1
        counts["with_context"] += context is not None
        counts["stored"] += stored


def _write_context_records(
    pipeline: Pipeline,
    context_paths: list[Path],
    flags: list[dict[int, tuple[str, list[str], list[Any]]]] | None,
    contexts: list[dict[int, Any]],
    state: dict[str, Any],
) -> None:
    """Write the records of the context files' declarations that aliases are shown.

    An alias of a dependency's declaration is shown that declaration's
    statement, and its binders are read from these records. They carry
    ``context`` and are neither stored nor compared themselves.
    """
    paths = {str(path): path for path in context_paths}
    wanted: dict[str, dict[int, str]] = collections.defaultdict(dict)
    for file_flags, file_contexts in zip(flags or [], contexts, strict=False):
        for index, (_, _, (label, shown)) in file_flags.items():
            if label in paths:
                wanted[label].setdefault(shown, file_contexts[index].statement)
    for label, statements in sorted(wanted.items()):
        source = paths[label].read_bytes()
        declarations = pipeline.parser.parse(
            source.decode("utf-8", "replace"), file=label, module=label, text=True
        )
        scopes = _file_scopes(pipeline, source)
        by_index = {declaration["index"]: declaration for declaration in declarations}
        for index, statement in sorted(statements.items()):
            declaration = by_index[index]
            record = _declaration_record(declaration, source, False)
            record["context"] = True
            record["statement"] = statement
            _add_inductive_header(record, declaration, by_index, source)
            _add_structure_header(record, declaration, by_index, source)
            del record["statement"]
            start = declaration["range"][0]
            earlier = [offset for offset in scopes if offset <= start]
            if earlier:
                record["scope"] = state["scopes"].identify(scopes[max(earlier)])
            state["out"].write(json.dumps(record, ensure_ascii=False) + "\n")
            state["counts"]["context_declarations"] += 1


def build_contexts(
    pipeline: Pipeline,
    lean_root: Path,
    package: str,
    known_names: list[str],
    out_dir: Path,
    derive_names: bool = True,
) -> dict[str, Any]:
    """Write every parser declaration with its statement context and scope.

    The files, context files and parser arguments are those of
    ``reader.extract_source_package`` and ``reader._read_rows`` with the
    default settings, or without derived names.
    """
    configuration = pipeline.registry.PACKAGE_REGISTRY[package]
    source_root = lean_root / package / "source"
    subdirectory = configuration.source_subdirectory.strip("/")
    if subdirectory:
        source_root = source_root / subdirectory
    context_paths = pipeline.context.context_source_files(lean_root, configuration)
    paths = pipeline.reader.package_files(
        source_root, configuration.should_include_module
    )
    started = time.monotonic()
    parsed = pipeline.parser.parse_files(
        [str(path) for path in paths],
        root=str(source_root),
        text=True,
        context_paths=[str(path) for path in context_paths],
        references=True,
        known_names=known_names,
        include_approximate=False,
        **({"derive_names": True} if derive_names else {}),
    )
    parsed_at = time.monotonic()
    contexts = pipeline.statement_context.statement_contexts(
        pipeline.parser, paths, parsed, context_paths
    )
    contexts_at = time.monotonic()
    own = _own_statements(parsed, contexts)
    flags = _context_flags(pipeline, paths, parsed, context_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter[str] = collections.Counter()
    with (
        open(out_dir / "contexts.jsonl", "w", encoding="utf-8") as out,
        open(out_dir / "scopes.jsonl", "w", encoding="utf-8") as scopes_file,
    ):
        state = {
            "counts": counts,
            "seen": set(),
            "scopes": _ScopeWriter(scopes_file),
            "out": out,
        }
        for position, (path, declarations, file_contexts) in enumerate(
            zip(paths, parsed, contexts, strict=True)
        ):
            state["flags"] = flags[position] if flags is not None else {}
            _write_file_records(pipeline, path, declarations, file_contexts, own, state)
        _write_context_records(pipeline, context_paths, flags, contexts, state)
    return {
        "package": package,
        "source_root": str(source_root),
        "files": len(paths),
        "context_files": len(context_paths),
        "known_names": len(known_names),
        "derive_names": derive_names,
        "parser_module": getattr(pipeline.parser, "__file__", None),
        "code_module": getattr(pipeline.statement_context, "__file__", None),
        "parse_seconds": round(parsed_at - started, 1),
        "statement_context_seconds": round(contexts_at - parsed_at, 1),
        **counts,
    }


def read_known_names(path: Path | None, prefixes: tuple[str, ...]) -> list[str]:
    """Read the dependencies' constant names, which the pipeline passes on.

    The pipeline passes the names it extracted from the package's
    dependencies; these are the environment's names of the dependencies'
    modules, without internal names.
    """
    if path is None:
        return []
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        module, _, name = line.strip().rpartition("\t")
        if not name or any(part.startswith("_") for part in name.split(".")):
            continue
        if not prefixes or any(
            module == prefix or module.startswith(prefix + ".") for prefix in prefixes
        ):
            names.append(name)
    return names


def contexts_main(arguments: argparse.Namespace) -> int:
    """Run the contexts stage."""
    code = arguments.code or os.environ.get("LEAN_EXPLORE_SRC")
    if code is None:
        code = str(Path(__file__).resolve().parents[3])
    pipeline = load_pipeline(Path(code))
    prefixes = tuple(prefix for prefix in arguments.known_prefixes.split(",") if prefix)
    known_names = read_known_names(arguments.known_names, prefixes)
    metadata = build_contexts(
        pipeline,
        arguments.lean_root,
        arguments.package,
        known_names,
        arguments.out_dir,
        arguments.derive_names,
    )
    metadata["code_root"] = code
    with open(arguments.out_dir / "contexts.meta.json", "w", encoding="utf-8") as out:
        json.dump(metadata, out, indent=2)
        out.write("\n")
    print(json.dumps(metadata, indent=2))
    return 0


# --------------------------------------------------------------------------
# The compare stage
# --------------------------------------------------------------------------


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Read a JSON Lines file, gzip-compressed when its name ends in ``.gz``."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def lean_key(record: dict[str, Any]) -> tuple[str, str]:
    """Join key of an environment constant: module and source name."""
    return record["module"], normalize_name(user_name(record["name"]))


def parser_key(record: dict[str, Any]) -> tuple[str, str]:
    """Join key of a parser declaration: module and name."""
    return record["module"], normalize_name(record["name"] or "")


class Sources:
    """Source files of the package, read on demand."""

    def __init__(self, root: Path | None) -> None:
        """Read sources under ``root``; with no root, every file is missing."""
        self.root = root
        self._text: dict[str, str | None] = {}
        self._variables: dict[str, list[tuple[int, list[str]]]] = {}
        self._notations: dict[str, list[tuple[int, str, frozenset[str]]]] = {}

    def text(self, file: str) -> str | None:
        """Return a file's text, or None when it cannot be read."""
        if file not in self._text:
            try:
                self._text[file] = (
                    (self.root / file).read_text(encoding="utf-8")
                    if self.root
                    else None
                )
            except OSError:
                self._text[file] = None
        return self._text[file]

    def line(self, file: str, line: int) -> str:
        """Return one line of a file, 1-based."""
        text = self.text(file)
        lines = text.split("\n") if text else []
        return lines[line - 1] if 0 < line <= len(lines) else ""

    def variables(self, file: str) -> list[tuple[int, list[str]]]:
        """List the names each ``variable`` command of a file declares, by line.

        Commands are found as lines that start with ``variable``; a command
        runs to the next line that starts in the first column. Sections are
        ignored, so this tells only that a name was declared somewhere before.
        """
        if file not in self._variables:
            found = []
            text = blank_comments(self.text(file) or "")
            lines = text.split("\n")
            for number, line in enumerate(lines, start=1):
                if not re.match(r"\s*variable\b", line):
                    continue
                command = [line.split("variable", 1)[1]]
                for following in lines[number:]:
                    if following[:1].strip():
                        break
                    command.append(following)
                names = [
                    name
                    for binder in parse_binder_list(" ".join(command), "variable")
                    for name in binder.names
                    if binder.bracket
                ]
                found.append((number, names))
            self._variables[file] = found
        return self._variables[file]

    def declared_before(self, file: str, line: int) -> frozenset[str]:
        """Names some ``variable`` command before a line declares."""
        return frozenset(
            name
            for number, names in self.variables(file)
            if number < line
            for name in names
        )

    def notations(self, file: str) -> list[tuple[int, str, frozenset[str]]]:
        """List the one-line notation commands of a file.

        Each is its line, each quoted token of its left side, and the names
        its expansion uses, with the first component of dotted ones:
        ``local notation "𝕎" => WittVector p`` gives ``𝕎`` and
        ``{WittVector, p}``; ``local prefix "π" => cs.wordProd`` gives ``π``
        and ``{cs.wordProd, cs}``.
        """
        if file not in self._notations:
            found = []
            text = self.text(file) or ""
            blanked = blank_comments(text).split("\n")
            for number, line in enumerate(text.split("\n"), start=1):
                if not _NOTATION_COMMAND.match(blanked[number - 1]):
                    continue
                left, _, right = line.partition("=>")
                names = frozenset(
                    part
                    for name in identifiers(blank_comments(right))
                    for part in (name, name.split(".")[0])
                )
                for token in re.findall(r'"([^"]+)"', left):
                    if token.strip():
                        found.append((number, token.strip(), names))
            self._notations[file] = found
        return self._notations[file]

    def notations_before(
        self, file: str, line: int
    ) -> tuple[tuple[str, frozenset[str]], ...]:
        """The tokens and expansion names of the notations before a line."""
        return tuple(
            (token, names)
            for number, token, names in self.notations(file)
            if number < line
        )


def load_environment(path: Path) -> tuple[dict, dict, list[dict[str, Any]]]:
    """Index the statements dump by join key and by declaration position."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    by_position: dict[tuple[str, int, int], dict[str, Any]] = {}
    records = []
    for record in read_jsonl(path):
        records.append(record)
        for binder in record.get("binders", []):
            # A name that is also a token prints in guillemets.
            binder["name"] = binder["name"].replace("«", "").replace("»", "")
        by_key.setdefault(lean_key(record), record)
        if "range" in record:
            line, column = record["range"][:2]
            by_position.setdefault((record["module"], line, column), record)
    return by_key, by_position, records


def compact_binder(binder: dict[str, Any]) -> str:
    """Write a Lean binder on one line, in source notation."""
    opening, closing = {
        "default": "()",
        "implicit": "{}",
        "strictImplicit": "⦃⦄",
        "instImplicit": "[]",
    }[binder["info"]]
    name = binder["name"] + ("✝" if binder.get("hygienic") else "")
    return f"{opening}{name} : {binder['type']}{closing}"


def render_binder(binder: SourceBinder) -> str:
    """Write a source binder back."""
    closing = {"(": ")", "{": "}", "⦃": "⦄", "{{": "}}", "[": "]", "": ""}[
        binder.bracket
    ]
    names = " ".join(binder.names)
    if names and binder.type:
        return f"{binder.bracket}{names} : {binder.type}{closing}"
    return f"{binder.bracket}{names or binder.type}{closing}"


@dataclass
class Run:
    """Inputs and running totals of one comparison."""

    by_key: dict[tuple[str, str], dict[str, Any]]
    contexts: dict[tuple[str, int], dict[str, Any]]
    scopes: dict[int, dict[str, Any]]
    sources: Sources
    results: dict[tuple[str, int], tuple[Comparison, Shown]] = field(
        default_factory=dict
    )


def _facts(run: Run, record: dict[str, Any]) -> Facts:
    """Collect the scope facts for a declaration."""
    scope = run.scopes.get(record.get("scope", -1)) or {}
    names = frozenset(
        name for names, _, _ in scope.get("binders", []) for name in names
    )
    line = (record.get("range") or [0])[0]
    return Facts(
        names,
        run.sources.declared_before(record["file"], line),
        run.sources.notations_before(record["file"], line),
    )


def compare_written(run: Run, record: dict[str, Any], lean: dict[str, Any]) -> Any:
    """Compare a declaration the source states, or an alias, with Lean."""
    shown = run.contexts.get(tuple(record["shown"])) if record.get("shown") else None
    if shown is None:
        return None
    facts = _facts(run, shown if record["kind"] == "alias" else record)
    comparison, binders = compare_declaration(
        record["statement"], shown, lean["binders"], facts
    )
    if shown["kind"] == "constructor":
        parameters = {
            name
            for binder in own_binders(shown.get("parameters_text") or "")
            for name in binder.names
        }
        constructor_parameters_implicit(comparison, binders, parameters)
    elif shown["kind"] == "field" and "parameters_text" in shown:
        projection_parameters_implicit(
            comparison,
            binders,
            own_binders(shown["parameters_text"]),
            "[self" in (shown.get("self_text") or ""),
        )
    return comparison, binders


def constructor_parameters_implicit(
    comparison: Comparison, binders: Shown, parameters: set[str] | None = None
) -> None:
    """Count a constructor's implicit parameters as a Lean addition.

    The parameters of an inductive type are implicit in its constructors,
    however they are written (``withExplicitToImplicit`` in
    ``Lean/Elab/MutualInductive.lean``). A constructor's parameters come from
    the ``variable`` line or the inductive's header (``parameters``), never
    from its own binders.
    """
    variable_names = {name for binder in binders.variables for name in binder.names}
    variable_names |= parameters or set()
    kept = []
    for name, bracket, info in comparison.info:
        if name in variable_names and bracket == "(" and info == "implicit":
            comparison.additions.append(("constructor-parameter-implicit", name))
        else:
            kept.append((name, bracket, info))
    comparison.info = kept
    comparison.status = "exact"
    comparison.finish()


def projection_parameters_implicit(
    comparison: Comparison,
    binders: Shown,
    parameters: list[SourceBinder],
    is_class: bool,
) -> None:
    """Count what Lean makes implicit in a projection as a Lean addition.

    A projection takes its structure's parameters, from the ``variable``
    line or the header (``parameters``), as implicit arguments. A class's
    instance parameters become implicit as well, with names Lean makes up,
    so they are not instance arguments of the projection (``mkProjections``
    in ``Lean/Meta/Structure.lean`` and ``Lean/Elab/Structure.lean``).
    """
    variable_names = {name for binder in binders.variables for name in binder.names}
    variable_names |= {name for binder in parameters for name in binder.names}
    kept = []
    for name, bracket, info in comparison.info:
        if name in variable_names and bracket == "(" and info == "implicit":
            comparison.additions.append(("projection-parameter-implicit", name))
        else:
            kept.append((name, bracket, info))
    comparison.info = kept
    if is_class:
        written = [binder for binder in binders.variables if binder.is_instance] + [
            binder for binder in parameters if binder.is_instance
        ]
        types = collections.Counter(normalize_type(binder.type) for binder in written)
        extra = []
        for binder in comparison.extra_instances:
            key = normalize_type(binder.type)
            if types[key] > 0:
                types[key] -= 1
                comparison.additions.append(("class-parameter-implicit", binder.type))
            else:
                extra.append(binder)
        comparison.extra_instances = extra
    comparison.status = comparison.instances = "exact"
    comparison.finish()


def compare_generated(
    run: Run, record: dict[str, Any], lean: dict[str, Any]
) -> tuple[Comparison, Shown, str] | None:
    """Compare a generated constant through its shown declaration."""
    shown = run.contexts.get(tuple(record["shown"])) if record.get("shown") else None
    if shown is None or not shown["name"]:
        return None
    shown_lean = run.by_key.get(parser_key(shown))
    if shown_lean is None or "binders" not in shown_lean:
        return None
    key = (shown["file"], shown["index"])
    if key not in run.results:
        run.results[key] = compare_declaration(
            shown["statement"], shown, shown_lean["binders"], _facts(run, shown)
        )
    comparison, binders = run.results[key]
    shape = compare_shape(shown_lean["binders"], lean["binders"])
    derived = Comparison(
        status=comparison.status,
        instances=comparison.instances,
        missing_instances=list(comparison.missing_instances),
        extra_instances=list(comparison.extra_instances),
        instance_levels=list(comparison.instance_levels),
        missing_names=list(comparison.missing_names),
        extra_names=list(comparison.extra_names),
        info=list(comparison.info),
        types=list(comparison.types),
        additions=list(comparison.additions),
        anonymous=comparison.anonymous,
    )
    if shape in ("extended", "shortened"):
        label = "adds" if shape == "extended" else "drops"
        derived.additions.append((f"derived-constant-{label}-binders", ""))
        if derived.status == "exact":
            derived.status = "lean-additions"
    elif shape == "differs":
        derived.status = "mismatch"
    return derived, binders, shape


# --------------------------------------------------------------------------
# Causes
# --------------------------------------------------------------------------

THEOREM_KINDS = frozenset({"theorem", "lemma"})
"""Parser kinds Lean elaborates as theorems: only these use the header rule."""


@dataclass
class Context:
    """Everything the cause labels look at for one declaration."""

    record: dict[str, Any]
    shown: dict[str, Any]
    lean: dict[str, Any]
    comparison: Comparison
    binders: Shown
    scope: dict[str, Any]
    facts: Facts

    @property
    def is_theorem(self) -> bool:
        """Whether Lean elaborates the shown declaration as a theorem."""
        return self.shown["kind"] in THEOREM_KINDS

    @property
    def scope_binders(self) -> list[SourceBinder]:
        """The variables in scope, as the code under test records them."""
        return [
            SourceBinder(list(names), type_text, bracket, "scope")
            for names, type_text, bracket in self.scope.get("binders", [])
        ]

    @property
    def statement_body(self) -> str:
        """The shown statement without its namespace, open and variable lines."""
        statement = self.record.get("statement") or ""
        line = variable_line(statement)
        if line is None:
            return statement
        return statement[statement.index(line) + len(line) :]

    def mentions(self, name: str) -> bool:
        """Whether the shown declaration's text uses a name, comments aside."""
        body = blank_comments(self.statement_body)
        return name in {item.split(".")[0] for item in identifiers(body)}


def _scope_instance(
    context: Context, lean_binder: dict[str, Any]
) -> tuple[int, SourceBinder] | None:
    """Find the scope instance that a Lean instance binder comes from."""
    local_names = context.facts.scope_names | frozenset(
        binder["name"] for binder in context.lean["binders"]
    )
    best = None
    for position, binder in enumerate(context.scope_binders):
        if not binder.is_instance:
            continue
        level = instance_match_level(binder, lean_binder, local_names)
        if level and (best is None or level < best[0]):
            best = (level, position, binder)
    return None if best is None else (best[1], best[2])


def instance_needs(binder: SourceBinder, scope_names: frozenset[str]) -> set[str]:
    """Scope variables an instance binder's written type mentions freely."""
    mentioned = {name.split(".")[0] for name in identifiers(binder.type)}
    return (mentioned - bound_in(binder.type)) & scope_names


def _shown_problem(context: Context) -> str | None:
    """Label a shown statement that cannot hold the declaration's binders."""
    record, shown = context.record, context.shown
    if record["kind"] == "alias" and shown is record:
        return "alias-target-unresolved"
    if shown["kind"] == "constructor" and "parameters_text" not in shown:
        # A constructor is shown as `| name binders`, without the inductive's
        # header and its parameters.
        return "constructor-shown-without-inductive-header"
    if shown["kind"] in ("field", "parent_projection") and "parameters_text" not in shown:
        return "alias-of-structure-member"
    return None


def _lean_position(context: Context, name: str) -> int | None:
    """Position of the first non-instance Lean binder with a name."""
    for index, binder_name in lean_named(context.lean["binders"]):
        if binder_name == name:
            return index
    return None


def reached_only_through_instances(context: Context, position: int) -> bool:
    """Whether only instance binders, shown or not, use a Lean binder.

    Such a variable occurs only in the elaborated conclusion, as an implicit
    argument fixed by an instance: ``∡ p₁ p₂ p₃`` elaborates with the vector
    space ``V`` of ``[NormedAddTorsor V P]``.
    """
    lean = context.lean["binders"]
    shown = set(source_named(expand(context.binders.all)))
    dependents = [
        binder for binder in lean[position + 1 :] if position in binder.get("deps", [])
    ]
    if not dependents:
        return False
    named = [
        binder
        for binder in dependents
        if binder["info"] != "instImplicit" and not binder.get("class")
    ]
    instances = [binder for binder in dependents if binder not in named]
    return bool(instances) and not any(binder["name"] in shown for binder in named)


def cause_missing_instance(context: Context, position: int) -> str:
    """Label why a Lean instance binder is not shown."""
    problem = _shown_problem(context)
    if problem:
        return problem
    lean = context.lean["binders"]
    missing = set(context.comparison.missing_names)
    if any(
        not lean[dep].get("hygienic")
        and lean[dep]["name"] in missing
        and lean[dep]["info"] != "instImplicit"
        for dep in lean[position].get("deps", [])
    ):
        return "instance-on-unshown-variable"
    target = with_dependency_names(lean, position)
    found = _scope_instance(context, target)
    if found is None:
        local_names = context.facts.scope_names | frozenset(
            binder["name"] for binder in lean
        )
        for binder in context.scope_binders:
            if binder.is_instance and binder.names[:1] in (["∀"], ["Π"], ["forall"]):
                # `[∀ X : C, P X]` recorded as a binder named `∀ X` of type
                # `C, P X`.
                rejoined = SourceBinder(
                    [], f"{' '.join(binder.names)} : {binder.type}", "[", "scope"
                )
                if instance_match_level(rejoined, target, local_names):
                    return "pi-instance-read-as-named-binder"
        return "instance-not-in-recorded-scope"
    index, binder = found
    omitted = set(context.scope.get("omitted_positions", []))
    if index in omitted or set(binder.names) & set(context.scope.get("omitted", [])):
        if not context.is_theorem:
            return "omit-on-non-theorem"
        return "omitted-instance-that-lean-includes"
    shown_names = set(source_named(expand(context.binders.all)))
    if instance_needs(binder, context.facts.scope_names) - shown_names:
        return "instance-of-unshown-variable"
    if bound_in(binder.type) & context.facts.scope_names - shown_names:
        # `[∀ x, AddCommMonoid (E x)]` with an unshown variable `x` in scope.
        return "bound-name-in-instance-taken-for-variable"
    if not context.is_theorem:
        return "non-theorem-instance-rule"
    return "instance-rule-not-applied"


def cause_extra_instance(context: Context, binder: SourceBinder) -> str:
    """Label why a shown instance binder is not in Lean."""
    problem = _shown_problem(context)
    if problem:
        return problem
    if binder.origin != "variable":
        return "own-binder-not-in-lean"
    body = blank_comments(context.statement_body)
    if binder.names and all(only_named_argument(body, name) for name in binder.names):
        # `[t : TopologicalSpace α]` and `IsTopologicalBasis (t := t₁) B`.
        return "named-argument-taken-for-variable"
    if redeclared_after(context.binders.variables, binder):
        return "instance-on-shadowed-variable"
    extra = set(context.comparison.extra_names)
    needs = instance_needs(binder, context.facts.scope_names)
    if needs & extra:
        return "instance-of-extra-variable"
    if needs - set(source_named(expand(context.binders.all))):
        # `[Module Rᵐᵒᵖ M]` shown without `R`.
        return "instance-shown-without-its-variable"
    if not context.is_theorem:
        return "non-theorem-instance-unused-by-lean"
    return "theorem-instance-not-in-lean"


def redeclared_after(variables: list[SourceBinder], binder: SourceBinder) -> bool:
    """Whether a later variable redeclares a name an instance binder mentions.

    After ``variable {R : Type*} [CommRing R] {R : Type*}`` the instance is
    about the first ``R``, which the later one shadows.
    """
    position = next(
        (index for index, item in enumerate(variables) if item is binder), None
    )
    if position is None:
        return False
    mentioned = {name.split(".")[0] for name in identifiers(binder.type)}
    return any(
        set(later.names) & mentioned
        for later in variables[position + 1 :]
        if not later.is_instance
    )


def cause_missing_name(context: Context, name: str) -> str:
    """Label why a Lean variable is not shown."""
    problem = _shown_problem(context)
    if problem:
        return problem
    position = _lean_position(context, name)
    lean = context.lean["binders"][position] if position is not None else {}
    if name not in context.facts.scope_names:
        if name in context.facts.declared_names:
            return "variable-missing-from-recorded-scope"
        return "variable-not-declared"
    if name in context.scope.get("included", []):
        return "included-variable-not-shown"
    shown_types = [
        binder.type
        for binder in context.binders.variables + context.binders.own
        if not binder.is_instance
    ]
    body = blank_comments(context.statement_body)
    glued = re.compile(rf"(?<![\w.']){re.escape(name)}[{_NOT_IDENTIFIER}]")
    if any(
        name in {item.split(".")[0] for item in identifiers(text)}
        for text in shown_types
    ):
        # A shown binder's type uses the variable.
        if any(glued.search(text) for text in shown_types):
            return "name-glued-to-postfix-notation"
        return "dependency-in-shown-type-not-detected"
    if context.mentions(name):
        if glued.search(body):
            # `Cᵒᵖ`, `Rᵐᵒᵖ`: a modifier letter is not part of an identifier.
            return "name-glued-to-postfix-notation"
        return "mention-not-detected"
    statement = blank_comments(context.record.get("statement") or "")
    if any(
        name in names and token in statement for token, names in context.facts.notations
    ):
        # `local notation "𝕎" => WittVector p`, then `(x : 𝕎 R)`.
        return "variable-in-notation-expansion"
    if lean.get("class"):
        return "class-variable-in-non-instance-brackets"
    missing = set(context.comparison.missing_names)
    if position is not None and any(
        binder["name"] in missing and position in binder.get("deps", [])
        for binder in context.lean["binders"]
    ):
        return "dependency-of-unshown-variable"
    if position is not None and (
        reached_only_through_instances(context, position)
        or fixed_by_instance(context, position)
    ):
        return "variable-fixed-by-instance-argument"
    if not context.is_theorem:
        # Lean keeps what the elaborated body uses, as well as the header.
        return "non-theorem-elaboration-use"
    return "variable-used-only-after-elaboration"


def fixed_by_instance(context: Context, position: int) -> bool:
    """Whether a Lean instance relates a variable to a shown one.

    In ``[NormedAddTorsor V P]`` and ``[FunLike F R S]`` the arguments ``V``,
    ``R`` and ``S`` are ``outParam``s: once ``P`` or ``F`` is known, instance
    resolution fixes them, and the elaborated header uses them.
    """
    lean = context.lean["binders"]
    shown = set(source_named(expand(context.binders.all)))
    shown_positions = {
        index for index, name in lean_named(lean) if name in shown and index != position
    }
    return any(
        binder["info"] == "instImplicit"
        and position in binder.get("deps", [])
        and shown_positions & set(binder.get("deps", []))
        for binder in lean
    )


def _is_universe_name(context: Context, name: str) -> bool:
    """Whether a name is used as a universe level in the shown statement."""
    text = blank_comments(context.record.get("statement") or "")
    level = rf"(?<![\w.']){re.escape(name)}(?![\w'])"
    return bool(
        re.search(rf"\b(?:Type|Sort)\s+(?:{level}|\([^()]*{level}[^()]*\))", text)
        or re.search(rf"\.\{{[^}}]*{level}[^}}]*\}}", text)
        or re.search(rf"\bmax\s+(?:\w+\s+)*{level}", text)
    )


def cause_extra_name(context: Context, name: str) -> str:
    """Label why a shown variable is not in Lean."""
    problem = _shown_problem(context)
    if problem:
        return problem
    if not any(name in binder.names for binder in context.binders.variables):
        return "own-binder-not-in-lean"
    if sum(binder.names.count(name) for binder in context.binders.variables) > 1:
        # `{𝕜 E F F : Type*}`: two scope variables of one name, one shadowed.
        return "variable-shown-twice"
    if name in context.scope.get("included", []):
        if not context.is_theorem:
            return "include-on-non-theorem"
        return "included-variable-not-in-lean"
    if any(
        name in binder.names for binder in context.binders.own + context.binders.after
    ):
        # `theorem t (α) …` or `{c d}`: the declaration binds the name anew.
        return "own-binder-shadows-variable"
    if _is_universe_name(context, name):
        return "universe-name-taken-for-variable"
    extra = set(context.comparison.extra_names) - {name}
    # A named instance, `[t : TopologicalSpace α]`, needs its variables too.
    extra.update(
        instance_name
        for binder in context.comparison.extra_instances
        for instance_name in binder.names
    )
    variable_types = [
        binder.type for binder in context.binders.variables if not binder.is_instance
    ]
    for binder in context.binders.variables:
        if set(binder.names) & extra and name in _free_names(binder.type):
            return "dependency-of-extra-variable"
    body = blank_comments(context.statement_body)
    loose = re.compile(rf"(?<![\w.']){re.escape(name)}(?![\w'!?])")
    if not context.mentions(name):
        raw = {item.split(".")[0] for item in identifiers(context.statement_body)}
        if name in raw or (
            loose.search(context.statement_body) and not loose.search(body)
        ):
            # A doc comment, possibly inside an attribute such as
            # `@[to_additive /-- … -/]`, is read as text that uses names.
            return "comment-mention"
        if any(
            loose.search(text) and name not in _names(text)
            for text in [body, *variable_types]
        ):
            # Part of a token, as `L` in `→L[𝕜]` or `C` in `C(X, Y)`.
            return "notation-token-taken-for-variable"
        if any(name in _names(text) for text in variable_types):
            # Bound in a variable's type, as `a` in `(h : ∀ a, p a)`.
            return "bound-name-taken-for-variable"
        return "selected-without-mention"
    if name in bound_in(body):
        return "bound-name-taken-for-variable"
    if only_named_argument(body, name):
        return "named-argument-taken-for-variable"
    if not context.is_theorem:
        return "non-theorem-mention-unused-by-lean"
    return "mention-not-a-use"


def only_named_argument(body: str, name: str) -> bool:
    """Whether every use of a name in a term labels a named argument, ``(X := A)``."""
    uses = [
        match.start()
        for match in re.finditer(rf"(?<![\w.']){re.escape(name)}(?![\w'!?])", body)
    ]
    return bool(uses) and all(
        re.search(r"\(\s*$", body[:use]) and re.match(r"\s*:=", body[use + len(name) :])
        for use in uses
    )


def _names(text: str) -> set[str]:
    """First components of the identifiers of a term, comments aside."""
    return {name.split(".")[0] for name in identifiers(blank_comments(text))}


def _free_names(text: str) -> set[str]:
    """First components of the identifiers a term uses freely."""
    return _names(text) - bound_in(blank_comments(text))


def causes(context: Context) -> dict[str, list[dict[str, Any]]]:
    """Label every difference of a declaration, by category."""
    comparison = context.comparison
    found: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for position in comparison.missing_instances:
        found["instance-missing"].append(
            {
                "item": compact_binder(context.lean["binders"][position]),
                "cause": cause_missing_instance(context, position),
            }
        )
    for binder in comparison.extra_instances:
        found["instance-extra"].append(
            {
                "item": render_binder(binder),
                "cause": cause_extra_instance(context, binder),
            }
        )
    for name in comparison.missing_names:
        found["name-missing"].append(
            {"item": name, "cause": cause_missing_name(context, name)}
        )
    for name in comparison.extra_names:
        found["name-extra"].append(
            {"item": name, "cause": cause_extra_name(context, name)}
        )
    for name, bracket, info in comparison.info:
        found["binder-info"].append(
            {
                "item": f"{name}: shown {bracket}, Lean {info}",
                "cause": _shown_problem(context) or "binder-info-differs",
            }
        )
    for name, written, lean in comparison.types:
        found["binder-type"].append(
            {
                "item": f"{name}: shown type uses {written}, Lean's uses {lean}",
                "cause": "shown-type-is-not-lean-type",
            }
        )
    return found


# --------------------------------------------------------------------------
# Coverage
# --------------------------------------------------------------------------

_SKIPPED_FLAGS = (
    "internal",
    "internal_detail",
    "aux_recursor",
    "no_confusion",
    "recursor",
    "matcher",
)
"""Lean predicates that doc-gen4's ``isBlackListed`` skips a constant for, by
which ``classify_unmatched`` reports a constant."""

_NO_RANGE_SUFFIXES = (
    ("injEq", re.compile(r"\.injEq$")),
    ("inj", re.compile(r"\.inj$")),
    ("sizeOf_spec", re.compile(r"\.sizeOf_spec$")),
    ("equation lemma", re.compile(r"\.(eq_\d+|eq_def|eq_unfold)$")),
    ("structure eta", re.compile(r"\.(ext_iff|ext|eta|mk\.eta)$")),
    ("instance", re.compile(r"\.inst[A-Z]\w*$|^inst[A-Z]\w*$")),
    ("proof", re.compile(r"\.proof_\d+$")),
    ("ctorIdx or elim", re.compile(r"\.(ctorIdx|ctorElim\w*|toCtorIdx|\w+\.elim)$")),
)


def is_indexable(record: dict[str, Any]) -> bool:
    """Whether a constant passes the rules of ``indexable.py`` on its own.

    The ``toFoo`` duplicate rule needs the other constants; see
    ``indexable_keys``.
    """
    return rules.kept(record["kind"], record["flags"], "range" in record)


def indexable_keys(environment: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """The keys of the indexable constants of a dump (see ``indexable.py``)."""
    return {
        lean_key(record)
        for record in rules.indexable(
            environment,
            lambda r: (
                r["name"],
                r["kind"],
                r["flags"],
                (r["module"], r["range"][0], r["range"][2]) if "range" in r else None,
            ),
        )
    }


def _attribute_at(line: str, column: int) -> str | None:
    """Name the attribute whose arguments hold a column of a line, if any."""
    before = line[:column]
    start = max(before.rfind("@["), before.rfind("attribute ["))
    if start < 0 or "]" in before[start:]:
        return None
    inner = before[before.index("[", start) + 1 :]
    instance = re.split(r",", inner)[-1].strip()
    words = re.findall(r"[\w!]+", instance)
    words = [word for word in words if word not in ("local", "scoped")]
    if words:
        return words[0]
    word = re.match(r"[\w!]+", line[column:])
    return word[0] if word else None


def classify_unmatched(record: dict[str, Any], sources: Sources) -> str:
    """Say why the parser emits no declaration for an environment constant."""
    name = user_name(record["name"])
    if "range" not in record:
        for label, pattern in _NO_RANGE_SUFFIXES:
            if pattern.search(name):
                return f"no-range:{label}"
        return "no-range:other"
    flags = set(record["flags"])
    for flag in _SKIPPED_FLAGS:
        if flag in flags:
            return f"internal-or-auxiliary:{flag}"
    file = record["module"].replace(".", "/") + ".lean"
    line, column = record["selection"][:2]
    text = sources.line(file, line)
    attribute = _attribute_at(text, column)
    if attribute:
        return f"attribute-generated:{attribute.rstrip('!')}"
    if record["kind"] == "ctor":
        return "constructor"
    if "projection" in flags:
        return "structure-field"
    selected = (
        text[column : record["selection"][3]] if record["selection"][2] == line else ""
    )
    if "instance" in flags and selected.startswith("instance"):
        return "anonymous-instance"
    if "deriving" in text:
        return "deriving-handler"
    last = normalize_name(name).split(".")[-1]
    if selected and normalize_name(selected).split(".")[-1] == last:
        return "written-not-emitted"
    return "other"


def _parser_index(
    contexts: dict[tuple[str, int], dict[str, Any]],
) -> tuple[
    dict[tuple[str, str], dict[str, Any]], dict[tuple[str, int, int], dict[str, Any]]
]:
    """Index parser declarations by name and unnamed ones by position."""
    named: dict[tuple[str, str], dict[str, Any]] = {}
    unnamed: dict[tuple[str, int, int], dict[str, Any]] = {}
    for record in contexts.values():
        if record.get("context"):
            continue
        if record["name"]:
            named.setdefault(parser_key(record), record)
        elif record.get("range"):
            line, column = record["range"][:2]
            unnamed.setdefault((record["module"], line, column), record)
    return named, unnamed


def _parser_state(record: dict[str, Any] | None) -> str:
    """Say what the pipeline does with a parser declaration."""
    if record is None:
        return "not-emitted"
    if not record["name"]:
        return "emitted-unnamed"
    if record["stored"]:
        return "stored" if "statement" in record else "stored-without-context"
    return "emitted-not-stored"


def coverage(
    environment: list[dict[str, Any]],
    by_position: dict[tuple[str, int, int], dict[str, Any]],
    contexts: dict[tuple[str, int], dict[str, Any]],
    sources: Sources,
    out_dir: Path,
) -> dict[str, Any]:
    """Count which environment constants the parser emits and the pipeline stores.

    Writes the constants that are not stored, and the parser declarations with
    no environment constant, as JSON Lines files under ``out_dir``.
    """
    named, unnamed = _parser_index(contexts)
    wanted = indexable_keys(environment)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    environment_keys = set()
    environment_modules = set()
    with open(out_dir / "constants-not-stored.jsonl", "w", encoding="utf-8") as handle:
        for record in environment:
            key = lean_key(record)
            environment_keys.add(key)
            environment_modules.add(record["module"])
            parsed = named.get(key)
            if parsed is None and "range" in record:
                parsed = unnamed.get((record["module"], *record["range"][:2]))
            state = _parser_state(parsed)
            group = "indexable" if key in wanted else "not-indexable"
            counts[group]["constants"] += 1
            counts[group][f"parser:{state}"] += 1
            if state == "not-emitted":
                label = classify_unmatched(record, sources)
                counts[group][f"not-emitted:{label}"] += 1
            elif state != "stored":
                label = state
            if state != "stored" and group == "indexable":
                row = {
                    "name": record["name"],
                    "module": record["module"],
                    "kind": record["kind"],
                    "flags": record["flags"],
                    "range": record.get("range"),
                    "state": state,
                    "label": label,
                    "parser_kind": parsed["kind"] if parsed else None,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts["parser"] = _parser_without_constant(
        contexts, environment_keys, environment_modules, out_dir
    )
    return {group: dict(counter.most_common()) for group, counter in counts.items()}


def _parser_without_constant(
    contexts: dict[tuple[str, int], dict[str, Any]],
    environment_keys: set[tuple[str, str]],
    environment_modules: set[str],
    out_dir: Path,
) -> collections.Counter[str]:
    """Classify the named parser declarations that name no environment constant."""
    counts: collections.Counter[str] = collections.Counter()
    with open(
        out_dir / "parser-without-constant.jsonl", "w", encoding="utf-8"
    ) as handle:
        for record in contexts.values():
            if not record["name"] or record.get("context"):
                continue
            counts["named"] += 1
            counts["stored"] += record["stored"]
            if parser_key(record) in environment_keys:
                continue
            if record["module"] not in environment_modules:
                label = "module-not-in-environment"
            elif record["kind"] in ("example", "proof_wanted"):
                label = "no-constant-by-design"
            elif record["approximate"]:
                label = "approximate-name"
            elif record["generated"]:
                label = f"generated:{record.get('origin')}"
            else:
                label = f"written:{record['kind']}"
            counts[f"without-constant:{label}"] += 1
            if record["stored"]:
                counts[f"stored-without-constant:{label}"] += 1
            row = {
                key: record.get(key)
                for key in (
                    "name",
                    "module",
                    "file",
                    "kind",
                    "generated",
                    "origin",
                    "approximate",
                    "stored",
                    "range",
                )
            }
            row["label"] = label
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return counts


# --------------------------------------------------------------------------
# Totals and output
# --------------------------------------------------------------------------


def provenance(record: dict[str, Any]) -> str:
    """Say whether a declaration is written, an alias, generated or a derived name."""
    if record["generated"]:
        return "derived-name" if record.get("note", "") is None else "generated"
    return "alias" if record["kind"] == "alias" else "written"


def name_confidence(record: dict[str, Any]) -> str:
    """The confidence of a parser declaration's name, as ``reader`` names it."""
    if record.get("low_confidence"):
        return "low"
    return "approximate" if record.get("approximate") else "exact"


def _groups(record: dict[str, Any], lean: dict[str, Any]) -> list[str]:
    """The metric groups a compared declaration counts in."""
    origin = provenance(record)
    groups = [
        "all",
        f"provenance:{origin}",
        f"kind:{record['kind']}",
        f"lean-kind:{lean['kind']}",
    ]
    if record["stored"]:
        groups += [
            "stored",
            f"stored-provenance:{origin}",
            f"stored-kind:{record['kind']}",
        ]
        groups.append(f"stored-name-confidence:{name_confidence(record)}")
        if record.get("confidence"):
            groups.append(f"stored-confidence:{record['confidence']}")
            groups += [f"stored-heuristic:{name}" for name in record["heuristics"]]
    return groups


def _tally(
    totals: dict[str, collections.Counter],
    groups: list[str],
    comparison: Comparison,
    labelled: dict[str, list[dict[str, Any]]],
) -> None:
    """Add one declaration to the totals of its groups."""
    for group in groups:
        counter = totals[group]
        counter["declarations"] += 1
        counter[f"status:{comparison.status}"] += 1
        counter[f"instances:{comparison.instances}"] += 1
        for level in comparison.instance_levels:
            counter[f"instance-matches-at-level:{level}"] += 1
        counter["instance-binders-matched"] += len(comparison.instance_levels)
        for category, items in labelled.items():
            counter[f"category:{category}"] += 1
            counter[f"items:{category}"] += len(items)
        for label in {label for label, _ in comparison.additions}:
            counter[f"addition:{label}"] += 1
        if comparison.anonymous[0] != comparison.anonymous[1]:
            counter["addition:anonymous-binder-count"] += 1
        if comparison.type_text:
            counter["informational:type-text-differs"] += 1


def _mismatch_row(
    context: Context, category: str, items: list[dict[str, Any]], shape: str | None
) -> dict[str, Any]:
    """Build the record of one declaration in one mismatch category."""
    record, scope = context.record, context.scope
    return {
        "name": record["name"],
        "module": record["module"],
        "file": record["file"],
        "line": (record.get("range") or [None])[0],
        "kind": record["kind"],
        "lean_kind": context.lean["kind"],
        "provenance": provenance(record),
        "origin": record.get("origin"),
        "stored": record["stored"],
        "status": context.comparison.status,
        "category": category,
        "causes": sorted({item["cause"] for item in items}),
        "diff": items,
        "shape": shape,
        "shown": None if context.shown is record else context.shown["name"],
        "variable_line": variable_line(record.get("statement") or ""),
        "own_binders": [render_binder(b) for b in context.binders.own],
        "after_colon": [render_binder(b) for b in context.binders.after],
        "lean_signature": context.lean.get("signature"),
        "lean_binders": [compact_binder(b) for b in context.lean["binders"]],
        "scope": {
            "variables": [
                render_binder(SourceBinder(list(names), type_text, bracket, "scope"))
                for names, type_text, bracket in scope.get("binders", [])
            ],
            "included": scope.get("included", []),
            "omitted": scope.get("omitted", []),
        },
        "statement": record.get("statement"),
    }


def through_parent(run: Run, record: dict[str, Any], lean: dict[str, Any]) -> bool:
    """Whether a declaration is compared through the statement it comes from.

    A generated constant is. So is an alias whose type is not its shown
    declaration's: an alias of a generated constant, shown the parent, or
    of one direction of an equivalence, ``alias ⟨mp, mpr⟩ := foo_iff``, shown
    ``foo_iff``. The note says how the two differ.
    """
    if record["generated"]:
        return record.get("note") is not None
    if record["kind"] != "alias" or not record.get("shown"):
        return False
    shown = run.contexts.get(tuple(record["shown"]))
    if shown is None or shown is record or shown["generated"]:
        return False
    shown_lean = run.by_key.get(parser_key(shown))
    if shown_lean is None or "binders" not in shown_lean:
        return False
    types = [binder["type"] for binder in lean["binders"]]
    return types != [binder["type"] for binder in shown_lean["binders"]]


def _compare_record(
    run: Run, record: dict[str, Any], lean: dict[str, Any]
) -> tuple[Comparison, Shown, str | None] | None:
    """Compare one declaration, written or generated.

    A generated constant shown a declaration of a context file, whose
    telescope the environment dump may lack, is compared on its own
    telescope, as an alias is.
    """
    if through_parent(run, record, lean):
        result = compare_generated(run, record, lean)
        shown = run.contexts.get(tuple(record.get("shown") or ())) or {}
        if result is not None or not shown.get("context"):
            return result
    result = compare_written(run, record, lean)
    return None if result is None else (*result, None)


def _labelled(
    context: Context, shape: str | None, inherited: bool
) -> dict[str, list[dict[str, Any]]]:
    """Label a declaration's differences; one shown its parent inherits its labels."""
    labelled = causes(context)
    record = context.record
    if inherited and labelled:
        labelled = collections.defaultdict(
            list,
            {
                category: [
                    dict(item, cause=f"inherited:{item['cause']}") for item in items
                ]
                for category, items in labelled.items()
            },
        )
    if shape == "differs":
        labelled["generated-shape"].append(
            {
                "item": record.get("origin") or "",
                "cause": f"shape-differs:{record.get('origin')}",
            }
        )
    return labelled


def compare_all(
    run: Run, writers: dict[str, Any], sample: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare every named declaration that has a statement context."""
    totals: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    cause_counts: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    skipped: collections.Counter[str] = collections.Counter()
    for record in run.contexts.values():
        if not record["name"] or record.get("context"):
            continue
        if "statement" not in record:
            if record["stored"]:
                skipped["no-statement-context"] += 1
            continue
        if not record["stored"]:
            # Only stored declarations are described; see `reader.is_stored`.
            skipped["not-stored"] += 1
            continue
        lean = run.by_key.get(parser_key(record))
        if lean is None or "binders" not in lean:
            skipped["no-environment-constant"] += 1
            continue
        result = _compare_record(run, record, lean)
        if result is None:
            skipped["shown-declaration-unknown"] += 1
            continue
        comparison, binders, shape = result
        shown = run.contexts.get(tuple(record["shown"])) or record
        inherited = shape is not None
        context = Context(
            record,
            shown,
            run.by_key.get(parser_key(shown), lean) if inherited else lean,
            comparison,
            binders,
            run.scopes.get(shown.get("scope", -1)) or {},
            _facts(run, shown),
        )
        labelled = _labelled(context, shape, inherited)
        _tally(totals, _groups(record, lean), comparison, labelled)
        for category, items in labelled.items():
            for item in items:
                cause_counts[category][item["cause"]] += 1
                if record["stored"]:
                    cause_counts[f"stored:{category}"][item["cause"]] += 1
            row = _mismatch_row(context, category, items, shape)
            writers[category].write(json.dumps(row, ensure_ascii=False) + "\n")
        if comparison.status != "mismatch":
            row = _mismatch_row(context, comparison.status, [], shape)
            row["additions"] = comparison.additions
            row["anonymous"] = comparison.anonymous
            if comparison.status == "lean-additions":
                writers["lean-additions"].write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )
            sample.append(row)
    return {
        "groups": {group: dict(counter) for group, counter in sorted(totals.items())},
        "causes": {
            category: dict(counter.most_common())
            for category, counter in sorted(cause_counts.items())
        },
        "skipped": dict(skipped),
    }


class Writers(dict):
    """Open one JSON Lines file per category on first use."""

    def __init__(self, directory: Path) -> None:
        """Write the files into ``directory``, creating it."""
        super().__init__()
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def __missing__(self, category: str) -> Any:
        """Open the file of a category not written yet."""
        handle = open(self.directory / f"{category}.jsonl", "w", encoding="utf-8")
        self[category] = handle
        return handle

    def close(self) -> None:
        """Close every file."""
        for handle in self.values():
            handle.close()


def compare_main(arguments: argparse.Namespace) -> int:
    """Run the compare stage."""
    out_dir: Path = arguments.out_dir
    contexts_dir: Path = arguments.contexts or out_dir
    meta_path = contexts_dir / "contexts.meta.json"
    metadata = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    source_root = arguments.source_root or (
        Path(metadata["source_root"]) if "source_root" in metadata else None
    )
    if source_root is None or not source_root.is_dir():
        # Without the sources every name a statement mentions passes as
        # auto-bound, and the comparison is lenient without saying so.
        raise SystemExit(f"no package sources at {source_root}: pass --source-root")
    started = time.monotonic()
    by_key, by_position, environment = load_environment(arguments.statements)
    contexts = {
        (record["file"], record["index"]): record
        for record in read_jsonl(contexts_dir / "contexts.jsonl")
    }
    scopes = {
        record["id"]: record["scope"]
        for record in read_jsonl(contexts_dir / "scopes.jsonl")
    }
    loaded = time.monotonic()
    run = Run(by_key, contexts, scopes, Sources(source_root))
    writers = Writers(out_dir / "mismatches")
    sample: list[dict[str, Any]] = []
    try:
        metrics = compare_all(run, writers, sample)
    finally:
        writers.close()
    metrics["coverage"] = coverage(
        environment, by_position, contexts, run.sources, out_dir / "coverage"
    )
    random.Random(0).shuffle(sample)
    exact = [row for row in sample if row["status"] == "exact"]
    with open(out_dir / "exact-sample.jsonl", "w", encoding="utf-8") as handle:
        for row in exact[:500]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics["inputs"] = {
        "statements": str(arguments.statements),
        "contexts": str(contexts_dir),
        "contexts_meta": metadata,
        "load_seconds": round(loaded - started, 1),
        "compare_seconds": round(time.monotonic() - loaded, 1),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(metrics["groups"].get("stored", {}), indent=2))
    return 0


def main() -> int:
    """Parse the command line and run a stage."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    contexts = stages.add_parser("contexts", help="run the extraction code under test")
    contexts.add_argument("lean_root", type=Path, help="root of the package workspaces")
    contexts.add_argument("out_dir", type=Path)
    contexts.add_argument("--code", help="src directory of the code under test")
    contexts.add_argument("--package", default="mathlib")
    contexts.add_argument("--known-names", type=Path)
    contexts.add_argument(
        "--known-prefixes",
        default="Init,Std,Lean,Batteries",
        help="modules whose names the pipeline knows from earlier packages",
    )
    contexts.add_argument(
        "--no-derive-names",
        dest="derive_names",
        action="store_false",
        help="read the files without derived names",
    )
    compare = stages.add_parser("compare", help="compare with a statements dump")
    compare.add_argument("statements", type=Path)
    compare.add_argument("out_dir", type=Path)
    compare.add_argument("--contexts", type=Path, help="default: OUT_DIR")
    compare.add_argument("--source-root", type=Path, help="checkout of the package")
    compare.add_argument("--examples", type=int, default=10)
    arguments = parser.parse_args()
    if arguments.stage == "contexts":
        return contexts_main(arguments)
    return compare_main(arguments)


if __name__ == "__main__":
    sys.exit(main())
