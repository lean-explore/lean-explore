"""Find what an alias stands for.

``alias a := b`` states nothing itself: its statement is that of ``b``, which
may be another alias, a constant an attribute generates, or one direction of
an equivalence (``alias ⟨forward, reverse⟩ := b``). This module follows such
chains through the declarations of a package.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lean_explore.extract.source.scope import COMMENT, ScopeSnapshot

_ALIAS_TARGET = re.compile(
    r"\balias\s+(?:⟨[^⟩]*⟩|\S+)\s*:=\s*(?P<root>_root_\.)?"
    r"(?P<target>(?:«[^»]*»|[^\s⟩)«])+)"
)
"""The right-hand side of an alias command. An attribute before the command
may hold a ``:=`` of its own, as ``@[deprecated (since := "…")]`` does."""

_ALIAS_PAIR = re.compile(r"\balias\s+⟨")
"""The start of ``alias ⟨forward, reverse⟩ := target``."""


@dataclass(frozen=True)
class Written:
    """A declaration the source states itself, with where it stands."""

    declaration: dict[str, Any]
    scope: ScopeSnapshot
    statement: str
    note: str | None = None
    """For a generated constant, which stands here with its parent's
    statement: how it differs from that statement."""

    file: int = 0
    """Position of the file it is declared in, whose private declarations
    its own references may name."""


def alias_note(name: str, target: str, reverse: bool | None) -> str:
    """Explain an alias of another declaration.

    Args:
        name: The alias.
        target: The declaration it stands for.
        reverse: For a name that ``alias ⟨a, b⟩ := t`` introduces, whether it
            is the reverse implication; None for a plain alias.
    """
    if reverse is None:
        return f"`{name}` is another name for `{target}`, the declaration shown."
    direction = (
        "the reverse implication, from its right-hand side to its left-hand side"
        if reverse
        else "the forward implication, from its left-hand side to its right-hand side"
    )
    return (
        f"`{name}` is one direction of the equivalence `{target}`, the "
        f"declaration shown: {direction}."
    )


_INNERMOST_COMMENT = re.compile(r"/-(?:(?!/-|-/)(?s:.))*-/")


def _without_comments(text: str) -> str:
    """Blank out comments, keeping every offset.

    Block comments nest, so they are blanked from the inside out.
    """
    count = 1
    while count:
        text, count = _INNERMOST_COMMENT.subn(
            lambda comment: " " * len(comment[0]), text
        )
    return COMMENT.sub(lambda comment: " " * len(comment[0]), text)


def _pair_direction(declaration: dict[str, Any]) -> bool | None:
    """Say which implication a name of ``alias ⟨a, b⟩ := t`` is.

    The parser reports one declaration per name, each with the place its own
    name is written. Names are told apart by that place and not by their
    spelling, which namespaces and ``_root_`` change. Comments, which may
    quote another alias, are not read.

    Returns:
        True for the reverse implication, False for the forward one, and None
        for an alias that is not written with a pair.
    """
    text = declaration.get("text") or ""
    offset = declaration["selection"][0] - declaration["range"][0]
    before_name = _without_comments(text)[
        : len(text.encode("utf-8")[:offset].decode("utf-8", "ignore"))
    ]
    pairs = list(_ALIAS_PAIR.finditer(before_name))
    if not pairs:
        return None
    return "," in before_name[pairs[-1].end() :]


Lookup = Callable[[int, str], "Written | None"]
"""Finds the declaration that a name resolved in a given file refers to."""


def _resolve(written: Written, lookup: Lookup) -> Written | None:
    """Find the declaration that the right-hand side of an alias names.

    The parser resolves the right-hand side by Lean's lookup rules, but it
    reports every name the command mentions: for ``alias a := S.mk.injEq`` it
    also reports ``S.mk``. Only a reference that is the whole right-hand side
    is the target. The parser does not resolve a name that an attribute
    derives, such as the ``add_zero`` that a bare ``@[to_additive]`` makes of
    ``mul_one``; such a target is looked for in the alias's namespaces,
    innermost first, or at the root when it is written with ``_root_``.
    """
    declaration = written.declaration
    match = _ALIAS_TARGET.search(_without_comments(declaration.get("text") or ""))
    if match is None:
        return None
    target, rooted = match["target"], bool(match["root"])
    for reference in declaration.get("references") or []:
        whole = reference == target or (not rooted and reference.endswith(f".{target}"))
        entry = lookup(written.file, reference) if whole else None
        if entry is not None:
            return entry
    namespace = written.scope.namespace
    parts = namespace.split(".") if namespace and not rooted else []
    for depth in range(len(parts), -1, -1):
        entry = lookup(written.file, ".".join([*parts[:depth], target]))
        if entry is not None and entry.note is not None:
            return entry
    return None


def alias_target(
    written: Written, lookup: Lookup
) -> tuple[Written | None, bool | None]:
    """Find the declaration an alias stands for, following alias chains.

    Each step is resolved in the file of the alias it starts from, so a
    private declaration is found only from its own file.

    Returns:
        The final target, and the direction that a paired alias anywhere on
        the chain selects (see ``_pair_direction``).
    """
    target = None
    reverse = None
    current = written
    seen = {id(written)}
    while current.declaration["kind"] == "alias" and current.note is None:
        found = _resolve(current, lookup)
        if found is None or id(found) in seen:
            break
        if reverse is None:
            reverse = _pair_direction(current.declaration)
        seen.add(id(found))
        target = current = found
    return target, reverse
