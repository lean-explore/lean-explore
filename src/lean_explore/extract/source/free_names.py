"""Find the names a piece of Lean source mentions without binding them.

Whether a declaration uses a section variable depends on whether its
statement mentions the variable's name freely. ``∀ i, f i`` does not mention
a section variable ``i``: the binder introduces its own. Nothing is
elaborated here; the text is read with the binding rules of the notations
Lean code commonly uses.
"""

import re
from dataclasses import dataclass, field

from lean_explore.extract.source.lean_text import mask_strings
from lean_explore.extract.source.scope import CLOSING, OPENING, split_binder

_IDENTIFIER = re.compile(r"[^\W\d][\w'!?.]*")

_BINDER_NOTATION = re.compile(r"∀|∃!?|\bfun\b|λ|∑|∏|⨆|⨅|⋃|⋂|Π|Σ")
"""Notation after which the names up to a comma or an arrow are bound."""


def mentioned_names(text: str) -> set[str]:
    """Collect the identifiers a piece of Lean source mentions.

    Args:
        text: Lean source.

    Returns:
        Every identifier outside string literals, and for a dotted one such
        as ``e.symm`` also its first component, since that is the variable a
        field is accessed on.
    """
    names: set[str] = set()
    for match in _IDENTIFIER.findall(mask_strings(text)):
        identifier = match.rstrip(".")
        names.add(identifier)
        names.add(identifier.split(".")[0])
    return names


def _closing(masked: str, position: int) -> int:
    """Find the bracket that closes the one at a position."""
    depth = 0
    for index in range(position, len(masked)):
        if masked[index] in OPENING:
            depth += 1
        elif masked[index] in CLOSING:
            depth -= 1
            if depth == 0:
                return index
    return len(masked)


def _binder_type_end(masked: str, position: int) -> int:
    """Find where a binder's type ends: a comma or an arrow outside brackets."""
    depth = 0
    for index in range(position, len(masked)):
        character = masked[index]
        if character in OPENING or character == "⟨":
            depth += 1
        elif character in CLOSING or character == "⟩":
            depth -= 1
        elif depth == 0 and (character in ",↦" or masked.startswith("=>", index)):
            return index
    return len(masked)


def _pattern_end(masked: str, position: int) -> int:
    """Find the ``⟩`` that closes the ``⟨`` at a position."""
    depth = 0
    for index in range(position, len(masked)):
        depth += (masked[index] == "⟨") - (masked[index] == "⟩")
        if depth == 0:
            return index
    return len(masked)


def _set_builder(inner: str, bound: frozenset[str]) -> set[str] | None:
    """Free names of ``{x : α | p x}``, or None if the text is not one."""
    depth = 0
    masked = mask_strings(inner)
    for index, character in enumerate(masked):
        if character in OPENING:
            depth += 1
        elif character in CLOSING:
            depth -= 1
        elif (
            character == "|"
            and depth == 0
            and "||" not in masked[max(index - 1, 0) : index + 2]
        ):
            names, type_text = split_binder(inner[:index])
            if not names:
                names, type_text = inner[:index].split(), ""
            return free_names(type_text, bound) | free_names(
                inner[index + 1 :], bound | frozenset(names)
            )
    return None


def _group(inner: str, bracket: str, binding: bool, scope: set[str]) -> set[str]:
    """Free names of a bracketed group; a binder group also binds its names.

    Args:
        inner: The text between the brackets.
        bracket: The opening bracket.
        binding: Whether the group follows binder notation, as in ``∀ (x : α)``.
        scope: Names bound where the group stands; a binder group adds to it.
    """
    names, type_text = split_binder(inner)
    if binding and names:
        free = free_names(type_text, frozenset(scope))
        scope.update(names)
        return free
    built = _set_builder(inner, frozenset(scope)) if bracket == "{" else None
    return free_names(inner, frozenset(scope)) if built is None else built


@dataclass
class _Scan:
    """Where a scan of one bracketed region stands."""

    scope: set[str]
    """Names bound at this point."""

    introduced: list[str] = field(default_factory=list)
    """Names of the binder list being read, not yet bound."""

    binding: bool = False
    """Whether a binder list is being read."""

    awaiting_comma: bool = False
    """Whether a binder list that a predicate ended, as in ``∑ i ∈ s, …``,
    still has its comma to come."""

    def bind(self) -> None:
        """Bind the names read so far."""
        self.scope.update(self.introduced)
        self.introduced = []


def _punctuation(
    scan: _Scan, masked: str, position: int, outer: frozenset[str]
) -> None:
    """Handle a character that is neither a name, a bracket nor a space."""
    character = masked[position]
    ends_binders = character in ",↦" or masked.startswith("=>", position)
    if scan.binding:
        # A comma or an arrow ends the list; so does a predicate such as `∈`,
        # whose comma is still to come.
        scan.bind()
        scan.binding = False
        scan.awaiting_comma = not ends_binders
    elif character == "," and scan.awaiting_comma:
        scan.awaiting_comma = False
    elif character == ",":
        # A comma that belongs to no binder separates terms, as in
        # `(fun n => n, n)`: what the first one bound is no longer bound.
        scan.scope = set(outer)


def _angle(scan: _Scan, inner: str) -> set[str]:
    """Read what stands between ``⟨`` and ``⟩``.

    Returns:
        The free names of an anonymous constructor, each field of which is a
        term of its own: in ``⟨fun n => n, n⟩`` the last ``n`` is free. After
        binder notation it is a pattern, as in ``fun ⟨a, b⟩ => …``, which
        binds its names and mentions none.
    """
    if scan.binding:
        scan.introduced += _IDENTIFIER.findall(mask_strings(inner))
        return set()
    return free_names(inner, frozenset(scan.scope))


def free_names(text: str, bound: frozenset[str] = frozenset()) -> set[str]:
    """Collect the names a term mentions without binding them itself.

    Binder notation (``∀``, ``∃``, ``fun``, ``∑`` and the like) and
    set-builder notation bind names from where they are introduced to the end
    of the term they stand in: the bracketed region, or the next comma that
    separates terms. So in ``n = n ∧ (∀ n : Nat, n = n)`` the first two ``n``
    are free and the last two are not, and in ``(fun n => n, n)`` the last
    one is free. A binder's own type is read before its name is bound, so
    ``∀ (n : Fin n), …`` mentions the outer ``n``. A type ascription such as
    ``(n : Nat)`` binds nothing.

    Args:
        text: A Lean term, such as the type of a theorem.
        bound: Names already bound where the term stands.

    Returns:
        The free identifiers, and for a dotted one also its first component.
    """
    masked = mask_strings(text)
    free: set[str] = set()
    scan = _Scan(set(bound))
    position = 0
    while position < len(masked):
        character = masked[position]
        keyword = _BINDER_NOTATION.match(masked, position)
        identifier = None if keyword else _IDENTIFIER.match(masked, position)
        if character in OPENING:
            end = _closing(masked, position)
            inner = text[position + 1 : end]
            free |= _group(inner, character, scan.binding, scan.scope)
            position = end + 1
        elif keyword:
            scan.binding = True
            position = keyword.end()
        elif identifier:
            name = identifier[0].rstrip(".")
            if scan.binding:
                scan.introduced.append(name)
            elif name.split(".")[0] not in scan.scope:
                free.update((name, name.split(".")[0]))
            position = identifier.end()
        elif character == "⟨":
            end = _pattern_end(masked, position)
            free |= _angle(scan, text[position + 1 : end])
            position = end + 1
        elif scan.binding and character == ":":
            # `∀ n : Fin n, …`: the type is read before `n` is bound.
            end = _binder_type_end(masked, position + 1)
            free |= free_names(text[position + 1 : end], frozenset(scan.scope))
            scan.bind()
            position = end
        else:
            if not character.isspace():
                _punctuation(scan, masked, position, bound)
            position += 1
    return free
