"""Find the names a piece of Lean source mentions without binding them.

Whether a declaration uses a section variable depends on whether its
statement mentions the variable's name freely. ``∀ i, f i`` does not mention
a section variable ``i``: the binder introduces its own. Nothing is
elaborated here; the text is read with the binding rules of the notations
Lean code commonly uses.
"""

import re

from lean_explore.extract.source.scope import (
    CLOSING,
    OPENING,
    mask_strings,
    split_binder,
)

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


def _until_comma(masked: str, position: int) -> int:
    """Find the next comma outside brackets, or the end of the text."""
    depth = 0
    for index in range(position, len(masked)):
        if masked[index] in OPENING:
            depth += 1
        elif masked[index] in CLOSING:
            depth -= 1
        elif masked[index] == "," and depth == 0:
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


def free_names(text: str, bound: frozenset[str] = frozenset()) -> set[str]:
    """Collect the names a term mentions without binding them itself.

    Binder notation (``∀``, ``∃``, ``fun``, ``∑`` and the like) and
    set-builder notation bind names from where they are introduced to the end
    of the bracketed region they stand in, so in
    ``n = n ∧ (∀ n : Nat, n = n)`` the first two ``n`` are free and the last
    two are not. A binder's own type is read before its name is bound, so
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
    scope = set(bound)
    introduced: list[str] = []
    binding = False
    position = 0
    while position < len(masked):
        character = masked[position]
        keyword = _BINDER_NOTATION.match(masked, position)
        identifier = None if keyword else _IDENTIFIER.match(masked, position)
        if character in OPENING:
            end = _closing(masked, position)
            free |= _group(text[position + 1 : end], character, binding, scope)
            position = end + 1
        elif keyword:
            binding = True
            position = keyword.end()
        elif identifier:
            name = identifier[0].rstrip(".")
            if binding:
                introduced.append(name)
            elif name.split(".")[0] not in scope:
                free.update((name, name.split(".")[0]))
            position = identifier.end()
        elif binding and character == ":":
            # `∀ n : Fin n, …`: the type is read before `n` is bound.
            end = _until_comma(masked, position + 1)
            free |= free_names(text[position + 1 : end], frozenset(scope))
            position = end
        else:
            if binding and not character.isspace():
                # A comma, an arrow or a predicate such as `∈` ends the list.
                scope.update(introduced)
                introduced = []
                binding = False
            position += 1
    return free
