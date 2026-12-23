"""Point out what a statement may rely on without naming it.

The ``variable`` line of a statement context lists the section variables the
text of a declaration uses. Lean also uses some that the text never names. In

    variable {F α β : Type*} [SupHomClass F α β] …
    lemma image_sups (f : F) (s t : Set α) : f '' (s ⊻ t) = f '' s ⊻ f '' t

nothing mentions ``β``, and yet ``f`` maps to it and preserves suprema. Lean
finds that out by resolving instances, which cannot be done on text. What can
be done is to say which assumptions are attached to the variables that are
used, and let the reader of the statement decide. The same goes for local
notation: a file can define ``m`` to stand for a quantity.

Hints are written as Lean comments. A description depends on the code of a
statement and not on its comments (see ``informalize.substance``), so adding
or changing a hint does not make existing descriptions stale.
"""

import re

from lean_explore.extract.source.comments import blank_comments
from lean_explore.extract.source.free_names import free_names, mentioned_names
from lean_explore.extract.source.lean_text import mask_strings, normalize
from lean_explore.extract.source.scope import (
    CLOSING,
    OPENING,
    Binder,
    ScopeSnapshot,
)

ALSO_IN_SCOPE = "-- Also in scope, applies only where the statement needs it:"
"""Starts the line that lists assumptions the declaration does not name."""

SHORTHAND = "-- Shorthand in this file:"
"""Starts each line that gives a local notation the declaration uses."""

MAX_HINTED_BINDERS = 32
"""At most this many binders are listed: those found first, starting from the
variables that the declaration uses."""

_FIRST_ARGUMENT_CLASS = re.compile(r"(Like|HomClass|EquivClass|MemClass)$")
"""Classes about their first argument, as ``FunLike F α β`` is about ``F``.
Others are about their last, as ``Module R M`` is about ``M``."""

_FOUND_BY_LEAN = "ModelWithCorners"
"""Type of the variables that manifold notation fills in without naming."""

_NOTATION_TOKEN = re.compile(r'"((?:\\.|[^"\\])*)"')


def _arguments(text: str) -> list[str]:
    """Split an application at the spaces outside its brackets."""
    pieces = [""]
    depth = 0
    for character in mask_strings(normalize(text)):
        depth += (character in OPENING) - (character in CLOSING)
        if character == " " and depth == 0:
            pieces.append("")
        else:
            pieces[-1] += character
    return pieces


def _subject(class_type: str, variables: set[str]) -> set[str]:
    """Find the variables an instance is about: ``M`` in ``Module R M``."""
    head, *arguments = _arguments(class_type)
    if not arguments:
        return set()
    first = _FIRST_ARGUMENT_CLASS.search(head)
    return mentioned_names(arguments[0 if first else -1]) & variables


def _uses_notation(notation: str, text: str) -> bool:
    """Whether every token of a notation occurs in a piece of source."""
    left = notation.split("=>", 1)[0]
    tokens = [token.strip() for token in _NOTATION_TOKEN.findall(left)]
    tokens = [token for token in tokens if token]
    return bool(tokens) and all(
        re.search(
            (r"(?<![\w.'])" if token[0].isalnum() else "")
            + re.escape(token)
            + (r"(?![\w'])" if token[-1].isalnum() else ""),
            text,
        )
        for token in tokens
    )


def used_notations(notations: list[str], text: str) -> list[str]:
    """Select the local notations a statement uses.

    Args:
        notations: The local notation commands in force, in source order.
        text: The part of the declaration that states it.

    Returns:
        Those whose tokens occur in the statement, or in what another used
        one stands for, in source order.
    """
    text = mask_strings(blank_comments(text))
    used: set[int] = set()
    changed = True
    while changed:
        changed = False
        for position, notation in enumerate(notations):
            if position not in used and _uses_notation(notation, text):
                used.add(position)
                text += "\n" + mask_strings(notation.split("=>", 1)[-1])
                changed = True
    return [notations[position] for position in sorted(used)]


def _notation_names(notation: str) -> set[str]:
    """Find what a notation refers to, its own parameters left out."""
    left, _, right = notation.partition("=>")
    return free_names(right, frozenset(mentioned_names(left)))


def _about_shadowed(binder: Binder, declared: dict[str, int]) -> bool:
    """Whether an instance is about a variable that was declared again since.

    Keys grow in the order of declaration, so such an instance is older than
    the variable that now has the name.
    """
    names = mentioned_names(binder.type)
    return any(declared.get(name, binder.key) > binder.key for name in names)


def attached_binders(
    scope: ScopeSnapshot, selected: list[Binder], mentioned: set[str]
) -> list[Binder]:
    """Find the variables in scope that a declaration may use unnamed.

    Args:
        scope: The scope in force at the declaration.
        selected: The section variables its text uses.
        mentioned: Further variables it uses through local notation.

    Returns:
        The instances about a used variable that also involve an unused one,
        the variables they bring in, and the assumptions on those, in source
        order. What ``omit`` removes is left out, and so are assumptions on
        an earlier variable of the same name.
    """
    binders = scope.binders
    variables = {name for binder in binders for name in binder.names}
    declared = {name: binder.key for binder in binders for name in binder.names}
    known = {name for binder in selected for name in binder.names}
    chosen_keys = {binder.key for binder in selected if binder.is_instance}
    reached = known | (mentioned & variables)
    hinted: list[int] = []
    changed = True
    while changed and len(hinted) < MAX_HINTED_BINDERS:
        changed = False
        for position, binder in enumerate(binders):
            if position in hinted or binder.key in chosen_keys:
                continue
            needs = mentioned_names(binder.type) & variables
            if binder.is_instance:
                if (
                    position in scope.omitted_positions
                    or set(binder.names) & scope.omitted
                    or _about_shadowed(binder, declared)
                ):
                    continue
                subject = _subject(binder.type, variables)
                wanted = needs <= reached or bool(subject) and subject <= reached
            elif set(binder.names) <= known:
                continue
            else:
                fills_in = binder.type.startswith(_FOUND_BY_LEAN) and (
                    _subject(binder.type, variables) <= reached
                )
                wanted = fills_in or bool(set(binder.names) & (reached - known))
            if wanted:
                hinted.append(position)
                reached |= needs
                if binder.is_instance or binder.type.startswith(_FOUND_BY_LEAN):
                    reached |= set(binder.names)
                changed = True
    return [
        _unnamed_part(binders[position], known, reached)
        for position in sorted(hinted[:MAX_HINTED_BINDERS])
    ]


def _unnamed_part(binder: Binder, known: set[str], reached: set[str]) -> Binder:
    """Keep the names of a variable group that a hint is about."""
    if binder.is_instance:
        return binder
    names = [name for name in binder.names if name in reached - known]
    return Binder(names, binder.type, binder.bracket, binder.key)


def scope_hints(scope: ScopeSnapshot, selected: list[Binder], shown: str) -> list[str]:
    """Write the hints for one declaration.

    Args:
        scope: The scope in force at the declaration.
        selected: The section variables its text uses.
        shown: The part of the declaration that states it.

    Returns:
        Comment lines, none if there is nothing to point out.
    """
    notations = used_notations(scope.notations, shown)
    mentioned: set[str] = set()
    for notation in notations:
        mentioned |= _notation_names(notation)
    lines = [f"{SHORTHAND} {normalize(notation)}" for notation in notations]
    attached = attached_binders(scope, selected, mentioned)
    if attached:
        # An assumption can be declared twice; it is listed once.
        rendered = [normalize(binder.render()) for binder in attached]
        latest = {text: position for position, text in enumerate(rendered)}
        listed = " ".join(sorted(latest, key=lambda text: latest[text]))
        lines.append(f"{ALSO_IN_SCOPE} {listed}")
    # A line break inside a string literal would end the comment.
    return [" ".join(line.splitlines()) for line in lines]


def without_hints(statement: str) -> str:
    """Remove the hints from a statement context."""
    return "\n".join(
        line
        for line in statement.split("\n")
        if not line.startswith((ALSO_IN_SCOPE, SHORTHAND))
    )
