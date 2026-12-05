"""Track the section scope of a Lean file from the parser's command list.

A declaration's statement is more than its own source: the ``variable``
commands in force add objects and assumptions, ``include`` and ``omit`` add
and remove them, and ``namespace`` and ``open`` decide what its names refer
to. The build-free parser reports those commands in file order
(``lean_source_parser.commands``); this module replays them and records the
scope in force at each declaration.

Nothing is elaborated. A ``variable`` command is read as a list of bracketed
binder groups, which is how Mathlib and most Lean code write it. Brackets
inside string literals are not brackets.
"""

import re
from dataclasses import dataclass, field
from typing import Any

OPENING = "([{⦃"
CLOSING = ")]}⦄"

_SCOPED_COMMANDS = ("variable", "open", "include", "omit")
"""Commands that change the scope and can be limited to one declaration."""

_FRAME_COMMANDS = ("namespace", "section", "mutual")
"""Commands that a later ``end`` closes."""

_TRAILING_IN = re.compile(r"\sin$")
"""``include h in`` applies to the next declaration only."""

_STRING_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"')


def mask_strings(text: str) -> str:
    """Blank out string literals, keeping every offset.

    Args:
        text: Lean source.

    Returns:
        The text with the contents of each string literal replaced by spaces,
        so that a bracket or colon inside a string is not taken for syntax.
    """
    return _STRING_LITERAL.sub(
        lambda match: '"' + " " * (len(match[0]) - 2) + '"', text
    )


@dataclass
class Binder:
    """One bracketed group of a ``variable`` command.

    ``names`` is empty for an anonymous instance such as ``[Group G]``.
    ``type`` is empty for a group that states no type: ``variable {M}``
    introduces ``M`` without one, and ``variable (R)`` after ``{R : Type*}``
    only makes ``R`` explicit.
    """

    names: list[str]
    type: str
    bracket: str

    @property
    def is_instance(self) -> bool:
        """Whether the binder is an instance argument, ``[...]``."""
        return self.bracket == "["

    def render(self) -> str:
        """Write the binder as Lean source."""
        closing = CLOSING[OPENING.index(self.bracket)]
        names = " ".join(self.names)
        if names and self.type:
            return f"{self.bracket}{names} : {self.type}{closing}"
        return f"{self.bracket}{names or self.type}{closing}"


def binder_groups(text: str) -> list[tuple[str, str]]:
    """Split a binder list into its top-level bracketed groups.

    Args:
        text: Lean source such as ``{α : Type*} [Group α] (a b : α)``.

    Returns:
        The opening bracket and the inner text of each top-level group.
    """
    groups = []
    depth = 0
    start = 0
    for position, character in enumerate(mask_strings(text)):
        if character in OPENING:
            if depth == 0:
                start = position
            depth += 1
        elif character in CLOSING and depth:
            depth -= 1
            if depth == 0:
                groups.append((text[start], text[start + 1 : position]))
    return groups


def split_binder(inner: str) -> tuple[list[str], str]:
    """Separate the names of a binder group from its type.

    Args:
        inner: The text between the brackets of one group.

    Returns:
        The names before the top-level colon and the type after it. A group
        without a colon has no names; its text is returned as the type.
    """
    depth = 0
    for position, character in enumerate(mask_strings(inner)):
        if character in OPENING:
            depth += 1
        elif character in CLOSING:
            depth -= 1
        elif (
            character == ":"
            and depth == 0
            and inner[position + 1 : position + 2] != "="
        ):
            return inner[:position].split(), inner[position + 1 :].strip()
    return [], inner.strip()


def parse_binders(text: str) -> list[Binder]:
    """Read the binder groups of a ``variable`` command or a signature.

    Args:
        text: The binders, without the ``variable`` keyword.

    Returns:
        One binder per group. A group without a colon is an anonymous
        instance when it is bracketed with ``[]``, and otherwise a list of
        names without a type.
    """
    binders = []
    for bracket, inner in binder_groups(text):
        names, type_text = split_binder(inner)
        if not names and bracket != "[":
            binders.append(Binder(names=inner.split(), type="", bracket=bracket))
        else:
            binders.append(Binder(names=names, type=type_text, bracket=bracket))
    return binders


def normalize(text: str) -> str:
    """Collapse runs of whitespace, to compare two ways of writing a type.

    Whitespace inside a string literal is part of the type and is kept.
    """
    pieces = re.split(f"({_STRING_LITERAL.pattern})", text)
    for position in range(0, len(pieces), 2):
        pieces[position] = re.sub(r"\s+", " ", pieces[position])
    return "".join(pieces).strip()


@dataclass
class ScopeFrame:
    """What one ``section``, ``namespace`` or ``mutual`` adds to the scope."""

    binders: list[Binder] = field(default_factory=list)
    opens: list[str] = field(default_factory=list)
    changes: list[tuple[str, list[str], list[str]]] = field(default_factory=list)
    """``include`` and ``omit`` commands in source order: the command, the
    variable names it lists (bare, or as the name of a bracketed binder) and
    the instance types it lists in brackets, normalised."""


@dataclass
class ScopeSnapshot:
    """The scope in force at one declaration."""

    namespace: str
    opens: list[str]
    binders: list[Binder]
    included: frozenset[str]
    """Variables that ``include`` adds whether or not they are mentioned."""

    omitted: frozenset[str]
    """Variables, and named instances, that ``omit`` removes."""

    omitted_positions: frozenset[int] = frozenset()
    """Positions in ``binders`` of the instances that ``omit [...]`` removes
    by their type."""


def merge_binders(declared: list[Binder]) -> list[Binder]:
    """Resolve redeclarations in a sequence of ``variable`` binders.

    Args:
        declared: Binders in the order the file declares them.

    Returns:
        The variables in force. A name declared again with a type replaces
        its earlier declaration; a name listed again without a type keeps its
        type and position and takes the new bracket; a name listed without a
        type for the first time is a new variable.
    """
    merged: list[Binder] = []
    for binder in declared:
        if binder.is_instance:
            merged.append(Binder(list(binder.names), binder.type, binder.bracket))
        elif binder.type:
            _drop_names(merged, set(binder.names))
            merged.append(Binder(list(binder.names), binder.type, binder.bracket))
        else:
            _rebracket(merged, binder)
    return merged


def _drop_names(merged: list[Binder], names: set[str]) -> None:
    """Remove redeclared names from the non-instance binders."""
    for existing in merged:
        if not existing.is_instance:
            existing.names = [name for name in existing.names if name not in names]
    merged[:] = [binder for binder in merged if binder.is_instance or binder.names]


def _rebracket(merged: list[Binder], update: Binder) -> None:
    """Apply a typeless binder: change brackets, or add new variables."""
    known: set[str] = set()
    position = 0
    while position < len(merged):
        existing = merged[position]
        position += 1
        if existing.is_instance:
            continue
        known.update(existing.names)
        moved = [name for name in existing.names if name in update.names]
        if not moved:
            continue
        kept = [name for name in existing.names if name not in update.names]
        if kept:
            existing.names = kept
            merged.insert(position, Binder(moved, existing.type, update.bracket))
            position += 1
        else:
            existing.bracket = update.bracket
    fresh = [name for name in update.names if name not in known]
    if fresh:
        merged.append(Binder(fresh, "", update.bracket))


class ScopeTracker:
    """Replay a file's scope commands."""

    def __init__(self) -> None:
        """Start at the top of a file, outside every section."""
        self._frames = [ScopeFrame()]

    def push(self) -> None:
        """Enter a ``section`` or ``namespace``."""
        self._frames.append(ScopeFrame())

    def pop(self) -> None:
        """Leave the innermost ``section`` or ``namespace``."""
        if len(self._frames) > 1:
            self._frames.pop()

    def apply(self, kind: str, text: str) -> None:
        """Apply one scope command to the innermost frame.

        Args:
            kind: ``variable``, ``open``, ``include`` or ``omit``.
            text: The command as written, keyword included.
        """
        frame = self._frames[-1]
        body = text.split(None, 1)[1] if len(text.split(None, 1)) > 1 else ""
        if kind == "variable":
            frame.binders.extend(parse_binders(body))
        elif kind == "open":
            frame.opens.append(normalize(text))
        elif kind in ("include", "omit"):
            names = re.sub(r"\[[^\]]*\]", " ", mask_strings(body)).split()
            instances = []
            # `omit [Fintype α]` selects an instance by its type, and
            # `omit [i : Fintype α]` by its name as well.
            for bracket, inner in binder_groups(body):
                if bracket == "[":
                    selector_names, selector_type = split_binder(inner)
                    names.extend(selector_names)
                    instances.append(normalize(selector_type))
            frame.changes.append((kind, names, instances))

    def snapshot(self, namespace: str) -> ScopeSnapshot:
        """Record the scope in force.

        Args:
            namespace: The namespace the parser reports at this point.

        Returns:
            The merged variables, opens, includes and omits of every frame.
        """
        frames = self._frames
        binders = merge_binders([b for frame in frames for b in frame.binders])
        included: set[str] = set()
        omitted: set[str] = set()
        omitted_positions: set[int] = set()
        # The latest command about a variable decides, as in Lean.
        for frame in frames:
            for kind, names, instances in frame.changes:
                if kind == "include":
                    included.update(names)
                    omitted.difference_update(names)
                    omitted_positions -= {
                        position
                        for position, binder in enumerate(binders)
                        if set(binder.names) & set(names)
                    }
                    continue
                omitted.update(names)
                included.difference_update(names)
                omitted_positions.update(
                    position
                    for position, binder in enumerate(binders)
                    if binder.is_instance and normalize(binder.type) in instances
                )
        return ScopeSnapshot(
            namespace=namespace,
            opens=[opened for frame in frames for opened in frame.opens],
            binders=binders,
            included=frozenset(included),
            omitted=frozenset(omitted),
            omitted_positions=frozenset(omitted_positions),
        )


def _command_kind(command: dict[str, Any], text: str) -> str:
    """Name a command, recognising ``include`` and ``omit``.

    The parser reports both as ``other``.
    """
    words = text.split(None, 1)
    if command["kind"] == "other" and words and words[0] in ("include", "omit"):
        return words[0]
    return command["kind"]


def _depth(text: str) -> int:
    """Count the scopes a ``namespace`` or ``end`` command opens or closes."""
    words = text.split()
    return len(words[1].split(".")) if len(words) > 1 else 1


def scopes_at_declarations(
    commands: list[dict[str, Any]], source: bytes
) -> dict[int, ScopeSnapshot]:
    """Find the scope in force at each declaration of a file.

    Args:
        commands: The file's commands from ``lean_source_parser.commands``.
        source: The file's contents, which the command ranges index by byte.

    Returns:
        The scope at each command that is not itself a scope command, keyed
        by the byte offset where the command starts. A scope command ending in
        ``in`` applies to the command it wraps only: the next declaration, or
        every declaration of the ``mutual`` block that follows. Other
        commands ending in ``in``, such as ``set_option … in``, wrap the same
        declaration and are passed over. A scope command that is itself
        wrapped, as ``open Nat`` in ``include n in open Nat``, ends with its
        wrapper and changes nothing. ``namespace A.B`` opens two scopes and
        ``end A.B`` closes two.
    """
    tracker = ScopeTracker()
    scopes: dict[int, ScopeSnapshot] = {}
    pending: list[tuple[str, str]] = []
    for command in commands:
        start, end = command["range"][0], command["range"][3]
        text = source[start:end].decode("utf-8", "replace").rstrip()
        kind = _command_kind(command, text)
        wraps_next = bool(_TRAILING_IN.search(text))
        if kind in _FRAME_COMMANDS:
            for _ in range(_depth(text)):
                tracker.push()
            # `include h in mutual … end` covers the whole block.
            if kind == "mutual":
                for pending_kind, pending_text in pending:
                    tracker.apply(pending_kind, pending_text)
            pending = []
        elif kind == "end":
            for _ in range(_depth(text)):
                tracker.pop()
        elif kind in _SCOPED_COMMANDS and wraps_next:
            pending.append((kind, text[:-2].rstrip()))
        elif kind in _SCOPED_COMMANDS:
            # Wrapped by `… in`, the command ends with its wrapper.
            if not pending:
                tracker.apply(kind, text)
            pending = []
        elif not wraps_next:
            scopes[start] = _snapshot_with(tracker, pending, command["namespace"])
            pending = []
    return scopes


def _snapshot_with(
    tracker: ScopeTracker, pending: list[tuple[str, str]], namespace: str
) -> ScopeSnapshot:
    """Record the scope with one-declaration commands applied on top."""
    if not pending:
        return tracker.snapshot(namespace)
    tracker.push()
    for kind, text in pending:
        tracker.apply(kind, text)
    snapshot = tracker.snapshot(namespace)
    tracker.pop()
    return snapshot
