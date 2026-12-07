"""Find the declaration that a generated constant comes from.

A constant that an attribute, a ``deriving`` clause or a command generates
has no declaration of its own in the source. Lean records it at the attribute
or clause that makes it, which lies in the declaration that carries it, or in
an ``attribute`` command that names the declaration; the parser also predicts
some generated names together with the declaration they come from.
"""

import re
from dataclasses import dataclass
from typing import Any

from lean_explore.extract.environment.export import ExportedConstant, Range

_TOKEN = re.compile(r"[^\W\d][\w.!?']*")
"""An attribute or class name, as it starts the text at a generated constant's
range."""

_ATTRIBUTE_COMMAND = re.compile(r"\s*attribute\s*\[")
"""The start of an ``attribute [...] names`` command."""


def contains(outer: Range, inner: Range) -> bool:
    """Whether one range contains another."""
    return outer[:2] <= inner[:2] and inner[2:] <= outer[2:]


@dataclass(frozen=True)
class Parent:
    """The declaration of the file that a constant is generated from."""

    declaration: dict[str, Any]
    origin: str | None
    """The attribute or clause that generates the constant, if known."""

    found_by: str
    """``parser`` when the parser predicted the constant's name,
    ``position`` when Lean's range lies in the declaration, ``attribute``
    when it lies in an ``attribute`` command naming it."""


class Parents:
    """Find the declaration a constant without a parser declaration comes from.

    The parser predicts some generated names and records the declaration
    that carries the attribute. Otherwise Lean records a generated constant at
    the attribute or clause that makes it, which lies in the declaration that
    carries it, or in an ``attribute`` command that names the declaration.
    Only a declaration that is a row of the file is taken.
    """

    def __init__(
        self,
        declarations: list[dict[str, Any]],
        lines: list[str],
        row_names: set[str],
    ):
        """Index a file's declarations.

        Args:
            declarations: The file's declarations as the parser reports them.
            lines: The file's source lines.
            row_names: The names of the file's rows.
        """
        from lean_explore.extract.environment.reconcile import (
            _authored,
            _lean_range,
        )

        by_index = {d["index"]: d for d in declarations}
        self._lines = lines
        self._predicted: dict[str, tuple[dict[str, Any], Range, str | None]] = {}
        for declaration in declarations:
            parent = by_index.get(declaration.get("parent"))
            if (
                declaration["generated"]
                and declaration["name"]
                and parent is not None
                and parent["name"] in row_names
            ):
                self._predicted.setdefault(
                    declaration["name"],
                    (parent, _lean_range(parent), declaration["origin"]),
                )
        self._written = [
            (_lean_range(d), d)
            for d in _authored(declarations).values()
            if d["name"] in row_names
        ]
        self._by_last: dict[str, list[dict[str, Any]]] = {}
        for _, declaration in self._written:
            last = declaration["name"].rsplit(".", 1)[-1]
            self._by_last.setdefault(last, []).append(declaration)

    def _origin(self, lean_range: Range) -> str | None:
        """The attribute or ``deriving`` clause written at a range."""
        line, column = lean_range[0], lean_range[1]
        if not 0 < line <= len(self._lines):
            return None
        text = self._lines[line - 1]
        match = _TOKEN.match(text[column:])
        if match is None:
            return None
        if re.search(r"\bderiving\b[^:=]*$", text[:column]):
            return f"deriving {match.group()}"
        return match.group()

    def _named(self, constant: ExportedConstant) -> dict[str, Any] | None:
        """The declaration an ``attribute`` command at the constant names.

        The command may name several; the one taken is then the one whose
        name the constant's name extends.
        """
        assert constant.range is not None
        if not 0 < constant.range[0] <= len(self._lines):
            return None
        line = self._lines[constant.range[0] - 1]
        start = _ATTRIBUTE_COMMAND.match(line)
        if start is None:
            return None
        depth, end = 1, start.end()
        while end < len(line) and depth:
            depth += {"[": 1, "]": -1}.get(line[end], 0)
            end += 1
        names = line[end:].split("--")[0].split()
        candidates = [
            declaration
            for name in names
            for declaration in self._by_last.get(name.rsplit(".", 1)[-1], [])
            if declaration["name"] == name or declaration["name"].endswith(f".{name}")
        ]
        if len(candidates) > 1:
            last = constant.name.rsplit(".", 1)[-1]
            candidates = [
                d for d in candidates if last.startswith(d["name"].rsplit(".", 1)[-1])
            ]
        return candidates[0] if len(candidates) == 1 else None

    def _origin_within(
        self, lean_range: Range, constant: ExportedConstant
    ) -> str | None:
        """The attribute or clause at a constant's range inside a declaration."""
        if constant.range is None or constant.range == lean_range:
            return None
        if not contains(lean_range, constant.range):
            return None
        return self._origin(constant.range)

    def find(self, constant: ExportedConstant) -> Parent | None:
        """The declaration a constant is generated from, if one is found.

        A name the parser predicts without its attribute, such as an instance
        of a ``deriving`` clause, takes the clause written at Lean's range.
        """
        if constant.name in self._predicted:
            declaration, lean_range, origin = self._predicted[constant.name]
            if origin is None:
                origin = self._origin_within(lean_range, constant)
            return Parent(declaration, origin, "parser")
        if constant.range is None:
            return None
        containing = [
            (lean_range, declaration)
            for lean_range, declaration in self._written
            if declaration["name"] != constant.name
            and contains(lean_range, constant.range)
        ]
        if containing:
            # The innermost declaration, for one written inside another.
            lean_range, declaration = max(containing, key=lambda item: item[0][:2])
            origin = self._origin_within(lean_range, constant)
            return Parent(declaration, origin, "position")
        named = self._named(constant)
        if named is not None:
            return Parent(named, self._origin(constant.range), "attribute")
        return None


def generated_note(constant: ExportedConstant, parent: Parent) -> str:
    """Say what a generated constant is generated from."""
    by = f" by `{parent.origin}`" if parent.origin else ""
    return (
        f"`{constant.name}` is generated from `{parent.declaration['name']}`{by}, "
        f"and the statement shown is that of `{constant.name}`."
    )
