"""Read the statements that ``lean/ExportStatements.lean`` exports from a build.

The exporter writes one JSON object per constant of the selected modules, with
the signature as Lean prints it and the flags that Lean's own predicates give
it, and filters nothing. This module reads that file and decides which
constants are indexed: those that a user can refer to and that the source
states or that an attribute generates from it. The rule is ``exclusions``.
"""

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "lean-explore-statements"
"""Value of the ``schema`` field of an export's first line."""

SCHEMA_VERSION = 1
"""Line format this reader understands."""

Range = tuple[int, int, int, int]
"""Start line, start column, end line and end column, as Lean records them."""

KINDS = frozenset(
    {
        "theorem",
        "def",
        "abbrev",
        "instance",
        "structure",
        "class",
        "inductive",
        "constructor",
        "projection",
        "axiom",
        "opaque",
        "recursor",
        "quot",
    }
)
"""Values of a constant's ``kind``."""

FLAGS = frozenset(
    {
        "private",
        "internal",
        "internal_detail",
        "aux_recursor",
        "no_confusion",
        "recursor",
        "matcher",
        "reserved",
        "instance",
        "projection",
        "structure",
        "class",
        "unsafe",
        "partial",
        "noncomputable",
        "deprecated",
    }
)
"""Names of the predicates a constant's ``flags`` can list."""

_EXCLUDING_FLAGS = (
    ("private", "private"),
    ("internal_detail", "internal name"),
    ("aux_recursor", "auxiliary recursor"),
    ("no_confusion", "noConfusion"),
    ("recursor", "recursor"),
    ("matcher", "matcher"),
    ("reserved", "reserved name"),
    ("projection", "structure field"),
)
"""Flags that keep a constant out of the index, with the reason reported."""

_AUXILIARY_KINDS = frozenset({"def", "abbrev", "theorem", "opaque"})
"""Kinds that a ``where`` or ``let rec`` clause declares."""


@dataclass(frozen=True)
class ExportedConstant:
    """One constant as the exporter writes it."""

    name: str
    module: str
    kind: str
    """``theorem``, ``def``, ``abbrev``, ``instance``, ``structure``, ``class``,
    ``inductive``, ``constructor``, ``projection``, ``axiom``, ``opaque``,
    ``recursor`` or ``quot``."""

    info: str = ""
    """The kind of Lean declaration: ``theorem`` for every proof (a theorem,
    or an instance of a class of propositions), ``definition``,
    ``inductive``, ``opaque`` and so on."""

    flags: frozenset[str] = frozenset()
    range: Range | None = None
    selection: Range | None = None
    docstring: str | None = None
    signature: str | None = None
    """``Name binders : type``, as ``#check`` prints the constant, or printed
    again with more detail when two of its parts would print the same."""

    signature_truncated: bool = False
    signature_plain: str | None = None
    """The signature as ``#check`` prints it, when ``signature`` is printed
    again with more detail."""

    ambiguity: tuple[str, ...] = ()
    """Which parts print the same without the detail: ``sides``,
    ``hypothesis_conclusion``, ``hypotheses``, ``binder_types`` or
    ``subterms``."""

    disambiguation: str | None = None
    """The detail ``signature`` adds, from ``universe_or_binder`` through
    ``explicit_signature`` in the order the exporter tries them, or
    ``unresolved`` when no level separates some pair of parts."""

    extends: str | None = None
    """The parents of a structure, comma-separated."""

    value: str | None = None
    """What follows ``:=`` in a definition with ``signature``, if small."""

    value_truncated: bool = False
    type_constants: tuple[str, ...] = ()
    """Constants the type mentions, other than instances and internal names."""

    errors: tuple[str, ...] = ()
    also_in: tuple[str, ...] = ()
    """Other modules that list the constant. Lean assigns it to this one, so
    the exporter writes it only here."""


@dataclass
class StatementExport:
    """The part of an export that belongs to one package."""

    lean_version: str
    modules: frozenset[str]
    """Modules of the package that the export covers, with or without
    constants."""

    constants: list[ExportedConstant] = field(default_factory=list)
    """The package's constants, in the export's order."""

    duplicates_dropped: int = 0
    """Lines the exporter left out, over the whole export, because the name
    belongs to another module that lists it."""


def _range(value: list[int] | None) -> Range | None:
    """Convert a range written as a JSON list."""
    return None if value is None else (value[0], value[1], value[2], value[3])


def _constant(record: dict[str, Any]) -> ExportedConstant:
    """Build an ``ExportedConstant`` from one exported line."""
    return ExportedConstant(
        name=record["name"],
        module=record["module"],
        kind=record["kind"],
        info=record.get("info", ""),
        flags=frozenset(record.get("flags", ())),
        range=_range(record.get("range")),
        selection=_range(record.get("selection")),
        docstring=record.get("doc"),
        signature=record.get("signature"),
        signature_truncated=record.get("signature_truncated", False),
        signature_plain=record.get("signature_plain"),
        ambiguity=tuple(record.get("ambiguity", ())),
        disambiguation=record.get("disambiguation"),
        extends=record.get("extends"),
        value=record.get("value"),
        value_truncated=record.get("value_truncated", False),
        type_constants=tuple(record.get("type_constants", ())),
        errors=tuple(
            f"{error['stage']}: {error['message']}"
            for error in record.get("errors", ())
        ),
        also_in=tuple(record.get("also_in", ())),
    )


def _check_header(header: dict[str, Any], path: Path) -> None:
    """Reject a file that is not an export this reader understands."""
    if header.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a statement export (no {SCHEMA} header)")
    if header.get("version") != SCHEMA_VERSION:
        raise ValueError(
            f"{path} has statement export version {header.get('version')}; "
            f"this reader understands version {SCHEMA_VERSION}"
        )


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects of a JSON Lines file."""
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_statement_export(
    path: Path, include_module: Callable[[str], bool]
) -> StatementExport:
    """Read the constants of one package from an export.

    Args:
        path: The exporter's output.
        include_module: Predicate selecting the package's modules.

    Returns:
        The package's covered modules and constants.

    Raises:
        ValueError: If the file is not an export of the supported version.
    """
    lines = _lines(path)
    header = next(lines, {})
    _check_header(header, path)
    export = StatementExport(
        lean_version=header.get("lean_version", ""),
        modules=frozenset(m for m in header.get("modules", ()) if include_module(m)),
        duplicates_dropped=header.get("duplicates_dropped", 0),
    )
    for record in lines:
        if include_module(record["module"]):
            export.constants.append(_constant(record))
    return export


def _contains(outer: Range, inner: Range) -> bool:
    """Whether one range contains another."""
    return outer[:2] <= inner[:2] and inner[2:] <= outer[2:]


def _auxiliary_parent(
    constant: ExportedConstant, by_name: dict[str, ExportedConstant]
) -> str | None:
    """Find the declaration that a helper definition was declared for.

    Lean names a definition of a ``where`` or ``let rec`` clause below its
    parent and records its range inside the parent's body, after the parent's
    name; a ``deriving`` handler names the functions of an instance below the
    instance and gives them the instance's range. A constant that an
    attribute generates is recorded at the attribute, before the name of the
    declaration that carries it, so it is not taken for a helper.
    """
    if constant.kind not in _AUXILIARY_KINDS or constant.range is None:
        return None
    parts = constant.name.split(".")
    for end in range(len(parts) - 1, 0, -1):
        parent = by_name.get(".".join(parts[:end]))
        if parent is None or parent.range is None or parent.selection is None:
            continue
        if _contains(parent.range, constant.range) and (
            constant.range == parent.range or constant.range[:2] >= parent.selection[2:]
        ):
            return parent.name
    return None


def exclusions(constants: Iterable[ExportedConstant]) -> dict[str, str]:
    """Say why each constant that is not indexed is left out.

    A constant is indexed when it has a declaration range, is not private,
    is none of Lean's auxiliary constants (internal names, auxiliary
    recursors, ``noConfusion``, recursors, matchers, reserved names such as
    equation lemmas), is not a structure field, is not a structure's
    ``mk`` constructor, and is not a definition that a ``where`` or
    ``let rec`` clause declares inside another. Instances, attribute-generated
    constants, written constructors and aliases are indexed. These are the
    rules by which source extraction stores declarations, applied to what Lean
    knows instead of to what the source says.

    Args:
        constants: The constants of one package.

    Returns:
        The reason for each constant that is left out, by name.
    """
    constants = list(constants)
    by_module: dict[str, dict[str, ExportedConstant]] = {}
    for constant in constants:
        by_module.setdefault(constant.module, {})[constant.name] = constant
    reasons = {}
    for constant in constants:
        reason = _exclusion(constant, by_module[constant.module])
        if reason is not None:
            reasons[constant.name] = reason
    return reasons


def _exclusion(
    constant: ExportedConstant, by_name: dict[str, ExportedConstant]
) -> str | None:
    """Say why one constant is not indexed, or return None if it is."""
    if constant.range is None:
        return "no declaration range"
    for flag, reason in _EXCLUDING_FLAGS:
        if flag in constant.flags:
            return reason
    if constant.kind == "constructor" and constant.name.endswith(".mk"):
        return "mk constructor"
    parent = _auxiliary_parent(constant, by_name)
    if parent is not None:
        return f"auxiliary definition of {parent}"
    return None
