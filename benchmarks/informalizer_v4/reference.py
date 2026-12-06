"""Build what a grader sees from the exact Lean export, never from the inputs.

The grading reference is the file the exact route's exporter writes: a header
line (``schema`` ``lean-explore-statements``, ``version`` 1), then one object
per constant with its ``name``, ``module``, ``kind``, ``info`` (the kind of
Lean declaration: ``theorem`` for every proof, ``definition``, ``inductive``,
``opaque``, ...), ``flags``, ``signature`` as Lean prints it, ``doc``, the
``value`` of a small definition, the parents a structure ``extends``, and the
``type_constants`` its type mentions. A grader is shown the declaration's
exact signature, its body when the body says what it is (a definition's
value, a structure's fields, an inductive type's constructors), and the
exact signatures of the terms the type uses. Proofs, including the value of
an instance of a class of propositions, are never shown. Nothing comes from
the statement context the generating model read, so an error in that
context cannot make a wrong description look faithful.

The fixture builder writes a stand-in export from a parsed database; its
header says ``"fixture": true`` and every packet built from it says so.
"""

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.common import sha256_file, sha256_text
from benchmarks.informalizer_v4.config import PacketSettings
from lean_explore.extract.informalize.terms import common_dependencies

SCHEMA = "lean-explore-statements"
SCHEMA_VERSION = 1
VALUE_KINDS = frozenset({"def", "abbrev", "instance"})
"""Kinds whose value is shown when the export gives no ``info``."""

STRUCTURE_KINDS = frozenset({"structure", "class"})
INDUCTIVE_KINDS = frozenset({"inductive"})


@dataclass(frozen=True)
class Constant:
    """One constant of the export."""

    name: str
    module: str
    kind: str
    signature: str | None
    value: str | None = None
    extends: str | None = None
    type_constants: tuple[str, ...] = ()
    doc: str | None = None
    flags: frozenset[str] = frozenset()
    truncated: bool = False
    info: str = ""

    @property
    def shows_value(self) -> bool:
        """Whether the value says what the constant is, as the exact route rules.

        A theorem's value is a proof and an opaque constant's says nothing
        about it; only a definition's value is shown.
        """
        if self.info:
            return self.info == "definition" and self.kind != "projection"
        return self.kind in VALUE_KINDS


@dataclass
class Export:
    """The grading reference."""

    header: dict[str, Any]
    constants: dict[str, Constant]
    use_counts: Counter[str]
    fields_of: dict[str, list[str]]
    sha256: str
    constructors_of: dict[str, list[str]]

    @property
    def is_fixture(self) -> bool:
        """Whether this is a stand-in written from parsed sources."""
        return bool(self.header.get("fixture"))

    def kinds(self) -> dict[str, str]:
        """Kind of every constant, by name."""
        return {name: constant.kind for name, constant in self.constants.items()}


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the objects of a JSON Lines file."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _constant(record: dict[str, Any]) -> Constant:
    """Read one exported constant."""
    return Constant(
        name=record["name"],
        module=record.get("module", ""),
        kind=record.get("kind", ""),
        signature=record.get("signature"),
        value=record.get("value"),
        extends=record.get("extends"),
        type_constants=tuple(record.get("type_constants", ())),
        doc=record.get("doc"),
        flags=frozenset(record.get("flags", ())),
        truncated=bool(
            record.get("signature_truncated") or record.get("value_truncated")
        ),
        info=record.get("info", ""),
    )


def _check_header(header: dict[str, Any], path: Path) -> None:
    """Reject a file that is not an export of the supported version."""
    if header.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a statement export (no {SCHEMA} header)")
    if header.get("version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError(
            f"{path} has statement export version {header.get('version')}; "
            f"this reader understands version {SCHEMA_VERSION}"
        )


def load_export(path: Path) -> Export:
    """Read a grading reference.

    Raises:
        ValueError: If the first line is not a supported export header.
    """
    lines = _lines(path)
    header = next(lines, {})
    _check_header(header, path)
    constants: dict[str, Constant] = {}
    uses: Counter[str] = Counter()
    fields_of: dict[str, list[str]] = {}
    constructors_of: dict[str, list[str]] = {}
    for record in lines:
        constant = _constant(record)
        constants.setdefault(constant.name, constant)
        uses.update(set(constant.type_constants))
        parent = constant.name.rsplit(".", 1)[0]
        if constant.kind == "projection" or "projection" in constant.flags:
            fields_of.setdefault(parent, []).append(constant.name)
        elif constant.kind == "constructor":
            constructors_of.setdefault(parent, []).append(constant.name)
    return Export(
        header, constants, uses, fields_of, sha256_file(path), constructors_of
    )


def _cut(text: str, limit: int) -> str:
    """Shorten a text to ``limit`` characters, marking the cut."""
    return text if len(text) <= limit else text[:limit] + " …"


def _term_block(constant: Constant, settings: PacketSettings) -> str:
    """One term's exact signature and, for a definition, its body."""
    text = f"-- {constant.name} ({constant.kind})\n"
    text += constant.signature or constant.name
    if constant.shows_value and constant.value:
        text += f" :=\n  {constant.value}"
    return _cut(text, settings.max_term_characters)


def chosen_terms(name: str, export: Export, settings: PacketSettings) -> list[Constant]:
    """The terms a declaration's type uses that a grader should see defined.

    Very common constants, and those listed as common in production, are
    left out; the rest are taken rarest first, up to ``max_terms``.
    """
    constant = export.constants[name]
    skipped = common_dependencies()
    candidates = [
        export.constants[term]
        for term in dict.fromkeys(constant.type_constants)
        if term in export.constants and term != name and term not in skipped
    ]
    candidates.sort(key=lambda term: (export.use_counts[term.name], term.name))
    return candidates[: settings.max_terms]


@dataclass(frozen=True)
class Packet:
    """What a grader is shown about one declaration."""

    name: str
    kind: str
    text: str
    sha256: str
    fixture: bool


def _lean_block(title: str, body: str) -> str:
    """A titled Lean code block."""
    return f"{title}:\n```lean\n{body}\n```"


def build_packet(name: str, export: Export, settings: PacketSettings) -> Packet:
    """Write the grading packet of one declaration.

    Raises:
        KeyError: If the export has no such constant.
    """
    constant = export.constants[name]
    signature = _cut(constant.signature or name, settings.max_signature_characters)
    parts = [
        f"Declaration: `{name}` (kind: {constant.kind})",
        _lean_block("Exact signature, as Lean prints it", signature),
    ]
    if constant.shows_value and constant.value:
        value = _cut(constant.value, settings.max_value_characters)
        parts.append(_lean_block("Definition body, as Lean prints it", f":= {value}"))
    if constant.kind in STRUCTURE_KINDS:
        parts.append(_fields_block(constant, export, settings))
    if constant.kind in INDUCTIVE_KINDS:
        parts.append(_constructors_block(constant, export, settings))
    if constant.truncated:
        parts.append(
            "The printed signature or body was cut by the exporter's length limit."
        )
    terms = chosen_terms(name, export, settings)
    if terms:
        listed = "\n\n".join(_term_block(term, settings) for term in terms)
        title = "Terms the statement uses, with their exact signatures"
        parts.append(_lean_block(title, listed))
    if settings.include_docstring and constant.doc:
        parts.append(f"Docstring (supporting context only):\n{_cut(constant.doc, 800)}")
    text = "\n\n".join(part for part in parts if part)
    return Packet(name, constant.kind, text, sha256_text(text), export.is_fixture)


def _fields_block(constant: Constant, export: Export, settings: PacketSettings) -> str:
    """The parents and fields of a structure or class."""
    lines = []
    if constant.extends:
        lines.append(f"-- extends {constant.extends}")
    for field_name in export.fields_of.get(constant.name, [])[: settings.max_fields]:
        field_constant = export.constants[field_name]
        lines.append(field_constant.signature or field_name)
    if not lines:
        return ""
    return _lean_block("Parents and fields", "\n".join(lines))


def _constructors_block(
    constant: Constant, export: Export, settings: PacketSettings
) -> str:
    """The constructors of an inductive type."""
    names = export.constructors_of.get(constant.name, [])[: settings.max_fields]
    lines = [export.constants[n].signature or n for n in names]
    if not lines:
        return ""
    return _lean_block("Constructors", "\n".join(lines))
