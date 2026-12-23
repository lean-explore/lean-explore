"""Write out what each declaration states, with the scope it relies on.

A language model that describes a declaration needs its whole statement. The
declaration's own source leaves part of it out: the section variables it uses
and the hypotheses that ``include`` adds are written elsewhere in the file.
Shown only ``theorem foo : a * b = b * a``, a model has to guess what ``a``
and ``b`` are.

For every declaration of a package this module writes a statement context:
the namespace and the opened namespaces, a ``variable`` line with exactly the
section variables the declaration uses, then the declaration up to its proof.
A declaration that the source does not state itself (an alias, or a constant
an attribute such as ``to_additive`` generates) gets the statement it comes
from and a sentence saying how it differs.

The parser writes the statements, as it has every file read already; see
``lean_source::statement`` for how it finds the variables a declaration uses.
This module adds what takes the whole package: what an alias stands for.
"""

from dataclasses import dataclass
from typing import Any

from lean_explore.extract.source.aliases import (
    Lookup,
    Written,
    alias_note,
    alias_target,
)
from lean_explore.extract.source.generated_notes import generated_note


@dataclass(frozen=True)
class StatementContext:
    """What one declaration states, as shown to a language model."""

    statement: str
    """Namespace, opened namespaces, used section variables and statement."""

    note: str | None = None
    """How the declaration differs from the statement, when the statement is
    that of the declaration it is an alias of or is generated from."""


def _file_written(declarations: list[dict[str, Any]], file: int) -> dict[int, Written]:
    """Index what one file states itself, named or not, by index in the file."""
    return {
        declaration["index"]: Written(
            declaration, declaration["namespace"], declaration["statement"], None, file
        )
        for declaration in declarations
        if not declaration["generated"]
    }


def _named(
    declarations: list[dict[str, Any]], written: dict[int, Written]
) -> dict[str, Written]:
    """Index a file's named declarations, the first of each name.

    A generated constant stands with the statement of the declaration it is
    generated from and a note saying how it differs.
    """
    named: dict[str, Written] = {}
    for declaration in declarations:
        name = declaration["name"]
        if not name:
            continue
        if not declaration["generated"]:
            named.setdefault(name, written[declaration["index"]])
            continue
        parent = written.get(declaration["parent"])
        if parent is not None:
            note = generated_note(
                name, declaration["origin"], parent.declaration["name"]
            )
            entry = Written(
                declaration, parent.namespace, parent.statement, note, parent.file
            )
            named.setdefault(name, entry)
    return named


def _context(
    declaration: dict[str, Any], written: dict[int, Written], lookup: Lookup
) -> StatementContext | None:
    """Write the statement context of one named declaration."""
    name = declaration["name"]
    if declaration["generated"]:
        parent = written.get(declaration["parent"])
        if parent is None:
            return None
        note = generated_note(name, declaration["origin"], parent.declaration["name"])
        # `@[to_dual b] alias a := t`: the parent is an alias, and what it
        # states is the statement of `t`.
        stated, _ = alias_target(parent, lookup)
        if stated is None:
            return StatementContext(parent.statement, note)
        return StatementContext(
            stated.statement,
            f"{note} `{parent.declaration['name']}` is another name for "
            f"`{stated.declaration['name']}`, the declaration shown.",
        )
    own = written[declaration["index"]]
    target, reverse = alias_target(own, lookup)
    if target is None:
        return StatementContext(own.statement)
    note = alias_note(name, target.declaration["name"], reverse)
    if target.note:
        # The target is itself generated: say both steps.
        note = f"{note} {target.note}"
    return StatementContext(target.statement, note)


def statement_contexts(
    parsed: list[list[dict[str, Any]]],
) -> list[dict[int, StatementContext]]:
    """Write the statement context of every declaration of a package.

    Args:
        parsed: The declarations of each file, as ``parse_files`` returns them
            with ``text=True``, ``references=True`` and ``statements=True``.
            The references give the target of each alias.

    Returns:
        For each file, the statement context of each named declaration by its
        index in the file. Contexts are kept by position and not by name, so
        that two declarations with one name each keep their own. A generated
        constant whose parent is missing has none.
    """
    written = [
        _file_written(declarations, file) for file, declarations in enumerate(parsed)
    ]
    named = [
        _named(declarations, in_file)
        for declarations, in_file in zip(parsed, written, strict=True)
    ]
    public: dict[str, Written] = {}
    for names in named:
        for name, entry in names.items():
            # A private declaration cannot be an alias target in another file.
            if "private" not in (entry.declaration.get("modifiers") or ()):
                public.setdefault(name, entry)

    def lookup(file: int, name: str) -> Written | None:
        return named[file].get(name) or public.get(name)

    contexts = []
    for in_file, declarations in zip(written, parsed, strict=True):
        file_contexts = {}
        for declaration in declarations:
            if declaration["name"]:
                context = _context(declaration, in_file, lookup)
                if context is not None:
                    file_contexts[declaration["index"]] = context
        contexts.append(file_contexts)
    return contexts
