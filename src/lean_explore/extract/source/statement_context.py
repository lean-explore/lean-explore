"""Write out what each declaration states, with the scope it relies on.

A language model that describes a declaration needs its whole statement. The
declaration's own source leaves part of it out: the section variables it uses
and the hypotheses that ``include`` adds are written elsewhere in the file.
Shown only ``theorem foo : a * b = b * a``, a model has to guess what ``a``
and ``b`` are.

For every declaration of a package the parser writes a statement context: the
namespace and the opened namespaces, a ``variable`` line with exactly the
section variables the declaration uses, then the declaration up to its proof.
A declaration that the source does not state itself (an alias, or a constant
an attribute such as ``to_additive`` generates) gets the statement it comes
from and a sentence saying how it differs. A field or a constructor is shown
under the header of its type, with a sentence saying which arguments Lean
gives it. The rules are documented in the parser's ``statement`` module
(``lean_source::statement``).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class StatementContext:
    """What one declaration states, as shown to a language model."""

    statement: str
    """Namespace, opened namespaces, used section variables and statement."""

    note: str | None = None
    """How the declaration differs from the statement, when the statement is
    that of the declaration it is an alias of or is generated from."""

    namespace: str = field(default="", compare=False)
    """The namespace the declaration is written in."""

    opens: tuple[str, ...] = field(default=(), compare=False)
    """The ``open`` commands in effect at the declaration, as written. With
    ``namespace`` these are parts of ``statement``, kept for a caller that
    shows a body written under them."""

    confidence: str | None = field(default=None, compare=False)
    """``exact`` when Lean's rule decides each section variable on the text,
    ``approximated`` when a heuristic decides some."""


def statement_contexts(
    parser: ModuleType,
    paths: list[Path],
    parsed: list[list[dict[str, Any]]],
    context_paths: Sequence[Path] = (),
) -> list[dict[int, StatementContext]]:
    """Write the statement context of every declaration of a package.

    Args:
        parser: The ``lean_source_parser`` module.
        paths: The package's source files.
        parsed: The declarations of each file, as ``parse_files`` returns them
            with ``references=True``, in the order of ``paths``. The
            references give the target of each alias.
        context_paths: The source files of the toolchain and of the package's
            dependencies. Their classes and notations count, and an alias
            may be shown the statement of one of their declarations; their
            declarations get no context of their own.

    Returns:
        For each file, the statement context of each named declaration by its
        index in the file. Contexts are kept by position and not by name, so
        that two declarations with one name each keep their own. A generated
        constant whose parent is missing has none.
    """
    written = parser.statement_contexts(
        [str(path) for path in paths],
        declarations=parsed,
        context_paths=[str(path) for path in context_paths],
        structured=True,
    )
    return [
        {
            index: StatementContext(
                context["statement"],
                context["note"],
                namespace=context["namespace"],
                opens=tuple(context["opens"]),
                confidence=context["confidence"],
            )
            for index, context in file_contexts.items()
        }
        for file_contexts in written
    ]
