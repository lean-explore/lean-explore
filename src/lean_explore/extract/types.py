"""Type definitions for doc-gen4 data extraction."""

from pydantic import BaseModel


class Declaration(BaseModel):
    """A declaration for database storage - mirrors schemas.Declaration."""

    name: str
    """Fully qualified Lean name."""

    module: str
    """Module name."""

    docstring: str | None
    """Documentation string, if available."""

    source_text: str
    """The actual Lean source code."""

    source_link: str
    """GitHub URL to the source code."""

    dependencies: list[str] | None
    """List of declaration names this declaration depends on."""

    statement_context: str | None = None
    """The statement with the section scope it uses, for informalization.

    Written by source extraction, which sees the ``variable``, ``include``
    and ``open`` commands around the declaration; None on the doc-gen4 path.
    """

    statement_note: str | None = None
    """How the declaration differs from ``statement_context``, when that is
    the statement of the declaration it is an alias of or is generated from."""

    statement_confidence: str | None = None
    """How the section variables of ``statement_context`` were chosen:
    ``exact`` when Lean's rule decides each on the text, ``approximated``
    when a heuristic decides some. A statement from a build's export is
    ``exact``, or ``ambiguous`` when two of its parts still print alike."""

    name_confidence: str | None = None
    """How far the name can be trusted when source extraction reports it:
    ``exact``, ``approximate`` or ``low`` (see ``settings.NAME_CONFIDENCES``);
    None on the doc-gen4 path."""

    statement_route: str | None = None
    """What wrote ``statement_context``: ``source`` when it is reconstructed
    from the source, ``environment`` when it is Lean's exported statement,
    ``fallback`` when it is reconstructed in a module that the package's
    export does not cover or match."""
