"""Build what the model is shown for a declaration.

For a declaration that source extraction recorded a statement context for,
that is the statement with the section variables and included hypotheses it
uses; otherwise it is the source up to the proof, with the stored docstring.
With either come the definitions of the terms the statement uses, and a
fingerprint of all of it identifies the description made from it.
"""

import re

from sqlalchemy import Connection, inspect, select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.generation import Target
from lean_explore.extract.informalize.prompt import (
    PromptDeclaration,
    input_fingerprint,
)
from lean_explore.extract.informalize.statement import statement_text
from lean_explore.extract.informalize.terms import TermIndex, parse_dependencies
from lean_explore.extract.source.comments import blank_comments, comment_spans
from lean_explore.extract.source.scope import mask_strings
from lean_explore.models import Declaration, StatementContext

_INNERMOST_BRACKETS = re.compile(r"\[[^\[\]]*\]")

Contexts = dict[str, tuple[str, str | None]]
"""Statement context and note of each declaration that has one, by name."""

DeclarationRow = tuple[int, str, str, str, str | None, str | None]
"""Id, name, module, source text, docstring and dependencies."""


def has_table(connection: Connection, table: str) -> bool:
    """Whether a database has a table that older extractions lack."""
    return inspect(connection).has_table(table)


async def load_statement_contexts(session: AsyncSession) -> Contexts:
    """Load every recorded statement context and note, by declaration name."""
    connection = await session.connection()
    if not await connection.run_sync(has_table, StatementContext.__tablename__):
        return {}
    result = await session.execute(
        select(StatementContext.name, StatementContext.context, StatementContext.note)
    )
    return {name: (context, note) for name, context, note in result}


def _own_doc_comment(statement: str) -> str:
    """Find the doc comment that documents a declaration.

    Args:
        statement: The declaration's source.

    Returns:
        The first doc comment, if only attributes, other comments and
        wrappers such as ``open Nat in`` stand before it; otherwise nothing.
        ``/-- … -/`` inside a string literal or after the declaration has
        begun is not its doc comment.
    """
    code = mask_strings(blank_comments(statement))
    for start, end in comment_spans(statement):
        if not statement.startswith("/--", start):
            continue
        before = code[:start]
        while _INNERMOST_BRACKETS.search(before):
            before = _INNERMOST_BRACKETS.sub("", before)
        before = before.strip("@ \n\t")
        is_own = not before or before.split()[-1] == "in"
        return statement[start + 3 : end - 2] if is_own else ""
    return ""


def _statement(source_text: str, docstring: str | None) -> str:
    """Write what is shown for a declaration without a statement context.

    The stored docstring is added when the source does not hold it, as for a
    docstring that doc-gen4 reports from elsewhere.
    """
    statement = statement_text(source_text)
    documentation = " ".join((docstring or "").split())
    # Only the declaration's doc comment counts: the words can also occur in
    # the code itself.
    comment = " ".join(_own_doc_comment(statement).split())
    if documentation and documentation not in comment:
        return f"/-- {(docstring or '').strip()} -/\n{statement}"
    return statement


def build_target(row: DeclarationRow, contexts: Contexts, terms: TermIndex) -> Target:
    """Build what the model is shown for one declaration."""
    identifier, name, module, source_text, docstring, dependencies = row
    context, note = contexts.get(name, (None, None))
    statement = context or _statement(source_text, docstring)
    quoted = tuple(terms.terms_for([parse_dependencies(dependencies)]))
    fingerprint = input_fingerprint(PromptDeclaration(name, statement, note), quoted)
    return Target(identifier, name, module, statement, note, quoted, fingerprint)


async def load_term_index(session: AsyncSession, contexts: Contexts) -> TermIndex:
    """Index every declaration's definition for quoting in prompts."""
    result = await session.execute(
        select(Declaration.name, Declaration.source_text, Declaration.dependencies)
    )
    rows = ((name, source, dependencies) for name, source, dependencies in result)
    return TermIndex.from_rows(rows, contexts)


DECLARATION_COLUMNS = (
    Declaration.id,
    Declaration.name,
    Declaration.module,
    Declaration.source_text,
    Declaration.docstring,
    Declaration.dependencies,
)
"""The columns of a ``DeclarationRow``; embeddings are left out."""


async def load_targets(
    session: AsyncSession, rows: list[DeclarationRow]
) -> list[Target]:
    """Build what the model is shown for each of the given declarations.

    Args:
        session: Async database session for the search database.
        rows: The declarations, as ``DECLARATION_COLUMNS`` selects them.

    Returns:
        One target per row, in the same order.
    """
    contexts = await load_statement_contexts(session)
    terms = await load_term_index(session, contexts)
    return [build_target(row, contexts, terms) for row in rows]
