"""Defines MCP tools for interacting with the Lean Explore search engine."""

import json
import logging
from collections.abc import Awaitable
from typing import Annotated, Any, TypeVar, cast

from mcp.server.fastmcp import Context as MCPContext
from mcp.types import ToolAnnotations
from pydantic import Field
from sqlalchemy.exc import SQLAlchemyError

from lean_explore.library.catalog import expand_package_names
from lean_explore.mcp.app import AppContext, mcp_app
from lean_explore.mcp.backend import SearchBackend
from lean_explore.mcp.relevance import min_relevance_from_env, select_relevant
from lean_explore.mcp.schemas import (
    DependenciesResultDict,
    DescriptionResultDict,
    DocstringResultDict,
    FileContentsDict,
    FileListingDict,
    ModuleResultDict,
    PackageListDict,
    SearchSummaryResponseDict,
    SourceCodeResultDict,
    SourceLinkResultDict,
)
from lean_explore.models.search_types import (
    SearchResultSummary,
    SearchSummaryResponse,
    extract_bold_description,
)

logger = logging.getLogger(__name__)

Answer = TypeVar("Answer")

NO_CONFIDENT_MATCH = (
    "No confident match: these are only the closest results. Try rewording the "
    "query; the index may not have this declaration."
)

NOTHING_IN_PACKAGES = (
    "Nothing found in these packages. Check their names with search_packages, "
    "or search without a filter."
)

NO_PACKAGE = (
    "No package matches. Call search_packages without a query to list them all, "
    "or use search: a large package such as Mathlib covers many subjects."
)

DeclarationIds = Annotated[
    list[int],
    Field(
        min_length=1,
        max_length=20,
        description="Ids from search or get_file_contents, up to 20 at once.",
    ),
]

READ_ONLY_TOOL_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def _get_backend(ctx: MCPContext) -> SearchBackend:
    """Return the backend service stored in the MCP lifespan context.

    Args:
        ctx: The MCP context provided to the tool.

    Returns:
        The configured backend service.
    """
    app_context: AppContext = ctx.request_context.lifespan_context
    return app_context.backend_service


async def _read(answer: Awaitable[Answer]) -> Answer:
    """Await a backend's answer, keeping database details from the client.

    Other errors say what is wrong with the request, and FastMCP passes their
    message on; that of a database error holds the statement and its values.
    """
    try:
        return await answer
    except SQLAlchemyError:
        logger.exception("The index could not be read.")
        raise RuntimeError("The index could not be read.") from None


async def _fetch_field(
    ctx: MCPContext, tool_name: str, declaration_ids: list[int], field: str
) -> dict[str, Any]:
    """Fetch one field of some declarations, together with their ids and names.

    Args:
        ctx: The MCP context, providing access to the backend service.
        tool_name: Name of the calling tool, used for logging.
        declaration_ids: The numeric ids of the declarations.
        field: The SearchResult attribute to return.

    Returns:
        A dictionary with the results, in the order asked for, and the ids
        that do not exist, if any.
    """
    logger.info("MCP tool '%s' called for %d ids", tool_name, len(declaration_ids))
    found = await _read(_get_backend(ctx).get_by_ids(declaration_ids))
    response: dict[str, Any] = {
        "results": [
            {"id": result.id, "name": result.name, field: getattr(result, field)}
            for result in found
        ]
    }
    known = {result.id for result in found}
    missing = [i for i in dict.fromkeys(declaration_ids) if i not in known]
    if missing:
        response["not_found"] = missing
    return response


@mcp_app.tool(
    title="Search Lean declarations",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def search(
    ctx: MCPContext,
    query: str,
    limit: int = 10,
    packages: list[str] | None = None,
    include_weak_matches: bool = False,
) -> SearchSummaryResponseDict:
    """Search Lean 4 declarations and return concise results. Start here.

    Returns only id, name, and a short natural language description for each
    hit, keeping token usage low. After reviewing these summaries, pass the
    ids you need details on, several at once, to the per-field tools
    (get_source_code, get_docstring, get_description, get_module,
    get_dependencies, get_source_link).

    Accepts two kinds of queries:
      - By name: a full or partial Lean declaration name, e.g., "List.map",
        "Nat.Prime", "CategoryTheory.Functor.map".
      - By meaning: an informal natural language description, e.g.,
        "continuous function on a compact set", "sum of a geometric series",
        "a group homomorphism preserving multiplication".

    The search engine handles both styles simultaneously, so you do not need
    to specify which kind of query you are making.

    Results that probably do not fit the query are left out, so there may be
    fewer than limit. A note says when none is a confident match.

    Args:
        ctx: The MCP context, providing access to the backend service.
        query: A Lean declaration name (e.g., "List.filter") or an informal
            natural language description (e.g., "prime number divisibility").
        limit: The maximum number of search results to return. Defaults to 10.
        packages: Filter results to specific packages, by the names that
            search_packages gives (e.g., ["Mathlib", "Lean core"]) or by
            library (e.g., ["Std"]). Defaults to None (all packages).
        include_weak_matches: Also return the results that would be left out,
            e.g., to look for related declarations. Defaults to False.

    Returns:
        A dictionary containing slim search results with id, name, and description.
    """
    logger.info("MCP search tool called; input omitted.")
    response = await _read(
        _get_backend(ctx).search(
            query=query, limit=limit, packages=expand_package_names(packages)
        )
    )
    cutoff = 0.0 if include_weak_matches else min_relevance_from_env()
    selected = select_relevant(response.results, cutoff)
    note = None if selected.confident else NO_CONFIDENT_MATCH
    if packages and not selected.results:
        note = NOTHING_IN_PACKAGES
    summary_response = SearchSummaryResponse(
        query=response.query,
        results=[
            SearchResultSummary(
                id=result.id,
                name=result.name,
                description=extract_bold_description(result.informalization),
            )
            for result in selected.results
        ],
        count=len(selected.results),
        omitted_weak_matches=selected.omitted or None,
        note=note,
        feedback_token=response.feedback_token,
    )
    return cast(
        SearchSummaryResponseDict, summary_response.model_dump(exclude_none=True)
    )


@mcp_app.tool(
    title="Search Lean packages",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def search_packages(
    ctx: MCPContext,
    query: str | None = None,
    limit: int = 20,
) -> PackageListDict:
    """Find the packages in the index by name or topic, or list them all.

    Use this to learn what the index covers, to find a package about a
    subject (e.g., "cryptography", "physics"), or to get the names that the
    packages argument of search and the path of list_files accept.

    It matches words about whole packages. To find a theorem or definition,
    use search.

    Args:
        ctx: The MCP context, providing access to the backend service.
        query: Words of a name or a topic. Leave out to list every package.
        limit: The maximum number of packages to return. Defaults to 20.

    Returns:
        A dictionary with the packages, best match first, each with its name,
        a summary, its libraries (the top folders of its files), its
        repository, and how many files and declarations are indexed.
    """
    logger.info("MCP tool 'search_packages' called; input omitted.")
    found = await _read(_get_backend(ctx).search_packages(query=query, limit=limit))
    response = found.model_dump(exclude_none=True)
    if not found.packages:
        response["note"] = NO_PACKAGE
    return cast(PackageListDict, response)


@mcp_app.tool(
    title="List files of a Lean package",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def list_files(
    ctx: MCPContext,
    path: str,
    limit: int = 200,
    offset: int = 0,
) -> FileListingDict:
    """List the folders and files directly inside a package or folder.

    Shows one level at a time. Each folder comes with the number of files
    below it, and each file with the number of its declarations. To go
    deeper, put a slash and the name of an entry after the returned path:
    "Mathlib/Topology", then "Mathlib/Topology/Order", or "Lean core", then
    "Lean core/Init". Read a file with get_file_contents.

    Args:
        ctx: The MCP context, providing access to the backend service.
        path: The name of a package (e.g., "Mathlib", "Lean core") or the path
            of a folder, as "Mathlib/Topology" or "Mathlib.Topology".
        limit: The maximum number of entries to list. Defaults to 200.
        offset: The number of entries to skip: next_offset of the last answer.

    Returns:
        A dictionary with the path, its folders, its files, the total number
        of entries, and next_offset when there are more.
    """
    logger.info("MCP tool 'list_files' called; input omitted.")
    listing = await _read(
        _get_backend(ctx).list_files(path=path, limit=limit, offset=offset)
    )
    return cast(FileListingDict, listing.model_dump(exclude_none=True))


@mcp_app.tool(
    title="Get contents of a Lean file",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def get_file_contents(
    ctx: MCPContext,
    path: str,
    limit: int = 100,
    offset: int = 0,
) -> FileContentsDict:
    """List the declarations of one file, in the order the file states them.

    Returns the same concise entries as search (id, name, and a short
    description), with the kind of each: theorem, def, instance, and so on.
    Use it to see what is available on a subject or near a declaration found
    by search; get_module gives the file of a declaration. Fetch the code of
    the entries you need with get_source_code.

    The index holds declarations only, so imports and comments between them
    are not shown.

    Args:
        ctx: The MCP context, providing access to the backend service.
        path: The path or module name of the file, as
            "Mathlib/Topology/Order/Compact" or "Mathlib.Topology.Order.Compact".
        limit: The maximum number of declarations to list. Defaults to 100.
        offset: The number of declarations to skip: next_offset of the last
            answer.

    Returns:
        A dictionary with the path, the module name to import, the
        declarations, how many the file has in total, and next_offset when
        there are more.
    """
    logger.info("MCP tool 'get_file_contents' called; input omitted.")
    contents = await _read(
        _get_backend(ctx).get_file_contents(path=path, limit=limit, offset=offset)
    )
    return cast(FileContentsDict, contents.model_dump(exclude_none=True))


@mcp_app.tool(
    title="Get Lean source code",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def get_source_code(
    ctx: MCPContext,
    declaration_ids: DeclarationIds,
) -> SourceCodeResultDict:
    """Retrieve the Lean 4 source code of one or more declarations.

    Use this after search or get_file_contents to inspect statements,
    definitions, and proofs.

    Args:
        ctx: The MCP context, providing access to the backend service.
        declaration_ids: Ids from search or get_file_contents, up to 20.

    Returns:
        A dictionary with results, each an id, name, and source_text,
        and not_found, the ids that do not exist, if any.
    """
    result = await _fetch_field(ctx, "get_source_code", declaration_ids, "source_text")
    return cast(SourceCodeResultDict, result)


@mcp_app.tool(
    title="Get source links",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def get_source_link(
    ctx: MCPContext,
    declaration_ids: DeclarationIds,
) -> SourceLinkResultDict:
    """Retrieve the GitHub links to the source of one or more declarations.

    Use this when you need to reference or link to the original source.

    Args:
        ctx: The MCP context, providing access to the backend service.
        declaration_ids: Ids from search or get_file_contents, up to 20.

    Returns:
        A dictionary with results, each an id, name, and source_link,
        and not_found, the ids that do not exist, if any.
    """
    result = await _fetch_field(ctx, "get_source_link", declaration_ids, "source_link")
    return cast(SourceLinkResultDict, result)


@mcp_app.tool(
    title="Get declaration docstrings",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def get_docstring(
    ctx: MCPContext,
    declaration_ids: DeclarationIds,
) -> DocstringResultDict:
    """Retrieve the documentation strings of one or more declarations.

    Returns the docstring its authors wrote in the source, or null for a
    declaration without one.

    Args:
        ctx: The MCP context, providing access to the backend service.
        declaration_ids: Ids from search or get_file_contents, up to 20.

    Returns:
        A dictionary with results, each an id, name, and docstring,
        and not_found, the ids that do not exist, if any.
    """
    result = await _fetch_field(ctx, "get_docstring", declaration_ids, "docstring")
    return cast(DocstringResultDict, result)


@mcp_app.tool(
    title="Get declaration descriptions",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def get_description(
    ctx: MCPContext,
    declaration_ids: DeclarationIds,
) -> DescriptionResultDict:
    """Retrieve the natural language descriptions of one or more declarations.

    Returns the informalization: an AI-generated plain-English explanation of
    what the declaration states or does.

    Args:
        ctx: The MCP context, providing access to the backend service.
        declaration_ids: Ids from search or get_file_contents, up to 20.

    Returns:
        A dictionary with results, each an id, name, and informalization,
        and not_found, the ids that do not exist, if any.
    """
    result = await _fetch_field(
        ctx, "get_description", declaration_ids, "informalization"
    )
    return cast(DescriptionResultDict, result)


@mcp_app.tool(
    title="Get declaration modules",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def get_module(
    ctx: MCPContext,
    declaration_ids: DeclarationIds,
) -> ModuleResultDict:
    """Retrieve the modules that one or more declarations are in.

    Returns the module to import (e.g., 'Mathlib.Data.List.Basic'), which is
    also the path that get_file_contents reads.

    Args:
        ctx: The MCP context, providing access to the backend service.
        declaration_ids: Ids from search or get_file_contents, up to 20.

    Returns:
        A dictionary with results, each an id, name, and module,
        and not_found, the ids that do not exist, if any.
    """
    result = await _fetch_field(ctx, "get_module", declaration_ids, "module")
    return cast(ModuleResultDict, result)


@mcp_app.tool(
    title="Get declaration dependencies",
    annotations=READ_ONLY_TOOL_ANNOTATIONS,
)
async def get_dependencies(
    ctx: MCPContext,
    declaration_ids: DeclarationIds,
) -> DependenciesResultDict:
    """Retrieve the names of what one or more declarations depend on.

    Use this to understand what a declaration builds upon. To look one of the
    names up, pass it to search.

    Args:
        ctx: The MCP context, providing access to the backend service.
        declaration_ids: Ids from search or get_file_contents, up to 20.

    Returns:
        A dictionary with results, each an id, name, and list of dependencies,
        and not_found, the ids that do not exist, if any.
    """
    response = await _fetch_field(
        ctx, "get_dependencies", declaration_ids, "dependencies"
    )
    for result in response["results"]:
        # The index stores the names as a JSON array.
        result["dependencies"] = json.loads(result["dependencies"] or "[]")
    return cast(DependenciesResultDict, response)
