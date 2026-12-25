"""Backend interface shared by the MCP tools.

The MCP server can be backed by the remote API client or by a local search
service. Both satisfy the ``SearchBackend`` protocol, so the tools never need
to know which one they are talking to.
"""

from typing import Protocol, runtime_checkable

from lean_explore.models import (
    FileContents,
    FileListing,
    PackageList,
    SearchResponse,
    SearchResult,
    SearchSummaryResponse,
)


@runtime_checkable
class SearchBackend(Protocol):
    """Asynchronous search and retrieval operations used by the MCP tools."""

    async def search(
        self,
        query: str,
        limit: int = 20,
        *,
        packages: list[str] | None = None,
    ) -> SearchResponse:
        """Search for Lean declarations in the backend's default search style."""
        ...

    async def get_by_id(self, declaration_id: int) -> SearchResult | None:
        """Retrieve a declaration by id, or None when it does not exist."""
        ...

    async def get_by_ids(self, declaration_ids: list[int]) -> list[SearchResult]:
        """Retrieve several declarations, leaving out ids that do not exist."""
        ...

    async def search_packages(
        self, query: str | None = None, limit: int = 20
    ) -> PackageList:
        """Find packages by name or topic, or list them all."""
        ...

    async def list_files(
        self, path: str, limit: int = 200, offset: int = 0
    ) -> FileListing:
        """List what sits directly in a package or a folder.

        Raises PathNotFoundError when the path names no folder.
        """
        ...

    async def get_file_contents(
        self, path: str, limit: int = 100, offset: int = 0
    ) -> FileContents:
        """List the declarations of a file, in the order it states them.

        Raises PathNotFoundError when the path names no file.
        """
        ...


@runtime_checkable
class SummaryBackend(Protocol):
    """A backend whose server summarizes a search itself.

    The API's answers do not say how relevant a result is, so only its server
    can leave out the weak matches.
    """

    async def search_summary(
        self,
        query: str,
        limit: int = 10,
        packages: list[str] | None = None,
        include_weak_matches: bool = False,
    ) -> SearchSummaryResponse:
        """Search for short results, without those that probably do not fit."""
        ...
