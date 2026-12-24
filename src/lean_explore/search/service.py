"""Service layer for search operations."""

import asyncio
import threading
import time

from lean_explore.library import LibraryReader
from lean_explore.models import (
    FileContents,
    FileListing,
    PackageList,
    SearchResponse,
    SearchResult,
)
from lean_explore.search.engine import SearchEngine


class Service:
    """Service wrapper for search operations.

    Provides a clean interface for searching and retrieving declarations.
    """

    def __init__(self, engine: SearchEngine | None = None):
        """Initialize the search service.

        Args:
            engine: SearchEngine instance. Defaults to new engine.
        """
        self.engine = engine or SearchEngine()
        self._library: LibraryReader | None = None
        self._library_lock = threading.Lock()

    @property
    def library(self) -> LibraryReader:
        """Reads the engine's database by package, folder, and file."""
        with self._library_lock:
            if self._library is None:
                self._library = LibraryReader(self.engine.db_url)
            return self._library

    async def close(self) -> None:
        """Close the engine: its threads, connections and decision models."""
        if self._library is not None:
            self._library.close()
        await self.engine.close()

    async def __aenter__(self) -> "Service":
        """Use the service as an async context manager."""
        return self

    async def __aexit__(self, *exception) -> None:
        """Close the service."""
        await self.close()

    async def search(
        self,
        query: str,
        limit: int = 20,
        rerank_top: int | None = 50,
        packages: list[str] | None = None,
        ranking: str | None = None,
    ) -> SearchResponse:
        """Search for Lean declarations.

        Args:
            query: Search query string.
            limit: Maximum number of results to return.
            rerank_top: Number of candidates to rerank with cross-encoder, in
                styles that use it.
            packages: Filter results to specific packages (e.g., ["Mathlib"]).
            ranking: Search style (see lean_explore.search.styles), or None
                for the engine's default.

        Returns:
            SearchResponse containing results and metadata.
        """
        start_time = time.time()

        results = await self.engine.search(
            query=query,
            limit=limit,
            rerank_top=rerank_top,
            packages=packages,
            ranking=ranking,
        )

        processing_time_ms = int((time.time() - start_time) * 1000)

        return SearchResponse(
            query=query,
            results=results,
            count=len(results),
            processing_time_ms=processing_time_ms,
        )

    async def get_by_id(self, declaration_id: int) -> SearchResult | None:
        """Retrieve a declaration by ID.

        Args:
            declaration_id: The declaration ID.

        Returns:
            SearchResult if found, None otherwise.
        """
        return await self.engine.get_by_id(declaration_id)

    # The methods below read the database in a worker thread, through the
    # reader's own connection: they never wait for a search.

    async def get_by_ids(self, declaration_ids: list[int]) -> list[SearchResult]:
        """Retrieve several declarations; see LibraryReader.get_by_ids."""
        return await asyncio.to_thread(lambda: self.library.get_by_ids(declaration_ids))

    async def search_packages(
        self, query: str | None = None, limit: int = 20
    ) -> PackageList:
        """Find packages; see LibraryReader.search_packages."""
        return await asyncio.to_thread(
            lambda: self.library.search_packages(query, limit)
        )

    async def list_files(
        self, path: str, limit: int = 200, offset: int = 0
    ) -> FileListing:
        """List a package or folder; see LibraryReader.list_files."""
        return await asyncio.to_thread(
            lambda: self.library.list_files(path, limit, offset)
        )

    async def get_file_contents(
        self, path: str, limit: int = 100, offset: int = 0
    ) -> FileContents:
        """List the declarations of a file; see LibraryReader.get_file_contents."""
        return await asyncio.to_thread(
            lambda: self.library.get_file_contents(path, limit, offset)
        )
