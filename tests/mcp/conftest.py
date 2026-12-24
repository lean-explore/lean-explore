"""Shared fixtures for MCP tests: an in-memory backend and a connected client."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from mcp import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from lean_explore.library import PathNotFoundError
from lean_explore.mcp import tools  # noqa: F401
from lean_explore.mcp.app import _BACKEND_ATTRIBUTE, attach_backend, mcp_app
from lean_explore.models import (
    FileContents,
    FileDeclaration,
    FileEntry,
    FileListing,
    FolderEntry,
    PackageList,
    PackageSummary,
    SearchResponse,
    SearchResult,
)


def make_result(declaration_id: int = 1, **overrides: object) -> SearchResult:
    """Build a SearchResult with sensible defaults for tests.

    Args:
        declaration_id: The declaration id.
        **overrides: Field values that replace the defaults.

    Returns:
        A populated SearchResult.
    """
    fields: dict[str, object] = {
        "id": declaration_id,
        "name": f"Test.decl{declaration_id}",
        "module": "Test.Module",
        "docstring": "A test docstring.",
        "source_text": f"def decl{declaration_id} := {declaration_id}",
        "source_link": f"https://example.com/decl{declaration_id}",
        "dependencies": '["Nat.add"]',
        "informalization": "**Test Title.** A test informalization.",
    }
    fields.update(overrides)
    return SearchResult(**fields)


class FakeBackend:
    """In-memory SearchBackend that records the searches it receives."""

    def __init__(self, results: list[SearchResult]):
        """Store the results that every search will return.

        Args:
            results: Declarations available to search and get_by_id.
        """
        self.results = results
        self.search_calls: list[dict[str, object]] = []
        self.browse_calls: list[dict[str, object]] = []

    async def search(
        self,
        query: str,
        limit: int = 20,
        *,
        packages: list[str] | None = None,
    ) -> SearchResponse:
        """Record the call and return the stored results, truncated to limit."""
        self.search_calls.append({"query": query, "limit": limit, "packages": packages})
        results = self.results[:limit]
        return SearchResponse(
            query=query, results=results, count=len(results), processing_time_ms=7
        )

    async def get_by_id(self, declaration_id: int) -> SearchResult | None:
        """Return the stored result with the given id, or None."""
        return next((r for r in self.results if r.id == declaration_id), None)

    async def get_by_ids(self, declaration_ids: list[int]) -> list[SearchResult]:
        """Return the stored results with the given ids."""
        found = [await self.get_by_id(i) for i in declaration_ids]
        return [result for result in found if result is not None]

    async def search_packages(
        self, query: str | None = None, limit: int = 20
    ) -> PackageList:
        """Record the call; know only the package 'Test'."""
        self.browse_calls.append({"query": query, "limit": limit})
        if query not in (None, "Test"):
            return PackageList(packages=[], total=0)
        package = PackageSummary(
            name="Test", libraries=["Test"], files=1, declarations=2
        )
        return PackageList(packages=[package], total=1)

    async def list_files(
        self, path: str, limit: int = 200, offset: int = 0
    ) -> FileListing:
        """Record the call; know only the folder 'Test'."""
        self.browse_calls.append({"path": path, "limit": limit, "offset": offset})
        if path != "Test":
            raise PathNotFoundError("No such folder. Did you mean: Test?")
        return FileListing(
            path="Test",
            folders=[FolderEntry(name="Inner", files=3)],
            files=[FileEntry(name="Module", declarations=2)],
            total=2,
        )

    async def get_file_contents(
        self, path: str, limit: int = 100, offset: int = 0
    ) -> FileContents:
        """Record the call; every file holds one theorem and goes on."""
        self.browse_calls.append({"path": path, "limit": limit, "offset": offset})
        theorem = FileDeclaration(id=1, name="Test.decl1", kind="theorem")
        return FileContents(
            path=path, module="Test.Module", results=[theorem], total=2, next_offset=1
        )


@pytest.fixture
def backend() -> FakeBackend:
    """A fake backend holding two declarations."""
    return FakeBackend(
        [
            make_result(1),
            make_result(
                2, module="Test.Other", docstring=None, informalization="No title."
            ),
        ]
    )


@asynccontextmanager
async def connect(backend: FakeBackend) -> AsyncIterator[ClientSession]:
    """Open an in-memory MCP client session to mcp_app backed by ``backend``.

    This is a context manager rather than a fixture because the session must be
    entered and exited in the same task, which pytest-asyncio fixtures do not
    guarantee.

    Args:
        backend: The backend the server's tools will use.

    Yields:
        A client session connected to mcp_app.
    """
    previous = getattr(mcp_app, _BACKEND_ATTRIBUTE, None)
    attach_backend(mcp_app, backend)
    try:
        async with create_connected_server_and_client_session(mcp_app) as session:
            yield session
    finally:
        setattr(mcp_app, _BACKEND_ATTRIBUTE, previous)
