"""Client for interacting with the remote Lean Explore API."""

from typing import Any

import httpx

from lean_explore.config import Config
from lean_explore.library.paths import PathNotFoundError
from lean_explore.models import (
    FileContents,
    FileListing,
    PackageList,
    SearchResponse,
    SearchResult,
    SearchSummaryResponse,
)


class ApiClient:
    """Async client for the remote Lean Explore API.

    This client handles making HTTP requests to the public API and parsing
    responses into SearchResult objects. The ``api_key`` argument is accepted
    and ignored so existing integrations continue to start without changes.
    """

    def __init__(self, api_key: str | None = None, timeout: float = 30.0):
        """Initialize the API client.

        Args:
            api_key: Deprecated compatibility argument. It is ignored.
            timeout: Default timeout for HTTP requests in seconds. A busy server
                lets a search wait for up to 15 seconds before it begins.
        """
        del api_key
        self.base_url: str = Config.API_BASE_URL
        self.api_key: str | None = None
        self.timeout: float = timeout
        self._headers: dict[str, str] = {}

    async def search(
        self,
        query: str,
        limit: int = 20,
        rerank_top: int | None = None,  # Ignored for API (server handles reranking)
        packages: list[str] | None = None,
        ranking: str | None = None,
    ) -> SearchResponse:
        """Search for Lean declarations via the API.

        Args:
            query: The search query string.
            limit: Maximum number of results to return.
            rerank_top: Ignored for API backend (included for interface consistency).
            packages: Filter results to specific packages (e.g., ["Mathlib"]).
            ranking: Search style to ask the server for (e.g., "tree+jev");
                None leaves the choice to the server.

        Returns:
            SearchResponse containing results and metadata.

        Raises:
            httpx.HTTPStatusError: If the API returns an HTTP error status.
            httpx.RequestError: For network-related issues.
        """
        del rerank_top  # Unused - server handles reranking
        endpoint = f"{self.base_url}/search"
        params: dict[str, str | int] = {"q": query, "limit": limit}
        if packages:
            params["packages"] = ",".join(packages)
        if ranking:
            params["ranking"] = ranking

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(endpoint, params=params, headers=self._headers)
            response.raise_for_status()
            data = response.json()

            # Parse API response into our types
            results = [SearchResult(**item) for item in data.get("results", [])]

            return SearchResponse(
                query=query,
                results=results,
                count=len(results),
                processing_time_ms=data.get("processing_time_ms"),
            )

    async def search_summary(
        self,
        query: str,
        limit: int = 10,
        packages: list[str] | None = None,
        include_weak_matches: bool = False,
    ) -> SearchSummaryResponse:
        """Search via the API for short results, as an agent would read them.

        Args:
            query: The search query string.
            limit: Maximum number of results to return.
            packages: Filter results to specific packages (e.g., ["Mathlib"]).
            include_weak_matches: Also return the results that probably do not
                fit the query, which are otherwise left out.

        Returns:
            The id, name, module, and short description of each result.

        Raises:
            ValueError: If the API refuses the request as invalid.
            httpx.HTTPStatusError: If the API returns an HTTP error status.
            httpx.RequestError: For network-related issues.
        """
        params: dict[str, Any] = {"q": query, "limit": limit}
        if packages:
            params["packages"] = ",".join(packages)
        if include_weak_matches:
            params["include_weak_matches"] = "true"
        return SearchSummaryResponse(**await self._get("/search/summary", params))

    async def get_by_id(self, declaration_id: int) -> SearchResult | None:
        """Retrieve a declaration by ID via the API.

        Args:
            declaration_id: The declaration ID.

        Returns:
            SearchResult if found, None otherwise.

        Raises:
            httpx.HTTPStatusError: If the API returns an error (except 404).
            httpx.RequestError: For network-related issues.
        """
        endpoint = f"{self.base_url}/declarations/{declaration_id}"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(endpoint, headers=self._headers)

            if response.status_code == 404:
                return None

            response.raise_for_status()
            return SearchResult(**response.json())

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        """Ask the API for something other than a search.

        Raises:
            PathNotFoundError: If the API says that a folder or file does not
                exist; the message is the server's.
            ValueError: If the API refuses the request as invalid.
            httpx.HTTPStatusError: If the API returns another error status.
            httpx.RequestError: For network-related issues.
        """
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(
                f"{self.base_url}{path}", params=params, headers=self._headers
            )
        if response.status_code in (400, 404):
            try:
                message = response.json().get("error")
            except (ValueError, AttributeError):
                message = None  # Not an answer of the API itself.
            if message and response.status_code == 404:
                raise PathNotFoundError(message)
            if message:
                raise ValueError(message)
        response.raise_for_status()
        return response.json()

    async def get_by_ids(self, declaration_ids: list[int]) -> list[SearchResult]:
        """Retrieve several declarations via the API.

        Args:
            declaration_ids: Their ids, at most 50.

        Returns:
            Those that exist, in the order asked for, without repeats.
        """
        if not declaration_ids:
            return []
        ids = ",".join(map(str, declaration_ids))
        data = await self._get("/declarations", {"ids": ids})
        return [SearchResult(**item) for item in data["results"]]

    async def get_fields(
        self, declaration_ids: list[int], fields: list[str]
    ) -> list[dict[str, Any]]:
        """Retrieve only some fields of several declarations via the API.

        Args:
            declaration_ids: Their ids, at most 50.
            fields: Names of SearchResult fields, e.g., ["source_text"].

        Returns:
            The id, the name, and those fields of each declaration that
            exists, in the order asked for, without repeats.

        Raises:
            ValueError: If no field is given or one does not exist.
        """
        if not fields:
            raise ValueError("Name at least one field.")
        if not declaration_ids:
            return []
        ids = ",".join(map(str, declaration_ids))
        params = {"ids": ids, "fields": ",".join(fields)}
        return (await self._get("/declarations", params))["results"]

    async def search_packages(
        self, query: str | None = None, limit: int = 20
    ) -> PackageList:
        """Find packages by name or topic via the API.

        Args:
            query: Words of a name or a topic, or None for every package.
            limit: The most packages to return.

        Returns:
            The packages that fit, best first.
        """
        params: dict[str, Any] = {"limit": limit}
        if query:
            params["q"] = query
        return PackageList(**await self._get("/packages", params))

    async def list_files(
        self, path: str, limit: int = 200, offset: int = 0
    ) -> FileListing:
        """List what sits directly in a package or a folder via the API.

        Args:
            path: The name of a package, or a path or module name.
            limit: The most folders and files to list.
            offset: How many to pass over first.

        Returns:
            The folders, then the files, each in alphabetical order.

        Raises:
            PathNotFoundError: If the path names no folder.
        """
        params = {"path": path, "limit": limit, "offset": offset}
        return FileListing(**await self._get("/files", params))

    async def get_file_contents(
        self, path: str, limit: int = 100, offset: int = 0
    ) -> FileContents:
        """List the declarations of a file via the API.

        Args:
            path: The path or module name of the file.
            limit: The most declarations to list.
            offset: How many to pass over first.

        Returns:
            The declarations, in the order the file states them.

        Raises:
            PathNotFoundError: If the path names no file.
        """
        params = {"path": path, "limit": limit, "offset": offset}
        return FileContents(**await self._get("/files/contents", params))
