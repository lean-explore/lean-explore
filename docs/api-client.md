# API Client

`lean_explore.api.ApiClient` is an async HTTP client for the hosted
LeanExplore API. It ships with the base package: no PyTorch, no local
indices, no data download required.

## Install

```bash
pip install lean-explore
```

No account or API key is required.

## Quick start

```python
import asyncio
from lean_explore.api import ApiClient

async def main():
    client = ApiClient()

    response = await client.search("prime number divisibility", limit=5)
    for result in response.results:
        print(f"{result.name}  ({result.module})")

asyncio.run(main())
```

Every method is `async`, so call them from
inside an async function or via `asyncio.run`.

## `ApiClient`

```python
ApiClient(api_key: str | None = None, timeout: float = 30.0)
```

| Parameter | Default | Description |
|---|---|---|
| `api_key` | `None` | Deprecated compatibility argument. Accepted and ignored. |
| `timeout` | `30.0` | HTTP timeout in seconds for every request. A busy server lets a search wait for up to 15 seconds before it begins. |

The client hits `https://www.leanexplore.com/api/v2` by default.

### `search()`

```python
async def search(
    query: str,
    limit: int = 20,
    rerank_top: int | None = None,
    packages: list[str] | None = None,
    ranking: str | None = None,
) -> SearchResponse
```

| Parameter | Default | Description |
|---|---|---|
| `query` | *required* | Declaration name or natural-language text. |
| `limit` | `20` | Maximum results to return. |
| `rerank_top` | `None` | Ignored by the API backend (reranking is server-side). Accepted for interface parity with the local `Service`. |
| `ranking` | `None` | [Search style](./search-styles.md) to ask the server for, e.g. `"tree+jev"`. `None` leaves the choice to the server, which may offer only some styles. |
| `packages` | `None` | Filter by package, e.g., `["Mathlib", "Std"]`. |

Returns a [`SearchResponse`](./data-models.md#searchresponse) with `query`,
`results`, `count`, and `processing_time_ms`.

Raises:

- `httpx.HTTPStatusError`: the API returned a non-2xx status.
- `httpx.RequestError`: network, DNS, or timeout failure.

### `search_summary()`

```python
async def search_summary(
    query: str,
    limit: int = 10,
    packages: list[str] | None = None,
    include_weak_matches: bool = False,
) -> SearchSummaryResponse
```

A search with short results, for an agent that pays for all it reads. It ranks
as the MCP `search` tool does, so its results can differ a little from
`search()`.
Each has only an id, a name, a module, and a short description. Results that
probably do not fit the query are left out as in the
[MCP `search` tool](./mcp-server.md), unless `include_weak_matches` is set. Returns a
[`SearchSummaryResponse`](./data-models.md#searchsummaryresponse). Read more
about the results you choose with `get_fields()`.

### `get_by_id()`

```python
async def get_by_id(declaration_id: int) -> SearchResult | None
```

Fetches a single declaration by its numeric id (ids come from `search`
results). Returns a [`SearchResult`](./data-models.md#searchresult) on hit,
or `None` on a 404. Other non-2xx statuses raise
`httpx.HTTPStatusError`.

### `get_by_ids()`

```python
async def get_by_ids(declaration_ids: list[int]) -> list[SearchResult]
```

Fetches up to 50 declarations in one request, in the order asked for. Ids that
do not exist are left out.

### `get_fields()`

```python
async def get_fields(declaration_ids: list[int], fields: list[str]) -> list[dict]
```

Fetches only some fields of up to 50 declarations, e.g.,
`["source_text", "docstring"]`. Each result has those fields, the `id`, and the
`name`. The fields are those of [`SearchResult`](./data-models.md#searchresult).
A field that does not exist raises `ValueError`.

### `search_packages()`, `list_files()`, and `get_file_contents()`

```python
async def search_packages(query: str | None = None, limit: int = 20) -> PackageList
async def list_files(path: str, limit: int = 200, offset: int = 0) -> FileListing
async def get_file_contents(path: str, limit: int = 100, offset: int = 0) -> FileContents
```

Browse the index: find packages by name or topic, list one level of a package
or folder, and list the declarations of a file in order. A path is written as
`Mathlib/Topology` or `Mathlib.Topology`. One that does not exist raises
`lean_explore.library.PathNotFoundError`, whose message suggests the closest
paths. See [Data Models](./data-models.md#packagelist-filelisting-and-filecontents).

## Full example

```python
import asyncio
from lean_explore.api import ApiClient

async def main():
    client = ApiClient(timeout=60.0)

    response = await client.search(
        query="continuous function on a compact set",
        limit=10,
        packages=["Mathlib"],
    )
    print(f"{response.count} results in {response.processing_time_ms} ms")

    # Grab the first result's full source
    if response.results:
        first = response.results[0]
        print(f"\n{first.name}")
        print(first.source_link)
        print(first.source_text)

        # Round-trip by id
        same = await client.get_by_id(first.id)
        assert same is not None and same.id == first.id

asyncio.run(main())
```

## Notes

- The client creates a fresh `httpx.AsyncClient` per call. If you make many
  rapid requests, consider wrapping them in `asyncio.gather(...)`; they run
  concurrently without extra setup.
- Package names follow the casing shown in results (e.g., `Mathlib`, `Std`,
  `PhysLean`).
- For offline use or custom tuning, see [Local Search Backend](./local-backend.md)
  and use `lean_explore.search.Service` instead.

## See also

- [Data Models](./data-models.md): field reference for `SearchResult` and
  `SearchResponse`.
- [Configuration](./configuration.md): environment variables and data paths.
