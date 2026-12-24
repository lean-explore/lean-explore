# MCP Server

LeanExplore ships with a [Model Context Protocol](https://modelcontextprotocol.io)
server that exposes Lean search as a set of tools. Any MCP-compatible client
(Claude, Cursor, Zed, Continue, etc.) can launch it and let its model search
Mathlib and other Lean packages during a conversation.

This page covers:

- [Running the server](#running-the-server)
- [Connecting from MCP clients](#connecting-from-mcp-clients)
- [The tools](#the-tools) and their schemas
- [Recommended agent workflow](#recommended-agent-workflow)

## Hosted plugin (Claude Code and Codex)

The recommended setup is the repository's `lean-explore` plugin. It points at
`https://www.leanexplore.com/mcp`; no local executable, account, API key,
browser authorization, or model data is required.

The hosted endpoint allows 30 POST requests per client IP in any 60-second
window. MCP initialization and tool-discovery requests count toward that
total, and clients behind the same NAT or proxy share the limit. When the
limit is reached, the server returns HTTP 429 with a `Retry-After` header.

Claude Code:

```text
/plugin marketplace add justincasher/lean-explore
/plugin install lean-explore@lean-explore
/reload-plugins
```

Codex:

```bash
codex plugin marketplace add https://github.com/justincasher/lean-explore
codex plugin add lean-explore@lean-explore
```

The stdio server described below remains available for existing configurations
and for the fully local backend.

## Running the server

The server speaks MCP over stdio; your client launches it as a subprocess.
You rarely invoke it directly except for debugging.

### Remote API backend (default)

```bash
lean-explore mcp serve --backend api
```

No account or API key is required. The old option remains accepted as a no-op:

```bash
lean-explore mcp serve --backend api --api-key sk-...
```

### Local backend

```bash
lean-explore mcp serve --backend local
```

Requires `pip install lean-explore[local]` and a prior
`lean-explore data fetch`. The first run also downloads the embedding and
reranker models from Hugging Face.

If required data files are missing, the server exits immediately with a
message pointing at `~/.lean_explore/cache/<version>/`.

## Connecting from MCP clients

### Claude Desktop / Claude Code

Add an entry to your MCP settings file (location depends on client; Claude
Desktop uses `~/Library/Application Support/Claude/claude_desktop_config.json`
on macOS):

```json
{
  "mcpServers": {
    "lean-explore": {
      "command": "lean-explore",
      "args": ["mcp", "serve", "--backend", "api"]
    }
  }
}
```

For the local backend, swap `"api"` for `"local"` and drop the `env` block:

```json
{
  "mcpServers": {
    "lean-explore": {
      "command": "lean-explore",
      "args": ["mcp", "serve", "--backend", "local"]
    }
  }
}
```

### Cursor, Zed, Continue, and others

Any client that accepts a command + args will work. Point it at the
`lean-explore` executable with the same arguments shown above.

### Troubleshooting

- **"Essential data files for the local backend are missing"**: run
  `lean-explore data fetch` first.
- **Tools do not appear in the client**: check the client's MCP logs. The
  server logs to stderr; increasing verbosity with
  `python -m lean_explore.mcp.server --backend local --log-level DEBUG`
  helps diagnose startup issues.

## The tools

The server registers nine tools:

- `search` finds declarations.
- `search_packages`, `list_files`, and `get_file_contents` browse the index.
- Five per-field getters return the details of declarations by id.

`search` and `get_file_contents` return ids with one-line descriptions. Passing
only the ids that matter to the getters keeps token usage low.

All tools are annotated as read-only, non-destructive, and idempotent. They
operate only on LeanExplore's indexed corpus and cannot modify Lean packages or
external systems.

### `search`: find declarations

Returns only `id`, `name`, `module`, and a short description per hit. Use this
first, then fetch details for the handful of entries you care about.

**Parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `query` | string | *required* | Declaration name or natural-language text. |
| `limit` | int | `10` | Maximum results to return. |
| `packages` | list of strings | `null` | Filter by the names `search_packages` gives, or by library (e.g., `["Lean core", "Mathlib"]` or `["Std"]`). |
| `include_weak_matches` | bool | `false` | Also return the results that would be left out as unlikely to fit. |

**Returns**

```json
{
  "query": "prime number divisibility",
  "results": [
    {"id": 12345, "name": "Nat.Prime.dvd_mul", "module": "Mathlib.Data.Nat.Prime.Basic", "description": "Divisibility of a product by a prime"}
  ],
  "count": 1
}
```

**Weak matches.** When the search style has a decision model
([`tree+jev`](./search-styles.md), as on the hosted server), each of the first
results has a score from 0 to 1 for whether it is what the query is looking
for. Results below 0.12 are left out, except that the first three are always
shown, and `omitted_weak_matches` says how many were left out. When the best
score is below 0.4, `note` says that there is no confident match. If the model
fails or times out, or the style has none, every result is returned. Set
`LEAN_EXPLORE_MCP_MIN_RELEVANCE` on the server to change the cutoff; `0` keeps
everything. Scores do not travel through the REST API, so a server started
with `--backend api` returns every result.

The search style is the server's choice: set `LEAN_EXPLORE_RANKING` to change it.

### `search_packages`: what the index holds

| Name | Type | Default | Description |
|---|---|---|---|
| `query` | string | `null` | Words of a name or topic (e.g., `cryptography`). Left out, every package is listed. |
| `limit` | int | `20` | Maximum packages to return. |

```json
{
  "packages": [
    {
      "name": "Lean core",
      "summary": "The language and its standard library",
      "libraries": ["Init", "Std", "Lean"],
      "repository": "leanprover/lean4",
      "files": 2318,
      "declarations": 81195
    }
  ],
  "total": 1
}
```

What is known about each package is in `lean_explore.library.catalog`. A
library that has no entry there is listed as a package of its own.

### `list_files`: one level of a package or folder

| Name | Type | Default | Description |
|---|---|---|---|
| `path` | string | *required* | A package (`Lean core`) or a folder, as `Mathlib/Topology` or `Mathlib.Topology`. |
| `limit` | int | `200` | Maximum folders and files to list, up to 500. |
| `offset` | int | `0` | Entries to skip; use `next_offset` of the last answer. |

```json
{
  "path": "Mathlib/Topology",
  "folders": [{"name": "Order", "files": 48}],
  "files": [{"name": "Basic", "declarations": 45}],
  "total": 101,
  "next_offset": 2
}
```

The path of an entry is `path`, a slash, and its name. A package whose files
are in several libraries lists those first, with the name of the package as
`path`: `Lean core`, then `Lean core/Init`. When a
package has the name of one of its libraries, as VCVio does, that library is
listed and `note` names the others. A path that does not exist is an error
that suggests the closest ones.

### `get_file_contents`: the declarations of a file

| Name | Type | Default | Description |
|---|---|---|---|
| `path` | string | *required* | A file, as `Mathlib/Topology/Basic` or `Mathlib.Topology.Basic`. |
| `limit` | int | `100` | Maximum declarations to list, up to 500. |
| `offset` | int | `0` | Declarations to skip; use `next_offset` of the last answer. |

Returns `path`, `module`, `total`, `next_offset` if there are more, and
`results` in the order of the file. Each has an `id`, `name`, `kind`
(`theorem`, `def`, `instance`, and so on), and `description`; the `module`
beside them is that of them all. The index holds only declarations, so imports
and comments between them are not shown.

### Per-field getters

All five take `declaration_ids`, a list of 1 to 20 ids from `search` or
`get_file_contents`. They return `results`, in the order asked for, and
`not_found` with the ids that do not exist, if any.

| Tool | Each result |
|---|---|
| `get_source_code` | `{id, name, source_text}`: the Lean source. |
| `get_source_link` | `{id, name, source_link}`: GitHub URL to the source. |
| `get_docstring` | `{id, name, docstring}`: the doc comment (may be null). |
| `get_description` | `{id, name, informalization}`: AI-generated natural-language description. |
| `get_dependencies` | `{id, name, dependencies}`: names of the declarations this depends on. |

## Recommended agent workflow

The server's built-in instructions ask models to follow this pattern:

1. **Find candidates** with `search`, or by browsing with `search_packages`,
   `list_files`, and `get_file_contents`.
2. **Fetch only what you need** with the per-field getters, several ids at once.

This keeps context short while still giving the model access to full source
code and dependency chains when it matters.

## Query styles

Both styles work through the same endpoints; the hybrid retriever decides
internally which signal applies:

- **By name**: `List.map`, `Nat.Prime`, `CategoryTheory.Functor.map`.
- **By meaning**: `"continuous function on a compact set"`, `"sum of a
  geometric series"`, `"a group homomorphism preserving multiplication"`.

You do not need to specify which mode you want.

## See also

- [CLI Reference](./cli.md) for `lean-explore mcp serve` options.
- [Local Search Backend](./local-backend.md) for how hybrid retrieval works
  under the hood.
- [Configuration](./configuration.md) for environment variables and cache
  paths.
