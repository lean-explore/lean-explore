# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Informalization can send its requests through the OpenRouter API, the Codex
  command-line tool or the Claude Code command-line tool
  (`--informalize-provider`, `--informalize-reasoning-effort`).
- A `codex-server` provider that sends every request to one long-running
  `codex app-server` process, which uses far less memory than a process per
  request when many run at once.
- Source extraction records each declaration's statement together with the
  section variables and included hypotheses it uses, and informalization shows
  that to the model in place of the declaration's own source.
- `--informalize-group-size`: several declarations of a module are asked for in
  one request.
- `--statement-export PACKAGE=FILE` reads a source package's statements from a build of it, exported by `lean/ExportStatements.lean`. Each statement is then the signature Lean prints, with every argument and assumption, and anonymous instances and attribute-generated constants are stored under their Lean names. Modules that the build does not match keep the reconstructed statements. The `route` column of `statement_contexts` records which one each declaration got (`environment`, `source`, or `fallback` for a reconstructed statement in a package with an export), and the parse step logs the number of fallback rows and modules.
- `python -m lean_explore.extract.environment.scopes` writes the namespace and `open` commands of each declaration of a package, and `lean/ExportStatements.lean --scopes FILE` uses them to print scoped notation, such as `≫` or `π`, as the source writes it.
- When two different terms in a signature print alike, such as the sides of `a * b = a * b` with a different multiplication on each side, the statement exporter prints the signature again with the least detail that tells them apart. The export records the plain signature, the kind of ambiguity, its cause and the detail added (`signature_plain`, `ambiguity`, `ambiguity_causes`, `disambiguation`).
- A constant that an attribute or a `deriving` clause generates, and that the source does not write, is shown with the declaration it is generated from: that declaration's source text and link, its definition among the terms used, and a note naming it.

### Changed
- Descriptions are written for a reader who does not know Lean: type class
  and function names are replaced by ordinary mathematical words and
  notation. The prompt version is raised, so the next extraction describes
  every declaration again.
- Informalization prompts quote the Lean definitions of the terms a statement
  uses instead of the generated descriptions of its dependencies, so
  declarations no longer have to be described in dependency order.
- `--informalize-model` defaults to the provider's default model.
- Each description is stored with a fingerprint of what the model was shown
  (statement, section scope and quoted definitions), and an earlier
  description is reused only when that fingerprint is unchanged. Descriptions
  made before this change have no fingerprint and are regenerated once.
- A failed request no longer ends the run. A rejected credential or model
  does, and so does a provider that answers none of the first requests.
- The cache scan of earlier extraction databases no longer loads embeddings.
- Statement contexts are written by the Rust parser
  (`lean_source_parser.statement_contexts`, `lean-source --statements`)
  instead of Python code. The stored contexts are unchanged; on Mathlib the
  step takes 3 s instead of 32 s.
- The statement exporter writes each name once, from the module Lean assigns it to, and lists the other modules in `also_in`; the header's `duplicates_dropped` counts the lines left out. Reconciliation keeps one row per name, and a module that declares another module's constant again still matches the export.
- A module whose build does not match its source is reported in a `STALE BUILD` warning that names the module to rebuild.

## [1.3.0] - 2026-08-02

### Added
- Public hosted MCP plugin configuration for Claude Code and Codex.
- Read-only safety annotations on every MCP tool for plugin-directory review.

### Changed
- The remote API, CLI, and hosted MCP server no longer require an account or API key.
- MCP agents are directed to use `search_summary` followed by per-field retrieval tools.

### Deprecated
- API-key arguments remain accepted but are ignored for backwards compatibility.
- The full-result MCP `search` tool remains available for backwards compatibility;
  new integrations should use `search_summary`.

## [1.2.1] - 2026-02-04

### Added
- `[local]` optional dependency group (`pip install lean-explore[local]`) for running the
  local search backend, which requires `torch` and `sentence-transformers`.
- Installation section in README documenting the different install options.

## [1.2.0] - 2026-02-02

### Added
- Per-field MCP tools (`get_source_code`, `get_source_link`, `get_docstring`,
  `get_description`, `get_module`, `get_dependencies`) replacing the monolithic `get_by_id` tool.
- Improved MCP tool docstrings with recommended workflow guidance.
- Retry logic for `lake update` to handle transient network failures.
- Lean package workspaces tracked in version control.

### Removed
- `get_by_id` MCP tool (replaced by per-field tools).

## [1.1.1] - 2026-01-29

### Changed
- Renamed `search_verbose` to `search_summary` and restored `search` to return
  full results for backwards compatibility with existing consumers.

## [1.1.0] - 2026-01-29

### Added
- `search_summary` MCP tool that returns concise results (id, name, short description),
  reducing token usage by ~87% compared to the full-payload search.
- `SearchResultSummary` and `SearchSummaryResponse` models for slim search results.
- `extract_bold_description` utility for extracting informalization headers.

## [1.0.2] - 2026-01-29

### Fixed
- Changed `SearchEngine` default for `use_local_data` from `True` to `False` so that
  `Service()` works out of the box after running `lean-explore data fetch`.

## [1.0.1] - 2026-01-28

### Fixed
- Fixed data fetch to use `latest.txt` for version discovery instead of hardcoded file names.

## [1.0.0] - 2025-01-27

Complete architectural rewrite with a new extraction pipeline that enables
nightly data updates and dynamic package indexing.

### Added
- **Extraction pipeline**: Automated pipeline for processing doc-gen4 output, enabling nightly data refreshes
- **Cross-encoder reranking**: Uses sentence transformers for improved search result quality

### Changed
- **Expanded package support**: Now indexes 9 packages (Batteries, CSLib, FLT, FormalConjectures, Init, Lean, Mathlib, PhysLean, Std)
- New data model: `Declaration` replaces `StatementGroup`
- New field names: `name`, `module`, `source_text`, `source_link`, `informalization`
- Simplified API: `SearchEngine`, `Service`, `SearchResult`, `SearchResponse`
- Remote API endpoints: `/declarations/{id}` replaces `/statement_groups/{id}`

## [0.3.0] - 2025-06-09

### Added
- Implemented batch processing for `search`, `get_by_id`, and `get_dependencies` methods across the stack, allowing them to accept lists of requests for greater efficiency.
- The **API Client** (`lean_explore.api.client`) now sends batch requests concurrently using `asyncio.gather` to reduce network latency.
- The **Local Service** (`lean_explore.local.service`) was updated to process lists of requests serially against the local database and FAISS index.
- The **MCP Tools** (`lean_explore.mcp.tools`) now expose this batch functionality and provide list-based responses.
- The **AI Agent** instructions (`lean_explore.cli.agent`) were updated to explicitly guide the model to use batch calls for more efficient tool use.

## [0.2.2] - 2025-06-06

### Changed
- Updated minimum Python requirement to `>=3.10`.
