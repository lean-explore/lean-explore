# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- One engine of a SQLite file can be searched from several threads and event
  loops at once. The embedding and reranker models are used by one thread at a
  time and loaded once, and declarations are read outside asyncio's connection
  pool, which belongs to one event loop.
- Embedding views and decision models no longer lose the statement of a
  declaration whose attribute, doc comment or default value holds a `:=`, such
  as `@[to_additive (attr := simp)]`. The next build embeds the whole view again.
- Statement contexts no longer lose an instance such as `[∀ i, Group (G i)]`
  when the file also has a variable named `i`. The next build describes the
  affected declarations again.

### Changed
- `ApiClient` waits 30 seconds for an answer by default instead of 10: a busy
  server lets searches wait for their turn.
- Concurrent searches with the tree styles are much faster: waiting queries are
  embedded in one batch, the exact search over the embeddings is shortlisted on a
  GPU that has room for them (`LEAN_EXPLORE_GPU_SEARCH`), the BM25 searches run while the query is embedded
  (`LEAN_EXPLORE_LEXICAL_WORKERS`), and features are computed without Python
  loops over the candidates. See "Many searches at once" in
  `docs/search-styles.md`.
- The MCP `search_summary` tool is now called `search`. Its `packages`
  argument also accepts the names of packages, e.g. "Lean core", and it no
  longer returns `processing_time_ms`.
- Results of the MCP `search` tool include the `module` of each declaration,
  and the `get_module` tool is gone.
- The per-field MCP tools take `declaration_ids`, a list of up to 20 ids, in
  place of `declaration_id`, and return `results` and `not_found`.
  `get_dependencies` returns a list of names instead of a JSON string.
- The MCP server is named `LeanExplore` and reports this package's version. Its
  tool descriptions say what each tool returns, without naming other tools.

### Removed
- The deprecated MCP `search` tool that returned every field of every result.
  The tool that now has this name returns ids, names, and short descriptions.
- The `rerank_top` and `ranking` parameters of the MCP search tool.
  The server's default search style is used. The Python and REST interfaces
  keep both.

### Added
- The scheduled build can rewrite long descriptions into a statement with lists
  of notation and hypotheses (`informalize.rewrite_long`), and `python -m
  lean_explore.extract.daily rewrite` does so for descriptions of earlier runs.
- The daily build counts the lines of the packages' Lean files and the kinds of
  declarations of each version into `index_size.json`, for the website's Index page.
- `python -m lean_explore.train` trains and scores the tree ranker on judged
  queries, with the search engine's own retrieval and features (see
  `docs/training.md`).
- The plugin has a skill, `search-lean`, an icon, and manifests for Cursor,
  Antigravity, and apps that follow the Agent Plugins standard, beside those
  for Claude Code and Codex. The repository is also a Gemini CLI extension, and
  `server.json` describes the hosted server for the MCP registry.
- MCP tools to browse the index: `search_packages` finds packages by name or
  topic, `list_files` lists one level of a package or folder, and
  `get_file_contents` lists the declarations of a file in order. `Service` and
  `ApiClient` have the same methods, and `get_by_ids`. The new
  `lean_explore.library` package holds the catalog of packages and reads the
  search database without the search indices.
- `LEAN_EXPLORE_OPENROUTER_MAX_COST` stops describing once the requests of a
  run have cost that many dollars, `LEAN_EXPLORE_OPENROUTER_HOSTS` names the
  hosts that may answer, and `OPENROUTER_TIMEOUT` sets how long one attempt
  may take.
- The MCP search tool leaves out results the decision model of `tree+jev`
  scores below 0.12 (`LEAN_EXPLORE_MCP_MIN_RELEVANCE`), always keeping the
  first three, says how many it left out, and says when there is no confident
  match. `include_weak_matches` returns them all. `SearchResult.relevance`
  holds the score; it is not serialized.
- Registry files: `python -m lean_explore.extract --registry FILE`
  (repeatable, or `LEAN_EXPLORE_REGISTRY`) reads the packages to extract from
  JSON files in place of the built-in list, merging a curated file with one a
  discovery tool writes. `registry/packages.json` reproduces the built-in
  list and `registry/packages.schema.json` describes the format. A registry
  package is read from its sources and never built. The first file is read
  strictly; in a later file a malformed entry is skipped and logged, its
  repositories must be on an allowed host (`--registry-allowed-hosts`,
  `github.com` by default), and its entries cannot take the name or a module
  prefix of a curated or built-in package. See `docs/extraction-pipeline.md`.
- A package configuration can pin the branch, tag or commit to extract
  (`git_ref`, for packages read from their sources), name the files to index
  with path globs (`include`) and cap the declarations taken from it
  (`max_declarations`).
- A package of a registry file after the first is parsed in a process of its
  own with a time limit and a memory limit (`--parse-timeout`,
  `--parse-max-megabytes`), and is left out with its reason when it fails or
  passes one. At most `max_declarations` of its entry, or
  `--parse-max-declarations`, are taken from it, the same ones each time, and
  declarations of extreme length are left out.
- `extract --update` records which package each declaration was read from,
  in a new `declaration_packages` table that an existing database gets on
  its first run. Packages without module prefixes, or with modules of the
  same name, keep their own rows. A name that two packages declare goes to
  the curated one. Rows stored before the table existed are
  told apart by module prefix, as before.
- `extract --update --prune-removed` deletes the declarations and clones of
  packages that have been absent from the registry for `--prune-after-days`,
  unless that is more than `--prune-max-fraction` of the index or a registry
  file is missing, malformed or no longer named.
  A clone with modified or untracked files is never deleted. Without the
  flag they are kept, as before, and the log says how many there are.
- Packages are fetched a few at a time (`--fetch-parallel`), each git command
  has a time limit (`--fetch-timeout`), and `lean/.fetch-report.json` says
  which packages failed and why.
- Extraction logs, per package, how many of its declarations another
  package already has.
- Scheduled index update: `python -m lean_explore.extract.daily build`
  fetches every package, updates one extraction in place, describes what
  lacks a description, and writes and sends a version with a manifest.
  Limits on the declarations sent per run and per window of days are checked
  before the first request and before any description is cleared; a
  declaration the model fails on is asked for a bounded number of times, and
  an outage of the provider counts for none: a declaration that fails
  while most requests do is asked for again beside a test question; and a version in which too many
  declarations lack a description is held back.
  `publish` verifies a received version against its manifest and the live
  version, reuses the live version's embeddings when they were made with the
  same model, builds the indices and loads them as the backend does,
  switches a `current` link, and requires the backend's health URL to report
  the new version several times in a row. Otherwise it goes back, and says
  what the backend serves. A version is deleted only once the backend is
  known to serve another one. A journal lets the next run finish or undo
  whatever was interrupted, and a version that keeps failing is marked and
  reported once. A backend that is down, a full disk and a live version that
  has become old (`max_live_age_days`) are reported when they begin and then
  once a day. `adopt` takes an existing index in as the first version;
  `rollback` and `status` are for operators. systemd units and example
  settings are in `deploy/daily-index/`.
- `informalize_declarations` takes `exclude`, the names of declarations to
  leave without a description, and `on_request`, called with the names in
  each request and whether it was answered; `update_declarations` takes
  `before_commit`, a check of its session and summary run inside its
  transaction.
- `LEAN_EXPLORE_DATA_DIR` may be a symbolic link; it is resolved once at
  import, so a running process stays on the version it started with.
- Search styles: `fusion`, `reranker` (the default, unchanged), `tree`,
  `tree+reranker` and `tree+jev`, chosen per search with a `ranking` argument
  on `SearchEngine.search`, `Service.search`, the API client and the CLI (`--ranking`), or by default with `LEAN_EXPLORE_RANKING`.
  A requested style that cannot run is an error; a default that cannot run
  falls back with a warning. See `docs/search-styles.md`.
- The tree styles rank every candidate of three retrieval channels (name BM25,
  exact embedding search, and BM25 over names, docstrings and source) with a
  LightGBM model; the `tree` extra installs LightGBM.
- `tree+jev` lets the Jev decision model, reached through OpenRouter with zero
  data retention, reorder the first 20 results, keeping the tree order on any
  failure, after a two-second timeout, or while its circuit breaker is open.
- The extraction pipeline builds a text index beside the FAISS and BM25
  indices.
- An optional additional embedding view (another text of each declaration,
  from the same or another embedding model) that a tree model can read as four
  more features and as a fourth retrieval channel; built by the index step
  when `LEAN_EXPLORE_EMBEDDING_VIEW_MODEL` is set and read from
  `LEAN_EXPLORE_EMBEDDING_VIEW`. Tree models trained without it never load one.
- Tree model metadata (`<model>.meta.json`): the embedding view a model was
  trained with, checked against the view, the text index and the query
  embeddings when the tree's files load, and the package vocabulary of the
  `package` feature, so newly registered packages do not shift its codes.
- `SearchEngine.retrieve()` and `SearchEngine.decide()` split a search before
  its decision model, so a server can make that network call outside its
  search lock; `decide` finishes the search `retrieve` started without
  resolving the style or the model again.
- `EmbeddingClient(half_precision=True)` loads the model in float16 on a GPU.
- The text index and the embedding view are published in generations: a
  rebuild never rewrites files a running engine is reading.
- Search traces record the style and the time spent in each stage.
- `SearchEngine.close()` and `Service.close()` (both also async context
  managers) stop the engine's worker threads and close its connections; the
  MCP server closes its local engine on exit.
- `extract --update` removes the text index when a declaration's source,
  docstring, module or dependencies changed, even if the other indices are
  still valid.
- Nine more packages are extracted: Aesop, Qq and Plausible; Iris; Foundation;
  QECLean; and CompPoly, VCVio and ArkLib.
- Informalization can send its requests through the OpenRouter API, the Codex
  command-line tool or the Claude Code command-line tool
  (`--informalize-provider`, `--informalize-reasoning-effort`).
- A `codex-server` provider that sends every request to one long-running
  `codex app-server` process, which uses far less memory than a process per
  request when many run at once.
- Source extraction records each declaration's statement together with the
  section variables and included hypotheses it uses, and informalization shows
  that to the model in place of the declaration's own source.
- `OPENROUTER_BASE_URL` points the `openrouter` provider at another service
  with an OpenAI-compatible API.
- A service that answers that it is overloaded is asked again up to eight
  times, with longer and staggered waits.
- Tau Ceti and the Lean community's Riemann hypothesis formalization are
  extracted, and Physlib is fetched from its new repository.
- `--informalize-group-size`: several declarations of a module are asked for in
  one request.
- `--update` brings the latest extraction up to date in place from the fetched
  sources. Declarations keep their ids and new ones get ids that were never
  used; descriptions whose statement, quoted definitions or references
  changed are cleared; search indices that no longer match are removed; and
  nothing is parsed when no package has a new commit. The names of the
  definitions quoted for a description are stored with its fingerprint.
- `--informalize-packages` describes only the named packages, sending the
  first request for each group of declarations in that order.
- An extraction directory is locked while a run uses it, so an update or an
  index build cannot run beside another run, and the package sources are
  locked while a run fetches or parses them. Only one run at a time
  generates an extraction's embeddings.
- The API client no longer lets the SDK repeat a request on top of its own
  attempts, waits as long as a `Retry-After` header asks (up to two minutes),
  and cuts an attempt off after five minutes however the answer is arriving.
- An earlier description is reused only for a statement that refers to the
  same declarations, and an existing clone is fetched from the package's
  configured address.

### Changed
- Descriptions are asked to be brief: standard notions are named and not
  defined, nothing is said twice, and every hypothesis is kept. Existing
  descriptions are not redone for it.
- An update keeps a description while the code of its statement is the same.
  Edits to comments, doc comments, attributes, spacing, `open` lines or a definition the
  description quoted no longer clear it.
- Extraction with registry files goes on when a package cannot be fetched and
  has a checkout from an earlier run. Without them any failed fetch still
  fails the run, once the other packages have been fetched.
- The newest tag of a package read from its sources is found with
  `git ls-remote`, not the GitHub API, so it needs no API allowance.
- A source clone keeps one commit, recovers from an interrupted git command,
  and is not deleted while git recognises it as a repository: one that has
  to be replaced is kept as `source.replaced`. Interrupting a run stops the
  git commands it started.
- Git runs no hook and downloads no Git LFS object for the clones of the
  extraction, and accepts clones that belong to another user.
- `--informalize-packages` selects by the recorded package, so packages
  without module prefixes can be named.
- **Behaviour change:** package filters given the old names PhysLean and
  HepLean now also match Physlib, and `lean4` matches Init, Std and Lean, in
  every search style including the default; the name given still matches
  itself. Such filters returned nothing before. Pass `package_aliases=False`
  to `SearchEngine`, or set `LEAN_EXPLORE_PACKAGE_ALIASES=0`, for literal
  filtering.
- An `EmbeddingClient` whose model defines prompts but none named `query`
  encodes queries without a prompt instead of raising.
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
- The embeddings step reads only each declaration's id and informalization,
  writes each request's embeddings in one statement as the float32 bytes the
  model produced, and embeds the next request while the last is written.
  `--embedding-devices` shares the work between several devices (a list, or
  `all` for every visible CUDA device); by default one device is used, as
  before. A reply with the wrong number or size of embeddings stops the
  run, and a cached embedding that is not float32 data is generated again
  instead of copied. When embeddings would be of mixed sizes, as with a
  cache from another model or a run that failed partway, those not of the
  model's size are generated again, so that the index can be built; with
  `--embedding-limit`, a run that would have to regenerate more than the
  limit stops before writing anything. `--embedding-batch-size` must be at
  least 1. `RemoteEmbeddingClient` no longer blocks the event loop while it
  waits for the server.
- `python -m lean_explore.extract.discovery` finds Lean 4 repositories on GitHub, filters them, classifies the rest with a language model and writes the selected ones as a package registry for the index build. Repositories are treated as untrusted: git runs with an isolated configuration and size and time limits, the parser runs in a child process, and repository text is validated and fenced in prompts. Failures are retried with backoff and never cached as results, outages and local errors are not held against repositories, and classification stops after a few invalid answers in a row. A verdict applies only to the commit it judged. The registry carries a declaration cap per package, grows by a bounded amount per report, keeps the entry of a published package until a new commit has been judged, and is not replaced by a degraded run.

### Fixed
- The model that describes a declaration is told of assumptions in scope that
  the statement relies on without naming, such as `[SupHomClass F α β]` for
  `f : F`, and what `local notation` stands for. Both were left out, and the
  model had to guess. Existing descriptions are not redone for it.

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
