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
- Structured statement contexts (`statement_contexts(..., structured=True)`, `lean-source --statements`) report a `confidence`, `"exact"` when Lean's rule decides every section variable on the text and `"approximated"` otherwise, and the `heuristics` the approximation relies on. The stored contexts record it in a new `confidence` column.
- Source extraction derives the names of anonymous instances and of the lemmas of `simps` attributes that list no projections (`--derive-names`, on by default). Every stored name records its confidence, `exact`, `approximate` or `low`, in the new `statement_contexts.name_confidence` column, and `--min-name-confidence` sets the least trusted level that is stored, `exact` by default. Databases made earlier get the new `statement_contexts` columns on the next extraction.
- `lean-source --derive-names` derives the names of anonymous instances, of their `to_additive` and `to_dual` translations, and of the lemmas of `simps` attributes that list no projections, from types elaborated from source. Names that depend on what only Lean's elaborator knows are marked approximate, flagged `low_confidence` when the guess is often wrong, or left out. On Mathlib, recall over the constants an index needs rises from 88.75% to 97.19% at 98.36% precision, or 95.25% at 99.61% without the names of low confidence, and every derived name not marked approximate is a constant of the environment.
- `lean-source` names more generated constants without `--derive-names`: the instances that `deriving` clauses and `deriving instance` commands ask for and the functions their handlers define, syntax declarations without `(name := …)`, library notes, the attributes of `register_simp_attr`, the results of `to_app`, `alias_in` and unnamed `to_fun`, and the attributes written in `(attr := …)`. On Mathlib, recall rises from 88.75% to 89.88% at 99.89% precision.
- `validation/coverage.py` and `validation/DumpFacts.lean` measure that recall and the precision of derived names.
- With derived names (`lean-source --statements --derive-names`, `derive_names=True` in `parse_files` and `statement_contexts`), an anonymous instance gets a statement context under its derived name, and its translations and the lemmas of `simps` attributes that list no projections get the statement they come from. On Mathlib that adds 27,163 contexts. Each `--statements` record carries the name's `approximate` and `low_confidence` flags.
- `lean_source_parser.scopes` returns the namespace, `open` commands, section variables, `include` and `omit` in force at each declaration of a file.
- `--statement-export PACKAGE=FILE` reads a source package's statements from a build of it, exported by `lean/ExportStatements.lean`. Each statement is then the signature Lean prints, with every argument and assumption, and anonymous instances and attribute-generated constants are stored under their Lean names, with or without `--derive-names`. These rows have `exact` statement and name confidence. Modules that the build does not match keep the reconstructed statements, and a `STALE BUILD` warning names each of them as a module to rebuild. The new `route` column of `statement_contexts` records which statement each declaration got (`environment`, `source`, or `fallback` for a reconstructed statement in a package with an export), and the parse step logs the number of fallback rows and modules. A name the export has is not taken by a parser row of another package, such as a declaration that core keeps private in a `module` file.
- The statement exporter writes each name once, from the module Lean assigns it to, and lists the other modules in `also_in`; the header's `duplicates_dropped` counts the lines left out. Reconciliation keeps one row per name, and a module that declares another module's constant again still matches the export.
- `python -m lean_explore.extract.environment.scopes` writes the namespace and `open` commands of each declaration of a package, and `lean/ExportStatements.lean --scopes FILE` uses them to print scoped notation, such as `≫` or `π`, as the source writes it.
- When two different terms in a signature print alike, such as the sides of `a * b = a * b` with a different multiplication on each side, the statement exporter prints the signature again with the least detail that tells them apart. The export records the plain signature, the kind of ambiguity, its cause and the detail added (`signature_plain`, `ambiguity`, `ambiguity_causes`, `disambiguation`). When no level tells some pair apart, `disambiguation` is `unresolved` and the stored statement has `ambiguous` as its `confidence`.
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
- Statement contexts are written by the Rust parser (`lean_source_parser.statement_contexts`, `lean-source --statements`) instead of Python code. On Mathlib the step takes 3 s instead of 31 s.
- Statement contexts follow Lean's rules for section variables more closely: comments, universe names, bound names, field labels and the letters of notation tokens are not mentions; own binders and later `variable` commands hide earlier variables; `include` and `omit` apply to theorems only; a notation the file declares stands for its expansion where it is in force; constructors are shown under their type's header. Instances whose class has `outParam`s and variables whose type is a class are approximated from the classes of the project and its dependencies. Measured on Mathlib at aae61ae against the variables Lean records, 233,499 of the 237,932 stored declarations that the source writes and names (98.1%) get exactly Lean's variables.
- `parse_files` and `lean-source` read the same files again against the rest of the project, by one rule (`Parsed::needs_project`); each had missed some files the other read again.
- The instances of a `deriving instance` command for a type the file declares are shown with that type's statement.
- `lean-source` marks the instances of a `deriving instance` command approximate when the file does not declare the type, since Lean adds the project's suffix when the class and the type both come from other projects.
- `lean-source` no longer marks `reassoc` and `elementwise` names approximate, and it looks up the target of an `attribute` command among the declarations of the file before taking it in the current namespace.

### Fixed
- The source parser no longer ends a notation command before its `=>` when the pattern goes on at the start of a line.
- `lean-source --derive-names` no longer marks wrong names exact. A derived instance whose class may add to its name, through another explicit argument or an implicit type argument, is approximate, as `instCoeFunDirectSumForall` shows; a `simps` lemma whose value is a local applied to arguments, which Lean may coerce to a constructor, is approximate; and anonymous instance names follow Lean in more cases, such as numerals whose `OfNat` instance stays unsolved and binders of a class type in any brackets.
- Statement contexts state what fields, constructors and aliases say, where they showed a bare name or the `alias` command. A field is shown under the header of its structure or class and a constructor under that of its type, each with a note on the arguments Lean gives it. An alias may stand for a declaration of a dependency or for a field that a structure inherits; one whose target is not found keeps its `alias` command and is marked `unresolved-alias`. On Mathlib, the statements whose arguments differ from Lean's fall from 99.99% to 1.93% of fields, from 10.79% to 2.63% of stored constructors and from 6.24% to 3.24% of aliases.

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
