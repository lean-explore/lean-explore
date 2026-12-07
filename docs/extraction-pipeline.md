# Extraction Pipeline

The extraction pipeline is how LeanExplore *builds* the dataset that the
search engine queries. For everyday use you do not run it; `lean-explore
data fetch` downloads a prebuilt version. This page is for contributors who
want to regenerate the data (e.g., against a newer Mathlib) or run a custom
build locally.

The pipeline lives in `lean_explore.extract` and is invoked as a Python
module:

```bash
python -m lean_explore.extract [OPTIONS]
```

## What the pipeline does

Four stages, run in order:

1. **Fetch** (optional, `--run-doc-gen4`): clones each registered package
   at the ref its version strategy selects, into `lean/<package>/source/`.
   Nothing is built. For a package configured to be built, this stage
   instead runs Lake + doc-gen4 in its workspace, which is slow.
2. **Parse** (`--parse-docs`): reads each package's sources with the
   build-free parser (or its doc-gen4 output) and writes one row per
   declaration into a fresh SQLite database under a new `YYYYMMDD_HHMMSS`
   directory in `LEAN_EXPLORE_DATA_DIR`.
3. **Informalize** (`--informalize`): asks a language model for a
   natural-language description of each declaration. See
   [Informalization](#informalization) below for what the model is shown and
   which providers can be used.
4. **Embed** (`--embeddings`): runs each informalization through the
   sentence-transformer to produce vector embeddings.
5. **Index** (`--index`): builds the FAISS semantic index and the two BM25
   indices over the declaration names.

Running with no flags runs all stages. Passing any stage flag switches to
"only run the stages I asked for" mode, which is how you resume after a
failure, or iterate on a single step.

## Prerequisites

### Python install

```bash
pip install lean-explore[extract]
```

This adds PyTorch, `sentence-transformers`, and `networkx` on top of the
base dependencies.

### Lean toolchain

You only need this if you plan to run `--run-doc-gen4` or to export statements from a build. Install [`elan`](https://github.com/leanprover/elan) (the Lean version manager), which provides `lake`. The pipeline fetches the correct Lean toolchain per package from GitHub.

### Environment variables

| Variable | Required for | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | informalize stage with `--informalize-provider openrouter` (the default) | Requests go through [OpenRouter](https://openrouter.ai). The `codex` and `claude` providers use those tools' own sign-in. |
| `LEAN_EXPLORE_DATA_DIR` | optional | Where extractions are written. Default: `<repo-root>/data`. |
| `LEAN_EXPLORE_PACKAGES_ROOT` | optional | Root for per-package Lean workspaces. Default: `<repo-root>/lean`. |
| `LEAN_EXPLORE_EMBEDDING_BATCH_SIZE` | optional | Overrides the embedding batch size. |

See [Configuration](./configuration.md) for the full list.

## Informalization

### What the model is shown

A declaration's own source does not state everything it assumes: the section
variables it uses and the hypotheses that `include` adds are written elsewhere
in the file. A model shown only `theorem foo : a * b = b * a` has to guess what
`a` and `b` are, and guesses wrong often. Each request therefore holds:

- **The statement with its scope.** Source extraction records, for every declaration, the namespace, the opened namespaces, a `variable` line with exactly the section variables the declaration uses, and the declaration up to its proof. The Rust parser writes it (`lean_source_parser.statement_contexts`, documented in `src/lean_explore/parser/crates/lean-source/src/statement.rs`), called from `extract/source/statement_context.py`. An alias or a constant that an attribute generates (`to_additive`, `to_dual`, `reassoc`, `simps` and so on) gets the statement it comes from and a sentence saying how it differs. An anonymous instance named by `--derive-names` gets its own statement. Declarations extracted through doc-gen4 have no recorded scope and are shown their source up to the proof. With a statement export the statement is the one Lean prints instead (see [Exact statements from a build](#exact-statements-from-a-build)).
- **The Lean definitions of the terms it uses.** For each dependency, its
  own statement context when one was recorded and otherwise its stored source
  up to the proof. The names listed in
  `extract/informalize/common_dependencies.txt` (`Eq`, `HAdd.hAdd`, `Nat` and
  the like) and names that thousands of declarations use are left out, since
  a model already knows them.

Which section variables a declaration uses is decided on the text, following
Lean's rule: a variable is used when the statement mentions it, when a used
variable mentions it, when `include` names it, or when it is an instance all
of whose variables are used; `omit` removes it. Assumptions that Lean adds
only after resolving instances cannot be seen without building the package
and are left out.

Statement contexts are stored in the `statement_contexts` table of the extraction database, with three columns that qualify each statement:

- `route`: `source` or `fallback` for a statement the parser reconstructs, `environment` for one a build exported (see [Exact statements from a build](#exact-statements-from-a-build)).
- `confidence`: `exact` when Lean's rule decides every section variable on the text, `approximated` when a heuristic decides some.
- `name_confidence`: `exact`, `approximate` or `low` (see [Packages without a build](#packages-without-a-build)).

An exported statement has `exact` for both confidences, since its name is the constant's and its signature binds exactly the arguments Lean elaborated. The exception is a signature in which two parts still print alike: its `confidence` is then `ambiguous` (see [Statements that print alike](#statements-that-print-alike)). Search does not read the table.

### Requests

Declarations of one module are asked for together, `--informalize-group-size`
per request in file order, so that the instructions and the term definitions
are sent once. Each declaration lists which of the quoted definitions are its
own. The model answers with a JSON object from declaration name to
description. A name that is missing from the answer is asked for again on its
own. A run in which the model describes nothing fails, since that means the
provider is not working.

The step fills in declarations that have no description. It never replaces a
description already in the database it is run on.

Each description is stored with a fingerprint of what the model was shown
for it: the statement, its note, and the definitions of its own terms
(`informalization_inputs` table). When a new extraction is informalized, a
description is copied from an earlier extraction database if the
declaration's name and that fingerprint are both unchanged. Editing a proof
keeps the description; changing the statement, a `variable` line it uses, or
a definition it quotes means it is generated again.

Descriptions made before fingerprints were recorded carry no record of their
inputs and are not copied, so the first new extraction after this change
describes every declaration again. Raising `PROMPT_VERSION` in
`extract/informalize/prompt.py` has the same effect for later extractions and
is the way to regenerate after changing the instructions.

A request that fails is logged and its declarations are left without a
description for the next run to pick up; that includes a single prompt the
provider refuses, as a guardrail does. A rejected credential, exhausted
credits, or a model or setting the provider does not have ends the run at
once, with any provider. A provider that answers none of the first few groups
ends it too, once the groups already in flight have finished. Descriptions
made before a run ends this way are still written.

### Providers

| `--informalize-provider` | Sends requests through | Needs | Default model |
|---|---|---|---|
| `openrouter` | The [OpenRouter](https://openrouter.ai) API | `OPENROUTER_API_KEY` | `google/gemini-3-flash-preview` |
| `codex` | The Codex command-line tool, one `codex exec` process per request | `codex` on `PATH`, signed in | `gpt-6.1-terra` |
| `codex-server` | The Codex command-line tool, one long-running `codex app-server` process for all requests | `codex` on `PATH`, signed in | `gpt-6.1-terra` |
| `claude` | The Claude Code command-line tool (`claude --print`) | `claude` on `PATH`, signed in | `claude-haiku-5-5` |

The command-line providers replace the tool's own instructions and switch its
tools off. They add their own context to every request, which is why grouping
matters most for them. The `codex` and `codex-server` providers ask for
reasoning effort `none` unless `--informalize-reasoning-effort` says
otherwise.

`codex` and `claude` start one process per request. `codex-server` starts one
process for the whole run and sends it every request, so it uses far less
memory when many requests run at once: with 30 in flight on a Mac, about
0.4 GB against 3 GB for `codex`, at the same speed. Prefer it for a large run
with a high `--informalize-max-concurrent`. Codex marks the app server
experimental, so `codex` remains the fallback if a Codex update changes it.
The server is given a Codex home of its own that holds only a link to your
sign-in, so the MCP servers and settings in your Codex configuration are not
loaded.

```bash
# OpenRouter, any hosted model
python -m lean_explore.extract --informalize \
  --informalize-model deepseek/deepseek-v4.1-flash-1017 \
  --informalize-reasoning-effort low

# OpenAI models through Codex
python -m lean_explore.extract --informalize \
  --informalize-provider codex --informalize-model gpt-6.1-terra \
  --informalize-group-size 16

# Claude models through Claude Code
python -m lean_explore.extract --informalize \
  --informalize-provider claude --informalize-model claude-haiku-5-5
```

## Usage

### Full rebuild from scratch

```bash
export OPENROUTER_API_KEY=sk-or-...
python -m lean_explore.extract --run-doc-gen4 --fresh
```

- `--run-doc-gen4` runs the Lake/doc-gen4 step for every registered package.
- `--fresh` clears cached Lake dependencies, forcing the latest compatible
  versions to be resolved. Use this for nightly-style updates.

Expect this to take a while (hours on a cold machine), dominated by the
Lake build.

### Re-run a single stage on the latest extraction

Each stage flag accepts `--<stage>/--no-<stage>`. After a fresh `parse-docs`
creates a new timestamped directory, subsequent stages target the most
recent extraction automatically.

```bash
# Just rebuild embeddings + indices against the latest extraction
python -m lean_explore.extract --no-parse-docs --no-informalize --embeddings --index

# Only rebuild the FAISS/BM25 indices
python -m lean_explore.extract --index
```

### Smoke-test on a small slice

```bash
python -m lean_explore.extract \
  --informalize-limit 50 \
  --embedding-limit 50
```

## Selected flags

Run `python -m lean_explore.extract --help` for the full list. The most
commonly used flags:

| Flag | Default | Purpose |
|---|---|---|
| `--run-doc-gen4` | off | Regenerate Lean documentation with Lake + doc-gen4. |
| `--fresh` | off | Clear Lake caches before building. |
| `--parse-docs / --no-parse-docs` | on* | Parse doc-gen4 output into the database. |
| `--informalize / --no-informalize` | on* | Generate natural-language descriptions. |
| `--embeddings / --no-embeddings` | on* | Generate embeddings. |
| `--index / --no-index` | on* | Build FAISS + BM25 indices. |
| `--derive-names / --no-derive-names` | on | Name anonymous instances and default `simps` lemmas of source packages. |
| `--min-name-confidence` | `exact` | Least trusted source names to store: `exact`, `approximate` or `low`. |
| `--statement-export PACKAGE=FILE` | none | Take a source package's statements from an export of its build ([Exact statements from a build](#exact-statements-from-a-build)). Repeatable. |
| `--informalize-provider` | `openrouter` | Where requests are sent: `openrouter`, `codex`, `codex-server` or `claude`. |
| `--informalize-model` | the provider's default | Model name for that provider. |
| `--informalize-reasoning-effort` | the provider's default (`none` for `codex`) | Reasoning effort to request, such as `none` or `low`. |
| `--informalize-group-size` | `8` | Declarations asked for in one request. |
| `--informalize-max-concurrent` | `10` | Parallel informalization requests. |
| `--informalize-limit` | none | Cap informalization count (for testing). |
| `--embedding-model` | `Qwen/Qwen3-Embedding-0.6B` | Sentence-transformer model. |
| `--embedding-batch-size` | `250` | Lower this if you hit OOM. |
| `--embedding-max-seq-length` | `512` | Lower this to reduce memory. |
| `--embedding-server-url` | none | Delegate embeddings to a separate process (e.g., `http://localhost:5001`) to keep GPU memory free elsewhere. |
| `--verbose` | off | Verbose logging. |

*When you pass any stage flag explicitly, stages you did not mention default
to `off`.

## Output layout

Every run writes to a new timestamped directory under
`LEAN_EXPLORE_DATA_DIR`:

```
<LEAN_EXPLORE_DATA_DIR>/
└── 20260127_103630/
    ├── lean_explore.db
    ├── informalization_faiss.index
    ├── informalization_faiss_ids_map.json
    ├── bm25_ids_map.json
    ├── bm25_name_raw/
    └── bm25_name_spaced/
```

This is the same layout that `lean-explore data fetch` populates into the
cache directory. To make the local backend use your extraction instead of a
downloaded toolchain, construct a `SearchEngine` with `use_local_data=True`:

```python
from lean_explore.search import SearchEngine, Service

engine = SearchEngine(use_local_data=True)
service = Service(engine=engine)
```

`SearchEngine` with `use_local_data=True` resolves the latest complete
extraction directory automatically.

## Packages extracted

The registry lives in `src/lean_explore/extract/packages/registry.py`:

- `lean`: `Init`, `Std` and `Lean`, from the `src` directory of the Lean
  repository, at its newest tag.
- `batteries`
- `mathlib`
- `physlean`: `Physlib`, `PhyslibAlpha` and `QuantumInfo`
- `flt`
- `formal-conjectures`
- `cslib`

Every registered package is extracted from source (see the next section):
`--run-doc-gen4` clones it and nothing is built. Each entry specifies its git
URL, version strategy (`LATEST` for the default branch, `TAGGED` for the
newest tag), the module prefixes that belong to it, and its dependencies.
Adding a package means adding a `PackageConfig` to the registry.

A package can still be built and read from doc-gen4 output by leaving its
`extraction` at `ExtractionMethod.DOCGEN` and creating a Lake workspace for it
under `lean/<name>/`.

## Packages without a build

A package whose `PackageConfig` sets `extraction=ExtractionMethod.SOURCE` is not built. `--run-doc-gen4` clones its repository into `lean/<name>/source/` at the ref its version strategy selects, and the parse step reads its Lean files with the build-free parser in `parser/`. Install the parser's Python bindings first:

```bash
pip install ./src/lean_explore/parser/crates/lean-source-py
```

The rows have the same name, module, line range, source text, docstring and source link format as doc-gen4 rows. The parser does not elaborate, so they differ in three ways:

- Dependencies are approximate. The parser finds them (`refs` in `parser/crates/lean-source`, requested with `parse_files(references=True)`) and the reader keeps the ones that are stored rows. They are what the signature refers to as far as it is written down:
  - the identifiers that resolve to a declaration by Lean's lookup rules: the declaration's namespaces, the root, the `open` and `export` commands in effect, and declarations of packages extracted earlier in the run. A name is only visible if it is declared earlier in the file or in an imported module. Types of the section variables a declaration uses are included, as are structure parents;
  - the constants that a notation stands for (`ℝ` is `Real`, `''` is `Set.image`, `𝓝` is `nhds`). The parser reads the `notation`, `infix`, `prefix`, `postfix`, `notation3`, `macro_rules` and `macro` commands of the package and of its context files, and uses a notation where it is active: after its declaration and in importing modules, a `local` one in its section, a `scoped` one where its namespace is entered or opened;
  - the fields accessed on a term whose type is written: `F.obj` with `(F : C ⥤ D)` is `CategoryTheory.Functor.obj`, also for an inherited field, a chain `x.f.g` and a parenthesised application.

  References made by elaboration (instances, coercions, implicit arguments) are missing, as are the fields of a term whose type is not written, and where Lean would choose between candidates by type, none is recorded. `tests/extract/source/cases/` holds small packages with the references Lean reports for them, and `cases_test.py` lists the ones source extraction is known to get wrong.
- Context files. Notations and names from outside the package are read from source files that are already on disk: the sources of the package's Lean toolchain, if elan has it installed (`~/.elan/toolchains/<toolchain>/src/lean`, where core notation such as `+` and `=` is declared), and of its dependencies (`lean/<dependency>/.lake/packages` for a dependency built for doc-gen4, `lean/<dependency>/source` for a source package). `extract_source_package` collects them with `source/context.py`; `parse_package_sources` takes them as `context_paths`. Nothing is built for this, and without them only the notations declared in the package itself are known.
- Names that are not rows. Most constants found through notation and field access are class methods and structure fields (`HAdd.hAdd` for `+`, `LE.le` for `≤`, `CategoryTheory.Functor.obj`), which are not stored rows, so the reader drops them. doc-gen4 rows do list such names as dependencies. On Mathlib the reader drops 250,211 of 1,699,250 references this way, of which 248,225 are constants of the declaration's elaborated type.
- Names come with a confidence. A name the source settles is `exact`. One that a naming rule guesses, such as `to_additive` without a written name, is `approximate`, and `low` when the guess is often wrong. With `--derive-names` (the default) the parser also names anonymous instances, which Lean names from the elaborated type, and the lemmas of `simps` attributes that list no projections. It derives both kinds of name from types it elaborates from source, and those names have any of the three levels. `--min-name-confidence` (`ParseSettings.min_name_confidence`) sets the least trusted level that is stored, `exact` by default, and each stored row records its level in `statement_contexts.name_confidence`. Names generated by macros and docstrings given inside attributes are missing. A statement export gives every name as Lean has it (see the next section).

On FLT at commit ee47fd2a, the source path stores 3,069 declarations where doc-gen4 stored 3,834. All 3,064 names they share have identical source text and source links.

## Exact statements from a build

The parser does not elaborate, so a statement it reconstructs can bind a section variable that Lean leaves out or miss an instance argument that Lean adds, and it has no name for an anonymous instance or for most constants that attributes generate. When a build of a source package is at hand, `lean/ExportStatements.lean` reads every constant from it, and the parse step takes each statement from there.

### Exporting

Run the exporter in the package's Lake workspace, checked out at the commit the pipeline extracts. Mathlib needs no compilation, since `lake exe cache get` downloads its build. Lean prints notation declared `scoped`, such as `≫` in category theory, `π` or `𝓝`, only where its namespace is open. First give the exporter the namespace and `open` commands of each declaration, which the parser reads from the source:

```bash
cd mathlib4
lake exe cache get
python -m lean_explore.extract.environment.scopes . mathlib-scopes.jsonl Mathlib
lake env lean --run /path/to/lean-explore/lean/ExportStatements.lean mathlib.jsonl Mathlib \
  --scopes mathlib-scopes.jsonl
```

Without `--scopes`, scoped notation is spelled out as the constant it stands for, as in `CategoryTheory.CategoryStruct.comp f g` for `f ≫ g`. On Mathlib, `--scopes` changes a quarter of the signatures, a third of them in the `CategoryTheory` namespace, where they become 14% shorter.

The first line describes the export. Each further line is one constant: its kind, Lean's flags for it, its declaration range, its docstring, and its signature as Lean prints it; the comment at the top of the script lists every field and printing option. Nothing is filtered out, but each name is written once. A name that several modules list is written by the module that Lean assigns it to (`Environment.getModuleIdxFor?`), with the other modules in `also_in`. Such a name may be an equation lemma that each of them creates, or an instance that two modules which do not import each other both declare. The header's `duplicates_dropped` counts the lines left out. On Mathlib at commit aae61ae (Lean 4.32.0) the export holds 566,371 constants of 8,265 modules, of which 304,125 are indexed, and leaves out 796 repeated lines. Writing the scopes takes about ten seconds. The export runs in one process in about 20 minutes with `--scopes` and needs up to 8.8 GB of memory.

### Statements that print alike

Lean's printer leaves out implicit and instance arguments, universe levels, the binder types of `fun` and proofs, and notation can make two functions look the same. Two different terms can then print alike: `MonCat.mul_of` reads `a * b = a * b` with a different multiplication on each side, and a theorem can show a hypothesis that reads exactly like its conclusion. A model shown such a statement describes a triviality.

The exporter looks for this on the elaborated term. It compares the hypotheses and the conclusion of each signature as printed, the binder types, the explicit arguments of each application, such as the two sides of an equation, and any two subterms whose visible parts agree. The binder type of a `fun` is visible where a notation prints it, as `⨆ i ∈ s, f i` prints `i ∈ s`. Two terms that differ only in how their universe levels are written, as `max u v + 1` and `max (u + 1) (v + 1)`, or by a beta reduction state the same thing and do not count. Neither do two variables of one name, since the binder in scope says which is meant. Two proofs count only when the printer shows them, as `⋯`, and they prove the same proposition; proofs of different propositions are told apart by where they stand. When two different terms print alike, the signature is printed again with the least detail that tells them apart, trying in order:

| Level | Detail added | Printed first | Printed again |
| --- | --- | --- | --- |
| `universe_or_binder` | the universe levels or `fun` binder types that differ | `SSet ⥤ SSet` | `SSet.{u} ⥤ SSet.{max u v}` |
| `proof_term` | the proofs that differ, when nothing else does | `⋯ = ⋯` | `congr_arg f (Eq.refl a) = Eq.refl (f a)` |
| `type_ascription` | the type of each part | `‖2‖ = 2` | `‖(2 : ℂ)‖ = (2 : ℝ)` |
| `named_argument` | the hidden argument that differs, by name | `max = max` | `max (self := x) = max (self := y)` |
| `function_name` | each function by its full name instead of shared notation | `P.FG ↔ P.FG` | `Subgroup.FG P ↔ Submonoid.FG P.toSubmonoid` |
| `explicit_application` | every argument of the applications concerned | `𝓝 a ≤ 𝓝 a` | `@nhds α t₁ a ≤ @nhds α t₂ a` |
| `explicit_path` | every argument, without notation, in the terms from the difference up to the first that shows it, as when `↥S` hides which instance the membership in `S` uses | | |
| `full_detail` | everything `pp.all` prints, proofs included, in those terms | | |
| `explicit_signature` | every argument of the whole signature | | |

The line then also has:

- `signature_plain`: the signature as first printed.
- `ambiguity`: which parts print alike.
- `ambiguity_causes`: what tells them apart.
- `disambiguation`: the level used, or `unresolved` when some pair of parts prints alike at every level. The signature then shows apart only the other pairs.

The instructions tell the model to keep these differences in its description.

On Mathlib at commit aae61ae, 15,367 of the 304,125 indexed constants have parts that print alike, and all of them are printed again: 13,849 with type ascriptions, 865 with universe levels or binder types, 349 with explicit applications, 230 with named arguments, 39 with full function names, 28 with proofs and 7 with explicit paths. These signatures become 19% longer. Most differ in an implicit or instance argument, often the type of a numeral, as in `(1 : ℚ)` and `(1 : ℕ)`. None is left `unresolved`. A text check for an equation or equivalence with the same text on both sides, or a last hypothesis that reads like the conclusion, still finds 26 theorems, and in each the two sides are the same term.

### Parsing with an export

```bash
python -m lean_explore.extract --parse-docs --statement-export mathlib=mathlib.jsonl
```

`--statement-export PACKAGE=FILE` can be given once for each source package. The parser still reads every file and supplies the source text, links, doc comments, bodies and references. For each module:

- A module that the export does not cover is read by the parser alone, as without an export.
- Every declaration that the parser reads under its written name must be a constant of the export, in the same module and with the same range. The constant may be private without the source saying so (a constructor of a private type, or a declaration that the module system keeps private), and is then left out like any private constant. Every instance the source leaves unnamed must have the range of an exported constant, and no constant may end past the end of the file. An instance named by `--derive-names` counts as unnamed here, so its constant is found by range, and the export names the same rows with derived names on or off. The exception is a constant that the export assigns to another module and whose `also_in` lists this one: the export has the range of the other declaration, and this one is dropped. If any of this fails, the build is not of these sources: the module is read by the parser alone, and the log warns `STALE BUILD` for each such module, with the first difference and the module to rebuild (see [Refreshing one module](#refreshing-one-module)).
- The rows of a module read by the parser alone have the route `fallback`, and the log summary gives their number and the number of such modules.
- Otherwise the module's rows are exactly its indexed constants. A constant is indexed unless it has no declaration range, is private, is one of Lean's auxiliary constants (internal names, recursors, `noConfusion`, matchers, equation lemmas), is a structure field or a `mk` constructor, or is a helper declared by `where`, `let rec` or `deriving`. Anonymous instances and the constants that `to_additive`, `simps`, `reassoc` and other attributes generate therefore get rows under their Lean names. A constant is matched to the parser's declaration of the same name, an anonymous instance to the one with the same range. A constant the parser has no declaration for takes its source text and link from Lean's range and its references from the constants its type mentions. Such a row is shown with the declaration the constant comes from in two cases: when the parser predicts the constant's name together with that declaration, and when Lean's range lies in a declaration of the file or in an `attribute` command that names one. This is the case for the constants that `simps`, `to_additive`, `ext` or a `deriving` clause generate. The row then shows that declaration's source text and link, its definition quoted first among the terms used, and a note that the constant is generated from it and that the statement shown is the constant's own. On Mathlib at commit aae61ae with derived names this applies to 43,497 of the 46,171 rows from the export alone: 37,739 whose name the parser predicts, 5,656 found by the position of their range and 102 by an `attribute` command. Names the parser derived for an attribute that Lean does not have are dropped.
- A name has one row. A row that the parser builds in a module read alone does not take a name that the export assigns to another module, and neither does a row it builds in another package, such as core (see [Limitations](#limitations)).

The statement shown to the model is stored in `statement_contexts` with `route` set to `environment` and `exact` as its `confidence` and `name_confidence`, or `ambiguous` as its `confidence` when its `disambiguation` is `unresolved`. A reconstructed statement has `source` in a package without an export and `fallback` in one with an export, with the confidences the parser gives it. An exact statement is:

- for a theorem, or an instance of a proposition: the docstring and the signature;
- for a definition, instance, structure, class or inductive type: the signature followed by the body as written, under the `namespace` and `open` lines it is written in;
- for a definition that an attribute generates: the signature and the value Lean elaborated, if it fits the exporter's length limits, and otherwise the signature alone.

A signature lists every argument before the colon, section variables and instance arguments included, and names constants in full where it does not use notation, so no `variable` line is needed.

### Refreshing one module

A module whose build does not match its source is read by the parser alone until the export has it again. If the source has changed, write the scopes again first (see [Exporting](#exporting)). Then rebuild the module, export it alone, and put its lines in place of the old ones:

```bash
lake build Mathlib.Foo.Bar
lake env lean --run /path/to/lean-explore/lean/ExportStatements.lean bar.jsonl Mathlib.Foo.Bar \
  --import Mathlib --scopes mathlib-scopes.jsonl
grep -v '"module":"Mathlib.Foo.Bar"' mathlib.jsonl > refreshed.jsonl
tail -n +2 bar.jsonl >> refreshed.jsonl
```

`--import Mathlib` prints the module as the full export does and assigns each name to the same module. Importing the module alone is faster, but it can print the module differently where a later module adds notation, and assign to it a name that a module it does not import also lists. A prefix also selects the modules below it, whose lines are replaced the same way. Then parse with `refreshed.jsonl`; the module is no longer named in a `STALE BUILD` warning once it matches.

### Limitations

- The printer leaves out the type of a numeral. A statement in which no two parts print alike is printed as it is, so `Nat.eq_sq_add_sq_iff_eq_sq_mul` reads `IsSquare (-1)` where its source has `IsSquare (-1 : ZMod b)`.
- Detail is added only at the positions of the parts that print alike. The type that the printer adds to a coercion is not such a position and keeps its first form: in `Localization.liftOn_zero`, the two `↥S` that use different instances are printed in full, but the `↥S` in `(Localization.r S : M × ↥S → M × ↥S → Prop)` is not.
- Core is read by the parser alone, which does not apply the module system's rule that a declaration of a `module` file is private unless it is public, so core's private declarations are stored as rows. Where Mathlib's export has a constant of the same name, the exported row is kept and core's is left out. At Mathlib commit aae61ae these are `List.orderedInsert` and `Lean.Elab.Command.withWeakNamespace`, which core declares privately in `Lean.LibrarySuggestions.SineQuaNon` and `Lean.Elab.Command.WithWeakNamespace`.

### Which route to use

Prefer the export when a build of the extracted commit is at hand. On Mathlib at commit aae61ae the parser route with its default settings stores 263,096 of the 304,125 indexed constants (86.5%), and the export adds the other 41,029: 29,273 theorems, 9,850 instances, 1,602 definitions and 304 abbreviations. Every exported statement binds exactly the arguments Lean elaborated. The parser route needs only the sources, so it remains the route for packages without a build and for modules whose build does not match the sources. Since the statements change, the first informalization after switching describes the affected declarations again.

## See also

- [Configuration](./configuration.md): environment variables and cache/data
  paths.
- [Local Search Backend](./local-backend.md): how to consume your
  extraction output with `SearchEngine`.
- [CONTRIBUTING.md](../CONTRIBUTING.md): general contributor guide.
