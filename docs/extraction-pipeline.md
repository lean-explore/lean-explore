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
   Nothing is built. When a package cannot be fetched the others still are,
   and `lean/.fetch-report.json` says which failed; whether the run then goes
   on is described under [Fetching](#fetching). For a package configured to be
   built, this stage instead runs Lake + doc-gen4 in its workspace, which
   is slow.
2. **Parse** (`--parse-docs`): reads each package's sources with the
   build-free parser (or its doc-gen4 output) and writes one row per
   declaration into a fresh SQLite database under a new `YYYYMMDD_HHMMSS`
   directory in `LEAN_EXPLORE_DATA_DIR`.
3. **Informalize** (`--informalize`): asks a language model for a
   natural-language description of each declaration. See
   [Informalization](#informalization) below for what the model is shown and
   which providers can be used.
4. **Embed** (`--embeddings`): runs each informalization through the
   sentence-transformer to produce vector embeddings. Embeddings of the same
   text in earlier extractions are copied rather than recomputed. By default
   the model runs on one device, chosen automatically (CUDA, then Apple's MPS,
   then CPU). `--embedding-devices cuda:0,cuda:1` loads it on each device
   named, or `all` on every CUDA device that `CUDA_VISIBLE_DEVICES` leaves
   visible, and they take requests in turn while finished ones are written.
   `--embedding-batch-size` is the number of declarations per request; the
   model works through a request `LEAN_EXPLORE_EMBEDDING_BATCH_SIZE` texts at
   a time (default 8), which a large GPU can raise to a few hundred. All
   embeddings must be of one size for the index to be built: when cached or
   stored embeddings are not of the model's size, they are generated again
   (a run with `--embedding-limit` stops instead if that would exceed the
   limit). Only one run at a time generates an extraction's embeddings.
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

You only need this if you plan to run `--run-doc-gen4`. Install
[`elan`](https://github.com/leanprover/elan) (the Lean version manager),
which provides `lake`. The pipeline fetches the correct Lean toolchain per
package from GitHub.

### Environment variables

| Variable | Required for | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | informalize stage with `--informalize-provider openrouter` (the default) | Requests go through [OpenRouter](https://openrouter.ai). The `codex` and `claude` providers use those tools' own sign-in. |
| `LEAN_EXPLORE_DATA_DIR` | optional | Where extractions are written. Default: `<repo-root>/data`. |
| `LEAN_EXPLORE_PACKAGES_ROOT` | optional | Root for per-package Lean workspaces. Default: `<repo-root>/lean`. |
| `LEAN_EXPLORE_EMBEDDING_BATCH_SIZE` | optional | Texts the embedding model runs at once (default 8). Raise it on a GPU with more memory. |

See [Configuration](./configuration.md) for the full list.

## Informalization

### What the model is shown

A declaration's own source does not state everything it assumes: the section
variables it uses and the hypotheses that `include` adds are written elsewhere
in the file. A model shown only `theorem foo : a * b = b * a` has to guess what
`a` and `b` are, and guesses wrong often. Each request therefore holds:

- **The statement with its scope.** Source extraction records, for every
  declaration, the namespace, the opened namespaces, a `variable` line with
  exactly the section variables the declaration uses, and the declaration up
  to its proof. The parser writes it (`lean-source/src/statement/`), and
  `extract/source/statement_context.py` adds the notes: an alias or a
  constant that an attribute generates (`to_additive`, `to_dual`, `reassoc`,
  `simps` and so on) gets the statement it comes from and a sentence saying
  how it differs. Declarations extracted through doc-gen4 have no recorded
  scope and are shown their source up to the proof.
- **The Lean definitions of the terms it uses.** For each dependency, its
  own statement context when one was recorded and otherwise its stored source
  up to the proof. The names listed in
  `extract/informalize/common_dependencies.txt` (`Eq`, `HAdd.hAdd`, `Nat` and
  the like) and names that thousands of declarations use are left out, since
  a model already knows them.

Which section variables a declaration uses is decided on the text, following
Lean's rule: a variable is used when the statement mentions it, when a used
variable mentions it, when `include` names it, or when it is an instance all
of whose variables are used; `omit` removes it. Lean adds some assumptions
only after resolving instances, which cannot be seen without building the
package: `f : F` with `[SupHomClass F α β]` brings in `β`, which the statement
may never name. Assumptions attached to a used variable in this way are listed
in a comment, `-- Also in scope, …`, and the model decides which apply. A
`local notation` that the statement uses is given in a comment as well. Being
comments, these hints do not make existing descriptions stale, and they are
left out where the statement is quoted as a definition for another one.

Statement contexts are stored in the `statement_contexts` table of the
extraction database. Search does not read it.

### Requests

Declarations of one module are asked for together, `--informalize-group-size`
per request in the order of their ids (file order in a fresh extraction;
declarations added by `--update` come after the ones that were there), so that the instructions and the term definitions
are sent once. Each declaration lists which of the quoted definitions are its
own. The model answers with a JSON object from declaration name to
description. A name that is missing from the answer is asked for again on its
own. A run in which the model describes nothing fails, since that means the
provider is not working.

The step fills in declarations that have no description. It never replaces a
description already in the database it is run on; `--update` is what clears
the descriptions whose inputs have changed.

Each description is stored with a fingerprint of what the model was shown
for it: the statement, its note, and the definitions of its own terms
(`informalization_inputs` table). When a new extraction is informalized, a
description is copied from an earlier extraction database if the
declaration's name, that fingerprint and the declarations its statement
refers to, in order of first use, are all unchanged. Editing a proof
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

### Long descriptions

A paragraph of more than 80 words, a formula counting as one, is hard to read.
A second pass (`extract/informalize/structured`) rewrites such a description
into a statement followed by two Markdown lists, `**Notation**` and
`**Hypotheses**`. The scheduled build runs it when `informalize.rewrite_long`
is set; the extraction commands do not.

Each description is worked on alone. The model sees the declaration's code
split into numbered rows, more of the definitions it rests on than the first
pass shows, and the present description. It says what each row means before it
writes. Another request then checks the draft against the Lean code, one
compares it with the present description, and rules look for assumptions that
are not mentioned. The writer judges what was found and corrects the draft, at
most twice. If the last check still finds a fault, the paragraph stays.

The new text replaces the old one under the same fingerprint, so it is reused
like any other description.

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

### Keep one extraction up to date

`--update` takes the place of `--parse-docs`. It parses the fetched sources
again and makes the declarations of the latest extraction match, in place:

```bash
python -m lean_explore.extract --run-doc-gen4 --update \
  --informalize --embeddings --index
```

- A declaration that is still there keeps its row and its id, wherever its
  name is now declared. Its source, link, docstring and dependencies are
  replaced when they differ.
- New declarations are inserted, with ids that no declaration has had
  before. Declarations that are gone are deleted, but only from packages
  whose sources are fetched: a package whose sources are missing keeps its
  rows.
- An update from sources that are plainly incomplete is refused, and nothing
  is written: when a checkout is sparse or has tracked files missing or
  modified; when a package is fetched without a package it depends on (its
  references to that package could not be resolved); and when a package that
  has stored declarations is read to none at all. That holds for the
  built-in packages and those of the first registry file. A package of a
  later registry file in one of these states is instead left out of the
  update on its own: its rows stay as they are, the other packages are
  updated, and the log names it with the reason. The next update tries it
  again. The same holds for such a package that could not be parsed (see
  [What to expect](#what-to-expect-from-packages-that-nobody-curated)),
  except that it is parsed again only once some package has moved.
- Which package a declaration was read from is stored in the
  `declaration_packages` table, which `--update` and `--parse-docs` fill in
  and a database made earlier gets on its first run. A row stored before
  that has no entry until its declaration is read again; until then its
  package is the first one with a module prefix of its module, and a row
  that no prefix covers belongs to no package and is never deleted.
- A package that was taken out of the registry keeps its rows and its
  clone, and its names stay its own: another package of a file after the
  first does not get them, so that a package that is missing for one night
  loses nothing. An entry that is given a new name counts as another
  package. The log says how many declarations and clones are kept. With
  `--prune-removed` they are deleted instead: the declarations recorded for
  packages that are no longer registered, and `lean/<name>/source` of each
  package that has none left. A clone that holds modified or untracked files
  is kept, with a warning. A name that is freed goes to another package that
  declares it in the next update that parses.
  A registry that is wrong must not be taken for one that a package was
  removed from, so nothing is pruned
  - in a run without `--registry`, in one that names fewer registry files
    than an earlier update of the extraction did, and while one of the files
    is missing, cannot be read or has a malformed entry. To retire a file for
    good, keep one with no packages in its place;
  - before the package itself has been absent for `--prune-after-days` (7)
    days, in every update since the first that missed it;
  - when more than `--prune-max-fraction` (0.05) of the stored declarations
    would go in one run, or more than half of those that the files after the
    first have contributed (a larger `--prune-max-fraction` raises this too).
- A description stays while the code of its statement stays the same.
  Comments, doc comments, attributes, spacing, `open` lines and the definitions that were
  quoted for it may change: it is then kept, and its fingerprint renewed. It
  is cleared when the statement's code or note changes, or when the statement
  refers to another declaration than before, as when a notation changes
  meaning. The names of
  the quoted definitions
  are stored with the fingerprint (`informalization_inputs.terms`), because
  which definitions a new prompt would quote shifts as the database grows.
  The embedding is cleared with the description, and the following
  stages make both again. That happens to every description after
  `PROMPT_VERSION` is raised, and to any description that was stored without a
  fingerprint. A fingerprint stored before the names were recorded is
  compared with a prompt made now, and gets the names recorded when it
  agrees.
- When declarations or descriptions came or went, the extraction's search
  indices no longer match the database, and the update removes them. Search
  only uses an extraction that has all of its indices, so a search process
  started now falls back to an earlier extraction until `--index` has built
  them again. A search process that is already running keeps the indices it
  loaded in memory, which then no longer match the database on disk: serve
  searches from a copy of the extraction, and restart the search process
  when the copy is replaced.
- The commit each package was read at is stored in the `extraction_state`
  table, with a digest of its address, module prefixes and source
  directory, and for packages that have them its path globs, pinned ref, cap
  and dependencies, so that changing those in a registry file reads the
  package again. (The dependencies are compared with those of the built-in
  list, so an edit of a package's dependencies in that list is not noticed
  until some package moves.) When every package is still at its stored commit, nothing is parsed
  and no git command is run;
  if only `PROMPT_VERSION` is new, the stored descriptions are checked
  against it. A package moving means all of them are parsed again, since one
  package's names are resolved against the others'.

The update is written in one transaction, so a failed update leaves the
database as it was. While it runs, no other run can use the extraction: the
second one ends with an error. The same holds for a run with `--index`, so
that the indices are built from one state of the database. Other runs can
share an extraction with each other, as two informalization runs with
different `--informalize-packages` do.

The package sources under `lean/` are held while a run fetches or parses
them, by `--update` and by `--parse-docs` alike, so that no other run checks
out another commit in the middle. A second run that needs them ends with an
error.

### Describe some packages first

`--informalize-packages` restricts informalization to the named packages.
The first request for each group of declarations is sent in the order the
packages are named in. With several requests in flight, the last answers of
one package arrive while the first of the next are being asked for, and a
request that is repeated, after a failure or for names an answer left out,
can follow requests of a later package. A scheduled update can describe the
packages that matter most at once and leave a large one to a separate,
slower run:

```bash
python -m lean_explore.extract --informalize \
  --informalize-packages mathlib,lean,batteries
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
| `--update / --no-update` | off | Update the latest extraction's declarations in place, in place of `--parse-docs`. |
| `--informalize / --no-informalize` | on* | Generate natural-language descriptions. |
| `--embeddings / --no-embeddings` | on* | Generate embeddings. |
| `--index / --no-index` | on* | Build FAISS + BM25 indices. |
| `--informalize-provider` | `openrouter` | Where requests are sent: `openrouter`, `codex`, `codex-server` or `claude`. |
| `--informalize-model` | the provider's default | Model name for that provider. |
| `--informalize-reasoning-effort` | the provider's default (`none` for `codex`) | Reasoning effort to request, such as `none` or `low`. |
| `--informalize-group-size` | `8` | Declarations asked for in one request. |
| `--informalize-max-concurrent` | `10` | Parallel informalization requests. |
| `--informalize-packages` | all | Comma-separated packages to describe, in that order. |
| `--informalize-limit` | none | Cap informalization count (for testing). |
| `--embedding-model` | `Qwen/Qwen3-Embedding-0.6B` | Sentence-transformer model. |
| `--embedding-batch-size` | `250` | Lower this if you hit OOM. |
| `--embedding-max-seq-length` | `512` | Lower this to reduce memory. |
| `--embedding-server-url` | none | Delegate embeddings to a separate process (e.g., `http://localhost:5001`) to keep GPU memory free elsewhere. |
| `--registry` | the built-in list | Registry file listing the packages to extract; repeatable, the curated file first. Also read from `LEAN_EXPLORE_REGISTRY`. See [Registry files](#registry-files). |
| `--registry-allow-file-urls` | off | Let registry entries name `file://` repositories of this machine. |
| `--registry-allowed-hosts` | `github.com` | Hosts that packages of a registry file after the first may be fetched from. Also read from `LEAN_EXPLORE_REGISTRY_HOSTS`. |
| `--fetch-parallel` | `4` | Packages fetched at once. |
| `--fetch-timeout` | `3600` | Seconds one git command may run. |
| `--fetch-max-megabytes`, `--fetch-max-files`, `--fetch-max-lean-file-megabytes` | `4096`, `100000`, `16` | Size limits for packages that nobody curated. |
| `--parse-timeout`, `--parse-max-megabytes`, `--parse-max-declarations` | `900`, `8192`, `10000` | Seconds and memory that parsing a package nobody curated may take, and the declarations taken from one whose entry sets no `max_declarations`. |
| `--prune-removed` | off | With `--update`, delete the declarations and clones of packages no longer in the registry. |
| `--prune-max-fraction` | `0.05` | Largest share of the stored declarations that `--prune-removed` deletes in one run. |
| `--prune-after-days` | `7` | Days a package must have been absent from the registry before `--prune-removed` deletes it. |
| `--verbose` | off | Verbose logging. |

*When you pass any stage flag explicitly, stages you did not mention default
to `off`.

## Output layout

Every run that parses writes to a new timestamped directory under
`LEAN_EXPLORE_DATA_DIR`; `--update` and the later stages use the newest one:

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
- `tauceti`
- `riemann-hypothesis`: `Lib`, `New`, `Statements` and `Main`, from the `src`
  directory of the community's Riemann hypothesis repository

Every registered package is extracted from source (see the next section):
`--run-doc-gen4` clones it and nothing is built. Each entry specifies its git
URL, version strategy (`LATEST` for the default branch, `TAGGED` for the
newest tag), the module prefixes that belong to it, and its dependencies.
Adding a package means adding a `PackageConfig` to the registry.

A package can still be built and read from doc-gen4 output by leaving its
`extraction` at `ExtractionMethod.DOCGEN` and creating a Lake workspace for it
under `lean/<name>/`.

## Registry files

The package list can come from JSON files in place of the built-in registry:

```bash
python -m lean_explore.extract --run-doc-gen4 --update \
    --registry registry/packages.json --registry /srv/discovered.json
```

`--registry` may be repeated, and `LEAN_EXPLORE_REGISTRY` names the files
when the option is not given, separated like `PATH`. With neither, the
built-in list is used, unchanged. `registry/packages.json` is the built-in
list written as a registry file (a test keeps the two equal), and
`registry/packages.schema.json` is the JSON schema of a registry file.

A file is `{"version": 1, "packages": [...]}`. Each package is an object:

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Registry name: lower-case letters, digits, `.`, `_` and `-`. |
| `repo` | yes | `https://<host>/<owner>/<repository>`, optionally ending in `.git`. No user name, password, port, query or fragment, and the host is a domain name, not `localhost` or an IP address. |
| `ref` | yes | `HEAD` for the default branch, `latest-tag` for the newest release tag, or a branch, a tag or a full commit hash (40 or 64 hexadecimal digits) to pin. |
| `licence` | yes | SPDX identifier or expression; `license` is read too. A package whose licence is `NOASSERTION`, `NONE` or `UNLICENSED` is left out. |
| `include` | no | Up to 64 path globs, from the repository root, of the Lean files to index. A glob names files: a directory is written `src/**`, not `src`. `*` and `?` match within one directory name, `[abc]` and `[!abc]` one character, and a component that is exactly `**` any number of directories. A glob has at most 256 characters and 16 wildcards. |
| `module_root` | no | Directory, from the repository root, that module names are counted from. |
| `module_prefixes` | no | Module name prefixes that belong to the package. |
| `depends_on` | no | Registry names of the packages it imports; their sources give the parser notation and names. |
| `max_declarations` | no | Most declarations to take from the package (see [What to expect](#what-to-expect-from-packages-that-nobody-curated)). |

Other fields are ignored, whatever they hold, so a tool that writes a
registry can record more, such as the stars of the repository. The log warns
of a `depends_on` name that no file lists, and of a package whose sources
are there but yield no declaration, as with a misspelt glob or prefix.

A package with neither `include` nor `module_prefixes` indexes
every `.lean` file of its repository; with both, a file must match both.
With `include`, a `lakefile.lean` is never indexed, at the root or below
it. Nothing under `.git`, `.lake` or `lake-packages` is ever read, and no
glob or `module_root` may name those directories.

### The curated file and the files after it

The files are merged in the order given, and the first is treated
differently from the rest.

The **first file** is the curated one: somebody chose its packages. It must
exist and be well formed; a mistake in it stops the run with every problem
listed. Its packages may be on any host.

A **later file** is taken to be written by a discovery tool from
repositories that nobody has read:

- It is left out, with an error in the log, while it is missing or is not a
  registry. Each of its entries that is malformed is skipped and counted in
  the log, and the others are used.
- Its repositories must be on a host named by `--registry-allowed-hosts`
  (`LEAN_EXPLORE_REGISTRY_HOSTS`), which is `github.com` unless set.
- An entry is skipped when its name or repository is listed earlier, when
  its name is that of a built-in package, and when one of its module
  prefixes is, holds or is held by a prefix of a curated package. Two
  spellings of one repository (case of the host, a trailing `/` or `.git`)
  are one repository.

The packages of a later file are *not curated*, which changes how the rest
of the pipeline treats them:

| | Curated package | Package of a later file |
|---|---|---|
| Fetched | as the user who runs the pipeline would fetch it, with the machine's git configuration | without that configuration, over `https` only (`file` with `--registry-allow-file-urls`), no redirects |
| Symbolic links | checked out as links | checked out as small files holding the target |
| Size | not limited | `--fetch-max-megabytes` (4096), `--fetch-max-files` (100000), `--fetch-max-lean-file-megabytes` (16) |
| No checkout, or one that cannot be trusted | stops the run | leaves that package out |
| Parsed | in the pipeline's own process | in a process of its own, for at most `--parse-timeout` seconds (900) and `--parse-max-megabytes` (8192) |
| Declarations taken | all, unless the entry sets `max_declarations` | at most `max_declarations`, or else `--parse-max-declarations` (10000) |
| Names its signatures can refer to | those of every curated package extracted before it | those of the packages it depends on |

### Fetching

Every git command of the extraction goes through
`lean_explore.extract.source.git`. Git never asks for a password, runs no
hook, fetches no submodule and downloads no Git LFS object, and a command
that runs longer than `--fetch-timeout` seconds (3600) is stopped with every
process it started. For a curated package it otherwise works as it does for
the user who runs the pipeline, so a proxy, certificate, credential helper or
URL rewrite of the machine takes effect. For any other package the machine's
git configuration is not read, and variables that hold keys are not passed
on. The newest tag of a `latest-tag` package is asked of the repository with
`git ls-remote`, which needs no account and works on any host.

The size limits are checked on the commit before any of its files is
written, and a download that outgrows `--fetch-max-megabytes` is stopped.
The defaults leave room for the largest repositories that are indexed: a
shallow clone of Lean is about 12,600 files and 600 MiB checked out, and
one of Mathlib about 9,000 files and 100 MiB.

`--fetch-parallel` packages (4) are fetched at once. A package that cannot
be fetched, because its repository is gone, a pinned commit no longer
exists or a limit is passed, does not stop the others from being fetched.
`lean/.fetch-report.json` lists the packages that were fetched and why each
of the others was not. The run then

- fails if there is no `--registry`, or if no package at all was fetched;
- fails if a curated package has no whole checkout from an earlier run, as
  what is left would pass for the whole index;
- otherwise goes on: the package keeps the checkout it had, and so its
  stored declarations.

A clone in `lean/<name>/source` holds one commit; what only earlier commits
had is dropped when it moves. A new one is made beside its place and moved
there when complete, so a failed fetch leaves no half clone, and lock files
that an interrupted git left are removed before the next fetch. A clone that
git cannot move is replaced by a new one. If git still recognises the old
directory as a repository, or it belongs to a curated package, it is not
deleted but kept as `lean/<name>/source.replaced`. For a curated package an
earlier `source.replaced` is not overwritten: the fetch fails, before it
downloads anything, until somebody has looked at it and deleted it.

A clone is not a place to work in. Its `HEAD` is on no branch, tracked files
are overwritten, and a commit made there that is on no branch is deleted
when the clone next moves.

Interrupting the run (Ctrl-C, `SIGTERM` or `SIGHUP`) stops the git and parser
processes it started. Should the run be killed outright, those processes hold
the lock on the sources until they end, so no other run works on the same
clones.

A credential helper that git leaves running holds the lock too. With
`credential.helper=cache` and a curated repository that needs a login, a run
that starts the helper's daemon keeps the next one out ("Another run is
fetching or parsing") until the daemon ends, 15 minutes after its last use by
default. Log in with git once before the run, so that the daemon is already
there, or end it with `git credential-cache exit`.

### What to expect from packages that nobody curated

- A registry package is always read from its sources. Nothing of it is built
  or run.
- Only files of the checkout are read. The parser is given the package's own
  files and, as context, those of the packages it depends on. Each of these
  directories is walked without following directory links, a file that a
  link leads to outside the checkout it was found in is left out, and a
  `module_root` that is itself a link out of the checkout yields no files.
  The toolchain named in a checkout's `lean-toolchain` file is looked up
  only among the installed elan toolchains.
- Nothing in such a package ends the run. One that the parser crashes on,
  or that takes longer or more memory than allowed, is left out with every
  package that depends on it: the reason is logged and their stored rows
  stay. A declaration is left out on its own if its statement or docstring is
  longer than 20,000 characters, or its source with the proof longer than
  200,000. The longest in Mathlib and twelve other projects are 8,300, 11,500
  and 112,000.
- A package with more declarations than its cap has some of them left out,
  and so has one whose sources, statements and docstrings are longer than
  50 million characters together (10,000 declarations of the wordiest of
  those projects are 33 million).
  Which ones is decided by their names, so the choice stays the same from
  day to day, and with the cap on their number a declaration that is added
  displaces at most one other.
  The log says how many were left out.
- A declaration name is stored once. A curated package has it before any
  other, also when it starts to declare the name later; among curated
  packages it goes to the one extracted first. Among the others the package
  that has a name keeps it for as long as it declares it, wherever the
  registry files list the packages. The log says how many declarations of
  each package another package already has.
- Such a package has no influence on what is stored for a curated one or on
  the prompts for its descriptions: a curated package that names it in
  `depends_on` is read without its files, and the uses of a term in it do
  not count towards the term being too common to quote.
- Two packages can each have a module of one name, such as `Main`. Which
  package a stored declaration was read from is recorded with it (the
  `declaration_packages` table), so an update deletes a declaration that is
  gone from the right package, also after its repository has moved.
- A package that is taken out of the registry files keeps its rows and its
  clone unless `--prune-removed` is given (see
  [Keep one extraction up to date](#keep-one-extraction-up-to-date)).
- `--informalize-packages` selects the declarations that are recorded for a
  package, so it can name one without module prefixes. For a curated package
  it also selects those without a record whose module has one of its
  prefixes.
- Declarations of two packages are never described in one request.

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
- Anonymous instances are skipped, because Lean names them from the elaborated type.
- Names that attributes derive by rule, such as `to_additive` without a written name, are guesses, so they are left out unless `parse_package_sources` is called with `include_approximate=True`. Names generated by macros and docstrings given inside attributes are missing.

On FLT at commit ee47fd2a, the source path stores 3,069 declarations where doc-gen4 stored 3,834. All 3,064 names they share have identical source text and source links.

## See also

- [Scheduled index update](../deploy/daily-index/README.md): build, send and
  publish index versions from timers.
- [Configuration](./configuration.md): environment variables and cache/data
  paths.
- [Local Search Backend](./local-backend.md): how to consume your
  extraction output with `SearchEngine`.
- [CONTRIBUTING.md](../CONTRIBUTING.md): general contributor guide.
