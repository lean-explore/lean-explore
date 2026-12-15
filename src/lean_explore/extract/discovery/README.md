# GitHub discovery

Discovery finds Lean 4 repositories on GitHub that are worth indexing and writes them as a package registry for the index build. Every indexed declaration costs money (an informalization and a reader entry), and most public Lean repositories are toys, copies, unlicensed or generated in bulk. Discovery therefore removes as many repositories as it can with free checks first, asks a language model to classify only what is left, and selects only the repositories the model judges worth indexing.

Nothing from a crawled repository is built or run. Sources are fetched shallowly with git hooks, submodules and LFS filters disabled, and read by the build-free parser. Lakefiles execute code, so never run Lake or any build on a discovered repository.

## Requirements

- `gh`, authenticated (`gh auth status`). Discovery only reads: REST GET requests and GraphQL queries. Set `LEAN_EXPLORE_GH` to use another `gh` executable, for example the Windows one from WSL.
- `git` 2.29 or later, for repositories in the SHA-256 object format.
- `lean_source_parser`, built with maturin from `src/lean_explore/parser/crates/lean-source-py`.
- For classification only: `OPENROUTER_API_KEY`, and a model and its prices in the settings file.

## Run a first crawl

Write a settings file (see [Settings](#settings)), then run the stages in order. Each stage reads and writes the SQLite cache in `--state-directory` (default `discovery` under the configured data directory), so an interrupted stage resumes where it stopped.

```
export LEAN_EXPLORE_DISCOVERY_SETTINGS=discovery-settings.json
python -m lean_explore.extract.discovery list
python -m lean_explore.extract.discovery probe
python -m lean_explore.extract.discovery sources --jobs 16
python -m lean_explore.extract.discovery report
python -m lean_explore.extract.discovery classify
python -m lean_explore.extract.discovery report
```

Read `summary.md` from the first `report` before running `classify`: it gives the funnel, the declaration volume and the price of classification, and nothing has been paid yet. Change thresholds in the settings file and run `report` again to see their effect; it needs no network. The second `report` writes the registry of selected repositories.

## Run a daily update

Run the same commands once a day. `list` then lists only repositories pushed since the day before the previous listing, `probe` asks again only about repositories whose push date changed, `sources` parses only new head commits, and `classify` sends only prompts whose content changed or whose verdict is older than `reclassify_after_days`.

Run `list --full` about once a week. Incremental runs refresh stars only for repositories that were pushed, and only a full listing drops repositories that are gone from GitHub.

## Stages

| stage | requests | a cached result is reused while |
|---|---|---|
| `list` | REST search, 100 results a page | the same day's run is resumed |
| `probe` | GraphQL, 25 repositories a query | the push date is unchanged |
| `sources` | shallow git fetch of the head commit | the head commit is unchanged and its last fetch succeeded |
| `classify` | one chat completion per candidate (paid) | the prompt fingerprint is unchanged and the verdict is younger than `reclassify_after_days` |
| `report` | none | always recomputed |

`list` searches `search_query` (default `language:Lean`; `language:"Lean 4"` matches nothing). GitHub returns at most 1,000 results per search and allows 30 searches a minute, so the planner halves the creation-time range of a query until each part has at most 1,000 results, and splits by repository size when one second holds too many. Search leaves forks out. Pages are cached during a run so that a crash resumes, and deleted when the listing ends.

`probe` reads, for each repository, the root directory listing, `lean-toolchain`, `lake-manifest.json`, `lakefile.toml`, `lakefile.lean` and the README, and derives the toolchain, the Mathlib dependency and its revision, and a README excerpt. A query that times out is split in two and retried.

`sources` fetches the head commit with `--depth 1 --filter=blob:none`, so only trees arrive first. The file listing decides whether the repository is a copy or too large; a sparse checkout then downloads the `.lean` files alone, without vendored directories. The build-free parser reads them in chunks of at most 100 files and 4 MB, the summary keeps only counts and a sample of statements, and the clone is deleted. A fetch or read that fails is tried again on the next run.

`classify` sends one prompt per candidate: the instructions in `prompt.txt`, then the repository's description, topics, licence, toolchain, Mathlib dependency, file and declaration counts, a README excerpt and a sample of declaration statements, then stars, forks and dates. The model answers with one JSON object: category, area, quality from 1 to 5, whether to index, and a one-line reason. An invalid answer is returned to the model with the error, at most twice. The fingerprint covers the instructions and everything but stars, forks and dates, so a new star does not trigger a new request, while a push that changes the declaration counts does.

## Filters

Each filter records a reason, and `report` counts them per stage.

| stage | reason | rule | why |
|---|---|---|---|
| metadata | `registered` | already in `PACKAGE_REGISTRY` | indexed already |
| metadata | `fork`, `mirror` | a fork, or a mirror URL is set | duplicates another repository |
| metadata | `licence-missing` | no licence | no right to copy the sources |
| metadata | `licence-unrecognised` | GitHub reports `NOASSERTION` | the terms are unknown |
| metadata | `licence-excluded` | the SPDX identifier contains a marker in `excluded_licence_markers` | NonCommercial or NoDerivatives terms by default |
| metadata | `too-small` | smaller than `min_size_kilobytes` | empty or nearly empty |
| metadata | `few-stars` | fewer than `min_stars` stars | see [Open choices](#open-choices) |
| probe | `unreachable` | GraphQL returns no repository | deleted or made private |
| probe | `lean3` | a Lean 3 toolchain, or `leanpkg.toml` without a lakefile | Lean 3 cannot be parsed |
| probe | `no-root-toolchain` | no `lean-toolchain` at the root | nested projects are not supported yet |
| probe | `toolchain-unrecognised` | a toolchain that is not a Lean 4 release, nightly or `stable` | pull-request builds and private forks |
| probe | `toolchain-old` | older than `v4.<min_toolchain_minor>` | old syntax and abandoned code |
| probe | `copy-of-<package>` | the root holds a registered package's module directory and root file, such as `Mathlib/` with `Mathlib.lean` | a copy of an indexed package |
| sources | `fetch-failed`, `read-failed` | git or the file system failed | retried on the next run |
| sources | `too-many-files` | more than `max_lean_files` Lean files | not parsed; almost always generated |
| sources | `copy-of-<package>` | at least `copy_share` of the Lean files lie under a registered package's module directory | a copy of an indexed package |
| sources | `generated` | at least 200 files and `generated_share` of file names numbered, or at least 1,000 declarations and `generated_share` of declaration names numbered; a name is numbered when it holds two consecutive digits | statements generated in bulk |
| sources | `few-declarations` | fewer than `min_declarations` declarations of the kinds source extraction stores | nothing worth indexing |
| classify | `not-classified` | no current verdict | `classify` has not run |
| classify | `declined-<category>` | the model answers not to index, a quality below `min_quality`, or a category outside `index_categories` | judged not worth indexing |

The root `lakefile.lean` and vendored directories (`.lake`, `lake-packages`, `_target`) are never parsed. Vendored directories are written as exclude globs.

## Settings

Put the settings in a JSON file and pass it with `--settings` or `LEAN_EXPLORE_DISCOVERY_SETTINGS`. A name that is not a setting is an error. `LEAN_EXPLORE_DISCOVERY_MODEL` overrides the model; the code names none. Prices are US dollars per million tokens.

```json
{
  "model": "<OpenRouter model identifier>",
  "prices": {"input": 0.15, "output": 0.6, "cached_input": 0.003, "batch_input": 0.05, "batch_output": 0.2},
  "min_stars": 2,
  "declaration_cap": 5000
}
```

| setting | default | effect |
|---|---|---|
| `search_query` | `language:Lean` | GitHub search qualifiers of the listing |
| `earliest_creation` | `2013-01-01` | first creation date a full listing covers |
| `excluded_licence_markers` | `["-NC", "-ND"]` | upper-case substrings of an SPDX identifier that rule a licence out |
| `min_stars` | 0 | fewest stars a repository needs, counted when it was last listed |
| `min_size_kilobytes` | 8 | smallest size GitHub reports for a repository |
| `min_toolchain_minor` | 9 | oldest Lean release accepted, as `v4.<minor>` |
| `min_declarations` | 25 | fewest declarations, of the kinds source extraction stores |
| `max_lean_files` | 20000 | repositories with more Lean files are not parsed |
| `copy_share` | 0.5 | share of Lean files under a registered package's directory that marks a copy |
| `generated_share` | 0.8 | share of numbered file or declaration names that marks a large repository as generated |
| `declaration_cap` | 10000 | most declarations counted per repository in the volume estimate; the registry still lists whole repositories |
| `readme_characters` | 1500 | length of the README excerpt in a prompt |
| `statement_samples` | 12 | number of declaration statements in a prompt |
| `statement_characters` | 240 | length limit of each statement |
| `index_categories` | `["library", "formalization", "software"]` | categories that may be selected |
| `min_quality` | 3 | lowest quality score that may be selected |
| `reclassify_after_days` | 30 | age after which a verdict is asked for again |
| `model` | none | OpenRouter model identifier; `classify` refuses to run without one |
| `prices` | all 0 | `input`, `output`, `cached_input`, `batch_input` and `batch_output` |
| `characters_per_token` | 3.2 | ratio used to estimate prompt tokens |
| `expected_output_tokens` | 90 | estimated answer length in tokens |

Command options: `--state-directory`, `--settings` and `--verbose` on every command; `list --full` and `list --pushed-since DATE`; `probe --jobs` (default 4); `sources --jobs` (default 4), `--limit`, `--work-directory` and `--keep`; `classify --concurrency` (default 8) and `--limit`; `report --output-directory` and `--prompt-sample` (default 50).

## Outputs

`report` writes to `<state>/report` or `--output-directory`:

- `registry.json`: the selected packages, as a registry document `{"version": 1, "packages": [...]}`.
- `candidates.json`: every repository that passed the free filters, in the same format, with its verdict when there is one. Never feed it to the index build: it has not been classified.
- `summary.md` and `report.json`: the funnel, the declaration volume with and without `declaration_cap`, the classification cost, and a table of the largest candidates.
- `prompts/prompts.jsonl`: the full requests of a random sample of candidates.

Each package has `name` (`owner--repository`), `repo` (clone URL), `ref` (the commit that was parsed and classified), `branch`, `licence` (SPDX), `licence_family`, `toolchain`, `mathlib`, `stars`, `archived`, `trusted` (always false), `include` and `exclude` (path globs), `decls` (declarations source extraction would store), `authored_decls` (every declaration written in source), `classified`, `category`, `area`, `score` and `reason`. The registry reader of the index build keeps the fields it does not know in `extra`.

## Costs

The figures come from one full run on 2026-12-15 and one incremental run the same evening, on one workstation. No request was sent to a language model. M marks a measurement, E an estimate.

### First crawl and one day

| | first crawl | one day |
|---|---|---|
| `list` | 27 min, 437 search requests, 35,886 repositories (M) | 3 min, 54 requests, 3,423 repositories (M) |
| `probe` | 20 min, 17,255 repositories, 4 queries in flight (M) | about 2 min for about 1,500 repositories (E) |
| `sources` | about 50 min, 12,528 repositories, 16 jobs, 4.2 a second (M) | about 4 min for about 950 repositories (E); 122 took 61 s (M) |
| `classify` | about 70 min, 10,864 requests, 8 in flight at about 3 s each (E) | at most 6 min, at most 950 requests (E) |
| `report` | 20 s, 0.45 GB of memory (M) | the same |
| cache | 152 MB (M) | about 3 MB more (E) |
| clones, deleted after parsing | median 0.4 MB, 99th percentile 126 MB, largest 6.2 GB; at worst 26 GB with 16 jobs (M) | the same |
| clones, with `--keep` | 104 GB for all parsed, 64 GB for the candidates (M) | about 1.3 GB more (E) |
| Lean sources of the candidates | 51 GB before classification (M) | about 1 GB more (E) |
| memory of `sources` | 1.1 to 3.5 GB with 16 jobs (M) | the same |
| classification | $2.4 standard, $1.0 batch (E) | at most $0.21 standard, $0.09 batch (E) |

GitHub rate limits were never reached: the listing is limited by the latency of each request, about 3 s through `gh`, not by the 30 searches a minute. Classification is priced with 1,116 prompt tokens and 394 cached instruction tokens per request, counted on 50 saved prompts with a similar tokenizer, and 90 answer tokens. The daily estimates multiply measured rates by the daily counts in [Daily inflow](#daily-inflow).

### Funnel

| stage | left | removed |
|---|---|---|
| listed | 35,886 | |
| metadata | 17,255 | no licence 16,652; `NOASSERTION` 1,738; too small 235; registered 6 |
| probe | 12,528 | no root toolchain 4,091; older than v4.9 298; Lean 3 233; unrecognised toolchain 56; copies 49 |
| sources | 10,864 | fewer than 25 declarations 1,244; generated 330; more than 20,000 files 56; copies 34 |

The 10,864 candidates hold 42.8 million declarations that source extraction would store (53.5 million written in source), and 19.4 million with the default cap of 10,000 per repository. The median candidate has 386; the largest tenth of candidates holds 79% of all declarations.

### Cost per declaration

Each selected declaration costs an informalization and a reader entry.

| item | per 1,000 declarations | basis |
|---|---|---|
| informalization | $0.70 | E: a projection from measured prompt sizes with assumed answer and reasoning lengths |
| reader entry | $1.04 | M: 100 random declarations, low reasoning effort, cheapest-price routing |
| total | $1.74 | |

### Volume by stars and cap

All candidates, before classification, at $1.74 per 1,000 declarations:

| `min_stars` | candidates | declarations | cap 10,000 | cap 5,000 |
|---|---|---|---|---|
| 0 | 10,864 | 42.8M ($74.5k) | 19.4M ($33.8k) | 13.9M ($24.2k) |
| 1 | 5,041 | 28.1M ($49.0k) | 11.3M ($19.7k) | 7.9M ($13.7k) |
| 2 | 2,079 | 15.4M ($26.8k) | 5.5M ($9.6k) | 3.7M ($6.5k) |
| 5 | 886 | 8.1M ($14.1k) | 2.6M ($4.5k) | 1.7M ($3.0k) |

| `declaration_cap` at 0 stars | declarations | repositories over the cap |
|---|---|---|
| 2,000 | 8.4M | 2,464 |
| 5,000 | 13.9M | 1,424 |
| 10,000 | 19.4M | 854 |
| 20,000 | 25.3M | 444 |
| 50,000 | 33.2M | 158 |
| none | 42.8M | 0 |

### Generated share and other thresholds

| setting | candidates | declarations | cap 10,000 |
|---|---|---|---|
| defaults | 10,864 | 42.8M | 19.4M |
| `generated_share` 0.6 | 10,694 | 37.6M | 18.3M |
| `generated_share` 0.5 | 10,623 | 35.5M | 17.9M |
| `min_toolchain_minor` 20 | 10,319 | 42.1M | 18.9M |
| `min_declarations` 100 | 8,518 | 42.7M | 19.3M |
| `min_toolchain_minor` 0 or `min_size_kilobytes` 0 | 10,864 | 42.8M | 19.4M |

### Daily inflow

New candidates per day, averaged over the repositories created in the 30 days before the run, with their stars on the day of the run:

| `min_stars` | repositories a day | declarations | cap 10,000 | cap 5,000 |
|---|---|---|---|---|
| 0 | 157 | 546k ($950) | 247k ($429) | 176k ($307) |
| 1 | 47 | 256k ($445) | 93k ($162) | 66k ($114) |
| 2 | 9.2 | 128k ($223) | 31k ($54) | 20k ($35) |
| 5 | 2.1 | 43k ($74) | 12k ($20) | 7k ($12) |

Over the last 7 days the rate at 0 stars was higher: 227 candidates and 936,000 declarations a day. Of the repositories pushed in the 24 hours before the run, 2,615 were listed, 1,513 passed the metadata filters and 947 were candidates.

### Not measured

- Classification: no request was sent, so the accuracy of the verdicts, the length of the answers, whether the model spends reasoning tokens, prompt caching and the batch route are unknown. `classify` sends standard requests; the batch price in the estimate needs a batch route.
- Token counts come from a similar tokenizer, not the model's own.
- The informalization price is a projection, not a measured run.
- The time `classify` takes.
- How many new declarations already indexed repositories add each day; the daily figures count new repositories only.
- Stars grow after a repository is listed, so the daily inflow at a star threshold is a lower bound.
- Copies are detected by directory and module names only, not by comparing declaration names with indexed packages.

## Open choices

### Stars and cap

`min_stars` and `declaration_cap` decide most of the cost. At the defaults (0 stars, cap 10,000) the first index holds up to 19.4 million declarations ($33.8k) and grows by about 247,000 a day ($429). At 2 stars and a cap of 5,000 it holds up to 3.7 million ($6.5k) and grows by about 20,000 a day ($35). Both are upper bounds: classification has not removed anything yet. The cap only shapes the estimate today: the registry lists whole repositories, so enforcing it needs the index build to stop at the cap.

### Copyleft

Copyleft licences are accepted by default. Adding `"GPL"`, `"MPL"`, `"EPL"`, `"EUPL"` and `"-SA"` to `excluded_licence_markers` drops all of them: 274 candidates and 0.51 million declarations under the cap of 10,000 (0.73 million without it), 86 of them at 2 stars or more. They are GPL-3.0 154, AGPL-3.0 77, GPL-2.0 10, MPL-2.0 8, CC-BY-SA-4.0 8, LGPL-3.0 8, LGPL-2.1 6, EPL-2.0 2 and EUPL-1.2 1.

### Nested projects

Repositories whose Lake project lies in a subdirectory are rejected as `no-root-toolchain`: 4,091 of them. In a random sample of 100 (99 could be fetched), 86 held a nested Lake project: 71 with the shallowest one directory down (56 of those with exactly one project), and 23 with several projects. Supporting them needs the probe to find nested toolchains and the registry to set a module root per package. No setting controls this yet.

### Courses and benchmarks

`index_categories` (default `library`, `formalization`, `software`) leaves out `course`, `benchmark`, `generated`, `toy` and `copy`, and `min_quality` (default 3) leaves out answers below 3. How many candidates fall in each category is unknown until `classify` runs; `report` then counts them as `declined-<category>`.

## Tests

```
pytest tests/extract/discovery
```

The tests of a real fetch and parse are skipped when `lean_source_parser` is not installed.
