# GitHub discovery

Discovery finds Lean 4 repositories on GitHub that are worth indexing and writes them as a package registry for the index build. Indexing a declaration costs language model requests, and most public Lean repositories are toys, copies, unlicensed or generated in bulk. Discovery therefore removes as many repositories as it can with free checks first, asks a language model to classify only what is left, and selects only the repositories the model judges worth indexing, within fixed limits on how much one run may add.

The crawl runs unattended against repositories nobody has reviewed. Nothing from a crawled repository is built or run, and everything a repository controls is treated as hostile input; see [Safety](#safety). Lakefiles execute code, so never run Lake or any build on a discovered repository.

## Requirements

- `gh`, authenticated (`gh auth status`). Discovery only reads: REST GET requests and GraphQL queries. Set `LEAN_EXPLORE_GH` to the path of another `gh` executable.
- `git` 2.29 or later, for repositories in the SHA-256 object format.
- `lean_source_parser`, built with maturin from `src/lean_explore/parser/crates/lean-source-py`.
- For classification only: `OPENROUTER_API_KEY`, and a model and its prices in the settings file.

## Run a first crawl

Write a settings file (see [Settings](#settings)), then run the stages in order. Each stage reads and writes the SQLite cache in `--state-directory` (default `discovery` under the configured data directory), and saves each result as it arrives, so an interrupted stage resumes where it stopped.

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

One report adds at most `new_declaration_budget` declarations of new packages to the registry, so with the default budget a first crawl fills the registry over many reports. Raise the budget for the first crawl once you have read the estimate and accept its cost.

## Run a daily update

Run the same commands once a day. `list` then lists only repositories pushed since the day before the previous listing, `probe` asks again only about repositories whose push date changed, `sources` parses only new head commits, and `classify` sends only prompts whose fingerprint changed or whose verdict is due for a refresh.

Run `list --full` about once a week. Incremental runs refresh stars only for repositories that were pushed. A repository is forgotten only after two consecutive complete full listings did not return it.

Every command exits with a non-zero status when its result cannot be trusted: a listing that GitHub answered incompletely, a stage that stopped early, in which nothing succeeded or too many repositories failed, or a report that kept the previous registry. Stop the daily job at the first failing command.

Only one command at a time can use a state directory; a second one exits with an error at once. To spend carefully, repeat `sources` or `classify` with `--limit`: it counts only the repositories that are due, so each run goes on where the last one stopped.

## Stages

| stage | requests | a cached result is reused while |
|---|---|---|
| `list` | REST search, 100 results a page | the same run is resumed |
| `probe` | GraphQL, 25 repositories a query | the push date is unchanged |
| `sources` | blobless git fetch of the head commit | the head commit is unchanged |
| `classify` | one chat completion per candidate (paid) | the fingerprint is unchanged and the verdict is not due for a refresh |
| `report` | none | always recomputed |

`list` searches `search_query` (default `language:Lean`; `language:"Lean 4"` matches nothing). GitHub returns at most 1,000 results per search and allows 30 searches a minute, so the planner halves the creation-time range of a query until each part has at most 1,000 results, and splits by repository size when one second holds too many. Search leaves forks out. A page GitHub marks incomplete is asked for again and never cached. The listing fails, and changes nothing, when a page stays incomplete or when the repositories returned fall short of the count GitHub reported by more than `listing_tolerance`. An interrupted listing that is started again within a day resumes: it covers the same time range and reads the pages it already has from the cache. `--pushed-since` with a date later than the next automatic listing would start at leaves pushes unlisted, so it does not move the date that listing starts at.

`probe` reads, for each repository, the head commit, the root directory listing, `lean-toolchain`, `lake-manifest.json`, `lakefile.toml`, `lakefile.lean` and the README, and derives the toolchain, the Mathlib dependency and its revision, and a README excerpt. Lakefiles and READMEs are cut to a length before they are searched, and a manifest that is too long or malformed counts as naming no dependency. A query that a repository may have caused to fail is split in two until that repository is alone. A repository is recorded as unreachable only when GitHub answers that this one repository does not exist; a failed request, or a node GitHub could not read in full, is a failure, never a cached answer.

`sources` fetches the head commit that `probe` recorded, trees only (`--depth 1 --filter=blob:none`). It reads the file listing with sizes, stops at the limits described under [Safety](#safety), downloads the blobs of the `.lean` files outside vendored directories, and writes them itself; git never checks anything out. The build-free parser reads them in a child process, in chunks of at most 100 files and 4 MB. The summary keeps counts, file counts per directory and a sample of statements, and the clone is deleted. A commit refused by a limit is tried again once one of the limits is raised.

`classify` sends one prompt per candidate: the instructions in `classify/prompt.txt`, then one delimited block with the repository's description, topics, licence, toolchain, Mathlib dependency, file and declaration counts, a README excerpt and a sample of declaration statements, then stars, forks and dates. The model answers with one JSON object: category, area, quality from 1 to 5, whether to index, and a one-line reason. One answer may take `max_answer_tokens` tokens; a reasoning model needs room for its reasoning as well. An invalid answer is returned to the model with the error, at most twice. Each verdict is saved when it arrives.

The fingerprint of a verdict covers the instructions, the model, the commit, and everything in the prompt but stars, forks and dates. A new star does not trigger a new request; a push, a new model or a changed instruction does. A verdict applies only to the commit it was given for: after a push the repository is `not-classified` until `classify` has judged the new commit, and a package already in the registry keeps its previous entry until then. Verdicts are refreshed after `reclassify_after_days` plus a number of days below `reclassify_spread_days` that is fixed per repository, so the verdicts of a first crawl do not all come due on one day.

## Failures and retries

A request, fetch or parse that fails is recorded against its repository with the reason, the number of attempts and the time of the next attempt. It is never stored as a result, and it never stops the stage for the other repositories.

- The next attempt on the same input (the same push date, commit or prompt) waits `retry_backoff_hours`, doubled after each further failure, at most 30 days.
- After `max_attempts` failures on the same input the repository is parked, and `report` counts it as `gave-up-<reason>`. A new push starts afresh, without a wait. So does another model, another instruction or another `max_answer_tokens` for `classify`.
- A failure known to come from outside the repository is never recorded against it: no connection, a busy service, a refused account or an exhausted credit, a missing parser, a full disk or a file this machine may not open. The next run tries again at once.
- When 15 repositories in a row fail for the first time or for such a reason, the stage stops and exits with an error. None of those failures counts as an attempt, but the repositories are noted: the next run tries them again, and they do not stop it a second time.
- When 5 answers in a row are invalid, `classify` stops and exits with an error, since each was paid for. These failures are recorded, so the next run asks about other repositories first.
- A run in which nothing succeeded exits with an error. Its failures count as attempts, so that one repository cannot fail every run for ever, but the next run does not wait for the backoff.
- A run in which at least 10 repositories and more than `max_stage_failure_share` of them failed exits with an error after saving everything that succeeded.

`gh` commands time out after 60 seconds and are tried three times.

## Safety

Git. Every git command on a discovered repository goes through one runner (`sources/git_runner.py`):

- The global and system git configuration are not read, and the environment holds only `PATH`, temporary-directory and proxy variables. API keys and tokens of the calling process are not passed on.
- Only the `https` transport is allowed. Hooks, the file system monitor, credential helpers, prompts, submodule recursion, LFS filters, lazy fetching of missing objects and background maintenance are off.
- Addresses and revisions are validated (`https://github.com/<owner>/<name>`, a full commit hash) and passed after `--`.
- Each command has a time limit, `git_timeout_seconds`, after which its whole process group is killed. A fetch that grows the clone past its byte limit is killed the same way.

Sources. The file listing is read as a stream and abandoned after `max_tree_paths` paths or `max_listing_bytes` bytes. Symbolic links and submodules are never fetched; a directory whose name ends in `.lean` is a directory. Blob sizes are checked before any blob is downloaded: a file over `max_file_bytes`, more than `max_lean_files` files or more than `max_source_bytes` in total refuses the commit, as does a repository GitHub reports as larger than `max_size_kilobytes`. Files are written into a new directory with exclusive, no-follow opens, and every file handed to the parser must be a regular file that resolves inside that directory.

Isolation. Whatever the files of one repository contain, only that repository can fail for it. Patterns that search its text take linear time and the text is cut first, malformed files are ignored, and an unexpected error is recorded against the one repository that caused it.

Parser. The parser runs in a child process with a minimal environment and `parse_timeout_seconds`. A crash or a timeout is a recorded failure of that repository.

Prompt. Text a repository controls can try to instruct the model. Every such value is validated or cleaned before use: toolchains and revisions must match a strict pattern in full, descriptions, topics and statements are cut to a length and stripped of control characters and line breaks, and README lines are quoted. All of it is placed in one block whose markers carry a random token generated for the request and checked not to occur in the text, and the instructions state that nothing inside the block is an instruction. This lowers the risk; it does not remove it. The cost limits below hold whatever the model answers.

Cost limits. They are enforced in code, after the verdict:

- Every registry entry carries `max_declarations` (`declaration_cap`), the most declarations the index build may take from that package.
- One `report` adds at most `new_declaration_budget` declarations, counted after the cap, through packages that were not in the previous registry. New packages enter by stars; the rest are counted as `deferred-budget` and wait for a later report.
- A package already in the registry is limited by `max_declarations` alone: it may grow up to the cap without review and outside the budget.
- A new package with more than `review_declarations` declarations is not added. It is written to `held.json` and counted as `held-for-review` until its `owner/name` is listed in `approved_repositories`.

Published packages. Only a judgement removes a package from the registry: a filter or the model rejects it, its licence changes, or its repository is gone. While a stage has no result for the current commit, because it has not run or because it fails, the previous entry is carried over with the commit that was judged (only a lower `declaration_cap` changes it), and the package does not compete as a new one later. There is no limit on how long: the entry names a judged commit and costs nothing new, while removing it would delete a sound package over a failure. `report.json` and `summary.md` say for how many days each entry has been carried over, so that a person can look at old ones. A repository that is renamed counts as a new package under its new name.

Registry. `registry.json` is replaced in one step, and only by a healthy run. `report` keeps the previous file, says why and exits with a non-zero status when more than `max_not_probed_share` of the repositories have no probe, more than `max_not_parsed_share` are not parsed, more than `max_fetch_failed_share` failed to fetch or parse, or more than `max_selected_drop_share` of the previous packages would disappear. `report --allow-degraded` overrides this after a person has looked.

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
| metadata | `too-large` | larger than `max_size_kilobytes` | not fetched |
| metadata | `few-stars` | fewer than `min_stars` stars | little evidence of use |
| metadata | `unreadable-record` | the cached record of the listing is damaged | listed again by the next `list --full` |
| probe | `not-probed`, `probe-failed` | no probe since the last push, or the last request failed | counted, retried |
| probe | `unreachable` | GitHub answers that the repository does not exist | deleted or made private |
| probe | `lean3` | a Lean 3 toolchain, or `leanpkg.toml` without a lakefile | Lean 3 cannot be parsed |
| probe | `no-root-toolchain` | no `lean-toolchain` at the root | nested projects are not supported yet |
| probe | `toolchain-unrecognised` | a `lean-toolchain` whose whole content is not a Lean 4 release, nightly or `stable` | pull-request builds, private forks, arbitrary text |
| probe | `toolchain-old` | older than `v4.<min_toolchain_minor>` | old syntax and abandoned code |
| probe | `no-commit` | no head commit | an empty repository |
| sources | `not-parsed` | no summary of the head commit yet | `sources` has not run |
| sources | `fetch-failed`, `parse-crashed`, `parse-timeout`, `parse-failed`, `inspect-error` | git or the parser failed | retried with backoff |
| sources | `tree-too-large`, `file-too-large`, `sources-too-large` | a limit in [Safety](#safety) was reached | refused for this commit until a limit is raised |
| sources | `too-many-files` | more than `max_lean_files` Lean files | not parsed; almost always generated |
| sources | `copy-of-<package>` | at least `copy_share` of the Lean files lie where a registered package keeps its modules | a copy of an indexed package |
| sources | `generated` | at least 200 files and `generated_share` of file names numbered, or at least 1,000 declarations and `generated_share` of declaration names numbered; a name is numbered when it holds two consecutive digits | statements generated in bulk |
| sources | `few-declarations` | fewer than `min_declarations` declarations of the kinds source extraction stores | nothing worth indexing |
| classify | `not-classified` | no verdict on the current commit, model and instructions | `classify` has not run since |
| classify | `request-failed`, `answer-invalid` | the request failed, or the model never gave a valid answer | retried with backoff |
| classify | `declined-<category>` | the model answers not to index, a quality below `min_quality`, or a category outside `index_categories` | judged not worth indexing |
| classify | `held-for-review`, `deferred-budget` | a cost limit in [Safety](#safety) | waits for approval or a later report |
| classify | `invalid-entry` | the address or the commit is not of the expected form | cannot be fetched safely |

The root `lakefile.lean` and vendored directories (`.lake`, `lake-packages`, `_target`) are never parsed. Vendored directories are written as exclude globs.

A failure reason becomes `gave-up-<reason>` once the repository is parked.

A copy is recognised by position. The modules of a registered package are the files below `<source directory>/<Prefix>/` and the file `<Prefix>.lean` beside that directory; the package matches when those positions hold at least `copy_share` of the Lean files; a package with several module prefixes needs all of them. A directory that merely has a registered name somewhere else in the tree, such as `MyProject/Mathlib/`, is the project's own, and no path is excluded from a selected package because of its name. The summary stores file counts, not shares, so a change of `copy_share` or of the registered packages applies without parsing again. A repository that keeps most of its files in a top-level directory named like a registered package with one module prefix cannot be told from a copy by its layout, and is rejected.

## Settings

Put the settings in a JSON file and pass it with `--settings` or `LEAN_EXPLORE_DISCOVERY_SETTINGS`. A name that is not a setting, or a value of the wrong type, is an error when the command starts. `LEAN_EXPLORE_DISCOVERY_MODEL` overrides the model; the code names none. Prices are US dollars per million tokens.

```json
{
  "model": "<OpenRouter model identifier>",
  "prices": {"input": 0.0, "output": 0.0, "cached_input": 0.0},
  "min_stars": 2,
  "declaration_cap": 5000
}
```

| setting | default | effect |
|---|---|---|
| `search_query` | `language:Lean` | GitHub search qualifiers of the listing |
| `earliest_creation` | `2013-01-01` | first creation date a full listing covers |
| `listing_tolerance` | 0.02 | share of the results GitHub counts that a listing may fail to return |
| `excluded_licence_markers` | `["-NC", "-ND"]` | upper-case substrings of an SPDX identifier that rule a licence out |
| `min_stars` | 0 | fewest stars a repository needs, counted when it was last listed |
| `min_size_kilobytes` | 8 | smallest size GitHub reports for a repository |
| `max_size_kilobytes` | 4000000 | largest size GitHub reports for a repository |
| `min_toolchain_minor` | 9 | oldest Lean release accepted, as `v4.<minor>` |
| `min_declarations` | 25 | fewest declarations, of the kinds source extraction stores |
| `max_tree_paths` | 200000 | most paths read from a commit's file listing |
| `max_listing_bytes` | 32000000 | most bytes of that listing, and of the trees git downloads for it |
| `max_lean_files` | 20000 | repositories with more Lean files are not parsed |
| `max_file_bytes` | 2000000 | largest Lean file fetched |
| `max_source_bytes` | 300000000 | most bytes of Lean files fetched for one repository |
| `git_timeout_seconds` | 600 | time one git command may take |
| `parse_timeout_seconds` | 900 | time parsing one repository may take |
| `copy_share` | 0.5 | share of Lean files in a registered package's positions that marks a copy |
| `generated_share` | 0.8 | share of numbered file or declaration names that marks a large repository as generated |
| `max_attempts` | 4 | failures on one input after which a repository is parked |
| `retry_backoff_hours` | 12 | wait after the first failure, doubled after each further one |
| `max_stage_failure_share` | 0.2 | share of failed repositories above which a stage exits with an error |
| `declaration_cap` | 10000 | `max_declarations` of every registry entry |
| `new_declaration_budget` | 50000 | most declarations, after the cap, that one report adds through new packages; keep it at least as large as `declaration_cap` |
| `review_declarations` | 25000 | a new package with more declarations is held for review |
| `approved_repositories` | `[]` | `owner/name` of reviewed repositories that are never held |
| `max_not_probed_share` | 0.05 | share of repositories without a probe above which the registry is kept |
| `max_not_parsed_share` | 0.05 | the same for repositories not parsed yet |
| `max_fetch_failed_share` | 0.05 | the same for repositories whose fetch or parse failed |
| `max_selected_drop_share` | 0.2 | share of the previous registry's packages that may disappear |
| `readme_characters` | 1500 | length of the README excerpt in a prompt |
| `statement_samples` | 12 | number of declaration statements in a prompt |
| `statement_characters` | 240 | length limit of each statement |
| `index_categories` | `["library", "formalization", "software"]` | categories that may be selected |
| `min_quality` | 3 | lowest quality score that may be selected |
| `reclassify_after_days` | 30 | age after which a verdict is asked for again |
| `reclassify_spread_days` | 14 | days over which those refreshes are spread |
| `model` | none | OpenRouter model identifier; `classify` refuses to run without one |
| `max_answer_tokens` | 1000 | most tokens of one model answer, reasoning included |
| `prices` | all 0 | `input`, `output` and `cached_input` |
| `characters_per_token` | 3.2 | ratio used to estimate prompt tokens |
| `expected_output_tokens` | 90 | estimated answer length in tokens |

Command options: `--state-directory`, `--settings` and `--verbose` on every command; `list --full` or `list --pushed-since YYYY-MM-DD`; `probe --jobs` (default 4); `sources --jobs` (default 4), `--limit`, `--work-directory` and `--keep`; `classify --concurrency` (default 8) and `--limit`; `report --output-directory`, `--prompt-sample` (default 50) and `--allow-degraded`.

## Outputs

`report` writes to `<state>/report` or `--output-directory`, each file in one step:

- `registry.json`: the selected packages and those carried over, as a registry document `{"version": 1, "packages": [...]}`.
- `held.json`: selected packages held for review, in the same format.
- `candidates.json`: every repository that passed the free filters, in the same format, with its verdict when there is one. Never feed it to the index build: it has not been classified.
- `summary.md` and `report.json`: what happened to the registry, the funnel, the declaration volume with and without `declaration_cap`, the classification estimate, and a table of the largest candidates.
- `prompts/prompts.jsonl`: the full requests of a random sample of candidates.

Each package has `name` (`owner--repository`), `repo` (clone URL), `ref` (the commit that was parsed and classified), `branch`, `licence` (SPDX), `licence_family`, `toolchain`, `mathlib`, `stars`, `archived`, `trusted` (always false), `include` (at most 64 path globs, or `**/*.lean` when more would be needed) and `exclude` (path globs), `declarations` (declarations source extraction would store), `authored_declarations` (every declaration written in source), `max_declarations`, `classified`, `category`, `area`, `score` and `reason`.

A consumer of the registry must enforce `max_declarations` itself; discovery only writes it.

## Estimating cost

Discovery reports volumes, not a budget. To estimate what a registry costs to index:

1. Run the stages up to the first `report`. `summary.md` gives the number of candidates and their declarations, in total and with at most `declaration_cap` per repository. Both are upper bounds, since classification removes candidates.
2. Multiply the capped figure by your own cost of indexing one declaration. Lower it by raising `min_stars` or lowering `declaration_cap`, and run `report` again; it needs no network.
3. The same summary estimates classification from the saved prompts: requests, input and output tokens, and dollars at the `prices` in your settings. Token counts are estimated from `characters_per_token` and `expected_output_tokens`.
4. For the daily cost, compare the selected declarations of consecutive reports. `new_declaration_budget` bounds what new packages add in one report. It does not bound packages already in the registry: each can grow up to `declaration_cap`.

## Code layout

| Package | Contents |
| --- | --- |
| `github/` | `gh` client, partitioned search, the `list` and `probe` stages |
| `sources/` | hardened git, fetching without a checkout, the parse worker, the `sources` stage |
| `selection/` | filters, and the funnel that counts what each one removes |
| `classify/` | instructions, prompt and answer format, the `classify` stage |
| `report/` | declaration limits, registry entries, the `report` stage |
| `storage/` | SQLite cache, failures and retries, atomic writes |

Each package imports only from the ones above it, `storage/` and the modules at the top level, and exports its public names.

The stages pass typed records on. `records.py` defines those of a repository: `ListedRepository`, `Probe` and `SourceSummary`. `candidates.py` groups them into `ProbedRepository` and `Candidate`, for repositories that passed the filters so far. JSON becomes such a record where it enters: the answers of GitHub in `github/`, the answer of the parse worker in `sources/`, that of the model in `classify/`, and a previous `registry.json` in `report/registry.py`. Each stage names its type once, in `PROBES`, `SOURCES` or `CLASSIFICATIONS`, through which the cache reads and writes its results. A cached result that does not match its type counts as no result, so the stage works on that repository again.

## Tests

```
pytest tests/extract/discovery
```

The tests use local git repositories, a stand-in parse worker and stub clients, and need no network. The tests of the real parser are skipped when `lean_source_parser` is not installed.
