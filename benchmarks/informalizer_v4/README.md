# Informalizer V4 benchmark

Measures how often each informalizer arm (input route, model, reasoning effort, group size) describes a Mathlib declaration wrongly, and what it costs. [DESIGN.md](DESIGN.md) gives the statistics, tiers, grading and spending rules.

This file is the runbook. Each step gives the commands, the result to expect and the signs of failure. Commands that only count or check (`fixture`, `sample`, `dry-run`, `estimate`, `analyze`, `report`, `audit`, `review-export`, `review-fold`, `stats`, `seeds`) send no request. `generate` and `grade` send paid requests and refuse to start until every check in [step 4](#4-pilot-confirm-and-launch) passes.

## 1. Prerequisites

- A Linux or macOS shell (WSL 2 works), git, [uv](https://docs.astral.sh/uv/), a Rust toolchain (`cargo`) for the parser bindings, and [elan](https://github.com/leanprover/elan).
- A Mathlib checkout at the commit to extract, with its build in place (`lake exe cache get` in the checkout downloads it; nothing needs compiling). The figures quoted below are for Mathlib commit `aae61ae` with Lean v4.32.0.
- About 10 GB of free memory for the Lean steps, 5 GB of disk for the inputs, and about 0.5 GB per arm in each run root. A run root is the directory a run writes to (`--run-root`); it keeps a working copy of the input database for each arm.
- For paid steps: an OpenRouter key, used by the DeepSeek arms and by both grading stages, and the Codex command-line tool on `PATH` and signed in (`codex login`), used by the Terra arms. Terra runs through a subscription plan; check the plan's terms on automated use before those arms run.

Keep keys in environment variables of the shell that runs the commands, never in a file. Nothing in the benchmark reads a key from a file, and none is written to a run root. Read the key without echoing it or leaving it in the shell history:

```sh
read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY
```

### 1.1 Install

Check out the commit to run, then install from the repository root:

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -e . pytest pytest-asyncio tokenizers huggingface_hub
uv pip install ./src/lean_explore/parser/crates/lean-source-py
hf download Qwen/Qwen3-Embedding-0.6B tokenizer.json
python -m pytest -q benchmarks/informalizer_v4/tests
```

Expected: the second install compiles the parser bindings with `cargo`, which takes a few minutes; `hf download` prints a path in the Hugging Face cache; the tests end with `107 passed`. The benchmark counts tokens with that cached tokenizer and never downloads it.

Failure: a `maturin` or `cargo` error means the Rust toolchain is missing. A later warning `Tokenizer Qwen/Qwen3-Embedding-0.6B unavailable` means the tokenizer is not cached; commands then count 3.2 characters per token and the estimates are rougher.

### 1.2 Configuration

The configuration is committed in `benchmarks/informalizer_v4/config/`:

| file | contents |
|---|---|
| `arms.json` | generation models, output caps per declaration and effort, provider pins, and the arm matrix (21 arms) |
| `assumptions.json` | output and reasoning tokens assumed per declaration and per grading request, until a pilot measures them |
| `grading.json` | the two grading stages, their output caps and provider pins, votes, audit share and packet limits |
| `prices.json` | dollars per million tokens, billing type and the confirmation status |
| `tiers.json` | the target, the population, the three tiers and the pilot's default arms |
| `tiers.fixture.json` | the same tiers at fixture scale |

```sh
ls benchmarks/informalizer_v4/config
```

Expected: the six files above. Failure: a command that stops with `lacks grading.json, prices.json` names the files that are missing.

## 2. Build the inputs from Mathlib

The benchmark compares two input routes. The parser route takes each statement from the source parser; the exact route takes it from the statements Lean exports from the Mathlib build.

Run every command of this step in one shell, with the virtual environment active, starting from the repository root. Set the paths first:

```sh
REPO=$PWD
MATHLIB=/path/to/mathlib4      # the Mathlib checkout, with its build
W=/path/to/inputs              # a work directory outside the repository
TOOLCHAIN=$(cut -d: -f2 "$MATHLIB/lean-toolchain")
mkdir -p "$W"
```

### 2.1 Package sources

The parse step reads each package from `lean/<package>/source` below the directory it runs in, and each has to be a git checkout. Link Mathlib and Batteries from the Mathlib checkout, and clone core from the Lean repository at the tag of Mathlib's toolchain:

```sh
P=$W/lean
mkdir -p "$P/mathlib" "$P/batteries" "$P/lean"
ln -sfn "$MATHLIB" "$P/mathlib/source"
ln -sfn "$MATHLIB/.lake/packages/batteries" "$P/batteries/source"
git clone --quiet --depth 1 --branch "$TOOLCHAIN" https://github.com/leanprover/lean4 "$P/lean/source"
ls "$P/lean/source/src/Init.lean" "$P/batteries/source/Batteries.lean" "$P/mathlib/source/Mathlib.lean"
```

Expected: `git clone` notes that the checkout is a detached HEAD, and `ls` lists the three files. Failure: `Remote branch ... not found` means the toolchain tag is spelled differently; check `$MATHLIB/lean-toolchain`.

### 2.2 Export the exact statements (about 20 minutes, 9 GB)

```sh
cd "$MATHLIB"
python -m lean_explore.extract.environment.scopes . "$W/mathlib-scopes.jsonl" Mathlib
lake env lean --run "$REPO/lean/ExportStatements.lean" "$W/mathlib.jsonl" Mathlib --scopes "$W/mathlib-scopes.jsonl"
cd "$REPO"
```

Expected: the export's last line on standard error starts `ExportStatements: 566371 constants from 8265 modules` and reports `796 repeated names left out` (at `aae61ae`). `$W/mathlib.jsonl` is the exact route's input and the graders' reference.

Failure: an error about a missing `.olean` file means the build is incomplete; run `lake exe cache get` in the checkout and export again.

### 2.3 Parse both routes (about 5 minutes and 6 GB each)

```sh
cd "$W"
LEAN_EXPLORE_DATA_DIR=$W/parser python -m lean_explore.extract --parse-docs
LEAN_EXPLORE_DATA_DIR=$W/exact python -m lean_explore.extract --parse-docs --statement-export mathlib="$W/mathlib.jsonl"
cd "$REPO"
PARSER_DB=$(ls "$W"/parser/*/lean_explore.db | tail -n 1)
EXACT_DB=$(ls "$W"/exact/*/lean_explore.db | tail -n 1)
```

Expected: each run ends with `Pipeline completed successfully!`. At `aae61ae` the parser run logs `Parsed 8265 source files into 264887 declarations` for Mathlib, and the exact run logs `Fallback to reconstructed statements: 0 rows from 0 modules` and `Parsed 8265 source files into 304125 declarations`. The warnings `No sources found for physlean` (and for `flt`, `formal-conjectures` and `cslib`) are expected: those packages are not part of the benchmark.

Failure: `No sources found for mathlib` followed by `No declarations extracted from any package workspace` means the parse did not run in `$W`, or `$W/lean` is not laid out as in step 2.1. A `STALE BUILD` warning, or fallback rows above zero, means part of the build does not match the checkout. Those declarations keep parser-route statements on the exact route; the benchmark records each declaration's route, so the run can go on. Include the warning in the results sent back.

### 2.4 Label the parser-route inputs (about 10 minutes, 10 GB)

A comparison of the parser route's statements with the ones Lean elaborates says which parser-route inputs are wrong. It runs on the same code as the parser database, so repeat it whenever that code changes:

```sh
V=$REPO/src/lean_explore/parser/validation
cd "$MATHLIB"
lake env lean --run "$V/DumpStatements.lean" "$W/statements.jsonl" Mathlib Mathlib 12 "$W/other-names.txt"
cd "$REPO"
python "$V/compare_statements.py" contexts "$P" "$W/contexts" --known-names "$W/other-names.txt"
python "$V/compare_statements.py" compare "$W/statements.jsonl" "$W/compare" --contexts "$W/contexts"
FINDINGS=$W/compare/mismatches
ls "$FINDINGS" | head
```

Expected: the dump's first line on standard error reads `DumpStatements: 567167 constants, 80 with errors` at `aae61ae`; the compare stage writes `$W/compare/metrics.json` and one JSON Lines file per category in `$FINDINGS`, seven in all, `lean-additions.jsonl` among them. At `aae61ae` the metrics count 262,565 declarations: 249,111 exact, 4,384 mismatched and 9,070 Lean additions.

Failure: an empty or missing `$FINDINGS`.

### 2.5 Command prefix

```sh
B="python -m benchmarks.informalizer_v4"
IN="--db parser=$PARSER_DB --db exact=$EXACT_DB --reference $W/mathlib.jsonl --input-status $FINDINGS"
```

The `main` arms need the current main branch's database as well (`--db main=FILE`). They run only when it is given, and no tier needs them.

## 3. Pilot: sample and dry run (no requests)

```sh
RUN="--run-root runs/pilot"
$B sample --tier pilot $IN $RUN
$B dry-run $IN $RUN
```

Expected: `sample` prints JSON with `"tier": "pilot"`, `"files": 26` and at least 700 graded declarations (712 at `aae61ae`), and freezes the sample in `runs/pilot/sample.json`. `dry-run` prints the token counter's name and the prices' date and status, then:

- a generation table with one row per arm, in launch order: `exact__deepseek-flash-1017__high__g8`, `exact__terra__none__g8`, `exact__terra__low__g8`, `exact__terra__high__g8`; its columns give requests, prompt, visible and reasoning tokens, and the dollars of each (at `aae61ae`, 112 requests describing 822 declarations per arm);
- a grading table, one row per stage and a total;
- the price entry charged to each account, with its billing type;
- the spending caps: per arm and per grading stage, its estimate, the reasoning share, the output cap, the largest request's reservation and the cap, then a `run` row;
- a last line `Overall cap $N. Plan id <16 hexadecimal digits>`.

Without `--arms`, `dry-run` plans the tier's list from `tiers.json`, and `generate` and `grade` later run the plan's arms in that order, so DeepSeek at high effort sends the first paid requests. To run it alone first, add `--arms exact__deepseek-flash-1017__high__g8` to `dry-run`, `generate` and `grade`, then plan the rest with a new dry run without `--arms`. In a run root that already holds generated arms, include those arms in every new dry run; `dry-run` refuses a list that leaves one out.

Failure: exit status 2 and a line starting `Stopped:` that names the problem.

### What the estimate assumes

Until a pilot measures them, output tokens come from `config/assumptions.json`:

| model | effort | visible tokens per declaration | reasoning tokens per declaration | request overhead |
|---|---|---|---|---|
| DeepSeek Flash 1017 | none | 180 | 0 | 0 |
| DeepSeek Flash 1017 | low, high | 180 | 1,400 | 0 |
| Terra | none | 180 | 0 | 3,000 tokens per request |
| Terra | low | 180 | 300 | 3,000 tokens per request |
| Terra | high | 180 | 2,000 | 3,000 tokens per request |

The DeepSeek figure was measured on a sample of Mathlib declarations, where reasoning did not get shorter at lower effort and was about three quarters of the bill. The Terra figures and the Codex request overhead (the tool's own context) are guesses. Each grading request is assumed to produce 220 visible and 700 reasoning tokens in the first pass and 350 and 2,500 in the reviewer, with 12% of descriptions flagged and 40% of reviews escalated. Reasoning tokens are priced as output tokens.

Every request carries an output cap that bounds reasoning and answer together. A generation request's cap is the group size times a cap per declaration: 1,024 tokens at effort none, 2,048 at Terra's low, 8,192 at Terra's high and 4,096 at DeepSeek's low and high. A first-pass grading request's cap is 8,192 tokens, and a review's is 16,384. OpenRouter receives the cap as `max_tokens`. Codex cannot limit a turn, so for Terra the cap is reserved but not enforced.

## 4. Pilot: confirm and launch

1. Check each price in `config/prices.json` against the provider's current page, update `as_of` and `source`, and set `"status": "confirmed"`.
2. Run `$B dry-run $IN $RUN` again. The prices are part of the plan, so it prints a new plan id.
3. Export the key and the confirmation, then launch:

```sh
read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY
export INFORMALIZER_BENCH_CONFIRM=<plan id printed by the last dry run>
$B generate $IN $RUN
$B grade $IN $RUN
```

Before anything is sent, a paid command checks that:

- `prices.json` is confirmed;
- `plan.json` matches the current sample, configuration, prices, databases and reference;
- `INFORMALIZER_BENCH_CONFIRM` equals the plan id;
- every account has a finite cap;
- every OpenRouter role has an output cap and a provider pin;
- `OPENROUTER_API_KEY` is set.

A failed check stops the command with exit status 2 and a `Stopped:` line, and nothing is sent.

Expected: `generate` prints one JSON summary per arm, with `"stopped_by": null`, `described_targets` equal or close to `targets`, and few `failed_calls`. `grade` prints the number of items, flagged items and audited items, and an empty `skipped_incomplete_arms`.

Failure: a summary whose `stopped_by` is set means a cap, a refused request or a response from an unpinned provider stopped that arm; see [Resume](#resume). An arm stopped part way is not graded until it finishes.

### Analyze, report and audit

```sh
$B analyze $IN $RUN
$B report $IN $RUN
$B audit $IN $RUN
```

Expected: `report` prints `Report written to runs/pilot/report.md`; `audit` prints JSON with `"ok": true` after recomputing the sample, the prompts, each arm's generation, the grading and the analysis from the saved evidence, without sending anything. Failure: `audit` exits with status 1 and prints the check that differs.

### Re-estimate the next tiers from the pilot

```sh
$B estimate $IN --arms <arms to estimate, comma-separated> --measured-from runs/pilot --out runs/pilot-estimate
cp runs/pilot-estimate/assumptions-measured.json benchmarks/informalizer_v4/config/assumptions.json
```

`estimate` reads the pilot's journals and writes `assumptions-measured.json`, a copy of `assumptions.json` with the measured visible and reasoning tokens per generated declaration for each model and effort, the request overhead (the provider's prompt tokens per request less the same prompts counted here, never below zero), the tokens per grading request, and the flag and escalation rates. It then estimates every tier from those figures. Arms the pilot did not finish are left out. Copying the file over `config/assumptions.json` makes the next dry runs use it; the change goes into the results sent back.

Expected: a table of the measured figures beside the assumed ones, then generation and grading tables for each tier, measured on the inputs and projected to all of Mathlib; `runs/pilot-estimate/estimate-tiers.json` holds the same figures. Counting the certification tier's prompts takes a while, since it runs production offline on about 250,000 declarations for each input route and group size: at `aae61ae`, the four pilot arms, which share one route and group size, take about 12 minutes and 7.6 GB of memory.

## 5. Screening

```sh
RUN="--run-root runs/screening --arms <arms kept after the pilot, comma-separated>"
$B sample --tier screening $IN $RUN
$B dry-run $IN $RUN
```

Then confirm and launch as in step 4, with the new plan id. Screening has no default arm list: without `--arms`, it would plan every arm whose database is given, so always name the arms. It fixes 800 wrong-input, 200 additions and 1,000 exact-input declarations, so it needs `--input-status`. `--through N` limits generation and grading to the first `N` graded declarations of the sample, for spending in stages; give the same `--through` to `dry-run`, `generate` and `grade`.

## 6. Certification

```sh
RUN="--run-root runs/certification --arms <arm to certify>"
$B sample --tier certification $IN $RUN
$B dry-run $IN $RUN --through 32188
```

The certification plan looks at the results twice: at 32,188 graded declarations and at 57,737. For the first look, confirm and launch as in step 4 with the same `--through 32188` on `generate` and `grade`, then analyze and report. Continue to 57,737 declarations, with a new dry run without `--through`, only when the report's status for the arm is `continue`.

## Resume

A run that stops part way keeps everything it journaled. To resume it, run `dry-run` again on the same run root, export the new plan id as `INFORMALIZER_BENCH_CONFIRM`, and run the same `generate` or `grade` again. Answers already in the journals are reused at no cost; only the missing requests are sent. A request that started and never finished is charged its full reservation.

- A cap stopped the run (`SpendCapReached` in `stopped_by` or in the `Stopped:` line): run the new dry run with a larger `--cap-headroom` (default 1.5).
- The process was interrupted, or the connection dropped: resume as above. Transient provider errors (rate limits, server errors, timeouts) are retried with backoff and do not count against a prompt's attempts.
- `ProviderMismatch`: a response came from a provider other than the pinned one. Its answer was discarded and its cost recorded. Report it rather than changing the pin.
- `SpendBoundBroken`: a request cost more than it reserved, which only a wrong price or a provider that ignores the output cap can cause. Report it before resuming.
- `.paid-run.lock exists`: another command is running on the same run root. Remove the file only after checking that no benchmark process is running.

## Results

Everything lands in the run root:

| path | contents |
|---|---|
| `sample.json` | the frozen sample |
| `estimate.json`, `plan.json` | the last dry run's estimate, caps and plan id |
| `run_mode.json` | whether the run root is paid or offline |
| `generation/<arm>/` | the journal (`journal.jsonl`, `prompts.jsonl`), descriptions, diagnostics and `summary.json`; `work/` holds a working copy of the database |
| `grading/` | items, assignments, outcomes and one journal per stage |
| `analysis.json`, `report.md` | per-arm results, comparisons and costs |
| `audit.json` | the offline recomputation |

### Reading the report

`report.md` opens with the tier, the sample's digest, the target (at most 0.01% wrong at 95% confidence) and the prices' date and status. An `Incomplete arms` section lists arms whose generation stopped; they are left out of every table.

The arm table gives, per arm:

- the graded declarations, and the wrong, incomplete and unresolved or undescribed counts;
- the wrong rate and its exact 95% upper bound;
- the file-bootstrap bound, for samples of whole files;
- the weighted figures, for tiers with fixed input labels;
- the error upper bound that the status certifies against, and the bound allowing for first-pass misses;
- the status;
- dollars per 1,000 descriptions, the reasoning share and the projection for all of Mathlib.

The status reads `futile: the target is ruled out` on any tier once 500 declarations are graded and the target is excluded. Otherwise it reads `within target` or `not ruled out` on the pilot and screening, and `continue`, `certified at N`, `cannot certify` or `undecided: the unresolved items decide it` on certification. `no data` means nothing was graded.

Later sections compare wrong inputs with wrong descriptions, list the arms no other arm beats on both wrong rate and cost, test whether reasoning matters less with exact inputs, and give the graders' recall on the seeded gold errors and the grading cost.

A pilot of 26 files can rule an arm out and measure costs, but it cannot show a wrong rate as low as the target; see DESIGN.md.

### What to send back

```sh
git rev-parse HEAD > runs/commit.txt
git diff -- benchmarks/informalizer_v4/config > runs/config.diff
tar --exclude='*/work' --exclude='*/dry-run' --exclude='*/scratch' -czf results.tar.gz runs
```

Send `results.tar.gz`, together with the terminal output of each command and any `STALE BUILD` or fallback count from step 2.3. The archive holds every run root except the working databases, as well as the estimate directories, the commit and any change to the configuration. It holds prompts and descriptions and no key.

## Offline fixture

The fixture builds three small databases, a stand-in reference and stand-in labels from a few Mathlib source files, without Lean, and runs the whole flow with the offline provider. Its grades exercise the flow and measure nothing.

```sh
F=fixture-out
$B fixture --mathlib "$MATHLIB" --out $F
FIX="--tiers benchmarks/informalizer_v4/config/tiers.fixture.json --db parser=$F/parser.db --db exact=$F/exact.db --db main=$F/main.db --reference $F/reference.jsonl --input-status $F/input-status.jsonl --run-root runs/fixture"
$B sample --tier screening $FIX
$B dry-run $FIX
$B generate --provider-override fake $FIX
$B grade --provider-override fake $FIX
$B analyze $FIX && $B report $FIX && $B audit $FIX
```

Offline runs and paid runs never share a run root.
