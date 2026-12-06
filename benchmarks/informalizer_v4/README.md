# Informalizer V4 benchmark

Measures how often each informalizer arm (input route, model, reasoning effort, group size) describes a Mathlib declaration wrongly, and what it costs. [DESIGN.md](DESIGN.md) gives the statistics, tiers and grading.

Run every command from the repository root with the project's dependencies installed. Commands that only count or check (`fixture`, `sample`, `dry-run`, `estimate`, `analyze`, `report`, `audit`, `review-export`, `review-fold`, `stats`, `seeds`) send nothing. `generate` and `grade` send paid requests, and they refuse to start until the checks under [Before any paid command](#before-any-paid-command) pass.

## Inputs

- A V4 parser-route database, built without `--statement-export`.
- A V4 exact-route database, built with `--statement-export mathlib=FILE`.
- The exporter's file from that build, used as the grading reference.
- The findings folder of the ground-truth input comparison (one JSON Lines file per category), for `--input-status`.
- Optionally the current main branch's database, for the `main` arms.

The token counter defaults to `Qwen/Qwen3-Embedding-0.6B` from the local Hugging Face cache; set `HF_HUB_OFFLINE=1` so nothing is downloaded, or pass `--tokenizer chars` for a rough count without it.

```sh
B="python -m benchmarks.informalizer_v4"
IN="--db parser=$PARSER_DB --db exact=$EXACT_DB --reference $EXPORT_FILE --input-status $FINDINGS_DIR"
```

## Step 1: the first paid arm alone

The first paid run is DeepSeek Flash 1017 at reasoning effort high, through OpenRouter, on the V4 exact-route inputs, on the pilot tier: arm `exact__deepseek-flash-1017__high__g8`. Its parser-route twin is `parser__deepseek-flash-1017__high__g8`; either can be launched alone with `--arms`.

```sh
RUN="--run-root runs/first-arm-pilot --arms exact__deepseek-flash-1017__high__g8"
$B sample --tier pilot $IN $RUN
$B dry-run $IN $RUN
```

With `--arms`, the plan, its caps and its confirmation cover this arm and the two grading stages only. The dry run prints the arm's generation line, with input, visible output and reasoning in separate token and dollar columns; the grading stages; the price entry charged to each account; and a cap table with a cap for the arm, one per grading stage, and the run total. Each request reserves the most it can cost, its prompt bytes as input tokens plus its output cap at the output price, and a request whose reservation would pass its account's cap is not sent. A request that costs more than its reservation, or an OpenRouter response from a provider other than the pinned one, stops the run.

Production sends effort high to OpenRouter as `"reasoning": {"effort": "high"}` in the body of a synchronous chat completion. The pipeline has no batch route, so the dry run charges the synchronous list price in `config/prices.json`: $0.14 input and $0.42 output per million tokens for this model, not yet confirmed. Reasoning tokens are charged at the output price. DESIGN.md shows what a batch price would imply.

Then confirm the prices: check each price in `config/prices.json` against the provider, update `as_of` and `source`, and set `"status": "confirmed"`. The prices are part of the plan, so the dry run has to run again and prints a new plan id. Then launch:

```sh
$B dry-run $IN $RUN
export OPENROUTER_API_KEY=...                    # grading also uses OpenRouter
export INFORMALIZER_BENCH_CONFIRM=<plan id printed by the last dry run>
$B generate $IN $RUN
$B grade $IN $RUN
$B analyze $IN $RUN
$B report $IN $RUN                                # writes report.md
$B audit $IN $RUN
$B review-export $IN $RUN                         # blind sheet for a human reviewer
$B review-fold $IN $RUN --marks runs/first-arm-pilot/review/marks.csv
```

`analyze` writes the measured visible and reasoning tokens per declaration as `measured_assumptions`. Copy them into `config/assumptions.json` before planning the next step.

## Step 2: the other arms on the pilot

Later arms can join the same run root. The new dry run's `--arms` names every arm already generated there as well as the new ones, for example `--arms exact__deepseek-flash-1017__high__g8,exact__terra__none__g8`; the dry run refuses a list that leaves out a generated arm, since `grade` grades every finished arm and needs each one in the plan. It writes a new plan and caps, and prompts already in a journal are answered from it at no cost. Leave out `--arms` to run all 17 arms; add `--db main=$MAIN_DB` for the `main` arms. Arms that run through a subscription plan (the `codex-server` provider) may be subject to that plan's terms on automated use, which should be checked before they run.

## Step 3: screening

```sh
RUN="--run-root runs/screening --arms <arms kept after the pilot>"
$B sample --tier screening $IN $RUN
$B dry-run $IN $RUN
```

Then the same confirm and launch sequence. The screening tier fixes 800 wrong-input, 200 additions and 1,000 exact-input declarations, so it needs `--input-status`. `--through N` limits generation and grading to the first `N` graded declarations of the sample for staged spending.

## Step 4: certification

```sh
RUN="--run-root runs/certification --arms <arm to certify>"
$B sample --tier certification $IN $RUN
$B dry-run $IN $RUN --through 32188
```

Pass the same `--through 32188` to `generate` and `grade` for the first look, then analyze. Continue to 57,737 with a new dry run only when the report's status is `continue`.

## Before any paid command

1. `config/prices.json` has `"status": "confirmed"`.
2. `plan.json` in the run root comes from a dry run over the current sample, configuration, prices, databases and reference.
3. `INFORMALIZER_BENCH_CONFIRM` equals that plan's id.

A failed check stops the command with exit status 2 before anything is sent. A cap reached during a run stops the run and keeps what it has; a new dry run with a higher `--cap-headroom` and a new confirmation resumes it from the journals.

## Offline fixture

The fixture builds three small databases, a stand-in reference and stand-in findings from a few Mathlib source files, without Lean, and runs the whole flow with the offline provider:

```sh
F=fixture-out
$B fixture --mathlib $MATHLIB_CHECKOUT --out $F
FIX="--tiers benchmarks/informalizer_v4/config/tiers.fixture.json --db parser=$F/parser.db --db exact=$F/exact.db --db main=$F/main.db --reference $F/reference.jsonl --input-status $F/input-status.jsonl --run-root runs/fixture"
$B sample --tier screening $FIX
$B dry-run $FIX
$B generate --provider-override fake $FIX
$B grade --provider-override fake $FIX
$B analyze $FIX && $B report $FIX && $B audit $FIX
$B estimate $FIX --project-tiers benchmarks/informalizer_v4/config/tiers.json --out estimate-out
```

Fixture grades exercise the flow and measure nothing. The tests run the same flow on smaller data: `python -m pytest benchmarks/informalizer_v4/tests`.

## Configuration

| file | contents |
|---|---|
| `config/arms.json` | generation models and the arm matrix |
| `config/assumptions.json` | output and reasoning tokens assumed per declaration and per grading request, until a pilot measures them |
| `config/grading.json` | the two grading stages, votes, audit share and packet limits |
| `config/prices.json` | dollars per million tokens and the confirmation status |
| `config/tiers.json` | the target, the population and the three tiers |
| `config/tiers.fixture.json` | the same tiers at fixture scale |

## Files in a run root

`sample.json` (frozen sample), `estimate.json` and `plan.json` (dry run), `run_mode.json` (offline or paid), `generation/<arm>/` (journal and descriptions), `grading/` (items, outcomes, assignments and journals), `analysis.json`, `report.md`, `audit.json`, `review/` and `review-key.json`.
