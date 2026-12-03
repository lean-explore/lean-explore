# Compare informalizer fidelity and cost

Use this report to review descriptions produced for LeanExplore indexing. Keep `current` (the production prompt regenerated with DeepSeek) separate from `published` (the existing Gemini descriptions). Read automatic judge scores as estimates of mathematical fidelity. Read Lean results as successful statement reconstruction and equivalence checks.

## Results

| Arm | Fully faithful / 500 | No major error / 500 | Mean score | Lean typechecks / 100 | BEq+ equivalent / 100 | Generation cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current (DeepSeek) | 276 (55.2%) | 402 (80.4%) | 0.6605 | 94 | 52 | $1.205015* |
| V1 | 295 (59.0%) | 443 (88.6%) | 0.7157 | 93 | 62 | $0.570161 |
| V2 | 285 (57.0%) | 430 (86.0%) | 0.6966 | 90 | 60 | $0.739406 |
| V3 original | 318 (63.6%) | 415 (83.0%) | 0.7214 | 97 | 60 | $1.285023 |
| V3 fixed | 312 (62.4%) | 421 (84.2%) | 0.7190 | 95 | 61 | $0.763517 |
| Published (Gemini) | 297 (59.4%) | 429 (85.8%) | 0.7110 | 90 | 61 | Not regenerated |

Generation covers 10,510 declarations in 100 Mathlib files. Semantic evaluation covers the same 500 declarations for all six arms. The Lean round trip covers the same 100 written theorems for all six arms. No new retrieval run was performed for V3 fixed. The published reference has no generation charge in this experiment.

The current generation cost is a recorded subtotal: one earlier failed call lacks usage. Use the reconciled cumulative API total below for the experiment's actual spend.

V3 fixed reaches 61/100 BEq+ equivalences, versus 52/100 for current. The paired difference is +9.0 percentage points, with a 95% interval [+1.0, +18.0]. Use this as auxiliary evidence: it also depends on the formalizer and proof search.

V1 has the highest no-major-error rate from the judge (88.6%). Original V3 has the highest fully faithful rate (63.6%). V3 fixed reduces the observed generation bill and retains a similar semantic score, but this experiment does not establish equivalence or a production winner.

## Bound V3's failed-response cost

Keep the original V3 prompt and all 1,356 batch prompt hashes unchanged. Keep batches at eight declarations and the rendered input budget at 6,000 proxy tokens. Change two controls:

- Lower the response cap from 16,384 to 4,096 tokens for batch and individual requests.
- Allow one batch attempt. Send missing or invalid records to individual fallback, with two total attempts for each fallback.

Preserve valid records in partial replies. Keep exact-name validation and require complete final coverage. Do not retry an entire all-null batch before falling back. Record the attempt policy in the manifest and reject a changed policy on resume.

| Generation measure | Original V3 | V3 fixed |
| --- | ---: | ---: |
| Final declarations | 10,510 | 10,510 |
| Planned batches | 1,356 | 1,356 |
| Batch API calls | 1,651 | 1,356 |
| Individual fallback calls | 1,044 | 2,256 |
| Declarations produced by fallback | 1,040 | 2,253 |
| Responses cut off at output limit | 48 | 27 |
| Cost of cut-off responses | $0.341579 | $0.047194 |
| Prompt tokens | 5,009,833 | 5,260,209 |
| Completion tokens | 2,123,214 | 1,366,230 |
| Cached prompt tokens | 2,268,800 | 4,025,984 |
| Recorded generation cost | $1.285023 | $0.763517 |
| Normalize all input as uncached at $0.14/M and output at $0.42/M | $1.593127 | $1.310246 |

The observed bill falls 40.6%. At the same uncached token prices, the reduction is 17.8%. Cache hits cover 76.5% of input tokens in the new run versus 45.3% before. Attribute the observed saving to both changed generation behavior and caching. The normalized costs are counterfactual arithmetic, not separate measured runs or future quotes.

The fix limits expensive failures; it does not eliminate them. The lower cap and immediate fallback produce more individual responses. Treat those responses as part of the evaluated V3-fixed system. The older estimate obtained by subtracting all cut-off charges from V3 was $0.943444; it omitted the cost of replacement answers and was not a measured error-free run.

Before the full regeneration, run the saved 77-declaration pilot drawn from ten batches with different historical response outcomes. It completed coverage with no cutoffs and cost $0.006343. Use it as a failure-handling check, not a representative cost estimate.

## Freeze the inputs and models

Use database version `20260714_172516` and Mathlib commit `aae61ae084c21995ee248964a81e3750ad0db2db`. Use Lean `leanprover/lean4:v4.32.0`. Retain the 100 files in [files.json](../../files.json).

The file selection divides Mathlib into five size strata, each containing approximately one fifth of its 302,546 declarations, and selects twenty files per stratum with preference for files containing benchmark-query answers. The selected files contain 10,510 declarations. This selection is not a uniform sample of all Mathlib declarations.

| Arm | Generation strategy |
| --- | --- |
| Current | Send the production prompt once per declaration. |
| V1 | Use the Rust file planner, shared scope and dependencies, assembly rules, and individual fallback. |
| V2 | Pack independent production payloads in batches of eight; return exact-name JSON descriptions. |
| V3 | Use the V3 mathematical prompt and structured title/statement output, batches of eight, 16,384-token cap, two batch attempts. |
| V3 fixed | Use the identical V3 batch prompts, a 4,096-token cap, and one batch attempt. |
| Published | Read the existing Gemini descriptions from the frozen database. |

Generate every new arm with `deepseek/deepseek-v4.1-flash`, DeepInfra, temperature 0.3, and reasoning effort `none`. Disable provider fallback. Use `Qwen/Qwen3-Embedding-0.6B` only as the packing tokenizer. Verify that every batched declaration payload matches the corresponding current prompt payload. Freeze published dependency descriptions for every arm; do not feed generated descriptions from one arm into another.

Rate descriptions with `anthropic/claude-haiku-5.5`, Anthropic, reasoning effort `low`, no temperature parameter, and an 8,192-token output cap. Translate descriptions to Lean with `anthropic/claude-sonnet-5.5`, Anthropic, reasoning effort `low`, no temperature parameter, and a 4,096-token cap. Pin those settings in journals and check them on resume. Terra was not run.

## Measure semantic fidelity

Freeze 500 declaration names with seed 0: 100 from each size stratum, across 97 modules. Reuse those names for every arm. Include definitions and generated declarations as well as written theorems.

Print the exact requested declaration from the pinned Lean environment, with proof terms omitted, and use that elaborated declaration as the primary reference. Include original source and scope as supporting context. A generated declaration can differ from its source parent; judge the requested declaration. All 500 reference extractions succeeded.

Decompose each reference once into a shared checklist of hypotheses, conclusions, parameters, definitions, or values. Ask the same judge for three ratings of each arm's description against that checklist. The arm label does not appear in the judge prompt. The three calls use one model, so they do not supply independent evidence against systematic model errors.

For each checklist item, keep the majority of `match`, `minor`, and `major`. Rate unsupported claims separately as `none`, `minor`, or `major`. Break a three-way tie toward the more severe rating. Require complete, unique checklist IDs in each reply; reject missing, duplicate, or unexpected ratings.

Count a description as fully faithful only when every item matches and there is no unsupported claim. Count it as having no major error when every defect is at most minor. Set its numeric score to zero if any major error occurs; otherwise use `0.5 ** number_of_minor_errors`.

Accept mathematically equivalent wording and assumptions already expressed in noun phrases. Do not penalize Lean universe names, binder syntax, or notation alone. Preserve essential mathematical hypotheses. This corrected rubric replaced an initial technical-syntax rubric after an audit found false penalties. Exclude the initial rubric's scores from the results, but include its $2.183850 cost in total spend. The correction was made after inspection, so treat this as exploratory evaluation.

Check the rubric on four targeted correct/incorrect examples with three votes each. Retain the 12-call control cost ($0.003589). These controls are not human calibration. The blinded human grading sheet has not been completed.

Audit repeated prompts and failure cases. Among 22 identical-prompt pairs in the earlier five-arm evaluation, three had different part ratings and one had a different major/no-major outcome. Inspect `Prod.Lex.lt_iff'`, `covariance_sum_right'`, and `Monoid.Foldl.get` for inconsistent severity judgments. Inspect V3's `map_eq_comap` for a substantive range-membership error. Keep these limitations beside the aggregate scores.

Report paired differences with a 10,000-replicate bootstrap, seed 0. Resample whole modules within each stratum, retain all sampled declarations of each selected module, and give the five strata equal weight. Reuse each draw across arms. Report percentile 95% intervals. This captures sample variability under that design; it does not measure judge bias or generation-to-generation variability.

| Comparison | Fully faithful difference, pp [95% CI] | No-major difference, pp [95% CI] |
| --- | ---: | ---: |
| V1 minus Current (DeepSeek) | +3.8 [-1.1, +8.6] | +8.2 [+4.6, +12.0] |
| V2 minus Current (DeepSeek) | +1.8 [-2.1, +5.7] | +5.6 [+2.9, +8.5] |
| V3 original minus Current (DeepSeek) | +8.4 [+4.6, +12.4] | +2.6 [-0.7, +6.0] |
| V3 fixed minus Current (DeepSeek) | +7.2 [+3.2, +11.3] | +3.8 [+0.8, +6.9] |
| V3 fixed minus V3 original | -1.2 [-4.0, +1.7] | +1.2 [-1.6, +4.0] |

## Check reconstruction against Lean 4

Take the first 100 names from the previously frozen, seeded 300-theorem order. Use the same names for every arm and stop only at complete paired groups if the spending guard requires it. This run completed all 100 groups across 62 modules. The five size strata contribute 23, 19, 19, 20, and 19 theorems. Reuse 75 paid responses and verified checks from the earlier 15-theorem, five-arm pilot; add 525 saved responses for the expanded comparison. Do not count the reused responses as new spending.

Show the formalizer only the informal description through [formalize.txt](../../prompts/formalize.txt). Do not supply the target declaration name or its source. Use `by sorry` for candidate proofs: candidate typechecking establishes statement well-formedness, not a proof of the proposition.

Compare each candidate against `type_of% @_root_.<declaration>`. The explicit root namespace fixes the earlier reference ambiguity caused by `open Nat`. Require a valid reference before interpreting a candidate failure. Use the shared header `import Mathlib` and `open BigOperators Real Nat Topology`.

Run the pinned BEq+ implementation from LeanInteract commit `768e18ebcb5c7ec34d308768a785389eeac37798`, SHA-256 `3981daf6b342b9959c183a55df53818f57cf83dba8c67376105ec2d76d9a80c6`. Set a 60-second timeout per Lean command and a 900-second initial Mathlib import timeout. BEq+ attempts proofs in both directions. Failure can come from translation, elaboration, timeout, or proof search; do not call every failed equivalence a wrong description. False-negative rates need not match across arms.

Use Python 3.12.13 and `lean-interact==0.11.6` for the local checks. The API stage resumed on Python 3.13 after an unrelated WSL memory failure; model settings and prompt hashes stayed fixed. Save each response and each Lean result. Resume unfinished local work without repeating saved API calls. Resolve infrastructure errors before final scoring. The resumed local checks used one worker and then two. Shared machine load can affect timed proof search.

All 600 reference checks succeeded. No saved result has an infrastructure error. 599 of the 600 API responses yielded a parsed candidate; count the remaining response as a failed reconstruction.

| Comparison | BEq+ difference, pp [95% CI] |
| --- | ---: |
| V1 minus Current (DeepSeek) | +10.0 [+1.0, +20.0] |
| V2 minus Current (DeepSeek) | +8.0 [-1.0, +17.0] |
| V3 original minus Current (DeepSeek) | +8.0 [-1.0, +17.0] |
| V3 fixed minus Current (DeepSeek) | +9.0 [+1.0, +18.0] |
| V3 fixed minus V3 original | +1.0 [-6.0, +8.0] |
| V3 fixed minus V1 | -1.0 [-10.0, +8.0] |
| V3 fixed minus V2 | +1.0 [-8.0, +10.0] |
| V3 fixed minus Published (Gemini) | +0.0 [-10.0, +10.0] |

For Lean paired differences, resample the 100 paired theorem outcomes 10,000 times with seed 0. These auxiliary intervals resample theorems, unlike the module-clustered semantic intervals. Neither analysis has a prespecified noninferiority margin or a multiple-comparison adjustment. An interval containing zero does not establish equivalence.

## Account for all spending

| Stage | Actual USD |
| --- | ---: |
| Historical generation account total | $3.799601 |
| Initial judge rubric, excluded from final scores | $2.183850 |
| Rubric controls | $0.003589 |
| Corrected five-arm semantic evaluation | $3.171190 |
| Earlier 75 formalization calls, reused here | $0.278598 |
| V3-fixed pilot | $0.006343 |
| V3-fixed full generation | $0.763517 |
| V3-fixed semantic evaluation | $0.609346 |
| 525 new saved formalization responses | $2.059402 |
| Additional reconciled charges from interrupted requests | $0.005649 |
| Cumulative total | $12.881085 |
| Authorized cap | $15.000000 |
| Remaining below cap | $2.118915 |

Report USD, with no currency conversion. Include all historical attempts, the discarded rubric, the pilot, and requests whose responses were lost during the WSL interruption. Reconcile recorded costs with settled API usage. Retain conservative reservations for interrupted requests in the local guard until reconciliation; never assume a lost response was free.

The session guard reserves an upper estimate before each request, journals it durably, and replaces it with reported cost after completion. It uses UTF-8 prompt bytes plus 2,048 input tokens of headroom, the output cap, and maximum allowed token prices. Override the production client retry wrapper and disable SDK retries; let the benchmark's explicit attempt policy govern retries. Use one paid process at a time. The internal cumulative ceiling was $14.95, below the authorized $15 ceiling. Before each new Lean group, allow for two attempts for every missing response. Ordinary benchmark CLI commands do not implement this session's shared dollar guard; set a service-side spending limit and equivalent job-level guard for a fresh paid run.

## Retain the earlier retrieval experiment as context

| Arm | Success@1 | Success@10 | nDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Current | 18.13% | 47.88% | 0.30500 | 0.27048 |
| V1 | 17.00% | 41.36% | 0.26825 | 0.24102 |
| V2 | 19.55% | 43.06% | 0.29464 | 0.26949 |
| V3 | 19.26% | 47.88% | 0.30801 | 0.27666 |
| Published | 18.98% | 43.63% | 0.28656 | 0.25770 |

These are saved dense-retrieval results on 353 queries in 307 groups, with Qwen3 embeddings, GPU float32, batch 16, and no reranker. V3 and current each retrieve 169 answers in the top ten, but V3 gains 25 queries and loses 25. V3's paired Success@10 difference from current is 0.0 pp, with a grouped-bootstrap 95% interval [-3.95, +3.98]. The queries were already inspected during development. Do not use this experiment as a measure of informalization accuracy or describe it as an untouched holdout. V3 fixed has no retrieval score in this report.

## Reproduce the checks

Use the root [benchmark README](../../README.md) to install the package, parser, and Rust dependencies and to export the pinned database inputs. Keep API credentials outside the checkout. The evidence bundle includes all 500 sampled descriptions per arm, exact references, shared checklists, 9,000 parsed votes, 3,000 verdicts, the Lean candidates and outcomes, costs, and hashes. Full database files and raw account responses are not committed.

Run the evidence audit without API calls:

```sh
python -m benchmarks.informalizer.audit_saved
```

This reconstructs every judge prompt, checks its hash, recomputes majority verdicts and semantic bootstrap intervals, and verifies the evidence manifest. To repeat the local Lean checks from saved candidates, use a fresh output directory:

```sh
export ELAN_TOOLCHAIN=leanprover/lean4:v4.32.0
python -m benchmarks.informalizer.audit_saved \
  --mathlib /path/to/pinned/mathlib4 \
  --lean-out /path/to/new/local-checks --workers 1 --timeout 60
```

Plan a fresh corrected V3 generation before paying for it:

```sh
python -m benchmarks.informalizer.arm_batched \
  --inputs /path/to/frozen/inputs --out /path/to/new/v3-fixed \
  --prompt-version v3 --batch-items 8 --batch-attempts 1 \
  --max-prompt-tokens 6000 --max-output-tokens 4096 --output-cap 4096 \
  --model deepseek/deepseek-v4.1-flash --provider deepinfra \
  --temperature 0.3 --reasoning-effort none \
  --tokenizer Qwen/Qwen3-Embedding-0.6B \
  --input-price 0.14 --output-price 0.42 --dry-run
```

Review the estimate and set the spending guard before removing `--dry-run`. Use a new directory when settings change. To evaluate new descriptions against this exact sample, pass `--sample-names` and `--parts` to `benchmarks.informalizer.judge`, with the saved `references.jsonl` as `--statements`. Supply each generated directory through `--run label=directory`; the published arm is read from the frozen inputs. Use `--sample-names lean-names.json` with `round_trip` for a fresh formalization comparison. Those two commands send paid requests unless run with `--dry-run`; `audit_saved` does not.

Follow [INTEGRATION.md](../../INTEGRATION.md) for the indexing changes. Version the description cache before enabling V3, keep the current profile available, and rebuild matching embeddings before publishing a new index.

## Interpret the evidence within its scope

Treat this as a controlled comparison on files already used during prompt development. Do not call it a new Mathlib-wide test, a SOTA result, human-verified accuracy, or proof that two systems are equivalent. There is one generated description per arm and declaration, one judge family, and one formalizer family. The frozen dependency context also differs from a live pipeline that propagates new descriptions across dependency layers.

Use decomposition and voting as design references from [Mathesis / LeanScorer](https://arxiv.org/abs/2506.07047) and [Formal-Informal Mathematical Alignment](https://arxiv.org/abs/2610.31011). Use [Reliable Evaluation and Benchmarks for Statement Autoformalization](https://aclanthology.org/2025.emnlp-main.907/) for BEq+. Do not transfer their reported accuracy to this implementation. Read [LeanSearch v2](https://arxiv.org/abs/2605.13137) and [Lean Finder](https://arxiv.org/abs/2510.15940) as related indexing and retrieval work; their end-to-end search gains do not isolate this prompt's effect.