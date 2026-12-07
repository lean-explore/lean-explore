# Informalizer V4 benchmark design

The benchmark measures how often the informalizer describes a Mathlib declaration wrongly, for each combination of input route, generation model, reasoning effort and request group size, and what each combination costs. The target is a wrong rate of at most 0.01% (1 in 10,000), shown at 95% confidence, over the roughly 302,000 stored Mathlib declarations in 8,264 files.

No command spends money on its own. A paid command needs a dry run, prices marked as confirmed and an explicit confirmation of the plan id (see [Spending](#spending)).

## Verdicts

Graders compare each description with the declaration as Lean states it and return one verdict under `prompts/rubric.txt`:

- `wrong`: the description states a different result or object: a dropped or added hypothesis, a different structure, quantifier, direction, object or formula, a wrong definition body, the source form of a generated declaration, or an added claim.
- `incomplete`: correct as far as it goes, but it leaves out part of the conclusion or a definition's formula, or is too vague to recover the statement.
- `faithful`: the description states the declaration.

An item whose grading never yields a usable answer is unresolved, and a target for which production stored no description is undescribed. An undescribed declaration always counts as an error. An unresolved item is bounded both ways: certification and the error upper bound count it as wrong, and futility counts it as faithful, so neither a grading failure nor its absence decides an arm. The weighted and the unweighted figures count errors the same way. Incomplete descriptions are reported per arm and do not count against the target.

## Arms

An arm fixes one input route, one model, one reasoning effort and one group size. `config/arms.json` expands a matrix into 21 arms, named `{input}__{model}__{effort}__g{group size}`:

| model key | provider | inputs | efforts | group sizes |
|---|---|---|---|---|
| `deepseek-flash-1017` | `openrouter` | exact, parser | high, low, none | 8 |
| `terra` | `codex-server` (plan-based) | exact, parser | none, low, high | 8, 16 |
| `deepseek-flash-1017` | `openrouter` | main | high, none | 8 |
| `terra` | `codex-server` | main | none | 8 |

A tier may list its default arms in `tiers.json`. Without `--arms`, `dry-run` plans the sample tier's list, or every arm when the tier has none, and `generate` and `grade` run the plan's arms in the order listed. `--arms all` names every arm. The pilot lists `exact__deepseek-flash-1017__high__g8` first, then Terra at none, low and high on the exact route with groups of 8, so the first paid requests go to the arm whose cost is best known.

The inputs are three extraction databases:

- `parser`: a V4 build without `--statement-export`. Every statement context comes from the source parser, with `statement_contexts.route` set to `source`.
- `exact`: a V4 build with `--statement-export mathlib=FILE`. A context matched to the statement Lean exported has route `environment`; a declaration in a module the export does not cover or match falls back to the parser and has route `fallback`. The sample records this route for each sampled declaration, so fallbacks can be told apart in the analysis.
- `main`: the inputs of the current main branch, without statement contexts. These arms run only when that database is given.

Reasoning effort is passed exactly as production passes `--informalize-reasoning-effort`. For OpenRouter, production's `OpenRouterGenerator` adds `"reasoning": {"effort": <effort>}` to the body of a synchronous chat completion: `high` is sent as `{"effort": "high"}`, `none` switches reasoning off, and `default` sends no effort. Reasoning tokens are recorded, priced and reported apart from visible output in the dry run, the journals, the analysis and the report.

The group size is the number of declarations production describes in one request. A sampled declaration is always generated inside the request group that a full run would send it in.

## Generation through production

For each arm the input database is copied, every declaration outside the arm's targets is marked as already described, and production's `informalize_declarations` describes the rest with its own prompts, groups and answer handling. The cache lookup points at an empty directory, so no earlier description is reused. Targets are whole files for the files design, and the request groups that hold a sampled declaration for the declarations design.

A wrapper around the production provider journals every call (prompt digest, raw response, token usage, cost) and reserves the most the call can cost before it is sent (see Spending). A resumed run starts from a fresh copy and answers journaled prompts from the journal, so it rebuilds the same requests and pays only for the missing ones. A transient failure (a rate limit, a server error, a timeout, a dropped connection) is retried after a pause that doubles from 2 to 60 seconds with jitter, or for as long as a `Retry-After` header asks, up to 300 seconds. Such failures are charged but do not count against a prompt's attempt limit, so a resumed run tries those prompts again.

An arm that a cap or a refused request stops part way keeps what it described, and its summary records why it stopped. What it described covers the files or groups sent first, which are not a random sample. `grade` therefore skips the arm and names it, and `analyze` and the report list it as incomplete. They leave it out of every rate, comparison and frontier until a resumed run finishes it.

## Grading reference

Graders never see the statement context the generator read. Their packet is built from the exact route's exporter file (`lean/ExportStatements.lean`): a header line with `schema` `lean-explore-statements` and `version` 1, then one record per constant with `name`, `module`, `kind`, `info`, `flags`, `signature`, `doc`, `value`, `extends` and `type_constants`. A reference with another schema version is refused.

The packet holds the exact signature, the body when the body says what the declaration is (the value of a declaration whose `info` is `definition`, a structure's fields, an inductive type's constructors), and the exact signatures of up to 12 terms the type uses. Proofs, including the value of an instance whose `info` is `theorem`, and docstrings are never shown. A wrong parser-route input therefore cannot make a wrong description look faithful: the description is judged against what Lean states.

## Input correctness

A ground-truth comparison of parser-route statement contexts with the statements Lean exports found the parser-route input wrong for 4,384 of 262,565 compared declarations (1.67%) at `aae61ae`. It found Lean additions for 9,070 (3.45%) and no difference for 249,111 (94.88%). The comparison writes one JSON line per finding and category. `--input-status` reads those files, or a folder of them, into one label per declaration:

- `wrong`: status `mismatch` in any category.
- `additions`: status `lean-additions` and no mismatch.
- `exact`: a declaration of a compared module (prefix `Mathlib` by default, set with `--input-prefix`) that no findings file names.

Declarations outside the compared modules leave the frame, the population the sample is drawn from (see [Frame, classes and strata](#frame-classes-and-strata)). The comparison could not place 33 stored declarations (7 with an unknown shown declaration, 26 with no environment constant); they are labelled exact, which is a small known error. The labels describe the parser build the comparison ran on. The sample stores their digest. Regenerate them when the parser build changes.

With labels, a declaration's stratum is its class and its label, and each label is sampled separately. The benchmark therefore measures, per model and effort, how often a wrong input yields a wrong description (the wrong rate within `wrong`) against the rate on exact inputs. Within one label every declaration has the same inclusion probability, so each label's exact Clopper-Pearson interval holds on its own.

A tier may fix the number of graded declarations per label with `input_allocation`. The screening tier takes 800 wrong, 200 additions and 1,000 exact. Its overall rate is then the labels' rates weighted by their frame shares, `sum(W_h * p_h)`, and its upper bound is `sum(W_h * UB_h)` with each `UB_h` at confidence `1 - 0.05/3` (Bonferroni), which is conservative. The error bound the status certifies against takes `UB_h` on each label's wrong, undescribed and unresolved items. An arm is ruled out when any `W_h * LB_h` exceeds the target, with `LB_h` on the label's wrong and undescribed items. With zero wrong in every label the weighted bound is 0.465%, against 0.150% for a proportional sample of 2,000. In exchange the tier holds 800 wrong-input declarations: zero wrong among them gives an upper bound of 0.374%, and 10 wrong gives a 95% interval of 0.60% to 2.29%. The certification tier stays proportional, so its bound needs no weights.

On exact-input declarations both routes show the same assumptions, so a difference between a `parser` arm and its `exact` twin is expected only on wrong-input declarations. The analysis compares each pair of twins within each label with the exact McNemar test, and repeats the reasoning-by-input interaction within each label. At 80% power, detecting 5% against 1% within the wrong label needs 301 paired declarations (197 if every error of the better arm is also an error of the worse one), 3% against 1% needs 831 (394), and 2% against 0.5% needs 917 (526).

## Frame, classes and strata

The frame is every declaration stored in both V4 databases and in the grading reference, and, when labels are given, in a compared module. Each member gets one class, most specific first: `alias`, `reassoc`, `simps`, `to_additive_or_dual`, `generated_other`, `anonymous_instance`, `instance`, `structure`, `definition`, `theorem`, `other`. A generated declaration's note decides the generated classes; otherwise the exporter's kind decides, and failing that the leading keyword of the source. Without labels the stratum is the class and whether the two routes' contexts differ.

## Tiers

| tier | design | graded | what it can show |
|---|---|---|---|
| pilot | 26 whole files, at least 700 declarations | 712 at `aae61ae` | token and cost figures, grader flag and escalation rates, gross error rates; it cannot show a low error rate, since its declarations come from 26 files (see [Statistics](#statistics)) |
| screening | 2,000 declarations, input allocation 800 / 200 / 1,000, plus up to 50 per rare class | 2,000 in the main sample, about 2,500 with the supplement | rates per input label, paired arm comparisons, the arms worth certifying |
| certification | proportional, looks at 32,188 (accept 0 wrong) and 57,737 (accept 1) | up to 57,737 | the 0.01% target at 95% |

Supplement declarations top up rare classes and route-differing declarations. They are graded and reported by class, and they are not part of the main sample's rate. A class rate is a random-sample estimate only under the proportional declarations design and for a class no `context_differs` top-up reached; otherwise it is descriptive. `config/tiers.fixture.json` has the same designs at fixture scale.

## Statistics

Every bound a decision rests on is exact: Clopper-Pearson for rates, exact McNemar for paired arms, hypergeometric for the finite population. The one approximate figure is the file bootstrap described below, reported beside the exact bound for samples of whole files. The figures below are printed by `python -m benchmarks.informalizer_v4 stats`.

Upper bounds (%, one-sided, exact) for 0, 1 and 2 wrong:

| n | 0 wrong | 1 wrong | 2 wrong |
|---|---|---|---|
| 626 | 0.4774 | 0.7555 | 1.0023 |
| 700 | 0.4270 | 0.6759 | 0.8966 |
| 950 | 0.3148 | 0.4984 | 0.6612 |
| 2,000 | 0.1497 | 0.2370 | 0.3145 |
| 29,956 | 0.0100 | 0.0158 | 0.0210 |
| 32,188 | 0.0093 | 0.0147 | 0.0196 |
| 57,737 | 0.0052 | 0.0082 | 0.0109 |

Showing the target takes 29,956 graded declarations with no wrong description, 47,437 with one, 62,956 with two and 77,535 with three.

The certification plan comes from `stats.design_plan`: it spends 80% of the 5% risk at the first look and 20% at the second. Probability of certifying and expected sample size:

| true rate % | plan | expected n | single stage (29,956, accept 0) |
|---|---|---|---|
| 0.0000 | 1.000 | 32,188 | 1.000 |
| 0.0010 | 0.905 | 38,148 | 0.741 |
| 0.0020 | 0.728 | 40,828 | 0.549 |
| 0.0050 | 0.290 | 40,412 | 0.224 |
| 0.0100 | 0.050 | 35,478 | 0.050 |
| 0.0200 | 0.002 | 32,451 | 0.002 |

Futility applies in every tier once 500 declarations are graded: an exact lower bound above the target rules the arm out. One wrong description does so up to 512 graded declarations, two up to 3,553, three up to 8,177.

Zero wrong in 30,000 of 302,000 declarations leaves at most 28 wrong ones in the population. For files, a pilot of 26 files with no wrong description still allows up to 10.88% of files to hold one.

Errors within one file may be correlated. The pilot samples whole files, and there every paired comparison is repeated over files with a sign test, since files are independent. The exact bound on a rate treats declarations as independent, so for whole files it is too narrow: zero wrong in 700 declarations gives 0.43%, but those declarations come from 26 files, and zero files with an error in 26 bounds that share only at 10.88%. For the files design the analysis therefore adds a file-bootstrap upper bound: the 95th percentile of the rate over 4,000 resamples of whole files with replacement. The analysis computes it on the wrong rate and on the error rate with unresolved items counted as wrong, and the report shows it beside the exact bound. The bootstrap is approximate, is 0 whenever no error was seen, and is unreliable with 26 files or few errors. It shows how much clustering widens the interval once errors are seen; when none are, the share-of-files bound is the conservative figure.

The report's "upper with misses" column allows for wrong descriptions the first pass let through. Over the arm's `n` judged main-sample declarations, with `w` wrong, `u` unflagged and `a` of those audited, and `m` wrong found among the `A` descriptions the pooled audit reviewed, it is `UB(w, n) + (u - a) / n * UB(m, A)`, each exact bound at half the error allowance. Audited descriptions are already in `w`, so only the unaudited unflagged share carries the miss rate. The audit pools every arm, which assumes the first pass misses at the same rate in each.

## Paired comparisons and the interaction

Every arm describes the same sampled declarations. Arms that differ in one factor are compared with the exact McNemar test on the declarations wrong in one arm only. Paired declarations needed for 80% power (two-sided, alpha 0.05):

| rate A % | rate B % | independent errors | nested errors | power at 700 | power at 2,000 |
|---|---|---|---|---|---|
| 1.45 | 0.10 | 673 | 585 | 0.822 | 1.000 |
| 0.10 | 0.01 | 10,893 | 8,783 | 0.000 | 0.014 |
| 1.45 | 0.01 | 555 | 548 | 0.929 | 1.000 |
| 0.50 | 0.10 | 3,070 | 1,976 | 0.080 | 0.562 |

The question "does reasoning matter less with exact inputs?" is tested as an interaction. Each declaration shared by the four arms of one model, effort and group size gets the contrast `(parser off - parser on) - (exact off - exact on)` of its wrong indicators, and a sign test on the non-zero contrasts tests whether reasoning helps more on one route. It is reported overall, by file and within each input label.

## Grading

Two stages grade every arm's descriptions, and neither stage's model family generates descriptions in any arm:

- The first pass grades every description once at low effort, tuned for recall, and flags it when the vote is not faithful.
- The reviewer grades every flagged description and a random 5% audit of unflagged ones (seed 7), without the first pass's verdict. A review that is not faithful gets two more votes; the majority decides, and a tie goes to the more severe verdict and is marked as disputed.

Requests carry no arm label, identical descriptions of one declaration are graded once, and items are sent in shuffled order. An answer without a valid verdict is retried within the stage's attempt limits, and every attempt is journaled and charged.

The gold set has 40 seeds on real Mathlib declarations, 10 each of dropped hypothesis, swapped quantifier, stronger structure and wrong direction, each with a faithful twin. Both descriptions of a seed enter the queue blind. The report gives each stage's recall on seeded errors and its false flags on the twins, with exact intervals. Zero misses on 40 seeded errors still allows a miss rate of up to 7.2% at 95%.

`review-export` writes a blind sheet for a human reviewer: every description finally judged wrong, incomplete or unresolved, and a seeded random sample of faithful ones (100 by default), shuffled, with neither arm nor verdict shown. The key stays outside the sheet folder. `review-fold` reads the filled `marks.csv` and reports how often the graders' wrong verdicts are confirmed, how often a faithful verdict hides an error, and the graders' recall, with the faithful sample weighted up to all faithful items.

## Spending

`dry-run` runs production offline with a counting provider, so it counts the exact prompts a paid run would send. It prices them with `config/prices.json` and the output-token assumptions in `config/assumptions.json`, then prints generation per arm (input, visible output and reasoning, each in tokens and dollars), grading per stage, the price entry charged to each account, and each account's spending cap, and writes `plan.json`.

Each account (an arm, a grading stage) may spend its estimate times a headroom of 1.5 (`--cap-headroom`), plus the largest reservation times its concurrency; the overall cap is their sum. The caps are part of the plan id.

Every request carries an output cap, which OpenRouter receives as `max_tokens` and which bounds reasoning and answer together. A generation arm's cap is `output_cap_per_declaration` for its effort in `arms.json` times its group size; each grading stage has `output_cap` in `grading.json`. Every OpenRouter role names a provider in `provider_pin`; requests require that provider with fallbacks off, and a response that names another provider, or none, stops the run and its answer is discarded. A request's reservation has two parts. The input part counts one token per UTF-8 byte of the prompt, plus 256 tokens for the chat template, at the input price; a byte-level tokenizer makes no token shorter than a byte, so the prompt never has more tokens than bytes. The output part is the output cap at the output price. At the listed prices an OpenRouter request therefore costs no more than its reservation, and the ledger never lets reservations pass a cap. A request that does cost more, which only a wrong price or a provider that ignores the cap can cause, stops the run once it is journaled and settled. Codex cannot limit a turn's output, so a `codex-server` reservation also counts the tool's context as `request_overhead_tokens` and holds only while the turn stays within both; a turn that costs more stops the run the same way.

A paid command runs only when `prices.json` has `"status": "confirmed"`, `plan.json` matches the current sample, configuration, prices, databases and reference, and `INFORMALIZER_BENCH_CONFIRM` equals the plan id. The provider factory checks again each time it builds a paying client: the confirmation, a finite cap for the client's account in the plan, an output cap and provider pin, and the provider's key in the environment (`OPENROUTER_API_KEY`; Codex uses its own login). The journaling wrapper also refuses a paying client with a ledger that has no finite cap, so an offline run's ledger can carry only the offline provider. Before the first call the ledger sums the journals of the plan's arms and of the two grading stages, and it refuses any reservation that would pass a cap. A call that started and never ended keeps its reservation as its cost, and so does a call whose usage lacks the prompt or the completion count. A cost the provider reports is taken as reported. Offline runs (`--provider-override fake`) and paid runs never share a run root.

The dry run charges the per-token list rates in `prices.json`, with all input at the full input rate. An entry is billed per token unless its `billing` says `subscription` or `free`, and a paid role whose per-token price is zero is refused, by the dry run and again before any call. OpenRouter requests are synchronous chat completions; the pipeline has no batch route, so a batch price cannot apply to it. Plan-based usage is converted at the list price of the same model through OpenRouter, so that arms can be compared; what a plan actually costs is different.

## Costs and projection

`analyze` reports each arm's recorded dollars per 1,000 generated descriptions, the reasoning share of those dollars and the projected cost for all of Mathlib, and lists the arms no other arm beats on both wrong rate and cost. The rate is the weighted one when the tier fixed input labels.

`estimate` counts every tier's prompts on the given databases and projects them to the population's tier sizes. A declarations tier of `n` graded declarations in groups of `g` generates about `N(1 - (1 - n/N)^g)` declarations, since each sampled declaration brings its whole request group; the formula assumes full groups and so slightly overstates. With groups of 8, 2,000 graded declarations generate 15,634, 30,000 generate 171,232 and 57,737 generate 246,689; with groups of 16, 2,000 generate 30,459 and 57,737 generate 291,870.

Projection for `exact__deepseek-flash-1017__high__g8` alone, from fixture prompt counts and the current assumptions (180 visible and 1,400 reasoning tokens per declaration, unconfirmed list prices of $0.14 input and $0.42 output per million tokens, grading without the 80 gold items):

| tier | generated | generation $ | of which reasoning $ | grading $ |
|---|---|---|---|---|
| pilot | 950 | 0.67 | 0.56 | 9.74 |
| screening | 19,430 | 13.67 | 11.42 | 25.64 |
| certification | 246,689 | 173.55 | 145.05 | 592.09 |

That is $0.70 per 1,000 generated declarations, and about $212 for all 302,000. Generation at $0.27 per 1,000 with reasoning would need an output price near $0.15 per million at 1,400 reasoning tokens, or about 370 reasoning tokens per declaration at the list price. The pilot's recorded usage tells the two apart. The reviewer stage, at its assumed 2,500 reasoning tokens per review, is most of the grading cost.

## Reproducibility

Each tier has a seed. Each stratum is drawn with `random.Random(f"{seed}:{stratum}")` and the sample order with `f"{seed}:order"`; the audit and the review sheet have their own seeds. The frozen sample stores its tier, the frame digest, the database digests and the label digest, and its SHA-256 names it. The plan id covers the sample, the configuration files, the prices, the databases, the reference and the caps. Journals are keyed by the SHA-256 of each prompt.

`audit` recomputes everything offline from the saved evidence: the sample and database digests, the journaled prompts, a replay of each arm through production from its journal alone, the grading outcomes from the journaled answers, the grading prompts (rubric, packet and description only) and the analysis. A prompt the journal lacks stops the replay; the audit sends nothing.

## Pilot and the interaction plan

The pilot measures what the estimates assume: visible and reasoning tokens per declaration for each model and effort, the plan-based provider's request overhead, the graders' flag and escalation rates, and first error rates. `estimate --measured-from RUN_ROOT` reads them from the run's journals and grading outcomes, writes a copy of `config/assumptions.json` with each measured figure in place of the assumed one, and estimates every tier from that copy. Per declaration means per generated declaration, retries included. The request overhead is the provider's prompt tokens per request less the same prompts counted with the estimate's tokenizer, never below zero. Arms stopped before they finished are left out. Copy the measured file over `config/assumptions.json` before planning screening. Rates measured on a pilot are rough; a flag rate set too low makes the reviewer's cap stop grading early, and a new dry run with the measured rate raises it.

At 712 declarations the pilot can tell 1.45% from 0.10% between two arms (power 0.83 with independent errors, 0.92 with nested ones). It cannot tell 0.10% from 0.01%, which needs 10,893 paired declarations (8,783 nested) and belongs to certification. The reasoning-by-input interaction is first read in the pilot, by file and per label, and decided in screening, where 800 wrong-input declarations give the power stated under [Input correctness](#input-correctness).

## Limitations

The input labels come from one comparison on one parser build, and 33 declarations it could not place are labelled exact. Token counts before a run use an open tokenizer, not each provider's; recorded usage replaces them afterwards. Grader misses are bounded by the audit and the gold set, and checked by a human only on the review sheet's sample, whose size is set when the sheet is exported. Plan-based usage is priced at API rates. The projection assumes full request groups.
