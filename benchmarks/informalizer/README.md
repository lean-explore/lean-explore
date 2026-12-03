# Informalization benchmark

Compare the descriptions that LeanExplore writes during indexing. Run the current per-declaration prompt, the V1 file planner, the V2 declaration batches, or the V3 mathematical prompt on the same frozen inputs.

Read the [3 December results and methodology](results/2026-12-03/README.md) for the completed DeepSeek comparison, semantic evaluation, Lean 4 round trip, and measured costs. Follow the [integration instructions](INTEGRATION.md) to add an optional generation profile to the indexing pipeline. Keep the current production default until that integration has been reviewed.

Use semantic fidelity and Lean statement equivalence to assess indexing descriptions. The older retrieval experiment below answers a separate question. Terra is supported by the launcher but was not run in this comparison.

## V2 candidate: independent declaration batches

The first paid comparison found lower generation cost but worse dense retrieval
for the original per-file arm. This candidate shares the instructions once per
request while keeping each declaration's production prompt payload unchanged:
its name, statement, docstring and ordered dependency descriptions. It uses
JSON records and JSON responses with exact names, and requests standalone
explanations that preserve assumptions, formulas and mathematical terms.

The default is eight declarations from one module per request, bounded by
6,000 tokens of the complete rendered prompt and 16,384 output tokens. A
single declaration above the input budget uses the unchanged current prompt.
The tokenizer measures packing; it is a proxy for the generation model's own
tokenizer. Smaller groups are a hypothesis to test, not a measured quality fix.
This mode can also preserve errors in the current payload, particularly for
attribute-generated declarations; payload parity is not proof of mathematical
correctness.

Select it explicitly; the original launcher default remains `per-file`:

```sh
COMPRESSED_ARM=batched BATCH_ITEMS=8 MODELS=deepseek EFFORTS=none RUN_MODE=search \
  PROVIDER=deepinfra OUTPUT_CAP=16384 \
  DATABASE=/path/to/lean_explore.db QUERIES=/path/to/queries.jsonl \
  WORK=/path/to/new-v2-output bash benchmarks/informalizer/run.sh
```

This stops after the dry run. Sending requests requires `CONFIRM=yes` and the
key file, as below. The launcher sends the same provider and output cap to
both generation arms. `OUTPUT_CAP` defaults to 16,384; paid generation requires
`PROVIDER`, or a provider for each selected model through `DEEPSEEK_PROVIDER`
and `TERRA_PROVIDER`. Provider fallback is disabled. The journal records these
settings and the served provider when the response reports it. All generation
run directories are validated before the first paid request. Use a new output
directory for v2; its manifest rejects changed prompts, packing limits or
tokenizer on resume.

To generate only the candidate while retaining an existing baseline:

```sh
python -m benchmarks.informalizer.arm_batched \
  --inputs /path/to/inputs --out /path/to/new-v2-output \
  --model deepseek/deepseek-v4.1-flash --temperature 0.3 --reasoning-effort none \
  --provider deepinfra --output-cap 16384 \
  --tokenizer Qwen/Qwen3-Embedding-0.6B --batch-items 8 --dry-run
```

After approval, removing `--dry-run` sends the requests. Optional
`--reuse-current /path/to/current` reuses verified baseline answers only for
missing or oversized declarations, checking model settings, prompt and answer
hashes. It records provenance separately from new calls. Such cost reports are
incremental and omit a standalone Mathlib extrapolation. Without that option,
missing declarations use individual generation calls. A baseline with no
saved provider or cap cannot be reused in a controlled run. The old external
wrapper enforced those settings, but its journal did not record them; this
version does not silently infer that provenance.

Valid exact-name fields survive errors in sibling fields of a JSON reply.
Unknown names are ignored, and duplicate names or invalid values go to
fallback. `response-diagnostics.jsonl` records rejected fields. Model replies
with malformed JSON still require retry or fallback. Reuse metadata and
exports are written atomically, and a missing reuse journal fails before
generation. An interrupted final journal record is preserved separately before
resume appends new records; malformed complete records still stop the run.

The assembler also accepts the exact legacy `name (kind; note)` heading when
that spelling is uniquely listed in the same batch's plan. It does not strip
arbitrary suffixes or guess names. Conflicting duplicate answers stay missing.
Replaying saved v1 replies with this parser is a separate counterfactual: it
can replace individual fallback descriptions with previously discarded batch
descriptions. Preserve the original run and its actual historical costs.

Search intervals now resample whole `group_id` clusters while retaining the
query-weighted mean. Reports include split summaries; `score_search --split
development` can select a development subset. The old v1 failures have already
been inspected, including test rows: do not call those rows an untouched v2
holdout. One historical question group also spans development and test;
filtering by the split label alone does not remove that overlap. Confirm any selected improvement on new independent query groups and
files. No new paid generation is needed to validate parsing or re-score saved
rankings, but fresh v2 text is needed to measure the new prompt's quality.

## DeepSeek comparison

Use `MODELS=deepseek EFFORTS=none`. Each approach runs once on the same
10,510 declarations. `RUN_MODE=generation` sends only these two generations
and writes their measured costs. `RUN_MODE=search` also scores search locally;
it makes no judge or back-translation requests. `RUN_MODE=full` adds those
paid evaluation stages and is the default for the full benchmark below.

After installing the dependencies in step 1 and downloading the database in
step 2, run a dry run from the checkout:

```sh
MODELS=deepseek EFFORTS=none RUN_MODE=generation PROVIDER=deepinfra \
  DATABASE=/path/to/lean_explore.db WORK=/path/to/benchmark-output \
  bash benchmarks/informalizer/run.sh
```

Read `benchmark-output/dry/cost.md`. To send the requests, repeat the command
with `CONFIRM=yes` and `OPENROUTER_API_KEY_FILE=/path/to/openrouter-key.txt`.
The UTF-8 file must contain only the key. An existing `OPENROUTER_API_KEY`
environment variable takes precedence. Keep the key file outside the checkout.

For search, set `RUN_MODE=search QUERIES=/path/to/bench/queries`. Query files
are checked before generation; an empty selection stops the run. Search needs
the dataset from step 3. It reports dense retrieval only, without reranking.

The offline dry run of 2 December gives 10,510 current requests and 363
per-file requests (315 batches plus 48 fallbacks). At the saved 27 November
prices, generation costs about $1.54 and $0.58, respectively, or $2.11 total
before retries. These are estimates, not measured savings or current quotes.
The 3 December paid v1 comparison completed all 10,510 descriptions per arm:
current cost $1.205 and per-file cost $0.570 including retries and fallbacks.
On 353 queries, dense Success@10 was 0.479 versus 0.414 and nDCG@10 was
0.305 versus 0.268. The grouped-bootstrap Success@10 difference was -0.065
with a 95% interval [-0.105, -0.023]. V1 did not preserve retrieval quality.
These observations do not measure the new batched candidate.

Incomplete generation stops the workflow before search or paid evaluation.
Rerun the same command to retry missing answers. Each journal saves its model,
temperature and reasoning settings; changed settings require a new `WORK`
directory. Journals made before settings were recorded also require a new
output directory. No API key is stored in the journal.

## Run the benchmark

1. Install the Python package, the source parser's bindings and a Rust toolchain:

   ```sh
   pip install -e ".[extract]"
   pip install maturin
   maturin develop --release -m src/lean_explore/parser/crates/lean-source-py/Cargo.toml
   ```

2. Download the published database of data version `20260714_172516` (2.2 GB). Do not use `lean-explore data fetch` for this: it deletes every other cached version.

   ```sh
   curl -LO https://pub-48b75babc4664808b15520033423c765.r2.dev/assets/20260714_172516/lean_explore.db
   ```

3. Download version 1 of lean-explore-bench, which needs access to the dataset:

   ```sh
   hf download lean-explore/lean-explore-bench --repo-type dataset --local-dir bench
   ```

4. Prepare Lean for the round trip. Skip this step to run everything except the Lean checks.

   ```sh
   git init mathlib4 && cd mathlib4
   git fetch --depth 1 https://github.com/leanprover-community/mathlib4.git aae61ae084c21995ee248964a81e3750ad0db2db
   git checkout FETCH_HEAD
   lake exe cache get
   cd ..
   pip install lean-interact==0.11.6 datasets rich scikit-learn tqdm
   export ELAN_TOOLCHAIN=leanprover/lean4:v4.32.0
   ```

5. Run the dry runs and read the cost estimate the script prints. No request is sent.

   ```sh
   DATABASE=lean_explore.db QUERIES=bench/queries MATHLIB=mathlib4 \
     benchmarks/informalizer/run.sh
   ```

6. Set `DEEPSEEK_PROVIDER` and `TERRA_PROVIDER` to the providers selected for the comparison, then run the benchmark. Set `DEVICE=cuda` to embed on a GPU and `WORKERS` to the number of Lean servers the machine's memory allows (default 4). After an interruption, or when a stage reports requests without a usable answer, run the same command again: usable answers are journaled and not asked for again, while errors and blank, cut-off or unparseable answers are sent again. `MODELS` and `EFFORTS` select other runs, for example `EFFORTS="none low"`, and the dry run prices whatever they select.

   ```sh
   CONFIRM=yes OPENROUTER_API_KEY=... DATABASE=lean_explore.db QUERIES=bench/queries \
     MATHLIB=mathlib4 DEVICE=cuda benchmarks/informalizer/run.sh
   ```

7. Grade the review sheet. Open `benchmarks/informalizer/work/results/review/review.html` and fill in `grades.csv` in the same directory; the key from letters to runs is `review-key.json` beside that directory: keep it closed until grading is done. `faithful` is 0 when the description is wrong or misses something that changes the meaning, 1 when it is loose but a mathematician would read it correctly, 2 when it states exactly the declaration; `clear` is 0 to 2.

8. Calibrate the judge against the grades:

   ```sh
   python -m benchmarks.informalizer.calibrate \
     --review benchmarks/informalizer/work/results/review \
     --judge benchmarks/informalizer/work/results/judge \
     --out benchmarks/informalizer/work/results/calibration
   ```

9. Read the results in `benchmarks/informalizer/work/results`: `cost/cost.md`, `search/search.md`, `judge/judge.md`, `round-trip/round_trip.md` and `calibration/calibration.json`.

Each current run sends 10,510 requests and each per-file run about 360. The Lean checks take about 10 seconds each, so the 1,500 checks of the round trip take about an hour on four servers.

## What is compared

| Arm | Requests |
| --- | --- |
| `current` | one per declaration, built by production's `build_prompt` from `src/lean_explore/extract/informalize`: the statement without its proof and the published descriptions of its dependencies |
| `per-file` | `lean-informal plan` cuts each file into runs of declarations; a request holds the scope the file sets up (`namespace`, `section`, `open`, `variable`, local notation), the statements of the run without proofs, and the dependency descriptions those statements use most, ranked by how many of them use each and then by how rare it is in the corpus |

In `per-file`, the instructions are sent once per request instead of once per declaration, and names an attribute generates (`to_additive`, `simps`, ...) are asked for in the same request as their parent. A declaration whose scope and statement exceed the batch budget is sent through the per-declaration fallback. Each batch answer uses an explicit end marker per description so trailing commentary is left out. A plain `alias` copies its target's description, and a `reassoc` or `elementwise` lemma copies its parent's with one fixed sentence; neither needs a request. `lean-informal assemble` checks each answer against the names its request listed. Names the planner cannot find in the source, and names an answer leaves out, are sent with the current prompt; their cost counts toward `per-file`.

| Role | Model |
| --- | --- |
| Generation | `deepseek/deepseek-v4.1-flash` at temperature 0.3, and `openai/gpt-6.1-terra`, which takes no temperature; both with reasoning effort `none` |
| Reference, not regenerated | the published descriptions, written by `google/gemini-3-flash-preview` |
| Judge | `anthropic/claude-haiku-5.5` at reasoning effort `low`, a family that wrote none of the compared descriptions |
| Back-translation | `anthropic/claude-sonnet-5.5`, stronger than the judge because its theorems must elaborate against Mathlib, at reasoning effort `low`, the lowest it accepts |
| Search embeddings | `Qwen/Qwen3-Embedding-0.6B`, production's model |

Run labels have the form `<model>-<effort>/<arm>`, for example `terra-none/per-file`. Search, the judge and the round trip compare each run with the published descriptions and `per-file` with `current` at the same model and effort; when both `low` and `default` run, they also compare `low` with `default` at the same model and arm.

The inputs are pinned to data version `20260714_172516`, whose Mathlib declarations come from Mathlib `aae61ae084c21995ee248964a81e3750ad0db2db`; every source in the database matches its file at the recorded lines. `files.json` lists the 100 files. Mathlib's files are split into five strata of increasing size, each holding a fifth of its 302,546 declarations, and twenty files come from each stratum, preferring files that hold answers to benchmark queries. The files hold 10,510 declarations, and costs are weighted back to all of Mathlib by stratum. The selection used the build of lean-explore-bench of 12 November 2026; `select_files` repeats it with any query file.

## How quality is measured

Every measure judges a description against the Lean declaration it describes, and each follows the method of a published benchmark. They are reported together because each has a known weakness.

| Measure | Method | Source |
| --- | --- | --- |
| Search | Success@1, Success@10 and nDCG@10 over the lean-explore-bench queries whose answers lie in the 100 files | lean-explore-bench |
| Judge | the statement in its scope is split into its hypotheses and conclusion, each part is rated match, minor or major against the description, three votes per rating with the majority kept | LeanScorer, in "Mathesis" (arXiv 2506.07047); majority voting from "Formal-Informal Mathematical Alignment through and beyond Human Annotations" (CIKM 2026) |
| Round trip | a model that sees only the description writes a Lean theorem; BEq+ proves it equivalent in both directions to the Mathlib constant, read as `type_of% @_root_.Name` so that the hypotheses of `variable` lines are included | "Reliable Evaluation and Benchmarks for Statement Autoformalization" (EMNLP 2025) |
| Human review | prepare 60 declarations for blind grading, with published text and generated arms side by side; `calibrate` reports the judge's precision, recall, F1 and kappa on them | ProofNetVerif, from the same EMNLP 2025 paper |

Differences come with paired bootstrap 95% intervals over queries or declarations. A declaration a run leaves without a description counts as a failure in the judge and the round trip, so failed requests lower the run's scores instead of dropping out of them.

- Search scores the dense channel only. The descriptions of the 100 files are embedded again with production's model in float32, which reproduces their published vectors to a cosine of at least 0.9998, and every other declaration keeps its published vector. Name search, the dependency boost and the reranker are not run. On the 12 November query build, the published descriptions reach Success@10 0.428 and nDCG@10 0.284 over 353 queries; embedding them on 24 CPU cores takes about 30 minutes.
- BEq+ covers theorems and can fail to prove true equivalences. The translator and proof search can fail differently across arms; do not treat these rates as calibrated description accuracy. The round trip downloads the reference implementation of BEq+ from LeanInteract at commit `768e18ebcb5c7ec34d308768a785389eeac37798`, checks its SHA-256 and runs it unchanged.
- Calibrate the judge against independent human grades. The completed experiment has no human calibration.

## Historical planning estimates

Use the [completed experiment cost report](results/2026-12-03/README.md#account-for-all-spending) for actual spending. The estimates below describe the earlier two-model plan, including Terra, which was not executed.

The dry runs count the tokens of the exact prompts with the Qwen3 tokenizer and estimate the answers from the published descriptions. Prices are OpenRouter's list prices of 27 November 2026, in dollars per million input and output tokens: 0.14 and 0.42 for DeepSeek, 1 and 5 for Terra, 0.10 and 0.50 for Haiku, 2 and 10 for Sonnet. Reasoning tokens are billed as output. The judge and the back-translation reason at effort `low`, priced at 250 and at 1,000 reasoning tokens per request until a run measures them.

| Stage | Requests | Input tokens | Output tokens | Cost |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek, current | 10,510 | 8,450,076 | 843,576 | $1.54 |
| DeepSeek, per-file | 363 | 1,195,051 | 973,157 | $0.58 |
| Terra, current | 10,510 | 8,450,076 | 843,576 | $12.67 |
| Terra, per-file | 363 | 1,195,051 | 973,157 | $6.06 |
| Judge, 500 declarations × 5 arms × 3 votes, plus one decomposition each | 8,000 | 4,579,990 | 499,442 | $1.71 to $4.71 |
| Round trip, 300 theorems × 5 arms | 1,500 | 261,635 | 66,000 | $4.93 to $16.18 |

The four runs and the evaluation cost about $27 to $42 in total. DeepSeek caches repeated prompt prefixes, which bills the repeated instructions at its cache price: $1.10 for current and $0.54 for per-file. OpenAI caches only prefixes of at least 1,024 tokens, which these prompts do not reach. Retries and fallbacks can materially change the estimate. `score_cost` reports the recorded cost of each run from OpenRouter's own figures; an attempt the client retries after an error is not journaled, so a run with many errors costs slightly more than it reports. Missing charges and recovered journal fragments make reported costs subtotals.
Mathlib extrapolation is omitted when charges are missing, descriptions are
incomplete, or baseline answers were reused. Embedding and the Lean checks
run locally.

Both generation models reason unless told not to, Terra at `medium` and DeepSeek at `high`. With `EFFORTS=default`, generation would cost $30 if reasoning matched the visible output and $49 at three times as much.

## Files

| File | Role |
| --- | --- |
| `run.sh` | runs every stage |
| `select_files.py`, `files.json` | the choice of the 100 files |
| `export_inputs.py`, `corpus.py` | targets, dependency context and sources from the pinned data |
| `arm_current.py`, `arm_per_file.py`, `client.py`, `prompts/batch.txt` | the two arms and the journaled OpenRouter client |
| `dry_run.py`, `estimate_cost.py` | token counts and the cost estimate |
| `score_cost.py`, `score_search.py`, `comparisons.py` | measured cost, search quality and paired comparisons |
| `sample.py`, `judge.py`, `prompts/judge_*.txt` | the decomposed judge |
| `round_trip.py`, `lean_check.py`, `prompts/formalize.txt` | back-translation and BEq+ |
| `review_sheet.py`, `calibrate.py` | human review and judge calibration |
| `src/lean_explore/parser/crates/lean-informal` | the Rust planner: `plan`, `assemble` and `statements` |

## Experimental v3 prompt

`arm_batched --prompt-version v3` preserves each production declaration payload
and requests separate `title` and `statement` fields. The parser renders these as
`**Title.** Statement`, keeps valid siblings in a partial response, and sends
missing or invalid records through the existing per-declaration fallback. This
checks the response structure, not its mathematical correctness.

The prompt asks for explicit domains, hypotheses, formulas and documented use
cases. It distinguishes definitions, theorems and instances. It does not add
benchmark queries or regenerate dependency descriptions. The existing surface
statements can omit elaborated context; the prompt cannot supply missing facts
reliably.

V3 defaults to four declarations per batch. Pass `--batch-items 8` to test the
same batching as v2, or `--batch-items 2` to measure a smaller batch. Version v2
remains the default profile and keeps its original prompts and manifest format.
Use a separate output directory for each variant; resume validation rejects a
changed prompt or packing plan.

An offline candidate plan can be prepared with:

```sh
python -m benchmarks.informalizer.arm_batched \
  --inputs "$INPUTS" --out "$WORK/v3-b8" \
  --prompt-version v3 --batch-items 8 \
  --model deepseek/deepseek-v4.1-flash --temperature 0.3 \
  --reasoning-effort none --provider deepinfra --output-cap 16384 \
  --tokenizer Qwen/Qwen3-Embedding-0.6B \
  --input-price 0.14 --output-price 0.42 --dry-run
```

The prices are assumptions for this estimate, not a live quote. Retry and
fallback costs depend on the generated answers. For the full launcher, select
`COMPRESSED_ARM=batched BATCH_PROMPT_VERSION=v3`; `BATCH_ITEMS` overrides its
four-item default. The launcher includes the other configured stages, so use
the arm directly when only generating a new candidate.

For an ablation, compare saved v2 at eight items with v2 at four items,
`v3-text` at four, v3 at four, and v3 at eight. The `v3-text` profile shares v3's
semantic instructions but returns the original string envelope. V3 at two
items is an optional additional cost/quality check. Keep replacement scope,
model, provider, reasoning, output cap and embedding settings fixed. A pilot
that changes fewer modules must also restrict the saved baseline descriptions
to those modules before re-scoring. Previously inspected test queries are
useful diagnostics but cannot establish performance on an untouched holdout.

For a cost-control experiment, add `--batch-attempts 1 --max-output-tokens 4096
--output-cap 4096` to the direct batched command and use a new output directory.
A truncated, malformed or all-null batch goes directly to individual fallback;
individual requests retain the usual retry. The smaller cap limits the cost of
runaway responses, but it can also truncate a valid long answer. Check coverage
and evaluate the new descriptions before drawing a quality conclusion. The
batch-attempt policy is recorded in the plan and cannot change during resume.
Research references:

- [LeanSearch v2](https://arxiv.org/abs/2605.13137) uses dependency-grounded
  informalization and an embedding/reranking pipeline. Its retrieval scores
  use a different model and benchmark from this experiment.
- [Lean Finder](https://arxiv.org/abs/2510.15940) trains retrieval around user
  intent. Its informalization prompt separates the informal name and statement;
  its full gains cannot be attributed to that formatting choice.
- [TheoremGraph](https://arxiv.org/abs/2606.25363) combines names and signatures
  with graph expansion. A formal retrieval channel should be tested separately
  and applied to every compared arm.
- [BEq+](https://aclanthology.org/2025.emnlp-main.907/) provides an equivalence
  check for the later round-trip evaluation. Retrieval alone does not measure
  semantic faithfulness.
