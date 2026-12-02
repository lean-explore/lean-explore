# Informalization benchmark

This benchmark compares two ways of writing the natural-language descriptions that LeanExplore indexes: the current pipeline, one request per declaration, and `lean-informal`, a Rust planner that turns each Lean file into a few requests. Both run on the same 100 Mathlib files with two models, reasoning off. Cost and description quality are measured on the same declarations.

## DeepSeek comparison

Use `MODELS=deepseek EFFORTS=none`. Each approach runs once on the same
10,510 declarations. `RUN_MODE=generation` sends only these two generations
and writes their measured costs. `RUN_MODE=search` also scores search locally;
it makes no judge or back-translation requests. `RUN_MODE=full` adds those
paid evaluation stages and is the default for the full benchmark below.

After installing the dependencies in step 1 and downloading the database in
step 2, run a dry run from the checkout:

```sh
MODELS=deepseek EFFORTS=none RUN_MODE=generation \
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
Description quality still needs the paid run.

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

6. Run the benchmark. Set `DEVICE=cuda` to embed on a GPU and `WORKERS` to the number of Lean servers the machine's memory allows (default 4). After an interruption, or when a stage reports requests without a usable answer, run the same command again: usable answers are journaled and not asked for again, while errors and blank, cut-off or unparseable answers are sent again. `MODELS` and `EFFORTS` select other runs, for example `EFFORTS="none low"`, and the dry run prices whatever they select.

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
| Round trip | a model that sees only the description writes a Lean theorem; BEq+ proves it equivalent in both directions to the Mathlib constant, read as `type_of% @Name` so that the hypotheses of `variable` lines are included | "Reliable Evaluation and Benchmarks for Statement Autoformalization" (EMNLP 2025) |
| Human review | 60 declarations graded blind, the published text and the runs of the first effort side by side; `calibrate` reports the judge's precision, recall, F1 and kappa on them | ProofNetVerif, from the same EMNLP 2025 paper |

Differences come with paired bootstrap 95% intervals over queries or declarations. A declaration a run leaves without a description counts as a failure in the judge and the round trip, so failed requests lower the run's scores instead of dropping out of them.

- Search scores the dense channel only. The descriptions of the 100 files are embedded again with production's model in float32, which reproduces their published vectors to a cosine of at least 0.9998, and every other declaration keeps its published vector. Name search, the dependency boost and the reranker are not run. On the 12 November query build, the published descriptions reach Success@10 0.428 and nDCG@10 0.284 over 353 queries; embedding them on 24 CPU cores takes about 30 minutes.
- BEq+ finds about half of the true equivalences (recall 48.3, precision 98.0 on ProofNetVerif) and covers theorems only, so its rates rank the runs but understate their accuracy. The round trip downloads the reference implementation of BEq+ from LeanInteract at commit `768e18ebcb5c7ec34d308768a785389eeac37798`, checks its SHA-256 and runs it unchanged.
- LeanScorer reported an F1 of 0.92 on competition problems. Its agreement on Mathlib descriptions is what `calibrate` measures.

## Cost

The dry runs count the tokens of the exact prompts with the Qwen3 tokenizer and estimate the answers from the published descriptions. Prices are OpenRouter's list prices of 27 November 2026, in dollars per million input and output tokens: 0.14 and 0.42 for DeepSeek, 1 and 5 for Terra, 0.10 and 0.50 for Haiku, 2 and 10 for Sonnet. Reasoning tokens are billed as output. The judge and the back-translation reason at effort `low`, priced at 250 and at 1,000 reasoning tokens per request until a run measures them.

| Stage | Requests | Input tokens | Output tokens | Cost |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek, current | 10,510 | 8,450,076 | 843,576 | $1.54 |
| DeepSeek, per-file | 363 | 1,195,051 | 973,157 | $0.58 |
| Terra, current | 10,510 | 8,450,076 | 843,576 | $12.67 |
| Terra, per-file | 363 | 1,195,051 | 973,157 | $6.06 |
| Judge, 500 declarations × 5 arms × 3 votes, plus one decomposition each | 8,000 | 4,579,990 | 499,442 | $1.71 to $4.71 |
| Round trip, 300 theorems × 5 arms | 1,500 | 261,635 | 66,000 | $4.93 to $16.18 |

The four runs and the evaluation cost about $27 to $42 in total. DeepSeek caches repeated prompt prefixes, which bills the repeated instructions at its cache price: $1.10 for current and $0.54 for per-file. OpenAI caches only prefixes of at least 1,024 tokens, which these prompts do not reach. Retries and fallbacks add a few percent, and `score_cost` reports the measured cost of each run from OpenRouter's own figures; an attempt the client retries after an error is not journaled, so a run with many errors costs slightly more than it reports. Embedding and the Lean checks run locally.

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
