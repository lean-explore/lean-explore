# Integrate the batched informalizer into indexing

Keep the current production profile as the default. Use this branch to review the benchmark and add an optional V3 profile. The benchmark does not switch the extraction pipeline or deploy an index.

## Add the generation profile

1. Add an explicit profile setting, such as `current` or `v3-b8-cap4096`, to the extraction configuration. Store the model, provider, reasoning setting, temperature, prompt hash, packing limits, and retry policy with each run. Treat a change to any of them as a new profile revision.
2. Move the reusable packing and response validation from `benchmarks/informalizer/arm_batched.py` into `src/lean_explore/extract/informalize/`. Keep benchmark commands outside production imports. Preserve `build_prompt` as the individual fallback.
3. Add the batched path at `process_layer` in `generation.py`. Form groups within one module and one dependency layer. Resolve descriptions from earlier layers before packing the next layer. Preserve the declaration name, statement, docstring, and ordered dependency descriptions used by the current prompt.
4. Pack at most eight declarations and 6,000 proxy tokens per rendered prompt. Use the V3 `title`/`statement` schema. Set the response cap to 4,096 tokens, allow one batch attempt, and retain two total attempts for each individual fallback. Pin the provider and disable provider fallback. Disable nested SDK and production-client retries in the budgeted runner so its explicit attempt policy controls every paid call. Use a provider spending limit and a durable request budget in the job runner; an output-token cap alone is not a dollar cap.
5. Validate every returned name against the batch. Keep valid records from partial responses. Send missing, null, duplicate, malformed, or truncated records to the individual fallback. Reject ambiguous records. Require complete declaration coverage before publishing the extraction result.
6. Render each valid V3 record as the existing informalization string (`**Title.** Statement`) before passing it to the database writer. Preserve the fallback text as returned by the current prompt. Record which route produced each declaration.

The experiment froze dependency descriptions from the published database. A live extraction uses newly generated descriptions from preceding dependency layers. Test that difference before using the benchmark's quality estimates for a complete rebuild.

## Version the cache

The existing cache lookup uses the declaration name and statement text. That key cannot distinguish current descriptions from V3 descriptions. The cache can also read other databases, so a fresh output database alone does not force fresh V3 generation.

Include the profile fingerprint in cache writes and reads, or filter cache entries by a stored fingerprint. Treat entries without provenance as current-only. Include the prompt version and model settings in the fingerprint. Preserve the old cache for current-profile jobs. Test that a V3 run cannot silently reuse a current-profile answer.

Keep journal resume validation strict. Reuse an answer only when its prompt hash, output cap, model settings, and expected output format match. Keep partial journal tails for inspection and resume without losing valid earlier records. Count charged failed requests and fallback requests in the run's cost.

## Build and validate an index

Run a small dependency-complete extraction with the optional profile. Check exact name coverage, cache separation, restart behavior, and the final text stored for every declaration. Review mathematical failures on a fresh sample with blinded human grades. Include generated declarations, instances, hypotheses that appear only in elaborated types, and partial model responses.

Rebuild embeddings for every changed informalization. Publish the descriptions and their matching embeddings as one index version, and retain the prior index for rollback. The search request path needs no new informalizer call.

Use the [saved benchmark](results/2026-12-03/README.md) to compare cost and fidelity. Do not select a production winner from a single automatic-judge score. V1, V3, and the corrected V3 make different tradeoffs; use the Lean evidence and human review to choose a profile.