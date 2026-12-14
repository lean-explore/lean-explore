# Search Styles

A search style names how LeanExplore ranks the candidates it retrieves. Every
search runs one style; `reranker` is the default and is the ranking LeanExplore
used before styles existed.

| Style | Retrieval | First stage | Then | Needs |
|---|---|---|---|---|
| `fusion` | name BM25, embeddings | rank fusion + dependency boost | — | — |
| `reranker` (default) | name BM25, embeddings | rank fusion + dependency boost | cross-encoder on the first `rerank_top` | the reranker model |
| `tree` | name BM25, embeddings, text BM25 | tree model over every candidate | — | text index, tree model, LightGBM |
| `tree+reranker` | as `tree` | tree model | cross-encoder on the first `rerank_top` | as `tree`, and the reranker model |
| `tree+jev` | as `tree` | tree model | Jev reorders the first 20 | as `tree`, and an OpenRouter API key |

## Choosing a style

```python
results = await engine.search("continuous image of a compact set", ranking="tree+jev")
response = await service.search("Finset.card_union_le", ranking="tree")
```

The CLI takes `--ranking` (`lean-explore search "..." --ranking tree`), the API
client a `ranking` argument, and both MCP search tools a `ranking` parameter.
The remote API decides which styles it offers; asking for another one is an
error that lists them.

Without a `ranking`, a search runs the engine's default: the `default_ranking`
argument of `SearchEngine`, else the `LEAN_EXPLORE_RANKING` environment
variable, else `reranker`.

When a search names a style that cannot run here (its files, LightGBM or API key
are missing), it fails with `SearchStyleError` saying why. When the *default*
cannot run, the engine logs a warning once and falls back: `tree+jev` to
`tree`, `tree+reranker` to `reranker`, `tree` to `reranker`.

`rerank_top` works as before in the styles that use the cross-encoder; `0` or
`None` skips it. The other styles ignore it.

## The stages

**Retrieval.** The name channel is BM25 over declaration names, in two
tokenizations (dotted parts and whole names); the semantic channel is FAISS over
the embeddings of the declarations' descriptions. The tree styles search FAISS
exactly (every inverted list) and add a third channel, BM25 over each
declaration's name, docstring and the first 1,500 characters of its source,
from the text index. Each channel returns up to 1,000 candidates by default
(`faiss_k`, `bm25_k`; `LEAN_EXPLORE_TREE_DENSE_DEPTH` sets the dense depth of
the tree styles alone).

The tree styles' exact search reads every stored embedding. On a server with a
CUDA device the engine holds those embeddings on the GPU (4 bytes a value: 4.5
GB for 1.2 million declarations at 1,024 dimensions) and the embedding view, if
the tree model uses one, beside them in half precision as on disk (10 GB for
1.25 million declarations at 4,096 dimensions). The exact search and the
candidates' similarities are then one matrix product each: a few milliseconds
instead of a quarter of a second on the CPU. The results are the CPU's up to
floating-point rounding: similarities agree to about 1e-7, so two declarations
whose similarities are that close can swap places. `LEAN_EXPLORE_GPU_SEARCH=0`
keeps everything on the CPU; the default uses a GPU when one has the memory
free, and a search falls back to the CPU if the device fails. The other styles
do not use it.

The BM25 channels need no embedding, so a tree search runs them while the
query is embedded; a view with a model of its own embeds the query at the same
time as the engine's model.

`LEAN_EXPLORE_FAST_NAME_SEARCH=1` makes the name channel faster on large
indices. BM25+ scores every declaration, and those matching no query word
share one lowest score; picking the best 1,000 of a million scores that are
mostly equal takes about 0.2 s. The setting picks among the declarations that
score above the lowest instead (milliseconds). The scores, and every declaration
scoring more than the last one kept, are the same either way. Declarations
with equal name scores come in index order with the setting and in an
arbitrary order without it. Names are short, so equal scores are common, and
the styles read name ranks: on 640 benchmark queries the first ten results of
`tree` changed for about a third of the queries and the first result for under
1%, with the same MRR@10 (within 0.1). It is off by default so that results
stay exactly as they were.

**First stage.** `fusion` fuses the name and semantic rankings and boosts
declarations many others depend on. `tree` describes every candidate of the
three channels with 40 features (channel scores and ranks, word overlaps
between the query and the name, statement, description and docstring, the kind
of declaration, how many declarations use it, and the form of the query) and
scores them with a LightGBM ranking model. The features are those the model was
trained with; `lean_explore.search.tree_ranker.FEATURES` lists them, and a
model that names any other feature is refused. Retrieval, features and scoring
run in the engine's own worker threads (`LEAN_EXPLORE_SEARCH_WORKERS`, default
4), not on the event loop, in every style; the first tree search also checks
and loads the tree's files there, and searches that arrive meanwhile wait for
it in a worker, never on the event loop.

An engine owns threads and connections: close it with `await engine.close()`
or use it as `async with SearchEngine() as engine:` (`Service` has the same
two). Closing cancels queued work, waits for running work off the event loop
and closes the decision models' connections; searches afterwards fail.

**Reranker.** The cross-encoder scores the first `rerank_top` candidates and
its score is combined with lexical and structural signals
(see [Reranker Scoring](./reranker-scoring.md)).

**Decider.** A decision model sees the query and the first results and scores
each one; the results are reordered by that score, with the earlier order
breaking ties, and the rest are left as they were. A decider never fails a
search: on an error, a timeout, an open circuit breaker, an answer of the
wrong shape or anything a decider raises, the order is kept.
`jev` is Jev, reached through OpenRouter's decision endpoint:

- every request sets `provider.zdr`, so it is routed only to endpoints with
  zero data retention;
- one listwise request asks one yes/no question per candidate, each shown as
  its name, its statement up to `:=` (800 characters) and its description (600
  characters);
- the whole decision, one retry included, is cut off at
  `LEAN_EXPLORE_JEV_TIMEOUT` seconds (default 2); 408, 429 and 5xx answers are
  retried once while time remains; the deadline cancels the request itself,
  so nothing keeps running after it;
- after three failures in a row the circuit opens for five minutes; then one
  search at a time probes the model, and the circuit closes when a probe
  succeeds and opens for another five minutes when it fails; a probe holds
  its place for as long as its request can last, and an answer that arrives
  after it was replaced is ignored;
- requests go out from one background thread with one connection pool,
  whichever event loop the search runs on, and `aclose()` closes it;
- each call logs its status, latency and cost, never the query.

`JEV_OPENROUTER_API_KEY` (or `OPENROUTER_API_KEY`) holds the key;
`LEAN_EXPLORE_JEV_MODEL` (default `jev-1.14`), `LEAN_EXPLORE_JEV_ENDPOINT` and
`LEAN_EXPLORE_JEV_TOP_N` (default 20) change the model, endpoint and number of
results reordered. Another decision model plugs in through the `Decider`
protocol in `lean_explore.search.deciders`: pass it as
`SearchEngine(deciders={"jev": my_decider})`, or register a name in
`make_decider` and add a style that uses it.

## Package filters

Old package names in a filter also match the packages' current names, in every
style: `PhysLean` and `HepLean` match Physlib, and `lean4` matches Init, Std and
Lean. Before, such a filter returned nothing. For literal filtering, pass
`package_aliases=False` to `SearchEngine` or set
`LEAN_EXPLORE_PACKAGE_ALIASES=0`.

Package filters keep only declarations of the named packages in every style.
Old names also match their current ones: `PhysLean` and `HepLean` match
`Physlib` too, and `lean4` matches `Init`, `Std` and `Lean`. The name given is
kept, so a dataset from before a rename still answers its old name. The tree
styles filter by the text index's record of each package and check the result
against the database.

## Files

The tree styles read two files beside the FAISS and BM25 indices:

| File | Default | Override |
|---|---|---|
| Text index | `<data directory>/text_index/` | `text_index_path=`, `LEAN_EXPLORE_TEXT_INDEX` |
| Tree model | `<data directory>/tree_ranker.txt` | `tree_model_path=`, `LEAN_EXPLORE_TREE_MODEL` |
| Embedding view (optional) | `<data directory>/embedding_view/` | `embedding_view_path=`, `LEAN_EXPLORE_EMBEDDING_VIEW` |

The extraction pipeline builds the text index with the other indices
(`lean_explore.extract.index.build_text_index`). It holds BM25 weights over
declaration text and, for every declaration, the token sets and attributes the
features read. A text index is only valid for the database it was built from:
it records a digest of everything it read (every declaration's id, name,
module, docstring, source, description and dependencies, in full), and the
engine computes the same digest from the database once, in a worker thread
(about four seconds for 400,000 declarations). An index built before a
change to any of those, however small, is refused. `extract --update`
removes the text index whenever one of them changed, also when the other
indices stay valid (a new proof under an unchanged statement). Files that are
present but cannot be loaded (another format, a damaged file, a model LightGBM
rejects) make the tree styles unavailable like missing ones: a requested style
is an error and a default falls back.
The tree model is not part of the downloadable data yet, so the tree styles run
only where a model has been installed. Install LightGBM with
`pip install 'lean-explore[tree]'`.

### An additional embedding view

The retrieval embeddings are of each declaration's description alone. A tree
model can also read a second embedding of every declaration, of another text
and possibly from another model: an *embedding view*. The built-in `combined`
view embeds the name, the statement (the source up to the `:=` that starts the
body) and the description together; `formal` embeds the name and the
statement. For each candidate the tree then gets four more features
(`view_sim`, `view_rank`, `view_gap`, `view_z`): its similarity to the query in
the view, and that similarity's rank, distance from the best, and z-score
among the candidates.

The view can also be a fourth retrieval channel: its nearest declarations (an
exact search) join the candidates of the other three before they are scored.
How many is part of what the model was trained with (`retrieval_depth` in its
metadata, below; 0 means the view only describes the other channels'
candidates) and can be overridden with `LEAN_EXPLORE_VIEW_DEPTH`. Retrieval
keeps the view's vectors in memory in single precision (1.6 GB for 400,000
declarations at 1,024 dimensions); a view read only for features is
memory-mapped.

Whether a view is used is a property of the tree model: one trained with these
feature names needs a view, and any other never opens one. So switching is a
matter of pointing `LEAN_EXPLORE_TREE_MODEL` and `LEAN_EXPLORE_EMBEDDING_VIEW`
at a matching pair. The model's metadata records the view it was trained with
(its text, its embedding model and its width), and when the tree's files load
the engine checks the view against it, against the text index (same
declarations, by the same digest) and against the width of the query
embeddings. A model without a fitting view makes the tree styles unavailable,
as a missing text index does: a requested style is an error and a default
falls back.

When the view was built with the engine's own embedding model, the query's
embedding is reused and a search costs nothing more than a lookup. A view from
another model loads that model once, in half precision on a GPU, and embeds
each query with it too; one query is embedded when the view loads, to check
that the model can.

Build a view with the extraction's index step by setting
`LEAN_EXPLORE_EMBEDDING_VIEW_MODEL` (and optionally
`LEAN_EXPLORE_EMBEDDING_VIEW_NAME`, default `combined`), or call
`lean_explore.extract.index.build_embedding_view`. Without the variable none is
built. The vectors are stored in half precision: 0.8 GB for 400,000
declarations at 1,024 dimensions. `extract --update` removes the view whenever
it removes the text index.

### Model metadata

A tree model file may have a metadata file beside it, named like the model
with `.meta.json` added (`tree_ranker.txt.meta.json`), written with
`lean_explore.search.tree_ranker.write_model_meta`:

```json
{
 "format": 1,
 "packages": ["Init", "Lean", "Mathlib", "Std"],
 "embedding_view": {
  "view": "combined",
  "model": "Qwen/Qwen3-Embedding-0.6B",
  "dimension": 1024,
  "retrieval_depth": 0
 }
}
```

`embedding_view` is required by a model that reads the view's features.
`packages` is required by a model that reads the `package` feature: it is the
package of each code in training. A text index numbers its packages in sorted
order, so registering a package shifts the codes after it; the engine gives
the model the codes it was trained with, and -1 for a package it never saw. A
model that needs either and does not record it is refused. A model that reads
neither needs no metadata.

### Replacing an index that is being served

The text index and the embedding view are never rewritten in place. A build
writes a new subdirectory (a generation) and then replaces the one-line
`CURRENT` file naming the published generation, which is atomic; older
generations are removed afterwards. An engine that has an index open keeps
reading the generation it loaded, including memory-mapped vectors, and picks
up a new one only when it is restarted. A directory without `CURRENT`, as
earlier versions wrote, is still read. Run one build at a time per directory.

## Calling the decision model outside a lock

A server that runs one search at a time (one GPU model, one lock) should not
hold its lock during the decision model's network call. `retrieve(...)` takes
the arguments of `search` and stops before that call; it returns a
`PendingSearch` holding the query, the limit, the style that ran, the decision
model and the candidates (as `Declaration` objects, the decider's whole head).
`decide(pending)` finishes that search and can run after the lock is released.
Nothing is resolved again in between: a search that fell back stays fallen
back, and one that started with a decision model calls that same model, even
if the configuration changed meanwhile. `search` is `decide(retrieve(...))`.

## Tracing

`capture_search_trace()` records, besides the existing fields, the style that
ran (`ranking`) and the time spent in each stage: `retrieval_ms` (embedding and
the channels), `features_ms`, `tree_ms`, `loading_ms` (reading declarations
from the database), `reranking_ms` and `decision_ms`, with the decider's
`decision_status` and `decision_cost`.
