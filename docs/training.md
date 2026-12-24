# Training the tree ranker

The `tree` search styles order candidates with a LightGBM model (see
[Search Styles](./search-styles.md)). `lean_explore.train` trains one from
queries you have judged. Retrieval and features come from the search engine
itself, so the model is trained on what it reads when it serves.

```bash
pip install 'lean-explore[local,tree]'
```

You need an index directory with a text index, as the
[extraction pipeline](./extraction-pipeline.md) builds.

## Judged queries

One JSON object per line:

```json
{"id": "q1", "query": "sum of two even numbers is even", "judgments": {"Even.add": 3}, "split": "train", "query_type": "prose"}
```

| Field | Meaning |
|---|---|
| `id` | Unique in all the files you train on; a repeated id is refused. Merge queries with the same text yourself, or copies can land on both sides of a validation split. |
| `query` | The search text. |
| `judgments` | Grade by declaration name, 0 to 3. Grades of 2 and 3 count as answers in scores. A candidate that is not listed gets 0. |
| `split` | `train` (the default) is trained on. Any other split is only scored. |
| `query_type` | Scores are also reported for each type. `all` is taken by the total. |
| `packages` | Optional package filter, as in a search. |

## Steps

```bash
# Optional: more training queries, from titles and docstrings
python -m lean_explore.train synthesize DATA synthetic.jsonl --exclude judged.jsonl

# Candidates and features (loads the embedding model)
python -m lean_explore.train features DATA judged.jsonl features/judged
python -m lean_explore.train features DATA synthetic.jsonl features/synthetic

# Train, with 5-fold cross-validation scores
python -m lean_explore.train fit features/judged --extra features/synthetic \
    --folds 5 --output model/tree_ranker.txt

# Score a held-out split, beside plain rank fusion
python -m lean_explore.train evaluate model/tree_ranker.txt features/judged \
    --split development
```

One in eight judged training queries is held out to decide when training stops.
Queries given with `--extra` are never held out; only their `train` split is
used. The model leaves out the
`package` feature, so that it also suits packages it never saw.

To train with an [embedding view](./search-styles.md), pass
`--embedding-view DIRECTORY` to every `features` command, and `--view-depth N`
if its nearest declarations should join the candidates. The model's metadata
file records the view, and the engine refuses another one.

Serve the model by pointing `LEAN_EXPLORE_TREE_MODEL` at it. Keep the
`.meta.json` file beside it.

## Private queries

Feature files hold query ids, types, grades and features, but no query text.
They and the model are still derived from the queries. If your queries are
private, keep all of these files private too.
