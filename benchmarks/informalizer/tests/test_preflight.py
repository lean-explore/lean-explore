"""Check that missing search data is rejected before generation."""

import pytest

from benchmarks.informalizer.inputs import write_jsonl
from benchmarks.informalizer.preflight import check_queries


def test_queries_must_cover_the_targets(tmp_path):
    """Existing files alone do not guarantee that search can be scored."""
    inputs = tmp_path / "inputs"
    write_jsonl(inputs / "targets.jsonl", [{"name": "A"}])
    queries = tmp_path / "queries.jsonl"
    query = {"id": "q", "query": "test", "bucket": "Formal", "answers": []}
    write_jsonl(queries, [query])
    with pytest.raises(ValueError, match="No queries"):
        check_queries(inputs, queries)
    query["answers"] = [{"name": "A", "grade": 2}]
    write_jsonl(queries, [query])
    assert check_queries(inputs, queries) == 1
