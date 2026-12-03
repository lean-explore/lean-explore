"""Check frozen samples and reject incomplete or contradictory judge output."""

import json

import pytest

from benchmarks.informalizer.inputs import write_jsonl
from benchmarks.informalizer.judge import load_saved_parts, parts_of, ratings_of
from benchmarks.informalizer.sample import named_references

PART = {"id": "P1", "role": "conclusion", "text": "The two objects are equal."}


def test_frozen_sample_preserves_order_and_rejects_missing_names(tmp_path):
    """Use exactly the requested sample instead of shuffling an extracted subset."""
    references = tmp_path / "references.jsonl"
    names = tmp_path / "names.json"
    write_jsonl(references, [{"name": "A"}, {"name": "B"}])
    names.write_text('["B", "A"]')
    assert [r["name"] for r in named_references(references, names)] == ["B", "A"]
    for value in ('["A", "A"]', '["Missing"]', "[]", "{}"):
        names.write_text(value)
        with pytest.raises(ValueError):
            named_references(references, names)


def test_saved_checklist_requires_complete_unique_valid_parts(tmp_path):
    """Refuse a checklist that could silently omit or overwrite a reference."""
    path = tmp_path / "parts.jsonl"
    row = {"name": "A", "parts": [PART]}
    write_jsonl(path, [row])
    assert load_saved_parts(path, [{"name": "A"}]) == {"A": [PART]}
    with pytest.raises(ValueError, match="cover"):
        load_saved_parts(path, [{"name": "B"}])
    write_jsonl(path, [row, row])
    with pytest.raises(ValueError, match="Duplicate"):
        load_saved_parts(path, [{"name": "A"}])
    assert parts_of(json.dumps({"parts": [PART, PART]})) is None
    assert parts_of(json.dumps({"parts": [dict(PART, text=" ")]})) is None


def test_ratings_require_every_part_once_and_explicit_extra_claim_grade():
    """Reject duplicate, unknown and absent ratings instead of inflating scores."""
    entry = {"id": "P1", "rating": "match"}
    assert ratings_of(json.dumps({"ratings": [entry], "unsupported": "none"}), [PART])
    for value in (
        {"ratings": [entry]},
        {"ratings": [entry, entry], "unsupported": "none"},
        {"ratings": [entry, {"id": "P2", "rating": "match"}], "unsupported": "none"},
        {"ratings": [], "unsupported": "none"},
    ):
        assert ratings_of(json.dumps(value), [PART]) is None
