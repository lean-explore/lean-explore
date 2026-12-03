"""Missing usage charges must not be reported as a complete measured cost."""

import json

import pytest

from benchmarks.informalizer.score_cost import markdown, score_run


@pytest.mark.parametrize("cost,complete", [(None, False), (0.0, True), (0.5, True)])
def test_missing_cost_suppresses_extrapolation(tmp_path, cost, complete):
    """An explicit zero is priced; an absent charge is unknown."""
    inputs, run = tmp_path / "inputs", tmp_path / "run"
    inputs.mkdir()
    run.mkdir()
    (inputs / "targets.jsonl").write_text(
        json.dumps({"name": "A", "module": "M"}) + "\n"
    )
    (run / "descriptions.jsonl").write_text(
        json.dumps({"name": "A", "description": "answer", "route": "model"}) + "\n"
    )
    record = {
        "kind": "declaration",
        "module": "M",
        "content": "answer",
        "cost": cost,
        "started": 0.0,
        "elapsed_seconds": 1.0,
    }
    (run / "journal.jsonl").write_text(json.dumps(record) + "\n")
    result = score_run(
        run,
        inputs,
        {
            "files": [{"module": "M", "stratum": 0}],
            "strata": [{"index": 0, "declarations": 100}],
        },
    )
    assert result["cost_complete"] is complete
    rendered = markdown({"m/current": result})
    if complete:
        assert result["mathlib_estimate"] == cost * 100
        assert "subtotal" not in rendered
    else:
        assert result["mathlib_estimate"] is None
        assert "subtotal" in rendered
        assert "request costs are missing" in rendered
        assert "not estimated" in rendered


def test_incomplete_coverage_never_extrapolates_partial_spend(tmp_path):
    """Known charges cannot price unfinished generation for all of Mathlib."""
    inputs, run = tmp_path / "inputs", tmp_path / "run"
    inputs.mkdir()
    run.mkdir()
    (inputs / "targets.jsonl").write_text(
        "\n".join(json.dumps({"name": name, "module": "M"}) for name in ("A", "B"))
        + "\n"
    )
    (run / "journal.jsonl").write_text(
        json.dumps(
            {
                "kind": "declaration",
                "module": "M",
                "content": "answer",
                "cost": 0.5,
                "started": 0.0,
                "elapsed_seconds": 1.0,
            }
        )
        + "\n"
    )
    # Duplicate records cannot masquerade as coverage of two declarations.
    description = json.dumps({"name": "A", "description": "answer", "route": "model"})
    (run / "descriptions.jsonl").write_text(description + "\n" + description + "\n")
    result = score_run(
        run,
        inputs,
        {
            "files": [{"module": "M", "stratum": 0}],
            "strata": [{"index": 0, "declarations": 100}],
        },
    )
    assert result["cost_complete"]
    assert not result["generation_complete"]
    assert result["coverage"]["described"] == 1
    assert result["mathlib_estimate"] is None
    assert "spend so far" in markdown({"m/current": result})


def test_recovered_journal_tail_keeps_cost_incomplete(tmp_path):
    """A recovered partial record can contain an unrecorded charge."""
    inputs, run = tmp_path / "inputs", tmp_path / "run"
    inputs.mkdir()
    run.mkdir()
    (inputs / "targets.jsonl").write_text(
        json.dumps({"name": "A", "module": "M"}) + "\n"
    )
    (run / "descriptions.jsonl").write_text(
        json.dumps({"name": "A", "description": "answer", "route": "model"}) + "\n"
    )
    (run / "journal.jsonl").write_text(
        json.dumps(
            {
                "kind": "declaration",
                "module": "M",
                "content": "answer",
                "cost": 0.5,
                "started": 0.0,
                "elapsed_seconds": 1.0,
            }
        )
        + "\n"
    )
    (run / "journal.jsonl.interrupted-123.part").write_bytes(b'{"key":')
    result = score_run(
        run,
        inputs,
        {
            "files": [{"module": "M", "stratum": 0}],
            "strata": [{"index": 0, "declarations": 100}],
        },
    )
    assert result["generation_complete"]
    assert result["calls_without_cost"] == 0
    assert result["interrupted_records"] == 1
    assert not result["cost_complete"]
    assert result["mathlib_estimate"] is None
    assert "interrupted journal record" in markdown({"m/current": result})
