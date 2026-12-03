"""V3 response boundaries, fallback behavior and versioned offline runs."""

import argparse
import json
from dataclasses import replace

import pytest

from benchmarks.informalizer import arm_batched
from benchmarks.informalizer.client import Journal, ModelSettings, prompt_digest
from benchmarks.informalizer.inputs import read_jsonl, write_jsonl


def target(name):
    """A minimal declaration with a published description for dry runs."""
    return {
        "name": name,
        "module": "M",
        "docstring": "Keep the supplied assumption.",
        "source_text": f"theorem {name} (n : Nat) : n = n := by rfl",
        "dependencies": [],
        "published": "**Reflexivity.** Every natural number equals itself.",
    }


def test_structured_reply_preserves_formula_and_normalizes_heading():
    """Title formatting is deterministic while mathematical text stays intact."""
    reply = json.dumps(
        {"A": {"title": "**A bound.**", "statement": r"If $x>0$, then $\|x\|=x$."}}
    )
    assert arm_batched.parse_response(reply, ("A",), prompt_version="v3") == {
        "A": r"**A bound.** If $x>0$, then $\|x\|=x$."
    }
    assert not arm_batched.accepts_response(reply, ("A",), "v2")
    assert not arm_batched.accepts_response('{"A":"Old format"}', ("A",), "v3")


@pytest.mark.parametrize(
    "bad",
    [
        "null",
        '"old format"',
        "[]",
        "{}",
        '{"title":"x","statement":""}',
        '{"title":"","statement":"x"}',
        '{"title":"x","statement":5}',
        '{"title":"x","title":"y"}',
        '{"title":"x","statement":"y","statement":"z"}',
        '{"title":"x","statement":"y","extra":"z"}',
        '{"title":"two\\nlines","statement":"y"}',
        '{"title":"\\ud800","statement":"y"}',
        '{"title":"x","statement":"\\ud800"}',
        '{"title":"**.**","statement":"y"}',
    ],
)
def test_invalid_structured_sibling_cannot_discard_valid_answer(bad):
    """Invalid records trigger fallback for their own name only."""
    reply = '{"A":{"title":"A fact","statement":"A holds."},"B":' + bad + "}"
    diagnostics = []
    result = arm_batched.parse_response(reply, ("A", "B"), diagnostics, "v3")
    assert result == {"A": "**A fact.** A holds."}
    assert len(diagnostics) == 1
    assert arm_batched.accepts_response(reply, ("A", "B"), "v3")


def test_duplicate_outer_name_is_missing_even_when_values_match():
    """Nested validation cannot weaken the exact-name uniqueness rule."""
    entry = '{"title":"A","statement":"A holds."}'
    reply = '{"A":' + entry + ',"A":' + entry + ',"B":' + entry + "}"
    assert arm_batched.parse_response(reply, ("A", "B"), prompt_version="v3") == {
        "B": "**A.** A holds."
    }


def test_profiles_keep_identical_payloads_and_bind_different_manifests(tmp_path):
    """Changing the task or response contract cannot silently resume old batches."""
    entries = [target("A"), target("B")]
    plans = {
        v: arm_batched.build_plan(entries, {}, prompt_version=v)
        for v in arm_batched.PROMPT_VERSIONS
    }
    records = {
        v: json.loads(
            p.batches[0].request.prompt[len(arm_batched.shared_instructions(v)) :]
        )
        for v, p in plans.items()
    }
    assert records["v2"] == records["v3-text"] == records["v3"]
    assert len({p.batches[0].request.prompt for p in plans.values()}) == 3
    assert plans["v2"].current == plans["v3"].current
    args = argparse.Namespace(
        batch_items=8, max_prompt_tokens=6000, max_output_tokens=16384, tokenizer=None
    )
    old = arm_batched.plan_manifest(plans["v2"], args)
    assert old["version"] == 2 and "prompt_version" not in old
    arm_batched.bind_plan(tmp_path, old)
    with pytest.raises(ValueError, match="plan changed"):
        arm_batched.bind_plan(tmp_path, arm_batched.plan_manifest(plans["v3"], args))
    text_body = arm_batched.shared_instructions("v3-text").partition(
        "Return exactly one JSON object."
    )[0]
    structured_body = arm_batched.shared_instructions("v3").partition(
        "Return exactly one JSON object."
    )[0]
    assert text_body == structured_body


@pytest.mark.asyncio
async def test_v3_partial_reply_uses_current_fallback_then_resumes(
    tmp_path, monkeypatch
):
    """Structured batch output and unchanged individual fallback assemble once."""
    plan = arm_batched.build_plan([target("A"), target("B")], {}, prompt_version="v3")
    settings = ModelSettings(model="test")
    sent = []

    async def fake_send(requests, settings, journal, concurrency):
        for request in requests:
            if journal.answered(request) is not None:
                continue
            sent.append(request.key)
            content = (
                json.dumps(
                    {"A": {"title": "A fact", "statement": "A holds."}, "B": None}
                )
                if request.kind == "batch"
                else "**B fact.** B holds."
            )
            journal.append(
                {
                    "key": request.key,
                    "content": content,
                    "prompt_sha256": prompt_digest(request.prompt),
                    "max_tokens": request.max_tokens,
                    "json_output": request.json_output,
                }
            )
        return journal.records

    monkeypatch.setattr(arm_batched, "run_requests", fake_send)
    summary = await arm_batched.generate(plan, tmp_path, settings, 1)
    assert summary["missing"] == 0 and summary["fallback_requests"] == 1
    rows = {r["name"]: r for r in read_jsonl(tmp_path / "descriptions.jsonl")}
    assert rows["A"]["description"] == "**A fact.** A holds."
    assert rows["B"]["route"] == "fallback"
    assert sent == [plan.batches[0].request.key, "fallback:B"]
    reopened = Journal(tmp_path / "journal.jsonl")
    reopened.bind(settings)
    assert reopened.answered(
        replace(plan.current["B"], key="fallback:B", kind="fallback")
    )
    await arm_batched.generate(plan, tmp_path, settings, 1)
    assert len(sent) == 2


@pytest.mark.parametrize("version,count", [("v2", 1), ("v3-text", 2), ("v3", 2)])
def test_cli_default_batch_sizes_are_profile_specific(
    tmp_path, monkeypatch, version, count
):
    """The offline CLI makes v3 groups of four while retaining the v2 default."""
    inputs = tmp_path / "inputs"
    output = tmp_path / "output"
    write_jsonl(inputs / "targets.jsonl", (target(f"A{i}") for i in range(5)))
    write_jsonl(inputs / "context.jsonl", [])
    monkeypatch.setattr(
        "sys.argv",
        [
            "batched",
            "--inputs",
            str(inputs),
            "--out",
            str(output),
            "--prompt-version",
            version,
            "--dry-run",
        ],
    )
    monkeypatch.setattr(arm_batched, "require_parser", lambda: None)

    def no_send(*args, **kwargs):
        raise AssertionError("dry run must not generate")

    monkeypatch.setattr(arm_batched, "generate", no_send)
    arm_batched.main()
    plan = json.loads((output / "plan.json").read_text())
    assert len(plan["batches"]) == count
    assert not (output / "journal.jsonl").exists()
    estimate = json.loads((output / "estimate.json").read_text())
    assert estimate["overall"]["requests"] == count
