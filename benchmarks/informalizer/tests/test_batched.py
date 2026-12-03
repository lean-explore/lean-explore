"""Check independent prompt batching, strict responses and offline resume."""

import argparse
import json
from dataclasses import asdict, replace

import pytest

from benchmarks.informalizer import arm_batched
from benchmarks.informalizer.arm_current import declaration_request
from benchmarks.informalizer.client import Journal, ModelSettings, prompt_digest
from benchmarks.informalizer.inputs import write_jsonl
from lean_explore.extract.informalize import statement


def target(name="A", module="M", source=None):
    """Make a target whose statement and docstring must survive batching."""
    return {
        "name": name,
        "module": module,
        "source_text": source or f"theorem {name} (n : Nat) : n = n := by rfl",
        "docstring": 'A docstring with {braces}, "quotes" and a newline.\nSecond line.',
        "dependencies": ["D", "Eq", "E"],
        "published": "**Reflexivity.** Equality.",
    }


def append_answer(journal, request, content, finish="stop"):
    """Save a response with the request metadata the real journal checks."""
    journal.append(
        {
            "key": request.key,
            "kind": request.kind,
            "module": request.module,
            "prompt_sha256": prompt_digest(request.prompt),
            "content": content,
            "max_tokens": request.max_tokens,
            "json_output": request.json_output,
            "finish_reason": finish,
        }
    )


@pytest.mark.parametrize("with_parser", [False, True])
def test_payload_is_exact_production_suffix(monkeypatch, with_parser):
    """Statements, docstrings, dependency order and truncation remain unchanged."""
    parser = pytest.importorskip("lean_source_parser") if with_parser else None
    monkeypatch.setattr(statement, "_load_parser", lambda: parser)
    entry = target("N.quoted_name")
    descriptions = {"D": "d" * 400, "E": "Last dependency", "Eq": "common"}
    original = declaration_request(entry, 0, descriptions, "declaration")
    plan = arm_batched.build_plan([entry], descriptions)
    prompt = plan.batches[0].request.prompt
    records = json.loads(prompt[len(arm_batched.shared_instructions()) :])
    assert records == [
        {
            "name": entry["name"],
            "payload": original.prompt[
                original.prompt.index(arm_batched.PAYLOAD_MARKER) :
            ],
        }
    ]
    assert records[0]["payload"].index("- D:") < records[0]["payload"].index("- E:")
    assert "d" * 253 + "..." in records[0]["payload"]
    assert "{braces}" in records[0]["payload"]
    assert ("by rfl" in records[0]["payload"]) is (not with_parser)


def test_shared_instructions_have_no_unexpanded_template_fields():
    """Formatting the shared prefix does not interpret declaration data."""
    instructions = arm_batched.shared_instructions()
    assert "{name}" not in instructions
    assert "{informal_name}" in instructions
    assert "Do not borrow hypotheses" in instructions
    assert "standalone description" in instructions


def test_packing_is_module_local_deterministic_and_item_bounded():
    """Input order does not change module-local requests or their names."""
    entries = [target("B", "M2"), target("C"), target("A"), target("D")]
    first = arm_batched.build_plan(entries, {}, batch_items=2)
    second = arm_batched.build_plan(list(reversed(entries)), {}, batch_items=2)
    assert [b.names for b in first.batches] == [("A", "C"), ("D",), ("B",)]
    assert [b.request.prompt for b in first.batches] == [
        b.request.prompt for b in second.batches
    ]
    assert all(len(b.names) <= 2 for b in first.batches)


def test_budget_counts_full_rendered_prompt_and_oversized_uses_current():
    """Instructions and envelope count toward packing; large records fall back."""
    entries = [target("A"), target("B"), target("C", source="def C := " + "x" * 10000)]
    single = declaration_request(entries[0], 0, {}, "declaration")
    budget = len(arm_batched.render_batch([single])) + 2
    plan = arm_batched.build_plan(entries, {}, max_prompt_tokens=budget, count=len)
    assert [b.names for b in plan.batches] == [("A",), ("B",)]
    assert all(len(b.request.prompt) <= budget for b in plan.batches)
    assert len(plan.fallbacks) == 1
    baseline = declaration_request(entries[2], 2, {}, "declaration")
    assert plan.fallbacks[0].prompt == baseline.prompt
    assert plan.fallbacks[0].max_tokens is None
    assert not plan.fallbacks[0].json_output


@pytest.mark.parametrize(
    "reply",
    [
        "[]",
        "not json",
        '```json\n{"A":"one"}\n```',
        '{"A":"one"} trailing',
    ],
)
def test_malformed_mappings_are_rejected(reply):
    """Malformed JSON and nonobject replies never get repaired."""
    with pytest.raises(ValueError):
        arm_batched.parse_response(reply, ("A", "B"))
    assert not arm_batched.accepts_response(reply, ("A", "B"))


@pytest.mark.parametrize(
    "bad",
    [
        '"B":"one","B":"two"',
        '"B":"one","B":"one"',
        '"B (theorem)":"invented"',
        '"B":null',
        '"B":["text"]',
        '"B":{"nested":"text"}',
        '"B":"\\ud800"',
        '"B":" "',
    ],
)
def test_bad_fields_leave_valid_siblings_available(bad):
    """Only unique requested UTF-8 strings survive per-field validation."""
    diagnostics = []
    reply = '{"A":"good",' + bad + "}"
    assert arm_batched.parse_response(reply, ("A", "B"), diagnostics) == {"A": "good"}
    assert diagnostics
    assert arm_batched.accepts_response(reply, ("A", "B"))
    assert not arm_batched.accepts_response("{" + bad + "}", ("A", "B"))


def test_unknown_fields_do_not_discard_exact_names():
    """Unknown entries remain diagnostic without losing an exact-name answer."""
    diagnostics = []
    assert arm_batched.parse_response(
        '{"A":"good","Unknown":"extra"}', ("A",), diagnostics
    ) == {"A": "good"}
    assert diagnostics[0]["reason"] == "unrequested-name"


def test_payload_marker_in_name_and_data_preserves_exact_payload():
    """Markers in user data cannot move the production payload boundary."""
    entry = target("«**Declaration Name:**»")
    entry["docstring"] = "Doc **Declaration Name:** text"
    request = declaration_request(
        entry, 0, {"D": "Dependency **Declaration Name:**"}, "declaration"
    )
    template = arm_batched.PROMPT_PATH.read_text(encoding="utf-8")
    prefix = template.partition(arm_batched.PAYLOAD_MARKER)[0].format(
        name=entry["name"]
    )
    expected = request.prompt[len(prefix) :]
    assert expected.startswith("**Declaration Name:** " + entry["name"])
    assert arm_batched.declaration_payload(request) == expected
    assert "Doc **Declaration Name:** text" in expected
    assert "Dependency **Declaration Name:**" in expected
    with pytest.raises(ValueError, match="production prompt prefix"):
        arm_batched.declaration_payload(
            replace(request, prompt="modified" + request.prompt)
        )


def test_partial_mapping_preserves_only_exact_nonempty_names():
    """Missing and blank entries can fall back without repeating valid entries."""
    assert arm_batched.parse_response('{"A":" text ","B":" "}', ("A", "B")) == {
        "A": "text"
    }
    assert arm_batched.accepts_response('{"A":"text"}', ("A", "B"))
    assert not arm_batched.accepts_response("{}", ("A", "B"))


def test_plan_manifest_refuses_changed_payload_or_packing(tmp_path):
    """The resume manifest is sensitive to prompt contents and packing options."""
    arguments = argparse.Namespace(
        batch_items=8, max_prompt_tokens=6000, max_output_tokens=16384, tokenizer=None
    )
    first = arm_batched.build_plan([target()], {})
    manifest = arm_batched.plan_manifest(first, arguments)
    arm_batched.bind_plan(tmp_path, manifest)
    arm_batched.bind_plan(tmp_path, manifest)
    changed = target()
    changed["docstring"] = "Changed input"
    with pytest.raises(ValueError, match="Batch plan changed"):
        arm_batched.bind_plan(
            tmp_path,
            arm_batched.plan_manifest(arm_batched.build_plan([changed], {}), arguments),
        )


@pytest.mark.asyncio
async def test_partial_batch_falls_back_only_missing_and_resumes(tmp_path, monkeypatch):
    """Usable partial batches are preserved and their fallback is resumed."""
    plan = arm_batched.build_plan([target("A"), target("B")], {})
    settings = ModelSettings(model="test")
    calls = []

    async def fake_send(requests, settings, journal, concurrency):
        for request in requests:
            if journal.answered(request) is not None:
                continue
            calls.append(request.key)
            content = '{"A":"Batch A"}' if request.kind == "batch" else "Fallback B"
            append_answer(journal, request, content)
        return journal.records

    monkeypatch.setattr(arm_batched, "run_requests", fake_send)
    summary = await arm_batched.generate(plan, tmp_path, settings, 1)
    assert summary["missing"] == 0
    assert calls == [plan.batches[0].request.key, "fallback:B"]
    descriptions = [
        json.loads(line)
        for line in (tmp_path / "descriptions.jsonl").read_text().splitlines()
    ]
    assert descriptions == [
        {"name": "A", "description": "Batch A", "route": "model"},
        {"name": "B", "description": "Fallback B", "route": "fallback"},
    ]
    await arm_batched.generate(plan, tmp_path, settings, 1)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_invalid_batch_is_not_used_and_complete_fallbacks_skip_retry(
    tmp_path, monkeypatch
):
    """A completed fallback run makes no new batch request on resume."""
    plan = arm_batched.build_plan([target("A"), target("B")], {})
    settings = ModelSettings(model="test")
    calls = []

    async def fake_send(requests, settings, journal, concurrency):
        for request in requests:
            if journal.answered(request) is not None:
                continue
            calls.append(request.key)
            content = (
                '{"A":"bad","A":"conflicting","Unknown":"invented"}'
                if request.kind == "batch"
                else request.key
            )
            append_answer(journal, request, content)
        return journal.records

    monkeypatch.setattr(arm_batched, "run_requests", fake_send)
    summary = await arm_batched.generate(plan, tmp_path, settings, 1)
    assert summary["fallback_requests"] == 2
    assert summary["described"] == 2
    await arm_batched.generate(plan, tmp_path, settings, 1)
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_reuse_checks_prompt_settings_and_keeps_cost_separate(
    tmp_path, monkeypatch
):
    """Baseline reuse has provenance without pretending it was a new API call."""
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    out = tmp_path / "v2"
    out.mkdir()
    plan = arm_batched.build_plan([target("A"), target("B")], {})
    settings = ModelSettings(model="test", reasoning_effort="none")
    journal = Journal(baseline / "journal.jsonl")
    journal.bind(settings)
    append_answer(journal, plan.current["B"], "Earlier B")
    reuse = arm_batched.load_reuse(baseline, settings)
    with pytest.raises(ValueError, match="identical saved model settings"):
        arm_batched.load_reuse(baseline, replace(settings, model="different"))
    calls = []

    async def fake_send(requests, settings, journal, concurrency):
        for request in requests:
            if journal.answered(request) is not None:
                continue
            calls.append(request.key)
            assert request.kind == "batch"
            append_answer(journal, request, '{"A":"Batch A"}')
        return journal.records

    monkeypatch.setattr(arm_batched, "run_requests", fake_send)
    summary = await arm_batched.generate(plan, out, settings, 1, reuse)
    assert summary["reused_current"] == 1
    assert summary["fallback_requests"] == 0
    assert len((out / "journal.jsonl").read_text().splitlines()) == 1
    provenance = json.loads((out / "reused.jsonl").read_text())
    assert provenance["prompt_sha256"] == prompt_digest(plan.current["B"].prompt)
    assert provenance["settings"] == asdict(settings)
    assert "cost" not in provenance
    await arm_batched.generate(plan, out, settings, 1, reuse)
    assert len(calls) == 1
    changed = replace(plan.current["B"], prompt="changed")
    assert reuse.answered(changed) is None
    with pytest.raises(ValueError, match="same verified baseline"):
        await arm_batched.generate(plan, out, settings, 1, None)


@pytest.mark.asyncio
async def test_incomplete_fallback_is_reported(tmp_path, monkeypatch):
    """Missing answers remain explicit for the command's coverage gate."""
    plan = arm_batched.build_plan([target()], {})

    async def fake_send(requests, settings, journal, concurrency):
        return {}

    monkeypatch.setattr(arm_batched, "run_requests", fake_send)
    summary = await arm_batched.generate(plan, tmp_path, ModelSettings(), 1)
    assert summary["missing"] == 1
    assert summary["described"] == 0
    assert json.loads((tmp_path / "missing.jsonl").read_text()) == {"name": "A"}


def test_invalid_sizes_and_duplicate_targets_are_rejected():
    """Invalid packing inputs fail before any request can be sent."""
    with pytest.raises(ValueError, match="No target declarations"):
        arm_batched.build_plan([], {})
    with pytest.raises(ValueError, match="positive"):
        arm_batched.build_plan([target()], {}, batch_items=0)
    with pytest.raises(ValueError, match="Duplicate target"):
        arm_batched.build_plan([target(), target()], {})


@pytest.mark.asyncio
async def test_reused_answer_content_change_blocks_resume(tmp_path, monkeypatch):
    """A changed baseline answer cannot silently replace reused output."""
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    out = tmp_path / "v2"
    out.mkdir()
    plan = arm_batched.build_plan([target()], {})
    settings = ModelSettings(model="test")
    journal = Journal(baseline / "journal.jsonl")
    journal.bind(settings)
    append_answer(journal, plan.current["A"], "Original answer")

    async def fake_send(requests, settings, journal, concurrency):
        return {}

    monkeypatch.setattr(arm_batched, "run_requests", fake_send)
    await arm_batched.generate(plan, out, settings, 1, journal)
    assert json.loads((out / "reused.jsonl").read_text())[
        "content_sha256"
    ] == prompt_digest("Original answer")
    append_answer(journal, plan.current["A"], "Changed answer")
    with pytest.raises(ValueError, match="same verified baseline"):
        await arm_batched.generate(plan, out, settings, 1, journal)


def test_main_stops_on_incomplete_coverage(tmp_path, monkeypatch):
    """The real command refuses success when fallback still leaves a gap."""
    arguments = argparse.Namespace(
        inputs=tmp_path,
        out=tmp_path / "run",
        batch_items=8,
        max_prompt_tokens=6000,
        max_output_tokens=16384,
        tokenizer=None,
        dry_run=False,
        model="test",
        temperature=0.3,
        reasoning_effort="none",
        concurrency=1,
        reuse_current=None,
    )
    monkeypatch.setattr(arm_batched, "_arguments", lambda: arguments)
    monkeypatch.setattr(arm_batched, "require_parser", lambda: None)
    monkeypatch.setattr(arm_batched, "load_targets", lambda _: [target()])
    monkeypatch.setattr(arm_batched, "published_descriptions", lambda _: {})

    async def fake_send(requests, settings, journal, concurrency):
        return {}

    monkeypatch.setattr(arm_batched, "run_requests", fake_send)
    with pytest.raises(SystemExit, match="Generation incomplete"):
        arm_batched.main()


def test_missing_reuse_journal_fails_even_with_matching_settings(tmp_path):
    """An absent reuse source fails before any paid fallback can start."""
    settings = ModelSettings(model="test")
    Journal(tmp_path / "journal.jsonl").bind(settings)
    with pytest.raises(ValueError, match="journal does not exist"):
        arm_batched.load_reuse(tmp_path, settings)


@pytest.mark.parametrize("invalid_unicode", [False, True])
def test_atomic_jsonl_preserves_previous_file_on_failure(tmp_path, invalid_unicode):
    """Interrupted or unencodable writes preserve complete saved provenance."""
    path = tmp_path / "reused.jsonl"
    path.write_text("previous complete provenance\n", encoding="utf-8")

    def broken_records():
        yield {"name": "first"}
        if invalid_unicode:
            yield {"name": "\ud800"}
        else:
            raise OSError("interrupted")

    with pytest.raises((OSError, UnicodeEncodeError)):
        write_jsonl(path, broken_records())
    assert path.read_text() == "previous complete provenance\n"
    assert list(tmp_path.iterdir()) == [path]


def test_validate_run_is_read_only_and_checks_plan_and_settings(tmp_path):
    """Real-directory preflight checks saved metadata without changing files."""
    plan = arm_batched.build_plan([target()], {})
    arguments = argparse.Namespace(
        batch_items=8, max_prompt_tokens=6000, max_output_tokens=16384, tokenizer=None
    )
    manifest = arm_batched.plan_manifest(plan, arguments)
    settings = ModelSettings(model="test")
    out = tmp_path / "run"
    arm_batched.validate_run(plan, out, manifest, settings, None)
    assert not out.exists()
    out.mkdir()
    arm_batched.bind_plan(out, manifest)
    Journal(out / "journal.jsonl").bind(settings)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    arm_batched.validate_run(plan, out, manifest, settings, None)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    with pytest.raises(ValueError, match="Batch plan changed"):
        arm_batched.validate_run(
            plan, out, {**manifest, "batch_items": 2}, settings, None
        )
    with pytest.raises(ValueError, match="Model settings changed"):
        arm_batched.validate_run(
            plan, out, manifest, replace(settings, model="other"), None
        )


@pytest.mark.asyncio
async def test_provenance_is_published_before_descriptions(tmp_path, monkeypatch):
    """An interrupted description export still pins reused answer contents."""
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    out = tmp_path / "run"
    out.mkdir()
    plan = arm_batched.build_plan([target()], {})
    settings = ModelSettings(model="test")
    reuse = Journal(baseline / "journal.jsonl")
    reuse.bind(settings)
    append_answer(reuse, plan.current["A"], "Original")

    async def no_calls(*args):
        return {}

    def fail_descriptions(path, records):
        if path.name == "descriptions.jsonl":
            raise OSError("interrupted publication")
        return write_jsonl(path, records)

    monkeypatch.setattr(arm_batched, "run_requests", no_calls)
    monkeypatch.setattr(arm_batched, "write_jsonl", fail_descriptions)
    with pytest.raises(OSError, match="interrupted publication"):
        await arm_batched.generate(plan, out, settings, 1, reuse)
    assert (out / "reused.jsonl").is_file()
    append_answer(reuse, plan.current["A"], "Changed")
    with pytest.raises(ValueError, match="same verified baseline"):
        await arm_batched.generate(plan, out, settings, 1, reuse)


def test_main_validate_only_does_not_create_directory_or_send(tmp_path, monkeypatch):
    """The validation command stops before output creation and generation."""
    arguments = argparse.Namespace(
        inputs=tmp_path,
        out=tmp_path / "absent",
        batch_items=8,
        max_prompt_tokens=6000,
        max_output_tokens=16384,
        tokenizer=None,
        dry_run=False,
        validate_only=True,
        model="test",
        temperature=0.3,
        reasoning_effort="none",
        concurrency=1,
        reuse_current=None,
    )
    monkeypatch.setattr(arm_batched, "_arguments", lambda: arguments)
    monkeypatch.setattr(arm_batched, "require_parser", lambda: None)
    monkeypatch.setattr(arm_batched, "load_targets", lambda _: [target()])
    monkeypatch.setattr(arm_batched, "published_descriptions", lambda _: {})

    def forbidden(*args):
        pytest.fail("Validation must not start generation")

    monkeypatch.setattr(arm_batched, "generate", forbidden)
    arm_batched.main()
    assert not arguments.out.exists()
