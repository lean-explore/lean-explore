"""Offline checks for runtime controls and interrupted journals."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from benchmarks.informalizer import client
from benchmarks.informalizer.client import (
    Journal,
    ModelSettings,
    Request,
    prompt_digest,
)


@pytest.mark.parametrize(
    "changes",
    [
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": -1},
        {"reasoning_effort": "highh"},
        {"output_cap": 0},
        {"provider": " "},
        {"model": ""},
    ],
)
def test_invalid_model_settings_are_rejected(changes):
    """Invalid settings fail before any client can be created."""
    with pytest.raises(ValueError):
        ModelSettings(**changes)


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_request_caps_are_rejected(limit):
    """Every request cap is a positive integer."""
    with pytest.raises(ValueError, match="positive integer"):
        Request("k", "batch", "M", "p", max_tokens=limit)


@pytest.mark.asyncio
async def test_common_controls_sent_recorded_and_resumed(tmp_path, monkeypatch):
    """Current, batch and fallback share controls and need no repeated calls."""
    calls = []

    class FakeClient:
        async def generate(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="answer"), finish_reason="stop"
                    )
                ],
                model="served",
                provider="TestProvider",
                usage=None,
            )

    monkeypatch.setattr(client, "OpenRouterClient", FakeClient)
    monkeypatch.setattr(client, "configure_api_key", lambda: None)
    settings = ModelSettings(model="test", provider="test-provider", output_cap=1234)
    requests = [
        Request("current", "declaration", "M", "one"),
        Request("batch", "batch", "M", "two", max_tokens=9999),
        Request("fallback", "fallback", "M", "three"),
    ]
    journal = Journal(tmp_path / "journal.jsonl")
    records = await client.run_requests(requests, settings, journal, 1)
    assert len(calls) == 3
    for call in calls:
        assert call["max_tokens"] == 1234
        assert call["extra_body"]["provider"] == {
            "only": ["test-provider"],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    for record in records.values():
        assert record["max_tokens"] == 1234
        assert record["requested_provider"] == "test-provider"
        assert record["served_provider"] == "TestProvider"
    reopened = Journal(journal.path)
    await client.run_requests(requests, settings, reopened, 1)
    assert len(calls) == 3
    for changed in (
        replace(settings, provider="other"),
        replace(settings, output_cap=55),
    ):
        with pytest.raises(ValueError, match="settings changed"):
            await client.run_requests(requests, changed, reopened, 1)
    assert len(calls) == 3


def test_legacy_journal_cannot_claim_new_controls(tmp_path):
    """Missing old settings remain uncontrolled and cannot prove provider or cap."""
    journal = Journal(tmp_path / "journal.jsonl")
    saved = asdict(ModelSettings())
    del saved["provider"]
    del saved["output_cap"]
    path = journal.path.with_suffix(".settings.json")
    path.write_text(json.dumps(saved))
    original = path.read_bytes()
    journal.validate_settings(ModelSettings())
    assert path.read_bytes() == original
    for settings in (ModelSettings(provider="test"), ModelSettings(output_cap=1234)):
        with pytest.raises(ValueError, match="settings changed"):
            journal.validate_settings(settings)


def test_read_only_validation_does_not_create_directory(tmp_path):
    """Preflight can check a future run without mutating its output directory."""
    path = tmp_path / "new" / "journal.jsonl"
    journal = Journal(path)
    journal.validate_settings(ModelSettings(provider="test", output_cap=10))
    assert not path.parent.exists()


@pytest.mark.parametrize("tail", [b'{"key":"unfinished",', b'{"content":"\xf0\x9f'])
def test_interrupted_tail_is_preserved_and_repaired_on_append(tmp_path, tail):
    """Read-only preflight preserves bytes; appending archives a torn last record."""
    path = tmp_path / "journal.jsonl"
    complete = json.dumps({"key": "a", "content": "ok"}).encode() + b"\n"
    path.write_bytes(complete + tail)
    journal = Journal(path)
    assert journal.records["a"]["content"] == "ok"
    assert path.read_bytes() == complete + tail
    journal.append({"key": "b", "content": "new"})
    assert set(Journal(path).records) == {"a", "b"}
    backups = list(tmp_path.glob("journal.jsonl.interrupted-*.part"))
    assert len(backups) == 1 and backups[0].read_bytes() == tail


def test_complete_bad_line_still_fails(tmp_path):
    """Malformed complete records are corruption, not an interrupted tail."""
    path = tmp_path / "journal.jsonl"
    path.write_text('{"key":"a",}\n')
    with pytest.raises(json.JSONDecodeError):
        Journal(path)


@pytest.mark.parametrize("text", ["not json", '{"key":wrong}', '{"key":wrong'])
def test_invalid_tail_is_not_assumed_to_be_an_interruption(tmp_path, text):
    """Clearly invalid syntax is rejected even without a newline."""
    path = tmp_path / "journal.jsonl"
    path.write_text(text)
    with pytest.raises(json.JSONDecodeError):
        Journal(path)


@pytest.mark.asyncio
async def test_cached_run_repairs_tail_without_api(tmp_path, monkeypatch):
    """Completed generation still leaves a readable journal for cost scoring."""
    path = tmp_path / "journal.jsonl"
    settings = ModelSettings()
    request = Request("a", "declaration", "M", "p")
    journal = Journal(path)
    journal.bind(settings)
    journal.append({"key": "a", "content": "ok", "prompt_sha256": prompt_digest("p")})
    with path.open("ab") as stream:
        stream.write(b'{"key":"broken",')

    def unexpected_client():
        raise AssertionError("cached run must not create a client")

    monkeypatch.setattr(client, "OpenRouterClient", unexpected_client)
    await client.run_requests([request], settings, Journal(path), 1)
    assert len([json.loads(line) for line in path.read_text().splitlines()]) == 1


def test_valid_final_record_without_newline_is_preserved(tmp_path):
    """Append separates a complete final record even without its newline."""
    path = tmp_path / "journal.jsonl"
    path.write_text('{"key":"a","content":"first"}')
    journal = Journal(path)
    journal.append({"key": "b", "content": "second"})
    assert set(Journal(path).records) == {"a", "b"}


def test_invalid_unicode_answer_keeps_cost_and_is_unusable(tmp_path):
    """A bad response remains journaled for cost accounting and retry."""
    journal = Journal(tmp_path / "journal.jsonl")
    request = Request("a", "declaration", "M", "p")
    journal.append(
        {
            "key": "a",
            "content": "\ud800",
            "cost": 0.1,
            "prompt_sha256": prompt_digest("p"),
        }
    )
    assert Journal(journal.path).records["a"]["cost"] == 0.1
    assert journal.answered(request) is None
