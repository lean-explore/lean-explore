"""Failed batches go directly to individual fallback without losing coverage."""

import argparse
from types import SimpleNamespace

import pytest

from benchmarks.informalizer import arm_batched, client
from benchmarks.informalizer.client import ModelSettings
from benchmarks.informalizer.inputs import read_jsonl
from benchmarks.informalizer.tests.test_v3 import target


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_reply,finish",
    [('{"A":null,"B":null}', "stop"), ('{"A":', "length"), ("not json", "stop")],
)
async def test_failed_batch_is_not_repeated_and_resumes(
    tmp_path, monkeypatch, bad_reply, finish
):
    """Keep individual fallback and resume working after an unusable batch."""
    calls = []

    class FakeClient:
        async def generate(self, **kwargs):
            batch = "response_format" in kwargs
            calls.append(("batch" if batch else "fallback", kwargs["max_tokens"]))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=bad_reply
                            if batch
                            else "**Identity.** Every number equals itself."
                        ),
                        finish_reason=finish if batch else "stop",
                    )
                ],
                model="test",
                provider="test",
                usage=None,
            )

    monkeypatch.setattr(client, "OpenRouterClient", FakeClient)
    monkeypatch.setattr(client, "configure_api_key", lambda: None)
    plan = arm_batched.build_plan(
        [target("A"), target("B")],
        {},
        prompt_version="v3",
        max_output_tokens=4096,
        batch_attempts=1,
    )
    settings = ModelSettings(model="test", output_cap=4096)
    result = await arm_batched.generate(plan, tmp_path, settings, 1)
    assert result["missing"] == 0 and result["described"] == 2
    assert calls == [("batch", 4096), ("fallback", 4096), ("fallback", 4096)]
    assert all(
        r["route"] == "fallback" for r in read_jsonl(tmp_path / "descriptions.jsonl")
    )
    await arm_batched.generate(plan, tmp_path, settings, 1)
    assert len(calls) == 3


def test_attempt_policy_cannot_resume_old_manifest(tmp_path):
    """Reject a retry policy change before mixing results in one directory."""
    args = argparse.Namespace(
        batch_items=8, max_prompt_tokens=6000, max_output_tokens=4096, tokenizer=None
    )
    old = arm_batched.build_plan(
        [target("A")], {}, prompt_version="v3", max_output_tokens=4096
    )
    new = arm_batched.build_plan(
        [target("A")], {}, prompt_version="v3", max_output_tokens=4096, batch_attempts=1
    )
    assert (
        old.current == new.current
        and old.batches[0].request.prompt == new.batches[0].request.prompt
    )
    arm_batched.bind_plan(tmp_path, arm_batched.plan_manifest(old, args))
    with pytest.raises(ValueError, match="plan changed"):
        arm_batched.validate_plan(tmp_path, arm_batched.plan_manifest(new, args))


@pytest.mark.asyncio
async def test_default_still_retries_unusable_answer(tmp_path, monkeypatch):
    """Keep individual fallback and resume working after an unusable batch."""
    calls = []

    class FakeClient:
        async def generate(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="cut off" if len(calls) == 1 else "complete"
                        ),
                        finish_reason="length" if len(calls) == 1 else "stop",
                    )
                ],
                model="test",
                provider="test",
                usage=None,
            )

    monkeypatch.setattr(client, "OpenRouterClient", FakeClient)
    monkeypatch.setattr(client, "configure_api_key", lambda: None)
    request = client.Request("a", "declaration", "M", "prompt")
    records = await client.run_requests(
        [request],
        ModelSettings(model="test"),
        client.Journal(tmp_path / "journal.jsonl"),
        1,
    )
    assert len(calls) == 2 and records["a"]["content"] == "complete"
