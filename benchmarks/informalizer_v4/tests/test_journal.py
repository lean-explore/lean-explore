"""The call journal survives interruptions and never answers a changed prompt."""

import json
from pathlib import Path

import pytest

from benchmarks.informalizer_v4.common import sha256_text
from benchmarks.informalizer_v4.journal import (
    JOURNAL_FILE,
    CallJournal,
    PromptChanged,
)


def _call(journal: CallJournal, key: str, prompt: str, text: str | None) -> str:
    """Journal one finished call."""
    call = journal.start(key, prompt, sha256_text(prompt), reserved=0.5)
    journal.finish(call, {"text": text, "cost_usd": 0.1})
    return call


def test_answers_are_kept_across_reopening(tmp_path: Path) -> None:
    """A reopened journal answers what an earlier run received."""
    journal = CallJournal(tmp_path)
    _call(journal, "k", "prompt", "answer")
    reopened = CallJournal(tmp_path)
    assert reopened.answer("k", sha256_text("prompt")) == "answer"
    assert reopened.attempts("k") == 1
    assert reopened.prompt(sha256_text("prompt")) == "prompt"


def test_failed_attempts_give_no_answer(tmp_path: Path) -> None:
    """Empty answers are attempts, not answers."""
    journal = CallJournal(tmp_path)
    _call(journal, "k", "prompt", None)
    _call(journal, "k", "prompt", "  ")
    assert journal.answer("k", sha256_text("prompt")) is None
    assert journal.attempts("k") == 2


def test_changed_prompt_is_refused(tmp_path: Path) -> None:
    """A key journaled with one prompt is never answered for another."""
    journal = CallJournal(tmp_path)
    _call(journal, "k", "prompt", "answer")
    with pytest.raises(PromptChanged):
        journal.answer("k", sha256_text("other prompt"))


def test_unfinished_call_is_charged_its_reservation(tmp_path: Path) -> None:
    """A call that never finished costs what was reserved for it."""
    journal = CallJournal(tmp_path)
    _call(journal, "a", "first", "answer")
    journal.start("b", "second", sha256_text("second"), reserved=0.5)
    assert CallJournal(tmp_path).charged() == pytest.approx(0.6)


def test_cut_off_last_line_is_set_aside(tmp_path: Path) -> None:
    """A line cut off by a crash is moved aside before the next append."""
    journal = CallJournal(tmp_path)
    _call(journal, "a", "first", "answer")
    with (tmp_path / JOURNAL_FILE).open("a", encoding="utf-8") as stream:
        stream.write('{"type": "start", "call": "x", "ke')
    reopened = CallJournal(tmp_path)
    assert reopened.answer("a", sha256_text("first")) == "answer"
    _call(reopened, "b", "second", "more")
    lines = (tmp_path / JOURNAL_FILE).read_text(encoding="utf-8").splitlines()
    assert all(json.loads(line) for line in lines)
    assert list(tmp_path.glob(f"{JOURNAL_FILE}.interrupted-*.part"))
