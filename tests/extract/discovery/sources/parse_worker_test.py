"""Tests for parsing in a child process, with workers that misbehave."""

import os
import sys
import types

import pytest

from lean_explore.extract.discovery.sources import (
    DeclarationCounter,
    ParseFailure,
    contained_files,
    parse_in_child,
    parse_lean_files,
    parse_worker,
)
from lean_explore.extract.discovery.sources.parse_worker import _chunks
from tests.extract.discovery.helpers import fake_worker, script_worker


class FakeParser:
    """A parser that rejects any batch containing ``Bad.lean``."""

    def parse_files(self, paths, root, text):
        """Return one theorem per file."""
        if any(path.name == "Bad.lean" for path in paths):
            raise ValueError("cannot read")
        return [
            [
                {
                    "name": f"{path.stem}.x",
                    "kind": "theorem",
                    "file": path.name,
                    "generated": False,
                    "parent": None,
                    "signature_text": f"theorem {path.stem}.x : True",
                    "text": "",
                    "doc_text": None,
                    "modifiers": [],
                    "approximate": False,
                }
            ]
            for path in paths
        ]


def test_parse_lean_files_skips_unreadable_files(tmp_path, monkeypatch):
    """A rejected file is counted, the rest of its chunk is parsed one by one."""
    names = ["A.lean", "Bad.lean", "C.lean"]
    for name in names:
        (tmp_path / name).write_text("")
    monkeypatch.setattr(parse_worker, "_load_parser", FakeParser)
    summary = DeclarationCounter(samples=5, sample_characters=50)
    assert parse_lean_files(tmp_path, names, summary, max_files=2) == 1
    assert summary.result().authored == 2
    assert summary.result().samples == ("theorem A.x : True", "theorem C.x : True")


def test_chunks_bound_files_and_bytes(tmp_path):
    """Chunks respect both limits, and an oversized file stands alone."""
    sizes = {"A.lean": 3, "B.lean": 3, "C.lean": 3, "D.lean": 20, "E.lean": 1}
    paths = []
    for name, size in sizes.items():
        path = tmp_path / name
        path.write_text("x" * size)
        paths.append(path)
    chunks = list(_chunks(paths, max_files=2, max_bytes=8))
    assert [[path.name for path in chunk] for chunk in chunks] == [
        ["A.lean", "B.lean"],
        ["C.lean"],
        ["D.lean"],
        ["E.lean"],
    ]


def test_only_regular_files_inside_the_root_are_read(tmp_path, monkeypatch):
    """Links, missing files and paths that leave the root never reach the parser."""
    root = tmp_path / "sources"
    (root / "Sub").mkdir(parents=True)
    outside = tmp_path / "outside.lean"
    outside.write_text("theorem secret : True := trivial\n")
    (root / "A.lean").write_text("")
    (root / "Sub" / "B.lean").write_text("")
    os.symlink(outside, root / "Link.lean")
    os.symlink(tmp_path, root / "Up")
    listed = [
        "A.lean",
        "Sub/B.lean",
        "Link.lean",
        "Up/outside.lean",
        "../outside.lean",
        "Missing.lean",
        "Sub",
    ]
    kept = contained_files(root, listed)
    assert [path.relative_to(root).as_posix() for path in kept] == [
        "A.lean",
        "Sub/B.lean",
    ]
    monkeypatch.setattr(parse_worker, "_load_parser", FakeParser)
    summary = DeclarationCounter(samples=5, sample_characters=50)
    assert parse_lean_files(root, listed, summary) == 5
    assert summary.result().authored == 2


def test_worker_parses_in_a_child_process(tmp_path):
    """The worker module, with a stand-in parser, returns the summary as JSON."""
    root = tmp_path / "sources"
    root.mkdir()
    (root / "A.lean").write_text("theorem a : True := trivial\ndef two : Nat := 2\n")
    (root / "B.lean").write_text("UNREADABLE")
    result = parse_in_child(
        root, ["A.lean", "B.lean"], 5, 80, 60, fake_worker(tmp_path)
    )
    assert result.summary.authored == 2
    assert result.summary.samples == ("theorem a : True", "def two : Nat")
    assert result.unreadable_files == 1


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root opens every file"
)
def test_file_that_cannot_be_opened_is_a_local_error(tmp_path):
    """A permission problem is never counted as an unreadable file of the repository."""
    root = tmp_path / "sources"
    root.mkdir()
    (root / "A.lean").write_text("theorem a : True := trivial\n")
    (root / "B.lean").write_text("theorem b : True := trivial\n")
    (root / "B.lean").chmod(0)
    with pytest.raises(ParseFailure, match="Permission denied") as raised:
        parse_in_child(root, ["A.lean", "B.lean"], 5, 80, 60, fake_worker(tmp_path))
    assert (raised.value.reason, raised.value.external) == ("local-error", True)


def test_worker_that_aborts_is_a_recorded_crash(tmp_path):
    """A worker killed by a signal, as a native panic does, is a parse failure."""
    worker = script_worker(
        tmp_path,
        "abort.py",
        "import os, signal\nos.kill(os.getpid(), signal.SIGABRT)\n",
    )
    with pytest.raises(ParseFailure, match="signal 6") as raised:
        parse_in_child(tmp_path, ["A.lean"], 5, 80, 60, worker)
    assert raised.value.reason == "parse-crashed"


def test_worker_that_hangs_is_killed(tmp_path):
    """A worker over its time limit is killed and reported."""
    worker = script_worker(tmp_path, "hang.py", "import time\ntime.sleep(60)\n")
    with pytest.raises(ParseFailure) as raised:
        parse_in_child(tmp_path, [], 5, 80, 0.5, worker)
    assert raised.value.reason == "parse-timeout"


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("import sys\nsys.exit(7)\n", "parse-failed"),
        ("print('not json')\n", "parse-failed"),
        ("print('{}')\n", "parse-failed"),
        ('print(\'{"summary": {}, "unreadable_files": "1"}\')\n', "parse-failed"),
        (
            f"import sys\nsys.stderr.write('no parser')\n"
            f"sys.exit({parse_worker.MISSING_PARSER_STATUS})\n",
            "parser-missing",
        ),
    ],
)
def test_worker_errors_have_reasons(tmp_path, body, reason):
    """An error exit or a malformed answer is a parse failure with a reason."""
    worker = script_worker(tmp_path, "worker.py", body)
    with pytest.raises(ParseFailure) as raised:
        parse_in_child(tmp_path, [], 5, 80, 60, worker)
    assert raised.value.reason == reason
    assert raised.value.external is (reason == "parser-missing")


def test_worker_gets_no_credentials(tmp_path, monkeypatch):
    """The child process does not inherit API keys."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    monkeypatch.setenv("GH_TOKEN", "secret-token")
    body = (
        "import json, os\n"
        "leaked = [k for k in os.environ if 'KEY' in k or 'TOKEN' in k]\n"
        "print(json.dumps({'summary': {'samples': leaked}, 'unreadable_files': 0}))\n"
    )
    result = parse_in_child(
        tmp_path, [], 5, 80, 60, script_worker(tmp_path, "env.py", body)
    )
    assert result.summary.samples == ()


def test_main_reports_a_missing_parser(tmp_path, monkeypatch, capsys):
    """Without the parser module the worker exits with its own status."""
    monkeypatch.setitem(sys.modules, "lean_source_parser", None)
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=_Bytes(b"A.lean")))
    status = parse_worker.main([str(tmp_path), "5", "80"])
    assert status == parse_worker.MISSING_PARSER_STATUS
    assert "lean_source_parser" in capsys.readouterr().err


class _Bytes:
    """A stand-in for ``sys.stdin.buffer``."""

    def __init__(self, content: bytes):
        self.content = content

    def read(self) -> bytes:
        return self.content


def test_real_parser_in_a_child_process(tmp_path):
    """With the parser installed, the default worker parses real Lean."""
    pytest.importorskip("lean_source_parser")
    (tmp_path / "A.lean").write_text(
        "/-- One. -/\ntheorem one : 1 = 1 := rfl\n\ndef two : Nat := 2\n"
    )
    result = parse_in_child(tmp_path, ["A.lean"], 5, 80, 120)
    assert result.summary.authored == 2
    assert result.summary.documented == 1
    assert result.unreadable_files == 0
