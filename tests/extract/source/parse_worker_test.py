"""Tests for parsing a package in a process of its own, under limits."""

import dataclasses
import sys
import time

import pytest

from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.source.parse_worker import (
    MAX_SOURCE_CHARACTERS,
    MAX_STATEMENT_CHARACTERS,
    PARSE_SETTINGS,
    ParseFailure,
    parse_in_child,
)
from tests.extract.source.fixtures import make_repository


@pytest.fixture
def settings():
    """Give a test the parse limits to change, and restore them."""
    saved = dataclasses.asdict(PARSE_SETTINGS)
    yield PARSE_SETTINGS
    for name, value in saved.items():
        setattr(PARSE_SETTINGS, name, value)


@pytest.fixture
def package(tmp_path) -> PackageConfig:
    """A fetched package that a discovery tool found."""
    configuration = PackageConfig(
        "found", "https://example.org/o/found", [], include=["**"], curated=False
    )
    lines = "".join(f"def Found.n{i} : Nat := {i}\n" for i in range(20))
    make_repository(tmp_path / "found" / "source", {"Main.lean": lines})
    return configuration


def _worker(script: str) -> list[str]:
    """Return the command of a worker that runs a script instead."""
    return [sys.executable, "-c", script]


@pytest.mark.parametrize(
    ("script", "reason"),
    [
        ("import os; os.abort()", "parse-crashed"),
        ("import sys; sys.exit('too deep')", "parse-failed"),
        ("", "parse-failed"),
        ("import sys; open(sys.argv[2], 'w').write('[1]')", "parse-failed"),
        ("import sys; open(sys.argv[2], 'w').write('{')", "parse-failed"),
    ],
)
def test_worker_that_fails_is_held_against_the_package(
    tmp_path, package, script, reason
):
    """A crash, an error and an answer that is none are failures of the parse."""
    with pytest.raises(ParseFailure) as raised:
        parse_in_child(tmp_path, package, worker_command=_worker(script))
    assert raised.value.reason == reason


def test_parser_that_is_not_installed_is_no_fault_of_the_package(tmp_path, package):
    """Every package would fail alike, so the run stops."""
    script = "import sys; sys.stderr.write('install the parser'); sys.exit(3)"
    with pytest.raises(RuntimeError, match="install the parser") as raised:
        parse_in_child(tmp_path, package, worker_command=_worker(script))
    assert not isinstance(raised.value, ParseFailure)


def test_worker_that_never_ends_is_stopped(tmp_path, package, settings):
    """A file the parser does not finish with takes no more than the limit."""
    settings.timeout_seconds = 0.5
    started = time.monotonic()
    with pytest.raises(ParseFailure, match="parsing took more than"):
        parse_in_child(
            tmp_path, package, worker_command=_worker("import time; time.sleep(60)")
        )
    assert time.monotonic() - started < 15


def test_worker_that_fills_the_memory_is_stopped(tmp_path, package, settings):
    """It is ended long before the machine has none left."""
    settings.max_megabytes = 200
    script = (
        "import time\nheld = []\n"
        "for _ in range(40):\n"
        "    held.append(b'x' * 20_000_000)\n    time.sleep(0.05)\n"
        "time.sleep(60)"
    )
    with pytest.raises(ParseFailure, match="more than 200 MB"):
        parse_in_child(tmp_path, package, worker_command=_worker(script))


def test_worker_gets_no_credentials(tmp_path, package, monkeypatch):
    """The process that reads the package cannot see a key."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    script = "import os, sys; sys.exit(str(os.environ.get('OPENROUTER_API_KEY')))"
    with pytest.raises(ParseFailure, match="None"):
        parse_in_child(tmp_path, package, worker_command=_worker(script))


class TestRealWorker:
    """The worker with the real parser."""

    @pytest.fixture(autouse=True)
    def parser(self):
        """Skip without the native parser."""
        pytest.importorskip("lean_source_parser")

    def test_declarations_come_back_as_they_were_read(self, tmp_path, package):
        """The answer holds the rows with their links."""
        parsed = parse_in_child(tmp_path, package)

        assert [row.name for row in parsed.declarations][:2] == ["Found.n0", "Found.n1"]
        assert parsed.declarations[0].source_text == "def Found.n0 : Nat := 0\n"
        assert "/blob/" in parsed.declarations[0].source_link
        assert (parsed.over_cap, parsed.too_long) == (0, 0)

    def test_entrys_cap_comes_before_the_default(self, tmp_path, package, settings):
        """The registry entry says how many; without a word the setting does."""
        settings.max_declarations = 5
        assert len(parse_in_child(tmp_path, package).declarations) == 5

        capped = dataclasses.replace(package, max_declarations=12)
        parsed = parse_in_child(tmp_path, capped)
        assert (len(parsed.declarations), parsed.over_cap) == (12, 8)

    def test_overlong_declaration_is_left_out_alone(self, tmp_path, package):
        """A generated table, or a book in a comment, is no declaration to index."""
        source = tmp_path / "found" / "source" / "Table.lean"
        proof = "  simp -- " + "x" * (MAX_STATEMENT_CHARACTERS + 1)
        source.write_text(
            f'def table : String := "{"x" * MAX_SOURCE_CHARACTERS}"\n\n'
            f"theorem long : 1 = 1 := by\n{proof}\n\n"
            f"/-- {'x' * MAX_STATEMENT_CHARACTERS}y -/\ndef told : Nat := 1\n"
        )

        parsed = parse_in_child(tmp_path, package)

        names = {declaration.name for declaration in parsed.declarations}
        assert "long" in names, "only its proof is long"
        assert parsed.too_long == 2 and len(parsed.declarations) == 21
