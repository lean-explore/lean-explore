"""Builders and fakes shared by the discovery tests.

Git fixtures are real repositories in temporary directories, fetched over the
``file`` transport by a ``GitRunner`` that differs from the shipped one only in
allowing that transport. The parse worker is the real worker module with a
small stand-in for the native parser, so the tests run without building it.
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from lean_explore.extract.discovery.candidates import ProbedRepository
from lean_explore.extract.discovery.classify import Classification
from lean_explore.extract.discovery.github import PROBES
from lean_explore.extract.discovery.records import (
    DeclarationSummary,
    ListedRepository,
    MathlibDependency,
    Probe,
    SourceSummary,
    TreeSummary,
)
from lean_explore.extract.discovery.sources import SOURCES, GitRunner
from lean_explore.extract.discovery.storage import DiscoveryStore

LOCAL_RUNNER = GitRunner(timeout_seconds=60, allow_file_protocol=True)

_FAKE_WORKER = """
import re
import sys
import types
from pathlib import Path

_DECLARATION = re.compile(r"^(theorem|lemma|def) (\\S+)(.*)$", re.MULTILINE)


def parse_files(paths, root, text):
    results = []
    for path in paths:
        try:
            source = Path(path).read_text(encoding="utf-8")
        except OSError as error:
            raise ValueError(str(error)) from error
        if "UNREADABLE" in source:
            raise ValueError("cannot read")
        results.append(
            [
                {
                    "name": match.group(2),
                    "kind": match.group(1),
                    "file": str(Path(path).relative_to(root)),
                    "generated": False,
                    "parent": None,
                    "signature_text": match.group(0).split(":=")[0].strip(),
                    "text": match.group(0),
                    "doc_text": None,
                    "modifiers": [],
                    "approximate": False,
                }
                for match in _DECLARATION.finditer(source)
            ]
        )
    return results


fake = types.ModuleType("lean_source_parser")
fake.parse_files = parse_files
sys.modules["lean_source_parser"] = fake

from lean_explore.extract.discovery.sources.parse_worker import main  # noqa: E402

sys.exit(main())
"""


PROBE_NODE = {
    "nameWithOwner": "someone/Project",
    "defaultBranchRef": {
        "name": "main",
        "target": {"oid": "0123abcd0123abcd0123abcd0123abcd0123abcd"},
    },
    "root": {
        "entries": [
            {"name": "Project", "type": "tree"},
            {"name": "lakefile.toml", "type": "blob"},
            {"name": "readme.rst", "type": "blob"},
        ]
    },
    "toolchain": {"text": "leanprover/lean4:v4.20.0\n"},
    "manifest": None,
    "lakefileToml": {"text": '[[require]]\nname = "mathlib"\nrev = "v4.20.0"\n'},
    "lakefileLean": None,
    "readme": None,
}
"""A repository node as GitHub answers a probe query."""


def fake_worker(directory: Path) -> list[str]:
    """Write a parse worker with a stand-in parser; return its command."""
    script = directory / "fake_parse_worker.py"
    script.write_text(_FAKE_WORKER, encoding="utf-8")
    return [sys.executable, str(script)]


def script_worker(directory: Path, name: str, body: str) -> list[str]:
    """Write a worker script with the given body; return its command."""
    script = directory / name
    script.write_text(body, encoding="utf-8")
    return [sys.executable, str(script)]


def git(directory: Path, *arguments: str, stdin: str | None = None) -> str:
    """Run git for a fixture, without the configuration of the machine."""
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments]
    return subprocess.run(
        command,
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
        input=stdin,
        env=environment,
    ).stdout.strip()


def allow_fetches(repository: Path) -> None:
    """Let local fetches ask a fixture for any object, with a filter."""
    git(repository, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(repository, "config", "uploadpack.allowFilter", "true")


def serve(repository: Path, object_format: str = "sha1") -> tuple[str, str]:
    """Commit everything in a directory; return its ``file`` address and commit."""
    git(repository, "init", "--quiet", f"--object-format={object_format}")
    allow_fetches(repository)
    git(repository, "add", "--force", ".")
    git(repository, "commit", "--quiet", "-m", "initial")
    return repository.as_uri(), git(repository, "rev-parse", "HEAD")


def serve_tree(
    repository: Path, entries: list[tuple[str, str, str, str]]
) -> tuple[str, str]:
    """Commit a hand-made tree of ``(mode, type, object, name)`` entries."""
    listing = "".join(
        f"{mode} {kind} {object_id}\t{name}\n"
        for mode, kind, object_id, name in entries
    )
    tree = git(repository, "mktree", stdin=listing)
    commit = git(repository, "commit-tree", tree, "-m", "tree")
    git(repository, "update-ref", "refs/heads/main", commit)
    allow_fetches(repository)
    return repository.as_uri(), commit


def repository_record(name: str, **overrides) -> ListedRepository:
    """Build a listed repository."""
    fields = {
        "node_id": f"node-{name.lower()}",
        "clone_url": f"https://github.com/{name}.git",
        "description": "",
        "topics": (),
        "forks": 0,
        "archived": False,
        "fork": False,
        "mirror_url": None,
        "licence": "MIT",
        "size_kilobytes": 100,
        "stars": 2,
        "created_at": "2025-01-01T00:00:00Z",
        "pushed_at": "2026-12-01T00:00:00Z",
    }
    return ListedRepository(name, **{**fields, **overrides})


def commit_id(label: str) -> str:
    """Return a well-formed commit identifier that stands for a label."""
    return label.encode("utf-8").hex().ljust(40, "0")[:40]


def probe_record(commit: str | None, **overrides) -> Probe:
    """Build a probe at a commit."""
    fields = {
        "branch": "main",
        "toolchain": "leanprover/lean4:v4.20.0",
        "has_toolchain_file": True,
        "has_lakefile": True,
        "has_leanpkg": False,
        "mathlib": MathlibDependency("abc", "v4.20.0"),
        "readme_name": "README.md",
        "readme": "A library.",
    }
    return Probe(commit, **{**fields, **overrides})


def sources_record(commit: str, declarations: int, **overrides) -> SourceSummary:
    """Build a source summary at a commit."""
    fields = {
        "tree": TreeSummary(
            lean_files=5,
            top_level_sources={"Lib": 4, "Lib.lean": 1},
            vendored_directories=(".lake",),
            directory_files={"Lib": 4},
            shallow_files=("Lib.lean",),
        ),
        "declarations": DeclarationSummary(
            authored=declarations + 5,
            indexed=declarations,
            samples=("theorem a : True",),
        ),
    }
    return SourceSummary(commit, **{**fields, **overrides})


def classification_record(**overrides) -> Classification:
    """Build a stored verdict that selects its repository."""
    fields = {
        "category": "library",
        "area": "algebra",
        "quality": 4,
        "index": True,
        "reason": "Reusable algebra lemmas.",
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "attempts": 1,
        "revision": commit_id("c"),
        "model": "model-under-test",
        "classified_at": datetime(2026, 12, 18, tzinfo=timezone.utc),
    }
    return Classification(**{**fields, **overrides})


def add_repository(
    store: DiscoveryStore, name: str, commit: str, declarations: int, **record
) -> None:
    """Store a repository that passes every free filter at a commit."""
    listed = repository_record(name, **record)
    store.save_repositories([listed], "run")
    key = name.lower()
    store.save_result(PROBES, key, listed.pushed_at, probe_record(commit))
    store.save_result(SOURCES, key, commit, sources_record(commit, declarations))


def verdict_answer(**overrides) -> str:
    """Build a valid model answer."""
    answer = {
        "category": "library",
        "area": "algebra",
        "quality": 4,
        "index": True,
        "reason": "Reusable algebra lemmas.",
    }
    return json.dumps({**answer, **overrides})


def completion(content: str | None) -> SimpleNamespace:
    """Build a chat completion with one choice, or none when content is None."""
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
    if content is None:
        return SimpleNamespace(usage=usage, choices=[])
    message = SimpleNamespace(content=content)
    return SimpleNamespace(
        usage=usage, choices=[SimpleNamespace(message=message, finish_reason="stop")]
    )


class FakeChat:
    """Answer every request with a verdict, except for marked repositories."""

    def __init__(self, failing: dict[str, Exception | str | None] | None = None):
        """Configure the repositories that get an error or another answer.

        Args:
            failing: Repository name to an exception to raise, an answer to
                give instead of the verdict, or None for an empty completion.
        """
        self.failing = failing or {}
        self.requests: list[str] = []

    async def generate(self, model, messages, **kwargs):
        """Return a library verdict, or what ``failing`` says."""
        content = messages[1]["content"]
        self.requests.append(content)
        for name, outcome in self.failing.items():
            if f"Repository: {name}\n" in content:
                if isinstance(outcome, Exception):
                    raise outcome
                return completion(outcome)
        return completion(verdict_answer())


def probed_candidates(count: int) -> list[ProbedRepository]:
    """Return probed candidates that have not been parsed."""
    return [
        ProbedRepository(
            repository_record(f"o/r{index:03d}"), probe_record(commit_id("c"))
        )
        for index in range(count)
    ]
