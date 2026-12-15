"""Tests for reading Lake files and READMEs from GraphQL probes."""

import json

from lean_explore.extract.discovery.github_client import GithubError
from lean_explore.extract.discovery.probe import (
    clean_readme,
    mathlib_from_lakefile,
    mathlib_from_manifest,
    normalise_probe,
    probe_repositories,
)
from lean_explore.extract.discovery.store import DiscoveryStore


class TestMathlibDependency:
    """Finding Mathlib in manifests and lakefiles."""

    def test_current_manifest(self):
        """Current manifests list packages with top-level fields."""
        manifest = {
            "packages": [
                {"name": "batteries", "rev": "1"},
                {"name": "mathlib", "rev": "abc", "inputRev": "v4.20.0"},
            ]
        }
        assert mathlib_from_manifest(json.dumps(manifest)) == {
            "rev": "abc",
            "input_rev": "v4.20.0",
        }

    def test_old_manifest(self):
        """Old manifests nest the fields under ``git``."""
        manifest = {"packages": [{"git": {"name": "mathlib", "rev": "def"}}]}
        assert mathlib_from_manifest(json.dumps(manifest)) == {
            "rev": "def",
            "input_rev": "",
        }

    def test_no_mathlib_or_bad_manifest(self):
        """Manifests without Mathlib or not JSON give None."""
        assert mathlib_from_manifest(json.dumps({"packages": []})) is None
        assert mathlib_from_manifest("{broken") is None
        assert mathlib_from_manifest(None) is None

    def test_lakefile_lean_git(self):
        """``require mathlib from git`` with a revision."""
        text = 'require mathlib from git\n  "https://github.com/x/mathlib4" @ "v4.9.0"'
        assert mathlib_from_lakefile(text, None) == "v4.9.0"

    def test_lakefile_lean_reservoir(self):
        """``require "leanprover-community" / "mathlib"`` with and without a pin."""
        pinned = 'require "leanprover-community" / "mathlib" @ git "v4.15.0"'
        assert mathlib_from_lakefile(pinned, None) == "v4.15.0"
        assert (
            mathlib_from_lakefile('require "leanprover-community" / "mathlib"', None)
            == ""
        )

    def test_lakefile_toml(self):
        """A ``[[require]]`` block named mathlib."""
        toml = (
            '[[require]]\nname = "batteries"\n\n'
            '[[require]]\nname = "mathlib"\nscope = "leanprover-community"\n'
            'rev = "v4.18.0"\n\n[[lean_lib]]\nname = "X"\n'
        )
        assert mathlib_from_lakefile(None, toml) == "v4.18.0"
        assert mathlib_from_lakefile(None, '[[require]]\nname = "aesop"\n') is None


def test_clean_readme():
    """Images, empty links and HTML are removed and the text truncated."""
    text = (
        '[![CI](https://x/badge.svg)](https://x)\n<p align="center">Title</p>\n\n\n\n'
        "Body ![logo](logo.png) text."
    )
    assert clean_readme(text) == "Title\n\nBody  text."
    assert clean_readme("abcdef", limit=3) == "abc"
    assert clean_readme(None) == ""


NODE = {
    "nameWithOwner": "someone/Project",
    "defaultBranchRef": {"name": "main", "target": {"oid": "0123abcd"}},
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


def test_normalise_probe():
    """A node becomes a flat probe record."""
    probe = normalise_probe(NODE, "2026-12-01T00:00:00Z")
    assert probe["commit"] == "0123abcd"
    assert probe["toolchain"] == "leanprover/lean4:v4.20.0"
    assert probe["has_lakefile"] and not probe["has_manifest"]
    assert probe["mathlib"] == {"rev": "", "input_rev": "v4.20.0"}
    assert probe["readme_name"] == "readme.rst"


class FakeGraphql:
    """Answer probe and README queries; fail batches larger than a limit."""

    def __init__(self, limit: int):
        """Fail any probe batch with more than ``limit`` repositories."""
        self.limit = limit
        self.calls = 0

    def graphql(self, query, variables):
        """Return one node per id, or README texts for a README query."""
        self.calls += 1
        if "ids" not in variables:
            return {name: {"object": {"text": "Other README"}} for name in ("r0", "r1")}
        if len(variables["ids"]) > self.limit:
            raise GithubError(502, "timeout")
        return {
            "nodes": [
                NODE if node_id != "gone" else None for node_id in variables["ids"]
            ]
        }


def test_probe_repositories_halves_and_caches(tmp_path):
    """Batches are halved on timeouts and cached by push date."""
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    records = [
        {"key": f"o/r{index}", "node_id": f"n{index}", "pushed_at": "2026-12-01"}
        for index in range(5)
    ] + [{"key": "o/gone", "node_id": "gone", "pushed_at": "2026-12-01"}]
    client = FakeGraphql(limit=2)
    assert probe_repositories(client, store, records) == 6
    probes = store.stage("probes")
    assert probes["o/r0"][1]["readme"] == "Other README"
    assert probes["o/gone"][1]["missing"] is True
    calls = client.calls
    assert probe_repositories(client, store, records) == 0
    assert client.calls == calls
