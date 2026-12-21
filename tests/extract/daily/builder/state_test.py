"""Tests for the build state file."""

import json

from lean_explore.extract.daily.builder.state import BuildState, load_state, save_state
from lean_explore.extract.daily.versions import write_json_atomically


def test_state_round_trips(tmp_path):
    """A saved state reads back the same, and a missing file is empty."""
    path = tmp_path / "state.json"
    assert load_state(path) == BuildState()
    state = BuildState("20261201_030000", {"demo": f"{'a' * 40} 0123"}, None)
    save_state(path, state)
    assert load_state(path) == state
    assert not list(tmp_path.glob(".*.tmp"))


def test_json_replaces_the_file_in_a_new_directory(tmp_path):
    """The file is written whole, and its directory is made if missing."""
    path = tmp_path / "nested" / "document.json"
    write_json_atomically(path, {"b": 1})
    write_json_atomically(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 2}
    assert [entry.name for entry in path.parent.iterdir()] == ["document.json"]
