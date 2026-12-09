"""Tests for parsing command-line option values."""

import pytest

from lean_explore.extract.options import embedding_devices_for, split_names


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", []), ("a", ["a"]), (" a, b ,", ["a", "b"]), (",,", [])],
)
def test_split_names(value, expected):
    """Entries are stripped and blank ones dropped."""
    assert split_names(value) == expected


def test_devices_without_a_server():
    """Devices are read when no server is given."""
    assert embedding_devices_for("all", None) == ["all"]


def test_no_devices_with_a_server():
    """A server alone is fine."""
    assert embedding_devices_for("", "http://localhost:5001") == []


def test_devices_with_a_server_are_rejected():
    """A server embeds on its own devices, so none can be chosen."""
    with pytest.raises(ValueError, match="cannot be used with"):
        embedding_devices_for("cuda:0", "http://localhost:5001")
