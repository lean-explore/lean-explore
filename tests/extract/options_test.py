"""Tests for parsing command-line option values."""

import inspect

import click
import pytest
from click.testing import CliRunner

from lean_explore.config import Config
from lean_explore.extract import __main__ as pipeline
from lean_explore.extract.options import (
    embedding_devices_for,
    embedding_options,
    split_names,
)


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


@pytest.mark.parametrize("value", ["0", "-1"])
def test_batch_size_must_be_positive(value):
    """A batch size below one is a usage error."""

    @click.command()
    @embedding_options
    def command(**options):
        pass

    result = CliRunner().invoke(command, ["--embedding-batch-size", value])

    assert result.exit_code == 2
    assert "--embedding-batch-size" in result.output


def test_every_option_is_a_parameter_of_the_pipeline(tmp_path, monkeypatch):
    """An option the pipeline does not know would fail only once a run starts."""
    signature = inspect.signature(pipeline.run_pipeline)
    bound = []
    monkeypatch.setattr(Config, "DATA_DIRECTORY", tmp_path)

    async def bind(**arguments):
        bound.append(signature.bind(**arguments))

    monkeypatch.setattr(pipeline, "run_pipeline", bind)

    result = CliRunner().invoke(pipeline.main, [], catch_exceptions=False)

    assert result.exit_code == 0 and len(bound) == 1
