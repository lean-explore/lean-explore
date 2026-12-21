"""Tests for the lock on an extraction directory."""

import pytest

from lean_explore.extract.lock import (
    ExtractionBusyError,
    discovery_lock,
    embeddings_lock,
    extraction_lock,
    run_lock,
    sources_lock,
)


def test_shared_holders_do_not_exclude_each_other(tmp_path):
    """Two runs that only add to an extraction can hold it together."""
    with extraction_lock(tmp_path, exclusive=False):
        with extraction_lock(tmp_path, exclusive=False):
            pass


@pytest.mark.parametrize("first, second", [(True, False), (False, True), (True, True)])
def test_an_update_excludes_other_runs(tmp_path, first, second):
    """An update cannot start beside another run, nor another run beside it."""
    with extraction_lock(tmp_path, exclusive=first):
        with pytest.raises(ExtractionBusyError, match=str(tmp_path)):
            with extraction_lock(tmp_path, exclusive=second):
                pass


def test_lock_is_released_at_the_end(tmp_path):
    """The extraction is free again once the holder is done, even on error."""
    with pytest.raises(ValueError):
        with extraction_lock(tmp_path, exclusive=True):
            raise ValueError("failed")

    with extraction_lock(tmp_path, exclusive=True):
        pass


def test_sources_are_held_by_one_run_at_a_time(tmp_path):
    """A second run cannot fetch or parse until the first is done."""
    lean_root = tmp_path / "lean"

    with sources_lock(lean_root):
        with pytest.raises(ExtractionBusyError, match="fetching or parsing"):
            with sources_lock(lean_root):
                pass

    with sources_lock(lean_root):
        pass


def test_embeddings_are_generated_by_one_run_at_a_time(tmp_path):
    """Two runs that share the extraction cannot both generate embeddings."""
    with extraction_lock(tmp_path, exclusive=False):
        with embeddings_lock(tmp_path):
            with extraction_lock(tmp_path, exclusive=False):
                with pytest.raises(ExtractionBusyError, match="embeddings"):
                    with embeddings_lock(tmp_path):
                        pass

    with embeddings_lock(tmp_path):
        pass


def test_scheduled_runs_do_not_overlap(tmp_path):
    """A run finds the directory held, and free once the holder is done."""
    directory = tmp_path / "work"

    with run_lock(directory, "index build"):
        with pytest.raises(ExtractionBusyError, match="Another index build"):
            with run_lock(directory, "index build"):
                pass
        # The run's own locks on what it works with are other files.
        with extraction_lock(directory, exclusive=True):
            pass

    with run_lock(directory, "index build"):
        pass


def test_discovery_commands_hold_their_state_directory(tmp_path):
    """The directory is created, and held by one command at a time."""
    state = tmp_path / "data" / "discovery"

    with discovery_lock(state):
        with pytest.raises(ExtractionBusyError, match="discovery command"):
            with discovery_lock(state):
                pass

    with discovery_lock(state):
        pass
