"""Tests for what a pipeline run holds while it works."""

from pathlib import Path

import pytest

import lean_explore.extract.__main__ as pipeline
from lean_explore.extract.__main__ import database_url_for, run_pipeline


def _recorder(calls: list, name: str):
    """Return an async function that records its call under ``name``."""

    async def record(*args, **kwargs):
        calls.append((name, args, kwargs))

    return record


@pytest.fixture
def recorded_steps(monkeypatch) -> list:
    """Replace every pipeline step with a recorder."""
    calls: list = []
    for name in (
        "_run_doc_gen4_step",
        "_run_extract_step",
        "_run_informalize_step",
        "_run_embeddings_step",
        "_run_index_step",
    ):
        monkeypatch.setattr(pipeline, name, _recorder(calls, name))
    monkeypatch.setattr(pipeline, "setup_logging", lambda verbose: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return calls


async def test_update_runs_in_place_of_parsing(tmp_path, recorded_steps, monkeypatch):
    """An update runs before the enrichment steps, holding the extraction."""
    from lean_explore.extract.lock import (
        ExtractionBusyError,
        extraction_lock,
        sources_lock,
    )

    async def update_step(engine, extraction_path, prune):
        recorded_steps.append(("_run_update_step", (engine, extraction_path), {}))
        with pytest.raises(ExtractionBusyError):
            with extraction_lock(tmp_path, exclusive=False):
                pass
        with pytest.raises(ExtractionBusyError):
            with sources_lock(Path("lean")):
                pass

    monkeypatch.setattr(pipeline, "_run_update_step", update_step)
    await run_pipeline(
        database_url=database_url_for(tmp_path),
        extraction_path=tmp_path,
        parse_docs=False,
        update=True,
        informalize_packages=["mathlib"],
    )

    assert [name for name, _, _ in recorded_steps] == [
        "_run_update_step",
        "_run_informalize_step",
        "_run_embeddings_step",
        "_run_index_step",
    ]
    assert recorded_steps[0][1][1] == tmp_path
    assert recorded_steps[1][1][1].packages == ("mathlib",)
    with extraction_lock(tmp_path, exclusive=True), sources_lock(Path("lean")):
        pass


async def test_sources_are_free_once_they_have_been_read(
    tmp_path, recorded_steps, monkeypatch
):
    """The later steps do not hold the sources against another run."""
    from lean_explore.extract.lock import sources_lock

    async def informalize_step(engine, settings):
        with sources_lock(Path("lean")):
            recorded_steps.append(("free", (), {}))

    monkeypatch.setattr(pipeline, "_run_informalize_step", informalize_step)
    await run_pipeline(
        database_url=database_url_for(tmp_path), extraction_path=tmp_path
    )

    assert [name for name, _, _ in recorded_steps] == [
        "_run_extract_step",
        "free",
        "_run_embeddings_step",
        "_run_index_step",
    ]


@pytest.mark.parametrize(("index", "shared"), [(True, False), (False, True)])
async def test_index_build_takes_the_extraction_alone(
    tmp_path, recorded_steps, monkeypatch, index, shared
):
    """The indices are built from one state: nothing else writes meanwhile."""
    from lean_explore.extract.lock import ExtractionBusyError, extraction_lock

    async def embeddings_step(engine, settings):
        try:
            with extraction_lock(tmp_path, exclusive=False):
                recorded_steps.append(("shared", (), {}))
        except ExtractionBusyError:
            recorded_steps.append(("alone", (), {}))

    monkeypatch.setattr(pipeline, "_run_embeddings_step", embeddings_step)
    await run_pipeline(
        database_url=database_url_for(tmp_path),
        extraction_path=tmp_path,
        parse_docs=False,
        informalize=False,
        index=index,
    )

    assert recorded_steps[0][0] == ("shared" if shared else "alone")


@pytest.mark.parametrize("embeddings", [True, False])
async def test_embedding_runs_hold_the_embeddings(
    tmp_path, recorded_steps, monkeypatch, embeddings
):
    """A run that embeds keeps another from embedding the same extraction."""
    from lean_explore.extract.lock import ExtractionBusyError, embeddings_lock

    async def informalize_step(engine, settings):
        try:
            with embeddings_lock(tmp_path):
                recorded_steps.append(("free", (), {}))
        except ExtractionBusyError:
            recorded_steps.append(("held", (), {}))

    monkeypatch.setattr(pipeline, "_run_informalize_step", informalize_step)
    await run_pipeline(
        database_url=database_url_for(tmp_path),
        extraction_path=tmp_path,
        parse_docs=False,
        informalize=True,
        embeddings=embeddings,
        index=False,
    )

    assert recorded_steps[0][0] == ("held" if embeddings else "free")
