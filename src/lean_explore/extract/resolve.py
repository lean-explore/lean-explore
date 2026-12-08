"""Turn the command line's choices into the steps and directory of a run."""

import logging
import os
from pathlib import Path

import click

from lean_explore.config import Config
from lean_explore.extract.settings import PipelineSteps

logger = logging.getLogger(__name__)


def resolve_steps(
    run_doc_gen4: bool,
    parse_docs: bool | None,
    informalize: bool | None,
    embeddings: bool | None,
    index: bool | None,
    update: bool | None = None,
) -> PipelineSteps:
    """Resolve tri-state CLI step flags into a concrete step selection.

    If no step flag was given and ``--run-doc-gen4`` was not passed, every
    step runs. Otherwise only the explicitly enabled steps run, so a lone
    ``--no-<step>`` flag disables every step.

    Args:
        run_doc_gen4: Whether ``--run-doc-gen4`` was passed.
        parse_docs: ``--parse-docs`` flag value, or None when not given.
        informalize: ``--informalize`` flag value, or None when not given.
        embeddings: ``--embeddings`` flag value, or None when not given.
        index: ``--index`` flag value, or None when not given.
        update: ``--update`` flag value, or None when not given.

    Returns:
        The resolved step selection. An update is never selected by default.
    """
    flags = (parse_docs, informalize, embeddings, index, update)
    if not run_doc_gen4 and all(flag is None for flag in flags):
        return PipelineSteps(True, True, True, True)
    return PipelineSteps(*(bool(flag) for flag in flags))


def resolve_extraction_path(create_new: bool) -> Path:
    """Choose the extraction directory for this run.

    Args:
        create_new: Create a new timestamped directory (used when parsing
            docs); otherwise reuse the latest existing extraction.

    Returns:
        Path to the extraction directory.

    Raises:
        click.ClickException: If reusing and no extraction exists yet.
    """
    if create_new:
        new_path = Config.create_timestamped_extraction_path()
        logger.info("Created new extraction directory: %s", new_path)
        return new_path

    extraction_path = Config.get_latest_extraction_path()
    if extraction_path is None:
        raise click.ClickException(
            "No existing extraction found. Run with --parse-docs first."
        )
    logger.info("Using existing extraction: %s", extraction_path)
    return extraction_path


def database_url_for(extraction_path: Path) -> str:
    """Return the async SQLite URL of ``lean_explore.db`` in an extraction."""
    return f"sqlite+aiosqlite:///{extraction_path / 'lean_explore.db'}"


def require_openrouter_key() -> None:
    """Fail fast when the OpenRouter API key needed to informalize is missing.

    Raises:
        RuntimeError: If ``OPENROUTER_API_KEY`` is not set.
    """
    if not os.getenv("OPENROUTER_API_KEY"):
        logger.error(
            "OPENROUTER_API_KEY environment variable is required for informalization"
        )
        raise RuntimeError("OPENROUTER_API_KEY not set")
