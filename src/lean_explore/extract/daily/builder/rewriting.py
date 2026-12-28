"""Rewrite long descriptions that earlier runs wrote as paragraphs.

A build rewrites only what it has just described. This goes through the rest
of the working database, as far as a limit and the spending limit allow; the
next build carries the result to the serving server.
"""

from pathlib import Path

from sqlalchemy.ext.asyncio import create_async_engine

from lean_explore.extract.daily.builder.assembly import WorkLayout
from lean_explore.extract.daily.settings import BuildSettings
from lean_explore.extract.daily.versions import DATABASE_NAME
from lean_explore.extract.informalize.pipeline import generator_for_run
from lean_explore.extract.informalize.structured import (
    Rewritten,
    rewrite_long_descriptions,
)
from lean_explore.extract.lock import extraction_lock, run_lock
from lean_explore.extract.resolve import database_url_for
from lean_explore.util.text_generation import TextGenerator


def _require_database(directory: Path) -> None:
    if not (directory / DATABASE_NAME).exists():
        raise FileNotFoundError(f"There is no working database in {directory}")


async def run_rewriting(
    settings: BuildSettings, limit: int, generator: TextGenerator | None = None
) -> Rewritten:
    """Rewrite long descriptions of the working database.

    No build can run meanwhile, so the limit should leave time for the next.

    Args:
        settings: Build settings.
        limit: Most descriptions to rewrite.
        generator: Model to send requests to in place of the configured one.

    Returns:
        What became of them.

    Raises:
        ExtractionBusyError: If a build is in progress.
        FileNotFoundError: If no build has made a working database yet.
    """
    layout, options = WorkLayout(settings.work_directory), settings.informalize
    _require_database(layout.extraction)
    with (
        run_lock(layout.root, "index build"),
        extraction_lock(layout.extraction, exclusive=True),
    ):
        engine = create_async_engine(database_url_for(layout.extraction))
        try:
            async with generator_for_run(
                generator,
                options.provider,
                options.resolved_model,
                options.reasoning_effort,
            ) as model:
                return await rewrite_long_descriptions(
                    engine, model, limit=limit, max_concurrent=options.max_concurrent
                )
        finally:
            await engine.dispose()
