"""Remove the search indices of an extraction that no longer match its database.

The indices refer to declarations by id and are built from the database as
it was. When an in-place update changes what they were built from, they are
removed, so that search does not look up ids the database no longer has.
"""

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

INDEX_FILES = (
    "informalization_faiss.index",
    "informalization_faiss_ids_map.json",
    "bm25_ids_map.json",
    "bm25_name_raw",
    "bm25_name_spaced",
    "text_index",
    "embedding_view",
)
"""The search indices of an extraction, which refer to declarations by id."""

TEXT_INDEX = "text_index"
"""The index that also reads sources, docstrings, modules and dependencies."""


def remove_search_indices(directory: Path) -> None:
    """Remove an extraction's search indices.

    Search only uses an extraction that has all of them, so until they are
    built again it falls back to an earlier extraction instead of looking up
    ids that the database no longer has.

    Args:
        directory: Directory of the extraction.
    """
    for name in INDEX_FILES:
        path = directory / name
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    logger.info("Removed the search indices of %s; run --index to rebuild", directory)


def remove_text_index(directory: Path) -> None:
    """Remove an extraction's text index, leaving its other indices.

    The tree search styles then fall back until it is built again.

    Args:
        directory: Directory of the extraction.
    """
    for name in (TEXT_INDEX, "embedding_view"):  # The view is outdated with it.
        path = directory / name
        if path.is_dir():
            shutil.rmtree(path)
            logger.info("Removed the %s of %s; run --index to rebuild", name, directory)
