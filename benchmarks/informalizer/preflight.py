"""Check search inputs before sending paid generation requests."""

import argparse
import logging
from pathlib import Path

from benchmarks.informalizer.inputs import load_targets
from benchmarks.informalizer.queries import load_queries

logger = logging.getLogger(__name__)


def check_queries(inputs: Path, queries: Path) -> int:
    """Require at least one query with an answer in the selected declarations."""
    targets = {target["name"] for target in load_targets(inputs)}
    selected = [query for query in load_queries([queries]) if query.hits() & targets]
    if not selected:
        raise ValueError(
            "No queries have an answer in the selected files; check QUERIES."
        )
    return len(selected)


def main() -> None:
    """Validate the query selection without loading an embedding model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    arguments = parser.parse_args()
    logger.info(
        "%d queries cover the selected files",
        check_queries(arguments.inputs, arguments.queries),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
