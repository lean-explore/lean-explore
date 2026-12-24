"""Command line for training the tree ranker: ``python -m lean_explore.train``."""

import argparse
import asyncio
import logging
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np

from lean_explore.search.engine import SearchEngine
from lean_explore.search.text_base import DeclarationText
from lean_explore.search.tree_ranker import TreeModel
from lean_explore.train.features import FeatureBuilder, FeatureSet
from lean_explore.train.metrics import CUTOFFS, Scores, evaluate
from lean_explore.train.queries import read_queries, write_queries
from lean_explore.train.ranker import (
    check_distinct,
    combine,
    cross_validate,
    fit,
    save,
)
from lean_explore.train.synthetic import synthetic_queries

logger = logging.getLogger("lean_explore.train")

DATABASE_FILE = "lean_explore.db"


def _declarations(database: Path) -> list[DeclarationText]:
    """Every declaration of a database, read without changing it."""
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute(
            "SELECT id, name, module, docstring, source_text, informalization, "
            "dependencies FROM declarations ORDER BY id"
        )
        return [DeclarationText(*row) for row in rows]


def _load(paths: Sequence[Path]) -> FeatureSet:
    """Read feature sets as one."""
    return combine([FeatureSet.load(path) for path in paths])


def _split(features: FeatureSet, split: str) -> FeatureSet:
    """The queries of a split.

    Raises:
        ValueError: If there are none.
    """
    chosen = [i for i, query in enumerate(features.queries) if query.split == split]
    if not chosen:
        raise ValueError(f"No query is in the split {split!r}")
    return features.select(chosen)


def _synthesize(arguments: argparse.Namespace) -> None:
    """Write synthetic queries, leaving out the answers of given query files."""
    exclude = {
        name
        for path in arguments.exclude
        for query in read_queries(path)
        for name, grade in query.judgments.items()
        if grade > 0
    }
    queries = synthetic_queries(
        _declarations(arguments.data / DATABASE_FILE),
        arguments.count,
        exclude=exclude,
        seed=arguments.seed,
    )
    write_queries(queries, arguments.output)
    logger.info("Wrote %d queries to %s", len(queries), arguments.output)


async def _build(arguments: argparse.Namespace) -> None:
    """Write the features of a file of judged queries."""
    queries = read_queries(arguments.queries)
    database = (arguments.data / DATABASE_FILE).resolve()
    async with SearchEngine(
        db_url=f"sqlite+aiosqlite:///{database}",
        data_directory=arguments.data,
        text_index_path=arguments.text_index,
        embedding_view_path=arguments.embedding_view,
    ) as engine:
        use_view = arguments.embedding_view is not None
        builder = FeatureBuilder(engine, use_view, arguments.view_depth)
        features = await builder.build(queries)
    features.save(arguments.output)
    logger.info(
        "Wrote %d candidates of %d queries to %s",
        len(features.features),
        len(features.queries),
        arguments.output,
    )


def _log_scores(title: str, scores: dict[str, Scores]) -> None:
    """Log one line of scores per query type."""
    for name, score in scores.items():
        success = "  ".join(f"S@{k} {score.success[k]:.3f}" for k in CUTOFFS)
        logger.info(
            "%s  %-20s n=%-5d %s  MRR@10 %.3f",
            title,
            name,
            score.queries,
            success,
            score.reciprocal_rank,
        )


def _fit(arguments: argparse.Namespace) -> None:
    """Train a model on the "train" split and write it."""
    # All splits are compared first: a query that is scored in one file may not
    # be trained on through another.
    judged, extra = _load(arguments.features), None
    if arguments.extra:
        extra = _load(arguments.extra)
        check_distinct([judged, extra])
        extra = _split(extra, "train")
    judged = _split(judged, "train")
    options = {"seed": arguments.seed, "threads": arguments.threads}
    if arguments.folds:
        scores = cross_validate(judged, extra, folds=arguments.folds, **options)
        _log_scores("cross-validation", evaluate(judged, scores))
    save(fit(judged, extra, **options), judged, arguments.output)
    logger.info("Wrote %s", arguments.output)


def _evaluate(arguments: argparse.Namespace) -> None:
    """Log a model's scores on one split, beside plain rank fusion.

    Raises:
        ValueError: If the features come from another view or, for a model that
            reads the package feature, other packages than the model's.
    """
    model = TreeModel(arguments.model)
    features = _split(_load(arguments.features), arguments.split)
    if model.view != features.view:
        raise ValueError("The model was trained with another embedding view")
    if model.uses_package and model.packages != features.packages:
        raise ValueError("The model was trained with other packages")
    fusion = features.features[:, features.names.index("prod_fusion")]
    _log_scores("fusion", evaluate(features, fusion.astype(np.float64)))
    _log_scores("tree  ", evaluate(features, model.score(features.features)))


def _add_data_commands(commands: "argparse._SubParsersAction") -> None:
    """The commands that read an index."""
    command = commands.add_parser("synthesize", help="make queries from declarations")
    command.add_argument("data", type=Path, help="directory with lean_explore.db")
    command.add_argument("output", type=Path, help="JSON Lines file to write")
    command.add_argument("--count", type=int, default=1600)
    command.add_argument("--seed", type=int, default=0)
    command.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="judged queries whose answers may not be used, such as a benchmark's",
    )

    command = commands.add_parser("features", help="featurize judged queries")
    command.add_argument("data", type=Path, help="directory with the index")
    command.add_argument("queries", type=Path, help="JSON Lines file of queries")
    command.add_argument("output", type=Path, help="directory to write")
    command.add_argument("--text-index", type=Path)
    command.add_argument("--embedding-view", type=Path, help="adds its features")
    command.add_argument("--view-depth", type=int, default=0)


def _parser() -> argparse.ArgumentParser:
    """The commands and their options."""
    parser = argparse.ArgumentParser(prog="python -m lean_explore.train")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_data_commands(commands)

    command = commands.add_parser("fit", help="train a model")
    command.add_argument("features", type=Path, nargs="+")
    command.add_argument("--output", type=Path, required=True, help="model file")
    command.add_argument("--extra", type=Path, action="append", default=[])
    command.add_argument("--folds", type=int, default=0, help="also cross-validate")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--threads", type=int, default=0)

    command = commands.add_parser("evaluate", help="score a model")
    command.add_argument("model", type=Path)
    command.add_argument("features", type=Path, nargs="+")
    command.add_argument("--split", default="development")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one command."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments = _parser().parse_args(argv)
    if arguments.command == "features":
        asyncio.run(_build(arguments))
    else:
        commands = {"synthesize": _synthesize, "fit": _fit, "evaluate": _evaluate}
        commands[arguments.command](arguments)


if __name__ == "__main__":
    main()
