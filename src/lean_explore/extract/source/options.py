"""Command-line options for how source packages are read."""

from collections.abc import Callable
from typing import TypeVar

import click

from lean_explore.extract.settings import NAME_CONFIDENCES

Command = TypeVar("Command", bound=Callable)


def name_options(command: Command) -> Command:
    """Add ``--derive-names`` and ``--min-name-confidence`` to a click command."""
    command = click.option(
        "--min-name-confidence",
        type=click.Choice(NAME_CONFIDENCES),
        default="exact",
        help="Least trusted source names to store (default: exact)",
    )(command)
    return click.option(
        "--derive-names/--no-derive-names",
        default=True,
        help="Name anonymous instances and default simps lemmas of source packages",
    )(command)
