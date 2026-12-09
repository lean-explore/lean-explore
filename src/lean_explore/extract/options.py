"""Command-line options of the embeddings step, and parsing of option values."""

from collections.abc import Callable
from typing import TypeVar

import click

CommandT = TypeVar("CommandT", bound=Callable[..., object])

_EMBEDDING_OPTIONS = [
    click.option(
        "--embedding-model",
        default="Qwen/Qwen3-Embedding-0.6B",
        help="Sentence transformer model for embeddings",
    ),
    click.option(
        "--embedding-batch-size",
        type=click.IntRange(min=1),
        default=250,
        help="Declarations per embedding request (lower = less memory, default 250)",
    ),
    click.option(
        "--embedding-limit",
        type=int,
        default=None,
        help="Limit number of declarations for embeddings (for testing)",
    ),
    click.option(
        "--embedding-max-seq-length",
        type=int,
        default=512,
        help="Max sequence length for embeddings (lower = less memory, default 512)",
    ),
    click.option(
        "--embedding-server-url",
        default=None,
        help="URL of a running backend server to use for embedding generation "
        "(e.g. http://localhost:5001)",
    ),
    click.option(
        "--embedding-devices",
        default="",
        help="Comma-separated devices to embed on at once, e.g. cuda:0,cuda:1, or "
        "'all' for every visible CUDA device (default: one, chosen automatically)",
    ),
]


def embedding_options(command: CommandT) -> CommandT:
    """Add the options of the embeddings step to a command, in order."""
    for option in reversed(_EMBEDDING_OPTIONS):
        command = option(command)
    return command


def split_names(value: str) -> list[str]:
    """Split a comma-separated option value, dropping blank entries."""
    return [name.strip() for name in value.split(",") if name.strip()]


def embedding_devices_for(devices: str, server_url: str | None) -> list[str]:
    """Read the ``--embedding-devices`` value.

    Args:
        devices: Comma-separated device names, or ``all``.
        server_url: The ``--embedding-server-url`` value, if any.

    Returns:
        The device names given.

    Raises:
        ValueError: If devices are given together with a server, which embeds
            on its own devices.
    """
    names = split_names(devices)
    if names and server_url:
        raise ValueError(
            "--embedding-devices cannot be used with --embedding-server-url."
        )
    return names
