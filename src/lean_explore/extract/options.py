"""Command-line options shared by the extraction commands, and their parsing."""

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

import click

from lean_explore.extract.packages.registry_file import install_registry_files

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

_INFORMALIZE_OPTIONS = [
    click.option(
        "--informalize-provider",
        type=click.Choice(["openrouter", "codex", "codex-server", "claude"]),
        default="openrouter",
        help="Model provider: the OpenRouter API, or the Codex or Claude CLI",
    ),
    click.option(
        "--informalize-model",
        default=None,
        help="Model for generating informalizations (default: the provider's)",
    ),
    click.option(
        "--informalize-reasoning-effort",
        default=None,
        help="Reasoning effort to request (default: the provider's; none for codex)",
    ),
    click.option(
        "--informalize-group-size",
        type=click.IntRange(min=1),
        default=8,
        help="Declarations asked for in one request",
    ),
    click.option(
        "--informalize-max-concurrent",
        type=int,
        default=10,
        help="Maximum concurrent informalization requests",
    ),
    click.option(
        "--informalize-packages",
        default="",
        help="Comma-separated packages to describe, in that order (default: all)",
    ),
    click.option(
        "--informalize-limit",
        type=int,
        default=None,
        help="Limit number of declarations to informalize (for testing)",
    ),
]

REGISTRY_VARIABLE = "LEAN_EXPLORE_REGISTRY"
"""Environment variable naming the registry files, separated like ``PATH``."""

_REGISTRY_OPTIONS = [
    click.option(
        "--registry",
        multiple=True,
        type=click.Path(dir_okay=False, path_type=Path),
        envvar=REGISTRY_VARIABLE,
        help="Registry file listing the packages to extract, in place of the "
        "built-in list. Repeatable, highest priority first; a missing file "
        "after the first is skipped.",
    ),
    click.option(
        "--registry-allow-file-urls",
        is_flag=True,
        help="Let registry entries name file:// repositories of this machine",
    ),
]


def _add_options(command: CommandT, options: list) -> CommandT:
    """Add options to a command so that its help lists them in order."""
    for option in reversed(options):
        command = option(command)
    return command


def embedding_options(command: CommandT) -> CommandT:
    """Add the options of the embeddings step to a command, in order."""
    return _add_options(command, _EMBEDDING_OPTIONS)


def informalize_options(command: CommandT) -> CommandT:
    """Add the options of the informalization step to a command, in order."""
    return _add_options(command, _INFORMALIZE_OPTIONS)


def registry_options(command: CommandT) -> CommandT:
    """Add the options that replace the built-in package list, in order.

    The registry files they name are installed before the command runs, and
    the command itself does not receive the options.

    Raises:
        click.UsageError: When the command is called, if a registry file is
            missing or malformed.
    """

    @functools.wraps(command)
    def with_registry(
        *arguments: Any,
        registry: tuple[Path, ...],
        registry_allow_file_urls: bool,
        **options: Any,
    ) -> object:
        try:
            install_registry_files(registry, registry_allow_file_urls)
        except (ValueError, FileNotFoundError) as error:
            raise click.UsageError(str(error)) from error
        return command(*arguments, **options)

    return _add_options(cast(CommandT, with_registry), _REGISTRY_OPTIONS)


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
