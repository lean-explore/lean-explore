"""Command-line options shared by the extraction commands, and their parsing."""

import functools
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar, cast

import click
from typing_extensions import TypedDict

from lean_explore.extract.packages.registry_file import (
    DEFAULT_ALLOWED_HOSTS,
    install_registry_files,
)
from lean_explore.extract.prune import (
    DEFAULT_PRUNE_DAYS,
    DEFAULT_PRUNE_FRACTION,
    Prune,
)
from lean_explore.extract.source.fetch import FETCH_SETTINGS
from lean_explore.extract.source.parse_worker import PARSE_SETTINGS

CommandT = TypeVar("CommandT", bound=Callable[..., object])


class StepSettings(TypedDict):
    """The options that ``main`` hands to ``run_pipeline`` as they are."""

    informalize_provider: str
    informalize_model: str | None
    informalize_reasoning_effort: str | None
    informalize_group_size: int
    informalize_max_concurrent: int
    informalize_limit: int | None
    embedding_model: str
    embedding_batch_size: int
    embedding_limit: int | None
    embedding_max_seq_length: int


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

REGISTRY_HOSTS_VARIABLE = "LEAN_EXPLORE_REGISTRY_HOSTS"
"""Environment variable naming the hosts of ``--registry-allowed-hosts``."""

_REGISTRY_OPTIONS = [
    click.option(
        "--registry",
        multiple=True,
        type=click.Path(dir_okay=False, path_type=Path),
        envvar=REGISTRY_VARIABLE,
        help="Registry file listing the packages to extract, in place of the "
        "built-in list. Repeatable. The first is the curated file and must be "
        "well formed; a later one is taken to be written by a discovery tool: "
        "it is skipped while missing or unreadable, and so is each of its "
        "entries that is malformed.",
    ),
    click.option(
        "--registry-allow-file-urls",
        is_flag=True,
        help="Let registry entries name file:// repositories of this machine",
    ),
    click.option(
        "--registry-allowed-hosts",
        default=",".join(DEFAULT_ALLOWED_HOSTS),
        envvar=REGISTRY_HOSTS_VARIABLE,
        show_default=True,
        help="Comma-separated hosts that packages of a registry file after the "
        "first may be fetched from",
    ),
    click.option(
        "--fetch-parallel",
        type=click.IntRange(min=1),
        default=FETCH_SETTINGS.parallel,
        show_default=True,
        help="Packages fetched at once",
    ),
    click.option(
        "--fetch-timeout",
        type=click.FloatRange(min=1),
        default=FETCH_SETTINGS.timeout_seconds,
        show_default=True,
        help="Seconds one git command may run before it is stopped",
    ),
    click.option(
        "--fetch-max-megabytes",
        type=click.IntRange(min=1),
        default=FETCH_SETTINGS.max_repository_megabytes,
        show_default=True,
        help="Size the files of a commit, and a download, of a package that "
        "nobody curated may have",
    ),
    click.option(
        "--fetch-max-files",
        type=click.IntRange(min=1),
        default=FETCH_SETTINGS.max_files,
        show_default=True,
        help="Files a commit of a package that nobody curated may hold",
    ),
    click.option(
        "--fetch-max-lean-file-megabytes",
        type=click.IntRange(min=1),
        default=FETCH_SETTINGS.max_lean_file_megabytes,
        show_default=True,
        help="Size one .lean file of a package that nobody curated may have",
    ),
    click.option(
        "--parse-timeout",
        type=click.FloatRange(min=1),
        default=PARSE_SETTINGS.timeout_seconds,
        show_default=True,
        help="Seconds parsing a package that nobody curated may take before the "
        "package is left out",
    ),
    click.option(
        "--parse-max-megabytes",
        type=click.IntRange(min=1),
        default=PARSE_SETTINGS.max_megabytes,
        show_default=True,
        help="Memory parsing a package that nobody curated may use before the "
        "package is left out",
    ),
    click.option(
        "--parse-max-declarations",
        type=click.IntRange(min=1),
        default=PARSE_SETTINGS.max_declarations,
        show_default=True,
        help="Declarations taken from a package that nobody curated and whose "
        "entry sets no max_declarations",
    ),
]

_PRUNE_OPTIONS = [
    click.option(
        "--prune-removed",
        is_flag=True,
        help="With --update, delete the declarations and clones of packages "
        "that are no longer in the registry (default: keep them and log how "
        "many there are)",
    ),
    click.option(
        "--prune-max-fraction",
        type=click.FloatRange(min=0, max=1),
        default=DEFAULT_PRUNE_FRACTION,
        show_default=True,
        help="Largest share of the stored declarations that --prune-removed "
        "deletes in one run; past it nothing is deleted",
    ),
    click.option(
        "--prune-after-days",
        type=click.FloatRange(min=0),
        default=DEFAULT_PRUNE_DAYS,
        show_default=True,
        help="Days a package must have been absent from the registry before "
        "--prune-removed deletes it",
    ),
]


def _add_options(
    command: CommandT, options: Sequence[Callable[[CommandT], CommandT]]
) -> CommandT:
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


def prune_options(command: CommandT) -> CommandT:
    """Add the options that remove unregistered packages, in order.

    The command receives them as one ``prune`` argument.
    """

    @functools.wraps(command)
    def with_prune(
        *,
        prune_removed: bool,
        prune_max_fraction: float,
        prune_after_days: float,
        **others: object,
    ) -> object:
        prune = Prune(prune_removed, prune_max_fraction, prune_after_days)
        return command(prune=prune, **others)

    return _add_options(cast(CommandT, with_prune), _PRUNE_OPTIONS)


def registry_options(command: CommandT) -> CommandT:
    """Add the options that say which packages to extract, and within what limits.

    The registry files they name are installed, and the settings for fetching
    and parsing put in effect, before the command runs; the command itself
    does not receive the options.

    Raises:
        click.UsageError: When the command is called, if the first registry
            file is missing or malformed.
    """

    @functools.wraps(command)
    def with_registry(
        *,
        registry: tuple[Path, ...],
        registry_allow_file_urls: bool,
        registry_allowed_hosts: str,
        fetch_parallel: int,
        fetch_timeout: float,
        fetch_max_megabytes: int,
        fetch_max_files: int,
        fetch_max_lean_file_megabytes: int,
        parse_timeout: float,
        parse_max_megabytes: int,
        parse_max_declarations: int,
        **others: object,
    ) -> object:
        FETCH_SETTINGS.parallel = fetch_parallel
        FETCH_SETTINGS.timeout_seconds = fetch_timeout
        FETCH_SETTINGS.max_repository_megabytes = fetch_max_megabytes
        FETCH_SETTINGS.max_files = fetch_max_files
        FETCH_SETTINGS.max_lean_file_megabytes = fetch_max_lean_file_megabytes
        PARSE_SETTINGS.timeout_seconds = parse_timeout
        PARSE_SETTINGS.max_megabytes = parse_max_megabytes
        PARSE_SETTINGS.max_declarations = parse_max_declarations
        hosts = [host.lower() for host in split_names(registry_allowed_hosts)]
        try:
            install_registry_files(registry, registry_allow_file_urls, hosts)
        except (ValueError, FileNotFoundError) as error:
            raise click.UsageError(str(error)) from error
        return command(**others)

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
