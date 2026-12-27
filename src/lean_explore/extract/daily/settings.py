"""Read the settings of the scheduled build and publish runs from JSON files.

Each server has one settings file. The build server's names the work
directory, the registry files, the informalization limits and where to send
built versions; the serving server's names the index root, the embedding
model and how to make the backend load a new version. Model names can be left
out of the files and given in the environment instead.

A file is checked when it is read: every value must have the type and the
range its setting allows, and one error lists everything that is wrong, so a
mistake is found when a run starts and not hours into it.
"""

import inspect
import json
import os
import types
from dataclasses import MISSING, Field, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

INFORMALIZE_MODEL_VARIABLE = "LEAN_EXPLORE_INFORMALIZE_MODEL"
"""Environment variable naming the informalization model when settings do not."""

EMBEDDING_MODEL_VARIABLE = "LEAN_EXPLORE_EMBEDDING_MODEL"
"""Environment variable naming the embedding model when settings do not."""

SettingsT = TypeVar("SettingsT")


class SettingsError(ValueError):
    """A settings file is malformed."""


@dataclass(frozen=True)
class InformalizeOptions:
    """How the build run informalizes.

    Attributes:
        enabled: Whether to informalize at all.
        provider: ``openrouter``, ``codex``, ``codex-server`` or ``claude``.
        model: Model name; None reads ``LEAN_EXPLORE_INFORMALIZE_MODEL`` and
            then falls back to the provider's default.
        reasoning_effort: Reasoning effort to request, or None.
        group_size: Declarations per request.
        max_concurrent: Requests in flight.
        max_generated: Most declarations one run may send; above it the run
            fails before sending anything and before it clears a description
            whose inputs changed. A quiet day sends a few thousand, an edit
            to a definition that many statements quote tens of thousands,
            and a new prompt version the whole index. None sets no limit.
        window_days: Length, in days, of the window that
            ``max_generated_in_window`` counts over.
        max_generated_in_window: Most declarations that the runs of the
            last ``window_days`` days may send together, this run included.
            None sets no limit.
        max_attempts: How many runs may ask the model for one declaration's
            description before it is left without one.
        max_undescribed_fraction: Largest share of the declarations that may
            lack a description in a version. A build above it is held: the
            working database stays up to date, and no version is made.
        rewrite_long: Whether a second pass rewrites the long ones among a
            run's new descriptions into a statement with lists of notation
            and hypotheses. It costs several times what describing them does,
            and stops at the same spending limit.
    """

    enabled: bool = True
    provider: str = "openrouter"
    model: str | None = None
    reasoning_effort: str | None = None
    group_size: int = 8
    max_concurrent: int = 10
    max_generated: int | None = 100000
    window_days: int = 7
    max_generated_in_window: int | None = 300000
    max_attempts: int = 3
    max_undescribed_fraction: float = 0.02
    rewrite_long: bool = False

    @property
    def resolved_model(self) -> str | None:
        """The model to use: the setting, the environment, or None."""
        return self.model or os.environ.get(INFORMALIZE_MODEL_VARIABLE) or None


@dataclass(frozen=True)
class TransferOptions:
    """Where the build run sends a finished version.

    Attributes:
        enabled: Whether to send at all.
        destination: rsync destination of the incoming directory, such as
            ``backend-user@serving-host:`` for a key restricted with ``rrsync``.
            Each version is sent into a directory of its own name below it.
        ssh_command: The ssh command rsync uses, with its options.
    """

    enabled: bool = False
    destination: str = ""
    ssh_command: str = "ssh -o BatchMode=yes"


@dataclass(frozen=True)
class BuildSettings:
    """Settings of the build run.

    Attributes:
        work_directory: Holds the clones, the working database, the built
            versions, the state and the lock.
        registries: Registry files, the curated one first; a file after the
            first that is missing is left out. Empty builds the built-in
            packages.
        allow_file_urls: Let registry entries name ``file://`` repositories
            of the build server.
        registry_allowed_hosts: Hosts that packages of a registry file after
            the first may be fetched from.
        prune_removed: Delete the declarations and clones of packages that
            are no longer in the registry files.
        prune_max_fraction: Largest share of the declarations that
            ``prune_removed`` deletes in one run.
        prune_after_days: Days a package must have been absent from the
            registry files before ``prune_removed`` deletes it.
        keep_builds: Built versions kept on the build server.
        informalize: Informalization options.
        transfer: Transfer options.
        notify_command: Command run after a failed run or a new version.
    """

    work_directory: Path
    registries: list[Path] = field(default_factory=list)
    allow_file_urls: bool = False
    registry_allowed_hosts: list[str] = field(default_factory=lambda: ["github.com"])
    prune_removed: bool = False
    prune_max_fraction: float = 0.05
    prune_after_days: float = 7.0
    keep_builds: int = 3
    informalize: InformalizeOptions = InformalizeOptions()
    transfer: TransferOptions = TransferOptions()
    notify_command: list[str] | None = None


@dataclass(frozen=True)
class PublishSettings:
    """Settings of the publish run.

    Attributes:
        index_root: Holds ``versions``, ``current``, ``previous`` and
            ``staging``.
        incoming_directory: Where the build server sends versions, each in a
            directory of its name; defaults to ``<index_root>/incoming``.
        keep_versions: Published versions kept for rollback.
        embedding_model: Sentence-transformer model; None reads
            ``LEAN_EXPLORE_EMBEDDING_MODEL`` and then takes the search
            engine's default. It must be the model the backend embeds
            queries with.
        embedding_batch_size: Texts per embedding batch.
        embedding_max_seq_length: Longest text, in tokens.
        embedding_devices: Devices to embed on at once, ``["all"]`` for every
            visible CUDA device, or empty for one chosen automatically.
        reuse_embeddings: Reuse the live version's embeddings when it was
            embedded with the same model.
        carry_forward: Files, by path inside a version, that the build does
            not make and the backend reads from the version directory, such
            as a tree ranker model and its metadata. Each is copied from the
            live version into the new one.
        require_embedding_view: Refuse a version for which no additional
            embedding view was built.
        max_shrink_fraction: Largest share of the live version's
            declarations, and of its descriptions, that a new version may
            lack.
        max_live_age_days: Age, in days, above which a live version that
            nothing newer replaces is reported. None reports none.
        min_free_gigabytes: Room that must stay free on the index root's
            file system beside a new version.
        max_attempts: How many runs may try to publish one version before
            it is marked as failed.
        switch_command: Command that makes the backend load ``current``.
        switch_timeout_seconds: How long the switch command may take.
        health_url: URL that answers 200 while the backend serves.
        health_version_field: Field of the health URL's JSON answer that
            names the version the backend serves. None accepts any answer
            with status 200, which cannot tell the new process from the old.
        health_timeout_seconds: How long the backend may take to answer.
        health_confirmations: Answers in a row that must name the version
            before the backend counts as serving it.
        notify_command: Command run after a failed run or a new version.
    """

    index_root: Path
    incoming_directory: Path | None = None
    keep_versions: int = 3
    embedding_model: str | None = None
    embedding_batch_size: int = 250
    embedding_max_seq_length: int = 512
    embedding_devices: list[str] = field(default_factory=list)
    reuse_embeddings: bool = True
    carry_forward: list[str] = field(default_factory=list)
    require_embedding_view: bool = False
    max_shrink_fraction: float = 0.1
    max_live_age_days: int | None = 7
    min_free_gigabytes: float = 5.0
    max_attempts: int = 3
    switch_command: list[str] | None = None
    switch_timeout_seconds: int = 900
    health_url: str | None = None
    health_version_field: str | None = "index_version"
    health_timeout_seconds: int = 900
    health_confirmations: int = 20
    notify_command: list[str] | None = None

    @property
    def incoming(self) -> Path:
        """The incoming directory."""
        return self.incoming_directory or self.index_root / "incoming"

    @property
    def can_verify(self) -> bool:
        """Whether the backend can say which version it serves."""
        return bool(self.health_url and self.health_version_field)

    @property
    def resolved_embedding_model(self) -> str:
        """The embedding model to use.

        Returns:
            The model the settings or the environment name, or else the one
            the search engine embeds queries with by default.
        """
        model = self.embedding_model or os.environ.get(EMBEDDING_MODEL_VARIABLE)
        if model:
            return model
        from lean_explore.search.engine import SearchEngine

        parameters = inspect.signature(SearchEngine.__init__).parameters
        return str(parameters["embedding_model_name"].default)


_NESTED = {"informalize": InformalizeOptions, "transfer": TransferOptions}

_RANGES: dict[str, tuple[float, float | None]] = {
    "group_size": (1, 64),
    "max_concurrent": (1, 256),
    "max_generated": (0, None),
    "window_days": (1, 366),
    "max_generated_in_window": (0, None),
    "max_attempts": (1, 100),
    "max_undescribed_fraction": (0, 1),
    "prune_max_fraction": (0, 1),
    "prune_after_days": (0, 3650),
    "max_shrink_fraction": (0, 1),
    "keep_builds": (1, 1000),
    "keep_versions": (1, 1000),
    "embedding_batch_size": (1, 100000),
    "embedding_max_seq_length": (8, 100000),
    "health_timeout_seconds": (1, 86400),
    "health_confirmations": (1, 1000),
    "switch_timeout_seconds": (1, 86400),
    "max_live_age_days": (1, 3650),
    "min_free_gigabytes": (0, None),
}
"""Smallest and largest value of each numeric setting; None is unbounded."""

_PROVIDERS = ("openrouter", "codex", "codex-server", "claude")


def _convert(annotation: Any, value: Any) -> Any:
    """Return a JSON value as the type a setting is annotated with.

    Raises:
        TypeError: If the value is not of that type; the message names the
            type that was expected.
    """
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        if value is None:
            return None
        (annotation,) = [
            kind for kind in get_args(annotation) if kind is not type(None)
        ]
        return _convert(annotation, value)
    if origin is list:
        if not isinstance(value, list):
            raise TypeError("a list")
        (item,) = get_args(annotation)
        return [_convert(item, entry) for entry in value]
    if annotation is Path:
        if not isinstance(value, str) or not value:
            raise TypeError("a path")
        return Path(value)
    if annotation is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if type(value) is not annotation:
        names = {int: "an integer", float: "a number", bool: "true or false"}
        raise TypeError(names.get(annotation, "a string"))
    return value


def _in_range(key: str, value: Any) -> str | None:
    """Say why a numeric setting is out of its range, or None if it is not."""
    if key not in _RANGES or value is None:
        return None
    low, high = _RANGES[key]
    if value < low or (high is not None and value > high):
        return f"must be at least {low:g}" + (
            "" if high is None else f" and at most {high:g}"
        )
    return None


def _build(
    kind: type[SettingsT], values: Any, source: str, problems: list[str]
) -> SettingsT | None:
    """Build a settings dataclass from a JSON object, collecting what is wrong."""
    if not isinstance(values, dict):
        problems.append(f"{source}: expected a JSON object")
        return None
    hints = get_type_hints(kind)
    known = {item.name: item for item in fields(kind)}  # type: ignore[arg-type]
    for key in sorted(set(values) - set(known)):
        problems.append(f"{source}: unknown setting {key}")
    converted: dict[str, Any] = {}
    for key in known.keys() & values.keys():
        if key in _NESTED:
            converted[key] = _build(
                _NESTED[key], values[key], f"{source}.{key}", problems
            )
            continue
        try:
            converted[key] = _convert(hints[key], values[key])
        except (TypeError, ValueError) as error:
            problems.append(f"{source}: {key} must be {error}")
            continue
        reason = _in_range(key, converted[key])
        if reason:
            problems.append(f"{source}: {key} {reason}")
    required = [
        name
        for name, item in known.items()
        if name not in values and _is_required(item)
    ]
    problems.extend(f"{source}: {name} is required" for name in required)
    if problems:
        return None
    return kind(**converted)


def _is_required(item: Field[Any]) -> bool:
    """Tell whether a dataclass field has no default."""
    return item.default is MISSING and item.default_factory is MISSING


def _command_problems(name: str, command: list[str] | None) -> list[str]:
    """A command is an argument list with a program in it."""
    if command is not None and not (command and command[0]):
        return [f"{name} must name a program, or be left out"]
    return []


def _build_problems(settings: BuildSettings) -> list[str]:
    """What is wrong with build settings that are each of the right type."""
    problems = _command_problems("notify_command", settings.notify_command)
    transfer, informalize = settings.transfer, settings.informalize
    if transfer.enabled and not transfer.destination.strip():
        problems.append("transfer.destination is required when transfer is enabled")
    if transfer.destination.startswith("-") or not transfer.ssh_command.strip():
        problems.append("transfer.destination or transfer.ssh_command is malformed")
    if informalize.provider not in _PROVIDERS:
        problems.append(f"informalize.provider must be one of {', '.join(_PROVIDERS)}")
    if not all(settings.registry_allowed_hosts):
        problems.append("registry_allowed_hosts must not hold an empty name")
    return problems


def _publish_problems(settings: PublishSettings) -> list[str]:
    """What is wrong with publish settings that are each of the right type."""
    problems = _command_problems("notify_command", settings.notify_command)
    problems += _command_problems("switch_command", settings.switch_command)
    url = settings.health_url
    if url is not None and not url.startswith(("http://", "https://")):
        problems.append("health_url must start with http:// or https://")
    if settings.health_version_field == "":
        problems.append("health_version_field must be a name, or null")
    for relative in settings.carry_forward:
        parts = relative.split("/")
        if not relative or relative.startswith("/") or ".." in parts or "" in parts:
            problems.append(f"carry_forward: {relative!r} is not a path in a version")
    incoming = settings.incoming.resolve()
    if incoming == settings.index_root.resolve():
        problems.append("incoming_directory must not be the index root")
    return problems


def _load(kind: type[SettingsT], path: Path) -> SettingsT:
    """Read and check one settings file.

    Raises:
        SettingsError: With every problem found, one per line.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SettingsError(f"{path}: not JSON: {error}") from error
    problems: list[str] = []
    settings = _build(kind, document, str(path), problems)
    if settings is not None:
        check = _build_problems if kind is BuildSettings else _publish_problems
        problems = [f"{path}: {problem}" for problem in check(settings)]  # type: ignore[arg-type]
    if problems:
        raise SettingsError("\n".join(problems))
    return settings  # type: ignore[return-value]


def load_build_settings(path: Path) -> BuildSettings:
    """Read the build run's settings file.

    Raises:
        SettingsError: If a setting is unknown, missing, of the wrong type
            or out of range; the message lists every problem.
    """
    return _load(BuildSettings, path)


def load_publish_settings(path: Path) -> PublishSettings:
    """Read the publish run's settings file.

    Raises:
        SettingsError: If a setting is unknown, missing, of the wrong type
            or out of range; the message lists every problem.
    """
    return _load(PublishSettings, path)
