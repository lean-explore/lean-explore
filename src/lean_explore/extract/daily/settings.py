"""Read the settings of the scheduled build and publish runs from JSON files.

Each server has one settings file. The build server's names the work
directory, the registry files, the informalization limits and where to send
built versions; the serving server's names the index root, the embedding
model and how to make the backend load a new version. Model names can be left
out of the files and given in the environment instead.
"""

import inspect
import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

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
            fails before sending anything. A quiet day sends a few thousand,
            an edit to a definition that many statements quote tens of
            thousands, and a new prompt version the whole index. None sets
            no limit.
    """

    enabled: bool = True
    provider: str = "openrouter"
    model: str | None = None
    reasoning_effort: str | None = None
    group_size: int = 8
    max_concurrent: int = 10
    max_generated: int | None = 100000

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
            ``index@serving-host:`` for a key restricted with ``rrsync``.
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
        registries: Registry files, highest priority first; a missing file
            after the first is skipped. Empty builds the built-in packages.
        allow_file_urls: Let registry entries name ``file://`` repositories
            of the build server.
        keep_builds: Built versions kept on the build server.
        informalize: Informalization options.
        transfer: Transfer options.
        notify_command: Command run after a failed run or a new version.
    """

    work_directory: Path
    registries: list[Path] = field(default_factory=list)
    allow_file_urls: bool = False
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
        incoming_directory: Where the build server sends versions; defaults
            to ``<index_root>/incoming``.
        keep_versions: Published versions kept for rollback.
        embedding_model: Sentence-transformer model; None reads
            ``LEAN_EXPLORE_EMBEDDING_MODEL`` and then takes the search
            engine's default. It must be the model the backend embeds
            queries with.
        embedding_batch_size: Texts per embedding batch.
        embedding_max_seq_length: Longest text, in tokens.
        embedding_devices: Devices to embed on at once, ``["all"]`` for every
            visible CUDA device, or empty for one chosen automatically.
        reuse_embeddings: Reuse the live version's embeddings. Set it to
            false for the first run after changing the embedding model.
        switch_command: Command that makes the backend load ``current``.
        health_url: URL that must answer 200 after a switch.
        health_timeout_seconds: How long the backend may take to answer.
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
    switch_command: list[str] | None = None
    health_url: str | None = None
    health_timeout_seconds: int = 900
    notify_command: list[str] | None = None

    @property
    def incoming(self) -> Path:
        """The incoming directory."""
        return self.incoming_directory or self.index_root / "incoming"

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
_PATHS = {"work_directory", "index_root", "incoming_directory"}


def _build(kind: type[SettingsT], values: Any, source: str) -> SettingsT:
    """Build a settings dataclass from a JSON object, refusing unknown keys."""
    if not isinstance(values, dict):
        raise SettingsError(f"{source}: expected a JSON object")
    known = {item.name for item in fields(kind)}  # type: ignore[arg-type]
    unknown = sorted(set(values) - known)
    if unknown:
        raise SettingsError(f"{source}: unknown settings {', '.join(unknown)}")
    converted: dict[str, Any] = {}
    for key, value in values.items():
        if key in _NESTED:
            value = _build(_NESTED[key], value, f"{source}.{key}")
        elif key in _PATHS and value is not None:
            value = Path(value)
        elif key == "registries":
            value = [Path(item) for item in value]
        converted[key] = value
    try:
        return kind(**converted)
    except TypeError as error:
        raise SettingsError(f"{source}: {error}") from error


def load_build_settings(path: Path) -> BuildSettings:
    """Read the build run's settings file.

    Raises:
        SettingsError: If a setting is unknown or a required one is missing.
    """
    return _build(
        BuildSettings, json.loads(path.read_text(encoding="utf-8")), str(path)
    )


def load_publish_settings(path: Path) -> PublishSettings:
    """Read the publish run's settings file.

    Raises:
        SettingsError: If a setting is unknown or a required one is missing.
    """
    return _build(
        PublishSettings, json.loads(path.read_text(encoding="utf-8")), str(path)
    )
