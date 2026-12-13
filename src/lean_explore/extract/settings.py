"""Settings of the extraction pipeline's steps."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineSteps:
    """Which enrichment steps of the pipeline to run.

    Attributes:
        parse_docs: Parse doc-gen4 output into the database.
        informalize: Generate informal natural language descriptions.
        embeddings: Generate vector embeddings.
        index: Build FAISS and BM25 search indices.
        update: Bring the latest extraction's declarations up to date in
            place, instead of parsing into a new extraction.
    """

    parse_docs: bool
    informalize: bool
    embeddings: bool
    index: bool
    update: bool = False

    def __post_init__(self) -> None:
        """Reject parsing into a new extraction together with an update.

        Raises:
            ValueError: If both ``parse_docs`` and ``update`` are set. Rows
                written by parsing would get ids outside the update's
                bookkeeping.
        """
        if self.parse_docs and self.update:
            raise ValueError(
                "parse-docs and update cannot be combined: an update takes "
                "the place of parsing"
            )

    def enabled_names(self) -> list[str]:
        """Return the CLI names of the enabled steps, in execution order."""
        flags = {
            "parse-docs": self.parse_docs,
            "update": self.update,
            "informalize": self.informalize,
            "embeddings": self.embeddings,
            "index": self.index,
        }
        return [name for name, enabled in flags.items() if enabled]


@dataclass(frozen=True)
class InformalizeSettings:
    """Settings for the informalization step.

    Attributes:
        model: Model used to generate informalizations, or None for the
            provider's default.
        batch_size: Number of results committed per database batch.
        max_concurrent: Maximum concurrent requests.
        limit: Maximum number of declarations to process, or None for all.
        provider: Model provider: ``openrouter``, ``codex`` or ``claude``.
        reasoning_effort: Reasoning effort to request, or None for the
            provider's default.
        group_size: Largest number of declarations asked for in one request.
        packages: Registry names of the packages to describe, in the order
            to describe them in; empty for every declaration.
    """

    model: str | None
    batch_size: int
    max_concurrent: int
    limit: int | None
    provider: str = "openrouter"
    reasoning_effort: str | None = None
    group_size: int = 8
    packages: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmbeddingSettings:
    """Settings for the embeddings step.

    Attributes:
        model_name: Sentence transformer model name.
        batch_size: Batch size for embedding generation.
        limit: Maximum number of declarations to process, or None for all.
        max_seq_length: Maximum token sequence length.
        server_url: Running backend to delegate embedding generation to, if any.
        devices: Devices to load the model on and share the work between,
            ``("all",)`` for every visible CUDA device, or empty for one
            automatically selected device.
    """

    model_name: str
    batch_size: int
    limit: int | None
    max_seq_length: int
    server_url: str | None
    devices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject devices together with a server, which embeds on its own.

        Raises:
            ValueError: If both ``devices`` and ``server_url`` are set.
        """
        if self.devices and self.server_url:
            raise ValueError(
                "Embedding devices cannot be chosen when a server does the embedding."
            )
