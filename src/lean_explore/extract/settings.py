"""Settings of the extraction pipeline's steps."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PipelineSteps:
    """Which enrichment steps of the pipeline to run.

    Attributes:
        parse_docs: Parse doc-gen4 output into the database.
        informalize: Generate informal natural language descriptions.
        embeddings: Generate vector embeddings.
        index: Build FAISS and BM25 search indices.
    """

    parse_docs: bool
    informalize: bool
    embeddings: bool
    index: bool

    def enabled_names(self) -> list[str]:
        """Return the CLI names of the enabled steps, in execution order."""
        flags = {
            "parse-docs": self.parse_docs,
            "informalize": self.informalize,
            "embeddings": self.embeddings,
            "index": self.index,
        }
        return [name for name, enabled in flags.items() if enabled]


NAME_CONFIDENCES = ("exact", "approximate", "low")
"""How far a name the source parser reports can be trusted, most trusted first:
``exact`` when the source settles it, ``approximate`` when a naming rule
guessed it, and ``low`` when that guess is often wrong."""


@dataclass(frozen=True)
class ParseSettings:
    """Settings for the step that reads declarations into the database.

    Attributes:
        derive_names: For packages read from source, name anonymous instances
            and add the default lemmas of ``simps`` attributes and the
            translations of anonymous instances, as ``lean-source
            --derive-names`` does.
        min_name_confidence: The least trusted names that are stored, one of
            ``NAME_CONFIDENCES``. The default keeps the names the source
            settles.
        statement_exports: For each package that has one, the file that
            ``lean/ExportStatements.lean`` wrote from a build of it. The
            exact statements in it replace the reconstructed ones wherever it
            covers the package's sources.
    """

    derive_names: bool = True
    min_name_confidence: str = "exact"
    statement_exports: Mapping[str, Path] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject an unknown confidence level."""
        if self.min_name_confidence not in NAME_CONFIDENCES:
            raise ValueError(
                f"min_name_confidence must be one of {', '.join(NAME_CONFIDENCES)}, "
                f"not {self.min_name_confidence!r}"
            )

    @property
    def include_approximate(self) -> bool:
        """Whether names that a naming rule guessed are stored."""
        return self.min_name_confidence != "exact"

    @property
    def include_low_confidence(self) -> bool:
        """Whether guesses that are often wrong are stored."""
        return self.min_name_confidence == "low"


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
    """

    model: str | None
    batch_size: int
    max_concurrent: int
    limit: int | None
    provider: str = "openrouter"
    reasoning_effort: str | None = None
    group_size: int = 8


@dataclass(frozen=True)
class EmbeddingSettings:
    """Settings for the embeddings step.

    Attributes:
        model_name: Sentence transformer model name.
        batch_size: Batch size for embedding generation.
        limit: Maximum number of declarations to process, or None for all.
        max_seq_length: Maximum token sequence length.
        server_url: Running backend to delegate embedding generation to, if any.
    """

    model_name: str
    batch_size: int
    limit: int | None
    max_seq_length: int
    server_url: str | None
