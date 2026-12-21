"""Filter out the repositories that are not worth asking the model about."""

from lean_explore.extract.discovery.selection.filters import (
    REGISTERED_REPOSITORIES,
    days_since,
    licence_family,
    licence_rejection,
    metadata_rejection,
    probe_rejection,
    registered_copy,
    sources_rejection,
    toolchain_version,
)
from lean_explore.extract.discovery.selection.funnel import (
    Funnel,
    FunnelStep,
    declaration_volume,
    evaluate,
)

__all__ = [
    "Funnel",
    "FunnelStep",
    "REGISTERED_REPOSITORIES",
    "days_since",
    "declaration_volume",
    "evaluate",
    "licence_family",
    "licence_rejection",
    "metadata_rejection",
    "probe_rejection",
    "registered_copy",
    "sources_rejection",
    "toolchain_version",
]
