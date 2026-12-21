"""Apply the cost limits and write the registry and the summary of a run."""

from lean_explore.extract.discovery.report.limits import (
    Selection,
    carry_over,
    degradation,
    select,
    selected_verdict,
)
from lean_explore.extract.discovery.report.registry import (
    EVERY_LEAN_FILE,
    MAX_INCLUDE_GLOBS,
    REGISTRY_FORMAT_VERSION,
    read_registry,
    registry_document,
    registry_entry,
    source_globs,
    summary_table,
    write_registry,
)
from lean_explore.extract.discovery.report.writer import SUMMARY_ROWS, write_report

__all__ = [
    "EVERY_LEAN_FILE",
    "MAX_INCLUDE_GLOBS",
    "REGISTRY_FORMAT_VERSION",
    "SUMMARY_ROWS",
    "Selection",
    "carry_over",
    "degradation",
    "read_registry",
    "registry_document",
    "registry_entry",
    "select",
    "selected_verdict",
    "source_globs",
    "summary_table",
    "write_registry",
    "write_report",
]
