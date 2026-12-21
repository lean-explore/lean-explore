"""Data models for lean_explore.

This package contains database models and type definitions for search results.
"""

from lean_explore.models.search_db import (
    Base,
    Declaration,
    DeclarationPackage,
    ExtractionState,
    InformalizationInput,
    StatementContext,
    add_column_if_missing,
    create_schema,
    create_table_if_missing,
)
from lean_explore.models.search_types import (
    SearchResponse,
    SearchResult,
    SearchResultSummary,
    SearchSummaryResponse,
    extract_bold_description,
)

__all__ = [
    "Base",
    "Declaration",
    "DeclarationPackage",
    "ExtractionState",
    "InformalizationInput",
    "SearchResult",
    "SearchResponse",
    "SearchResultSummary",
    "SearchSummaryResponse",
    "StatementContext",
    "add_column_if_missing",
    "create_schema",
    "create_table_if_missing",
    "extract_bold_description",
]
