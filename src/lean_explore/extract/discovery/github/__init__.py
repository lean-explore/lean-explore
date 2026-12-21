"""Find Lean repositories on GitHub and read their Lake files and READMEs."""

from lean_explore.extract.discovery.github.client import (
    EXECUTABLE_ENVIRONMENT_VARIABLE,
    NO_RESPONSE,
    GithubClient,
    GithubError,
    GithubResponse,
    parse_included_output,
)
from lean_explore.extract.discovery.github.listing import (
    PAGE_SIZE,
    ListingError,
    ListingRun,
    SearchPager,
    list_repositories,
    normalise_repository,
    open_listing,
)
from lean_explore.extract.discovery.github.probe import (
    BATCH_SIZE,
    PROBE_QUERY,
    probe_repositories,
)
from lean_explore.extract.discovery.github.project_files import (
    MAX_LAKEFILE_CHARACTERS,
    MAX_MANIFEST_CHARACTERS,
    MAX_README_CHARACTERS,
    README_STORED_CHARACTERS,
    clean_readme,
    mathlib_from_lakefile,
    mathlib_from_manifest,
    normalise_probe,
)
from lean_explore.extract.discovery.github.search_planner import (
    MAX_SIZE_KILOBYTES,
    SEARCH_RESULT_CAP,
    SearchPartition,
    build_query,
    format_timestamp,
    plan_partitions,
)

__all__ = [
    "BATCH_SIZE",
    "EXECUTABLE_ENVIRONMENT_VARIABLE",
    "GithubClient",
    "GithubError",
    "GithubResponse",
    "ListingError",
    "ListingRun",
    "MAX_LAKEFILE_CHARACTERS",
    "MAX_MANIFEST_CHARACTERS",
    "MAX_README_CHARACTERS",
    "MAX_SIZE_KILOBYTES",
    "NO_RESPONSE",
    "PAGE_SIZE",
    "PROBE_QUERY",
    "README_STORED_CHARACTERS",
    "SEARCH_RESULT_CAP",
    "SearchPager",
    "SearchPartition",
    "build_query",
    "clean_readme",
    "format_timestamp",
    "list_repositories",
    "mathlib_from_lakefile",
    "mathlib_from_manifest",
    "normalise_probe",
    "normalise_repository",
    "open_listing",
    "parse_included_output",
    "plan_partitions",
    "probe_repositories",
]
