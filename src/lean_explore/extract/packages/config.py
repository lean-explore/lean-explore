"""Package configuration for Lean extraction.

This module defines the configuration dataclass and the version strategy and
extraction method enums for Lean packages to extract.
"""

from dataclasses import dataclass, field
from enum import Enum

from lean_explore.extract.packages.globs import matches_any


class VersionStrategy(Enum):
    """Strategy for selecting which version of a package to extract."""

    LATEST = "latest"
    """Use HEAD/main branch - for packages with CI that ensures main compiles."""

    TAGGED = "tagged"
    """Use the latest git tag - safer for downstream packages."""


class ExtractionMethod(Enum):
    """How a package's declarations are extracted."""

    DOCGEN = "docgen"
    """Build the package and read doc-gen4 output."""

    SOURCE = "source"
    """Parse the package's Lean sources without building them."""


@dataclass
class PackageConfig:
    """Configuration for a Lean package extraction."""

    name: str
    """Package name (e.g., 'mathlib', 'physlean')."""

    git_url: str
    """GitHub repository URL."""

    module_prefixes: list[str]
    """Module name prefixes that belong to this package (e.g., ['Mathlib'])."""

    version_strategy: VersionStrategy = VersionStrategy.TAGGED
    """Strategy for selecting the version to extract."""

    depends_on: list[str] = field(default_factory=list)
    """List of package names this package depends on (for extraction ordering)."""

    extraction: ExtractionMethod = ExtractionMethod.DOCGEN
    """Whether to read doc-gen4 output or parse the unbuilt sources."""

    source_subdirectory: str = ""
    """Directory of the repository that holds its modules, for source extraction.

    Empty when the modules are at the repository root. Lean itself keeps
    ``Init``, ``Std`` and ``Lean`` under ``src``.
    """

    include: list[str] = field(default_factory=list)
    """Path globs, relative to the repository root, of the files to index.

    Empty means no path filter. When set, a file must match one of them, and
    its module one of the module prefixes if any are given, and Lake's
    ``lakefile.lean`` is never a module of the package.
    """

    git_ref: str | None = None
    """Branch, tag or full commit hash to extract.

    None leaves the choice to the version strategy. Read for a package that
    is extracted from its sources; a doc-gen4 workspace builds the revision
    that its lakefile requires.
    """

    max_declarations: int | None = None
    """Most declarations to take from the package; None for no cap of its own.

    A package that a discovery tool found and that has no cap is held to the
    default of ``lean_explore.extract.source.parse_worker.PARSE_SETTINGS``.
    """

    curated: bool = True
    """Whether somebody chose the package, as for the built-in list and the
    first registry file. A package that a discovery tool found is not: it is
    fetched under tighter rules, and what goes wrong with it is held against
    it alone instead of stopping the run.
    """

    def has_module_prefix(self, module_name: str) -> bool:
        """Check a module against the package's module prefixes.

        A prefix matches exactly or followed by ".", so "Lean" does not match
        "LeanSearchClient".

        Args:
            module_name: Fully qualified module name (e.g., 'Mathlib.Data.List').

        Returns:
            True if the module is one of this package's prefixes or below one.
        """
        return any(
            module_name == prefix or module_name.startswith(prefix + ".")
            for prefix in self.module_prefixes
        )

    def should_include_file(self, module_name: str, path: str) -> bool:
        """Check if a source file belongs to this package.

        Without path globs that is decided by the module prefixes. With
        them, the file's path must match a glob, and its module a prefix
        too if the package has any. Lake's ``lakefile.lean``, at the root
        or in a directory, is then never a module of the package.

        Args:
            module_name: Module name of the file (e.g., 'Mathlib.Data.List').
            path: The file's path below the directory that module names are
                counted from, with ``/`` separators.

        Returns:
            True if the package indexes the file.
        """
        if not self.include:
            return self.has_module_prefix(module_name)
        directory = self.source_subdirectory.strip("/")
        repository_path = f"{directory}/{path}" if directory else path
        if repository_path.rsplit("/", 1)[-1] == "lakefile.lean":
            return False
        if not matches_any(repository_path, self.include):
            return False
        return not self.module_prefixes or self.has_module_prefix(module_name)

    def should_include_module(self, module_name: str) -> bool:
        """Check if a module belongs to this package.

        The module's file is taken to be where its name says, which holds
        unless a directory on the way has a dot in its name; a caller that
        has the file uses ``should_include_file``.

        Args:
            module_name: Fully qualified module name (e.g., 'Mathlib.Data.List').

        Returns:
            True if the package indexes the module.
        """
        path = module_name.replace(".", "/") + ".lean"
        return self.should_include_file(module_name, path)
