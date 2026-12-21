"""Read the packages to extract from registry files.

A registry file is a JSON document, ``{"version": 1, "packages": [...]}``,
that ``registry/packages.schema.json`` describes. Each package has a ``name``,
a git ``repo``, a ``ref`` and an SPDX ``licence``; the optional fields say
which files are indexed and what the package depends on
(:mod:`lean_explore.extract.packages.registry_entry` checks them).

Several files can be read together. The first is the curated one: somebody
chose its packages, and a mistake in it stops the run with every problem
listed. A later file is taken to be written by a discovery tool from
repositories nobody has read. An entry of such a file that is malformed is
skipped and counted, and so is one whose name, repository or module prefix
belongs to a curated package or to the built-in list; the packages it does
contribute are marked as not curated, which the rest of the pipeline reads
(see ``PackageConfig.curated``).

A registry package is always extracted from its sources by the build-free
parser. Nothing of it is built or run, whatever the entry says.
"""

import json
import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from lean_explore.extract.packages.config import (
    ExtractionMethod,
    PackageConfig,
    VersionStrategy,
)
from lean_explore.extract.packages.registry import (
    BUILT_IN_PACKAGES,
    PACKAGE_REGISTRY,
    REGISTRY_FILES,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.packages.registry_entry import (
    COMMIT_HASH,
    DEFAULT_BRANCH_REF,
    EVERY_LEAN_FILE,
    LATEST_TAG_REF,
    RegistryError,
    RegistryPackage,
    parse_package,
)

logger = logging.getLogger(__name__)

REGISTRY_FORMAT_VERSION = 1
"""Value of the document's ``version`` field that this module reads."""

DEFAULT_ALLOWED_HOSTS = ("github.com",)
"""Hosts a package of a file after the first may be fetched from."""


def _entries(document: object, source: str) -> list[object]:
    """Return the entries of a decoded registry document.

    Raises:
        RegistryError: If the document is not a registry of this version.
    """
    entries = document.get("packages") if isinstance(document, dict) else None
    if not isinstance(document, dict) or not isinstance(entries, list):
        raise RegistryError(f"{source}: expected an object with a 'packages' list")
    if document.get("version") != REGISTRY_FORMAT_VERSION:
        raise RegistryError(
            f"{source}: version must be {REGISTRY_FORMAT_VERSION}, "
            f"not {str(document.get('version'))[:80]!r}"
        )
    return entries


def parse_document(
    document: object,
    source: str = "registry",
    allow_file_urls: bool = False,
    allowed_hosts: Collection[str] | None = None,
    strict: bool = True,
) -> list[RegistryPackage]:
    """Validate a whole registry document.

    Args:
        document: The decoded JSON document.
        source: Name of the document, for error messages.
        allow_file_urls: Accept ``file://`` repositories; see
            ``parse_package``.
        allowed_hosts: The hosts repositories may be on; None for any.
        strict: Refuse the document when an entry is malformed. Otherwise
            such an entry is logged and left out.

    Returns:
        Its packages in document order.

    Raises:
        RegistryError: If the document is not a registry, or it is read
            strictly and an entry is malformed.
    """
    packages, problems = [], []
    for entry in _entries(document, source):
        try:
            packages.append(parse_package(entry, allow_file_urls, allowed_hosts))
        except RegistryError as error:
            problems.append(str(error))
    if problems and strict:
        raise RegistryError(f"{source}: " + " | ".join(problems))
    for problem in problems:
        logger.warning("%s: skipping a malformed entry: %s", source, problem)
    if problems:
        logger.warning("%s: %d malformed entries skipped", source, len(problems))
    return packages


def _overlap(prefix: str, others: Iterable[str]) -> bool:
    """Whether a module prefix is, holds or is held by one of the others."""
    return any(
        prefix == other
        or prefix.startswith(other + ".")
        or other.startswith(prefix + ".")
        for other in others
    )


def _reason_to_skip(
    package: RegistryPackage,
    names: Collection[str],
    repositories: Collection[str],
    curated_prefixes: Collection[str],
) -> str | None:
    """Say why a package cannot join the ones merged so far, if it cannot."""
    if package.name in names:
        return "its name is listed earlier or is a built-in package's"
    if package.repo.lower() in repositories:
        return "its repository is listed earlier"
    if not package.licence_usable:
        return f"licence {package.licence}"
    if not package.curated and any(
        _overlap(prefix, curated_prefixes) for prefix in package.module_prefixes
    ):
        return "it claims a module prefix of a curated package"
    return None


def merge_packages(
    groups: Iterable[Sequence[RegistryPackage]],
) -> list[RegistryPackage]:
    """Merge registries, keeping the first entry for each name and repository.

    Args:
        groups: The packages of each registry, highest priority first. The
            first group is the curated one.

    Returns:
        The merged packages, those of later groups marked as not curated.
        Left out are entries with an unusable licence, and entries of later
        groups that take the name of a built-in package or a module prefix
        of a curated one.
    """
    merged: list[RegistryPackage] = []
    names: set[str] = set()
    repositories: set[str] = set()
    curated_prefixes: set[str] = set()
    for index, packages in enumerate(groups):
        if index == 1:
            names.update(BUILT_IN_PACKAGES)
        for package in packages:
            if index > 0:
                package = _replace_curated(package)
            reason = _reason_to_skip(package, names, repositories, curated_prefixes)
            if reason:
                logger.warning("Skipping %s: %s", package.name, reason)
                continue
            names.add(package.name)
            repositories.add(package.repo.lower())
            if package.curated:
                curated_prefixes.update(package.module_prefixes)
            merged.append(package)
    _warn_of_unknown_dependencies(merged)
    return merged


def _warn_of_unknown_dependencies(packages: Sequence[RegistryPackage]) -> None:
    """Log each dependency that no registry file lists, as a misspelt one."""
    names = {package.name for package in packages}
    for package in packages:
        unknown = [name for name in package.depends_on if name not in names]
        if unknown:
            logger.warning(
                "%s: depends_on names %s, which no registry file lists",
                package.name,
                ", ".join(unknown),
            )


def _replace_curated(package: RegistryPackage) -> RegistryPackage:
    """Return a package marked as one that nobody curated."""
    return replace(package, curated=False)


def _read_document(path: Path) -> object:
    """Read a registry file as JSON.

    Raises:
        RegistryError: If the file cannot be read or is not JSON.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        # Not only malformed JSON: a number too long to convert is a plain
        # ``ValueError``, and lists nested too deeply end the recursion.
        raise RegistryError(f"{path}: cannot be read as JSON: {error}") from error


def load_registry(
    paths: Sequence[Path],
    allow_file_urls: bool = False,
    allowed_hosts: Collection[str] | None = DEFAULT_ALLOWED_HOSTS,
) -> list[RegistryPackage]:
    """Read and merge registry files.

    The first file is read strictly. A later file that is missing or is not
    a registry is logged and left out, and so is each of its entries that
    is malformed. Such a file is noted in ``UNREAD_REGISTRY_FILES``, because
    the merged list then says nothing about the packages left out.

    Args:
        paths: Registry files, highest priority first.
        allow_file_urls: Accept ``file://`` repositories; see
            ``parse_package``.
        allowed_hosts: The hosts a repository of a file after the first may
            be on; None for any. The first file may name any host.

    Returns:
        The merged packages.

    Raises:
        FileNotFoundError: If the first file is missing.
        RegistryError: If the first file is malformed.
    """
    UNREAD_REGISTRY_FILES.clear()
    groups = []
    for index, path in enumerate(paths):
        if index == 0:
            if not path.exists():
                raise FileNotFoundError(f"Registry file {path} does not exist")
            document = _read_document(path)
            groups.append(parse_document(document, str(path), allow_file_urls))
            continue
        try:
            if not path.exists():
                raise RegistryError(f"{path} does not exist")
            document = _read_document(path)
            found = parse_document(
                document, str(path), allow_file_urls, allowed_hosts, strict=False
            )
        except (RegistryError, RecursionError) as error:
            logger.error("Leaving out a registry file: %s", error)
            UNREAD_REGISTRY_FILES.append(str(path))
            continue
        if len(found) < len(_entries(document, str(path))):
            UNREAD_REGISTRY_FILES.append(str(path))
        groups.append(found)
    return merge_packages(groups)


def to_package_config(package: RegistryPackage) -> PackageConfig:
    """Describe a registry package the way the extraction pipeline expects.

    A package that names neither module prefixes nor path globs indexes every
    Lean file of the repository.

    Args:
        package: The registry package.

    Returns:
        A package configuration that is extracted from sources, never built.
    """
    include = list(package.include)
    if not include and not package.module_prefixes:
        include = [EVERY_LEAN_FILE]
    tagged = package.ref == LATEST_TAG_REF
    floating = tagged or package.ref == DEFAULT_BRANCH_REF
    # A commit hash is one commit however its letters are cased.
    pinned = package.ref.lower() if COMMIT_HASH.fullmatch(package.ref) else package.ref
    return PackageConfig(
        name=package.name,
        git_url=package.repo,
        module_prefixes=list(package.module_prefixes),
        version_strategy=VersionStrategy.TAGGED if tagged else VersionStrategy.LATEST,
        depends_on=list(package.depends_on),
        extraction=ExtractionMethod.SOURCE,
        source_subdirectory=package.module_root,
        include=include,
        git_ref=None if floating else pinned,
        max_declarations=package.max_declarations,
        curated=package.curated,
    )


def install_registry(packages: Sequence[RegistryPackage]) -> None:
    """Make the extraction pipeline extract exactly these packages.

    The pipeline reads ``PACKAGE_REGISTRY`` wherever it needs a package, so
    the dictionary is replaced in place, for the rest of the process.

    Args:
        packages: The packages to extract.

    Raises:
        RegistryError: If there are none; an empty registry would have an
            update delete nothing and report nothing.
    """
    if not packages:
        raise RegistryError("The registry files list no package that can be indexed")
    PACKAGE_REGISTRY.clear()
    PACKAGE_REGISTRY.update(
        {package.name: to_package_config(package) for package in packages}
    )
    logger.info("Extracting the %d packages of the registry files", len(packages))


def install_registry_files(
    paths: Sequence[Path],
    allow_file_urls: bool = False,
    allowed_hosts: Collection[str] | None = DEFAULT_ALLOWED_HOSTS,
) -> list[RegistryPackage]:
    """Read registry files and make the pipeline extract their packages.

    Args:
        paths: Registry files, highest priority first. With none, the
            built-in list takes the place of files installed earlier.
        allow_file_urls: Accept ``file://`` repositories; see
            ``parse_package``.
        allowed_hosts: The hosts a repository of a file after the first may
            be on; None for any.

    Returns:
        The packages installed; empty when no file was given.

    Raises:
        FileNotFoundError: If the first file is missing.
        RegistryError: If the first file is malformed or no package can be
            indexed.
    """
    if not paths:
        if REGISTRY_FILES:
            REGISTRY_FILES.clear()
            UNREAD_REGISTRY_FILES.clear()
            PACKAGE_REGISTRY.clear()
            PACKAGE_REGISTRY.update(BUILT_IN_PACKAGES)
        return []
    packages = load_registry(paths, allow_file_urls, allowed_hosts)
    install_registry(packages)
    REGISTRY_FILES[:] = map(str, paths)
    return packages
