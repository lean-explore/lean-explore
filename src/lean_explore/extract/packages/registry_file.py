"""Read the packages to extract from registry files.

A registry file is a JSON document, ``{"version": 1, "packages": [...]}``,
that ``registry/packages.schema.json`` describes. Each package has a ``name``,
a git ``repo``, a ``ref`` and an SPDX ``licence``; the optional fields say
which files are indexed and what the package depends on. Fields this module
does not know are kept and ignored, so a tool that writes a registry can
record more.

Several files can be read together, such as a curated one and one that a
discovery tool writes. A package whose name or repository an earlier file
lists is skipped in a later one.

An entry can come from a tool that read it off a repository nobody has
looked at, so every field is checked before it reaches git or the file
system: the address is ``https://``, a ref cannot be read as an option, and
paths and globs stay inside the repository. A registry package is always
extracted from its sources by the build-free parser. Nothing of it is built
or run, whatever the entry says.
"""

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lean_explore.extract.packages.config import (
    ExtractionMethod,
    PackageConfig,
    VersionStrategy,
)
from lean_explore.extract.packages.globs import glob_pattern
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    repository_address,
)

logger = logging.getLogger(__name__)

REGISTRY_FORMAT_VERSION = 1
"""Value of the document's ``version`` field that this module reads."""

DEFAULT_BRANCH_REF = "HEAD"
"""Ref meaning the repository's default branch."""

LATEST_TAG_REF = "latest-tag"
"""Ref meaning the newest release tag."""

UNUSABLE_LICENCES = frozenset({"NOASSERTION", "NONE", "UNLICENSED"})
"""Licence values that do not grant the right to index a repository."""

EVERY_LEAN_FILE = "**/*.lean"
"""The glob of a package that names neither globs nor module prefixes."""

_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}")
_HTTPS_REPOSITORY = re.compile(r"https://[^\s\x00-\x1f]+")
_FILE_REPOSITORY = re.compile(r"file://[^\s\x00-\x1f]+")
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@+-]{0,199}")
_MODULE_PREFIX = re.compile(r"[^\s./\\]+(\.[^\s./\\]+)*")
_KNOWN_FIELDS = frozenset(
    {
        "name",
        "repo",
        "ref",
        "licence",
        "toolchain",
        "stars",
        "trusted",
        "include",
        "module_root",
        "module_prefixes",
        "depends_on",
    }
)


class RegistryError(ValueError):
    """A registry document is malformed; the message lists every problem."""


@dataclass(frozen=True)
class RegistryPackage:
    """One package of a registry file.

    Attributes:
        name: Registry name, lower case, unique across registry files.
        repo: Git URL, ``https://`` (or ``file://`` where that is allowed).
        ref: ``HEAD``, ``latest-tag``, a branch, a tag or a commit hash.
        licence: SPDX licence identifier or expression.
        toolchain: Lean toolchain the package declares, if known. Recorded
            only.
        stars: Repository stars when the entry was written, if known.
            Recorded only.
        trusted: Whether somebody has read the package's build scripts.
            Recorded only: extraction builds no package, trusted or not.
        include: Path globs of the files to index, relative to the repository.
        module_root: Directory, relative to the repository, that module names
            are counted from.
        module_prefixes: Module name prefixes that belong to the package.
        depends_on: Registry names of the packages it imports.
        extra: Fields this module does not read.
    """

    name: str
    repo: str
    ref: str
    licence: str
    toolchain: str | None = None
    stars: int | None = None
    trusted: bool = False
    include: tuple[str, ...] = ()
    module_root: str = ""
    module_prefixes: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def licence_usable(self) -> bool:
        """Whether the licence permits indexing at all."""
        return self.licence.upper() not in UNUSABLE_LICENCES


def _leaves_repository(value: str) -> bool:
    """Tell whether a path or glob could name something outside the repository."""
    return (
        value.startswith(("/", "-"))
        or ".." in value.split("/")
        or "\\" in value
        or any(ord(character) < 32 for character in value)
    )


def _glob_problem(glob: str) -> str | None:
    """Describe what is wrong with an include glob, if anything."""
    if not glob or _leaves_repository(glob):
        return f"include glob {glob!r} must stay inside the repository"
    try:
        glob_pattern(glob)
    except re.error as error:
        return f"include glob {glob!r} is malformed: {error}"
    return None


def _string_list(
    entry: Mapping[str, Any], key: str, problems: list[str]
) -> tuple[str, ...]:
    """Read an optional list of strings, recording a problem if malformed."""
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        problems.append(f"{key} must be a list of strings")
        return ()
    return tuple(value)


def _required_problems(entry: Mapping[str, Any], allow_file_urls: bool) -> list[str]:
    """Check the required fields of one entry."""
    problems = []
    for key, pattern, expected in (
        ("name", _NAME, "lower-case letters, digits, '.', '_' or '-'"),
        ("ref", _REF, "HEAD, latest-tag, a branch, a tag or a commit"),
    ):
        value = entry.get(key)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            problems.append(f"{key} must be {expected}, not {value!r}")
    repo = entry.get("repo")
    patterns = [_HTTPS_REPOSITORY, *([_FILE_REPOSITORY] if allow_file_urls else [])]
    if not isinstance(repo, str) or not any(p.fullmatch(repo) for p in patterns):
        problems.append(f"repo must be an https:// URL, not {repo!r}")
    licence = entry.get("licence")
    if not isinstance(licence, str) or not licence.strip():
        problems.append("licence must be a non-empty SPDX identifier")
    return problems


def _optional_problems(
    entry: Mapping[str, Any], lists: Mapping[str, Sequence[str]]
) -> list[str]:
    """Check the optional fields of one entry."""
    problems = []
    if not isinstance(entry.get("trusted", False), bool):
        problems.append("trusted must be true or false")
    stars = entry.get("stars")
    if stars is not None and (not isinstance(stars, int) or isinstance(stars, bool)):
        problems.append("stars must be an integer")
    toolchain = entry.get("toolchain")
    if toolchain is not None and not isinstance(toolchain, str):
        problems.append("toolchain must be a string")
    module_root = entry.get("module_root", "")
    if not isinstance(module_root, str) or _leaves_repository(module_root):
        problems.append("module_root must be a path inside the repository")
    problems.extend(filter(None, map(_glob_problem, lists["include"])))
    problems.extend(
        f"module prefix {prefix!r} must be a module name"
        for prefix in lists["module_prefixes"]
        if not _MODULE_PREFIX.fullmatch(prefix)
    )
    problems.extend(
        f"depends_on names {name!r}, which cannot be a registry name"
        for name in lists["depends_on"]
        if not _NAME.fullmatch(name)
    )
    return problems


def parse_package(entry: Any, allow_file_urls: bool = False) -> RegistryPackage:
    """Validate one registry entry.

    Args:
        entry: The decoded JSON object of the entry.
        allow_file_urls: Accept a ``file://`` repository, for a mirror on
            the machine that extracts. An entry from elsewhere must not
            choose which of that machine's directories is read.

    Returns:
        The package it describes.

    Raises:
        RegistryError: If a field is missing or malformed.
    """
    if not isinstance(entry, dict):
        raise RegistryError(f"a package must be an object, not {entry!r}")
    problems = _required_problems(entry, allow_file_urls)
    lists = {
        key: _string_list(entry, key, problems)
        for key in ("include", "module_prefixes", "depends_on")
    }
    problems.extend(_optional_problems(entry, lists))
    if problems:
        raise RegistryError(f"{entry.get('name', '?')}: " + "; ".join(problems))
    return RegistryPackage(
        name=entry["name"],
        repo=entry["repo"],
        ref=entry["ref"],
        licence=entry["licence"].strip(),
        toolchain=entry.get("toolchain"),
        stars=entry.get("stars"),
        trusted=entry.get("trusted", False),
        include=lists["include"],
        module_root=entry.get("module_root", "").strip("/"),
        module_prefixes=lists["module_prefixes"],
        depends_on=lists["depends_on"],
        extra={k: v for k, v in entry.items() if k not in _KNOWN_FIELDS},
    )


def parse_document(
    document: Any, source: str = "registry", allow_file_urls: bool = False
) -> list[RegistryPackage]:
    """Validate a whole registry document.

    Args:
        document: The decoded JSON document.
        source: Name of the document, for error messages.
        allow_file_urls: Accept ``file://`` repositories; see
            ``parse_package``.

    Returns:
        Its packages in document order.

    Raises:
        RegistryError: If the document or any entry is malformed.
    """
    if not isinstance(document, dict) or not isinstance(document.get("packages"), list):
        raise RegistryError(f"{source}: expected an object with a 'packages' list")
    if document.get("version") != REGISTRY_FORMAT_VERSION:
        raise RegistryError(
            f"{source}: version must be {REGISTRY_FORMAT_VERSION}, "
            f"not {document.get('version')!r}"
        )
    packages, problems = [], []
    for entry in document["packages"]:
        try:
            packages.append(parse_package(entry, allow_file_urls))
        except RegistryError as error:
            problems.append(str(error))
    if problems:
        raise RegistryError(f"{source}: " + " | ".join(problems))
    return packages


def merge_packages(
    groups: Iterable[Sequence[RegistryPackage]],
) -> list[RegistryPackage]:
    """Merge registries, keeping the first entry for each name and repository.

    Args:
        groups: The packages of each registry, highest priority first.

    Returns:
        The merged packages. Entries with an unusable licence are left out.
    """
    merged: list[RegistryPackage] = []
    names: set[str] = set()
    repositories: set[str] = set()
    for packages in groups:
        for package in packages:
            # Two spellings of one repository are one repository.
            key = repository_address(package.repo.lower())
            if package.name in names or key in repositories:
                logger.warning(
                    "Skipping %s: name or repository listed earlier", package.name
                )
                continue
            if not package.licence_usable:
                logger.warning("Skipping %s: licence %s", package.name, package.licence)
                continue
            names.add(package.name)
            repositories.add(key)
            merged.append(package)
    return merged


def load_registry(
    paths: Sequence[Path], allow_file_urls: bool = False
) -> list[RegistryPackage]:
    """Read and merge registry files.

    Args:
        paths: Registry files, highest priority first. A missing file other
            than the first is skipped, so that the output of a discovery
            tool is optional.
        allow_file_urls: Accept ``file://`` repositories; see
            ``parse_package``.

    Returns:
        The merged packages.

    Raises:
        FileNotFoundError: If the first file is missing.
        RegistryError: If a file is malformed.
    """
    groups = []
    for index, path in enumerate(paths):
        if not path.exists() and index > 0:
            logger.warning("Registry file %s does not exist; skipping it", path)
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise RegistryError(f"{path}: not JSON: {error}") from error
        groups.append(parse_document(document, str(path), allow_file_urls))
    return merge_packages(groups)


def registry_digest(packages: Sequence[RegistryPackage]) -> str:
    """Return a digest of everything in the registry that changes an extraction."""
    fields = [
        [
            package.name,
            package.repo,
            package.ref,
            package.module_root,
            package.include,
            package.module_prefixes,
            package.depends_on,
        ]
        for package in packages
    ]
    return hashlib.sha256(json.dumps(fields).encode("utf-8")).hexdigest()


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
    return PackageConfig(
        name=package.name,
        git_url=package.repo,
        module_prefixes=list(package.module_prefixes),
        version_strategy=VersionStrategy.TAGGED if tagged else VersionStrategy.LATEST,
        depends_on=list(package.depends_on),
        extraction=ExtractionMethod.SOURCE,
        source_subdirectory=package.module_root,
        include=include,
        git_ref=None if floating else package.ref,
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
    paths: Sequence[Path], allow_file_urls: bool = False
) -> list[RegistryPackage]:
    """Read registry files and make the pipeline extract their packages.

    Args:
        paths: Registry files, highest priority first. With none, the
            built-in package list stays in place.
        allow_file_urls: Accept ``file://`` repositories; see
            ``parse_package``.

    Returns:
        The packages installed; empty when no file was given.

    Raises:
        FileNotFoundError: If the first file is missing.
        RegistryError: If a file is malformed or no package can be indexed.
    """
    if not paths:
        return []
    packages = load_registry(paths, allow_file_urls)
    install_registry(packages)
    return packages
