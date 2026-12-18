"""Check one entry of a registry file.

An entry can come from a tool that read it off a repository nobody has
looked at, so every field is checked before it reaches git or the file
system: the address is ``https://<host>/<owner>/<repository>`` (see
:mod:`lean_explore.extract.packages.repository_url`), a ref cannot be read
as an option, and paths and globs stay inside the repository's sources and
within fixed sizes. Fields this module does not know are kept and ignored,
so a tool that writes a registry can record more.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lean_explore.extract.packages.globs import (
    IGNORED_DIRECTORIES,
    MAX_GLOBS,
    GlobError,
    parse_glob,
)
from lean_explore.extract.packages.repository_url import (
    RepositoryAddressError,
    canonical_repository,
)

DEFAULT_BRANCH_REF = "HEAD"
"""Ref meaning the repository's default branch."""

LATEST_TAG_REF = "latest-tag"
"""Ref meaning the newest release tag."""

UNUSABLE_LICENCES = frozenset({"NOASSERTION", "NONE", "UNLICENSED"})
"""Licence values that do not grant the right to index a repository."""

EVERY_LEAN_FILE = "**/*.lean"
"""The glob of a package that names neither globs nor module prefixes."""

MAX_LIST_ENTRIES = 64
"""Module prefixes or dependencies one package may list."""

_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}")
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@+-]{0,199}")
COMMIT_HASH = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")
_MODULE_PREFIX = re.compile(r"[^\s./\\]{1,100}(\.[^\s./\\]{1,100}){0,15}")
_MODULE_ROOT = re.compile(r"[^\s\\]{0,256}")
_SHORT_TEXT = 200
_KNOWN_FIELDS = frozenset(
    {
        "name",
        "repo",
        "ref",
        "licence",
        "license",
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
        repo: Git URL in its one written form, ``https://`` (or ``file://``
            where that is allowed).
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
        curated: Whether the entry is of the first registry file.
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
    curated: bool = True

    @property
    def licence_usable(self) -> bool:
        """Whether the licence permits indexing at all."""
        return self.licence.upper() not in UNUSABLE_LICENCES


def _leaves_repository(value: str) -> bool:
    """Tell whether a path or glob could name something outside the sources."""
    components = value.split("/")
    return (
        value.startswith(("/", "-"))
        or ".." in components
        or "\\" in value
        or any(ord(character) < 32 for character in value)
        or bool(IGNORED_DIRECTORIES.intersection(components))
    )


def _glob_problem(glob: str) -> str | None:
    """Describe what is wrong with an include glob, if anything."""
    if not glob or _leaves_repository(glob):
        return f"include glob {glob[:80]!r} must stay inside the repository's sources"
    try:
        parse_glob(glob)
    except GlobError as error:
        return f"include: {error}"
    return None


def _string_list(
    entry: Mapping[str, Any], key: str, limit: int, problems: list[str]
) -> tuple[str, ...]:
    """Read an optional list of strings, recording a problem if malformed."""
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        problems.append(f"{key} must be a list of strings")
        return ()
    if len(value) > limit:
        problems.append(f"{key} must have at most {limit} entries")
        return ()
    return tuple(value)


def _licence(entry: Mapping[str, Any]) -> object:
    """Return the licence of an entry, under either spelling of the field."""
    return entry.get("licence", entry.get("license"))


def _required_problems(entry: Mapping[str, Any]) -> list[str]:
    """Check the name, ref and licence of one entry."""
    problems = []
    name = entry.get("name")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        problems.append(
            "name must be lower-case letters, digits, '.', '_' or '-', "
            f"not {str(name)[:80]!r}"
        )
    ref = entry.get("ref")
    if not isinstance(ref, str) or not _REF.fullmatch(ref) or ".." in ref:
        problems.append(
            f"ref must be HEAD, latest-tag, a branch, a tag or a commit, "
            f"not {str(ref)[:80]!r}"
        )
    licence = _licence(entry)
    usable = isinstance(licence, str) and 0 < len(licence.strip()) <= _SHORT_TEXT
    if not usable:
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
    if toolchain is not None and (
        not isinstance(toolchain, str) or len(toolchain) > _SHORT_TEXT
    ):
        problems.append("toolchain must be a short string")
    root = entry.get("module_root", "")
    inside = isinstance(root, str) and _MODULE_ROOT.fullmatch(root)
    if not inside or _leaves_repository(root):
        problems.append("module_root must be a path inside the repository's sources")
    problems.extend(filter(None, map(_glob_problem, lists["include"])))
    problems.extend(
        f"module prefix {prefix[:80]!r} must be a module name"
        for prefix in lists["module_prefixes"]
        if not _MODULE_PREFIX.fullmatch(prefix)
    )
    problems.extend(
        f"depends_on names {name[:80]!r}, which cannot be a registry name"
        for name in lists["depends_on"]
        if not _NAME.fullmatch(name)
    )
    return problems


def parse_package(
    entry: Any,
    allow_file_urls: bool = False,
    allowed_hosts: Collection[str] | None = None,
) -> RegistryPackage:
    """Validate one registry entry.

    Args:
        entry: The decoded JSON object of the entry.
        allow_file_urls: Accept a ``file://`` repository, for a mirror on
            the machine that extracts. An entry from elsewhere must not
            choose which of that machine's directories is read.
        allowed_hosts: The hosts the repository may be on; None for any.

    Returns:
        The package it describes, its address in its one written form.

    Raises:
        RegistryError: If a field is missing or malformed.
    """
    if not isinstance(entry, dict):
        raise RegistryError(f"a package must be an object, not {str(entry)[:80]!r}")
    problems = _required_problems(entry)
    repository = ""
    try:
        repository = canonical_repository(
            entry.get("repo"), allow_file_urls, allowed_hosts
        )
    except RepositoryAddressError as error:
        problems.append(f"repo {str(entry.get('repo'))[:80]!r}: {error}")
    limits = {
        "include": MAX_GLOBS,
        "module_prefixes": MAX_LIST_ENTRIES,
        "depends_on": MAX_LIST_ENTRIES,
    }
    lists = {
        key: _string_list(entry, key, limit, problems) for key, limit in limits.items()
    }
    problems.extend(_optional_problems(entry, lists))
    if problems:
        name = str(entry.get("name", "?"))[:80]
        raise RegistryError(f"{name}: " + "; ".join(problems))
    return RegistryPackage(
        name=entry["name"],
        repo=repository,
        ref=entry["ref"],
        licence=str(_licence(entry)).strip(),
        toolchain=entry.get("toolchain"),
        stars=entry.get("stars"),
        trusted=entry.get("trusted", False),
        include=lists["include"],
        module_root=entry.get("module_root", "").strip("/"),
        module_prefixes=lists["module_prefixes"],
        depends_on=lists["depends_on"],
        extra={k: v for k, v in entry.items() if k not in _KNOWN_FIELDS},
    )
