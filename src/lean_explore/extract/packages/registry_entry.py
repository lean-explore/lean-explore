"""Check one entry of a registry file.

An entry can come from a tool that read it off a repository nobody has
looked at, so every field is checked before it reaches git or the file
system: the address is ``https://<host>/<owner>/<repository>`` (see
:mod:`lean_explore.extract.packages.repository_url`), a ref cannot be read
as an option, and paths and globs stay inside the repository's sources and
within fixed sizes. Any other field is ignored, whatever it holds, so a tool
that writes a registry can record more.
"""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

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
        include: Path globs of the files to index, relative to the repository.
        module_root: Directory, relative to the repository, that module names
            are counted from.
        module_prefixes: Module name prefixes that belong to the package.
        depends_on: Registry names of the packages it imports.
        max_declarations: Most declarations to take from the package, if the
            entry sets a cap.
        curated: Whether the entry is of the first registry file.
    """

    name: str
    repo: str
    ref: str
    licence: str
    include: tuple[str, ...] = ()
    module_root: str = ""
    module_prefixes: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    max_declarations: int | None = None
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
    entry: Mapping[str, object], key: str, limit: int, problems: list[str]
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


def _text(
    entry: Mapping[str, object], key: str, pattern: re.Pattern[str]
) -> str | None:
    """Read a field that must be a string of a set form; None if it is not."""
    value = entry.get(key)
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _name(entry: Mapping[str, object], problems: list[str]) -> str:
    """Read the name, recording a problem if it is malformed."""
    name = _text(entry, "name", _NAME)
    if name is None:
        problems.append(
            "name must be lower-case letters, digits, '.', '_' or '-', "
            f"not {str(entry.get('name'))[:80]!r}"
        )
    return name or ""


def _ref(entry: Mapping[str, object], problems: list[str]) -> str:
    """Read the ref, recording a problem if it is malformed."""
    ref = _text(entry, "ref", _REF)
    if ref is None or ".." in ref:
        problems.append(
            f"ref must be HEAD, latest-tag, a branch, a tag or a commit, "
            f"not {str(entry.get('ref'))[:80]!r}"
        )
    return ref or ""


def _licence(entry: Mapping[str, object], problems: list[str]) -> str:
    """Read the licence, under either spelling of the field."""
    licence = entry.get("licence", entry.get("license"))
    if isinstance(licence, str) and 0 < len(licence.strip()) <= _SHORT_TEXT:
        return licence.strip()
    problems.append("licence must be a non-empty SPDX identifier")
    return ""


def _cap(entry: Mapping[str, object], problems: list[str]) -> int | None:
    """Read the optional cap on the declarations."""
    cap = entry.get("max_declarations")
    if cap is None:
        return None
    if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1:
        return cap
    problems.append("max_declarations must be a positive integer")
    return None


def _module_root(entry: Mapping[str, object], problems: list[str]) -> str:
    """Read the optional directory that module names are counted from."""
    root = _text({"module_root": "", **entry}, "module_root", _MODULE_ROOT)
    if root is None or _leaves_repository(root):
        problems.append("module_root must be a path inside the repository's sources")
        return ""
    return root.strip("/")


def _repository(
    entry: Mapping[str, object],
    allow_file_urls: bool,
    allowed_hosts: Collection[str] | None,
    problems: list[str],
) -> str:
    """Read the repository's address in its one written form."""
    address = entry.get("repo")
    try:
        return canonical_repository(address, allow_file_urls, allowed_hosts)
    except RepositoryAddressError as error:
        problems.append(f"repo {str(address)[:80]!r}: {error}")
        return ""


def _list_problems(package: RegistryPackage) -> list[str]:
    """Check the globs, module prefixes and dependencies of a package."""
    problems = [problem for glob in package.include if (problem := _glob_problem(glob))]
    problems.extend(
        f"module prefix {prefix[:80]!r} must be a module name"
        for prefix in package.module_prefixes
        if not _MODULE_PREFIX.fullmatch(prefix)
    )
    problems.extend(
        f"depends_on names {name[:80]!r}, which cannot be a registry name"
        for name in package.depends_on
        if not _NAME.fullmatch(name)
    )
    return problems


def parse_package(
    entry: object,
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
    problems: list[str] = []
    package = RegistryPackage(
        name=_name(entry, problems),
        ref=_ref(entry, problems),
        licence=_licence(entry, problems),
        repo=_repository(entry, allow_file_urls, allowed_hosts, problems),
        include=_string_list(entry, "include", MAX_GLOBS, problems),
        module_prefixes=_string_list(
            entry, "module_prefixes", MAX_LIST_ENTRIES, problems
        ),
        depends_on=_string_list(entry, "depends_on", MAX_LIST_ENTRIES, problems),
        max_declarations=_cap(entry, problems),
        module_root=_module_root(entry, problems),
    )
    problems.extend(_list_problems(package))
    if problems:
        name = str(entry.get("name", "?"))[:80]
        raise RegistryError(f"{name}: " + "; ".join(problems))
    return package
