"""The folders and files of the index, found by path.

A module name is the path of its file: Mathlib.Topology.Basic is the file
Mathlib/Topology/Basic.lean. A path may be written either way. It may also
start with the name of a package, as in 'Lean core/Init/Data', since that is
how a caller learned of it.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import get_close_matches

from lean_explore.library.catalog import CATALOG, CatalogEntry, find_package

Path = tuple[str, ...]
"""The parts of a module name that lead to a folder or a file."""

# A part Lean writes in « » may hold dots and slashes of its own.
_PART_PATTERN = re.compile(r"«[^»]*»|[^./«]+|«[^./]*")
_MAX_SUGGESTIONS = 5
_MAX_PATH_LENGTH = 1000


class PathNotFoundError(LookupError):
    """No such folder or file; the message says what to try instead."""


@dataclass
class Folder:
    """What sits directly in one folder."""

    folders: dict[str, int] = field(default_factory=dict)
    """The folders in it, each with the number of files anywhere below it."""

    files: dict[str, int] = field(default_factory=dict)
    """The files in it, each with its number of declarations."""


def split_path(path: str) -> Path:
    """Split a path or a module name into its parts."""
    return tuple(part.strip() for part in _PART_PATTERN.findall(path) if part.strip())


def show_path(path: Path) -> str:
    """Write a path the way the tools show it, e.g., 'Mathlib/Topology'."""
    return "/".join(path)


class IndexTree:
    """Every folder and file of an index."""

    def __init__(self, modules: Iterable[tuple[str, int]]):
        """Arrange the files by the folder each sits in.

        Args:
            modules: Each file as its module name and number of declarations.
        """
        self.folders: dict[Path, Folder] = {(): Folder()}
        self.modules: dict[Path, str] = {}
        """The module name of each file, by its path."""

        self.sizes: dict[str, tuple[int, int]] = {}
        """How many files and declarations each library holds."""

        for module, count in modules:
            parts = split_path(module)
            if not parts:
                continue
            for depth in range(len(parts) - 1):
                below = self.folders.setdefault(parts[:depth], Folder()).folders
                below[parts[depth]] = below.get(parts[depth], 0) + 1
            self.folders.setdefault(parts[:-1], Folder()).files[parts[-1]] = count
            self.modules[parts] = module
            files, declarations = self.sizes.get(parts[0], (0, 0))
            self.sizes[parts[0]] = (files + 1, declarations + count)

    def packages(self) -> list[CatalogEntry]:
        """The packages this index holds, with the libraries it has of each.

        Libraries that no entry of the catalog claims come last, each as a
        package of its own.
        """
        found = []
        claimed: set[str] = set()
        for entry in CATALOG:
            libraries = tuple(name for name in entry.libraries if name in self.sizes)
            claimed.update(libraries)
            if libraries:
                found.append(
                    CatalogEntry(
                        name=entry.name,
                        libraries=libraries,
                        summary=entry.summary,
                        topics=entry.topics,
                        repository=entry.repository,
                    )
                )
        unclaimed = sorted(self.sizes.keys() - claimed)
        return found + [CatalogEntry(name, (name,)) for name in unclaimed]

    def package_of(self, library: str) -> CatalogEntry | None:
        """The package a library belongs to, if the index holds it."""
        for entry in self.packages():
            if library in entry.libraries:
                return entry
        return None

    def _exists(self, path: Path) -> bool:
        return path in self.folders or path in self.modules

    def resolve(self, path: str) -> tuple[Path, CatalogEntry | None]:
        """Find what a path names.

        Args:
            path: A path or module name, with or without '.lean', or the name
                of a package, alone or in front of a path.

        Returns:
            The path of a folder or file and None; or, for the name of a
            package that has several libraries and is not one of them, an
            empty path and the package.

        Raises:
            PathNotFoundError: If the index holds nothing there.
            ValueError: If the path is too long to be one.
        """
        if len(path) > _MAX_PATH_LENGTH:
            raise ValueError("The path is too long.")
        # A module may itself end in a part named 'lean', so the path is tried
        # as it is before the ending of a file name is taken off.
        path = path.strip()
        for written in dict.fromkeys((path, path.removesuffix(".lean"))):
            parts = split_path(written)
            if parts and self._exists(parts):
                return parts, None
            found = self._in_package(written)
            if found is not None:
                return found
        same = self._ignoring_case(parts)
        if len(same) == 1:
            return same[0], None
        raise PathNotFoundError(self._not_found(path, same or self._similar(parts)))

    def _in_package(self, path: str) -> tuple[Path, CatalogEntry | None] | None:
        """Find what a path names that is or starts with the name of a package.

        Returns:
            What resolve does, or None if no package has such a path.
        """
        # A repository, which also names its package, holds a slash, so the
        # whole path is tried as a name before its first part.
        packages = self.packages()
        package = find_package(path, packages)
        rest: Path = ()
        if package is None and "/" in path:
            first, _, remainder = path.partition("/")
            package, rest = find_package(first, packages), split_path(remainder)
        if package is None:
            return None
        if not rest and len(package.libraries) > 1:
            return (), package
        # 'Tau Ceti/Algebra' leaves out the library, which only a package with
        # a single one allows.
        if len(package.libraries) == 1 and rest[:1] != package.libraries:
            rest = (*package.libraries, *rest)
        if rest[0] in package.libraries and self._exists(rest):
            return rest, None
        return None

    @staticmethod
    def _not_found(path: str, close: list[Path]) -> str:
        """Say that a path does not exist, and which ones are close to it."""
        message = f"The index has no folder or file '{path}'."
        if close:
            return f"{message} Did you mean: {', '.join(map(show_path, close))}?"
        return f"{message} Use search_packages to see what it holds."

    def _ignoring_case(self, parts: Path) -> list[Path]:
        """The paths that differ from this one only in case."""
        wanted = show_path(parts).casefold()
        paths = self.folders.keys() | self.modules.keys()
        return sorted(p for p in paths if p and show_path(p).casefold() == wanted)

    def _similar(self, parts: Path) -> list[Path]:
        """Existing paths close to one that does not exist, best first.

        Those are the paths that end the same way or, if there are none, the
        entries of its deepest existing folder with a similar name.
        """
        if not parts:
            return []
        ending = f"/{show_path(parts)}".casefold()
        paths = self.folders.keys() | self.modules.keys()
        found = [p for p in paths if show_path(p).casefold().endswith(ending)]
        if found:
            return sorted(found, key=lambda p: (len(p), p))[:_MAX_SUGGESTIONS]

        depth = next(d for d in range(len(parts), -1, -1) if parts[:d] in self.folders)
        if depth == len(parts):
            return []
        folder = self.folders[parts[:depth]]
        names = {name.casefold(): name for name in (*folder.folders, *folder.files)}
        near = get_close_matches(parts[depth].casefold(), names, _MAX_SUGGESTIONS)
        return [(*parts[:depth], names[name]) for name in near]
