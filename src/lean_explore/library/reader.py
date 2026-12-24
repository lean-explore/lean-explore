"""Answers about packages, folders, and files from the index's database."""

import threading

from sqlalchemy import Engine, create_engine, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from lean_explore.library.catalog import CatalogEntry, match_packages
from lean_explore.library.paths import IndexTree, PathNotFoundError, show_path
from lean_explore.library.source_text import declaration_keyword, starting_line
from lean_explore.models.library_types import (
    FileContents,
    FileDeclaration,
    FileEntry,
    FileListing,
    FolderEntry,
    PackageList,
    PackageSummary,
)
from lean_explore.models.search_db import Declaration
from lean_explore.models.search_types import SearchResult, extract_bold_description

MAX_PAGE_SIZE = 500
"""The most packages, folders and files, or declarations one answer lists."""

MAX_DECLARATIONS = 50
"""The most declarations that can be asked for by id at once."""

MAX_QUERY_LENGTH = 1000
_MAX_ID = 2**63 - 1
"""The largest number the database can hold."""


def _check_page(limit: int, offset: int = 0) -> None:
    """Refuse a page that no answer can have."""
    if not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError(f"The limit must be between 1 and {MAX_PAGE_SIZE}.")
    if offset < 0:
        raise ValueError("The offset must not be negative.")


def _next_offset(offset: int, limit: int, total: int) -> int | None:
    """Where the page after this one starts, or None if there is none."""
    return offset + limit if offset + limit < total else None


class LibraryReader:
    """Reads an index by package, folder, and file.

    It opens the search database through an ordinary connection of its own, so
    it needs neither the search indices nor the search engine's event loop,
    and any thread may call it. The index must not change while a reader is in
    use: the folders are read once and kept.
    """

    def __init__(self, database_url: str):
        """Prepare to read a database; nothing is opened yet.

        Args:
            database_url: The address of the search database. That of an
                asynchronous driver is accepted.
        """
        url = make_url(database_url)
        self._engine: Engine = create_engine(
            url.set(drivername=url.drivername.split("+")[0])
        )
        self._tree: IndexTree | None = None
        self._tree_lock = threading.Lock()

    def close(self) -> None:
        """Close the connections to the database."""
        self._engine.dispose()

    @property
    def tree(self) -> IndexTree:
        """The folders and files of the index, read on first use."""
        with self._tree_lock:
            if self._tree is None:
                statement = (
                    select(Declaration.module, func.count())
                    .group_by(Declaration.module)
                    .order_by(Declaration.module)
                )
                with Session(self._engine) as session:
                    rows = session.execute(statement).all()
                self._tree = IndexTree((module, count) for module, count in rows)
            return self._tree

    def search_packages(self, query: str | None = None, limit: int = 20) -> PackageList:
        """Find packages by name or topic.

        Args:
            query: Words of a name or a topic, or None for every package.
            limit: The most packages to return.

        Returns:
            The packages that fit, best first.

        Raises:
            ValueError: If the limit is out of range or the query too long.
        """
        _check_page(limit)
        if query and len(query) > MAX_QUERY_LENGTH:
            raise ValueError("The query is too long.")
        found = match_packages(query or "", self.tree.packages())
        return PackageList(
            packages=[self._summary(entry) for entry in found[:limit]],
            total=len(found),
        )

    def _summary(self, entry: CatalogEntry) -> PackageSummary:
        """A package with the size of what the index holds of it."""
        sizes = [self.tree.sizes[library] for library in entry.libraries]
        return PackageSummary(
            name=entry.name,
            summary=entry.summary or None,
            libraries=list(entry.libraries),
            repository=entry.repository,
            files=sum(files for files, _ in sizes),
            declarations=sum(declarations for _, declarations in sizes),
        )

    def list_files(self, path: str, limit: int = 200, offset: int = 0) -> FileListing:
        """List what sits directly in a package or a folder.

        Args:
            path: The name of a package, or a path or module name.
            limit: The most folders and files to list.
            offset: How many to pass over first.

        Returns:
            The folders, then the files, each in alphabetical order.

        Raises:
            PathNotFoundError: If the path names no folder.
            ValueError: If the limit or offset is out of range.
        """
        _check_page(limit, offset)
        tree = self.tree
        parts, package = tree.resolve(path)
        if len(parts) == 1 and parts not in tree.folders:
            # A library that is a single file: its package may have others.
            owner = tree.package_of(parts[0])
            if owner and owner.name == parts[0] and len(owner.libraries) > 1:
                package = owner
        if package is not None:
            top = tree.folders[()]
            folders = [
                (n, top.folders[n]) for n in package.libraries if n in top.folders
            ]
            files = [(n, top.files[n]) for n in package.libraries if n in top.files]
            note: str | None = f"These are the libraries of {package.name}."
        elif parts in tree.folders:
            folders = sorted(tree.folders[parts].folders.items())
            files = sorted(tree.folders[parts].files.items())
            note = self._other_libraries(parts[0]) if len(parts) == 1 else None
        else:
            raise PathNotFoundError(
                f"'{show_path(parts)}' is a file, not a folder. "
                "Use get_file_contents to read it."
            )
        total = len(folders) + len(files)
        file_start = max(offset - len(folders), 0)
        file_end = max(offset + limit - len(folders), 0)
        return FileListing(
            path=package.name if package else show_path(parts),
            folders=[
                FolderEntry(name=name, files=count)
                for name, count in folders[offset : offset + limit]
            ],
            files=[
                FileEntry(name=name, declarations=count)
                for name, count in files[file_start:file_end]
            ],
            total=total,
            next_offset=_next_offset(offset, limit, total),
            note=note,
        )

    def _other_libraries(self, library: str) -> str | None:
        """Name the libraries that share a package with this one, if any."""
        package = self.tree.package_of(library)
        others = (
            [name for name in package.libraries if name != library] if package else []
        )
        if not package or not others:
            return None
        return f"{package.name} also has: {', '.join(others)}."

    def get_file_contents(
        self, path: str, limit: int = 100, offset: int = 0
    ) -> FileContents:
        """List the declarations of one file.

        Args:
            path: The path or module name of the file.
            limit: The most declarations to list.
            offset: How many to pass over first.

        Returns:
            The declarations, in the order the file states them.

        Raises:
            PathNotFoundError: If the path names no file.
            ValueError: If the limit or offset is out of range.
        """
        _check_page(limit, offset)
        parts, package = self.tree.resolve(path)
        module = None if package else self.tree.modules.get(parts)
        if module is None:
            shown = package.name if package else show_path(parts)
            raise PathNotFoundError(
                f"'{shown}' is a folder, not a file. Use list_files to see its files."
            )
        with Session(self._engine) as session:
            rows = session.execute(
                select(Declaration.id, Declaration.source_link).where(
                    Declaration.module == module
                )
            ).all()
            ordered = sorted(rows, key=lambda row: (starting_line(row[1]), row[0]))
            page = [row[0] for row in ordered[offset : offset + limit]]
            found = self._load(session, page)
        return FileContents(
            path=show_path(parts),
            module=module,
            results=[
                FileDeclaration(
                    id=declaration.id,
                    name=declaration.name,
                    kind=declaration_keyword(declaration.source_text),
                    description=extract_bold_description(declaration.informalization),
                )
                for declaration in found
            ],
            total=len(rows),
            next_offset=_next_offset(offset, limit, len(rows)),
        )

    def get_by_ids(self, declaration_ids: list[int]) -> list[SearchResult]:
        """Retrieve several declarations at once.

        Args:
            declaration_ids: Their ids.

        Returns:
            Those that exist, in the order asked for, without repeats.

        Raises:
            ValueError: If more than MAX_DECLARATIONS are asked for.
        """
        wanted = list(dict.fromkeys(declaration_ids))
        if len(wanted) > MAX_DECLARATIONS:
            raise ValueError(f"Ask for at most {MAX_DECLARATIONS} ids at once.")
        wanted = [number for number in wanted if 0 <= number <= _MAX_ID]
        with Session(self._engine) as session:
            return self._load(session, wanted)

    @staticmethod
    def _load(session: Session, declaration_ids: list[int]) -> list[SearchResult]:
        """Read declarations by id, in the order given."""
        columns = [getattr(Declaration, name) for name in _RESULT_COLUMNS]
        rows = session.execute(
            select(*columns).where(Declaration.id.in_(declaration_ids))
        ).mappings()
        by_id = {row["id"]: SearchResult(**row) for row in rows}
        return [by_id[i] for i in declaration_ids if i in by_id]


# The embedding, which is large, is not among them.
_RESULT_COLUMNS = tuple(
    name for name in SearchResult.model_fields if name != "relevance"
)
