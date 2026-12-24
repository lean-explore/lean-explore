"""Browsing the index by package, folder, and file.

Search answers "which declaration says this?". This package answers "what is
in here?": which packages the index holds, what sits in one of their folders,
and what one file declares.

Modules:
    catalog: What is known about each package besides its declarations.
    paths: The folders and files of the index, found by path.
    source_text: Reading the kind and position of a declaration.
    reader: Answers from the index's database.
"""

from lean_explore.library.catalog import CatalogEntry, expand_package_names
from lean_explore.library.paths import PathNotFoundError
from lean_explore.library.reader import LibraryReader
from lean_explore.library.source_text import declaration_keyword, starting_line

__all__ = [
    "CatalogEntry",
    "LibraryReader",
    "PathNotFoundError",
    "declaration_keyword",
    "expand_package_names",
    "starting_line",
]
