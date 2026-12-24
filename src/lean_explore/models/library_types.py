"""Type definitions for browsing the index by package, folder, and file."""

from pydantic import BaseModel


class PackageSummary(BaseModel):
    """One package of the index."""

    name: str
    """The name of the package, e.g., 'Lean core'."""

    summary: str | None = None
    """What it is, in a few words."""

    libraries: list[str]
    """The top folders its files are in, e.g., Init, Std, and Lean."""

    repository: str | None = None
    """Its repository on GitHub, as 'owner/name'."""

    files: int
    """How many files the index holds of it."""

    declarations: int
    """How many declarations the index holds of it."""


class PackageList(BaseModel):
    """The packages that fit a request."""

    packages: list[PackageSummary]
    """The packages, best match first."""

    total: int
    """How many fit, including any past the limit."""


class FolderEntry(BaseModel):
    """A folder inside another."""

    name: str
    """Its name, to put after the path of the folder it is in."""

    files: int
    """How many files are in it and in the folders below it."""


class FileEntry(BaseModel):
    """A file inside a folder."""

    name: str
    """Its name, to put after the path of the folder it is in."""

    declarations: int
    """How many declarations it holds."""


class FileListing(BaseModel):
    """What sits directly in one folder."""

    path: str
    """The path of the folder, e.g., 'Mathlib/Topology', or the name of the
    package whose libraries are listed. An entry's path is this, a slash, and
    the name of the entry."""

    folders: list[FolderEntry]
    """The folders in it. Folders come before files in the listing."""

    files: list[FileEntry]
    """The files in it."""

    total: int
    """How many folders and files are in it, including those not listed."""

    next_offset: int | None = None
    """Where the listing goes on, or None at its end."""

    note: str | None = None
    """What else to know, e.g., the other libraries of the package."""


class FileDeclaration(BaseModel):
    """A declaration as the contents of its file list it."""

    id: int
    """Primary key identifier."""

    name: str
    """Fully qualified Lean name (e.g., 'Nat.add')."""

    kind: str | None = None
    """The keyword that declares it, e.g., 'theorem' or 'def', if known."""

    description: str | None = None
    """Short description extracted from the informalization bold header."""


class FileContents(BaseModel):
    """The declarations of one file."""

    path: str
    """The path of the file, e.g., 'Mathlib/Topology/Basic'."""

    module: str
    """The module name to import it by, e.g., 'Mathlib.Topology.Basic'."""

    results: list[FileDeclaration]
    """Its declarations, in the order the file states them."""

    total: int
    """How many the file has, including those not listed."""

    next_offset: int | None = None
    """Where the list goes on, or None at its end."""
