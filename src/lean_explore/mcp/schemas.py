"""Response types returned by the MCP tools.

These TypedDicts define the structured output schemas that MCP clients see.
Their class names appear in the published schemas, so rename them only as a
deliberate interface change.

FastMCP does not read ``NotRequired`` in the type a tool returns, so the
fields that such a type may lack are in a subclass with ``total=False``.
"""

from typing_extensions import NotRequired, TypedDict


class SearchResultSummaryDict(TypedDict, total=False):
    """Serialized SearchResultSummary for slim MCP search responses."""

    id: int
    name: str
    description: str | None


class SearchSummaryResponseDict(TypedDict, total=False):
    """Serialized SearchSummaryResponse for slim MCP search responses."""

    query: str
    results: list[SearchResultSummaryDict]
    count: int
    omitted_weak_matches: int | None
    note: str | None
    feedback_token: str | None


class PackageDict(TypedDict):
    """Serialized PackageSummary."""

    name: str
    summary: NotRequired[str | None]
    libraries: list[str]
    repository: NotRequired[str | None]
    files: int
    declarations: int


class _PackageListDictRequired(TypedDict):
    """The fields that are always there."""

    packages: list[PackageDict]
    total: int


class PackageListDict(_PackageListDictRequired, total=False):
    """Serialized PackageList."""

    note: str | None


class FolderDict(TypedDict):
    """A folder and the number of files below it."""

    name: str
    files: int


class FileDict(TypedDict):
    """A file and the number of its declarations."""

    name: str
    declarations: int


class _FileListingDictRequired(TypedDict):
    """The fields that are always there."""

    path: str
    folders: list[FolderDict]
    files: list[FileDict]
    total: int


class FileListingDict(_FileListingDictRequired, total=False):
    """Serialized FileListing."""

    next_offset: int | None
    note: str | None


class FileDeclarationDict(TypedDict):
    """A declaration of a file: a search result with its kind."""

    id: int
    name: str
    kind: NotRequired[str | None]
    description: NotRequired[str | None]


class _FileContentsDictRequired(TypedDict):
    """The fields that are always there."""

    path: str
    module: str
    results: list[FileDeclarationDict]
    total: int


class FileContentsDict(_FileContentsDictRequired, total=False):
    """Serialized FileContents."""

    next_offset: int | None


class SourceCodeDict(TypedDict):
    """A declaration's id, name, and source code."""

    id: int
    name: str
    source_text: str


class SourceLinkDict(TypedDict):
    """A declaration's id, name, and GitHub source link."""

    id: int
    name: str
    source_link: str


class DocstringDict(TypedDict):
    """A declaration's id, name, and docstring."""

    id: int
    name: str
    docstring: str | None


class DescriptionDict(TypedDict):
    """A declaration's id, name, and informalization."""

    id: int
    name: str
    informalization: str | None


class ModuleDict(TypedDict):
    """A declaration's id, name, and module path."""

    id: int
    name: str
    module: str


class DependenciesDict(TypedDict):
    """A declaration's id and name, and the names of its dependencies."""

    id: int
    name: str
    dependencies: list[str]


class _FieldResultDict(TypedDict, total=False):
    """What the per-field tools add to their results."""

    not_found: list[int] | None


class SourceCodeResultDict(_FieldResultDict):
    """The source code of the declarations asked for."""

    results: list[SourceCodeDict]


class SourceLinkResultDict(_FieldResultDict):
    """The source links of the declarations asked for."""

    results: list[SourceLinkDict]


class DocstringResultDict(_FieldResultDict):
    """The docstrings of the declarations asked for."""

    results: list[DocstringDict]


class DescriptionResultDict(_FieldResultDict):
    """The descriptions of the declarations asked for."""

    results: list[DescriptionDict]


class ModuleResultDict(_FieldResultDict):
    """The modules of the declarations asked for."""

    results: list[ModuleDict]


class DependenciesResultDict(_FieldResultDict):
    """The dependencies of the declarations asked for."""

    results: list[DependenciesDict]
