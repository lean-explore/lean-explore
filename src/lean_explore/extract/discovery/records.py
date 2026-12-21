"""The records that the stages compute about a repository and pass on.

Each stage builds one of them from what it reads: ``list`` a listed
repository, ``probe`` a probe and ``sources`` a source summary. The cache
stores them as JSON and checks them against these types when it reads them. A
field that every record must have has no default here, so that a damaged record
is recognised instead of being filled up.

The types say nothing about the content of a text. A repository's authors
wrote most of it, so it is cleaned by ``sanitise`` where it enters a prompt or
the registry.
"""

from dataclasses import dataclass, field

from lean_explore.extract.discovery.sanitise import clean_revision

SUMMARY_VERSION = 4
"""Version of the source summary; summaries of other versions are recomputed."""


@dataclass(frozen=True)
class ListedRepository:
    """A repository as GitHub search describes it.

    Attributes:
        full_name: ``owner/name`` in GitHub's spelling.
        node_id: GitHub's identifier, which stays when the name changes.
        clone_url: HTTPS address for git.
        description: The description, as one line.
        topics: The topics, as GitHub allows them.
        stars: Number of stars.
        forks: Number of forks.
        licence: SPDX identifier, ``NOASSERTION`` when GitHub does not
            recognise the licence, or None without one.
        created_at: ISO timestamp of the creation.
        pushed_at: ISO timestamp of the last push.
        size_kilobytes: Size that GitHub reports.
        archived: Whether the repository is read-only.
        fork: Whether it is a fork.
        mirror_url: Address it mirrors, if any.
    """

    full_name: str
    node_id: str
    clone_url: str
    description: str
    topics: tuple[str, ...]
    stars: int
    forks: int
    licence: str | None
    created_at: str | None
    pushed_at: str | None
    size_kilobytes: int
    archived: bool
    fork: bool
    mirror_url: str | None

    @property
    def key(self) -> str:
        """The lowercase ``owner/name``, under which every stage files it."""
        return self.full_name.lower()


@dataclass(frozen=True)
class MathlibDependency:
    """How a project requires Mathlib.

    Attributes:
        rev: Commit the manifest resolved, or empty.
        input_rev: Revision the project asks for, or empty.
    """

    rev: str = ""
    input_rev: str = ""

    @property
    def revision(self) -> str | None:
        """The revision asked for, else the resolved one, or None."""
        return clean_revision(self.input_rev) or clean_revision(self.rev)


@dataclass(frozen=True)
class Probe:
    """What the root of a repository says at its head commit.

    Attributes:
        commit: Head commit of the default branch, or None without one.
        branch: Name of the default branch.
        toolchain: Lean toolchain, or None when it is absent or malformed.
        has_toolchain_file: Whether ``lean-toolchain`` has any content.
        has_lakefile: Whether there is a Lake configuration.
        has_leanpkg: Whether there is a Lean 3 configuration.
        mathlib: The Mathlib dependency, if any.
        readme_name: Name of the README, or None without one.
        readme: Excerpt of the README.
        missing: Whether GitHub answered that the repository does not exist;
            nothing else is known then.
    """

    commit: str | None
    branch: str | None
    toolchain: str | None
    has_toolchain_file: bool
    has_lakefile: bool
    has_leanpkg: bool
    mathlib: MathlibDependency | None
    readme_name: str | None
    readme: str
    missing: bool = False


MISSING_PROBE = Probe(
    commit=None,
    branch=None,
    toolchain=None,
    has_toolchain_file=False,
    has_lakefile=False,
    has_leanpkg=False,
    mathlib=None,
    readme_name=None,
    readme="",
    missing=True,
)
"""The probe of a repository that does not exist."""


@dataclass(frozen=True)
class TreeSummary:
    """The Lean files of a commit, counted from its file listing.

    Attributes:
        lean_files: Number of Lean files outside vendored directories.
        top_level_sources: Number of Lean files in each top-level entry.
        vendored_directories: Vendored directories that occur.
        directory_files: Number of Lean files below each shallow directory.
        shallow_files: Lean files that are not deep in the tree.
        numbered_share: Share of Lean files with a numbered name.
    """

    lean_files: int = 0
    top_level_sources: dict[str, int] = field(default_factory=dict)
    vendored_directories: tuple[str, ...] = ()
    directory_files: dict[str, int] = field(default_factory=dict)
    shallow_files: tuple[str, ...] = ()
    numbered_share: float = 0.0


@dataclass(frozen=True)
class DeclarationSummary:
    """The declarations of a repository, as counts and a sample.

    Attributes:
        authored: Declarations written in source.
        indexed: Declarations that source extraction would store.
        theorems: Authored theorems and lemmas.
        sorries: Authored declarations that end in ``sorry``.
        documented: Authored declarations with a doc comment.
        numbered_share: Share of authored declarations with a numbered name.
        samples: Statements spread over the repository, each on one line.
    """

    authored: int = 0
    indexed: int = 0
    theorems: int = 0
    sorries: int = 0
    documented: int = 0
    numbered_share: float = 0.0
    samples: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceLimits:
    """The settings that refuse a commit for its size."""

    max_tree_paths: int
    max_listing_bytes: int
    max_lean_files: int
    max_file_bytes: int
    max_source_bytes: int


@dataclass(frozen=True)
class Refusal:
    """Why a commit was too large to parse.

    Attributes:
        reason: Short identifier counted in the funnel.
        detail: What was too large.
        limits: The limits in force, since higher ones may admit the commit.
    """

    reason: str
    detail: str
    limits: SourceLimits


@dataclass(frozen=True)
class SourceSummary:
    """What is known of the Lean sources of one commit.

    Attributes:
        revision: The commit.
        tree: Its Lean files; empty when the listing itself was too large.
        declarations: Their declarations; empty for a refused commit.
        refusal: Set when the commit is larger than a limit allows.
        unreadable_files: Listed files that could not be parsed.
        version: ``SUMMARY_VERSION`` when the summary was made.
    """

    revision: str
    tree: TreeSummary
    declarations: DeclarationSummary
    refusal: Refusal | None = None
    unreadable_files: int = 0
    version: int = SUMMARY_VERSION
