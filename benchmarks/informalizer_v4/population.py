"""Read the declarations a benchmark samples from, and classify them.

The population is read from the extraction databases the arms use. Each
declaration gets one class for stratification: an alias or a constant that an
attribute generates (``reassoc``, ``simps``, ``to_additive``/``to_dual``,
others), an anonymous instance, or a written theorem, definition, instance or
structure. A second attribute says whether the parser route and the exact
route show the declaration differently; it needs both V4 databases. With
ground-truth input labels (``input_status``), each declaration also carries
whether its parser-route input is wrong, has Lean additions, or is exact,
and that label, not the route difference, enters the stratum.
"""

import re
import sqlite3
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.informalizer_v4.common import sha256_file, sha256_json
from benchmarks.informalizer_v4.input_status import InputLabels, label_counts

DEFAULT_ROUTE_COLUMN = "route"
"""Column of ``statement_contexts`` that records which route wrote a context."""

CLASSES = (
    "alias",
    "reassoc",
    "simps",
    "to_additive_or_dual",
    "generated_other",
    "anonymous_instance",
    "instance",
    "structure",
    "definition",
    "theorem",
    "other",
)
"""Declaration classes, most specific first."""

COMMON_CLASSES = frozenset({"theorem", "definition"})
"""Classes frequent enough that a proportional sample covers them."""

_KIND_WORDS = {
    "theorem": "theorem",
    "lemma": "theorem",
    "def": "definition",
    "abbrev": "definition",
    "irreducible_def": "definition",
    "opaque": "definition",
    "instance": "instance",
    "structure": "structure",
    "class": "structure",
    "inductive": "structure",
    "alias": "alias",
}
"""Leading keyword of a written declaration and its class."""

_EXPORT_KINDS = {
    "theorem": "theorem",
    "def": "definition",
    "abbrev": "definition",
    "opaque": "definition",
    "instance": "instance",
    "structure": "structure",
    "class": "structure",
    "inductive": "structure",
}
"""Kind recorded by the Lean exporter and its class."""

_PREFIX = re.compile(
    r"\A(?:\s+|/--.*?-/|/-.*?-/|--[^\n]*\n|@\[[^\]]*(?:\[[^\]]*\][^\]]*)*\]"
    r"|(?:private|protected|noncomputable|partial|unsafe|nonrec|scoped|local)\b"
    r"|open\b[^\n]*?\bin\b)",
    re.DOTALL,
)
_KEYWORD = re.compile(r"\A(?:class\s+inductive|[A-Za-z_]+)")


@dataclass(frozen=True)
class Row:
    """One stored declaration with its statement context."""

    id: int
    name: str
    module: str
    source_text: str
    context: str | None = None
    note: str | None = None
    route: str | None = None


def read_rows(database: Path, route_column: str = DEFAULT_ROUTE_COLUMN) -> list[Row]:
    """Read every declaration of an extraction database in file order.

    Args:
        database: A ``lean_explore.db``.
        route_column: Column of ``statement_contexts`` naming the route that
            wrote each context; read when present.

    Returns:
        The rows, ordered by module and then by id, which is file order.
    """
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        tables = {
            row[0] for row in connection.execute("SELECT name FROM sqlite_master")
        }
        if "statement_contexts" not in tables:
            query = (
                "SELECT id, name, module, source_text, NULL, NULL, NULL "
                "FROM declarations"
            )
        else:
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(statement_contexts)")
            }
            route = f"c.{route_column}" if route_column in columns else "NULL"
            query = (
                "SELECT d.id, d.name, d.module, d.source_text, c.context, c.note, "
                f"{route} FROM declarations d "
                "LEFT JOIN statement_contexts c ON c.name = d.name"
            )
        rows = [Row(*values) for values in connection.execute(query)]
    finally:
        connection.close()
    return sorted(rows, key=lambda row: (row.module, row.id))


def written_kind(source_text: str) -> str:
    """Return the class of a declaration from the keyword that starts it."""
    text = source_text
    while match := _PREFIX.match(text):
        if not match.group(0):
            break
        text = text[match.end() :]
    keyword = _KEYWORD.match(text.lstrip())
    word = " ".join(keyword.group(0).split()) if keyword else ""
    if word == "class inductive":
        return "structure"
    return _KIND_WORDS.get(word, "other")


def _note_class(note: str) -> str | None:
    """Return the class a statement-context note implies, if any."""
    if "another name for" in note or "one direction of the equivalence" in note:
        return "alias"
    for attribute, klass in (
        ("reassoc", "reassoc"),
        ("simps", "simps"),
        ("to_additive", "to_additive_or_dual"),
        ("to_dual", "to_additive_or_dual"),
    ):
        if f"`{attribute}" in note:
            return klass
    return "generated_other"


def classify(row: Row, export_kind: str | None = None) -> str:
    """Return a declaration's class.

    Args:
        row: The declaration, with its note when it has one.
        export_kind: The kind the Lean exporter recorded, if known; it is
            preferred to the keyword in the source.

    Returns:
        One of ``CLASSES``.
    """
    if row.note:
        found = _note_class(row.note)
        if found:
            return found
    kind = _EXPORT_KINDS.get(export_kind or "") or written_kind(row.source_text)
    if kind == "instance" and row.name.rsplit(".", 1)[-1] not in row.source_text:
        return "anonymous_instance"
    return kind


def _normalized(row: Row) -> tuple[str, str]:
    """A row's context and note with whitespace runs collapsed."""
    return (" ".join((row.context or "").split()), " ".join((row.note or "").split()))


@dataclass(frozen=True)
class Member:
    """A declaration of the sampling frame."""

    name: str
    module: str
    klass: str
    context_differs: bool = False
    input_status: str = ""
    """Parser-route input label (``wrong``, ``additions``, ``exact``), or
    empty when no ground-truth comparison was given."""

    exact_route: str | None = None
    """Route of the exact database's context: ``environment`` when it is
    Lean's exported statement, ``fallback`` when the exact route fell back to
    the parser."""

    @property
    def stratum(self) -> str:
        """Stratum label: class, and the input label or whether routes differ."""
        if self.input_status:
            return f"{self.klass}|{self.input_status}"
        return f"{self.klass}|{'differs' if self.context_differs else 'same'}"


@dataclass
class Frame:
    """The declarations a sample is drawn from."""

    members: list[Member]
    excluded: dict[str, int] = field(default_factory=dict)
    databases: dict[str, str] = field(default_factory=dict)
    """SHA-256 of each input database."""

    labels_sha256: str = ""
    """Digest of the input labels, when they were given."""

    @property
    def sha256(self) -> str:
        """Digest of the members and their strata."""
        return sha256_json([[m.name, m.module, m.stratum] for m in self.members])

    def by_name(self) -> dict[str, Member]:
        """Members by name."""
        return {member.name: member for member in self.members}

    def input_counts(self) -> dict[str, int]:
        """Members by input label, empty without labels."""
        return label_counts(m.input_status for m in self.members if m.input_status)


def build_frame(
    rows_by_input: Mapping[str, Sequence[Row]],
    frame_inputs: Sequence[str],
    reference_kinds: Mapping[str, str] | None = None,
    labels: InputLabels | None = None,
) -> Frame:
    """Intersect the inputs into the frame and classify its members.

    Args:
        rows_by_input: Rows of each input database, by input name.
        frame_inputs: Inputs a declaration must be stored in to be sampled.
        reference_kinds: Kind of every constant of the grading reference, by
            name; a declaration the reference lacks cannot be graded and is
            left out.
        labels: Parser-route input labels; a declaration outside the modules
            they cover is left out.

    Returns:
        The frame, with the number of declarations left out for each reason.
    """
    by_input = {
        key: {row.name: row for row in rows} for key, rows in rows_by_input.items()
    }
    order = [key for key in ("parser", "exact", "main") if key in by_input]
    candidates = set().union(*(set(rows) for rows in by_input.values()))
    excluded: Counter[str] = Counter()
    members = []
    for name in sorted(candidates):
        missing = [key for key in frame_inputs if name not in by_input[key]]
        rows = [by_input[key][name] for key in order if name in by_input[key]]
        status = labels.status(name, rows[0].module) if labels else ""
        reason = _exclusion(missing, name, reference_kinds, status)
        if reason:
            excluded[reason] += 1
            continue
        noted = next((row for row in rows if row.note), rows[0])
        kind = reference_kinds.get(name) if reference_kinds else None
        exact = by_input.get("exact", {}).get(name)
        klass = classify(noted, kind)
        differs = _differs(by_input, name)
        route = exact.route if exact else None
        label = status or ""
        members.append(Member(name, rows[0].module, klass, differs, label, route))
    frame = Frame(members, dict(sorted(excluded.items())))
    frame.labels_sha256 = labels.sha256 if labels else ""
    return frame


def _exclusion(
    missing: Sequence[str],
    name: str,
    reference_kinds: Mapping[str, str] | None,
    status: str | None,
) -> str | None:
    """Why a candidate is left out of the frame, or None."""
    if missing:
        return f"not in {missing[0]} database"
    if reference_kinds is not None and name not in reference_kinds:
        return "not in grading reference"
    if status is None:
        return "outside the input comparison"
    return None


def _differs(by_input: Mapping[str, Mapping[str, Row]], name: str) -> bool:
    """Whether the parser and exact routes show a declaration differently."""
    if "parser" not in by_input or "exact" not in by_input:
        return False
    parser, exact = by_input["parser"].get(name), by_input["exact"].get(name)
    return (
        parser is not None
        and exact is not None
        and _normalized(parser) != _normalized(exact)
    )


def database_digests(databases: Mapping[str, Path]) -> dict[str, str]:
    """SHA-256 of each input database file."""
    return {key: sha256_file(path) for key, path in sorted(databases.items())}


def context_targets(
    rows: Sequence[Row], names: Collection[str], group_size: int
) -> list[str]:
    """Return the production request groups that contain the given names.

    Production describes a module's declarations in file order, in groups of
    ``group_size`` counted from the module's first declaration. A sampled
    declaration is generated inside its own group so that it sees the same
    request as in a full run.

    Args:
        rows: Rows of one input database, in file order.
        names: Declarations to cover.
        group_size: Declarations per request.

    Returns:
        Every declaration of every group that holds one of ``names``, in file
        order.
    """
    wanted = set(names)
    targets: list[str] = []
    module_rows: list[Row] = []
    for index, row in enumerate(rows):
        module_rows.append(row)
        last = index + 1 == len(rows) or rows[index + 1].module != row.module
        if not last:
            continue
        for start in range(0, len(module_rows), group_size):
            group = [r.name for r in module_rows[start : start + group_size]]
            if wanted.intersection(group):
                targets.extend(group)
        module_rows = []
    return targets


def module_targets(rows: Sequence[Row], modules: Collection[str]) -> list[str]:
    """Return every declaration of the given modules, in file order."""
    chosen = set(modules)
    return [row.name for row in rows if row.module in chosen]
