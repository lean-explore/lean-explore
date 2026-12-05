"""Write out what each declaration states, with the scope it relies on.

A language model that describes a declaration needs its whole statement. The
declaration's own source leaves part of it out: the section variables it uses
and the hypotheses that ``include`` adds are written elsewhere in the file.
Shown only ``theorem foo : a * b = b * a``, a model has to guess what ``a``
and ``b`` are.

For every declaration of a package this module writes a statement context:
the namespace and the opened namespaces, a ``variable`` line with exactly the
section variables the declaration uses, then the declaration up to its proof.
A declaration that the source does not state itself (an alias, or a constant
an attribute such as ``to_additive`` generates) gets the statement it comes
from and a sentence saying how it differs.

Which variables a declaration uses is decided on the text, following Lean's
rule: a variable is used when the statement mentions it, when a used variable
mentions it, when ``include`` names it, or when it is an instance all of whose
variables are used; ``omit`` removes it. For a definition the body counts as
part of the statement. Assumptions that Lean adds only after resolving
instances cannot be seen without elaborating and are left out. A name bound
inside the statement (``∀ i``, ``fun i ↦``, ``∑ i ∈ s``) is not a mention of
the section variable of the same name.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from lean_explore.extract.source.generated_notes import generated_note
from lean_explore.extract.source.scope import (
    CLOSING,
    OPENING,
    Binder,
    ScopeSnapshot,
    binder_groups,
    mask_strings,
    normalize,
    scopes_at_declarations,
    split_binder,
)

_PROVED_KINDS = frozenset({"theorem", "lemma"})
"""Declaration kinds whose body is a proof and not part of the statement."""

_MAX_STATEMENT_CHARACTERS = 6000
"""A longer definition body is cut; the model is told so by the ellipsis."""

_IDENTIFIER = re.compile(r"[^\W\d][\w'!?.]*")

_ALIAS = re.compile(r"\balias\s+(?:⟨(?P<pair>[^⟩]*)⟩|\S+)\s*:=\s*(?P<target>\S+)")

_PLAIN_OPEN = re.compile(r"open(?: scoped)?((?: [^\s()]+)+)$")
"""``open A B`` and ``open scoped A``; forms that select or hide names are not
used to look up an alias target."""

_MAX_ALIAS_CHAIN = 8

_BINDER_NOTATION = re.compile(r"∀|∃!?|\bfun\b|λ|∑|∏|⨆|⨅|⋃|⋂|Π|Σ")
"""Notation after which the names up to a comma or an arrow are bound."""


@dataclass(frozen=True)
class StatementContext:
    """What one declaration states, as shown to a language model."""

    statement: str
    """Namespace, opened namespaces, used section variables and statement."""

    note: str | None = None
    """How the declaration differs from the statement, when the statement is
    that of the declaration it is an alias of or is generated from."""


def mentioned_names(text: str) -> set[str]:
    """Collect the identifiers a piece of Lean source mentions.

    Args:
        text: Lean source.

    Returns:
        Every identifier outside string literals, and for a dotted one such
        as ``e.symm`` also its first component, since that is the variable a
        field is accessed on.
    """
    names: set[str] = set()
    for match in _IDENTIFIER.findall(mask_strings(text)):
        identifier = match.rstrip(".")
        names.add(identifier)
        names.add(identifier.split(".")[0])
    return names


def locally_bound_names(text: str) -> set[str]:
    """Collect the names that binder notation binds inside a term.

    Args:
        text: A Lean term, such as the type of a theorem.

    Returns:
        The names introduced after ``∀``, ``∃``, ``fun``, ``∑`` and the like,
        written bare (``∀ i j,``) or in binder brackets (``∀ (i : ι),``). A
        type ascription such as ``(n : Nat)`` elsewhere in the term binds
        nothing.
    """
    masked = mask_strings(text)
    bound: set[str] = set()
    for match in _BINDER_NOTATION.finditer(masked):
        position = match.end()
        while position < len(masked):
            character = masked[position]
            if character.isspace():
                position += 1
            elif character in OPENING:
                groups = binder_groups(text[position:])
                if not groups:
                    break
                bound.update(split_binder(groups[0][1])[0])
                position += len(groups[0][1]) + 2
            else:
                name = _IDENTIFIER.match(masked, position)
                if name is None:
                    break
                bound.add(name[0].rstrip("."))
                position = name.end()
    return bound


def _split_signature(signature: str) -> tuple[str, str]:
    """Separate a signature's binders from the type after its colon."""
    depth = 0
    for position, character in enumerate(mask_strings(signature)):
        if character in OPENING:
            depth += 1
        elif character in CLOSING:
            depth -= 1
        elif character == ":" and depth == 0:
            if signature[position + 1 : position + 2] == "=":
                return signature[:position], ""
            return signature[:position], signature[position + 1 :]
    return signature, ""


def _statement_mentions(signature: str, body: str) -> set[str]:
    """Collect the outside names a declaration mentions.

    A declaration's own binders hide section variables of the same name, but
    only from where they are bound: in ``(p : p → Prop)`` the type still
    mentions the section's ``p``, and so does a type ascription such as
    ``(n : Nat)`` after the colon, which binds nothing. Names that binder
    notation introduces inside the statement are not mentions either.

    Args:
        signature: The declaration up to its body.
        body: What follows the signature and counts as part of the statement:
            the body of a definition, nothing for a theorem.

    Returns:
        The names mentioned that the declaration does not bind itself.
    """
    binders, type_text = _split_signature(signature)
    mentioned: set[str] = set()
    bound: set[str] = set()
    for _, inner in binder_groups(binders):
        names, binder_type = split_binder(inner)
        mentioned |= mentioned_names(binder_type) - bound
        bound.update(names)
    rest = f"{type_text} {body}"
    mentioned |= mentioned_names(rest) - bound - locally_bound_names(rest)
    return mentioned


def _is_omitted(binder: Binder, scope: ScopeSnapshot) -> bool:
    """Whether ``omit`` removes an instance, by its name or by its type."""
    return bool(set(binder.names) & scope.omitted) or (
        normalize(binder.type) in scope.omitted_instances
    )


def used_binders(
    scope: ScopeSnapshot, signature: str, body: str, is_proved: bool
) -> list[Binder]:
    """Select the section variables that a declaration uses.

    Args:
        scope: The scope in force at the declaration.
        signature: The declaration up to its body.
        body: The whole declaration; searched for a definition only.
        is_proved: Whether the body is a proof, which uses no variable that
            the statement does not.

    Returns:
        The used variables in the order the file declares them, each with
        only its used names.
    """
    binders = scope.binders
    variables = {name for binder in binders for name in binder.names}
    rest = (
        ""
        if is_proved
        else body[len(signature) :]
        if body.startswith(signature)
        else body
    )
    used = _statement_mentions(signature, rest) & variables
    used |= scope.included & variables
    instances: set[int] = set()
    changed = True
    while changed:
        changed = False
        for position, binder in enumerate(binders):
            needs = mentioned_names(binder.type) & variables
            if binder.is_instance:
                # Lean adds an instance once everything it mentions is used,
                # which is at once for an instance about no variable.
                wanted = bool(set(binder.names) & used) or needs <= used
                if (
                    position not in instances
                    and wanted
                    and not _is_omitted(binder, scope)
                ):
                    instances.add(position)
                    used |= needs | set(binder.names)
                    changed = True
            elif set(binder.names) & used and not needs <= used:
                used |= needs
                changed = True
    return _select(binders, used - scope.omitted, instances)


def _select(binders: list[Binder], used: set[str], instances: set[int]) -> list[Binder]:
    """Keep the used names of each binder and the chosen instances."""
    selected = []
    for position, binder in enumerate(binders):
        if binder.is_instance:
            if position in instances:
                selected.append(binder)
            continue
        names = [name for name in binder.names if name in used]
        if names:
            selected.append(Binder(names, binder.type, binder.bracket))
    return selected


def _shown_source(declaration: dict[str, Any], is_proved: bool) -> str:
    """Return the part of a declaration that states it, with its docstring."""
    text = declaration.get("text") or ""
    shown = (declaration.get("signature_text") or text) if is_proved else text
    doc_comment = (declaration.get("doc_text") or "").strip()
    if doc_comment and doc_comment not in shown:
        shown = f"{doc_comment}\n{shown}"
    if len(shown) > _MAX_STATEMENT_CHARACTERS:
        shown = shown[:_MAX_STATEMENT_CHARACTERS] + " …"
    return shown


def resolved_statement(declaration: dict[str, Any], scope: ScopeSnapshot) -> str:
    """Write a declaration's statement together with the scope it uses.

    Args:
        declaration: A declaration as ``lean_source_parser`` reports it, with
            its text.
        scope: The scope in force where it is declared.

    Returns:
        The namespace, the opened namespaces, a ``variable`` line with the
        section variables the declaration uses, and the declaration up to its
        proof.
    """
    is_proved = declaration["kind"] in _PROVED_KINDS
    text = declaration.get("text") or ""
    signature = declaration.get("signature_text") or text
    variables = used_binders(scope, signature, text, is_proved)
    lines = []
    if scope.namespace:
        lines.append(f"namespace {scope.namespace}")
    lines.extend(scope.opens)
    if variables:
        lines.append("variable " + " ".join(binder.render() for binder in variables))
    lines.append(_shown_source(declaration, is_proved))
    return "\n".join(lines)


def _scope_for(
    scopes: dict[int, ScopeSnapshot], declaration: dict[str, Any]
) -> ScopeSnapshot:
    """Find the scope at the command a declaration belongs to."""
    start = declaration["range"][0]
    earlier = [offset for offset in scopes if offset <= start]
    if earlier:
        return scopes[max(earlier)]
    return ScopeSnapshot("", [], [], frozenset(), frozenset())


@dataclass(frozen=True)
class _Written:
    """A declaration the source states itself, with where it stands."""

    declaration: dict[str, Any]
    scope: ScopeSnapshot
    statement: str


def _alias_note(name: str, written: _Written, target: str) -> str:
    """Explain an alias of another declaration."""
    match = _ALIAS.search(written.declaration.get("text") or "")
    pair = match["pair"] if match else None
    if pair is None:
        return f"`{name}` is another name for `{target}`, the declaration shown."
    members = [member.strip() for member in pair.split(",")]
    short = name.rsplit(".", 1)[-1]
    reverse = len(members) > 1 and members[1] == short and members[0] != short
    direction = (
        "the reverse implication, from its right-hand side to its left-hand side"
        if reverse
        else "the forward implication, from its left-hand side to its right-hand side"
    )
    return (
        f"`{name}` is one direction of the equivalence `{target}`, the "
        f"declaration shown: {direction}."
    )


def _opened_namespaces(scope: ScopeSnapshot) -> list[str]:
    """Namespaces that plain ``open`` commands of a scope open."""
    opened: list[str] = []
    for command in scope.opens:
        match = _PLAIN_OPEN.match(command)
        if match:
            opened.extend(match[1].split())
    return opened


def _lookup(
    written_name: str, scope: ScopeSnapshot, known: dict[str, Any]
) -> str | None:
    """Resolve a name as Lean looks it up from a scope.

    The enclosing namespaces are tried from the innermost outwards, then the
    opened namespaces; ``_root_.`` names the root namespace directly.
    """
    if written_name.startswith("_root_."):
        name = written_name.removeprefix("_root_.")
        return name if name in known else None
    parts = scope.namespace.split(".") if scope.namespace else []
    prefixes = [".".join(parts[:depth]) for depth in range(len(parts), 0, -1)]
    for prefix in [*prefixes, "", *_opened_namespaces(scope)]:
        candidate = f"{prefix}.{written_name}" if prefix else written_name
        if candidate in known:
            return candidate
    return None


def _alias_target(written: _Written, by_name: dict[str, _Written]) -> str | None:
    """Find the declaration an alias stands for, following alias chains."""
    target = None
    current = written
    for _ in range(_MAX_ALIAS_CHAIN):
        match = _ALIAS.search(current.declaration.get("text") or "")
        if current.declaration["kind"] != "alias" or match is None:
            break
        found = _lookup(match["target"], current.scope, by_name)
        if found is None or by_name[found] is written:
            break
        target, current = found, by_name[found]
    return target


def _file_written(
    parser: ModuleType, path: Path, declarations: list[dict[str, Any]]
) -> dict[int, _Written]:
    """Resolve the statement of each declaration written in one file.

    Returns:
        Every declaration that the source states itself, named or not, by
        its index in the file.
    """
    source = path.read_bytes()
    scopes = scopes_at_declarations(
        parser.commands(source.decode("utf-8", "replace")), source
    )
    written = {}
    for declaration in declarations:
        if not declaration["generated"]:
            scope = _scope_for(scopes, declaration)
            written[declaration["index"]] = _Written(
                declaration, scope, resolved_statement(declaration, scope)
            )
    return written


def _context(
    declaration: dict[str, Any],
    written: dict[int, _Written],
    by_name: dict[str, _Written],
) -> StatementContext | None:
    """Write the statement context of one named declaration."""
    name = declaration["name"]
    if declaration["generated"]:
        parent = written.get(declaration["parent"])
        if parent is None:
            return None
        note = generated_note(name, declaration["origin"], parent.declaration["name"])
        return StatementContext(parent.statement, note)
    own = written[declaration["index"]]
    target = _alias_target(own, by_name)
    if target is not None:
        return StatementContext(
            by_name[target].statement, _alias_note(name, own, target)
        )
    return StatementContext(own.statement)


def statement_contexts(
    parser: ModuleType, paths: list[Path], parsed: list[list[dict[str, Any]]]
) -> list[dict[int, StatementContext]]:
    """Write the statement context of every declaration of a package.

    Args:
        parser: The ``lean_source_parser`` module.
        paths: The package's source files.
        parsed: The declarations of each file, as ``parse_files`` returns them
            with ``text=True``, in the order of ``paths``.

    Returns:
        For each file, the statement context of each named declaration by its
        index in the file. Contexts are kept by position and not by name, so
        that two declarations with one name each keep their own. A generated
        constant whose parent is missing has none.
    """
    written = [
        _file_written(parser, path, declarations)
        for path, declarations in zip(paths, parsed, strict=True)
    ]
    by_name: dict[str, _Written] = {}
    for in_file in written:
        for entry in in_file.values():
            name = entry.declaration["name"]
            # A private declaration cannot be an alias target in another file.
            if name and "private" not in entry.declaration.get("modifiers", ()):
                by_name.setdefault(name, entry)
    contexts = []
    for in_file, declarations in zip(written, parsed, strict=True):
        file_contexts = {}
        for declaration in declarations:
            if declaration["name"]:
                context = _context(declaration, in_file, by_name)
                if context is not None:
                    file_contexts[declaration["index"]] = context
        contexts.append(file_contexts)
    return contexts
