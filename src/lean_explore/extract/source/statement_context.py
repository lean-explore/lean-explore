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
instances cannot be seen without elaborating; those it may add are pointed out
in a comment, as is local notation (see ``scope_hints``). A name bound
inside the statement (``∀ i``, ``fun i ↦``, ``∑ i ∈ s``) is not a mention of
the section variable of the same name within the region that binds it.
"""

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from lean_explore.extract.source.aliases import (
    Lookup,
    Written,
    alias_note,
    alias_target,
)
from lean_explore.extract.source.free_names import free_names, mentioned_names
from lean_explore.extract.source.generated_notes import generated_note
from lean_explore.extract.source.lean_text import mask_strings
from lean_explore.extract.source.scope import (
    CLOSING,
    OPENING,
    Binder,
    ScopeSnapshot,
    binder_groups,
    scopes_at_declarations,
    split_binder,
)
from lean_explore.extract.source.scope_hints import scope_hints

_PROVED_KINDS = frozenset({"theorem", "lemma"})
"""Declaration kinds whose body is a proof and not part of the statement."""

_MAX_STATEMENT_CHARACTERS = 6000
"""A longer definition body is cut; the model is told so by the ellipsis."""


@dataclass(frozen=True)
class StatementContext:
    """What one declaration states, as shown to a language model."""

    statement: str
    """Namespace, opened namespaces, used section variables and statement."""

    note: str | None = None
    """How the declaration differs from the statement, when the statement is
    that of the declaration it is an alias of or is generated from."""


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
    notation introduces inside the statement are hidden only within the
    region it binds them in; see ``free_names``.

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
        mentioned |= free_names(binder_type, frozenset(bound))
        bound.update(names)
    # The type and the body are separate terms: a name the type binds, as in
    # `def f : ∀ n, T := … n …`, is not bound in the body.
    return (
        mentioned
        | free_names(type_text, frozenset(bound))
        | free_names(body, frozenset(bound))
    )


def _is_omitted(position: int, binder: Binder, scope: ScopeSnapshot) -> bool:
    """Whether ``omit`` removes an instance, by its name or by its type."""
    return position in scope.omitted_positions or bool(
        set(binder.names) & scope.omitted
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
                    and not _is_omitted(position, binder, scope)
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
        section variables the declaration uses, comments that point out what
        else it may rely on, and the declaration up to its proof.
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
    lines.extend(scope_hints(scope, variables, signature if is_proved else text))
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


def _file_written(
    parser: ModuleType, path: Path, declarations: list[dict[str, Any]], file: int
) -> dict[int, Written]:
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
            written[declaration["index"]] = Written(
                declaration, scope, resolved_statement(declaration, scope), None, file
            )
    return written


def _named(
    declarations: list[dict[str, Any]], written: dict[int, Written]
) -> dict[str, Written]:
    """Index a file's named declarations, the first of each name.

    A generated constant stands with the statement of the declaration it is
    generated from and a note saying how it differs.
    """
    named: dict[str, Written] = {}
    for declaration in declarations:
        name = declaration["name"]
        if not name:
            continue
        if not declaration["generated"]:
            named.setdefault(name, written[declaration["index"]])
            continue
        parent = written.get(declaration["parent"])
        if parent is not None:
            note = generated_note(
                name, declaration["origin"], parent.declaration["name"]
            )
            entry = Written(
                declaration, parent.scope, parent.statement, note, parent.file
            )
            named.setdefault(name, entry)
    return named


def _context(
    declaration: dict[str, Any], written: dict[int, Written], lookup: Lookup
) -> StatementContext | None:
    """Write the statement context of one named declaration."""
    name = declaration["name"]
    if declaration["generated"]:
        parent = written.get(declaration["parent"])
        if parent is None:
            return None
        note = generated_note(name, declaration["origin"], parent.declaration["name"])
        # `@[to_dual b] alias a := t`: the parent is an alias, and what it
        # states is the statement of `t`.
        stated, _ = alias_target(parent, lookup)
        if stated is None:
            return StatementContext(parent.statement, note)
        return StatementContext(
            stated.statement,
            f"{note} `{parent.declaration['name']}` is another name for "
            f"`{stated.declaration['name']}`, the declaration shown.",
        )
    own = written[declaration["index"]]
    target, reverse = alias_target(own, lookup)
    if target is None:
        return StatementContext(own.statement)
    note = alias_note(name, target.declaration["name"], reverse)
    if target.note:
        # The target is itself generated: say both steps.
        note = f"{note} {target.note}"
    return StatementContext(target.statement, note)


def statement_contexts(
    parser: ModuleType, paths: list[Path], parsed: list[list[dict[str, Any]]]
) -> list[dict[int, StatementContext]]:
    """Write the statement context of every declaration of a package.

    Args:
        parser: The ``lean_source_parser`` module.
        paths: The package's source files.
        parsed: The declarations of each file, as ``parse_files`` returns them
            with ``text=True`` and ``references=True``, in the order of
            ``paths``. The references give the target of each alias.

    Returns:
        For each file, the statement context of each named declaration by its
        index in the file. Contexts are kept by position and not by name, so
        that two declarations with one name each keep their own. A generated
        constant whose parent is missing has none.
    """
    written = [
        _file_written(parser, path, declarations, file)
        for file, (path, declarations) in enumerate(zip(paths, parsed, strict=True))
    ]
    named = [
        _named(declarations, in_file)
        for declarations, in_file in zip(parsed, written, strict=True)
    ]
    public: dict[str, Written] = {}
    for names in named:
        for name, entry in names.items():
            # A private declaration cannot be an alias target in another file.
            if "private" not in (entry.declaration.get("modifiers") or ()):
                public.setdefault(name, entry)

    def lookup(file: int, name: str) -> Written | None:
        return named[file].get(name) or public.get(name)

    contexts = []
    for in_file, declarations in zip(written, parsed, strict=True):
        file_contexts = {}
        for declaration in declarations:
            if declaration["name"]:
                context = _context(declaration, in_file, lookup)
                if context is not None:
                    file_contexts[declaration["index"]] = context
        contexts.append(file_contexts)
    return contexts
