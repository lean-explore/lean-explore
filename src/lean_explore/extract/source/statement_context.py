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
instances cannot be seen without elaborating and are left out.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from lean_explore.extract.source.scope import (
    Binder,
    ScopeSnapshot,
    binder_groups,
    scopes_at_declarations,
    split_binder,
)

_PROVED_KINDS = frozenset({"theorem", "lemma"})
"""Declaration kinds whose body is a proof and not part of the statement."""

_MAX_STATEMENT_CHARACTERS = 6000
"""A longer definition body is cut; the model is told so by the ellipsis."""

_IDENTIFIER = re.compile(r"[^\W\d][\w'!?.]*")

_ALIAS_TARGET = re.compile(r"\balias\s+(?:⟨[^⟩]*⟩|\S+)\s*:=\s*(\S+)")

_ORIGIN_NOTES = {
    "to_additive": (
        "its additive version: the same statement with every multiplicative "
        "notion replaced by the additive one (product by sum, 1 by 0, inverse "
        "by negation, power by scalar multiple, group by additive group)"
    ),
    "to_dual": (
        "its order dual: the same statement with the order reversed (≤ by ≥, "
        "supremum by infimum, top by bottom, upper by lower, max by min)"
    ),
    "reassoc": (
        "its reassociated form: for an equation f ≫ g = h between morphisms, "
        "the statement that f ≫ (g ≫ k) = h ≫ k for every further morphism k "
        "out of the common target"
    ),
    "elementwise": (
        "its elementwise form: the equation between morphisms applied to an "
        "arbitrary element"
    ),
    "simps": (
        "a simp lemma stating what one projection or component of the defined "
        "object equals, obtained by unfolding the definition"
    ),
    "ext": (
        "an extensionality lemma for the structure: two of its elements are "
        "equal when their fields or values agree; the `_iff` form states the "
        "equivalence"
    ),
    "mk_iff": (
        "the lemma stating that the structure or inductive proposition holds "
        "if and only if its fields or constructor conditions hold"
    ),
    "to_fun": (
        "the same statement written with functions applied to arguments "
        "instead of as an equation of functions"
    ),
}
"""What each generating attribute does to the statement it is written on."""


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
        Every identifier, and for a dotted one such as ``e.symm`` also its
        first component, since that is the variable a field is accessed on.
    """
    names: set[str] = set()
    for match in _IDENTIFIER.findall(text):
        identifier = match.rstrip(".")
        names.add(identifier)
        names.add(identifier.split(".")[0])
    return names


def _own_binder_names(signature: str) -> set[str]:
    """Names a declaration binds itself, which hide section variables.

    Only a bracketed group with a colon binds names: ``(a : α)`` binds ``a``,
    while ``(f a)`` in the statement is a term and binds nothing.
    """
    names: set[str] = set()
    for _, inner in binder_groups(signature.split(":=")[0]):
        names.update(split_binder(inner)[0])
    return names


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
    mentioned = mentioned_names(signature if is_proved else body)
    used = (mentioned - _own_binder_names(signature)) & variables
    used |= scope.included & variables
    instances: set[int] = set()
    changed = True
    while changed:
        changed = False
        for position, binder in enumerate(binders):
            needs = mentioned_names(binder.type) & variables
            if binder.is_instance:
                named = bool(set(binder.names) & used)
                if position not in instances and (named or (needs and needs <= used)):
                    instances.add(position)
                    used |= needs | set(binder.names)
                    changed = True
            elif set(binder.names) & used and not needs <= used:
                used |= needs
                changed = True
    used -= scope.omitted
    return _select(binders, used, instances)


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


def _alias_note(name: str, text: str, target: str) -> str:
    """Explain an alias of another declaration."""
    if "⟨" in text:
        return (
            f"`{name}` is one direction of the equivalence `{target}`, the "
            "declaration shown: the forward implication if its name is written "
            "first in the alias pattern, the reverse implication if it is "
            "second."
        )
    return f"`{name}` is another name for `{target}`, the declaration shown."


def _generated_note(name: str, origin: str | None, parent: str) -> str:
    """Explain a constant that an attribute generates from another."""
    note = f"`{name}` is not written in the source. It is generated from `{parent}`"
    detail = _ORIGIN_NOTES.get((origin or "").rstrip("!"))
    if not origin:
        return f"{note}, the declaration shown."
    if detail is None:
        return f"{note}, the declaration shown, by the attribute `{origin}`."
    return f"{note}, the declaration shown, by the attribute `{origin}`: {detail}."


def _alias_target(
    declaration: dict[str, Any], namespace: str, statements: dict[str, str]
) -> str | None:
    """Resolve the declaration an alias points to, if it is known."""
    match = _ALIAS_TARGET.search(declaration.get("text") or "")
    if match is None:
        return None
    written = match.group(1)
    parts = namespace.split(".") if namespace else []
    # The innermost enclosing namespace wins, as in Lean's name lookup.
    for depth in range(len(parts), -1, -1):
        candidate = ".".join([*parts[:depth], written])
        if candidate in statements and candidate != declaration["name"]:
            return candidate
    return None


def _file_statements(
    parser: ModuleType, path: Path, declarations: list[dict[str, Any]]
) -> dict[int, tuple[str, str]]:
    """Resolve the statement of each declaration written in one file.

    Returns:
        The namespace and the resolved statement of every named declaration
        that the source states itself, by its index in the file.
    """
    source = path.read_bytes()
    scopes = scopes_at_declarations(
        parser.commands(source.decode("utf-8", "replace")), source
    )
    resolved = {}
    for declaration in declarations:
        if declaration["name"] and not declaration["generated"]:
            scope = _scope_for(scopes, declaration)
            resolved[declaration["index"]] = (
                scope.namespace,
                resolved_statement(declaration, scope),
            )
    return resolved


def _context(
    declaration: dict[str, Any],
    own: dict[int, tuple[str, str]],
    by_index: dict[int, dict[str, Any]],
    statements: dict[str, str],
) -> StatementContext | None:
    """Write the statement context of one declaration."""
    name = declaration["name"]
    if declaration["generated"]:
        parent = by_index.get(declaration["parent"])
        if parent is None or parent["index"] not in own:
            return None
        note = _generated_note(name, declaration["origin"], parent["name"])
        return StatementContext(own[parent["index"]][1], note)
    namespace, statement = own[declaration["index"]]
    if declaration["kind"] == "alias":
        target = _alias_target(declaration, namespace, statements)
        if target is not None:
            note = _alias_note(name, declaration.get("text") or "", target)
            return StatementContext(statements[target], note)
    return StatementContext(statement)


def statement_contexts(
    parser: ModuleType, paths: list[Path], parsed: list[list[dict[str, Any]]]
) -> dict[str, StatementContext]:
    """Write the statement context of every declaration of a package.

    Args:
        parser: The ``lean_source_parser`` module.
        paths: The package's source files.
        parsed: The declarations of each file, as ``parse_files`` returns them
            with ``text=True``, in the order of ``paths``.

    Returns:
        The statement context of each named declaration, by name. A name
        declared twice keeps its first declaration, and a generated constant
        whose parent is unnamed has none.
    """
    resolved = [
        _file_statements(parser, path, declarations)
        for path, declarations in zip(paths, parsed, strict=True)
    ]
    statements: dict[str, str] = {}
    for own, declarations in zip(resolved, parsed, strict=True):
        for declaration in declarations:
            if declaration["index"] in own:
                statements.setdefault(declaration["name"], own[declaration["index"]][1])
    contexts: dict[str, StatementContext] = {}
    for own, declarations in zip(resolved, parsed, strict=True):
        by_index = {declaration["index"]: declaration for declaration in declarations}
        for declaration in declarations:
            if not declaration["name"] or declaration["name"] in contexts:
                continue
            context = _context(declaration, own, by_index, statements)
            if context is not None:
                contexts[declaration["name"]] = context
    return contexts
