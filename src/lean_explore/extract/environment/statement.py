"""Write what the model is shown for a constant whose statement Lean exported.

The signature Lean prints names every argument and assumption, section
variables and instance arguments included, with the declaration's own name in
full, so for a theorem it is the whole statement and needs no namespace, no
``open`` line and no ``variable`` line. A definition, instance, structure or
inductive type is also its body: what it is defined to be, its fields or its
constructors. That body is taken from the source when the declaration is
written there, under the ``namespace`` and ``open`` lines the source names in
it resolve through. A definition that an attribute generates has no source of
its own; it gets the value Lean elaborated, when that is short enough to have
been exported. Neither proofs nor attributes are shown.

For example::

    theorem Nat.cast_add {R : Type u_1} [AddMonoidWithOne R] (m n : ℕ) :
      (↑(m + n) : R) = (↑m : R) + (↑n : R)

    namespace SubgroupClass
    open Function
    /-- The natural group hom from a subgroup of group `G` to `G`. -/
    def SubgroupClass.subtype {G : Type u_1} [Group G] {S : Type u_2} (H : S)
      [SetLike S G] [SubgroupClass S G] : ↥H →* G
    where
      toFun := ((↑) : H → G); map_one' := rfl; map_mul' := fun _ _ => rfl
"""

from collections.abc import Sequence
from dataclasses import dataclass

from lean_explore.extract.environment.export import ExportedConstant

_KEYWORDS = {"projection": "def"}
"""Keyword shown for a kind that is not itself a Lean keyword; every other
kind is shown as its name (``theorem``, ``def``, ``instance``, ...)."""

_DEFINED_INFOS = frozenset({"definition", "inductive"})
"""Declarations whose body says what they are; a theorem's body is a proof,
and an opaque constant's or an axiom's body says nothing about it."""


@dataclass(frozen=True)
class SourceBody:
    """The body of a declaration as written, with the scope it is written in."""

    text: str
    """What follows the signature: ``:= …``, ``where …`` or ``| …``, with
    the indentation of its first line when it starts a line."""

    namespace: str = ""
    """The namespace the declaration is written in."""

    opens: Sequence[str] = ()
    """The ``open`` lines in effect, in order."""


def shows_body(constant: ExportedConstant) -> bool:
    """Whether a constant's body is part of what it states."""
    return constant.info in _DEFINED_INFOS


def _in_namespace(signature: str, name: str, namespace: str) -> str:
    """Write a signature as declared inside a namespace.

    Inside ``namespace A``, ``def A.f`` would declare ``A.A.f``, so the name
    is written relative to the namespace, or from ``_root_`` when it lies
    outside it.
    """
    if not signature.startswith(name):
        return f"_root_.{signature}"
    relative = name.removeprefix(f"{namespace}.")
    if relative == name:
        relative = f"_root_.{name}"
    return relative + signature.removeprefix(name)


def _indented(text: str, spaces: int = 2) -> str:
    """Indent every line of a text."""
    prefix = " " * spaces
    return "\n".join(prefix + line if line else line for line in text.splitlines())


def _heading(constant: ExportedConstant, namespace: str = "") -> str:
    """Write the keyword, the signature and the parents of a structure."""
    keyword = _KEYWORDS.get(constant.kind, constant.kind)
    signature = constant.signature or constant.name
    if namespace:
        signature = _in_namespace(signature, constant.name, namespace)
    heading = f"{keyword} {signature}"
    if constant.extends:
        heading += f"\n  extends {constant.extends}"
    return heading


def exact_statement(constant: ExportedConstant, body: SourceBody | None) -> str:
    """Write the statement shown for an exported constant.

    Args:
        constant: The constant, with its signature as Lean printed it.
        body: Its body as the source writes it, if the source declares it.

    Returns:
        The docstring, the keyword and signature, and, for a constant whose
        body says what it is, the source body under its ``namespace`` and
        ``open`` lines, or else the value Lean exported for it.
    """
    scope: list[str] = []
    namespace = ""
    tail = ""
    if shows_body(constant):
        if body is not None and body.text.strip():
            namespace = body.namespace
            scope = [f"namespace {namespace}"] if namespace else []
            scope.extend(body.opens)
            text = body.text.rstrip().lstrip("\r\n")
            tail = (" " if text.startswith(":=") else "\n") + text
        elif constant.value is not None and not constant.value_truncated:
            tail = f" :=\n{_indented(constant.value)}"
    if constant.docstring and constant.docstring.strip():
        scope.append(f"/-- {constant.docstring.strip()} -/")
    return "\n".join([*scope, _heading(constant, namespace) + tail])
