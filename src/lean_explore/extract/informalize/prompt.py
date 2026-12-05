"""Assemble the prompt that asks a model to describe declarations.

A prompt is the fixed instructions, an output format that depends on how many
declarations are asked for, the definitions of the terms they use, and one
block per declaration. Several declarations in one request share the
instructions and the term definitions, which is most of what a request
costs; each is still described from its own block only.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from lean_explore.extract.informalize.terms import Term

INSTRUCTIONS_PATH = Path(__file__).parent / "instructions.txt"
"""The rules every request starts with."""

SINGLE_FORMAT = (
    "- Output one paragraph that begins with a short name for the result in "
    "bold followed by a period, then the full statement, for example: "
    "**Associativity of addition.** For all natural numbers $a$, $b$, $c$, ... "
    'Do not write the words "Title" or "Statement". Output only this paragraph.'
)
"""Output format when one declaration is asked for."""

GROUP_FORMAT = (
    "- Several declarations follow. Each is an independent task: describe each "
    "from its own block only, and do not carry assumptions or notation from "
    "one to another.\n"
    "- For each, write one paragraph that begins with a short name for the "
    "result in bold followed by a period, then the full statement, for "
    "example: **Associativity of addition.** For all natural numbers $a$, "
    "$b$, $c$, ...\n"
    "- Output a single JSON object and nothing else. Its keys are exactly the "
    "declaration names given, each once, and each value is that declaration's "
    "paragraph as a string."
)
"""Output format when several declarations are asked for."""


@dataclass(frozen=True)
class PromptDeclaration:
    """What a prompt shows for one declaration."""

    name: str
    statement: str
    """The statement with its scope, or the source up to the proof."""

    note: str | None = None
    """How the declaration differs from the statement shown, if it does."""


@cache
def instructions() -> str:
    """Return the fixed instructions."""
    return INSTRUCTIONS_PATH.read_text(encoding="utf-8").strip()


def _declaration_block(declaration: PromptDeclaration) -> str:
    """Write one declaration's part of a prompt."""
    lines = [f"Declaration name: {declaration.name}"]
    if declaration.note:
        lines.append(f"Requested declaration: {declaration.note}")
    lines.append(f"Declaration:\n```lean\n{declaration.statement}\n```")
    return "\n".join(lines)


def _terms_block(terms: Sequence[Term]) -> str:
    """Write the definitions of the terms a request uses."""
    if not terms:
        return "Terms used (their Lean definitions):\n(none needed)"
    definitions = "\n\n".join(f"-- {term.name}\n{term.definition}" for term in terms)
    return f"Terms used (their Lean definitions):\n```lean\n{definitions}\n```"


def render_prompt(
    declarations: Sequence[PromptDeclaration], terms: Sequence[Term]
) -> str:
    """Write the prompt for one request.

    Args:
        declarations: The declarations to describe, at least one.
        terms: Definitions of the terms they use.

    Returns:
        The prompt. With one declaration the model is asked for a paragraph;
        with several, for a JSON object from declaration name to paragraph.
    """
    grouped = len(declarations) > 1
    rules = instructions()
    if grouped:
        rules = rules.replace(
            "the Lean declaration below", "each Lean declaration below"
        )
    blocks = [
        ("### " if grouped else "") + _declaration_block(declaration)
        for declaration in declarations
    ]
    return "\n\n".join(
        [f"{rules}\n{GROUP_FORMAT if grouped else SINGLE_FORMAT}", _terms_block(terms)]
        + blocks
    )
