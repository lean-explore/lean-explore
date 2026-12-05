"""Tests for assembling informalization prompts."""

from lean_explore.extract.informalize import prompt as prompt_module
from lean_explore.extract.informalize.prompt import (
    GROUP_FORMAT,
    SINGLE_FORMAT,
    PromptDeclaration,
    input_fingerprint,
    instructions,
    render_prompt,
)
from lean_explore.extract.informalize.terms import Term

FOO = PromptDeclaration("Foo", "variable [Group G]\ntheorem Foo : True")
BAR = PromptDeclaration(
    "Bar", "def Bar := 0", note="`Bar` is generated from `Foo`.", terms=("Group",)
)
TERM = Term("Group", "class Group (G : Type) where")


def test_single_declaration_prompt():
    """One declaration is asked for as a paragraph, with its block last."""
    prompt = render_prompt([FOO], [TERM])

    assert prompt.startswith(instructions())
    assert SINGLE_FORMAT in prompt
    assert GROUP_FORMAT not in prompt
    assert "```lean\n-- Group\nclass Group (G : Type) where\n```" in prompt
    assert prompt.endswith(
        "Declaration name: Foo\nDeclaration:\n"
        "```lean\nvariable [Group G]\ntheorem Foo : True\n```"
    )


def test_grouped_prompt_asks_for_a_json_object():
    """Several declarations get the grouped format and a heading each."""
    prompt = render_prompt([FOO, BAR], [TERM])

    assert GROUP_FORMAT in prompt
    assert SINGLE_FORMAT not in prompt
    assert prompt.startswith("Translate each Lean declaration below")
    assert "### Declaration name: Foo\n" in prompt
    assert "### Declaration name: Bar\n" in prompt
    assert prompt.count("-- Group") == 1
    assert prompt.count("Terms it uses:") == 1
    assert (
        "Requested declaration: `Bar` is generated from `Foo`.\n"
        "Terms it uses: Group\nDeclaration:"
    ) in prompt


def test_note_is_written_between_name_and_declaration():
    """A note tells the model which declaration is asked for."""
    prompt = render_prompt([BAR], [])

    assert (
        "Declaration name: Bar\n"
        "Requested declaration: `Bar` is generated from `Foo`.\n"
        "Declaration:\n```lean\ndef Bar := 0\n```"
    ) in prompt
    assert "Terms it uses" not in prompt


def test_no_terms_is_stated():
    """A request without terms says so instead of leaving a gap."""
    assert "Terms used (their Lean definitions):\n(none needed)" in render_prompt(
        [FOO], []
    )


class TestInputFingerprint:
    """Tests for the digest of what the model is shown."""

    def test_same_inputs_same_fingerprint(self):
        """The name is not part of it; the statement, note and terms are."""
        renamed = PromptDeclaration("Other", FOO.statement)

        assert input_fingerprint(FOO, [TERM]) == input_fingerprint(renamed, [TERM])
        assert len(input_fingerprint(FOO, [TERM])) == 64

    def test_any_shown_input_changes_it(self, monkeypatch):
        """Statement, note, a term's definition and the version all count."""
        base = input_fingerprint(FOO, [TERM])
        changed = [
            input_fingerprint(PromptDeclaration("Foo", "theorem Foo : False"), [TERM]),
            input_fingerprint(PromptDeclaration("Foo", FOO.statement, "Note."), [TERM]),
            input_fingerprint(FOO, [Term("Group", "class Group (G : Type*) where")]),
            input_fingerprint(FOO, []),
        ]
        monkeypatch.setattr(prompt_module, "PROMPT_VERSION", "next")
        changed.append(input_fingerprint(FOO, [TERM]))

        assert len({base, *changed}) == 6
