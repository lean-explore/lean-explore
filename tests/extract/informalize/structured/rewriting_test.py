"""Tests for writing, checking and repairing one description."""

import pytest

from lean_explore.extract.informalize.structured.material import Material
from lean_explore.extract.informalize.structured.rewriting import (
    Models,
    Outcome,
    rewrite,
)
from lean_explore.extract.informalize.structured.rows import split_rows
from tests.extract.informalize.structured.helpers import (
    DESCRIPTION,
    DRAFT,
    FAULT,
    REWRITTEN,
    FakeRewriter,
)

CODE = "theorem Orbit.dense (X : Type) (h : Minimal T) : Dense (orbit T)"
MATERIAL = Material(
    "Orbit.dense", DESCRIPTION, CODE, CODE, split_rows(CODE), "Lean code"
)


async def run(**answers) -> tuple[Outcome, str | None, FakeRewriter]:
    """Rewrite the description with a model that gives these answers."""
    model = FakeRewriter(**answers)
    outcome, entry = await rewrite(Models(model, model), MATERIAL)
    return outcome, entry and entry.as_markdown(), model


async def test_a_draft_without_faults_is_taken():
    """One request writes, one compares and one checks."""
    outcome, text, model = await run()
    assert (outcome, text) == (Outcome.REWRITTEN, REWRITTEN)
    assert sorted(model.asked) == ["check", "compare", "write"]


async def test_a_repaired_draft_is_checked_again():
    """The second check sees the corrected text, and the comparison is not made."""
    repaired = DRAFT.replace("is minimal.", "has only dense orbits.")
    outcome, text, model = await run(check=[FAULT, "NONE"], repair=[repaired])
    assert outcome is Outcome.REWRITTEN
    assert text == REWRITTEN.replace("is minimal.", "has only dense orbits.")
    assert model.asked.count("check") == 2 and model.asked.count("compare") == 1
    (repair,) = [prompt for kind, prompt in model.prompts if kind == "repair"]
    assert FAULT in repair and "R1 :: $X$ is a compact metric space" in repair


async def test_a_fault_that_the_writer_refutes_ends_the_checks():
    """Many findings are mistaken; the writer looks at the code itself."""
    outcome, text, model = await run(check=[FAULT], repair=["mistaken\n<same/>"])
    assert (outcome, text) == (Outcome.REWRITTEN, REWRITTEN)
    assert model.asked.count("check") == 1


async def test_an_unsettled_description_stays():
    """After the last repair a fault that is still found decides."""
    outcome, text, model = await run(check=[FAULT], repair=[DRAFT])
    assert (outcome, text) == (Outcome.UNSETTLED, None)
    assert model.asked.count("repair") == 2 and model.asked.count("check") == 3


@pytest.mark.parametrize("kind", ["write", "check", "compare", "repair"])
@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (None, Outcome.UNANSWERED),
        ("I cannot do the same for none of these.", Outcome.UNSETTLED),
        ("Kind | Words\n| - | - | - | - |", Outcome.UNSETTLED),
    ],
)
async def test_an_answer_that_cannot_be_read_is_no_approval(kind, answer, outcome):
    """Each request is repeated, and then the paragraph stays."""
    answers = {"check": [FAULT], kind: [answer]}
    ended, text, model = await run(**answers)
    assert (ended, text) == (outcome, None)
    assert model.asked.count(kind) == 3


async def test_a_repair_that_breaks_off_is_no_refutation():
    """Only the whole tag says that every finding is mistaken."""
    outcome, _, _ = await run(check=[FAULT], repair=["mistaken\n<same"])
    assert outcome is Outcome.UNSETTLED


async def test_an_answer_in_the_wrong_form_is_asked_for_again():
    """The next one counts."""
    outcome, text, model = await run(
        check=["Let me look.", FAULT, "NONE."], repair=["All mistaken.", DRAFT]
    )
    assert (outcome, text) == (Outcome.REWRITTEN, REWRITTEN)
    assert model.asked.count("check") == 3 and model.asked.count("repair") == 2


async def test_a_request_that_fails_is_left_to_its_client_to_repeat():
    """Repeating it here too would multiply the attempts in an outage."""

    class Down(FakeRewriter):
        async def generate(self, prompt):
            await super().generate(prompt)
            raise TimeoutError

    model = Down()
    outcome, _ = await rewrite(Models(model, model), MATERIAL)
    assert outcome is Outcome.UNANSWERED and model.asked == ["write"]


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [("<entry 1><keep/></entry>", Outcome.KEPT), (None, Outcome.UNANSWERED)],
)
async def test_a_description_can_stay_as_it_is(answer, outcome):
    """The model keeps it, or never answers."""
    assert (await run(write=[answer]))[:2] == (outcome, None)
