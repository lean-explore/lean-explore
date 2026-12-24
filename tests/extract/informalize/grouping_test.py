"""Tests for planning grouped requests and reading grouped answers."""

from dataclasses import dataclass

import pytest

from lean_explore.extract.informalize.grouping import parse_group_answer, plan_groups


@dataclass
class Item:
    """A declaration with a module, as plan_groups needs."""

    name: str
    module: str
    package: str | None = None


def _names(groups):
    return [[item.name for item in group] for group in groups]


class TestPlanGroups:
    """Tests for plan_groups."""

    def test_groups_stay_inside_one_module(self):
        """A module boundary ends a group even when it is not full."""
        items = [Item("a", "M"), Item("b", "M"), Item("c", "N")]

        assert _names(plan_groups(items, 8)) == [["a", "b"], ["c"]]

    def test_packages_with_one_module_name_are_not_grouped(self):
        """Text of one package is not in the prompt for another's declarations."""
        items = [Item("a", "Main", "one"), Item("b", "Main", "two")]

        assert _names(plan_groups(items, 8)) == [["a"], ["b"]]

    def test_module_is_split_at_the_group_size(self):
        """A module with more declarations than fit is cut in order."""
        items = [Item(str(i), "M") for i in range(5)]

        assert _names(plan_groups(items, 2)) == [["0", "1"], ["2", "3"], ["4"]]

    def test_group_size_one_gives_one_request_each(self):
        """Group size one reproduces a request per declaration."""
        items = [Item("a", "M"), Item("b", "M")]

        assert _names(plan_groups(items, 1)) == [["a"], ["b"]]

    def test_nothing_to_plan(self):
        """No declarations give no requests."""
        assert plan_groups([], 8) == []

    def test_group_size_must_be_positive(self):
        """A group size below one is rejected."""
        with pytest.raises(ValueError, match="at least 1"):
            plan_groups([Item("a", "M")], 0)


class TestParseGroupAnswer:
    """Tests for parse_group_answer."""

    def test_reads_requested_names(self):
        """Each requested name with a text value is returned trimmed."""
        answer = '{"Foo": "  **Foo.** Text.  ", "Bar": "**Bar.** Text."}'

        assert parse_group_answer(answer, ["Foo", "Bar"]) == {
            "Foo": "**Foo.** Text.",
            "Bar": "**Bar.** Text.",
        }

    def test_accepts_a_code_fence_around_the_object(self):
        """Text around the object, such as a Markdown fence, is ignored."""
        answer = '```json\n{"Foo": "Text."}\n```'

        assert parse_group_answer(answer, ["Foo"]) == {"Foo": "Text."}

    @pytest.mark.parametrize("command", [r"\bot", r"\top", r"\frac12", r"\rho"])
    def test_formula_broken_by_json_is_missing(self, command):
        """A command with a single backslash is read as a control character."""
        answer = f'{{"a": "Let ${command}$.", "b": "Let $\\{command}$.\\nThen."}}'

        assert parse_group_answer(answer, ["a", "b"]) == {
            "b": f"Let ${command}$.\nThen."
        }

    def test_missing_and_unrequested_names(self):
        """Missing names are absent and invented names are dropped."""
        answer = '{"Foo": "Text.", "Invented": "Other."}'

        assert parse_group_answer(answer, ["Foo", "Bar"]) == {"Foo": "Text."}

    @pytest.mark.parametrize("value", ["null", '""', '"   "', "3", '{"title": "x"}'])
    def test_unusable_values_are_missing(self, value):
        """Only a non-empty string counts as a description."""
        assert parse_group_answer(f'{{"Foo": {value}}}', ["Foo"]) == {}

    @pytest.mark.parametrize(
        "answer",
        [None, "", "No JSON here.", '{"Foo": ', "[1, 2]", '} {"Foo": "x"', "{broken}"],
    )
    def test_answer_that_is_not_an_object(self, answer):
        """Anything but a JSON object gives no descriptions."""
        assert parse_group_answer(answer, ["Foo"]) == {}
