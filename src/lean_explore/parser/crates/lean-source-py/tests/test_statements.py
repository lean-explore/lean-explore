"""Statement contexts through the public Python API."""

import tempfile
import unittest
from pathlib import Path

import lean_source_parser

SOURCE = """namespace Demo
open Nat
variable {α : Type*} (a b : α) (h : a = b)
include h in
theorem uses_h : b = a := h.symm
alias other := uses_h
end Demo
"""


class StatementContextsTest(unittest.TestCase):
    """Check what `statement_contexts` writes for each declaration."""

    def setUp(self):
        """Write the sources to a temporary package."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.demo = self.root / "Demo.lean"
        self.demo.write_text(SOURCE, encoding="utf-8")
        self.user = self.root / "User.lean"
        self.user.write_text(
            "import Demo\nalias again := Demo.uses_h\n", encoding="utf-8"
        )

    def test_statement_and_structured_parts(self):
        """The statement carries the scope it uses; an alias says what it stands for."""
        [demo] = lean_source_parser.statement_contexts([self.demo], root=self.root)
        statement = (
            "namespace Demo\nopen Nat\nvariable {α : Type*} (a b : α) (h : a = b)\n"
            "theorem uses_h : b = a"
        )
        self.assertEqual(demo[0], (statement, None))
        note = "`Demo.other` is another name for `Demo.uses_h`, the declaration shown."
        self.assertEqual(demo[1], (statement, note))

        [structured] = lean_source_parser.statement_contexts(
            [self.demo], root=self.root, structured=True
        )
        self.assertEqual(
            structured[1],
            {
                "statement": statement,
                "note": note,
                "namespace": "Demo",
                "opens": ["open Nat"],
                "variables": [
                    {"names": ["α"], "type": "Type*", "bracket": "{"},
                    {"names": ["a", "b"], "type": "α", "bracket": "("},
                    {"names": ["h"], "type": "a = b", "bracket": "("},
                ],
                "included": ["h"],
                "source": "theorem uses_h : b = a",
                "confidence": "exact",
                "heuristics": [],
                "shown": (0, 0),
            },
        )

    def test_alias_in_another_file(self):
        """An alias target declared in another path is shown by its path index."""
        paths = [self.demo, self.user]
        _, user = lean_source_parser.statement_contexts(
            paths, root=self.root, structured=True
        )
        self.assertEqual(user[0]["shown"], (0, 0))
        self.assertIn("another name for `Demo.uses_h`", user[0]["note"])

    def test_given_declarations_match_parsing(self):
        """Declarations from `parse_files` give what parsing the files gives."""
        paths = [self.demo, self.user]
        parsed = lean_source_parser.parse_files(paths, root=self.root, references=True)
        self.assertEqual(
            lean_source_parser.statement_contexts(paths, declarations=parsed),
            lean_source_parser.statement_contexts(paths, root=self.root),
        )

    def test_given_declarations_are_checked(self):
        """Declarations must cover every path and stand at their own index."""
        parsed = lean_source_parser.parse_files([self.demo], references=True)
        with self.assertRaises(ValueError):
            lean_source_parser.statement_contexts(
                [self.demo, self.user], declarations=parsed
            )
        with self.assertRaises(ValueError):
            lean_source_parser.statement_contexts(
                [self.demo], declarations=[parsed[0][1:]]
            )
        orphan = [dict(parsed[0][0], parent=len(parsed[0]))] + parsed[0][1:]
        with self.assertRaises(ValueError):
            lean_source_parser.statement_contexts([self.demo], declarations=[orphan])

    def test_given_declarations_of_a_file_that_is_not_utf8(self):
        """Command offsets and declaration spans agree on bytes that are not UTF-8."""
        latin1 = self.root / "Latin1.lean"
        latin1.write_bytes(b"-- caf\xe9 \xe9\xe9\xe9\n" + SOURCE.encode())
        parsed = lean_source_parser.parse_files([latin1], references=True)
        given = lean_source_parser.statement_contexts([latin1], declarations=parsed)
        self.assertEqual(given, lean_source_parser.statement_contexts([latin1]))
        self.assertIn("variable", given[0][0][0])


INSTANCES = """class Inhabited (α : Sort u) where
  default : α

structure Box (α : Type u) where
  val : α

namespace Box
variable {α : Type u} [Inhabited α]
instance : Inhabited (Box α) := ⟨⟨default⟩⟩
end Box
"""


class DerivedNamesTest(unittest.TestCase):
    """Check derived names and the statement contexts they get."""

    def setUp(self):
        """Write the sources to a temporary package."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "Box.lean"
        self.path.write_text(INSTANCES, encoding="utf-8")

    def test_anonymous_instance_is_named_only_on_request(self):
        """`derive_names=True` names the instance, with its confidence flags."""
        [plain] = lean_source_parser.parse_files([self.path])
        [named] = lean_source_parser.parse_files([self.path], derive_names=True)
        [instance] = [d for d in plain if d["kind"] == "instance"]
        self.assertIsNone(instance["name"])
        [instance] = [d for d in named if d["kind"] == "instance"]
        self.assertEqual(instance["name"], "Box.instInhabited")
        self.assertEqual(
            (instance["generated"], instance["approximate"], instance["low_confidence"]),
            (True, False, False),
        )

    def test_named_instance_shows_its_own_statement(self):
        """A named anonymous instance gets its own statement and section variables."""
        parsed = lean_source_parser.parse_files(
            [self.path], references=True, derive_names=True
        )
        [contexts] = lean_source_parser.statement_contexts(
            [self.path], declarations=parsed, structured=True
        )
        index = next(d["index"] for d in parsed[0] if d["kind"] == "instance")
        self.assertEqual(
            contexts[index]["statement"],
            "namespace Box\nvariable {α : Type u} [Inhabited α]\n"
            "instance : Inhabited (Box α) := ⟨⟨default⟩⟩",
        )
        self.assertIsNone(contexts[index]["note"])
        self.assertEqual(
            lean_source_parser.statement_contexts([self.path], derive_names=True),
            lean_source_parser.statement_contexts([self.path], declarations=parsed),
        )


class ScopesTest(unittest.TestCase):
    """Check the scopes that statement contexts replay."""

    def test_scope_at_each_declaration(self):
        """Each command outside the scope commands gets the scope in force."""
        source = SOURCE.encode()
        scopes = lean_source_parser.scopes(source)
        offsets = [scope["offset"] for scope in scopes]
        self.assertEqual(
            offsets, [source.index(b"theorem uses_h"), source.index(b"alias other")]
        )
        theorem, alias = scopes
        self.assertEqual(theorem["namespace"], "Demo")
        self.assertEqual(theorem["opens"], ["open Nat"])
        self.assertEqual(
            [variable["names"] for variable in theorem["variables"]],
            [["α"], ["a", "b"], ["h"]],
        )
        self.assertEqual(theorem["included"], ["h"])
        self.assertEqual(alias["included"], [])
        self.assertEqual((theorem["omitted"], theorem["omitted_positions"]), ([], []))

    def test_omit_by_type(self):
        """`omit [...]` removes an instance by its position among the variables."""
        source = b"variable {a : Nat} [Foo a]\nomit [Foo a] in\ntheorem t : a = a := rfl\n"
        [scope] = lean_source_parser.scopes(source)
        self.assertEqual(scope["omitted_positions"], [1])


if __name__ == "__main__":
    unittest.main()
