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


if __name__ == "__main__":
    unittest.main()
