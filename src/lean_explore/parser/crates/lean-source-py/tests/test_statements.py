"""Statement contexts in the native Python bindings."""

import tempfile
import unittest
from pathlib import Path

import lean_source_parser

SOURCE = """namespace N
variable {α β : Type*} [Mul α]
@[to_additive]
theorem mul_self (a : α) : a * a = a := sorry
end N
"""


class StatementsTest(unittest.TestCase):
    """Check `parse_files(statements=True)` through the public Python API."""

    def parse(self, **options):
        """Parse the test file and return its declarations."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "A.lean"
            path.write_text(SOURCE, encoding="utf-8")
            [declarations] = lean_source_parser.parse_files([path], **options)
        return declarations

    def test_statements_are_absent_unless_requested(self):
        """Existing callers get the same dicts as before."""
        self.assertNotIn("statement", self.parse()[0])

    def test_statement_and_namespace(self):
        """A written declaration has both; a generated one has neither."""
        written, generated = self.parse(statements=True)
        self.assertEqual(written["namespace"], "N")
        self.assertEqual(
            written["statement"],
            "namespace N\nvariable {α : Type*} [Mul α]\n"
            "theorem mul_self (a : α) : a * a = a",
        )
        self.assertTrue(generated["generated"])
        self.assertIsNone(generated["statement"])
        self.assertIsNone(generated["namespace"])


if __name__ == "__main__":
    unittest.main()
