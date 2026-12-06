"""Check the indexable constants that both validation scripts count against."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indexable import indexable, is_to_name, kept  # noqa: E402


class IndexableTests(unittest.TestCase):
    """The rules of ``indexable.py`` over the flags of either dump."""

    def test_flags_of_both_dumps(self):
        """DumpFacts and DumpStatements name the same exclusions differently."""
        self.assertTrue(kept("thm", [], True))
        for flag in ("internal", "auxrec", "noconf", "matcher", "projfn"):
            self.assertFalse(kept("defn", [flag], True), flag)
        for flag in ("internal_detail", "aux_recursor", "recursor", "projection"):
            self.assertFalse(kept("def", [flag], True), flag)
        self.assertFalse(kept("rec", [], True))
        self.assertFalse(kept("ctor", [], True))
        self.assertFalse(kept("thm", [], False))

    def test_to_names(self):
        """Only a last component ``to`` followed by a capital is a parent name."""
        self.assertTrue(is_to_name("A.B.toMonoid"))
        self.assertFalse(is_to_name("A.toto"))
        self.assertFalse(is_to_name("A.to"))

    def test_duplicate_to_name_is_dropped(self):
        """A ``toFoo`` name on the lines of another kept constant is a duplicate.

        As in the pipeline's filter, a lemma such as ``toB_apply`` counts.
        """
        constants = [
            ("A", "inductive", [], ("M", 1, 4)),
            ("A.toB", "defn", [], ("M", 1, 4)),
            ("A.toB_apply", "thm", [], ("M", 1, 4)),
            ("A.b_apply", "thm", [], ("M", 1, 4)),
            ("A.toC", "defn", [], ("M", 6, 6)),
            ("A.toD", "defn", ["projfn"], ("M", 6, 6)),
        ]
        kept_names = [c[0] for c in indexable(constants, lambda c: c)]
        self.assertEqual(kept_names, ["A", "A.b_apply", "A.toC"])


if __name__ == "__main__":
    unittest.main()
