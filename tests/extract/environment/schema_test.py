"""Pin the exporter's line format without running Lean.

``mathlib_sample.jsonl`` holds real lines of an export of Mathlib, one for
each kind of constant and each reason to leave one out. The tests check that
the exporter, this sample and the reader agree on the fields and their values.
"""

import json
import re
from pathlib import Path

import pytest

from lean_explore.extract.environment.export import (
    FLAGS,
    KINDS,
    SCHEMA,
    SCHEMA_VERSION,
    exclusions,
    read_statement_export,
)

ROOT = Path(__file__).parents[3]
EXPORTER = ROOT / "lean" / "ExportStatements.lean"
SAMPLE = Path(__file__).parent / "mathlib_sample.jsonl"

HEADER_FIELDS = {
    "schema",
    "version",
    "lean_version",
    "prefixes",
    "imports",
    "modules",
    "signature_characters",
    "value_characters",
    "value_nodes",
    "width",
    "scoped_notation",
    "duplicates_dropped",
}
REQUIRED_FIELDS = {
    "name",
    "module",
    "kind",
    "info",
    "flags",
    "binders",
    "type_constants",
}
OPTIONAL_FIELDS = {
    "range",
    "selection",
    "doc",
    "signature",
    "signature_truncated",
    "extends",
    "value",
    "value_truncated",
    "errors",
    "signature_plain",
    "ambiguity",
    "ambiguity_causes",
    "disambiguation",
    "also_in",
}
BINDER_KINDS = {"default", "implicit", "strict_implicit", "instance"}
AMBIGUITIES = {
    "sides",
    "hypothesis_conclusion",
    "hypotheses",
    "binder_types",
    "subterms",
}
CAUSES = {
    "universe",
    "binder_type",
    "proof",
    "instance",
    "implicit",
    "notation",
    "numeral",
    "coercion",
}
DISAMBIGUATIONS = {
    "universe_or_binder",
    "proof_term",
    "type_ascription",
    "named_argument",
    "function_name",
    "explicit_application",
    "explicit_path",
    "full_detail",
    "explicit_signature",
    "unresolved",
}
INFOS = {
    "theorem",
    "definition",
    "opaque",
    "axiom",
    "quot",
    "inductive",
    "constructor",
    "recursor",
}

AUX = "Lean.Elab.collectTryThisSuggestions"
EXPECTED: dict[str, str | None] = {
    "Nat.cast_add": None,
    "Subgroup": None,
    "Subgroup.closure": None,
    "AddSubgroup.closure": None,
    "Subgroup.mk": "mk constructor",
    "Subgroup.inv_mem'": "structure field",
    "Group": None,
    "Relation.ReflTransGen": None,
    "Relation.ReflTransGen.tail": None,
    "Relation.ReflTransGen.rec": "no declaration range",
    "Mathlib.Meta.NormNum.evalNNRatCast": None,
    "npowRecAuto": None,
    "Lean.Meta.Simp.instToFormatSimpTheorems_mathlib": None,
    "Zero.instNonempty": None,
    "Lean.Expr.isAppOrForallOfConstP": None,
    "Equiv.bijectiveEquiv_apply": None,
    "CategoryTheory.NatTrans.naturality_assoc": None,
    "Equivalence.reflexive": None,
    "Lean.Expr.mkProjection": None,
    "_private.Mathlib.Order.Hom.Lex.0.Prod.Lex.prodLexAssoc._proof_3": (
        "no declaration range"
    ),
    "Lean.Elab.ContextInfo.runMetaMCapturingInfoTree.match_1": "no declaration range",
    "SDiv.recOn": "no declaration range",
    "SDiv.noConfusion": "no declaration range",
    "Lean.Elab.ContextInfo.runCoreMWithMessages.match_1": "no declaration range",
    "Mathlib.GuardExceptions._aux_Mathlib_Util_ParseCommand___elabRules_"
    "Mathlib_GuardExceptions_parseCmd_1": "internal name",
    "_private.Mathlib.Lean.Expr.Basic.0.Lean.Expr.getAppAppsAux": "private",
    f"{AUX}.go": f"auxiliary definition of {AUX}",
    "Relation.ReflGen.single": None,
    "Relation.EqvGen": None,
    "AddCommMagma": None,
    AUX: None,
    "MonCat.mul_of": None,
    "Subgroup.fg_iff_submonoid_fg": None,
    "CategoryTheory.Abelian.instIsStableUnderCobaseChangeMonomorphisms": None,
}
"""Each sampled constant and why it is left out, or None if it is indexed: a
theorem, structures and classes with parents, a definition and its
``to_additive`` twin, a ``simps`` lemma, a ``reassoc`` lemma, a deprecated
alias, instances, constructors, inductive types, a definition whose value was
too large to print, one whose value failed to print, one of each kind of
auxiliary constant, two theorems whose signatures are printed again, and an
instance that two modules declare."""


def _exporter_block(name: str) -> str:
    """The text of one definition of the exporter."""
    text = EXPORTER.read_text(encoding="utf-8")
    start = text.index(f"def {name}")
    end = text.find("\ndef ", start + 1)
    return text[start:end]


def _lines() -> list[dict]:
    """The sample's JSON objects."""
    lines = SAMPLE.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def test_exporter_flags_and_kinds_are_the_readers():
    """The flags and kinds the exporter writes are those the reader knows."""
    flags = set(re.findall(r'\("(\w+)", ', _exporter_block("flagsOf")))
    kinds = set(re.findall(r'"(\w+)"', _exporter_block("kindOf")))
    infos = set(re.findall(r'"(\w+)"', _exporter_block("infoOf")))

    assert flags == FLAGS
    assert kinds == KINDS
    assert infos == INFOS


def test_exporter_header_and_fields():
    """The exporter names the schema, version and fields the reader expects."""
    header = _exporter_block("headerJson")
    fields = set(re.findall(r'\("(\w+)", ', _exporter_block("exportConstant")))

    assert f'toJson "{SCHEMA}"' in header
    assert set(re.findall(r'\("(\w+)", ', header)) == HEADER_FIELDS
    assert f"def schemaVersion : Nat := {SCHEMA_VERSION}" in EXPORTER.read_text(
        encoding="utf-8"
    )
    # The other modules that list a constant are added where each line is written.
    assert fields == REQUIRED_FIELDS | OPTIONAL_FIELDS - {"also_in"}
    assert 'setObjVal! "also_in"' in _exporter_block("main")


def test_sample_header():
    """The sample starts with a header of this schema and version."""
    header = _lines()[0]

    assert set(header) == HEADER_FIELDS
    assert (header["schema"], header["version"]) == (SCHEMA, SCHEMA_VERSION)


@pytest.mark.parametrize("record", _lines()[1:], ids=lambda record: record["name"])
def test_sample_line(record):
    """Every line has the required fields, and every field its form."""
    assert REQUIRED_FIELDS <= set(record) <= REQUIRED_FIELDS | OPTIONAL_FIELDS
    assert record["kind"] in KINDS
    assert record["info"] in INFOS
    assert set(record["flags"]) <= FLAGS
    assert all(
        kind in BINDER_KINDS and isinstance(name, str)
        for kind, name in record["binders"]
    )
    assert all(isinstance(name, str) for name in record["type_constants"])
    for key in ("range", "selection"):
        if key in record:
            assert len(record[key]) == 4
            assert all(isinstance(number, int) for number in record[key])
    for key in ("doc", "signature", "extends", "value"):
        assert isinstance(record.get(key, ""), str)
    for error in record.get("errors", ()):
        assert set(error) == {"stage", "message"}
    disambiguated = {"signature_plain", "ambiguity", "ambiguity_causes"}
    if "disambiguation" in record:
        assert record["disambiguation"] in DISAMBIGUATIONS
        assert disambiguated <= set(record)
        assert set(record["ambiguity"]) <= AMBIGUITIES
        assert set(record["ambiguity_causes"]) <= CAUSES
    else:
        assert not disambiguated & set(record)


def test_exporter_ambiguity_names_are_the_readers():
    """The kinds, causes and levels the exporter writes are those listed here."""
    text = EXPORTER.read_text(encoding="utf-8")
    levels = set(re.findall(r'\| \d+ => "(\w+)"', _exporter_block("levelName")))
    levels |= set(re.findall(r'\| _ => "(\w+)"', _exporter_block("levelName")))

    assert levels - {"none"} == DISAMBIGUATIONS
    assert all(f'"{kind}"' in text for kind in AMBIGUITIES)
    assert all(f'"{cause}"' in text for cause in CAUSES)


def test_sample_has_a_disambiguated_line():
    """The sample pins the fields of a signature printed again."""
    assert any("disambiguation" in record for record in _lines()[1:])


def test_sample_has_a_constant_that_another_module_lists():
    """The sample pins the modules that list a constant written elsewhere."""
    assert any(record.get("also_in") for record in _lines()[1:])


def test_sample_exclusions():
    """The reader indexes exactly the sampled constants it should."""
    export = read_statement_export(SAMPLE, lambda module: True)

    reasons = exclusions(export.constants)

    assert {c.name: reasons.get(c.name) for c in export.constants} == EXPECTED
