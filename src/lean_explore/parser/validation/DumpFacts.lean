/-
Dump what a built Mathlib environment knows about the constants that the coverage comparison
needs, in one run:

* the declaration ranges of every constant of the selected modules, in the format of
  `DumpRanges.lean`, with the further flags `matcher` and `projfn` that doc-gen4 uses to decide
  which constants it documents;
* one JSON object per fact: the type of every instance (`inst`), the fields and parents of every
  structure (`struct`), the projections `simps` uses for a structure (`simps_projs`) and the
  lemmas that the `simps` attribute of a declaration generated (`simps_of`).

Usage, from a Lake workspace with a built Mathlib:

    DUMP_RANGES=ranges.jsonl DUMP_FACTS=facts.jsonl DUMP_PREFIX=Mathlib \
      lake env lean DumpFacts.lean

Positions use Lean's convention: 1-based lines, 0-based columns in code points.
-/
import Mathlib

open Lean Meta Elab Command

namespace DumpFacts

def rangeJson (r : DeclarationRange) : Json :=
  toJson #[r.pos.line, r.pos.column, r.endPos.line, r.endPos.column]

def kindOf : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "def"
  | .thmInfo _ => "thm"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot"
  | .inductInfo _ => "induct"
  | .ctorInfo _ => "ctor"
  | .recInfo _ => "rec"

/-- doc-gen4's test for a field projection or a parent projection of a structure. -/
def isProjFn (env : Environment) (declName : Name) : Bool :=
  match declName with
  | .str parent field =>
    match getStructureInfo? env parent with
    | none => false
    | some info =>
      getProjFnForField? env parent (.mkSimple field) == some declName
        || info.parentInfo.any (·.projFn == declName)
  | _ => false

def names (xs : Array Name) : Json := toJson (xs.map (·.toString))

def structureFact (env : Environment) (module name : Name) : Json :=
  let fields := getStructureFields env name
  let subobjects := fields.filter fun f => (isSubobjectField? env name f).isSome
  let parents := (getStructureParentInfo env name).map (·.structName)
  Json.mkObj [
    ("t", "struct"), ("n", toJson name.toString), ("m", toJson module.toString),
    ("class", toJson (isClass env name)),
    ("fields", names fields), ("subobjects", names subobjects), ("parents", names parents),
    ("flat", names (getStructureFieldsFlattened env name (includeSubobjectFields := false)))]

end DumpFacts

open DumpFacts in
set_option maxHeartbeats 0 in
#eval show CommandElabM Unit from do
  let some rangesPath ← IO.getEnv "DUMP_RANGES" | throwError "DUMP_RANGES is not set"
  let some factsPath ← IO.getEnv "DUMP_FACTS" | throwError "DUMP_FACTS is not set"
  let pfx := (← IO.getEnv "DUMP_PREFIX").getD "Mathlib"
  let env ← getEnv
  let ranges ← IO.FS.Handle.mk rangesPath IO.FS.Mode.write
  let facts ← IO.FS.Handle.mk factsPath IO.FS.Mode.write
  let moduleNames := env.header.moduleNames
  let mut structs := 0
  let mut instances := 0
  let mut simpsOf := 0
  let mut simpsProjs := 0
  for idx in [0:moduleNames.size] do
    let modName := moduleNames[idx]!
    let selected := pfx.isPrefixOf modName.toString
    for name in env.header.moduleData[idx]!.constNames do
      let some info := env.find? name | continue
      if isStructure env name then
        facts.putStrLn (structureFact env modName name).compress
        structs := structs + 1
      unless selected do continue
      let flags : Array String := #[]
        |>.push (if isPrivateName name then "private" else "")
        |>.push (if name.isInternalDetail then "internal" else "")
        |>.push (if isAuxRecursor env name then "auxrec" else "")
        |>.push (if isNoConfusion env name then "noconf" else "")
        |>.push (if env.isProjectionFn name then "proj" else "")
        |>.push (if isStructure env name then "struct" else "")
        |>.push (if isInstanceCore env name then "inst" else "")
        |>.push (if isClass env name then "class" else "")
        |>.push (if isMatcherCore env name then "matcher" else "")
        |>.push (if isProjFn env name then "projfn" else "")
      let flags := flags.filter (· != "")
      let base := [("m", toJson modName.toString), ("n", toJson name.toString),
        ("k", toJson (kindOf info)), ("f", toJson flags)]
      match declRangeExt.find? env name with
      | some r =>
        ranges.putStrLn (Json.mkObj (base ++ [("r", rangeJson r.range),
          ("s", rangeJson r.selectionRange)])).compress
      | none => ranges.putStrLn (Json.mkObj base).compress
      if isInstanceCore env name then
        let ty ← liftTermElabM do
          try pure (toString (← ppExpr info.type)) catch _ => pure ""
        let consts := info.type.getUsedConstants
        facts.putStrLn (Json.mkObj [("t", "inst"), ("n", toJson name.toString),
          ("m", toJson modName.toString), ("ty", toJson ty), ("c", names consts)]).compress
        instances := instances + 1
      if let some lemmas := simpsAttr.getParam? env name then
        facts.putStrLn (Json.mkObj [("t", "simps_of"), ("n", toJson name.toString),
          ("m", toJson modName.toString), ("l", names lemmas)]).compress
        simpsOf := simpsOf + 1
  for (str, (_, projs)) in (Simps.structureExt.getState env).get do
    let projs := projs.map fun p => Json.mkObj [("name", toJson p.name.toString),
      ("nrs", toJson p.projNrs), ("default", toJson p.isDefault), ("prefix", toJson p.isPrefix)]
    facts.putStrLn (Json.mkObj [("t", "simps_projs"), ("n", toJson str.toString),
      ("projs", toJson projs)]).compress
    simpsProjs := simpsProjs + 1
  ranges.flush
  facts.flush
  IO.eprintln s!"DumpFacts: {structs} structures, {instances} instances, {simpsOf} simps \
    declarations, {simpsProjs} simps projection tables"
