/-
Export the exact statement of every constant of a built Lean package, one JSON object per line.

Usage, from the package's Lake workspace once its build is in place (for Mathlib,
`lake exe cache get` downloads it):

    lake env lean --run path/to/ExportStatements.lean OUT.jsonl PREFIX... [--import MODULE,...]

Every module whose name is a PREFIX or lies below one is exported. The PREFIX modules are
imported unless `--import` names the modules to import instead. The first line describes the
export; every further line is one constant of a selected module, in the order of the
environment's module list and of each module's own constants. Nothing is filtered out: the
`flags` of a constant say what Lean knows about it, and the consumer decides what to index.

Each constant has `name`, `module`, `kind` (`theorem`, `def`, `abbrev`, `instance`,
`projection`, `class`, `structure`, `inductive`, `constructor`, `recursor`, `opaque`, `axiom`
or `quot`), `info` (the `ConstantInfo` constructor), `flags`, `binders` (kind and name of each
binder printed before the colon) and `type_constants`. It has `range` and `selection` (line,
column, end line, end column, as Lean records them) when Lean has a declaration range, `doc`
when it has a docstring, `signature` when printing succeeds, `extends` for a structure with
parents, and `value` for a definition whose value prints within the caps below.

Signatures are printed the way `#check` prints a constant, with these options, chosen for a
reader that writes mathematics from them:
- no universe parameters after the name (`Type u` inside the type is kept);
- unnamed instance binders as `[Group G]` (Lean's own rule for inaccessible names);
- proofs inside terms as `⋯` (`pp.proofs` off), notation on;
- names in full, since no namespace is open: `Polynomial.eval x p`, `Real.pi`, and scoped
  notation such as `π` or `≫` is printed as the constant it stands for;
- coercions with their target type, `(↑n : ℝ)`, so that the type a cast lands in is stated;
- no abbreviation of deep terms (`pp.deepTerms`, `pp.maxSteps`): the text is cut only by the
  length caps below, and a cut is recorded in `signature_truncated` or `value_truncated`.

A failure on one constant is recorded in its `errors` and does not stop the export. Only the
core `Lean` API is used, so the script runs in the workspace of any package; it has been run
with Lean 4.25.0 through 4.37.0-rc1.
-/
import Lean

open Lean Meta PrettyPrinter Delaborator

namespace ExportStatements

/-- Version of the line format; raise it when a field changes meaning. -/
def schemaVersion : Nat := 1

/-- Longest signature written, in characters. -/
def signatureCharacters : Nat := 6000

/-- Longest definition value written, in characters. -/
def valueCharacters : Nat := 1500

/-- A value whose term has more nodes than this is not printed at all. -/
def valueNodes : Nat := 4000

/-- Heartbeats (in thousands, as `maxHeartbeats`) allowed for each printing step. -/
def stepHeartbeats : Nat := 20000

/-- Line width of the printed text. -/
def width : Nat := 100

/-- The printing options described at the top of this file. -/
def ppOptions : Options :=
  let o : Options := {}
  let o := pp.proofs.set o false
  let o := pp.coercions.types.set o true
  let o := pp.deepTerms.set o true
  let o := pp.maxSteps.set o 1000000
  o

/-- The kind of a constant, from its `ConstantInfo` and Lean's own predicates. -/
def kindOf (env : Environment) (name : Name) : ConstantInfo → String
  | .thmInfo _ =>
    if env.isProjectionFn name then "projection"
    else if isInstanceCore env name then "instance" else "theorem"
  | .defnInfo d =>
    if env.isProjectionFn name then "projection"
    else if isInstanceCore env name then "instance"
    else match d.hints with
      | .abbrev => "abbrev"
      | _ => "def"
  | .opaqueInfo _ => if isInstanceCore env name then "instance" else "opaque"
  | .axiomInfo _ => "axiom"
  | .quotInfo _ => "quot"
  | .inductInfo _ =>
    if isClass env name then "class" else if isStructure env name then "structure" else "inductive"
  | .ctorInfo _ => "constructor"
  | .recInfo _ => "recursor"

/-- The `ConstantInfo` constructor, without interpretation. -/
def infoOf : ConstantInfo → String
  | .thmInfo _ => "theorem"
  | .defnInfo _ => "definition"
  | .opaqueInfo _ => "opaque"
  | .axiomInfo _ => "axiom"
  | .quotInfo _ => "quot"
  | .inductInfo _ => "inductive"
  | .ctorInfo _ => "constructor"
  | .recInfo _ => "recursor"

/-- The names of Lean's predicates that hold for a constant, each a separate flag. -/
def flagsOf (env : Environment) (name : Name) (info : ConstantInfo) : Array String := Id.run do
  let mut flags := #[]
  let checks : List (String × Bool) := [
    ("private", isPrivateName name),
    ("internal", name.isInternal),
    ("internal_detail", name.isInternalDetail),
    ("aux_recursor", isAuxRecursor env name),
    ("no_confusion", isNoConfusion env name),
    ("recursor", isRecCore env name),
    ("matcher", Meta.isMatcherCore env name),
    ("reserved", isReservedName env name),
    ("instance", isInstanceCore env name),
    ("projection", env.isProjectionFn name),
    ("structure", isStructure env name),
    ("class", isClass env name),
    ("unsafe", info.isUnsafe),
    ("partial", info.isPartial),
    ("noncomputable", isNoncomputable env name),
    ("deprecated", Linter.isDeprecated env name)]
  for (flag, holds) in checks do
    if holds then flags := flags.push flag
  return flags

/-- The name of a binder kind in the export. -/
def binderKind : BinderInfo → String
  | .default => "default"
  | .implicit => "implicit"
  | .strictImplicit => "strict_implicit"
  | .instImplicit => "instance"

/-- The leading binders that `delabConstWithSignature` prints before the colon, by the rule
of `delabForallParamsWithSignature`: each binder's kind and name, the name empty when it is
inaccessible. -/
partial def signatureBinders (type : Expr) : Array (String × String) :=
  go type {} #[]
where
  go (e : Expr) (names : NameSet) (found : Array (String × String)) :
      Array (String × String) :=
    match e with
    | .forallE name _ body info =>
      let shown := if name.hasMacroScopes then "" else name.toString
      if info.isInstImplicit && name.hasMacroScopes then
        go body names (found.push (binderKind info, shown))
      else if !e.isArrow || !(name.hasMacroScopes || names.contains name) then
        go body (names.insert name) (found.push (binderKind info, shown))
      else found
    | _ => found

/-- The number of binders printed before the colon. -/
def signatureArity (type : Expr) : Nat :=
  (signatureBinders type).size

/-- Count the nodes of a term as a tree, stopping once the count passes `limit`. -/
partial def nodesUpTo (limit : Nat) (e : Expr) : Nat :=
  go e 0
where
  go (e : Expr) (count : Nat) : Nat :=
    if count > limit then count else
    match e with
    | .app f a => go a (go f (count + 1))
    | .lam _ t b _ | .forallE _ t b _ => go b (go t (count + 1))
    | .letE _ t v b _ => go b (go v (go t (count + 1)))
    | .mdata _ b | .proj _ _ b => go b (count + 1)
    | _ => count + 1

/-- The constant's name, binders and type, as `#check` prints them. -/
def signature (name : Name) : MetaM Format := do
  let info ← getConstInfo name
  let e := Expr.const name (info.levelParams.map mkLevelParam)
  let (stx, _) ← delabCore e (delab := delabConstWithSignature (universes := false))
  ppTerm ⟨stx⟩

/-- The value of a definition with the signature's binders as free variables: the text that
follows `:=` in a definition that has the printed signature. -/
def value (info : ConstantInfo) (body : Expr) : MetaM Format :=
  forallBoundedTelescope info.type (some (signatureArity info.type)) fun xs _ =>
    PrettyPrinter.ppExpr (body.beta xs)

/-- The parents a structure extends, each as the type its parent projection returns. -/
def parents (name : Name) : MetaM Format := do
  let mut parts : Array Format := #[]
  for parent in getStructureParentInfo (← getEnv) name do
    let projection ← getConstInfo parent.projFn
    parts := parts.push (← forallTelescope projection.type fun _ body =>
      PrettyPrinter.ppExpr body)
  return Format.joinSep parts.toList ", "

/-- Run a printing step under the export's options and heartbeat limit. -/
def runMeta (env : Environment) (x : MetaM Format) : IO String := do
  let context : Core.Context := {
    fileName := "<export>", fileMap := default, options := ppOptions,
    maxHeartbeats := stepHeartbeats * 1000 }
  let (text, _) ← (x.run' {} {}).toIO context { env }
  return text.pretty width

/-- Cut a text to a length, recording whether it was cut. -/
def capped (text : String) (limit : Nat) : String × Bool :=
  if text.length ≤ limit then (text, false)
  else ((text.toList.take limit).foldl String.push "" ++ " …", true)

/-- A declaration range as line, column, end line and end column. -/
def rangeJson (r : DeclarationRange) : Json :=
  toJson #[r.pos.line, r.pos.column, r.endPos.line, r.endPos.column]

/-- Constants that the type mentions, other than instances and internal names. -/
def typeConstants (env : Environment) (type : Expr) : Array Name :=
  type.getUsedConstants.filter fun c =>
    !(c.isInternal || isInstanceCore env c || isAuxRecursor env c || Meta.isMatcherCore env c)

/-- A failed step of the export of one constant. -/
structure Step where
  stage : String
  message : String

/-- A failed step as recorded in `errors`. -/
def stepJson (step : Step) : Json :=
  Json.mkObj [("stage", toJson step.stage), ("message", toJson step.message)]

/-- Run a printing step, turning any failure into a recorded error. -/
def attempt (env : Environment) (stage : String) (x : MetaM Format) :
    IO (Except Step String) := do
  try
    return .ok (← runMeta env x)
  catch e =>
    return .error { stage, message := toString e }

/-- The line of one constant, and whether any step failed. -/
def exportConstant (env : Environment) (module name : Name) (info : ConstantInfo) :
    IO (Json × Bool) := do
  let mut fields : List (String × Json) := [
    ("name", toJson name.toString), ("module", toJson module.toString),
    ("kind", toJson (kindOf env name info)), ("info", toJson (infoOf info)),
    ("flags", toJson (flagsOf env name info))]
  let mut errors : Array Step := #[]
  let (ranges, _) ← (findDeclarationRangesCore? name : CoreM _).toIO
    { fileName := "<export>", fileMap := default } { env }
  if let some r := ranges then
    fields := fields ++ [("range", rangeJson r.range), ("selection", rangeJson r.selectionRange)]
  try
    if let some doc ← findDocString? env name then
      fields := fields ++ [("doc", toJson doc)]
  catch e => errors := errors.push { stage := "doc", message := toString e }
  match ← attempt env "signature" (signature name) with
  | .ok text =>
    let (text, cut) := capped text signatureCharacters
    fields := fields ++ [("signature", toJson text)]
    if cut then fields := fields ++ [("signature_truncated", toJson true)]
  | .error step => errors := errors.push step
  if isStructure env name && !(getStructureParentInfo env name).isEmpty then
    match ← attempt env "extends" (parents name) with
    | .ok text => fields := fields ++ [("extends", toJson text)]
    | .error step => errors := errors.push step
  if let some body := info.value? (allowOpaque := true) then
    if info matches .defnInfo _ | .opaqueInfo _ then
      if nodesUpTo valueNodes body > valueNodes then
        fields := fields ++ [("value_truncated", toJson true)]
      else
        match ← attempt env "value" (value info body) with
        | .ok text =>
          let (text, cut) := capped text valueCharacters
          fields := fields ++ [("value", toJson text)]
          if cut then fields := fields ++ [("value_truncated", toJson true)]
        | .error step => errors := errors.push step
  let binders := (signatureBinders info.type).map fun (kind, shown) => #[kind, shown]
  fields := fields ++ [("binders", toJson binders),
    ("type_constants", toJson ((typeConstants env info.type).map toString))]
  if !errors.isEmpty then
    fields := fields ++ [("errors", toJson (errors.map stepJson))]
  return (Json.mkObj fields, !errors.isEmpty)

/-- Whether a module is a prefix or lies below one. -/
def selected (prefixes : Array Name) (module : Name) : Bool :=
  prefixes.any (·.isPrefixOf module)

/-- The command line: output file, module prefixes and modules to import. -/
structure Arguments where
  output : String
  prefixes : Array Name
  imports : Array Name

/-- Read the command line, or `none` when it names no prefix. -/
def parseArguments : List String → Option Arguments
  | output :: rest => do
    let mut prefixes := #[]
    let mut imports := #[]
    let mut pending := rest
    while !pending.isEmpty do
      match pending with
      | "--import" :: list :: tail =>
        imports := imports ++ (list.splitOn ",").toArray.map String.toName
        pending := tail
      | item :: tail =>
        prefixes := prefixes.push item.toName
        pending := tail
      | [] => pending := []
    if prefixes.isEmpty then none
    else some { output, prefixes, imports := if imports.isEmpty then prefixes else imports }
  | [] => none

/-- The first line: format, Lean version, selection and caps. -/
def headerJson (args : Arguments) (modules : Array Name) : Json :=
  Json.mkObj [
    ("schema", toJson "lean-explore-statements"), ("version", toJson schemaVersion),
    ("lean_version", toJson Lean.versionString),
    ("prefixes", toJson (args.prefixes.map toString)),
    ("imports", toJson (args.imports.map toString)),
    ("modules", toJson (modules.map toString)),
    ("signature_characters", toJson signatureCharacters),
    ("value_characters", toJson valueCharacters), ("value_nodes", toJson valueNodes),
    ("width", toJson width)]

end ExportStatements

open ExportStatements in
unsafe def main (argv : List String) : IO UInt32 := do
  let some args := parseArguments argv | do
    IO.eprintln "usage: ExportStatements OUT.jsonl PREFIX... [--import MODULE,...]"
    return 2
  initSearchPath (← findSysroot) (← addSearchPathFromEnv {})
  enableInitializersExecution
  let env ← importModules (args.imports.map fun m => { module := m }) {} (trustLevel := 1024)
    (loadExts := true)
  let names := env.header.moduleNames
  let modules := names.filter (selected args.prefixes)
  let handle ← IO.FS.Handle.mk args.output IO.FS.Mode.write
  handle.putStrLn (headerJson args modules).compress
  let mut constants := 0
  let mut failed := 0
  for index in [0:names.size] do
    let module := names[index]!
    unless selected args.prefixes module do continue
    for name in env.header.moduleData[index]!.constNames do
      let some info := env.find? name | continue
      let (line, hasErrors) ← exportConstant env module name info
      handle.putStrLn line.compress
      constants := constants + 1
      if hasErrors then failed := failed + 1
  handle.flush
  IO.eprintln
    s!"ExportStatements: {constants} constants from {modules.size} modules, {failed} with errors"
  return 0
