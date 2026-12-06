/-
Dump the binder telescope of every constant in a built Lean environment, one JSON object per
constant, for comparison with the statements that source extraction reconstructs.

Usage, from a Lake workspace whose build contains the modules:

    lake env lean --run DumpStatements.lean OUT.jsonl ROOT_MODULES MODULE_PREFIX [THREADS] [NAMES.txt]

ROOT_MODULES is a comma-separated list such as `Mathlib`. Constants of the modules whose name
starts with MODULE_PREFIX are written to OUT.jsonl. THREADS (default 1) splits the modules into
that many contiguous groups processed in parallel; the output order does not depend on it.
NAMES.txt, if given, receives the module and name of every other imported constant, one
tab-separated pair per line.

Each record holds:

* `name`, `module`, `kind` (the derived kind: theorem, def, instance, structure, class,
  inductive, axiom, opaque, quot, ctor, recursor) and `constant` (the `ConstantInfo` kind);
* `range` and `selection` as `[line, column, end line, end column]`, when Lean stores them;
* `flags`: which of Lean's own predicates hold (`Name.isInternal`, `Name.isInternalDetail`,
  `isPrivateName`, `isAuxRecursor`, `isNoConfusion`, `isRecCore`, `isMatcherCore`,
  `isProjectionFn`, `isInstanceCore`, `isClass`, `isStructure`, `Linter.isDeprecated`);
* `projection` for a projection function and `constructor` for a constructor;
* `binders`: the leading Pi binders of the type, without unfolding. Each binder has its `name`
  (macro scopes erased; `hygienic` marks a name that had them, such as an anonymous instance
  or the binder of an arrow), `info`, `type`, and `deps`, the positions of the earlier binders
  its type mentions. A binder whose type is `optParam`, `autoParam`, `outParam` or
  `semiOutParam` records the wrapper and the inner type. An instance-implicit binder also has
  `class`, the head constant of its type under any Pi binders (`pi` counts them), and `args`,
  its explicit arguments. Any other binder whose type is headed by a class records the `class`:
  such a variable is a local instance too;
* `conclusion`, the type after the binders, and `signature`, as `#print` shows the header.

Types are printed on one line with Unicode `↦`, field notation, notation and coercion arrows
on, and deep terms in full: the settings closest to how Mathlib source is written. The scoped
entries of every namespace are activated, so scoped notation such as `≫` is printed as source
writes it, but no namespace is opened for name resolution, so constants print with their full
names. A string longer than `maxChars` is cut and ends in `…`. A constant whose processing
fails is written with an `error` field.
-/
import Lean

open Lean Meta

/-- Longest string written for one printed expression. -/
def maxChars : Nat := 4000

/-- Pretty-printer settings; see the module documentation. -/
def ppOptions : Options :=
  ({} : Options)
    |>.setBool `pp.unicode.fun true
    |>.setBool `pp.deepTerms true
    |>.set `pp.maxSteps (20000 : Nat)

/-- Cut a string to `maxChars` characters. -/
def clip (s : String) : String :=
  if s.length ≤ maxChars then s else (s.take maxChars).toString ++ "…"

/-- Print an expression on one line with `ppOptions`. -/
def ppStr (e : Expr) : MetaM String := do
  return clip ((← ppExpr e).pretty 1000000000)

/-- A declaration range as `[line, column, end line, end column]`. -/
def rangeJson (r : DeclarationRange) : Json :=
  toJson #[r.pos.line, r.pos.column, r.endPos.line, r.endPos.column]

/-- The name of a binder info. -/
def binderInfoStr : BinderInfo → String
  | .default => "default"
  | .implicit => "implicit"
  | .strictImplicit => "strictImplicit"
  | .instImplicit => "instImplicit"

/-- The kind of a `ConstantInfo`. -/
def constantKind : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "def"
  | .thmInfo _ => "theorem"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quot"
  | .inductInfo _ => "inductive"
  | .ctorInfo _ => "ctor"
  | .recInfo _ => "recursor"

/-- The kind a reader would name: an instance, structure or class before its constant kind. -/
def derivedKind (env : Environment) (name : Name) (info : ConstantInfo) : String :=
  match info with
  | .inductInfo _ =>
    if isClass env name then "class"
    else if isStructure env name then "structure"
    else "inductive"
  | .defnInfo _ | .thmInfo _ | .opaqueInfo _ | .axiomInfo _ =>
    if isInstanceCore env name then "instance" else constantKind info
  | _ => constantKind info

/-- The names of the predicates in the module documentation that hold for a constant. -/
def flagsOf (env : Environment) (name : Name) : Array String := Id.run do
  let checks : List (String × Bool) := [
    ("internal", name.isInternal),
    ("internal_detail", name.isInternalDetail),
    ("private", isPrivateName name),
    ("aux_recursor", isAuxRecursor env name),
    ("no_confusion", isNoConfusion env name),
    ("recursor", isRecCore env name),
    ("matcher", Meta.isMatcherCore env name),
    ("projection", env.isProjectionFn name),
    ("instance", isInstanceCore env name),
    ("class", isClass env name),
    ("structure", isStructure env name),
    ("deprecated", Linter.isDeprecated env name)]
  let mut flags := #[]
  for (flag, holds) in checks do
    if holds then flags := flags.push flag
  return flags

/-- The structure, field index, parameter count and parent of a projection function. -/
def projectionJson (env : Environment) (name : Name) : Option Json := do
  let info ← env.getProjectionFnInfo? name
  let structName ← env.getProjectionStructureName? name
  let field := match name with
    | .str _ s => Name.mkSimple s
    | _ => Name.anonymous
  let parent := isSubobjectField? env structName field
  return Json.mkObj [
    ("structure", toJson structName.toString), ("index", toJson info.i),
    ("params", toJson info.numParams), ("from_class", toJson info.fromClass),
    ("parent", toJson (parent.map (·.toString)))]

/-- Split off `optParam`, `autoParam`, `outParam` and `semiOutParam`. -/
def unwrap (type : Expr) : Option String × Expr × Option Expr :=
  if type.isOptParam then (some "optParam", type.appFn!.appArg!, some type.appArg!)
  else if type.isAutoParam then (some "autoParam", type.appFn!.appArg!, none)
  else if type.isOutParam then (some "outParam", type.appArg!, none)
  else if type.isSemiOutParam then (some "semiOutParam", type.appArg!, none)
  else (none, type, none)

/-- The head class of an instance binder's type, under its Pi binders, and its explicit
arguments. -/
def classFields (type : Expr) : MetaM (List (String × Json)) :=
  forallTelescope type fun pis body => do
    let head := body.getAppFn
    let args := body.getAppArgs
    let some className := head.constName? |
      return [("class", Json.null), ("pi", toJson pis.size)]
    let info ← getFunInfoNArgs head args.size
    let mut explicit := #[]
    for h : index in [0:args.size] do
      let isExplicit := match info.paramInfo[index]? with
        | some param => param.binderInfo.isExplicit
        | none => true
      if isExplicit then explicit := explicit.push (← ppStr args[index])
    return [("class", toJson className.toString), ("pi", toJson pis.size),
      ("args", toJson explicit)]

/-- One binder of a telescope; see the module documentation for the fields. -/
def binderJson (binders : Array Expr) (position : Nat) : MetaM Json := do
  let decl ← binders[position]!.fvarId!.getDecl
  let (wrapper, inner, default?) := unwrap decl.type
  let deps := (List.range position).filter fun earlier =>
    decl.type.containsFVar binders[earlier]!.fvarId!
  let mut fields : List (String × Json) := [
    ("name", toJson decl.userName.eraseMacroScopes.toString),
    ("info", toJson (binderInfoStr decl.binderInfo)),
    ("type", toJson (← ppStr inner)),
    ("deps", toJson deps)]
  if decl.userName.hasMacroScopes then
    fields := fields ++ [("hygienic", toJson true)]
  if let some kind := wrapper then
    fields := fields ++ [("wrapper", toJson kind)]
  if let some value := default? then
    fields := fields ++ [("default", toJson (← ppStr value))]
  if decl.binderInfo.isInstImplicit then
    fields := fields ++ (← classFields inner)
  else if let some head := inner.getForallBody.getAppFn.constName? then
    -- A class-typed variable in other brackets is still a local instance.
    if isClass (← getEnv) head then
      fields := fields ++ [("class", toJson head.toString)]
  return Json.mkObj fields

/-- The binders, conclusion and signature of a constant. -/
def telescopeFields (name : Name) (info : ConstantInfo) : MetaM (List (String × Json)) := do
  let fromType ← forallTelescope info.type fun binders body => do
    let mut json := #[]
    for position in [0:binders.size] do
      json := json.push (← binderJson binders position)
    return [("binders", Json.arr json), ("conclusion", toJson (← ppStr body))]
  let signature := clip ((← PrettyPrinter.ppSignature name).fmt.pretty 1000000000)
  return fromType ++ [("signature", toJson signature)]

/-- The record of one constant, with an `error` field when its telescope fails. -/
def constantJson (module : Name) (name : Name) (info : ConstantInfo) : MetaM Json := do
  let env ← getEnv
  let mut fields : List (String × Json) := [
    ("name", toJson name.toString), ("module", toJson module.toString),
    ("kind", toJson (derivedKind env name info)), ("constant", toJson (constantKind info)),
    ("flags", toJson (flagsOf env name))]
  if let some ranges := declRangeExt.find? env name then
    fields := fields ++ [("range", rangeJson ranges.range),
      ("selection", rangeJson ranges.selectionRange)]
  if let some projection := projectionJson env name then
    fields := fields ++ [("projection", projection)]
  if let .ctorInfo ctor := info then
    fields := fields ++ [("constructor", Json.mkObj [("inductive", toJson ctor.induct.toString),
      ("params", toJson ctor.numParams), ("fields", toJson ctor.numFields)])]
  let telescope ← tryCatchRuntimeEx (withCurrHeartbeats (telescopeFields name info))
    fun error => do return [("error", toJson (← error.toMessageData.toString))]
  return Json.mkObj (fields ++ telescope)

/-- Write the records of one group of modules to its own file. -/
def dumpGroup (env : Environment) (group : Array (Name × Name)) (path : System.FilePath) :
    IO Nat := do
  let handle ← IO.FS.Handle.mk path IO.FS.Mode.write
  let context : Core.Context := {
    fileName := "<DumpStatements>", fileMap := default, options := ppOptions,
    maxHeartbeats := 2000000 * 1000 }
  let mut failures := 0
  for (module, name) in group do
    let some info := env.find? name | continue
    let action : CoreM Json := (constantJson module name info).run' {} {}
    match ← (action.toIO context { env }).toBaseIO with
    | .ok (json, _) =>
      if (json.getObjVal? "error").isOk then failures := failures + 1
      handle.putStrLn json.compress
    | .error error =>
      failures := failures + 1
      handle.putStrLn (Json.mkObj [("name", toJson name.toString),
        ("module", toJson module.toString), ("error", toJson (toString error))]).compress
  handle.flush
  return failures

/-- Activate the scoped entries of every namespace, as `open` would, so that scoped notation
such as `≫` prints as source writes it. -/
def activateAllScopes (env : Environment) : IO Environment := do
  let action : CoreM Environment := do
    for namespaceName in env.getNamespaces.toList do
      activateScoped namespaceName
    getEnv
  let context : Core.Context := { fileName := "<DumpStatements>", fileMap := default }
  let (env, _) ← action.toIO context { env }
  return env

/-- Cut the constants into `count` contiguous groups of about equal size. -/
def groups (constants : Array (Name × Name)) (count : Nat) : Array (Array (Name × Name)) :=
  let size := (constants.size + count - 1) / max count 1
  (List.range count).toArray.map fun index =>
    constants.extract (index * size) ((index + 1) * size)

/-- Import the root modules and write the records; see the module documentation. -/
unsafe def main (args : List String) : IO UInt32 := do
  let (outPath, root, pfx, threads, namesPath) ← match args with
    | [o, r, p] => pure (o, r, p, 1, none)
    | [o, r, p, t] => pure (o, r, p, t.toNat!, none)
    | [o, r, p, t, n] => pure (o, r, p, t.toNat!, some n)
    | _ => do
      IO.eprintln "usage: DumpStatements OUT.jsonl ROOT_MODULES MODULE_PREFIX [THREADS] [NAMES.txt]"
      return 2
  let searchPath ← addSearchPathFromEnv {}
  initSearchPath (← findSysroot) searchPath
  enableInitializersExecution
  let roots := (root.splitOn ",").toArray.map fun r => ({ module := r.toName } : Import)
  let env ← activateAllScopes (← importModules roots {} (trustLevel := 1024) (loadExts := true))
  let names := env.header.moduleNames
  let mut constants : Array (Name × Name) := #[]
  let mut others : Array String := #[]
  for index in [0:names.size] do
    let module := names[index]!
    let data := env.header.moduleData[index]!
    if pfx.isPrefixOf module.toString then
      for name in data.constNames do
        constants := constants.push (module, name)
    else
      others := others ++ data.constNames.map fun name => s!"{module}\t{name}"
  if let some path := namesPath then
    IO.FS.writeFile path (String.intercalate "\n" others.toList ++ "\n")
  let parts := groups constants (max threads 1)
  let paths := (List.range parts.size).toArray.map fun index =>
    System.FilePath.mk s!"{outPath}.part{index}"
  let mut tasks := #[]
  for index in [0:parts.size] do
    tasks := tasks.push (← IO.asTask (dumpGroup env parts[index]! paths[index]!) .dedicated)
  let mut failures := 0
  for task in tasks do
    failures := failures + (← IO.ofExcept task.get)
  let out ← IO.FS.Handle.mk outPath IO.FS.Mode.write
  for path in paths do
    out.write (← IO.FS.readBinFile path)
    IO.FS.removeFile path
  out.flush
  IO.eprintln s!"DumpStatements: {constants.size} constants, {failures} with errors"
  return 0
