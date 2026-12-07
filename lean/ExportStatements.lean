/-
Export the exact statement of every constant of a built Lean package, one JSON object per line.

Usage, from the package's Lake workspace once its build is in place (for Mathlib,
`lake exe cache get` downloads it):

    lake env lean --run path/to/ExportStatements.lean OUT.jsonl PREFIX... [--import MODULE,...]
      [--scopes FILE]

Every module whose name is a PREFIX or lies below one is exported. The PREFIX modules are
imported unless `--import` names the modules to import instead. The first line describes the
export; every further line is one constant of a selected module, in the order of the
environment's module list and, within a module, in source order (constants without a
declaration range last). Nothing is filtered out: the `flags` of a constant say what Lean knows
about it, and the consumer decides what to index.

Each constant has `name`, `module`, `kind` (`theorem`, `def`, `abbrev`, `instance`,
`projection`, `class`, `structure`, `inductive`, `constructor`, `recursor`, `opaque`, `axiom`
or `quot`), `info` (the `ConstantInfo` constructor), `flags`, `binders` (kind and name of each
binder printed before the colon) and `type_constants`. It has `range` and `selection` (line,
column, end line, end column, as Lean records them) when Lean has a declaration range, `doc`
when it has a docstring, `signature` when printing succeeds, `extends` for a structure with
parents, and `value` for a definition whose value prints within the caps below. A `scoped`
instance has kind `instance` and the `instance` flag, although Lean registers it only where
its namespace is open. A name that more than one module lists is written once, by the module
that `Environment.getModuleIdxFor?` assigns it to, with the other modules in `also_in`, and
the header's `duplicates_dropped` counts the lines the selected modules leave out.

Signatures are printed the way `#check` prints a constant, with these options, chosen for a
reader that writes mathematics from them:
- no universe parameters after the name (`Type u` inside the type is kept);
- unnamed instance binders as `[Group G]` (Lean's own rule for inaccessible names);
- proofs inside terms as `⋯` (`pp.proofs` off), notation on;
- names in full, since the printer opens no namespace: `Polynomial.eval x p`, `Nat.Prime p`;
- scoped notation such as `π` or `≫` printed as the constant it stands for, unless
  `--scopes FILE` gives, for each constant, the namespace it is declared in and the `open`
  commands in effect there, as the source writes them (one JSON object per line with `name`,
  `namespace` and `opens`). Those commands are then run before the constant is printed, so
  the scoped notation of the namespaces they enter or open is used, and the header's
  `scoped_notation` is true. An anonymous instance or a constant an attribute generates,
  which the file cannot name, takes the scope of the closest constant before it in its
  module that the file names;
- coercions with their target type, `(↑n : ℝ)`, so that the type a cast lands in is stated;
- no abbreviation of deep terms (`pp.deepTerms`, `pp.maxSteps`): the text is cut only by the
  length caps below, and a cut is recorded in `signature_truncated` or `value_truncated`.

A signature in which two parts are different terms that print the same, such as the sides of
`a * b = a * b` when the two products use different structures, is printed again with the least
detail that tells them apart (see "Statements that print ambiguously" below). Its line then also
has `signature_plain`, the signature printed as above; `ambiguity`, which parts print the same
(`sides`, `hypothesis_conclusion`, `hypotheses`, `binder_types` or `subterms`);
`ambiguity_causes`, what tells them apart (`universe`, `binder_type`, `proof`, `instance`,
`implicit`, `notation`, `numeral` or `coercion`); and `disambiguation`, the detail added
(`universe_or_binder`, `proof_term`, `type_ascription`, `named_argument`, `function_name`,
`explicit_application`, `explicit_path`, `full_detail`, `explicit_signature`, or `unresolved`
when some pair prints alike at every level, and only the other pairs are shown apart).

A failure on one constant is recorded in its `errors` and does not stop the export. Only the
core `Lean` API is used, so the script runs in the workspace of any package; it has been run
with Lean 4.25.0 through 4.37.0-rc1.
-/
import Lean

open Lean Meta PrettyPrinter Delaborator
open Lean.PrettyPrinter.Delaborator.SubExpr (getExpr descend)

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

/-- Heartbeats (in thousands) allowed for looking for terms that print alike and printing the
signature again, which also prints parts of the signature on their own. -/
def ambiguityHeartbeats : Nat := 4 * stepHeartbeats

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

/-- The instances that modules declare `scoped`. `isInstanceCore` does not see them unless
their namespace is open. -/
def scopedInstances (env : Environment) : NameSet := Id.run do
  let mut names : NameSet := {}
  for index in [0:env.header.moduleNames.size] do
    for entry in instanceExtension.ext.getModuleEntries env index do
      if let .«scoped» _ e := entry then
        if let some name := e.globalName? then
          names := names.insert name
  return names

/-- The kind of a constant, from its `ConstantInfo` and Lean's own predicates. -/
def kindOf (env : Environment) (name : Name) (inst : Bool) : ConstantInfo → String
  | .thmInfo _ =>
    if env.isProjectionFn name then "projection"
    else if inst then "instance" else "theorem"
  | .defnInfo d =>
    if env.isProjectionFn name then "projection"
    else if inst then "instance"
    else match d.hints with
      | .abbrev => "abbrev"
      | _ => "def"
  | .opaqueInfo _ => if inst then "instance" else "opaque"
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
def flagsOf (env : Environment) (name : Name) (inst : Bool) (info : ConstantInfo) :
    Array String := Id.run do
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
    ("instance", inst),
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

/-- The constant's name, binders and type, as `#check` prints them, and the positions of the
subterms that the printer reached, by their child indices from the constant. -/
def signature (name : Name) : MetaM (Format × (Array Nat → Bool)) := do
  let info ← getConstInfo name
  let e := Expr.const name (info.levelParams.map mkLevelParam)
  let (stx, infos) ← delabCore e (delab := delabConstWithSignature (universes := false))
  return (← ppTerm ⟨stx⟩, fun path => infos.contains (SubExpr.Pos.ofArray path))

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

/-! ### Statements that print ambiguously

Two parts of a statement can be different terms that print the same, when what tells them
apart is something the printer leaves out: an implicit or instance argument, a universe level,
the binder type of a `fun`, a proof, or which of two functions sharing a notation is meant.
`MonCat.mul_of` then prints as `a * b = a * b`, and `Measurable.le` with a hypothesis that reads
like its conclusion. The parts compared are the binder types and the conclusion, each against
every other, with hypotheses and conclusion compared as printed; the explicit arguments of every
application in them, such as the two sides of an equation; and any two subterms whose printed
parts are the same terms, which finds `MeasurableSet s ↔ ∀ i, MeasurableSet s` with a different
structure on each side. The binder type of a `fun` counts as printed where a notation shows it, as
`⨆ i ∈ s, f i` shows `i ∈ s`. Terms that differ only in how their universe levels are written
(`max u v` and `max v u`), by a beta reduction, or in which of two variables with one name they
use, which their binders tell apart, state the same thing and are not counted. Two proofs count
only when they are printed, as `⋯`, and prove the same proposition: a proof's place in a term
says what it proves. When two parts differ but print the same, the signature is printed again
with the least detail that separates them, tried in this order, and showing one of several
differences when that is enough:
- `universe_or_binder`: only the universe levels or `fun` binder types that differ;
- `proof_term`: the proofs that differ, in full, when nothing else does;
- `type_ascription`: each part with its type, `(a * b : ↑(MonCat.of A)) = (a * b : A)`, when
  the types print differently;
- `named_argument`: the hidden arguments by name, `UniformEquicontinuous (uβ := ⨅ k, u k) F`;
- `function_name`: two different functions by their names instead of the notation, field
  notation or coercion arrow they share, `Subgroup.FG P ↔ Submonoid.FG P.toSubmonoid`;
- `explicit_application`: every argument of the applications that hide the difference, without
  field notation there;
- `explicit_path`: every argument, and no notation, field notation, coercion arrow or structure
  instance notation, in the terms from a difference up to the first that separates the parts,
  as when `↥S` leaves out which instance the membership in `S` uses;
- `full_detail`: everything `pp.all` shows, proofs included, in the differences and in the terms
  above them;
- `explicit_signature`: every argument in the whole signature, without field notation.
A notation can also leave out an explicit argument, as `⟦a⟧` leaves out the setoid of
`Quotient.mk s a`; `function_name` and `explicit_application` then also apply to the
application around it. The printer writes the type of a group of binders such as `{a b : ↥S}`
once, at the last binder, so detail added to the type of one binder of a group is added to all.
-/

/-- A subterm's position, as the child indices `SubExpr.Pos` pushes from the root: function
and argument of an application, domain and body of a binder, type, value and body of a `let`.
The type of a printed signature is child 1 of its root. -/
abbrev Path := Array Nat

/-- The position of argument `i` of an application with `n` arguments at `path`. -/
def argPath (path : Path) (n i : Nat) : Path := Id.run do
  let mut p := path
  for _ in [0:n - i - 1] do
    p := p.push 0
  return p.push 1

/-- A printing option set at one position. -/
structure Annotation where
  path : Path
  key : Name
  value : Bool := true

/-- The annotations at or below `base`, as options per position relative to it. -/
def optionsBelow (annotations : Array Annotation) (base : Path) : OptionsPerPos :=
  annotations.foldl (init := {}) fun acc a =>
    if base.isPrefixOf a.path then
      acc.insertAt (SubExpr.Pos.ofArray (a.path.extract base.size a.path.size)) a.key
        (DataValue.ofBool a.value)
    else acc

/-- Every argument, and no field notation, which can print two functions alike: `x.f`
for both `A.f x` and `B.f x.toB`. -/
def withExplicit (o : Options) : Options :=
  pp.fieldNotation.set (pp.explicit.set o true) false

/-- A step on the way from a compared part to a difference that the printer hides: an
implicit or instance argument, or the binder type of a `fun`. -/
structure Hidden where
  /-- The application or `fun` on each side. -/
  left : Path
  right : Path
  /-- The hidden argument on each side. -/
  leftArg : Path
  rightArg : Path
  /-- The parameter's name, anonymous for the binder type of a `fun`. -/
  name : Name
  binder : Bool
  inst : Bool
  /-- Whether the types of the two applications print differently. -/
  typesDiffer : Bool

/-- Two corresponding subterms of the compared parts that are not the same term. -/
structure Difference where
  left : Path
  right : Path
  leftTerm : Expr
  rightTerm : Expr
  hidden : Array Hidden
  /-- The same constant with other universe levels. -/
  levels : Bool
  /-- Whether the subterms are proofs, which the printer shows as `⋯`. -/
  proof : Bool := false
  /-- Whether the types of the two subterms print differently. -/
  typesDiffer : Bool
  /-- Whether each subterm is an instance applied to arguments, which a named or explicit
  argument would show by its name only, so its arguments are shown too. -/
  leftInstance : Bool := false
  rightInstance : Bool := false
  /-- The innermost applications that the subterms are explicit arguments of, whose notation
  can leave them out, as `⟦a⟧` leaves out the setoid of `Quotient.mk s a`. -/
  enclosing : Option (Path × Path) := none

/-- Two parts of a signature that print the same, and what tells them apart. -/
structure Ambiguity where
  kind : String
  left : Path
  right : Path
  leftTerm : Expr
  rightTerm : Expr
  differences : Array Difference

/-- Name and binder kind of each parameter, as far as a function's type shows them. -/
partial def binderList (type : Expr) (found : Array (Name × BinderInfo)) :
    Array (Name × BinderInfo) :=
  match type with
  | .forallE n _ body info => binderList body (found.push (n, info))
  | _ => found

/-- The parameters of the head of an application, none when its type cannot be inferred. -/
def parameters (f : Expr) : MetaM (Array (Name × BinderInfo)) :=
  try return binderList (← inferType f) #[] catch _ => return #[]

/-- A term printed on its own, with options at some of its positions. -/
def printTerm (e : Expr) (options : OptionsPerPos) (explicit : Bool := false) : MetaM String := do
  let print : MetaM String := do
    let (stx, _) ← delabCore e options
      (delab := withOptions (pp.piBinderTypes.set · true) Delaborator.delab)
    return (← ppTerm ⟨stx⟩).pretty 1000000
  if explicit then withOptions withExplicit print else print

/-- Whether two terms have types that print differently. -/
def typesDiffer (a b : Expr) : MetaM Bool := do
  try
    return (← printTerm (← inferType a) {}) != (← printTerm (← inferType b) {})
  catch _ => return false

/-- Whether a term is a proof, `false` when that cannot be decided. -/
def proofTerm (e : Expr) : MetaM Bool := try isProof e catch _ => return false

/-- The position of the head of an application with `n` arguments at `path`. -/
def headPath (path : Path) (n : Nat) : Path := Id.run do
  let mut p := path
  for _ in [0:n] do
    p := p.push 0
  return p

/-- Whether two terms are the same up to beta reduction, metadata and the way their universe
levels are written: `max u v` and `max v u` are one level. Such terms state the same thing,
although the printer can show them differently. -/
partial def sameTerm (a b : Expr) : Bool :=
  a == b ||
    match a.consumeMData.headBeta, b.consumeMData.headBeta with
    | .app f x, .app g y => sameTerm f g && sameTerm x y
    | .const n us, .const m vs =>
      n == m && us.length == vs.length && (us.zip vs).all fun (u, v) => u.isEquiv v
    | .sort u, .sort v => u.isEquiv v
    | .lam _ t body _, .lam _ t' body' _ | .forallE _ t body _, .forallE _ t' body' _ =>
      sameTerm t t' && sameTerm body body'
    | .letE _ t v body _, .letE _ t' v' body' _ =>
      sameTerm t t' && sameTerm v v' && sameTerm body body'
    | .proj s i x, .proj s' i' y => s == s' && i == i' && sameTerm x y
    | x, y => x == y

/-- The name a local variable is printed with. -/
def userName (e : Expr) : MetaM Name := do
  return (← e.fvarId!.getDecl).userName

/-- Whether two proofs prove the same proposition as far as their types show, `false` when that
cannot be decided. -/
def sameProposition (a b : Expr) : MetaM Bool := do
  try return sameTerm (← inferType a) (← inferType b) catch _ => return false

/-- The type of parameter `i` of `f` applied to `args`, if it can be found. -/
def domainAt (f : Expr) (args : Array Expr) (i : Nat) : MetaM (Option Expr) := do
  try
    match ← whnf (← instantiateForall (← inferType f) (args.extract 0 i)) with
    | .forallE _ d _ _ => return some d
    | _ => return none
  catch _ => return none

/-- Whether arguments `i` and `j` of `f` have one type by the type of `f`, as the two sides of an
equation do. -/
def sameDomain (f : Expr) (args : Array Expr) (i j : Nat) : MetaM Bool := do
  match ← domainAt f args i, ← domainAt f args j with
  | some d, some d' => return sameTerm d d'
  | _, _ => return false

/-- The differences between two terms, found by walking both in step. Two terms that are the
same up to `sameTerm` do not differ. Neither do two local variables reached without a hidden
step, which the signature names apart, or two with the same name, which their binders tell
apart. Two proofs of one proposition that the printer shows as `⋯` differ as a whole, and the walk
does not enter them. Two proofs of different propositions, such as two fields of a structure,
are told apart by where they stand, and a proof inside a hidden argument is not printed at all,
so neither counts. `typed` records that the two terms are known to have one type, as two
arguments of one function after the same earlier arguments do. -/
partial def differences (a b : Expr) (pa pb : Path) (hidden : Array Hidden)
    (typed : Bool := false) : MetaM (Array Difference) := do
  if sameTerm a b then return #[]
  if a.isFVar && b.isFVar then
    if hidden.isEmpty || (← userName a) == (← userName b) then return #[]
  if ← proofTerm a then
    if hidden.any (!·.binder) then return #[]
    if !typed then
      unless ← sameProposition a b do return #[]
    return #[{ left := pa, right := pb, leftTerm := a, rightTerm := b, hidden, levels := false,
               proof := true, typesDiffer := false }]
  let here : MetaM (Array Difference) := do
    let typed ← if hidden.any (!·.binder) then pure false else typesDiffer a b
    let env ← getEnv
    let instanceApp (e : Expr) := e.isApp && e.getAppFn.isConst &&
      isInstanceCore env e.getAppFn.constName!
    let found : Difference :=
      { left := pa, right := pb, leftTerm := a, rightTerm := b, hidden, levels := false,
        typesDiffer := typed, leftInstance := instanceApp a, rightInstance := instanceApp b }
    return #[found]
  match a, b with
  | .mdata _ a', _ => differences a' b pa pb hidden
  | _, .mdata _ b' => differences a b' pa pb hidden
  | .app .., .app .. =>
    let fa := a.getAppFn
    let fb := b.getAppFn
    let n := a.getAppNumArgs
    let sameConst := fa.isConst && fb.isConst && fa.constName! == fb.constName!
    if !(fa == fb || sameConst) || n != b.getAppNumArgs then return ← here
    let params ← parameters fa
    let xs := a.getAppArgs
    let ys := b.getAppArgs
    let mut found : Array Difference := #[]
    -- Other universe levels of the head usually follow from other arguments, which then
    -- tell the terms apart by themselves.
    let same := (List.range n).map fun i => sameTerm xs[i]! ys[i]!
    if !sameTerm fa fb && same.all id then
      found := found.push
        { left := headPath pa n, right := headPath pb n, leftTerm := fa, rightTerm := fb,
          hidden, levels := true, typesDiffer := false }
    let hiddenArg := (List.range n).any fun i =>
      !same[i]! && !((params[i]?.map (·.2.isExplicit)).getD true)
    let typed ← if hiddenArg && !hidden.any (!·.binder) then typesDiffer a b else pure false
    for i in [0:n] do
      if same[i]! then continue
      let (name, info) := params[i]?.getD (.anonymous, .default)
      let la := argPath pa n i
      let lb := argPath pb n i
      let steps := if info.isExplicit then hidden else hidden.push
        { left := pa, right := pb, leftArg := la, rightArg := lb, name, binder := false,
          inst := info.isInstImplicit, typesDiffer := typed }
      let typed := sameTerm fa fb && (List.range i).all (same[·]!)
      let inside ← differences xs[i]! ys[i]! la lb steps typed
      found := found ++ inside.map fun d =>
        if d.enclosing.isNone then { d with enclosing := some (pa, pb) } else d
    return found
  | .const n _, .const m _ =>
    if n == m then
      return #[{ left := pa, right := pb, leftTerm := a, rightTerm := b, hidden, levels := true,
                 typesDiffer := false }]
    here
  | .lam n t body info, .lam _ t' body' _ =>
    let step : Hidden :=
      { left := pa, right := pb, leftArg := pa.push 0, rightArg := pb.push 0,
        name := .anonymous, binder := true, inst := false, typesDiffer := false }
    let inDomain ← differences t t' (pa.push 0) (pb.push 0) (hidden.push step)
    let inBody ← withLocalDecl n info t fun x =>
      differences (body.instantiate1 x) (body'.instantiate1 x) (pa.push 1) (pb.push 1) hidden
    return inDomain ++ inBody
  | .forallE n t body info, .forallE _ t' body' _ =>
    let inDomain ← differences t t' (pa.push 0) (pb.push 0) hidden
    let inBody ← withLocalDecl n info t fun x =>
      differences (body.instantiate1 x) (body'.instantiate1 x) (pa.push 1) (pb.push 1) hidden
    return inDomain ++ inBody
  | .letE n t v body _, .letE _ t' v' body' _ =>
    let inType ← differences t t' (pa.push 0) (pb.push 0) hidden
    let inValue ← differences v v' (pa.push 1) (pb.push 1) hidden
    let inBody ← withLetDecl n t v fun x =>
      differences (body.instantiate1 x) (body'.instantiate1 x) (pa.push 2) (pb.push 2) hidden
    return inType ++ inValue ++ inBody
  | .proj s i x, .proj s' i' y =>
    if s == s' && i == i' then differences x y (pa.push 0) (pb.push 0) hidden else here
  | _, _ => here

/-- The differences of two parts that print the same. Proofs count only when nothing else
differs: any two proofs of one proposition are equal, and printing them adds the most text. -/
def hiddenDifferences (a b : Expr) (pa pb : Path) (typed : Bool := false) :
    MetaM (Array Difference) := do
  let found ← differences a b pa pb #[] typed
  let terms := found.filter (!·.proof)
  return if terms.isEmpty then found else terms

/-- Whether a term is a proposition, `false` when that cannot be decided. -/
def proposition (e : Expr) : MetaM Bool := try isProp e catch _ => return false

/-- Whether each of `n` arguments of `f` is explicit, so printed, as far as the type of `f` shows;
an argument beyond its parameters, or of a head whose type is not at hand, counts as explicit. -/
def shownArgs (f : Expr) (n : Nat) : MetaM (Array Bool) := do
  let params ← match f with
    | .const c _ =>
      pure ((((← getEnv).find? c).map fun info => binderList info.type #[]).getD #[])
    | .fvar _ => parameters f
    | _ => pure #[]
  return (Array.range n).map fun i => (params[i]?.map (·.2.isExplicit)).getD true

/-- Placeholder for what the printer leaves out. -/
def hole : Expr := .const `_ []

/-- Whether a constant projects a structure onto one of its parents. Field notation leaves such a
projection out, printing `x.toB.f` as `x.f`. -/
def parentProjection (env : Environment) (c : Name) : Bool :=
  match env.getProjectionFnInfo? c with
  | some info =>
    match getStructureInfo? env info.ctorName.getPrefix with
    | some s => s.fieldInfo.any fun field => field.projFn == c && field.subobject?.isSome
    | none => false
  | none => false

/-- Whether an argument prints as `⋯`: a proof that is not a variable or a constant. A term with
loose bound variables has no type to check and counts as no proof. -/
def omittedProof (e : Expr) : MetaM Bool := do
  let e := e.consumeMData
  if e.isFVar || e.isConst || e.hasLooseBVars then return false
  proofTerm e

/-- What the printer shows of a term, as a term: the heads of applications, which notation can
hide, become a placeholder, and hidden arguments, proofs, universe levels, the binder types of
`fun` and projections onto a parent structure are left out. Two terms that print the same have
the same skeleton, except when a notation hides an explicit argument or stands for applications
of different shapes. -/
partial def skeleton (e : Expr) (cache : IO.Ref (Std.HashMap Expr Expr)) : MetaM Expr := do
  if let some k := (← cache.get)[e]? then return k
  let k ← match e with
    | .app .. => do
      let f := e.getAppFn
      let args := e.getAppArgs
      let shown ← shownArgs f args.size
      let explicit := (List.range args.size).filter (shown[·]!)
      let collapsed ← if f.isConst && explicit.length == 1 &&
          parentProjection (← getEnv) f.constName! then
        -- A projection that is also a coercion prints as `↑x`.
        pure (← getCoeFnInfo? f.constName!).isNone
      else pure false
      if collapsed then
        skeleton args[explicit[0]!]! cache
      else
        let head ← if f.isConst then pure hole else skeleton f cache
        let mut keys := #[]
        for i in explicit do
          let arg := args[i]!
          keys := keys.push (← if ← omittedProof arg then pure hole else skeleton arg cache)
        pure (mkAppN head keys)
    | .const .. => pure hole
    | .lam n t b bi =>
      withLocalDecl n bi t fun x => do
        return .lam n hole ((← skeleton (b.instantiate1 x) cache).abstract #[x]) bi
    | .forallE n t b bi => do
      let kt ← skeleton t cache
      withLocalDecl n bi t fun x => do
        return .forallE n kt ((← skeleton (b.instantiate1 x) cache).abstract #[x]) bi
    | .letE n t v b nd => do
      let kt ← skeleton t cache
      let kv ← skeleton v cache
      withLetDecl n t v fun x => do
        return .letE n kt kv ((← skeleton (b.instantiate1 x) cache).abstract #[x]) nd
    | .mdata _ b => skeleton b cache
    | .proj s i b => return .proj s i (← skeleton b cache)
    | _ => pure e
  cache.modify (·.insert e k)
  return k

/-- The last component of the name of a proposition's head, which is what field notation prints
of it: `FG` for both `Subgroup.FG P` and `Submonoid.FG P.toSubmonoid`. Two propositions with
different words at the head are taken to print differently. -/
def headWord (e : Expr) : String :=
  match e.consumeMData.getAppFn with
  | .const (.str _ word) _ => word
  | .const c _ => c.toString
  | .fvar _ => "variable"
  | _ => ""

/-- Compare two corresponding parts, and visit them as an ambiguity of `kind` when they differ
but print the same. They are printed only when their skeletons agree; a part that prints as `⋯`
has the placeholder as its skeleton. `typed` tells whether the parts are known to have one type. -/
def comparePair (kind : String) (a b : Expr) (pa pb : Path)
    (cache : IO.Ref (Std.HashMap Expr Expr)) (visit : Ambiguity → MetaM Unit)
    (typed : MetaM Bool := pure false) : MetaM Unit := do
  if sameTerm a b then return
  let key (e : Expr) : MetaM Expr := do
    if ← omittedProof e then return hole else skeleton e cache
  if (← key a) != (← key b) then return
  if (← printTerm a {}) != (← printTerm b {}) then return
  let diffs ← hiddenDifferences a b pa pb (← if ← proofTerm a then typed else pure false)
  unless diffs.isEmpty do
    visit { kind, left := pa, right := pb, leftTerm := a, rightTerm := b, differences := diffs }

/-- Visit the pairs of explicit arguments of one application inside `e` that differ but print the
same, such as the two sides of an equation, each in its local context. Hidden arguments are not
searched, since they are not printed; `budget` bounds the number of terms visited. -/
partial def sides (e : Expr) (path : Path) (cache : IO.Ref (Std.HashMap Expr Expr))
    (visit : Ambiguity → MetaM Unit) (budget : IO.Ref Nat) : MetaM Unit := do
  if (← budget.get) == 0 then return
  budget.modify (· - 1)
  match e with
  | .app .. =>
    let f := e.getAppFn
    let args := e.getAppArgs
    let shown ← shownArgs f args.size
    let explicit := (List.range args.size).filter (shown[·]!)
    if f.isConst then
      for i in explicit do
        for j in explicit do
          if i < j then
            comparePair "sides" args[i]! args[j]! (argPath path args.size i)
              (argPath path args.size j) cache visit (sameDomain f args i j)
    for i in explicit do
      sides args[i]! (argPath path args.size i) cache visit budget
  | .lam n t body info | .forallE n t body info =>
    sides t (path.push 0) cache visit budget
    withLocalDecl n info t fun x =>
      sides (body.instantiate1 x) (path.push 1) cache visit budget
  | .letE n t v body _ =>
    sides v (path.push 1) cache visit budget
    withLetDecl n t v fun x => sides (body.instantiate1 x) (path.push 2) cache visit budget
  | .mdata _ body => sides body path cache visit budget
  | .proj _ _ body => sides body (path.push 0) cache visit budget
  | _ => return

/-- A subterm seen while looking for others that print the same. -/
structure Seen where
  term : Expr
  path : Path
  deriving Inhabited

/-- The key of what the printer shows of `e`: the heads of applications and their printed
arguments, with a placeholder for each hidden argument and proof, computed for every subterm below
`e`. The binder type of a `fun` counts as printed when `reached` holds at its position, as it does
in `⨆ i ∈ s, f i`, which shows the binder type `i ∈ s` of the `fun` that `⨆` applies to. Each
subterm whose key is that of an earlier, different subterm is visited with it as an ambiguity of
kind `subterms`, once it is confirmed that the two print the same. Pairs whose paths are in
`reported` were visited already. -/
partial def subterms (e : Expr) (path : Path) (seen : IO.Ref (Std.HashMap Expr (Array Seen)))
    (reported : Std.HashSet (Path × Path)) (reached : Path → Bool)
    (visit : Ambiguity → MetaM Unit) (budget : IO.Ref Nat) : MetaM Expr := do
  if (← budget.get) == 0 then return e
  budget.modify (· - 1)
  let recur (e : Expr) (path : Path) := subterms e path seen reported reached visit budget
  let key ← match e with
    | .app .. => do
      let f := e.getAppFn
      let args := e.getAppArgs
      let n := args.size
      let shown ← shownArgs f n
      let head ← if f.isConst then pure (Expr.const f.constName! [])
        else recur f (headPath path n)
      let mut keys := #[]
      for i in [0:n] do
        let printed := shown[i]! && !(← omittedProof args[i]!)
        keys := keys.push (← if printed then recur args[i]! (argPath path n i) else pure hole)
      pure (mkAppN head keys)
    | .const c _ => pure (.const c [])
    | .lam n t b bi => do
      let kt ← if reached (path.push 0) then recur t (path.push 0) else pure hole
      withLocalDecl n bi t fun x => do
        let kb ← recur (b.instantiate1 x) (path.push 1)
        return .lam n kt (kb.abstract #[x]) bi
    | .forallE n t b bi => do
      let kt ← recur t (path.push 0)
      withLocalDecl n bi t fun x => do
        let kb ← recur (b.instantiate1 x) (path.push 1)
        return .forallE n kt (kb.abstract #[x]) bi
    | .letE n t v b nd => do
      let kt ← recur t (path.push 0)
      let kv ← recur v (path.push 1)
      withLetDecl n t v fun x => do
        let kb ← recur (b.instantiate1 x) (path.push 2)
        return .letE n kt kv (kb.abstract #[x]) nd
    | .mdata _ b => recur b path
    | .proj s i b => return .proj s i (← recur b (path.push 0))
    | _ => pure e
  if e.isApp || e.isLambda || e.isProj || (e.isConst && !e.constLevels!.isEmpty) then
    match (← seen.get)[key]? with
    | none => seen.modify (·.insert key #[⟨e, path⟩])
    | some earlier =>
      unless earlier.any (·.term == e) do
        let first := earlier[0]!
        let lctx ← getLCtx
        let inScope := !first.term.hasAnyFVar (!lctx.contains ·)
        if inScope && !reported.contains (first.path, path) then
          try
            if (← printTerm first.term {}) == (← printTerm e {}) then
              let diffs ← hiddenDifferences first.term e first.path path
              unless diffs.isEmpty do
                visit
                  { kind := "subterms", left := first.path, right := path,
                    leftTerm := first.term, rightTerm := e, differences := diffs }
          catch _ => pure ()
        if earlier.size < 4 then seen.modify (·.insert key (earlier.push ⟨e, path⟩))
  return key

/-- Visit every pair of parts of a signature that differ but print the same, each in its local
context: binder types and the conclusion against each other, the explicit arguments of each
application in them, and any two subterms that the printer shows alike. `reached` tells the
positions that the printer reached in the signature. -/
def forAmbiguities (type : Expr) (reached : Path → Bool) (visit : Ambiguity → MetaM Unit) :
    MetaM Unit :=
  forallTelescope type fun xs body => do
    -- The signature names binders apart, as `x✝` and `x✝¹`, but parts printed on their own
    -- would show both as `x✝`; such binders get names that stay apart.
    let mut lctx ← getLCtx
    let mut names : Std.HashSet Name := {}
    for i in [0:xs.size] do
      let id := xs[i]!.fvarId!
      let n := (← id.getDecl).userName
      if n.hasMacroScopes || names.contains n then
        lctx := lctx.setUserName id (Name.mkSimple s!"{n.eraseMacroScopes}✝{i}")
      names := names.insert n
    withLCtx lctx (← getLocalInstances) do
      let mut parts : Array (Path × Expr × Bool) := #[]
      let mut spine : Path := #[1]
      for x in xs do
        let domain ← inferType x
        parts := parts.push (spine.push 0, domain, ← proposition domain)
        spine := spine.push 1
      parts := parts.push (spine, body, ← proposition body)
      let reported ← IO.mkRef ({} : Std.HashSet (Path × Path))
      let record (a : Ambiguity) : MetaM Unit := do
        reported.modify (·.insert (a.left, a.right))
        visit a
      let cache ← IO.mkRef ({} : Std.HashMap Expr Expr)
      -- Hypotheses and the conclusion are compared as printed, since a notation such as `⟦a⟧`
      -- can hide an explicit argument, which the skeleton keeps. Each is printed once.
      let printed ← IO.mkRef ({} : Std.HashMap Nat String)
      let text (i : Nat) : MetaM String := do
        if let some t := (← printed.get)[i]? then return t
        let t ← printTerm parts[i]!.2.1 {}
        printed.modify (·.insert i t)
        return t
      let last := parts.size - 1
      for i in [0:parts.size] do
        for j in [i + 1:parts.size] do
          let (pi, ei, propI) := parts[i]!
          let (pj, ej, propJ) := parts[j]!
          if !(propI && propJ) then
            comparePair "binder_types" ei ej pi pj cache record
            continue
          let kind := if j == last then "hypothesis_conclusion" else "hypotheses"
          if sameTerm ei ej || headWord ei != headWord ej then continue
          if (← text i) != (← text j) then continue
          let diffs ← hiddenDifferences ei ej pi pj
          unless diffs.isEmpty do
            record { kind, left := pi, right := pj, leftTerm := ei, rightTerm := ej,
                     differences := diffs }
      let budget ← IO.mkRef 4000
      for (path, e, _) in parts do
        sides e path cache record budget
      let seen ← IO.mkRef ({} : Std.HashMap Expr (Array Seen))
      let budget ← IO.mkRef 4000
      let reported ← reported.get
      for (path, e, _) in parts do
        discard <| subterms e path seen reported reached visit budget

/-- What tells two parts apart, for counting: `universe`, `binder_type`, `proof`, `instance`,
`implicit`, or `notation` when they are different functions printed with one notation. -/
def causesOf (d : Difference) : Array String :=
  let steps := d.hidden.filter (!·.binder)
  let base := if d.levels then #["universe"] else #[]
  let base := if d.hidden.any (·.binder) then base.push "binder_type" else base
  let base := if d.proof then base.push "proof" else base
  if steps.any (·.inst) then base.push "instance"
  else if !steps.isEmpty then base.push "implicit"
  else if base.isEmpty then #["notation"] else base

/-- One option at the positions of two corresponding subterms. -/
def onBoth (left right : Path) (key : Name) (value : Bool := true) : Array Annotation :=
  #[⟨left, key, value⟩, ⟨right, key, value⟩]

/-- The positions of a term and of the terms below it, at most `limit` of them. -/
partial def subtreePaths (e : Expr) (path : Path) (limit : Nat) : Array Path :=
  go e path #[]
where
  go (e : Expr) (p : Path) (found : Array Path) : Array Path :=
    if found.size ≥ limit then found else
    match e with
    | .mdata _ body => go body p found
    | .app f x => go x (p.push 1) (go f (p.push 0) (found.push p))
    | .lam _ t body _ | .forallE _ t body _ =>
      go body (p.push 1) (go t (p.push 0) (found.push p))
    | .letE _ t v body _ => go body (p.push 2) (go v (p.push 1) (go t (p.push 0) (found.push p)))
    | .proj _ _ body => go body (p.push 0) (found.push p)
    | _ => found.push p

/-- Most positions of each subterm that an option is set at, so that what lies below the
subterm is printed with it. -/
def subtreeLimit : Nat := 200

/-- An option at every position of the two subterms of a difference. -/
def throughout (d : Difference) (key : Name) : Array Annotation :=
  (subtreePaths d.leftTerm d.left subtreeLimit ++ subtreePaths d.rightTerm d.right subtreeLimit).map
    (⟨·, key, true⟩)

/-- What a difference shows at every level that can show it: the universe levels and `fun`
binder types that differ, and the proofs that differ, printed in full. -/
def alwaysShown (d : Difference) : Array Annotation := Id.run do
  let mut notes : Array Annotation := #[]
  for h in d.hidden do
    if h.binder then notes := notes ++ onBoth h.left h.right `pp.funBinderTypes
  if d.levels then notes := notes ++ onBoth d.left d.right `pp.universes
  if d.proof then notes := notes ++ throughout d `pp.proofs
  return notes

/-- The functions of two applications by name, without the notation, field notation or coercion
arrow that can print two functions alike. -/
def namedFunctions (left right : Path) : Array Annotation :=
  onBoth left right `pp.notation false ++ onBoth left right `pp.fieldNotation false ++
    onBoth left right `pp.coercions false

/-- Every argument of two applications, without field notation. -/
def explicitApplications (left right : Path) : Array Annotation :=
  onBoth left right `pp.explicit ++ onBoth left right `pp.fieldNotation false

/-- The annotations for one difference at a level, or `none` when the level cannot show it:
`1` universe levels and `fun` binder types only, `2` proofs, `3` type ascriptions, `4` named
arguments, `5` functions by name, `6` explicit applications. What `alwaysShown` adds is shown at
every level, proofs from `2` on. -/
def annotate (level : Nat) (d : Difference) : Option (Array Annotation) := Id.run do
  if d.proof && level < 2 then return none
  let mut notes := alwaysShown d
  let steps := d.hidden.filter (!·.binder)
  let shownAlready := steps.isEmpty && (d.levels || d.proof || !d.hidden.isEmpty)
  if shownAlready then return some notes
  match level with
  | 3 =>
    match steps[0]? with
    | some s =>
      if !s.typesDiffer then return none
      return some (notes ++ onBoth s.left s.right `pp.analysis.needsType)
    | none =>
      if !d.typesDiffer then return none
      return some (notes ++ onBoth d.left d.right `pp.analysis.needsType)
  | 4 =>
    if steps.isEmpty then return none
    if d.leftInstance then notes := notes.push ⟨d.left, `pp.explicit, true⟩
    if d.rightInstance then notes := notes.push ⟨d.right, `pp.explicit, true⟩
    for s in steps do
      if s.name.isAnonymous || s.name.hasMacroScopes then return none
      notes := notes ++ onBoth s.leftArg s.rightArg `pp.analysis.namedArg
    return some notes
  | 5 =>
    if !steps.isEmpty then return none
    return some (notes ++ namedFunctions d.left d.right)
  | 6 =>
    if steps.isEmpty then return some (notes ++ explicitApplications d.left d.right)
    if d.leftInstance then notes := notes.push ⟨d.left, `pp.explicit, true⟩
    if d.rightInstance then notes := notes.push ⟨d.right, `pp.explicit, true⟩
    for s in steps do
      notes := notes ++ onBoth s.left s.right `pp.explicit
    return some notes
  | _ => return none

/-- The annotations, with a copy of each at the corresponding position in the type of every
binder that follows its binder with the same type. The printer groups such binders, as in
`{b d : ↥S}`, and prints their type at the last of them. `e` is the term at `base`. -/
partial def spreadToGroups (e : Expr) (base : Path) (notes : Array Annotation) :
    Array Annotation :=
  notes.foldl (init := notes) fun found a =>
    if base.isPrefixOf a.path then
      found ++ copies e (a.path.extract base.size a.path.size).toList base a
    else found
where
  copies (e : Expr) (rest : List Nat) (here : Path) (a : Annotation) : Array Annotation :=
    match rest, e with
    | [], _ => #[]
    | _, .mdata _ body => copies body rest here a
    | 0 :: tail, .forallE _ t body info | 0 :: tail, .lam _ t body info =>
      copies t tail (here.push 0) a ++
        following (t.liftLooseBVars 0 1) info tail body (here.push 1) a
    | 1 :: tail, .forallE _ _ body _ | 1 :: tail, .lam _ _ body _ =>
      copies body tail (here.push 1) a
    | 0 :: tail, .app f _ => copies f tail (here.push 0) a
    | 1 :: tail, .app _ x => copies x tail (here.push 1) a
    | 0 :: tail, .letE _ t _ _ _ => copies t tail (here.push 0) a
    | 1 :: tail, .letE _ _ v _ _ => copies v tail (here.push 1) a
    | 2 :: tail, .letE _ _ _ body _ => copies body tail (here.push 2) a
    | 0 :: tail, .proj _ _ body => copies body tail (here.push 0) a
    | _, _ => #[]
  /-- Copies in the binders of `e` that have the binder type `type`, written under them. -/
  following (type : Expr) (info : BinderInfo) (tail : List Nat) (e : Expr) (here : Path)
      (a : Annotation) : Array Annotation :=
    match e with
    | .forallE _ t body i | .lam _ t body i =>
      if t == type && i == info && !i.isInstImplicit then
        let path := here.push 0 ++ tail.toArray
        #[{ a with path }] ++ copies t tail (here.push 0) a ++
          following (type.liftLooseBVars 0 1) info tail body (here.push 1) a
      else #[]
    | _ => #[]

/-- Whether two parts print differently under some annotations. -/
def separated (a : Ambiguity) (notes : Array Annotation) (explicit : Bool) : MetaM Bool := do
  let l ← printTerm a.leftTerm (optionsBelow (spreadToGroups a.leftTerm a.left notes) a.left)
    explicit
  let r ← printTerm a.rightTerm (optionsBelow (spreadToGroups a.rightTerm a.right notes) a.right)
    explicit
  return l != r

/-- The positions from a part down to a subterm of it, the part's own first. -/
def pathDown (root target : Path) : Array Path :=
  (Array.range (target.size - root.size + 1)).map fun k => target.extract 0 (root.size + k)

/-- Every argument, and no notation, field notation, coercion arrow or structure instance
notation, at one position. -/
def explicitAt (p : Path) : Array Annotation :=
  #[⟨p, `pp.explicit, true⟩, ⟨p, `pp.notation, false⟩, ⟨p, `pp.fieldNotation, false⟩,
    ⟨p, `pp.coercions, false⟩, ⟨p, `pp.structureInstances, false⟩, ⟨p, `pp.funBinderTypes, true⟩]

/-- What `pp.all` shows, proofs included, at one position. -/
def allAt (p : Path) : Array Annotation :=
  #[⟨p, `pp.all, true⟩, ⟨p, `pp.proofs, true⟩]

/-- The annotations of level `7` for one difference: `explicitAt` at the difference and at the
terms above it, up to the first that separates the parts, or `none` if the part itself does
not. -/
def explicitPath (a : Ambiguity) (d : Difference) : MetaM (Option (Array Annotation)) := do
  let left := pathDown a.left d.left
  let right := pathDown a.right d.right
  let mut notes := alwaysShown d
  for k in [0:min left.size right.size] do
    notes := notes ++ explicitAt left[left.size - 1 - k]! ++ explicitAt right[right.size - 1 - k]!
    if ← separated a notes false then return some notes
  return none

/-- The annotations of level `8`: `allAt` at the differences, at every term below them and at
every term above them up to the parts. -/
def fullDetail (a : Ambiguity) : Array Annotation :=
  a.differences.foldl (init := #[]) fun notes d =>
    notes ++ alwaysShown d ++ throughout d `pp.all ++ throughout d `pp.proofs ++
      ((pathDown a.left d.left ++ pathDown a.right d.right).flatMap allAt)

/-- The lowest level that separates two parts, with its annotations: `7` shows every argument of
the terms from a difference up to the parts, `8` everything about them, `9` is the whole
signature with every argument, `10` none of them. -/
def chooseLevel (a : Ambiguity) : MetaM (Nat × Array Annotation) := do
  for level in [1, 2, 3, 4, 5, 6] do
    -- One difference is often enough, as when a hidden argument differs and so do terms
    -- inside the explicit arguments that depend on it.
    for d in a.differences do
      if let some notes := annotate level d then
        if ← separated a notes false then return (level, notes)
    let notes := a.differences.filterMap (annotate level)
    if notes.size == a.differences.size then
      let notes := notes.foldl (· ++ ·) #[]
      if ← separated a notes false then return (level, notes)
    -- A notation can leave out the argument that differs, as `⟦a⟧` leaves out the setoid, so
    -- the application around it is printed the same way.
    if level ≥ 5 then
      for d in a.differences do
        if let (some notes, some (l, r)) := (annotate level d, d.enclosing) then
          let around := if level == 5 then namedFunctions l r else explicitApplications l r
          if ← separated a (notes ++ around) false then return (level, notes ++ around)
  -- A notation further up can leave out the whole application, as `↥S` leaves out the
  -- membership inside `Subtype fun x => x ∈ S`.
  for d in a.differences do
    if let some notes ← explicitPath a d then return (7, notes)
  let notes := fullDetail a
  if ← separated a notes false then return (8, notes)
  if ← separated a #[] true then return (9, #[]) else return (10, #[])

/-- The names of the levels, by number. -/
def levelName : Nat → String
  | 0 => "none"
  | 1 => "universe_or_binder"
  | 2 => "proof_term"
  | 3 => "type_ascription"
  | 4 => "named_argument"
  | 5 => "function_name"
  | 6 => "explicit_application"
  | 7 => "explicit_path"
  | 8 => "full_detail"
  | 9 => "explicit_signature"
  | _ => "unresolved"

/-- The signature printed with options at chosen positions. `delabForallParamsWithSignature`
drops options below the colon, so the type after it is printed again with them. -/
def signatureWith (name : Name) (notes : Array Annotation) (explicit : Bool) : MetaM Format := do
  let info ← getConstInfo name
  let e := Expr.const name (info.levelParams.map mkLevelParam)
  let options := optionsBelow (spreadToGroups info.type #[1] notes) #[]
  let withNotes : Delab := do
    let c ← getExpr
    let idStx ← descend c 0 <|
      withOptions (fun o => pp.explicit.set (pp.fullNames.set (pp.universes.set o false) true)
        false) delabConst
    descend (← inferType c) 1 <|
      delabForallParamsWithSignature fun groups _ => do
        let merged (ctx : Delaborator.Context) :=
          { ctx with optionsPerPos := ctx.optionsPerPos.merge options }
        let type ← withReader merged
          (withOptions (pp.piBinderTypes.set · true) Delaborator.delab)
        let sig ← `(declSigWithId| $idStx:term $groups* : $type)
        return ⟨sig.raw⟩
  let print : MetaM Format := do
    let (stx, _) ← delabCore e options (delab := withNotes)
    ppTerm ⟨stx⟩
  if explicit then withOptions withExplicit print else print

/-- A signature printed again so that parts that printed the same tell apart. -/
structure Disambiguated where
  text : Format
  kinds : Array String
  causes : Array String
  level : Nat

/-- What kind of term both parts are, for counting: `numeral` or `coercion`, if either. -/
def termCauses (a : Ambiguity) : MetaM (Array String) := do
  let head (e : Expr) := e.consumeMData.getAppFn.constName?
  let numeral (e : Expr) :=
    [``OfNat.ofNat, ``One.one, ``Zero.zero].contains ((head e).getD .anonymous)
  let coercion (e : Expr) : MetaM Bool := do
    let some c := head e | return false
    return (← getCoeFnInfo? c).isSome
  if numeral a.leftTerm && numeral a.rightTerm then return #["numeral"]
  if (← coercion a.leftTerm) && (← coercion a.rightTerm) then return #["coercion"]
  return #[]

/-- A pair of parts that print the same, with the level and annotations that separate it. -/
structure Found where
  kind : String
  left : Path
  right : Path
  causes : Array String
  level : Nat
  notes : Array Annotation

/-- Find the parts of a constant's signature that print the same, and print it again with the
least detail that separates them, or `none` when no parts print the same. `reached` tells the
positions that the printer reached in the signature. -/
def disambiguate (name : Name) (reached : Path → Bool) : MetaM (Option Disambiguated) := do
  let info ← getConstInfo name
  let found ← IO.mkRef (#[] : Array Found)
  forAmbiguities info.type reached fun a => do
    let (level, notes) ← chooseLevel a
    let causes := a.differences.foldl (fun acc d => acc ++ causesOf d) (← termCauses a)
    found.modify (·.push
      { kind := a.kind, left := a.left, right := a.right, causes, level, notes })
  let found ← found.get
  if found.isEmpty then return none
  -- A pair inside another pair, such as two arguments of the two sides of an equation, is
  -- usually told apart by the annotations of the outer pair.
  let inside (f g : Found) :=
    (f.left != g.left || f.right != g.right) && g.left.isPrefixOf f.left &&
      g.right.isPrefixOf f.right
  let outer := found.filter fun f => !found.any (inside f)
  let combine (fs : Array Found) : Array Annotation × Nat :=
    (fs.foldl (fun acc f => acc ++ f.notes) #[], fs.foldl (fun acc f => max acc f.level) 0)
  -- The annotations of all pairs together must still separate each pair.
  let allApart (notes : Array Annotation) (explicit : Bool) : MetaM Bool := do
    let apart ← IO.mkRef true
    forAmbiguities info.type reached fun a => do
      unless ← separated a notes explicit do apart.set false
    apart.get
  let (outerNotes, outerLevel) := combine outer
  let mut notes := outerNotes
  let mut level := outerLevel
  -- Each check prints every part again, so it runs only when the level before it fails. A `←`
  -- inside an `if` condition would run before the condition is tested.
  if level ≤ 8 then
    unless ← allApart notes false do
      let (allNotes, allLevel) := combine found
      level := 9
      if allLevel ≤ 8 then
        if ← allApart allNotes false then
          notes := allNotes
          level := allLevel
  if level == 9 then
    unless ← allApart notes true do level := 10
  -- Printing every argument does not help when it leaves the parts alike; the pairs that some
  -- level separates are still shown apart.
  if level == 10 then notes := (combine found).1
  let text ← signatureWith name notes (level == 9)
  let kinds := outer.map (·.kind)
  let causes := outer.foldl (fun acc f => acc ++ f.causes) #[]
  let sorted (xs : Array String) := xs.toList.eraseDups.toArray.qsort fun x y => decide (x < y)
  return some { text, kinds := sorted kinds, causes := sorted causes, level }

/-- The scope a declaration is written in, as the source writes it: its namespace and the
`open` commands in effect. -/
structure Scope where
  «namespace» : Name := .anonymous
  opens : Array String := #[]
  deriving BEq, Inhabited

/-- Read a `--scopes` file: one JSON object per line, with a constant's `name`, the
`namespace` it is declared in and the `opens` in effect there. -/
def readScopes (path : String) : IO (Std.HashMap String Scope) := do
  let mut table : Std.HashMap String Scope := {}
  for line in ← IO.FS.lines path do
    if line.all Char.isWhitespace then continue
    let json ← IO.ofExcept (Json.parse line)
    let name ← IO.ofExcept (json.getObjValAs? String "name")
    let ns ← IO.ofExcept (json.getObjValAs? String "namespace")
    let opens ← IO.ofExcept (json.getObjValAs? (Array String) "opens")
    table := table.insert name { «namespace» := ns.toName, opens }
  return table

/-- The environment after running the `namespace` and `open` commands of a scope, which
activate the scoped notation of the namespaces they enter or open. A command that fails, such
as an `open` of a namespace the build lacks, changes nothing. -/
def withScope (env : Environment) (scope : Scope) : IO Environment := do
  let entering := if scope.namespace.isAnonymous then #[] else #[s!"namespace {scope.namespace}"]
  let input := "\n".intercalate (entering ++ scope.opens).toList ++ "\n"
  let state ← Elab.IO.processCommands (Parser.mkInputContext input "<scopes>") {}
    (Elab.Command.mkState env {} ppOptions)
  return state.commandState.env

/-- Lean's declaration ranges of a constant, if it has them. -/
def declarationRanges (env : Environment) (name : Name) : IO (Option DeclarationRanges) := do
  let (ranges, _) ← (findDeclarationRangesCore? name : CoreM _).toIO
    { fileName := "<export>", fileMap := default } { env }
  return ranges

/-- Whether Lean has a declaration range for a constant. -/
def hasRange (env : Environment) (name : Name) : IO Bool :=
  return (← declarationRanges env name).isSome

/-- A module's constants in source order: by the start of their declaration range, then by
name, with the constants that have no range last. -/
def sourceOrder (env : Environment) (names : Array Name) : IO (Array Name) := do
  let mut keyed : Array (Nat × Nat × String × Name) := #[]
  for name in names do
    let (line, column) := match ← declarationRanges env name with
      | some r => (r.range.pos.line, r.range.pos.column)
      | none => (0, 0)
    let last := if line == 0 then 1 else 0
    keyed := keyed.push (last * 1000000000 + line, column, name.toString, name)
  let sorted := keyed.qsort fun (a1, a2, a3, _) (b1, b2, b3, _) =>
    a1 < b1 || (a1 == b1 && (a2 < b2 || (a2 == b2 && decide (a3 < b3))))
  return sorted.map fun (_, _, _, name) => name

/-- The environment a constant is printed in. With a `--scopes` table it is the one inside the
constant's scope. A constant that the table does not name but that has a declaration range
(an anonymous instance, or a constant an attribute generates) takes the scope of the last
constant of its module that the table names, kept in `nearby`, or else the namespace its name
lies in. Any other constant is printed without a scope. Neighbouring constants mostly share a
scope, so the last environment, kept in `active`, is reused. -/
def printEnvironment (env : Environment) (scopes : Option (Std.HashMap String Scope))
    (active : IO.Ref (Scope × Environment)) (nearby : IO.Ref (Option Scope)) (name : Name) :
    IO Environment := do
  let some table := scopes | return env
  let found ← match table.get? name.toString with
    | some scope => do
      nearby.set (some scope)
      pure (some scope)
    | none => do
      if ← hasRange env name then
        pure (some ((← nearby.get).getD { «namespace» := name.getPrefix }))
      else
        pure none
  let some scope := found | return env
  let (last, lastEnv) ← active.get
  if scope == last then return lastEnv
  let scopedEnv ← withScope env scope
  active.set (scope, scopedEnv)
  return scopedEnv

/-- Run a printing step under the export's options and heartbeat limit. -/
def runMeta (env : Environment) (x : MetaM Format) : IO String := do
  let context : Core.Context := {
    fileName := "<export>", fileMap := default, options := ppOptions,
    maxHeartbeats := stepHeartbeats * 1000 }
  let (text, _) ← (x.run' {} {}).toIO context { env }
  return text.pretty width

/-- Run a step under the export's options and a heartbeat limit, keeping its result. -/
def runMetaValue (env : Environment) (x : MetaM α) (heartbeats := stepHeartbeats) : IO α := do
  let context : Core.Context := {
    fileName := "<export>", fileMap := default, options := ppOptions,
    maxHeartbeats := heartbeats * 1000 }
  let (value, _) ← (x.run' {} {}).toIO context { env }
  return value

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

/-- Run a step that returns more than a text, turning any failure into a recorded error. -/
def attemptValue (env : Environment) (stage : String) (x : MetaM α) : IO (Except Step α) := do
  try
    return .ok (← runMetaValue env x)
  catch e =>
    return .error { stage, message := toString e }

/-- The line of one constant, and whether any step failed. Its text is printed in `printEnv`,
which may have scoped notation active. -/
def exportConstant (env printEnv : Environment) (scopedNames : NameSet) (module name : Name)
    (info : ConstantInfo) : IO (Json × Bool) := do
  let inst := isInstanceCore env name || scopedNames.contains name
  let mut fields : List (String × Json) := [
    ("name", toJson name.toString), ("module", toJson module.toString),
    ("kind", toJson (kindOf env name inst info)), ("info", toJson (infoOf info)),
    ("flags", toJson (flagsOf env name inst info))]
  let mut errors : Array Step := #[]
  let (ranges, _) ← (findDeclarationRangesCore? name : CoreM _).toIO
    { fileName := "<export>", fileMap := default } { env }
  if let some r := ranges then
    fields := fields ++ [("range", rangeJson r.range), ("selection", rangeJson r.selectionRange)]
  try
    if let some doc ← findDocString? env name then
      fields := fields ++ [("doc", toJson doc)]
  catch e => errors := errors.push { stage := "doc", message := toString e }
  match ← attemptValue printEnv "signature" (signature name) with
  | .ok (printed, reached) =>
    let plain := printed.pretty width
    let mut text := plain
    if ranges.isSome && !isPrivateName name && !name.isInternal then
      try
        if let some found ← runMetaValue printEnv (disambiguate name reached)
            ambiguityHeartbeats then
          text := found.text.pretty width
          fields := fields ++ [("signature_plain", toJson (capped plain signatureCharacters).1),
            ("ambiguity", toJson found.kinds), ("ambiguity_causes", toJson found.causes),
            ("disambiguation", toJson (levelName found.level))]
      catch e => errors := errors.push { stage := "ambiguity", message := toString e }
    let (shown, cut) := capped text signatureCharacters
    fields := fields ++ [("signature", toJson shown)]
    if cut then fields := fields ++ [("signature_truncated", toJson true)]
  | .error step => errors := errors.push step
  if isStructure env name && !(getStructureParentInfo env name).isEmpty then
    match ← attempt printEnv "extends" (parents name) with
    | .ok text => fields := fields ++ [("extends", toJson text)]
    | .error step => errors := errors.push step
  if let some body := info.value? (allowOpaque := true) then
    if info matches .defnInfo _ | .opaqueInfo _ then
      if nodesUpTo valueNodes body > valueNodes then
        fields := fields ++ [("value_truncated", toJson true)]
      else
        match ← attempt printEnv "value" (value info body) with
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

/-- The command line: output file, module prefixes, modules to import and scopes file. -/
structure Arguments where
  output : String
  prefixes : Array Name
  imports : Array Name
  scopes : Option String

/-- Read the command line, or `none` when it names no prefix. -/
def parseArguments : List String → Option Arguments
  | output :: rest => do
    let mut prefixes := #[]
    let mut imports := #[]
    let mut scopes := none
    let mut pending := rest
    while !pending.isEmpty do
      match pending with
      | "--import" :: list :: tail =>
        imports := imports ++ (list.splitOn ",").toArray.map String.toName
        pending := tail
      | "--scopes" :: path :: tail =>
        scopes := some path
        pending := tail
      | item :: tail =>
        prefixes := prefixes.push item.toName
        pending := tail
      | [] => pending := []
    if prefixes.isEmpty then none
    else some {
      output, prefixes, scopes,
      imports := if imports.isEmpty then prefixes else imports }
  | [] => none

/-- The first line: format, Lean version, selection, caps, and the number of repeated names
left out. -/
def headerJson (args : Arguments) (modules : Array Name) (duplicates : Nat) : Json :=
  Json.mkObj [
    ("schema", toJson "lean-explore-statements"), ("version", toJson schemaVersion),
    ("lean_version", toJson Lean.versionString),
    ("prefixes", toJson (args.prefixes.map toString)),
    ("imports", toJson (args.imports.map toString)),
    ("modules", toJson (modules.map toString)),
    ("signature_characters", toJson signatureCharacters),
    ("value_characters", toJson valueCharacters), ("value_nodes", toJson valueNodes),
    ("width", toJson width), ("scoped_notation", toJson args.scopes.isSome),
    ("duplicates_dropped", toJson duplicates)]

/-- Whether a module is the one Lean assigns a constant to. An auxiliary constant that several
modules create, such as an equation lemma, is listed by each of them; Lean assigns it to the
first, and only that one writes it. -/
def owns (env : Environment) (index : Nat) (name : Name) : Bool :=
  match env.getModuleIdxFor? name with
  | some owner => owner.toNat == index
  | none => true

/-- The constants that modules list but do not own, with those modules, and the number of lines
the selected modules leave out for this reason. Every module of the environment is counted, so
`also_in` is complete when only some modules are selected. -/
def repeatedNames (env : Environment) (prefixes : Array Name) :
    Std.HashMap Name (Array Name) × Nat := Id.run do
  let mut found : Std.HashMap Name (Array Name) := {}
  let mut dropped := 0
  let names := env.header.moduleNames
  for index in [0:names.size] do
    for name in env.header.moduleData[index]!.constNames do
      unless owns env index name do
        found := found.insert name ((found.getD name #[]).push names[index]!)
        if selected prefixes names[index]! then
          dropped := dropped + 1
  return (found, dropped)

end ExportStatements

open ExportStatements in
unsafe def main (argv : List String) : IO UInt32 := do
  let some args := parseArguments argv | do
    IO.eprintln
      "usage: ExportStatements OUT.jsonl PREFIX... [--import MODULE,...] [--scopes FILE]"
    return 2
  initSearchPath (← findSysroot) (← addSearchPathFromEnv {})
  enableInitializersExecution
  let env ← importModules (args.imports.map fun m => { module := m }) {} (trustLevel := 1024)
    (loadExts := true)
  let names := env.header.moduleNames
  let modules := names.filter (selected args.prefixes)
  let scopedNames := scopedInstances env
  let scopes ← args.scopes.mapM readScopes
  let (repeated, duplicates) := repeatedNames env args.prefixes
  let handle ← IO.FS.Handle.mk args.output IO.FS.Mode.write
  handle.putStrLn (headerJson args modules duplicates).compress
  let constants ← IO.mkRef 0
  let failed ← IO.mkRef 0
  let levels ← IO.mkRef ({} : Std.HashMap String Nat)
  let active ← IO.mkRef ((default : Scope), env)
  let nearby ← IO.mkRef (none : Option Scope)
  for index in [0:names.size] do
    let module := names[index]!
    unless selected args.prefixes module do continue
    nearby.set none
    for name in ← sourceOrder env env.header.moduleData[index]!.constNames do
      unless owns env index name do continue
      let some info := env.find? name | continue
      let printEnv ← printEnvironment env scopes active nearby name
      let (line, hasErrors) ← exportConstant env printEnv scopedNames module name info
      let line := match repeated[name]? with
        | some others =>
          line.setObjVal! "also_in" (toJson (others.map fun (m : Name) => m.toString))
        | none => line
      handle.putStrLn line.compress
      constants.modify (· + 1)
      if hasErrors then failed.modify (· + 1)
      if let .ok level := line.getObjValAs? String "disambiguation" then
        levels.modify fun m => m.insert level (m.getD level 0 + 1)
  handle.flush
  let shown := (← levels.get).toList.map fun (level, count) => s!"{level} {count}"
  IO.eprintln (s!"ExportStatements: {← constants.get} constants from {modules.size} modules, " ++
    s!"{← failed.get} with errors, {duplicates} repeated names left out; " ++
    s!"printed again to tell apart parts that print the same: {", ".intercalate shown}")
  return 0
