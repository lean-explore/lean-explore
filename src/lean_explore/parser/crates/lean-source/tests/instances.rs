//! Names derived for anonymous instances, checked against the names Lean gives them.

use lean_source::refs::{Project, SourceFile};
use lean_source::{Parsed, parse};

/// The derived names of a small project's anonymous instances, in order, each with
/// whether it is approximate.
fn instance_names(files: &[(&str, &str)]) -> Vec<(String, bool)> {
    let parsed: Vec<Parsed> = files.iter().map(|(_, s)| parse(s.as_bytes())).collect();
    let sources: Vec<SourceFile<'_>> = files
        .iter()
        .zip(&parsed)
        .map(|((module, source), parsed)| SourceFile {
            module,
            source: source.as_bytes(),
            parsed,
        })
        .collect();
    let known: [&str; 0] = [];
    let project = Project::with_context(&sources, &[], &known, false);
    let names = project.instance_names();
    names
        .into_iter()
        .flatten()
        .map(|found| (found.name, found.approximate))
        .collect()
}

fn exact(name: &str) -> (String, bool) {
    (name.to_string(), false)
}

const CLASSES: &str = "
class Add (α : Type u) where
  add : α → α → α

class Mul (α : Type u) where
  mul : α → α → α

class Inhabited (α : Sort u) where
  default : α

class Semigroup (G : Type u) extends Mul G where
  mul_assoc : ∀ a b c : G, a = a

structure Prod (α : Type u) (β : Type v) where
  fst : α
  snd : β

inductive Nat where
  | zero
  | succ (n : Nat)

def List (α : Type u) : Type u := α
";

#[test]
fn an_instance_is_named_after_the_constants_of_its_type() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
instance : Inhabited Nat := ⟨Nat.zero⟩

instance {{α β : Type}} [Mul α] [Mul β] : Mul (Prod α β) := ⟨fun a _ => a⟩
"
        ),
    )]);
    assert_eq!(names, [exact("instInhabitedNat"), exact("instMulProd")]);
}

#[test]
fn a_postfix_notation_binds_tighter_than_application() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
structure Opposite (α : Sort u) where
  unop : α

notation:max -- a comment inside the command
α \"ᵒᵖ\" => Opposite α

instance {{α : Type}} : Inhabited (List αᵒᵖ) := sorry
"
        ),
    )]);
    assert_eq!(names, [exact("instInhabitedListOpposite")]);
}

#[test]
fn binders_that_start_the_type_are_binders_of_the_instance() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
structure Box where
  carrier : Type

instance : ∀ _ : Box, Inhabited (List Nat) := sorry

instance : (α : Type) → Inhabited (List α) := sorry
"
        ),
    )]);
    assert_eq!(
        names,
        [
            exact("instInhabitedListNatOfBox"),
            exact("instInhabitedList")
        ]
    );
}

#[test]
fn a_parameter_without_a_type_leaves_a_coercion_open() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
structure Box where
  carrier : Type

abbrev Pair α β := Prod α β

instance {{X : Box}} : Inhabited (Pair X X) := sorry
"
        ),
    )]);
    assert_eq!(names, [("instInhabitedPair".to_string(), true)]);
}

#[test]
fn a_class_may_take_section_variables_its_value_uses_through_instances() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
class Concrete (C : Type) (F : outParam (C → Type)) where
  coe : ∀ X, F X

variable (C : Type) {{F : outParam (C → Type)}} [Concrete C F]

class HasForget where
  forget : ∀ X, F X := Concrete.coe

instance : HasForget Nat := sorry
"
        ),
    )]);
    assert_eq!(names, [("instHasForgetNat".to_string(), true)]);
}

#[test]
fn an_atom_that_covers_words_is_read_as_its_notation_or_its_words() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
elab \"Type*\" : term => sorry

def NNReal : Type := Nat

notation \"ℝ≥0\" => NNReal

class Nonempty (α : Type*) : Prop where
  intro : True

instance : Nonempty ℝ≥0 := sorry

instance : Inhabited (Prod ℝ≥0 Nat) := sorry

class Wrap {{α : Type*}} (x : α) : Prop where
  intro : True

instance : Wrap Nat.zero := sorry
"
        ),
    )]);
    let expected = [
        "instNonemptyNNReal",
        "instInhabitedProdNNRealNat",
        "instWrapNatZero",
    ];
    assert_eq!(names, expected.map(exact));
}

#[test]
fn a_binder_hides_the_section_variable_of_its_name() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
variable {{M : Type}}

class Pointed (M : Type) [Mul M] : Prop where
  point : True

instance : Pointed Nat := sorry
"
        ),
    )]);
    assert_eq!(names, [exact("instPointedNat")]);
}

#[test]
fn a_bundled_object_used_as_a_type_goes_through_its_coercion() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
@[reducible] def outParam (α : Sort u) : Sort u := α

class CoeSort (α : Sort u) (β : outParam (Sort v)) where
  coe : α → β

class Monoid (M : Type u) extends Mul M

structure MonoidHom (M : Type u) (N : Type v) [Monoid M] [Monoid N] where
  toFun : M → N

infixr:25 \" →* \" => MonoidHom

structure MonCat : Type (u + 1) where
  carrier : Type u
  [str : Monoid carrier]

instance : CoeSort MonCat (Type u) :=
  ⟨MonCat.carrier⟩

class Concrete (C : Type u) (FC : outParam <| C → C → Type) where
  hom : ∀ X Y, FC X Y

instance : Concrete MonCat (· →* ·) := sorry
"
        ),
    )]);
    assert_eq!(
        names,
        [
            exact("instCoeSortMonCatType"),
            exact("instConcreteMonCatMonoidHomCarrier")
        ]
    );
}

/// A derived name, whether it is approximate and whether it has low confidence.
type Derived = (String, bool, bool);

/// The derived names of a one-file project's anonymous instances, each with whether it is
/// approximate and whether it has low confidence, followed by the generated declarations
/// that the names add to the file.
fn derived(source: &str) -> (Vec<Derived>, Vec<(String, String)>) {
    let mut parsed = parse(source.as_bytes());
    let names = {
        let sources = [SourceFile {
            module: "Mathlib.Basic",
            source: source.as_bytes(),
            parsed: &parsed,
        }];
        let known: [&str; 0] = [];
        let project = Project::with_context(&sources, &[], &known, false);
        project.instance_names().remove(0)
    };
    let before = parsed.decls.len();
    lean_source::refs::apply_instance_names(&mut parsed, &names, false);
    let found = names
        .iter()
        .map(|found| (found.name.clone(), found.approximate, found.low_confidence))
        .collect();
    let generated = parsed.decls[before..]
        .iter()
        .map(|decl| {
            let origin = decl.origin.map_or(&[][..], |span| {
                &source.as_bytes()[span.start as usize..span.end as usize]
            });
            let origin = String::from_utf8_lossy(origin).into_owned();
            (decl.name.clone().unwrap_or_default(), origin)
        })
        .collect();
    (found, generated)
}

const SETS: &str = "
@[reducible] def outParam (α : Sort u) : Sort u := α

class Membership (α : outParam (Type u)) (γ : Type v) where
  mem : γ → α → Prop

structure Subtype {α : Sort u} (p : α → Prop) where
  val : α

class SetLike (A : Type u) (B : outParam (Type v)) where
  coe : A → B → Prop

class Inhabited (α : Sort u) where
  default : α

@[to_additive AddSubgroup]
structure Subgroup (G : Type u) where
  carrier : G → Prop

@[to_additive]
instance (G : Type u) : SetLike (Subgroup G) G := ⟨Subgroup.carrier⟩
";

#[test]
fn a_binder_in_parentheses_keeps_its_comma() {
    let (names, _) = derived(&format!(
        "{CLASSES}
class Star (α : Type u) where
  star : α → α

namespace Pi
variable {{ι : Type}} {{R : ι → Type}} [∀ i, Star (R i)]

instance : Star (∀ i, R i) where star x i := Star.star (x i)

end Pi
"
    ));
    assert_eq!(names, [("Pi.instStarForall".to_string(), false, false)]);
}

#[test]
fn a_translated_or_abbreviated_structure_is_a_set_as_its_source_is() {
    let (names, _) = derived(&format!(
        "{SETS}
def selfAdjoint (R : Type u) : AddSubgroup R := ⟨fun _ => True⟩

namespace selfAdjoint

instance (R : Type u) : Inhabited (selfAdjoint R) := sorry

end selfAdjoint

namespace Lie

abbrev Ideal (G : Type u) := Subgroup G

def center (G : Type u) : Ideal G := ⟨fun _ => True⟩

instance (G : Type u) : Inhabited (center G) := sorry

end Lie
"
    ));
    let names: Vec<&str> = names.iter().map(|(name, _, _)| name.as_str()).collect();
    assert_eq!(
        names,
        [
            "instSetLikeSubgroup",
            "selfAdjoint.instInhabitedSubtypeMemAddSubgroup",
            "Lie.instInhabitedSubtypeMemIdealCenter"
        ]
    );
}

#[test]
fn a_translation_without_a_target_is_named_after_the_instance() {
    let (names, generated) = derived(&format!(
        "{CLASSES}
@[to_additive]
class CommMagma (G : Type u) extends Mul G

@[to_additive]
structure IsMulCommutative (M : Type u) [Mul M] : Prop where
  is_comm : True

namespace IsMulCommutative

@[to_additive]
instance {{G : Type u}} [Mul G] [IsMulCommutative G] : CommMagma G := sorry

@[to_additive existing]
instance {{G : Type u}} [Mul G] [IsMulCommutative G] : Inhabited (CommMagma G) := sorry

end IsMulCommutative
"
    ));
    assert_eq!(names.len(), 2);
    assert_eq!(
        names[0],
        ("IsMulCommutative.instCommMagma".to_string(), false, false)
    );
    assert_eq!(
        generated,
        [(
            "IsAddCommutative.instAddCommMagma".to_string(),
            "to_additive".to_string()
        )]
    );
}

#[test]
fn a_field_of_a_term_of_unknown_type_gives_low_confidence() {
    let (names, _) = derived(&format!(
        "{CLASSES}
instance (x : Unread) : Inhabited x.carrier := sorry
"
    ));
    assert_eq!(names.len(), 1);
    assert!(names[0].1 && names[0].2, "{names:?}");
}

const NUMERALS: &str = "
class HAdd (α : Type u) (β : Type v) (γ : outParam (Type w)) where
  hAdd : α → β → γ

class OfNat (α : Type u) (n : Nat) where
  ofNat : α

class NeZero (n : Nat) : Prop where
  out : True

class AtLeastTwo (n : Nat) : Prop where
  prop : True

infixl:65 \" + \" => HAdd.hAdd

macro_rules | `($x + $y) => `(binop% HAdd.hAdd $x $y)
";

#[test]
fn a_numeral_operand_leaves_its_instance_unsolved() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}{NUMERALS}
instance (n : Nat) [NeZero n] : AtLeastTwo (n + 1) := sorry

instance (n : Nat) [NeZero n] : AtLeastTwo n := sorry
"
        ),
    )]);
    let expected = ["instAtLeastTwoHAddNatOfNat", "instAtLeastTwoOfNeZero"];
    assert_eq!(names, expected.map(exact));
}

#[test]
fn a_binder_of_a_class_type_is_an_instance_whatever_its_brackets() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
class IsAssociative (α : Type u) [Mul α] : Prop where
  assoc : True

instance {{α : Type}} {{m : Mul α}} : IsAssociative α := sorry
"
        ),
    )]);
    assert_eq!(names, [exact("instIsAssociative")]);
}

#[test]
fn universe_parameters_come_before_the_binders() {
    let names = instance_names(&[(
        "Mathlib.Basic",
        &format!(
            "{CLASSES}
def Wrap.{{v}} (α : Type v) : Type v := α

instance : Inhabited (Wrap Nat) := sorry
"
        ),
    )]);
    assert_eq!(names, [exact("instInhabitedWrapNat")]);
}

/// The instances that `deriving` adds to a one-file project, after `--derive-names`, each
/// with whether its name is approximate.
fn derived_instances(source: &str) -> Vec<(String, bool)> {
    let mut parsed = parse(source.as_bytes());
    let derived = {
        let files = [SourceFile {
            module: "Mathlib.Basic",
            source: source.as_bytes(),
            parsed: &parsed,
        }];
        lean_source::refs::derive_names(&files, &[])
    };
    lean_source::refs::apply_derived_names(&mut parsed, &derived[0], false);
    parsed
        .decls
        .iter()
        .filter(|decl| decl.generated && decl.origin.is_none())
        .filter(|decl| decl.kind == lean_source::DeclKind::Instance)
        .filter_map(|decl| Some((decl.name.clone()?, decl.approximate)))
        .collect()
}

#[test]
fn a_derived_instance_is_approximate_where_its_class_may_add_to_the_name() {
    // Lean names a derived instance after its whole type. `CoeFun` takes the function type
    // as another explicit argument, as in `instCoeFunDirectSumForall`, and the implicit
    // category of `IsStable` is named unless it is the namespace, as in
    // `instIsStableNatOther`.
    let names = derived_instances(&format!(
        "{CLASSES}
class CoeFun (α : Sort u) (γ : outParam (α → Sort v)) where
  coe : (f : α) → γ f

structure MorphismProperty (C : Type u) where
  holds : C → Prop

class IsStable {{C : Type u}} (P : MorphismProperty C) : Prop where
  stable : True

structure Scheme where
  points : Nat

def Wrapper : Type := Nat

deriving instance CoeFun, Inhabited for Wrapper

namespace Scheme

def isOpen : MorphismProperty Scheme := ⟨fun _ => True⟩
deriving IsStable

end Scheme

def other : MorphismProperty Nat := ⟨fun _ => True⟩
deriving IsStable
"
    ));
    assert_eq!(
        names,
        [
            ("instCoeFunWrapper".to_string(), true),
            exact("instInhabitedWrapper"),
            exact("Scheme.instIsStableIsOpen"),
            ("instIsStableOther".to_string(), true),
        ]
    );
}
