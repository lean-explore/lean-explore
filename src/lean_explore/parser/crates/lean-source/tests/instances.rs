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
