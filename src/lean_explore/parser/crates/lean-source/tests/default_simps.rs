//! Lemmas of `simps` attributes without projections, checked against the names Mathlib's
//! `simps` gives them.

use lean_source::refs::{Project, SourceFile};
use lean_source::{Parsed, parse};

/// The lemmas derived for a one-file project's `simps` attributes, in order, each with
/// whether it is approximate.
fn simps_names(source: &str) -> Vec<(String, bool)> {
    let parsed: Vec<Parsed> = vec![parse(source.as_bytes())];
    let sources: Vec<SourceFile<'_>> = parsed
        .iter()
        .map(|parsed| SourceFile {
            module: "Mathlib.Basic",
            source: source.as_bytes(),
            parsed,
        })
        .collect();
    let known: [&str; 0] = [];
    let project = Project::with_context(&sources, &[], &known, false);
    project
        .simps_names()
        .into_iter()
        .flatten()
        .map(|found| (found.name, found.approximate))
        .collect()
}

/// The lemmas derived for a one-file project, each with whether it is approximate and
/// whether it has low confidence.
fn simps_confidence(source: &str) -> Vec<(String, bool, bool)> {
    let parsed: Vec<Parsed> = vec![parse(source.as_bytes())];
    let sources: Vec<SourceFile<'_>> = parsed
        .iter()
        .map(|parsed| SourceFile {
            module: "Mathlib.Basic",
            source: source.as_bytes(),
            parsed,
        })
        .collect();
    let known: [&str; 0] = [];
    let project = Project::with_context(&sources, &[], &known, false);
    project
        .simps_names()
        .into_iter()
        .flatten()
        .map(|found| (found.name, found.approximate, found.low_confidence))
        .collect()
}

fn exact(name: &str) -> (String, bool) {
    (name.to_string(), false)
}

fn approximate(name: &str) -> (String, bool) {
    (name.to_string(), true)
}

const PRELUDE: &str = "
inductive Eq : α → α → Prop where
  | refl (a : α) : Eq a a

infix:50 \" = \" => Eq

inductive True : Prop where
  | intro

inductive Nat where
  | zero
  | succ (n : Nat)

structure Prod (α : Type u) (β : Type v) where
  fst : α
  snd : β

structure Subtype {α : Sort u} (p : α → Prop) where
  val : α
  property : p val

initialize_simps_projections Subtype (val → coe)

structure Equiv (α : Sort u) (β : Sort v) where
  toFun : α → β
  invFun : β → α
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ x, toFun (invFun x) = x

infixl:25 \" ≃ \" => Equiv

initialize_simps_projections Equiv (toFun → apply, invFun → symm_apply)

structure Prefunctor (V : Type u) (W : Type v) where
  obj : V → W
  map : ∀ {X Y : V}, Nat → Nat

structure Functor (C : Type u) (D : Type v) extends Prefunctor C D where
  map_id : ∀ X : C, True

structure Hom (α : Type u) (β : Type v) where
  toFun : α → β

initialize_simps_projections Hom (toFun → coe, as_prefix coe)

class Inhabited (α : Sort u) where
  default : α

def IsPos (_ : Nat) : Prop := True

def positive : Nat → Subtype IsPos := fun n => ⟨n, True.intro⟩
";

#[test]
fn an_equivalence_has_one_lemma_per_function_and_none_per_proof() {
    let names = simps_names(&format!(
        "{PRELUDE}
namespace Equiv

@[simps]
def refl (α : Sort u) : α ≃ α where
  toFun := fun x => x
  invFun := fun x => x
  left_inv := fun _ => Eq.refl _
  right_inv := fun _ => Eq.refl _

end Equiv
"
    ));
    assert_eq!(
        names,
        [exact("Equiv.refl_apply"), exact("Equiv.refl_symm_apply")]
    );
}

#[test]
fn a_projection_built_with_a_constructor_is_taken_apart() {
    let names = simps_names(&format!(
        "{PRELUDE}
@[simps]
def toPositive : Nat ≃ Subtype IsPos where
  toFun n := ⟨n, True.intro⟩
  invFun n := n.val
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _
"
    ));
    assert_eq!(
        names,
        [
            exact("toPositive_apply_coe"),
            exact("toPositive_symm_apply")
        ]
    );
}

#[test]
fn the_fields_of_a_parent_structure_are_projections() {
    let names = simps_names(&format!(
        "{PRELUDE}
@[simps]
def Functor.id (C : Type u) : Functor C C where
  obj X := X
  map f := f
  map_id _ := True.intro
"
    ));
    assert_eq!(names, [exact("Functor.id_obj"), exact("Functor.id_map")]);
}

#[test]
fn a_projection_used_as_a_prefix_comes_first() {
    let names = simps_names(&format!(
        "{PRELUDE}
@[simps]
def Hom.id (α : Type u) : Hom α α := ⟨fun x => x⟩
"
    ));
    assert_eq!(names, [exact("Hom.coe_id")]);
}

#[test]
fn an_instance_named_by_lean_adds_only_its_namespace() {
    let names = simps_names(&format!(
        "{PRELUDE}
namespace Nat

@[simps]
instance : Inhabited Nat where
  default := Nat.zero

end Nat
"
    ));
    assert_eq!(names, [exact("Nat.default_def")]);
}

#[test]
fn a_value_that_only_lean_can_unfold_gives_a_low_confidence_name() {
    // `simps` stops at `positive`, a definition. `simps!` unfolds it, and only Lean knows
    // whether its value is then a constructor, so `viaPositive'_apply_coe` may be wrong.
    let names = simps_confidence(&format!(
        "{PRELUDE}
@[simps]
def viaPositive : Nat ≃ Subtype IsPos where
  toFun := positive
  invFun n := n.val
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _

@[simps!]
def viaPositive' : Nat ≃ Subtype IsPos where
  toFun := positive
  invFun n := n.val
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _
"
    ));
    let named = |name: &str, approximate: bool, low: bool| (name.to_string(), approximate, low);
    assert_eq!(
        names,
        [
            named("viaPositive_apply", false, false),
            named("viaPositive_symm_apply", false, false),
            named("viaPositive'_apply_coe", true, true),
            named("viaPositive'_symm_apply", false, false),
        ]
    );
}

#[test]
fn a_type_read_with_a_guess_makes_the_names_approximate() {
    let names = simps_names(&format!(
        "{PRELUDE}
@[simps]
def unread (x : Unread) : Nat ≃ Nat where
  toFun n := n
  invFun n := n
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _
"
    ));
    assert_eq!(
        names,
        [
            approximate("unread_apply"),
            approximate("unread_symm_apply")
        ]
    );
}

#[test]
fn the_morphisms_of_a_category_are_the_structure_its_instance_gives() {
    let names = simps_names(&format!(
        "{PRELUDE}
class Quiver (V : Type u) where
  Hom : V → V → Type v

infixr:10 \" ⟶ \" => Quiver.Hom

structure TypeHom (X Y : Type u) where
  hom' : X → Y

initialize_simps_projections TypeHom (hom' → hom)

instance types : Quiver (Type u) where
  Hom := TypeHom

structure Iso {{C : Type u}} [Quiver C] (X Y : C) where
  hom : X ⟶ Y
  inv : Y ⟶ X

@[simps]
def isoOfEquiv {{α β : Type u}} (e : Equiv α β) : Iso α β where
  hom := ⟨e.toFun⟩
  inv := ⟨e.invFun⟩

@[simps]
def isoOfVariable {{C : Type u}} [Quiver C] {{X Y : C}} (f : X ⟶ Y) (g : Y ⟶ X) : Iso X Y where
  hom := f
  inv := g
"
    ));
    assert_eq!(
        names,
        [
            exact("isoOfEquiv_hom_hom"),
            exact("isoOfEquiv_inv_hom"),
            exact("isoOfVariable_hom"),
            exact("isoOfVariable_inv"),
        ]
    );
}

#[test]
fn written_projections_and_types_that_are_no_structure_give_nothing_here() {
    let names = simps_names(&format!(
        "{PRELUDE}
@[simps apply]
def written : Nat ≃ Nat where
  toFun n := n
  invFun n := n
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _

@[simps]
def notAStructure : Nat → Nat := fun n => n
"
    ));
    assert_eq!(names, Vec::<(String, bool)>::new());
}

#[test]
fn a_structure_takes_section_variables_before_its_own_parameters() {
    let names = simps_names(&format!(
        "{PRELUDE}
section
variable {{C : Type u}}

structure Pointed (A : C) where
  P : C

end

@[simps]
def pointedSub (X : Subtype IsPos) : Pointed X where
  P := ⟨X.val, True.intro⟩
"
    ));
    assert_eq!(names, [exact("pointedSub_P_coe")]);
}

#[test]
fn an_applied_local_may_be_coerced_to_a_structure_built_with_its_constructor() {
    // Where `f n` is not of the projection's type, Lean coerces it, and the coercion's
    // instance may unfold to `Subtype.mk`; `g` alone is taken as it is.
    let names = simps_confidence(&format!(
        "{PRELUDE}
@[simps]
def viaLocal (f : Nat → Nat) : Nat ≃ Subtype IsPos where
  toFun := fun n => f n
  invFun n := n.val
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _

@[simps]
def viaBare (g : Nat → Subtype IsPos) : Nat ≃ Subtype IsPos where
  toFun := g
  invFun n := n.val
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _
"
    ));
    let named = |name: &str, approximate: bool, low: bool| (name.to_string(), approximate, low);
    assert_eq!(
        names,
        [
            named("viaLocal_apply", true, true),
            named("viaLocal_symm_apply", false, false),
            named("viaBare_apply", false, false),
            named("viaBare_symm_apply", false, false),
        ]
    );
}

#[test]
fn a_composition_is_headed_by_its_operator() {
    // `simps!` unfolds `Function.comp`; whether the result is a constructor is not known.
    let names = simps_confidence(&format!(
        "{PRELUDE}
def Function.comp (f : β → γ) (g : α → β) : α → γ := fun x => f (g x)

infixr:90 \" ∘ \" => Function.comp

@[simps!]
def viaComp (f : Nat → Subtype IsPos) (g : Nat → Nat) : Nat ≃ Subtype IsPos where
  toFun := f ∘ g
  invFun n := n.val
  left_inv _ := Eq.refl _
  right_inv _ := Eq.refl _
"
    ));
    let apply: Vec<_> = names
        .iter()
        .filter(|(name, _, _)| name.starts_with("viaComp_apply"))
        .collect();
    assert!(!apply.is_empty() && apply.iter().all(|(_, approximate, _)| *approximate));
}
