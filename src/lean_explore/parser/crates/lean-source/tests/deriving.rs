//! Instances that `deriving` clauses ask for, checked against the names Lean gives them.

use lean_source::{DeclKind, parse};

/// The instances derived in a file: name, whether it is approximate, and the text of its
/// range.
fn derived(source: &str) -> Vec<(String, bool, String)> {
    let parsed = parse(source.as_bytes());
    parsed
        .decls
        .iter()
        .filter(|decl| decl.kind == DeclKind::Instance && decl.generated)
        .map(|decl| {
            let range = &source[decl.range.start as usize..decl.range.end as usize];
            (
                decl.name.clone().unwrap_or_default(),
                decl.approximate,
                range.to_string(),
            )
        })
        .collect()
}

fn found(name: &str, approximate: bool, range: &str) -> (String, bool, String) {
    (name.to_string(), approximate, range.to_string())
}

#[test]
fn a_derived_instance_is_named_after_its_class_and_type() {
    let names = derived(
        "namespace Mathlib.TacticAnalysis

inductive TriggerCondition where
  | skip
  | accept
  deriving BEq, Inhabited

end Mathlib.TacticAnalysis
",
    );
    assert_eq!(
        names,
        [
            found(
                "Mathlib.TacticAnalysis.instBEqTriggerCondition",
                false,
                "BEq"
            ),
            found(
                "Mathlib.TacticAnalysis.instInhabitedTriggerCondition",
                false,
                "Inhabited"
            ),
        ]
    );
}

#[test]
fn the_type_is_capitalized_and_a_class_that_is_the_namespace_is_left_out() {
    let names = derived(
        "namespace FirstOrder

inductive ringFunc : Nat → Type
  | add : ringFunc 2
  deriving DecidableEq

end FirstOrder

namespace Ring

def DirectLimit (G : Nat → Type) : Type := Nat
  deriving Ring

end Ring
",
    );
    assert_eq!(
        names,
        [
            found("FirstOrder.instDecidableEqRingFunc", false, "DecidableEq"),
            found("Ring.instDirectLimit", false, "Ring"),
        ]
    );
}

#[test]
fn a_type_named_from_the_root_derives_in_the_enclosing_namespace() {
    let names = derived(
        "namespace Mathlib.Tactic
namespace Ring.Common

structure _root_.Mathlib.Tactic.Ring.RatCoeff (n : Nat) where
  value : Nat
deriving Inhabited

end Ring.Common
end Mathlib.Tactic

namespace RatFunc
namespace CompletionAtInfty

def _root_.RatFunc.CompletionAtInfty := Nat
deriving Field

end CompletionAtInfty
end RatFunc
",
    );
    assert_eq!(
        names,
        [
            found(
                "Mathlib.Tactic.Ring.Common.instInhabitedRatCoeff",
                false,
                "Inhabited"
            ),
            found("RatFunc.CompletionAtInfty.instField", false, "Field"),
        ]
    );
}

#[test]
fn a_deriving_command_names_each_class_for_each_type() {
    let names = derived(
        "namespace NNReal

deriving instance LinearOrder, Module S for NNReal, ENat

end NNReal
",
    );
    assert_eq!(
        names,
        [
            found("NNReal.instLinearOrder", true, "NNReal"),
            found("NNReal.instModule", true, "NNReal"),
            found("NNReal.instLinearOrderENat", true, "ENat"),
            found("NNReal.instModuleENat", true, "ENat"),
        ]
    );
}

#[test]
fn a_deriving_command_is_exact_only_for_a_type_the_file_declares() {
    let names = derived(
        "namespace Lean

structure Point where
  x : Nat

deriving instance FromJson for Point, PUnit

end Lean
",
    );
    assert_eq!(
        names,
        [
            found("Lean.instFromJsonPoint", false, "Point"),
            found("Lean.instFromJsonPUnit", true, "PUnit"),
        ]
    );
}

/// The auxiliary definitions that deriving handlers add.
fn auxiliaries(source: &str) -> Vec<String> {
    parse(source.as_bytes())
        .decls
        .into_iter()
        .filter(|decl| decl.kind == DeclKind::Def && decl.generated)
        .filter_map(|decl| decl.name)
        .collect()
}

#[test]
fn handlers_define_the_function_of_an_instance_unless_it_compares_indices() {
    let names = auxiliaries(
        "inductive Tree where
  | leaf
  | node (l r : Tree)
  deriving DecidableEq, BEq, Repr, Hashable, Inhabited

inductive Dir where
  | left
  | right
  deriving DecidableEq, Repr

inductive Step
  | up : Step
  | down : Step
  deriving DecidableEq

inductive Hom : Nat → Nat → Type
  | id : Hom 0 0
  deriving DecidableEq

def Code := Nat
  deriving DecidableEq, BEq
",
    );
    assert_eq!(
        names,
        [
            "instDecidableEqTree.decEq",
            "instBEqTree.beq",
            "instReprTree.repr",
            "instHashableTree.hash",
            "instReprDir.repr",
            "instDecidableEqHom.decEq",
        ]
    );
}

#[test]
fn a_class_with_arguments_gives_an_approximate_name() {
    let names = derived(
        "def GaloisField (p : Nat) (n : Nat) : Type := Nat
  deriving Field, Algebra (ZMod p)

structure Plain where
  x : Nat
",
    );
    assert_eq!(
        names,
        [
            found("instFieldGaloisField", false, "Field"),
            found("instAlgebraGaloisField", true, "Algebra"),
        ]
    );
}
