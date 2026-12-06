//! Statement contexts of the declarations that derived names add: anonymous instances, their
//! translations, default `simps` lemmas and the instances of `deriving`.

use lean_source::parse;
use lean_source::refs::{SourceFile, apply_derived_names, derive_names};
use lean_source::statement::{File, statement_contexts};
use std::collections::BTreeMap;

/// A statement as shown, with its note.
type Shown = (String, Option<String>);

/// The statement context of each named declaration of a one-file project, by name, with the
/// names that `--derive-names` derives when `derive` is set.
fn contexts(source: &str, derive: bool) -> BTreeMap<String, Shown> {
    let mut parsed = parse(source.as_bytes());
    if derive {
        let derived = {
            let files = [SourceFile {
                module: "Test",
                source: source.as_bytes(),
                parsed: &parsed,
            }];
            derive_names(&files, &[])
        };
        apply_derived_names(&mut parsed, &derived[0], false);
    }
    let file = File::new(source.as_bytes(), &parsed, None);
    let contexts = statement_contexts(std::slice::from_ref(&file));
    contexts[0]
        .iter()
        .filter_map(|(index, context)| {
            let name = file.declarations[*index].name?;
            Some((name.to_string(), (context.text(), context.note.clone())))
        })
        .collect()
}

const SOURCE: &str = "
class Mul (α : Type u) where
  mul : α → α → α

class Inhabited (α : Sort u) where
  default : α

@[to_additive]
class CommMagma (G : Type u) extends Mul G

@[to_additive]
structure IsMulCommutative (M : Type u) [Mul M] : Prop where
  is_comm : True

structure Prod (α : Type u) (β : Type v) where
  fst : α
  snd : β

namespace IsMulCommutative

variable {G : Type u} [Mul G]

@[to_additive]
instance [IsMulCommutative G] : CommMagma G := sorry

end IsMulCommutative

inductive Color where
  | red
  | blue
  deriving Inhabited

structure Point where
  x : Prod Color Color

deriving instance Inhabited for Point

deriving instance Inhabited for Elsewhere

@[simps]
def pair : Prod Color Color := ⟨Color.red, Color.blue⟩
";

const INSTANCE: &str = "namespace IsMulCommutative
variable {G : Type u} [Mul G]
@[to_additive]
instance [IsMulCommutative G] : CommMagma G := sorry";

#[test]
fn a_named_anonymous_instance_shows_its_own_statement() {
    let shown = contexts(SOURCE, true);
    assert_eq!(
        shown.get("IsMulCommutative.instCommMagma"),
        Some(&(INSTANCE.to_string(), None))
    );
}

#[test]
fn without_derived_names_an_anonymous_instance_has_no_context() {
    let shown = contexts(SOURCE, false);
    assert!(!shown.contains_key("IsMulCommutative.instCommMagma"));
    assert!(!shown.contains_key("IsAddCommutative.instAddCommMagma"));
    assert!(!shown.contains_key("pair_fst"));
}

#[test]
fn the_translation_of_an_anonymous_instance_shows_the_instance() {
    let shown = contexts(SOURCE, true);
    let (statement, note) = &shown["IsAddCommutative.instAddCommMagma"];
    assert_eq!(statement, INSTANCE);
    let note = note.as_deref().unwrap_or("");
    assert!(
        note.starts_with(
            "`IsAddCommutative.instAddCommMagma` is not written in the source. It is generated \
             from `IsMulCommutative.instCommMagma`, the declaration shown, by the attribute \
             `to_additive`"
        ),
        "{note}"
    );
}

#[test]
fn a_default_simps_lemma_shows_its_definition() {
    let shown = contexts(SOURCE, true);
    for lemma in ["pair_fst", "pair_snd"] {
        let (statement, note) = &shown[lemma];
        assert_eq!(
            statement,
            "@[simps]\ndef pair : Prod Color Color := ⟨Color.red, Color.blue⟩"
        );
        let note = note.as_deref().unwrap_or("");
        assert!(note.contains("by the attribute `simps`"), "{note}");
    }
}

#[test]
fn derived_instances_show_the_type_they_are_derived_for() {
    let shown = contexts(SOURCE, true);
    let (statement, note) = &shown["instInhabitedColor"];
    assert!(
        statement.starts_with("inductive Color where"),
        "{statement}"
    );
    assert_eq!(
        note.as_deref(),
        Some(
            "`instInhabitedColor` is not written in the source. It is generated from `Color`, \
             the declaration shown."
        )
    );
    let (statement, note) = &shown["instInhabitedPoint"];
    assert!(
        statement.starts_with("structure Point where"),
        "{statement}"
    );
    assert!(note.as_deref().is_some_and(|note| note.contains("`Point`")));
}

#[test]
fn a_derived_instance_for_a_type_of_another_file_has_no_context() {
    let shown = contexts(SOURCE, true);
    assert!(!shown.contains_key("instInhabitedElsewhere"));
}
