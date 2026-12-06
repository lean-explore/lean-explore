//! Sentences that say how a declaration differs from the statement shown for it.
//!
//! An attribute such as `to_additive` creates a constant that the source never states, and
//! `alias a := b` states nothing itself. Both are shown the statement they come from, with a
//! note saying what the attribute does to it or which name it is another name for.

/// What each generating attribute does to the statement it is written on.
const ORIGIN_NOTES: [(&str, &str); 8] = [
    (
        "to_additive",
        "its additive version: the same statement with every multiplicative notion replaced \
         by the additive one (product by sum, 1 by 0, inverse by negation, power by scalar \
         multiple, group by additive group)",
    ),
    (
        "to_dual",
        "its order dual: the same statement with the order reversed (≤ by ≥, supremum by \
         infimum, top by bottom, upper by lower, max by min)",
    ),
    (
        "reassoc",
        "its reassociated form: for an equation f ≫ g = h between morphisms, the statement \
         that f ≫ (g ≫ k) = h ≫ k for every further morphism k out of the common target",
    ),
    (
        "elementwise",
        "its elementwise form: the equation between morphisms applied to an arbitrary element",
    ),
    (
        "simps",
        "a simp lemma stating what one projection or component of the defined object equals, \
         obtained by unfolding the definition",
    ),
    (
        "ext",
        "an extensionality lemma for the structure: two of its elements are equal when their \
         fields or values agree; the `_iff` form states the equivalence",
    ),
    (
        "mk_iff",
        "the lemma stating that the structure or inductive proposition holds if and only if \
         its fields or constructor conditions hold",
    ),
    (
        "to_fun",
        "the same statement written with functions applied to arguments instead of as an \
         equation of functions",
    ),
];

/// Explains a constant named `name` that the attribute `origin` generates from the
/// declaration `parent`, either of which may be unknown.
pub fn generated_note(name: &str, origin: Option<&str>, parent: Option<&str>) -> String {
    let source = match parent.filter(|parent| !parent.is_empty()) {
        Some(parent) => format!("`{parent}`, the declaration shown"),
        None => "the declaration shown".to_string(),
    };
    let note = format!("`{name}` is not written in the source. It is generated from {source}");
    let origin = match origin.filter(|origin| !origin.is_empty()) {
        Some(origin) => origin,
        None => return format!("{note}."),
    };
    let attribute = origin.trim_end_matches('!');
    match ORIGIN_NOTES.iter().find(|(known, _)| *known == attribute) {
        Some((_, detail)) => format!("{note}, by the attribute `{origin}`: {detail}."),
        None => format!("{note}, by the attribute `{origin}`."),
    }
}

/// Explains that `name` is an alias of `target`. `reverse` says, for a name that
/// `alias ⟨a, b⟩ := t` introduces, whether it is the reverse implication; it is `None` for a
/// plain alias.
pub fn alias_note(name: &str, target: &str, reverse: Option<bool>) -> String {
    let direction = match reverse {
        None => return format!("`{name}` is another name for `{target}`, the declaration shown."),
        Some(true) => "the reverse implication, from its right-hand side to its left-hand side",
        Some(false) => "the forward implication, from its left-hand side to its right-hand side",
    };
    format!(
        "`{name}` is one direction of the equivalence `{target}`, the declaration shown: \
         {direction}."
    )
}
