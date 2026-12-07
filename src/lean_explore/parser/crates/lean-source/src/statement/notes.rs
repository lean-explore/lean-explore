//! Sentences that say how a declaration differs from the statement shown for it.
//!
//! An attribute such as `to_additive` creates a constant that the source never states, and
//! `alias a := b` states nothing itself. Both are shown the statement they come from, with a
//! note saying what the attribute does to it or which name it is another name for. A field or
//! a constructor is shown under the header of its type, with a note saying which arguments
//! Lean gives it.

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

/// The type that a field or constructor belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Structure,
    Class,
    Inductive,
}

/// The last component of a name, `«»` escapes kept.
fn last_component(name: &str) -> &str {
    let mut depth = 0;
    let mut start = 0;
    for (at, c) in name.char_indices() {
        match c {
            '«' => depth += 1,
            '»' => depth -= 1,
            '.' if depth == 0 => start = at + 1,
            _ => {}
        }
    }
    &name[start..]
}

/// Explains the projection `name` of a field of the structure or class `owner`, which is
/// shown under the header of its type. `updates` are the field's binders that name
/// parameters again without a type, such as `(f)`: those parameters take the brackets
/// written there.
pub fn field_note(name: &str, owner: &str, kind: Owner, updates: &[String]) -> String {
    let field = last_component(name);
    let except = match updates {
        [] => String::new(),
        _ => format!(
            ", except those that the field writes again without a type, `{}`, which take \
             the brackets written there",
            updates.join(" ")
        ),
    };
    match kind {
        Owner::Class => format!(
            "`{name}` is the projection to the field `{field}` of the class `{owner}`, whose \
             header is shown with the field: it takes an instance `[self : {owner} …]` and the \
             field's own arguments and gives the field `{field}` of that instance. The class's \
             parameters, instance arguments included, are implicit arguments of \
             `{name}`{except}."
        ),
        _ => format!(
            "`{name}` is the projection to the field `{field}` of the structure `{owner}`, \
             whose header is shown with the field: it takes `self : {owner} …` and the field's \
             own arguments and gives the field `{field}` of `self`. The structure's explicit \
             parameters are implicit arguments of `{name}`{except}."
        ),
    }
}

/// Explains the constructor `name` of the type `owner`. A generated constructor is the `mk`
/// that Lean adds to a structure without a written one; `extends` says whether the structure
/// extends another.
pub fn constructor_note(
    name: &str,
    owner: &str,
    kind: Owner,
    generated: bool,
    extends: bool,
) -> String {
    if kind == Owner::Inductive {
        return format!(
            "`{name}` is a constructor of the inductive type `{owner}`, whose header is shown \
             with the constructor. The type's explicit parameters are implicit arguments of \
             `{name}`."
        );
    }
    let what = if kind == Owner::Class {
        "class"
    } else {
        "structure"
    };
    let lead = match generated {
        true => format!(
            "`{name}` is not written in the source: it is the constructor that Lean gives the \
             {what} `{owner}`, the declaration shown."
        ),
        false => {
            format!("`{name}` is the constructor of the {what} `{owner}`, the declaration shown.")
        }
    };
    let parents = match extends {
        true => format!(
            " A structure that `{owner}` extends comes before the fields as one argument, named \
             as its projection `toParent`, unless it shares fields with an earlier parent: then \
             each of its fields that no earlier parent has is an argument of its own."
        ),
        false => String::new(),
    };
    format!(
        "{lead} It takes the fields in order, each in the brackets it is written with, and gives \
         a term of `{owner}`.{parents} The {what}'s explicit parameters are implicit arguments \
         of `{name}`."
    )
}

/// Explains the projection `name` of the structure or class `owner` to a parent that it
/// extends, written `parent` after `extends` when it is known.
pub fn parent_note(name: &str, owner: &str, parent: Option<&str>, kind: Owner) -> String {
    let what = if kind == Owner::Class {
        "class"
    } else {
        "structure"
    };
    let parent = match parent {
        Some(parent) => format!("`{parent}`"),
        None => "the structure".to_string(),
    };
    format!(
        "`{name}` is not written in the source: it is the projection of the {what} `{owner}`, \
         the declaration shown, to {parent}, which it extends. The {what}'s explicit \
         parameters are implicit arguments of `{name}`."
    )
}
