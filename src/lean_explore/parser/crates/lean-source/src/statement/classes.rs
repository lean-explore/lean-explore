//! Which names are classes, and which parameters of a class are outputs.
//!
//! Lean takes every local variable whose type is a class as an instance, whatever its
//! brackets, and fills the `outParam` arguments of a class from the instance it finds. Both
//! decide which section variables an elaborated statement uses, and neither shows in the
//! text. Statement contexts approximate them with a table of the classes that the project
//! and its context files declare, and of the `abbrev`s and notations that stand for one.

use super::binders::{binder_groups, split_binder};
use super::names::{binder_names, free_names};
use super::select::{split_extends, split_signature};
use super::text::{char_at, code_text, is_space};
use super::tokens::is_identifier_character;
use super::{Declaration, File, slice};
use crate::refs::notation::{Part, read_notations};
use crate::scan::{DeclKind, Span};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// What statement contexts use of a class.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassInfo {
    /// Per explicit parameter, in order, whether it is an `outParam`.
    pub outputs: Vec<bool>,
    /// Whether the class is a proposition, as `class Fact (p : Prop) : Prop` is.
    pub is_prop: bool,
}

impl ClassInfo {
    /// The information two classes with one short name share: outputs only where they agree.
    fn merge(&mut self, other: &ClassInfo) {
        if self.outputs != other.outputs {
            self.outputs.clear();
        }
        self.is_prop &= other.is_prop;
    }
}

/// The classes of a project and its context files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Classes {
    by_name: HashMap<String, ClassInfo>,
    /// By the last component of the name, for a class written relative to an open namespace.
    by_last: HashMap<String, ClassInfo>,
}

/// Whether the attributes before a declaration's keyword include `class`, as in
/// `@[class] structure`.
fn has_class_attribute(prefix: &str) -> bool {
    let code = code_text(prefix);
    let mut rest = code.as_str();
    while let Some(open) = rest.find("@[") {
        let inner = &rest[open + 2..];
        let end = inner.find(']').unwrap_or(inner.len());
        let listed = inner[..end]
            .split(|c: char| c == ',' || is_space(c))
            .any(|item| item == "class");
        if listed {
            return true;
        }
        rest = &inner[end..];
    }
    false
}

/// The class a declaration declares, with its name.
fn class_of(file: &File<'_>, declaration: &Declaration<'_>) -> Option<(String, ClassInfo)> {
    let name = declaration.name.filter(|_| !declaration.generated)?;
    let is_class = match declaration.kind {
        DeclKind::Class | DeclKind::ClassInductive | DeclKind::ClassAbbrev => true,
        DeclKind::Structure | DeclKind::Inductive => {
            let before = Span::new(declaration.range.start, declaration.signature.start);
            declaration.range.start <= declaration.signature.start
                && has_class_attribute(slice(file.source, before))
        }
        _ => false,
    };
    if !is_class {
        return None;
    }
    let signature = code_text(slice(file.source, declaration.signature));
    let (binders, type_text) = split_signature(&signature);
    let (binders, _) = split_extends(binders);
    let mut outputs = Vec::new();
    for (bracket, inner) in binder_groups(binders) {
        if bracket != '(' {
            continue;
        }
        let (names, binder_type) = split_binder(inner);
        if names.is_empty() {
            let count = binder_names(inner).map_or(0, |names| names.len());
            outputs.extend(std::iter::repeat_n(false, count));
            continue;
        }
        let output = binder_type.trim_start().starts_with("outParam");
        outputs.extend(std::iter::repeat_n(output, names.len()));
    }
    let sort = type_text.trim();
    let is_prop = sort.strip_prefix("Prop").is_some_and(|rest| {
        rest.chars()
            .next()
            .is_none_or(|c| !is_identifier_character(c))
    });
    Some((name.to_string(), ClassInfo { outputs, is_prop }))
}

/// The names of the explicit parameters in `binders`, the text of a signature after its
/// keyword and name: those in `()` and those written bare, as in `abbrev FunLike F α β`.
fn explicit_parameters(binders: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut at = 0;
    while let Some(c) = char_at(binders, at) {
        if is_space(c) {
            at += c.len_utf8();
        } else if matches!(c, '(' | '[' | '{' | '⟨' | '⦃') {
            let end = group_end(binders, at);
            if c == '(' && end > at + 1 {
                let inner = &binders[at + 1..end - 1];
                match split_binder(inner) {
                    (group, _) if !group.is_empty() => {
                        names.extend(group.into_iter().map(String::from));
                    }
                    _ => names.extend(binder_names(inner).unwrap_or_default()),
                }
            }
            at = end;
        } else {
            let end = binders[at..]
                .find(|c: char| is_space(c) || matches!(c, '(' | '[' | '{' | '⟨' | '⦃'))
                .map_or(binders.len(), |offset| at + offset);
            names.push(binders[at..end].to_string());
            at = end;
        }
    }
    names
}

/// A name that stands for a class application: an `abbrev` whose body applies a class, as
/// `abbrev FunLike F α β := DFunLike F α fun _ => β` does, or a notation whose expansion is a
/// class's name, as `notation "AffineSpace" => AddTorsor` is.
struct Abbreviation {
    name: String,
    /// The explicit parameters of an `abbrev`.
    parameters: Vec<String>,
    /// The class application it stands for.
    body: String,
}

/// The abbreviation a declaration declares, if it is an `abbrev` with a term for its body.
fn abbreviation_of(file: &File<'_>, declaration: &Declaration<'_>) -> Option<Abbreviation> {
    let name = declaration.name.filter(|_| !declaration.generated)?;
    if declaration.kind != DeclKind::Abbrev || declaration.signature.end > declaration.range.end {
        return None;
    }
    let signature = code_text(slice(file.source, declaration.signature));
    let (binders, _) = split_signature(&signature);
    // The binders follow the keyword and the name.
    let mut rest = binders.trim_start_matches(is_space);
    for _ in 0..2 {
        let word = rest.find(is_space).unwrap_or(rest.len());
        rest = rest[word..].trim_start_matches(is_space);
    }
    let after = Span::new(declaration.signature.end, declaration.range.end);
    let body = code_text(slice(file.source, after));
    let body = body.trim_start_matches(is_space).strip_prefix(":=")?;
    Some(Abbreviation {
        name: name.to_string(),
        parameters: explicit_parameters(rest),
        body: body.trim().to_string(),
    })
}

/// The notations of a file that stand for a name alone, as `notation "AffineSpace" =>
/// AddTorsor` does.
fn name_notations(file: &File<'_>) -> Vec<Abbreviation> {
    read_notations(file.source, file.commands)
        .into_iter()
        .filter_map(|written| {
            let [pattern] = written.patterns.as_slice() else {
                return None;
            };
            let [Part::Atom(atom)] = pattern.as_slice() else {
                return None;
            };
            let [expansion] = written.expansions.as_slice() else {
                return None;
            };
            let target = code_text(slice(file.source, *expansion)).trim().to_string();
            let is_name = !target.is_empty()
                && target
                    .chars()
                    .all(|c| is_identifier_character(c) || matches!(c, '.' | '«' | '»'));
            let atom = atom.trim();
            (is_name && !atom.is_empty()).then(|| Abbreviation {
                name: atom.to_string(),
                parameters: Vec::new(),
                body: target,
            })
        })
        .collect()
}

impl Classes {
    /// Reads the classes that the files declare, `files` and `context` alike, with the
    /// abbreviations and notations that stand for them.
    pub fn new<'s>(files: &[File<'s>], context: &[File<'s>]) -> Classes {
        type Found = (Vec<(String, ClassInfo)>, Vec<Abbreviation>);
        let found: Vec<Found> = files
            .par_iter()
            .chain(context.par_iter())
            .map(|file| {
                let classes = file
                    .declarations
                    .iter()
                    .filter_map(|declaration| class_of(file, declaration))
                    .collect();
                let mut abbreviations: Vec<Abbreviation> = file
                    .declarations
                    .iter()
                    .filter_map(|declaration| abbreviation_of(file, declaration))
                    .collect();
                abbreviations.extend(name_notations(file));
                (classes, abbreviations)
            })
            .collect();
        let mut classes = Classes::default();
        let mut abbreviations = Vec::new();
        for (found, abbreviated) in found {
            for (name, info) in found {
                classes.add(name, info);
            }
            abbreviations.extend(abbreviated);
        }
        // An abbreviation may stand for another; two rounds settle the chains that occur.
        for _ in 0..2 {
            let resolved: Vec<(String, ClassInfo)> = abbreviations
                .iter()
                .filter(|abbreviation| !classes.by_name.contains_key(&abbreviation.name))
                .filter_map(|abbreviation| classes.abbreviated(abbreviation))
                .collect();
            for (name, info) in resolved {
                classes.add(name, info);
            }
        }
        classes
    }

    fn add(&mut self, name: String, info: ClassInfo) {
        let last = name.rsplit('.').next().unwrap_or(&name).to_string();
        self.by_last
            .entry(last)
            .and_modify(|known| known.merge(&info))
            .or_insert_with(|| info.clone());
        self.by_name.entry(name).or_insert(info);
    }

    /// The class an abbreviation stands for, with its own parameters: one is an output when
    /// it appears in output arguments of the class only.
    fn abbreviated(&self, abbreviation: &Abbreviation) -> Option<(String, ClassInfo)> {
        let (head, arguments) = class_application(&abbreviation.body)?;
        let info = self.get(head)?;
        let mentioned: Vec<(HashSet<String>, bool)> = arguments
            .iter()
            .zip(info.outputs.iter().chain(std::iter::repeat(&false)))
            .map(|(argument, &output)| (free_names(argument, &HashSet::new()), output))
            .collect();
        let outputs = if abbreviation.parameters.is_empty() {
            // A notation stands for the class itself.
            info.outputs.clone()
        } else {
            abbreviation
                .parameters
                .iter()
                .map(|parameter| {
                    let in_output = mentioned
                        .iter()
                        .any(|(names, out)| *out && names.contains(parameter));
                    let in_input = mentioned
                        .iter()
                        .any(|(names, out)| !*out && names.contains(parameter));
                    in_output && !in_input
                })
                .collect()
        };
        let info = ClassInfo {
            outputs,
            is_prop: info.is_prop,
        };
        Some((abbreviation.name.clone(), info))
    }

    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// The class a name written in a type refers to: by its full name, or by its last
    /// component when no class has the full name.
    pub fn get(&self, written: &str) -> Option<&ClassInfo> {
        let written = written.strip_prefix("_root_.").unwrap_or(written);
        self.by_name.get(written).or_else(|| {
            let last = written.rsplit('.').next()?;
            self.by_last.get(last)
        })
    }
}

/// The end of the bracketed group that opens at `at`, or the end of the text.
fn group_end(text: &str, at: usize) -> usize {
    let mut depth = 0i64;
    for (offset, c) in text[at..].char_indices() {
        match c {
            '(' | '[' | '{' | '⟨' | '⦃' => depth += 1,
            ')' | ']' | '}' | '⟩' | '⦄' => {
                depth -= 1;
                if depth == 0 {
                    return at + offset + c.len_utf8();
                }
            }
            _ => {}
        }
    }
    text.len()
}

/// A type written as a class applied to arguments, as `FunLike F α β` or
/// `Module 𝕜 (E i)`: the name written at its head and its positional arguments. A type whose
/// head is not a name, or which has an operator at the top level (`α → β`) outside a trailing
/// `fun`, gives nothing; so does `@C …`, whose arguments are not the explicit ones. A named
/// argument `(x := v)` is left out.
pub fn class_application(type_text: &str) -> Option<(&str, Vec<&str>)> {
    let text = type_text.trim();
    let head_end = text
        .char_indices()
        .find(|&(_, c)| is_space(c))
        .map_or(text.len(), |(at, _)| at);
    let head = &text[..head_end];
    let starts_name = head.chars().next().is_some_and(|c| {
        c != '@' && (c == '«' || is_identifier_character(c) && !c.is_ascii_digit())
    });
    let is_name = head
        .chars()
        .all(|c| is_identifier_character(c) || matches!(c, '.' | '«' | '»'));
    if !starts_name || !is_name {
        return None;
    }
    let mut arguments = Vec::new();
    let mut at = head_end;
    while let Some(c) = char_at(text, at) {
        if is_space(c) {
            at += c.len_utf8();
            continue;
        }
        let rest = &text[at..];
        let is_fun = c == 'λ'
            || rest.strip_prefix("fun").is_some_and(|after| {
                after
                    .chars()
                    .next()
                    .is_none_or(|c| !is_identifier_character(c))
            });
        let end = if is_fun {
            // `fun x => b` as the last argument runs to the end, as in
            // `DFunLike F α fun _ => β`.
            text.len()
        } else if matches!(c, '(' | '[' | '{' | '⟨' | '⦃') {
            group_end(text, at)
        } else if is_identifier_character(c) || matches!(c, '«' | '_') {
            text[at..]
                .char_indices()
                .find(|&(_, c)| is_space(c) || matches!(c, '(' | '{' | '⟨' | '⦃'))
                .map_or(text.len(), |(offset, _)| at + offset)
        } else {
            // An operator: the type is not a class application.
            return None;
        };
        let argument = &text[at..end];
        let named = argument.starts_with('(')
            && argument[1..]
                .split_once(":=")
                .is_some_and(|(name, _)| name.trim().chars().all(is_identifier_character));
        if !named {
            arguments.push(argument);
        }
        at = end;
    }
    Some((head, arguments))
}
