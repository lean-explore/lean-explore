//! Names of anonymous instances, derived as Lean's `mkInstanceName` derives them.
//!
//! Lean names `instance : Foo (Bar α)` after its elaborated type (`Lean.Elab.DeclNameGen`):
//! `inst`, then the last component of every constant of the type in order, each written
//! once, then `Of` and the same for every binder that the type does not depend on. The
//! prefixes of the current namespace count as written already. If no constant comes from
//! the current project, the name ends with the project's suffix, such as `_mathlib`; if
//! the name is taken, `_1`, `_2` and so on are tried.
//!
//! The type is read and elaborated from source (see [`super::elab`]). A name is marked
//! approximate when a step depended on something only Lean's elaborator knows, such as an
//! instance found by type class resolution or a coercion that is not one of the common
//! ones.

use super::elab::{Elab, Facts, Frame, Naming, Shape, Term, syn_head};
use super::term::{Binder, Reader, Syn};
use super::tokens::{Token, flatten, tokenize_terms};
use super::{Project, slice};
use crate::lexer::{self, Kind};
use crate::scan::{Attr, Decl, DeclKind, Parsed, Span};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A name derived for an anonymous instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceName {
    /// Index of the instance in `Parsed::decls`.
    pub decl: u32,
    /// The fully qualified name.
    pub name: String,
    /// Whether a step depended on something only Lean's elaborator knows.
    pub approximate: bool,
    /// Whether an approximate name rests on a guess that is often wrong.
    pub low_confidence: bool,
    /// The names that `to_additive` and `to_dual` attributes without a target give the
    /// instance's translations.
    pub translations: Vec<InstanceTranslation>,
}

/// The translation of an anonymous instance by a `to_additive` or `to_dual` attribute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceTranslation {
    /// Index of the attribute in `Parsed::attrs`.
    pub attr: u32,
    /// The fully qualified name, from Mathlib's `guessName` on the instance's name.
    pub name: String,
}

/// The name of one instance before suffixes make it unique.
struct Base {
    decl: u32,
    offset: u32,
    namespace: String,
    name: String,
    approximate: bool,
    low_confidence: bool,
}

/// The stack of each thread that derives names.
pub(super) const STACK_BYTES: usize = 64 << 20;

/// The classes whose instances say how terms are coerced.
const COERCION_CLASSES: [&[u8]; 4] = [b"SetLike", b"FunLike", b"EquivLike", b"CoeSort"];

/// Gives anonymous instances the names derived for them, marked as generated, and adds
/// their translations. With `ranges_at_name`, a translation's range is the attribute's
/// name, as newer Mathlib records it, instead of the attribute instance.
pub fn apply_instance_names(parsed: &mut Parsed, names: &[InstanceName], ranges_at_name: bool) {
    for found in names {
        let low_confidence = found.approximate && found.low_confidence;
        let Some(decl) = parsed.decls.get_mut(found.decl as usize) else {
            continue;
        };
        decl.name = Some(found.name.clone());
        decl.generated = true;
        decl.approximate = found.approximate;
        decl.low_confidence = low_confidence;
        let kind = decl.kind;
        for translation in &found.translations {
            let attr = parsed.attrs[translation.attr as usize];
            let range = match ranges_at_name {
                true => attr.name,
                false => Span::new(attr.name.start, attr.span.end),
            };
            parsed.decls.push(Decl {
                kind,
                name: Some(translation.name.clone()),
                generated: true,
                range,
                selection: attr.name,
                keyword: attr.name,
                signature: attr.span,
                type_: None,
                body: None,
                doc: None,
                attrs: (0, 0),
                modifiers: 0,
                parent: Some(found.decl),
                origin: Some(attr.name),
                approximate: true,
                low_confidence,
            });
        }
    }
}

/// Whether a `to_additive` or `to_dual` attribute names its target after the declaration:
/// it writes no target and none of `self`, `none` or `existing`.
fn translates_by_name(source: &[u8], attr: &Attr) -> bool {
    let mut tokens = Vec::new();
    lexer::lex(
        slice(source, Span::new(attr.name.end, attr.span.end)),
        &mut tokens,
    );
    let mut depth = 0u32;
    for token in &tokens {
        match token.kind {
            Kind::Open => depth += 1,
            Kind::Close => depth = depth.saturating_sub(1),
            Kind::Ident if depth == 0 => return false,
            _ => {}
        }
    }
    true
}

/// Lean's `String.capitalize`, which changes only ASCII letters.
fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

/// Lean's `String.decapitalize`.
fn decapitalize(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_ascii_lowercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

/// The last component of a name, unless it is a number.
fn last_component(name: &str) -> &str {
    let last = name.rsplit('.').next().unwrap_or(name);
    match last.chars().all(|c| c.is_ascii_digit()) {
        true => "",
        false => last,
    }
}

/// Lean's `mkBaseNameCore`: the text of a shape, each subterm written once.
struct NameGen<'a> {
    seen: HashSet<Shape<'a>>,
    consts: Vec<&'a str>,
}

impl<'a> NameGen<'a> {
    fn core(&mut self, shape: &Shape<'a>, omit_top_forall: bool) -> String {
        if self.seen.contains(shape) {
            return String::new();
        }
        let text = match shape {
            Shape::Const(name) => {
                self.consts.push(name);
                capitalize(last_component(name))
            }
            Shape::App(head, arg) => {
                let head = self.core(head, false);
                head + &self.core(arg, false)
            }
            Shape::Pi(domain, body) => {
                let domain = self.core(domain, false);
                match omit_top_forall && domain.is_empty() {
                    true => self.core(body, true),
                    false => format!("Forall{domain}{}", self.core(body, false)),
                }
            }
            Shape::Sort(0) => "Prop".to_string(),
            Shape::Sort(1) => "Type".to_string(),
            Shape::Sort(_) => "Sort".to_string(),
            Shape::Hidden => String::new(),
        };
        self.seen.insert(shape.clone());
        text
    }
}

/// A coercion instance: its class, the structure it is about, its signature and, for
/// `CoeSort`, the coercion function if it is read.
type CoercionInstance<'a> = (u8, &'a str, Arc<super::elab::Sig<'a>>, Option<&'a str>);

/// Reads what instances say about coercions.
pub(super) fn read_facts<'a>(naming: &Naming<'_, 'a>) -> Facts<'a> {
    let project = naming.project;
    let found: Vec<Vec<CoercionInstance<'a>>> = (0..project.files.len())
        .into_par_iter()
        .map(|file| {
            let index = &project.files[file];
            let source = index.file.source;
            let mut found = Vec::new();
            for (number, decl) in index.file.parsed.decls.iter().enumerate() {
                if decl.kind != DeclKind::Instance {
                    continue;
                }
                let text = slice(source, decl.signature);
                let mentions = |word: &[u8]| memchr::memmem::find(text, word).is_some();
                if !COERCION_CLASSES.iter().any(|word| mentions(word)) {
                    continue;
                }
                let Some(sig) = naming.sig_of(file as u32, number as u32) else {
                    continue;
                };
                let Some(Syn::App(head, args)) = sig.result.as_ref() else {
                    continue;
                };
                let (Some(class), Some(first)) = (syn_head(head), args.first()) else {
                    continue;
                };
                let Some(target) = syn_head(&first.value) else {
                    continue;
                };
                let kind = match class {
                    "SetLike" => 0,
                    "FunLike" | "EquivLike" | "DFunLike" => 1,
                    "CoeSort" => 2,
                    _ => continue,
                };
                let function = match kind {
                    2 => coe_sort_function(naming, file as u32, number as u32),
                    _ => None,
                };
                found.push((kind, target, sig.clone(), function));
            }
            found
        })
        .collect();
    let mut facts = Facts::default();
    for (kind, target, sig, function) in found.into_iter().flatten() {
        match kind {
            0 => {
                facts.setlike.entry(target).or_insert(sig);
            }
            1 => {
                facts.funlike.entry(target).or_insert(sig);
            }
            _ => match function {
                Some(function) => {
                    facts.coe_sort.entry(target).or_insert(function);
                }
                None => {
                    facts.coe_sort_unread.insert(target);
                }
            },
        }
    }
    let has_facts = |facts: &Facts<'a>, name: &str| {
        facts.setlike.contains_key(name)
            || facts.funlike.contains_key(name)
            || facts.coe_sort.contains_key(name)
            || facts.coe_sort_unread.contains(name)
    };
    for index in &project.files {
        for (_, source, target) in &index.file.parsed.translations {
            if has_facts(&facts, source) && !has_facts(&facts, target) {
                facts.translated.entry(target).or_insert(source);
            }
        }
    }
    facts
}

/// The function of a `CoeSort` instance written `:= ⟨f⟩` or `where coe := f`.
fn coe_sort_function<'a>(naming: &Naming<'_, 'a>, file: u32, number: u32) -> Option<&'a str> {
    let project = naming.project;
    let index = &project.files[file as usize];
    let decl = &index.file.parsed.decls[number as usize];
    let body = slice(index.file.source, decl.body?);
    let tokens = tokenize_terms(body, &mut Vec::new(), &project.atoms);
    let texts: Vec<&str> = tokens.iter().map(|t| &*t.text).collect();
    let name = match texts.as_slice() {
        [":=", "⟨", name, "⟩"] => *name,
        ["where", "coe", ":=", name] => *name,
        _ => return None,
    };
    let place = project.place(file, decl.range.start, Some(decl));
    let opened = project.table.open_namespaces(&place.scope.opened);
    let site = project.site(&place, &opened, &[], None);
    let (found, rest) = naming.resolve(&site, name)?;
    rest.is_empty().then_some(found)
}

impl<'a> Project<'a> {
    /// Derives a name for every anonymous instance of every package file, per file.
    pub fn instance_names(&self) -> Vec<Vec<InstanceName>> {
        let naming = Naming::new(self);
        // Elaboration recurses through the terms it reads, so it runs with large stacks.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads())
            .stack_size(STACK_BYTES)
            .build();
        let run = || {
            let facts = read_facts(&naming);
            let _ = naming.facts.set(facts);
            (0..self.package)
                .into_par_iter()
                .map(|file| {
                    let decls = &self.files[file].file.parsed.decls;
                    let anonymous = decls.iter().enumerate().filter(|(_, decl)| {
                        decl.kind == DeclKind::Instance
                            && decl.name.is_none()
                            && decl.parent.is_none()
                    });
                    anonymous
                        .filter_map(|(number, _)| base_name(&naming, file as u32, number as u32))
                        .collect()
                })
                .collect()
        };
        let bases: Vec<Vec<Base>> = match pool {
            Ok(pool) => pool.install(run),
            Err(_) => run(),
        };
        let mut names = self.unique_names(bases);
        self.translate_instance_names(&mut names);
        names
    }

    /// Names the translations of anonymous instances as Mathlib's `targetName` does: the
    /// namespace through the translations registered for it, the last component through
    /// `guessName`.
    fn translate_instance_names(&self, names: &mut [Vec<InstanceName>]) {
        let mut registered: [HashMap<&str, &str>; 2] = [HashMap::new(), HashMap::new()];
        for index in &self.files {
            for (k, source, target) in &index.file.parsed.translations {
                registered[*k as usize].entry(source).or_insert(target);
            }
        }
        for (file, names) in names.iter_mut().enumerate() {
            let index = &self.files[file];
            let parsed = index.file.parsed;
            for found in names.iter_mut() {
                let decl = &parsed.decls[found.decl as usize];
                for number in decl.attrs.0..decl.attrs.1 {
                    let attr = &parsed.attrs[number as usize];
                    let k = match slice(index.file.source, attr.name) {
                        b"to_additive" => 0,
                        b"to_dual" => 1,
                        _ => continue,
                    };
                    if !translates_by_name(index.file.source, attr) {
                        continue;
                    }
                    let (namespace, last) =
                        found.name.rsplit_once('.').unwrap_or(("", &found.name));
                    let parts: Vec<&str> = namespace
                        .split('.')
                        .filter(|part| !part.is_empty())
                        .collect();
                    let translated = (1..=parts.len()).rev().find_map(|len| {
                        let target = registered[k].get(parts[..len].join(".").as_str())?;
                        let mut out: Vec<String> = target.split('.').map(str::to_string).collect();
                        out.extend(parts[len..].iter().map(|part| part.to_string()));
                        Some(out)
                    });
                    let namespace = translated
                        .unwrap_or_else(|| parts.iter().map(|part| part.to_string()).collect());
                    let dict = crate::translate::Dict::shared(k);
                    let name = crate::translate::target_name(last, &namespace, None, dict);
                    // Lean rejects a translation that names the instance itself.
                    if name != found.name {
                        found
                            .translations
                            .push(InstanceTranslation { attr: number, name });
                    }
                }
            }
        }
    }

    /// Whether a constant is declared where `file` at `offset` can see it.
    fn sees_constant(&self, name: &str, file: u32, offset: u32) -> bool {
        let Some((_, entry)) = self.table.get(name) else {
            return false;
        };
        match entry.position {
            Some(position) if position.module == file => position.offset < offset,
            Some(position) => self.table.sees(file, position.module),
            None => true,
        }
    }

    /// Adds `_1`, `_2`, ... to names that are taken where the instance is declared, going
    /// through the files so that each comes after the files it imports.
    fn unique_names(&self, bases: Vec<Vec<Base>>) -> Vec<Vec<InstanceName>> {
        let mut order: Vec<usize> = (0..bases.len()).collect();
        let imports = |file: &usize| {
            let visible = self.table.visible.get(*file);
            visible.map_or(0, |bits| {
                bits.iter().map(|word| word.count_ones()).sum::<u32>()
            })
        };
        order.sort_by_key(|file| (imports(file), *file));
        // Per derived name, where it is derived and whether it is approximate.
        let mut derived: HashMap<String, Vec<(u32, u32, bool)>> = HashMap::new();
        // Per namespace, the approximate names derived in it, which may stand for others.
        let mut guessed: HashMap<&str, Vec<(String, u32, u32)>> = HashMap::new();
        let mut out: Vec<Vec<InstanceName>> = vec![Vec::new(); bases.len()];
        for file in order {
            let file_index = file as u32;
            for base in &bases[file] {
                let earlier = |other: u32, offset: u32| match other == file_index {
                    true => offset < base.offset,
                    false => self.table.sees(file_index, other),
                };
                let full = |name: &str| match base.namespace.is_empty() {
                    true => name.to_string(),
                    false => format!("{}.{name}", base.namespace),
                };
                // Whether the name is taken, and whether only by an approximate name.
                let taken = |name: &str| {
                    let full = full(name);
                    if self.sees_constant(&full, file_index, base.offset) {
                        return Some(false);
                    }
                    let places = derived.get(&full)?;
                    let visible = places
                        .iter()
                        .filter(|(other, offset, _)| earlier(*other, *offset));
                    visible
                        .map(|(_, _, approximate)| *approximate)
                        .reduce(|a, b| a && b)
                };
                let mut approximate = base.approximate;
                let mut low_confidence = base.low_confidence;
                let mut name = base.name.clone();
                let mut suffix = 0;
                while let Some(by_guess) = taken(&name)
                    && suffix < 64
                {
                    approximate |= by_guess;
                    low_confidence |= by_guess && base.approximate;
                    suffix += 1;
                    name = format!("{}_{suffix}", base.name);
                }
                // An approximate name derived earlier may truly be this one.
                let namespace: &str = &base.namespace;
                let shadowed = guessed.get(namespace).is_some_and(|names| {
                    names.iter().any(|(other, file, offset)| {
                        other.starts_with(&base.name) && earlier(*file, *offset)
                    })
                });
                approximate |= shadowed;
                low_confidence |= shadowed && base.approximate;
                let full = full(&name);
                derived.entry(full.clone()).or_default().push((
                    file_index,
                    base.offset,
                    approximate,
                ));
                if base.approximate {
                    guessed.entry(namespace).or_default().push((
                        base.name.clone(),
                        file_index,
                        base.offset,
                    ));
                }
                out[file].push(InstanceName {
                    decl: base.decl,
                    name: full,
                    approximate,
                    low_confidence,
                    translations: Vec::new(),
                });
            }
        }
        out
    }
}

/// The base name of the anonymous instance `number` of package file `file`.
fn base_name<'a>(naming: &Naming<'_, 'a>, file: u32, number: u32) -> Option<Base> {
    let project = naming.project;
    let index = &project.files[file as usize];
    let parsed = index.file.parsed;
    let source = index.file.source;
    let decl = &parsed.decls[number as usize];
    let place = project.place(file, decl.range.start, Some(decl));
    let opened = project.table.open_namespaces(&place.scope.opened);
    let activated = project.activated(&project.notations, &place.scope.opened);
    let site = project.site(&place, &opened, &activated, None);
    let scope = place.scope;
    let variable_tokens: Vec<Vec<Token<'_>>> = scope
        .variables
        .iter()
        .map(|variable| {
            let mut tokens = Vec::new();
            flatten(&variable.type_items, &mut tokens);
            tokens
        })
        .collect();
    let signature = tokenize_terms(
        slice(source, decl.signature),
        &mut Vec::new(),
        &project.atoms,
    );
    let no_holes: [Box<str>; 0] = [];
    let mut reader = Reader::new(naming, &site, &signature, &no_holes, 0);
    let mut section = Vec::new();
    for (variable, tokens) in scope.variables.iter().zip(&variable_tokens) {
        let binder = Binder::of_bracket(variable.opening).unwrap_or(Binder::Explicit);
        let ty = match tokens.is_empty() {
            true => None,
            false => {
                reader.set_tokens(tokens);
                Some(reader.span(tokens.len()))
            }
        };
        if variable.names.is_empty() {
            section.push(reader.bind("", binder, ty.clone()));
        }
        for name in &variable.names {
            section.push(reader.bind(name, binder, ty.clone()));
        }
    }
    reader.set_tokens(&signature);
    reader.uncertain = false;
    reader.pos = super::elab::header_start(&signature, "");
    let (binders, ty) = reader.header(signature.len());
    let ty = ty?;
    let read_with_guess = reader.uncertain;
    let stopped = reader.pos < signature.len();
    let mut approximate = read_with_guess || stopped;
    let mut elab = Elab::new(naming, reader.arena);
    let mut domains = Vec::new();
    for (k, local) in binders.iter().enumerate() {
        elab.origin = k;
        domains.push(elab.elab_local_type(*local));
    }
    elab.origin = binders.len();
    let (result, _) = elab.elab(&ty, &mut Frame::main(), Some(&Term::Sort(2)));
    let mut result = elab.zonk(&result);
    let mut binders = binders;
    let mut domains: Vec<Option<Term<'a>>> = domains
        .iter()
        .map(|domain| domain.as_ref().map(|d| elab.zonk(d)))
        .collect();
    // Lean opens the binders that start the type as it opens the instance's own.
    while let Term::Pi(local, domain, body) = result {
        approximate |= elab.locals[local as usize].binder == Binder::Instance;
        binders.push(local);
        domains.push(Some(*domain));
        result = *body;
    }
    let used = binder_usage(&mut elab, &binders, &domains, &result, &section);

    // `mkBaseName`: the namespace's prefixes count as seen, the body is named first, then
    // the binders it does not depend on, innermost first.
    let mut generator = NameGen {
        seen: HashSet::new(),
        consts: Vec::new(),
    };
    let namespace = place.namespace.replace(['«', '»'], "");
    let mut prefix = namespace.as_str();
    while !prefix.is_empty() {
        // A private constant has another name, so it does not stand for the namespace.
        let public = project
            .table
            .get(prefix)
            .is_some_and(|(_, entry)| !entry.is_private);
        if public
            && project.sees_constant(prefix, file, decl.range.start)
            && let Some(constant) = naming.constant(prefix)
        {
            generator.seen.insert(Shape::Const(constant));
            generator.consts.push(constant);
        }
        prefix = prefix.rsplit_once('.').map_or("", |(outer, _)| outer);
    }
    let body = elab.shape(&result);
    let shapes: Vec<Shape<'a>> = domains
        .iter()
        .zip(&used)
        .map(|(domain, used)| match (domain, used) {
            (Some(domain), false) => elab.shape(domain),
            _ => Shape::Hidden,
        })
        .collect();
    let mut name = format!("inst{}", generator.core(&body, false));
    let mut of: Vec<String> = Vec::new();
    for shape in shapes.iter().rev() {
        let text = generator.core(shape, true);
        if !text.is_empty() {
            of.push(format!("Of{text}"));
        }
    }
    for text in of.iter().rev() {
        name.push_str(text);
    }
    approximate |= elab.uncertain;

    // The project suffix, unless a constant comes from this module or this project.
    let root = index.file.module.split('.').next().unwrap_or("");
    let mut local = false;
    for constant in &generator.consts {
        match project
            .table
            .get(constant)
            .and_then(|(_, entry)| entry.source)
        {
            Some((other, _)) => {
                let module = project.files[other as usize].file.module;
                local |= other == file || module.split('.').next() == Some(root);
            }
            None => approximate = true,
        }
    }
    if !local {
        name.push('_');
        name.push_str(&decapitalize(root));
    }
    Some(Base {
        decl: number,
        offset: decl.range.start,
        namespace,
        name,
        approximate,
        // Measured on Mathlib, names are mostly wrong when the signature was not read to its
        // end, when both reading and elaborating it guessed, or after a wild guess.
        low_confidence: stopped || (read_with_guess && elab.uncertain) || elab.wild_guess,
    })
}

/// A type after its leading binders.
fn codomain<'t, 'a>(term: &'t Term<'a>) -> &'t Term<'a> {
    match term {
        Term::Pi(_, _, body) => codomain(body),
        other => other,
    }
}

/// The class of an instance type such as `Mul α` or `∀ i, Mul (β i)`.
fn class_of<'a>(term: &Term<'a>) -> Option<&'a str> {
    codomain(term).head()
}

/// Whether two applications of one class have the same arguments where both are known.
fn same_arguments(first: &Term<'_>, second: &Term<'_>) -> bool {
    let (Term::App(_, first), Term::App(_, second)) = (first, second) else {
        return true;
    };
    let unknown = |term: &Term<'_>| matches!(term, Term::Meta(_) | Term::Unknown);
    first
        .iter()
        .zip(second)
        .all(|(a, b)| unknown(a) || unknown(b) || a == b)
}

/// The locals a term mentions that it does not bind itself.
fn free_locals(term: &Term<'_>) -> Vec<u32> {
    let mut found = Vec::new();
    term.locals(&mut found);
    let mut bound = Vec::new();
    bound_locals(term, &mut bound);
    found.retain(|local| !bound.contains(local));
    found
}

fn bound_locals(term: &Term<'_>, out: &mut Vec<u32>) {
    match term {
        Term::Pi(local, domain, body) => {
            out.push(*local);
            bound_locals(domain, out);
            bound_locals(body, out);
        }
        Term::Lam(local, body) => {
            out.push(*local);
            bound_locals(body, out);
        }
        Term::App(_, args) => args.iter().for_each(|arg| bound_locals(arg, out)),
        Term::AppLocal(head, args) => {
            bound_locals(head, out);
            args.iter().for_each(|arg| bound_locals(arg, out));
        }
        _ => {}
    }
}

/// Which binders of an instance its type depends on: those a later binder or the type
/// mentions, and the instance binders that meet an instance a later part asks for.
fn binder_usage<'a>(
    elab: &mut Elab<'_, '_, 'a>,
    binders: &[u32],
    domains: &[Option<Term<'a>>],
    result: &Term<'a>,
    section: &[u32],
) -> Vec<bool> {
    let count = binders.len();
    let mut used: Vec<bool> = (0..count)
        .map(|j| {
            let local = binders[j];
            let later = domains[j + 1..].iter().flatten();
            result.mentions(local) || later.clone().any(|domain| domain.mentions(local))
        })
        .collect();
    let is_instance = |local: u32, elab: &Elab<'_, '_, 'a>| {
        elab.locals[local as usize].binder == Binder::Instance
    };
    let mut section_types: Vec<Term<'a>> = Vec::new();
    for local in section {
        if is_instance(*local, elab)
            && let Some(ty) = elab.local_type(*local)
        {
            section_types.push(elab.zonk(&ty));
        }
    }
    let requirements = elab.requirements.clone();
    for (origin, requirement) in requirements {
        let requirement = elab.zonk(&requirement);
        let Some(class) = class_of(&requirement) else {
            continue;
        };
        let wanted = free_locals(&requirement);
        let covers = |ty: &Term<'a>| {
            let have = free_locals(ty);
            wanted.iter().all(|local| have.contains(local))
        };
        let derives = |ty: &Term<'a>| {
            let head = class_of(ty);
            head.is_some_and(|head| head != class && elab.naming.ancestors(head).contains(&class))
        };
        let mut exact = Vec::new();
        let mut derived = Vec::new();
        for j in 0..origin.min(count) {
            let Some(domain) = &domains[j] else {
                continue;
            };
            if !is_instance(binders[j], elab) || !covers(domain) {
                continue;
            }
            if class_of(domain) == Some(class) {
                // `SMul R M` does not meet `SMul M M`.
                if same_arguments(codomain(domain), codomain(&requirement)) {
                    exact.push(j);
                }
            } else if derives(domain) {
                derived.push(j);
            }
        }
        let section_exact = section_types
            .iter()
            .any(|ty| class_of(ty) == Some(class) && covers(ty));
        let section_derived = section_types.iter().any(|ty| derives(ty) && covers(ty));
        if let Some(&j) = exact.last() {
            used[j] = true;
        } else if section_exact {
        } else if let [j] = derived.as_slice() {
            used[*j] = true;
            elab.uncertain |= section_derived;
        } else if let Some(&j) = derived.last() {
            used[j] = true;
            elab.uncertain = true;
        } else if !section_derived && !wanted.is_empty() {
            // Something meets it that is not a parent: perhaps one of the binders.
            let overlaps = (0..origin.min(count)).any(|j| {
                let mut have = Vec::new();
                if let Some(domain) = &domains[j] {
                    domain.locals(&mut have);
                }
                is_instance(binders[j], elab) && !used[j] && wanted.iter().any(|l| have.contains(l))
            });
            elab.uncertain |= overlaps;
        }
        // An instance of a compound type, such as `Mul (Finset α)`, is built from instances
        // that type class resolution picks, which may be any of the binders.
        let compound = match codomain(&requirement) {
            Term::App(_, args) => args.iter().any(|arg| {
                matches!(
                    arg,
                    Term::App(..)
                        | Term::AppLocal(..)
                        | Term::Pi(..)
                        | Term::Lam(..)
                        | Term::Unknown
                )
            }),
            _ => false,
        };
        if compound {
            for j in 0..origin.min(count) {
                let mut have = Vec::new();
                if let Some(domain) = &domains[j] {
                    domain.locals(&mut have);
                }
                if is_instance(binders[j], elab)
                    && !used[j]
                    && wanted.iter().any(|l| have.contains(l))
                {
                    elab.uncertain = true;
                }
            }
        }
    }
    used
}
