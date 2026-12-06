//! Names of the lemmas that `simps` generates when no projections are written.
//!
//! Mathlib's `simps` (`Mathlib.Tactic.Simps.Basic`) states one lemma per projection of the
//! structure that the declaration's type reduces to, named after the declaration and the
//! projection: `foo_apply`, or `coe_foo` for a projection used `as_prefix`. The projections
//! are the fields of the structure and of the structures it extends, as renamed, removed or
//! added by `initialize_simps_projections`, without proofs. Where the value of a projection
//! is again a structure built with its constructor, `simps` states lemmas for that
//! structure's projections instead (`foo_apply_coe`), except for `Prod`, `PProd`, `Opposite`
//! and `PreOpposite`.
//!
//! The type is elaborated from source (see [`super::elab`]) and the value is read from its
//! tokens. A name that depends on what only Lean decides, such as whether a definition
//! unfolds to a constructor, is left out; one whose type was read with a guess is kept and
//! marked approximate.

use super::elab::{Elab, Frame, Naming, Sig, Term, codomain, syn_head};
use super::instances::{STACK_BYTES, read_facts};
use super::term::Syn;
use super::tokens::tokenize_terms;
use super::{Project, slice};
use crate::lexer::{self, Kind};
use crate::scan::{Decl, DeclKind, Parsed, Span};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A lemma that `simps` generates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimpsName {
    /// Index of the declaration in `Parsed::decls`.
    pub decl: u32,
    /// Index of the `simps` attribute in `Parsed::attrs`.
    pub attr: u32,
    /// The fully qualified name.
    pub name: String,
    /// Whether a step depended on something only Lean's elaborator knows.
    pub approximate: bool,
    /// Whether an approximate name rests on a guess that is often wrong.
    pub low_confidence: bool,
}

/// The structures whose values `simps` does not take apart unless asked to.
const NOT_RECURSIVE: [&str; 4] = ["Prod", "PProd", "Opposite", "PreOpposite"];

/// How many structures deep the values of projections are followed.
const MAX_NESTING: usize = 6;

/// How many times a type is unfolded to find its structure.
const MAX_UNFOLDING: usize = 8;

/// Adds the lemmas as generated declarations, children of the declaration that carries the
/// attribute.
pub fn apply_simps_names(parsed: &mut Parsed, names: &[SimpsName]) {
    for found in names {
        let Some(attr) = parsed.attrs.get(found.attr as usize).copied() else {
            continue;
        };
        let range = Span::new(attr.name.start, attr.span.end);
        parsed.decls.push(Decl {
            kind: DeclKind::Theorem,
            name: Some(found.name.clone()),
            generated: true,
            range,
            selection: range,
            keyword: attr.name,
            signature: attr.span,
            type_: None,
            body: None,
            doc: None,
            attrs: (0, 0),
            modifiers: 0,
            parent: Some(found.decl),
            origin: Some(attr.name),
            approximate: found.approximate,
            low_confidence: found.approximate && found.low_confidence,
        });
    }
}

/// A projection that `simps` uses for a structure.
#[derive(Clone, Debug)]
struct Projection<'a> {
    /// The field it reaches, as a structure instance names it.
    field: String,
    /// Its name in lemmas.
    name: String,
    /// The projection functions from the structure to the field, outermost first; empty for
    /// a composite that a rule adds.
    path: Vec<&'a str>,
    default: bool,
    prefix: bool,
    /// Whether the field is a proof, if known.
    proof: Option<bool>,
}

/// A rule of `initialize_simps_projections`.
#[derive(Clone, Debug)]
enum Rule {
    Rename(String, String),
    Erase(String),
    Add(String),
    Prefix(String),
}

/// How the value of a declaration or of a projection is written.
#[derive(Clone, Copy, Debug)]
enum Written {
    /// Built with a constructor, from the token at the first index to the one before the
    /// second.
    Built(usize, usize, Form),
    /// A constructor applied to arguments, which are not read.
    Constructor,
    /// Surely no constructor to `whnf`: a variable, a literal, a set or a proof, or with
    /// reducible transparency a definition or a projection.
    Stuck,
    /// A definition applied to arguments, which reduces to what its value is; `true` if
    /// reducible transparency unfolds it.
    Applied(bool),
    Unknown,
}

/// Steps of deriving a name that depend on what only Lean's elaborator knows, as bits.
type Doubts = u8;
/// The type of the declaration was elaborated with a guess.
const DOUBT_TYPE: Doubts = 1;
/// Whether a projection holds a proof is not known.
const DOUBT_PROOF: Doubts = 2;
/// Whether a projection holds a structure is not known.
const DOUBT_STRUCTURE: Doubts = 4;
/// Whether a value reduces to a constructor is not known.
const DOUBT_UNFOLD: Doubts = 8;
/// The doubts a name may carry and keep high confidence. Measured on Mathlib, names with no
/// doubt or a doubt about the type alone are right in over 98 cases out of 100; any other
/// doubt brings that under 85.
const CONFIDENT_DOUBTS: Doubts = DOUBT_TYPE;

/// Whether a name with these doubts is left out: measured on Mathlib, fewer than half of
/// the names that may unfold to a constructor and also hold a proof, or also have both
/// their type and structure in doubt, are right.
fn left_out(doubts: Doubts) -> bool {
    let unfold = doubts & DOUBT_UNFOLD != 0;
    let proof = doubts & DOUBT_PROOF != 0;
    let type_and_structure =
        doubts & (DOUBT_TYPE | DOUBT_STRUCTURE) == DOUBT_TYPE | DOUBT_STRUCTURE;
    unfold && (proof || type_and_structure)
}

/// How a constructor application is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// `⟨a, b⟩`
    Anonymous,
    /// `{ x := a, y := b }`
    Instance,
    /// `where x := a; y := b`
    Where,
}

/// A field given in a structure instance.
struct Item<'s> {
    field: &'s str,
    /// The tokens of the value.
    value: (usize, usize),
}

/// The tokens of a declaration, to read how its value is written.
struct Body<'s> {
    src: &'s [u8],
    toks: Vec<lexer::Token>,
    /// For each opening bracket, the index of the closing one.
    close: Vec<usize>,
}

impl<'s> Body<'s> {
    fn new(src: &'s [u8]) -> Self {
        let mut toks = Vec::new();
        lexer::lex(src, &mut toks);
        let mut close = vec![usize::MAX; toks.len()];
        let mut open = Vec::new();
        for (index, token) in toks.iter().enumerate() {
            match token.kind {
                Kind::Open => open.push(index),
                Kind::Close => {
                    if let Some(start) = open.pop() {
                        close[start] = index;
                    }
                }
                _ => {}
            }
        }
        Body { src, toks, close }
    }

    fn text(&self, index: usize) -> &'s str {
        std::str::from_utf8(self.toks[index].text(self.src)).unwrap_or("")
    }

    fn is(&self, index: usize, text: &str) -> bool {
        index < self.toks.len() && self.text(index) == text
    }

    /// The index after the bracketed group or token at `index`.
    fn skip(&self, index: usize) -> usize {
        match self.toks[index].kind {
            Kind::Open if self.close[index] != usize::MAX => self.close[index] + 1,
            _ => index + 1,
        }
    }

    /// The first index in `[a, b)` outside brackets whose token satisfies `test`.
    fn find(&self, a: usize, b: usize, test: impl Fn(usize) -> bool) -> Option<usize> {
        let mut index = a;
        while index < b {
            if test(index) {
                return Some(index);
            }
            index = self.skip(index);
        }
        None
    }

    /// Whether the identifier that heads the term in `[a, b)`, as [`Body::classify`] finds
    /// it, is applied to arguments.
    fn head_applied(&self, a: usize, b: usize) -> bool {
        let (mut a, mut b) = (a, b);
        while a < b {
            match (self.toks[a].kind, self.text(a)) {
                (_, "fun" | "λ") => {
                    let arrow = self.find(a + 1, b, |i| {
                        self.toks[i].kind == Kind::FatArrow || self.is(i, "↦")
                    });
                    match arrow {
                        Some(arrow) => a = arrow + 1,
                        None => return false,
                    }
                }
                (Kind::Open, "(") if self.close[a] == b - 1 => {
                    a += 1;
                    b -= 1;
                }
                (Kind::Sym, "@") => a += 1,
                (Kind::Ident, _) => return a + 1 < b,
                _ => return false,
            }
        }
        false
    }

    /// The parts of `[a, b)` between commas outside brackets.
    fn split_commas(&self, a: usize, b: usize) -> Vec<(usize, usize)> {
        let mut parts = Vec::new();
        let mut start = a;
        while let Some(comma) = self.find(start, b, |i| self.toks[i].kind == Kind::Comma) {
            parts.push((start, comma));
            start = comma + 1;
        }
        if start < b {
            parts.push((start, b));
        }
        parts
    }

    /// How the term in `[a, b)` is written, and the identifier at its head if it is
    /// one. `binders` collects the names that a leading `fun` binds.
    fn classify(
        &self,
        a: usize,
        b: usize,
        binders: &mut Vec<&'s str>,
    ) -> (Written, Option<&'s str>) {
        let (mut a, mut b) = (a, b);
        while a < b {
            let token = self.toks[a];
            let closes_here = token.kind == Kind::Open && self.close[a] == b - 1;
            match (token.kind, self.text(a)) {
                (_, "fun" | "λ") => {
                    let arrow = self.find(a + 1, b, |i| {
                        self.toks[i].kind == Kind::FatArrow || self.is(i, "↦")
                    });
                    let Some(arrow) = arrow else {
                        return (Written::Unknown, None);
                    };
                    for index in a + 1..arrow {
                        if self.toks[index].kind == Kind::Ident {
                            binders.push(self.text(index));
                        }
                    }
                    a = arrow + 1;
                }
                (Kind::Open, "(") if closes_here => {
                    // A tuple is built with `Prod.mk`, which is not followed here.
                    if self
                        .find(a + 1, b - 1, |i| self.toks[i].kind == Kind::Comma)
                        .is_some()
                    {
                        return (Written::Unknown, None);
                    }
                    // `(e : T)` may coerce `e`, and a coercion may unfold to a constructor.
                    if self
                        .find(a + 1, b - 1, |i| self.toks[i].kind == Kind::Colon)
                        .is_some()
                    {
                        return (Written::Unknown, None);
                    }
                    b -= 1;
                    a += 1;
                }
                (Kind::Open, "⟨") if closes_here => {
                    return (Written::Built(a, b, Form::Anonymous), None);
                }
                (Kind::Open, "{") if closes_here => {
                    // A structure instance gives fields with `:=`, a base with `with`, or
                    // nothing; otherwise `{ x | p x }` and `{ x // p x }` are a set and a
                    // subtype, and `{a, b}` is a set.
                    let instance = b - a == 2
                        || self
                            .find(a + 1, b - 1, |i| {
                                self.toks[i].kind == Kind::Assign || self.is(i, "with")
                            })
                            .is_some();
                    let set = self.find(a + 1, b - 1, |i| {
                        self.toks[i].kind == Kind::Bar || self.is(i, "//")
                    });
                    return match (instance, set) {
                        (true, _) => (Written::Built(a, b, Form::Instance), None),
                        (false, Some(_)) => (Written::Stuck, None),
                        (false, None) => (Written::Unknown, None),
                    };
                }
                (Kind::Ident, "where") => return (Written::Built(a, b, Form::Where), None),
                (Kind::Sym, "@") => a += 1,
                (Kind::Num | Kind::Str | Kind::Char, _) => return (Written::Stuck, None),
                (Kind::Ident, name) => {
                    let keyword = matches!(
                        name,
                        "by" | "if" | "match" | "let" | "have" | "show" | "do" | "letI" | "haveI"
                    );
                    // A composition `f ∘ g` or `f ≫ g` is headed by its operator, a
                    // definition that only default transparency unfolds, not by `f`.
                    let infix = self.find(a + 1, b, |i| {
                        self.toks[i].kind == Kind::Sym
                            && matches!(self.text(i), "∘" | "≫" | "⋙" | "≪≫" | "∘ₗ" | "≫ₗ")
                    });
                    if infix.is_some() {
                        return (Written::Applied(false), None);
                    }
                    return match keyword {
                        true => (Written::Unknown, None),
                        false => (Written::Unknown, Some(name)),
                    };
                }
                _ => return (Written::Unknown, None),
            }
        }
        (Written::Unknown, None)
    }

    /// The fields given in a structure instance or `where` block, and the values written
    /// before `with` or as `__ := e`, which give the other fields.
    fn items(&self, a: usize, b: usize, form: Form) -> (Vec<Item<'s>>, Vec<(usize, usize)>) {
        let (start, end) = match form {
            Form::Where => (a + 1, b),
            _ => (a + 1, b - 1),
        };
        let mut bases = Vec::new();
        let mut start = start;
        if form == Form::Instance
            && let Some(with) = self.find(start, end, |i| self.is(i, "with"))
        {
            bases.extend(self.split_commas(start, with));
            start = with + 1;
        }
        // Fields end at a comma or at a line that starts no further right than the first.
        let column = self.toks.get(start).map_or(0, |t| t.col);
        let mut parts = Vec::new();
        let mut first = start;
        let mut index = start;
        while index < end {
            let token = self.toks[index];
            let new_line = index > first && token.lead && token.col <= column;
            if token.kind == Kind::Comma || new_line {
                parts.push((first, index));
                first = if token.kind == Kind::Comma {
                    index + 1
                } else {
                    index
                };
                index = first;
                continue;
            }
            index = self.skip(index);
        }
        if first < end {
            parts.push((first, end));
        }
        let mut items = Vec::new();
        for (s, e) in parts {
            if s >= e || self.toks[s].kind != Kind::Ident {
                continue;
            }
            let Some(assign) = self.find(s + 1, e, |i| self.toks[i].kind == Kind::Assign) else {
                continue;
            };
            let field = self.text(s);
            match field {
                "__" => bases.push((assign + 1, e)),
                _ => items.push(Item {
                    field,
                    value: (assign + 1, e),
                }),
            }
        }
        (items, bases)
    }
}

/// What `simps` needs to know about a project.
struct Simps<'n, 'p, 'a> {
    naming: &'n Naming<'p, 'a>,
    rules: HashMap<&'a str, Vec<Rule>>,
    /// Per type of objects, the structure of the morphisms of its category.
    homs: HashMap<&'a str, Option<&'a str>>,
    projections: Mutex<HashMap<&'a str, Option<Arc<Vec<Projection<'a>>>>>>,
}

/// One declaration being read: its elaborator, tokens and names.
struct Statement<'e, 'p, 's, 'r, 'a> {
    elab: Elab<'e, 'p, 'a>,
    body: Body<'s>,
    /// The names that the signature binds.
    locals: Vec<String>,
    /// The namespace of the lemmas.
    parent: String,
    /// Whether values are unfolded with default transparency, as `simps!` does.
    unfold: bool,
    /// Resolves a constant where the declaration is.
    resolve: &'r dyn Fn(&str) -> Option<&'a str>,
    out: Vec<(String, Doubts)>,
}

impl<'a> Project<'a> {
    /// Derives the lemmas of every `simps` attribute without projections in the package,
    /// per file.
    pub fn simps_names(&self) -> Vec<Vec<SimpsName>> {
        let naming = Naming::new(self);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads())
            .stack_size(STACK_BYTES)
            .build();
        let run = || {
            let facts = read_facts(&naming);
            let _ = naming.facts.set(facts);
            let simps = Simps {
                naming: &naming,
                rules: read_rules(&naming),
                homs: read_homs(&naming),
                projections: Mutex::new(HashMap::new()),
            };
            (0..self.package)
                .into_par_iter()
                .map(|file| simps.file_names(file as u32))
                .collect()
        };
        match pool {
            Ok(pool) => pool.install(run),
            Err(_) => run(),
        }
    }
}

/// The rules of every `initialize_simps_projections` command, by structure; the first
/// command for a structure wins, as Lean keeps the projections it first computes.
fn read_rules<'a>(naming: &Naming<'_, 'a>) -> HashMap<&'a str, Vec<Rule>> {
    let project = naming.project;
    let mut rules: HashMap<&'a str, Vec<Rule>> = HashMap::new();
    for (file, index) in project.files.iter().enumerate() {
        let source = index.file.source;
        for command in &index.file.parsed.commands {
            if slice(source, command.head) != b"initialize_simps_projections" {
                continue;
            }
            let tokens = tokenize_terms(
                slice(source, command.range),
                &mut Vec::new(),
                &project.atoms,
            );
            let mut pos = 1;
            if tokens.get(pos).is_some_and(|t| t.text == "?") {
                pos += 1;
            }
            let Some(target) = tokens.get(pos).filter(|t| t.is_identifier) else {
                continue;
            };
            let place = project.place(file as u32, command.range.start, None);
            let opened = project.table.open_namespaces(&place.scope.opened);
            let site = project.site(&place, &opened, &[], None);
            let Some((structure, rest)) = naming.resolve(&site, &target.text) else {
                continue;
            };
            if !rest.is_empty() || rules.contains_key(structure) {
                continue;
            }
            let texts: Vec<&str> = tokens[pos + 1..].iter().map(|t| &*t.text).collect();
            let inner = match texts.as_slice() {
                ["(", inner @ .., ")"] => inner,
                _ => &[][..],
            };
            let parsed = inner
                .split(|text| *text == ",")
                .filter_map(|rule| match rule {
                    [from, "→" | "->", to] => {
                        Some(Rule::Rename(from.to_string(), to.to_string()))
                    }
                    ["-", name] => Some(Rule::Erase(name.to_string())),
                    ["+", name] => Some(Rule::Add(name.to_string())),
                    ["as_prefix", name] => Some(Rule::Prefix(name.to_string())),
                    _ => None,
                })
                .collect();
            rules.insert(structure, parsed);
        }
    }
    rules
}

/// Whether a constant is a structure or a class with fields.
fn is_structure(naming: &Naming<'_, '_>, name: &str) -> bool {
    declaration(naming, name)
        .is_some_and(|(_, _, decl)| matches!(decl.kind, DeclKind::Structure | DeclKind::Class))
}

/// The file, index and declaration of a constant whose source is at hand.
fn declaration<'a>(naming: &Naming<'_, 'a>, name: &str) -> Option<(u32, u32, &'a Decl)> {
    let project = naming.project;
    let (file, number) = project.table.get(name)?.1.source?;
    let decl = project.files[file as usize]
        .file
        .parsed
        .decls
        .get(number as usize)?;
    Some((file, number, decl))
}

/// Whether a field whose type is `ty` in the signature `sig` holds a proof, if known.
fn is_proof_type<'a>(naming: &Naming<'_, 'a>, sig: &Sig<'a>, ty: &Syn<'a>) -> Option<bool> {
    let target = codomain(ty);
    let head = match target {
        Syn::App(head, _) => &**head,
        other => other,
    };
    match head {
        Syn::Sort(_) => Some(false),
        Syn::Local(index) => match codomain(sig.arena.get(*index as usize)?.ty.as_ref()?) {
            Syn::Sort(sort) => Some(*sort == 0),
            _ => None,
        },
        _ => sort_of(naming, syn_head(target)?),
    }
}

/// Whether the applications of a constant are propositions, from the sort its written
/// type ends in; `None` if that is not written. Lean does not take `Sort u` for `Prop`.
fn sort_of(naming: &Naming<'_, '_>, name: &str) -> Option<bool> {
    let sig = naming.sig(name)?;
    match codomain(sig.result.as_ref()?) {
        Syn::Sort(sort) => Some(*sort == 0),
        _ => None,
    }
}

/// The relations whose statements are propositions.
const RELATIONS: [&str; 17] = [
    "=", "≠", "↔", "≤", "<", "≥", ">", "∈", "∉", "⊆", "⊂", "⊇", "⊃", "∣", "≍", "∧", "∨",
];

/// Whether the type in a field's signature ends in a relation outside brackets, as
/// `hom ≫ inv = 𝟙 X` does, which only a proposition does. Reading such a type fails where
/// it names the fields before it.
fn states_relation(source: &[u8]) -> bool {
    let mut tokens = Vec::new();
    lexer::lex(source, &mut tokens);
    let mut depth = 0usize;
    let mut in_type = false;
    let mut found = false;
    for token in &tokens {
        let text = token.text(source);
        match token.kind {
            Kind::Open => depth += 1,
            Kind::Close => depth = depth.saturating_sub(1),
            Kind::Colon if depth == 0 => in_type = true,
            Kind::Assign if depth == 0 => break,
            // Hypotheses and binders before the conclusion do not count.
            Kind::Comma if depth == 0 => found = false,
            _ if depth == 0 && in_type => {
                if text == "→".as_bytes() || text == b"->" {
                    found = false;
                } else if RELATIONS.iter().any(|relation| relation.as_bytes() == text) {
                    found = true;
                }
            }
            _ => {}
        }
    }
    in_type && found
}

/// The parent structure that a parent projection leads to.
fn parent_structure<'a>(naming: &Naming<'_, 'a>, projection: &str) -> Option<&'a str> {
    naming.sig(projection)?.result.as_ref().and_then(syn_head)
}

/// The fields of a structure and of the structures it extends, parents first, each with
/// the projections that reach it and whether it is a proof. The flag tells whether every
/// parent was found.
type Fields<'a> = (Vec<(String, Vec<&'a str>, Option<bool>)>, bool);

fn fields<'a>(naming: &Naming<'_, 'a>, structure: &'a str, depth: usize) -> Option<Fields<'a>> {
    let (file, number, decl) = declaration(naming, structure)?;
    if !matches!(decl.kind, DeclKind::Structure | DeclKind::Class) || depth > MAX_NESTING {
        return None;
    }
    let decls = &naming.project.files[file as usize].file.parsed.decls;
    let mut out: Vec<(String, Vec<&'a str>, Option<bool>)> = Vec::new();
    let mut complete = true;
    let children = decls
        .iter()
        .enumerate()
        .skip(number as usize + 1)
        .take_while(|(_, child)| child.parent.is_some())
        .filter(|(_, child)| child.parent == Some(number));
    for (index, child) in children {
        let Some(projection) = child.name.as_deref().and_then(|name| naming.constant(name)) else {
            continue;
        };
        match child.kind {
            DeclKind::ParentProjection => {
                let inherited = parent_structure(naming, projection)
                    .and_then(|parent| fields(naming, parent, depth + 1));
                let Some((inherited, found)) = inherited else {
                    complete = false;
                    continue;
                };
                complete &= found;
                for (field, path, proof) in inherited {
                    if out.iter().all(|(other, _, _)| *other != field) {
                        let path = std::iter::once(projection).chain(path).collect();
                        out.push((field, path, proof));
                    }
                }
            }
            DeclKind::Field => {
                let field = projection
                    .rsplit('.')
                    .next()
                    .unwrap_or(projection)
                    .to_string();
                if out.iter().any(|(other, _, _)| *other == field) {
                    continue;
                }
                let sig = naming.sig_of(file, index as u32);
                let proof = sig
                    .as_ref()
                    .and_then(|sig| is_proof_type(naming, sig, sig.result.as_ref()?))
                    .or_else(|| {
                        let source = naming.project.files[file as usize].file.source;
                        states_relation(slice(source, child.signature)).then_some(true)
                    });
                out.push((field, vec![projection], proof));
            }
            _ => {}
        }
    }
    Some((out, complete))
}

/// The projections of a structure that the constructor takes in order, for a value
/// written `⟨a, b, c⟩`: the parent it extends first, then its own fields. `None` if
/// more than one parent leaves it open which are subobjects.
fn constructor_fields<'a>(naming: &Naming<'_, 'a>, structure: &'a str) -> Option<Vec<&'a str>> {
    let (file, number, _) = declaration(naming, structure)?;
    let decls = &naming.project.files[file as usize].file.parsed.decls;
    let children = decls
        .iter()
        .skip(number as usize + 1)
        .take_while(|child| child.parent.is_some())
        .filter(|child| child.parent == Some(number));
    let mut out = Vec::new();
    let mut parents = 0;
    for child in children {
        let name = child.name.as_deref().and_then(|name| naming.constant(name));
        match (child.kind, name) {
            (DeclKind::ParentProjection, Some(name)) => {
                parents += 1;
                out.push(name);
            }
            (DeclKind::Field, Some(name)) => out.push(name),
            _ => {}
        }
    }
    (parents <= 1).then_some(out)
}

impl<'n, 'p, 'a> Simps<'n, 'p, 'a> {
    /// The projections `simps` uses for a structure, once per structure.
    fn projections(&self, structure: &'a str) -> Option<Arc<Vec<Projection<'a>>>> {
        if let Some(known) = self
            .projections
            .lock()
            .ok()
            .and_then(|m| m.get(structure).cloned())
        {
            return known;
        }
        let found = self.read_projections(structure).map(Arc::new);
        if let Ok(mut map) = self.projections.lock() {
            map.insert(structure, found.clone());
        }
        found
    }

    fn read_projections(&self, structure: &'a str) -> Option<Vec<Projection<'a>>> {
        let (fields, complete) = fields(self.naming, structure, 0)?;
        let mut projections: Vec<Projection<'a>> = fields
            .into_iter()
            .map(|(field, path, proof)| Projection {
                name: field.clone(),
                field,
                path,
                default: true,
                prefix: false,
                proof,
            })
            .collect();
        let added = |field: &str, default: bool, prefix: bool| Projection {
            field: field.to_string(),
            name: field.to_string(),
            path: Vec::new(),
            default,
            prefix,
            proof: None,
        };
        for rule in self.rules.get(structure).into_iter().flatten() {
            match rule {
                Rule::Rename(from, to) => match projections.iter_mut().find(|p| p.name == *from) {
                    Some(projection) => projection.name.clone_from(to),
                    None => projections.push(Projection {
                        name: to.clone(),
                        ..added(from, true, false)
                    }),
                },
                Rule::Erase(name) => match projections.iter_mut().find(|p| p.name == *name) {
                    Some(projection) => projection.default = false,
                    None => projections.push(added(name, false, false)),
                },
                Rule::Add(name) => match projections.iter_mut().find(|p| p.name == *name) {
                    Some(projection) => projection.default = true,
                    None => projections.push(added(name, true, false)),
                },
                Rule::Prefix(name) => match projections.iter_mut().find(|p| p.name == *name) {
                    Some(projection) => projection.prefix = true,
                    None => projections.push(added(name, true, true)),
                },
            }
        }
        for projection in &mut projections {
            // A proof is never a default projection.
            if projection.proof == Some(true) {
                projection.default = false;
            }
            if !complete {
                projection.proof = None;
            }
        }
        Some(projections)
    }

    /// The lemmas of the `simps` attributes of one file.
    fn file_names(&self, file: u32) -> Vec<SimpsName> {
        let index = &self.naming.project.files[file as usize];
        let parsed = index.file.parsed;
        let mut out = Vec::new();
        for (number, decl) in parsed.decls.iter().enumerate() {
            if decl.parent.is_some() {
                continue;
            }
            for attr in decl.attrs.0..decl.attrs.1 {
                let name = slice(index.file.source, parsed.attrs[attr as usize].name);
                if !matches!(name, b"simps" | b"simps!" | b"simps?" | b"simps!?") {
                    continue;
                }
                for (name, doubts) in self.names(file, number as u32, attr) {
                    if left_out(doubts) {
                        continue;
                    }
                    out.push(SimpsName {
                        decl: number as u32,
                        attr,
                        name,
                        approximate: doubts != 0,
                        low_confidence: doubts & !CONFIDENT_DOUBTS != 0,
                    });
                }
            }
        }
        out
    }

    /// The lemmas of one `simps` attribute without projections.
    fn names(&self, file: u32, number: u32, attr: u32) -> Vec<(String, Doubts)> {
        let naming = self.naming;
        let project = naming.project;
        let index = &project.files[file as usize];
        let parsed = index.file.parsed;
        let source = index.file.source;
        let decl = &parsed.decls[number as usize];
        let attr = parsed.attrs[attr as usize];
        // Written projections are named by the scanner; options that rename are left out.
        let tokens = tokenize_terms(slice(source, attr.span), &mut Vec::new(), &project.atoms);
        let mut pos = tokens
            .iter()
            .position(|t| t.is_identifier)
            .map_or(0, |p| p + 1);
        let mut depth = 0;
        while pos < tokens.len() {
            let text = &*tokens[pos].text;
            match text {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth -= 1,
                "nameStem" | "notRecursive" => return Vec::new(),
                _ if depth == 0
                    && tokens[pos].is_identifier
                    && !matches!(
                        tokens.get(pos.wrapping_sub(1)).map(|t| &*t.text),
                        Some("-" | "+")
                    ) =>
                {
                    return Vec::new();
                }
                _ => {}
            }
            pos += 1;
        }
        let Some(sig) = naming.sig_of(file, number) else {
            return Vec::new();
        };
        let Some(result) = sig.result.clone() else {
            return Vec::new();
        };
        let place = project.place(file, decl.range.start, Some(decl));
        // An instance named `inst...`, as Lean names anonymous ones, adds nothing to the
        // names but its namespace.
        let (parent, components) = match decl.name.as_deref() {
            Some(full) => {
                let (parent, short) = full.rsplit_once('.').unwrap_or(("", full));
                match decl.kind == DeclKind::Instance && short.starts_with("inst") {
                    true => (parent, Vec::new()),
                    false => (parent, vec![short.to_string()]),
                }
            }
            None if decl.kind == DeclKind::Instance => (place.namespace, Vec::new()),
            None => return Vec::new(),
        };
        let mut elab = Elab::new(naming, sig.arena.clone());
        let ty = elab.elab(&result, &mut Frame::main(), None).0;
        let doubts = match elab.uncertain || sig.uncertain {
            true => DOUBT_TYPE,
            false => 0,
        };
        let Ok(Some((structure, applied))) = self.structure_of(&mut elab, ty) else {
            return Vec::new();
        };
        let opened = project.table.open_namespaces(&place.scope.opened);
        let site = project.site(&place, &opened, &[], None);
        let resolve = |name: &str| {
            let (found, rest) = naming.resolve(&site, name)?;
            rest.is_empty().then_some(found)
        };
        let body = Body::new(slice(source, decl.range));
        let value = match decl.body {
            Some(span) => {
                let offset = span.start - decl.range.start;
                let start = body.toks.partition_point(|t| t.start < offset);
                let start = start
                    + usize::from(body.toks.get(start).is_some_and(|t| t.kind == Kind::Assign));
                (start, body.toks.len())
            }
            None => (0, 0),
        };
        let locals = sig
            .arena
            .iter()
            .map(|local| local.name.to_string())
            .collect();
        let name = slice(source, attr.name);
        let mut statement = Statement {
            elab,
            body,
            locals,
            parent: parent.to_string(),
            unfold: name.contains(&b'!'),
            resolve: &resolve,
            out: Vec::new(),
        };
        let mut written = statement.written(value.0, value.1);
        // Where the value is no constructor to reducible transparency, `simps` unfolds it
        // with default transparency, here and below; it is one then, or the attribute
        // would fail.
        let built = match written {
            Written::Built(..) => true,
            Written::Applied(reducible) => reducible && !statement.unfold,
            _ => false,
        };
        if !built {
            statement.unfold = true;
            written = Written::Constructor;
        }
        statement.add(self, components, structure, applied, written, doubts, 0);
        let mut names: Vec<(String, Doubts)> = Vec::new();
        for (name, doubts) in statement.out {
            match names.iter_mut().find(|(other, _)| *other == name) {
                Some(found) => found.1 &= doubts,
                None => names.push((name, doubts)),
            }
        }
        names
    }
}

impl<'a> Simps<'_, '_, 'a> {
    /// The structure a type reduces to, as `whnf` with default transparency finds it, with
    /// the structure applied to its arguments. `Ok(None)` if the type is surely not a
    /// structure, `Err` if that is not known.
    fn structure_of(
        &self,
        elab: &mut Elab<'_, '_, 'a>,
        ty: Term<'a>,
    ) -> Result<Option<(&'a str, Term<'a>)>, ()> {
        let naming = self.naming;
        let mut ty = elab.zonk(&ty);
        for _ in 0..MAX_UNFOLDING {
            // Lemmas are stated fully applied, so arguments come first.
            while let Term::Pi(_, _, body) = ty {
                ty = *body;
            }
            let name = match &ty {
                // A value under a coercion that was not found may be of any type.
                Term::AppLocal(head, _) if **head == Term::Unknown => return Err(()),
                Term::Sort(_) | Term::Local(_) | Term::AppLocal(..) => return Ok(None),
                Term::App(name, _) | Term::Const(name) => *name,
                _ => return Err(()),
            };
            if is_structure(naming, name) {
                return Ok(Some((name, ty)));
            }
            if name == "Quiver.Hom" {
                return self.hom_structure(elab, &ty);
            }
            if let Some(next) = elab.unfold(&ty) {
                // A value read with a guess may unfold to another structure.
                if naming.sig(name).is_some_and(|sig| sig.value_uncertain) {
                    return Err(());
                }
                ty = elab.zonk(&next);
                continue;
            }
            return match declaration(naming, name).map(|(_, _, decl)| decl.kind) {
                Some(DeclKind::Inductive | DeclKind::Axiom | DeclKind::Opaque) => Ok(None),
                _ => Err(()),
            };
        }
        Err(())
    }

    /// The structure of the morphisms `X ⟶ Y` of a category whose instance gives them, as
    /// the natural transformations of a functor category. The morphisms of a category
    /// variable do not reduce.
    fn hom_structure(
        &self,
        elab: &mut Elab<'_, '_, 'a>,
        hom: &Term<'a>,
    ) -> Result<Option<(&'a str, Term<'a>)>, ()> {
        let Term::App(_, args) = hom else {
            return Err(());
        };
        let [objects, _, source, target] = args.as_slice() else {
            return Err(());
        };
        let objects = elab.zonk(objects);
        let key = match &objects {
            Term::Local(_) => return Ok(None),
            Term::Sort(_) => TYPE_KEY,
            Term::App(name, _) | Term::Const(name) => *name,
            _ => return Err(()),
        };
        let Some(Some(structure)) = self.homs.get(key).copied() else {
            return Err(());
        };
        let values = vec![
            (source.clone(), Some(objects.clone())),
            (target.clone(), Some(objects)),
        ];
        match elab.apply_values(structure, values, None).0 {
            applied @ Term::App(name, _) if name == structure => Ok(Some((structure, applied))),
            _ => Err(()),
        }
    }
}

/// The key of the category of types among the categories that [`read_homs`] reads.
const TYPE_KEY: &str = "Type";

/// The classes whose instances say what the morphisms of a category are.
const CATEGORY_CLASSES: [&str; 8] = [
    "Quiver",
    "CategoryTheory.CategoryStruct",
    "CategoryTheory.Category",
    "CategoryTheory.LargeCategory",
    "CategoryTheory.SmallCategory",
    "CategoryTheory.Groupoid",
    "CategoryTheory.LargeGroupoid",
    "CategoryTheory.SmallGroupoid",
];

/// Per type of objects, the structure that the category instances on it give as `Hom`:
/// `NatTrans` for `C ⥤ D`, as `Hom F G := NatTrans F G` says. `None` where instances
/// disagree or one gives something else.
fn read_homs<'a>(naming: &Naming<'_, 'a>) -> HashMap<&'a str, Option<&'a str>> {
    let project = naming.project;
    let mut homs: HashMap<&'a str, Option<&'a str>> = HashMap::new();
    for (file, index) in project.files.iter().enumerate() {
        for (number, decl) in index.file.parsed.decls.iter().enumerate() {
            if decl.kind != DeclKind::Instance || decl.parent.is_some() {
                continue;
            }
            let Some(sig) = naming.sig_of(file as u32, number as u32) else {
                continue;
            };
            let Some(Syn::App(class, args)) = sig.result.as_ref() else {
                continue;
            };
            let Some(class) = syn_head(class) else {
                continue;
            };
            if !CATEGORY_CLASSES.contains(&class) {
                continue;
            }
            let key = match args.first().map(|arg| &arg.value) {
                Some(Syn::Sort(sort)) if *sort > 0 => TYPE_KEY,
                Some(objects) => match syn_head(objects) {
                    Some(head) => head,
                    None => continue,
                },
                None => continue,
            };
            let hom = instance_hom(naming, file as u32, decl);
            let Some(hom) = hom else {
                continue;
            };
            let entry = homs.entry(key).or_insert(hom);
            if *entry != hom {
                *entry = None;
            }
        }
    }
    homs
}

/// What the `Hom` field of a category instance is: `Some` of a structure, `None` for
/// anything else; nothing where the instance does not give the field.
fn instance_hom<'a>(naming: &Naming<'_, 'a>, file: u32, decl: &'a Decl) -> Option<Option<&'a str>> {
    let project = naming.project;
    let source = project.files[file as usize].file.source;
    let body = Body::new(slice(source, decl.body?));
    let start = usize::from(body.toks.first().is_some_and(|t| t.kind == Kind::Assign));
    let (written, _) = body.classify(start, body.toks.len(), &mut Vec::new());
    let Written::Built(a, b, form) = written else {
        return None;
    };
    let (items, _) = body.items(a, b, form);
    let item = items.iter().find(|item| item.field == "Hom")?;
    let mut binders = Vec::new();
    let (_, head) = body.classify(item.value.0, item.value.1, &mut binders);
    let place = project.place(file, decl.range.start, Some(decl));
    let opened = project.table.open_namespaces(&place.scope.opened);
    let site = project.site(&place, &opened, &[], None);
    let found = head.and_then(|head| naming.resolve(&site, head));
    Some(match found {
        Some((name, "")) if is_structure(naming, name) => Some(name),
        _ => None,
    })
}

impl<'a> Statement<'_, '_, '_, '_, 'a> {
    /// How the term in `[a, b)` of the declaration is written.
    fn written(&self, a: usize, b: usize) -> Written {
        let mut binders = Vec::new();
        let (written, head) = self.body.classify(a, b, &mut binders);
        let Some(head) = head else {
            return written;
        };
        let first = head.split('.').next().unwrap_or(head);
        if binders.contains(&first) || self.locals.iter().any(|local| local == first) {
            // `f x` may need a coercion to the structure, whose instance unfolds to its
            // constructor when the term is elaborated.
            if first == head && self.body.head_applied(a, b) {
                return Written::Unknown;
            }
            // `e` does not reduce; `e.symm` may be a definition applied to it.
            return match first == head || !self.unfold {
                true => Written::Stuck,
                false => Written::Unknown,
            };
        }
        let decl = (self.resolve)(head).and_then(|name| declaration(self.elab.naming, name));
        match decl.map(|(_, _, decl)| decl.kind) {
            Some(DeclKind::Theorem | DeclKind::Lemma) => Written::Stuck,
            Some(DeclKind::Constructor) => Written::Constructor,
            Some(DeclKind::Def | DeclKind::Opaque) => Written::Applied(false),
            Some(DeclKind::Abbrev | DeclKind::Instance) => Written::Applied(true),
            // A projection of a value that does not reduce does not reduce either.
            Some(DeclKind::Field | DeclKind::ParentProjection) if !self.unfold => Written::Stuck,
            _ => Written::Unknown,
        }
    }

    /// The value of a projection in a value written `value` of structure `structure`.
    fn field_value(
        &self,
        value: Written,
        structure: &'a str,
        path: &[&'a str],
        field: &str,
    ) -> Written {
        let naming = self.elab.naming;
        let (a, b, form) = match value {
            Written::Built(a, b, form) => (a, b, form),
            Written::Stuck => return Written::Stuck,
            _ => return Written::Unknown,
        };
        let Some(&first) = path.first() else {
            return Written::Unknown;
        };
        let inner = |written: Written| match path.len() {
            1 => written,
            _ => match parent_structure(naming, first) {
                Some(parent) => self.field_value(written, parent, &path[1..], field),
                None => Written::Unknown,
            },
        };
        if form == Form::Anonymous {
            let args = self.body.split_commas(a + 1, b - 1);
            let Some(order) = constructor_fields(naming, structure) else {
                return Written::Unknown;
            };
            if args.len() != order.len() {
                return Written::Unknown;
            }
            return match order.iter().position(|projection| *projection == first) {
                Some(position) => inner(self.written(args[position].0, args[position].1)),
                None => Written::Unknown,
            };
        }
        let (items, bases) = self.body.items(a, b, form);
        if let Some(item) = items.iter().find(|item| item.field == field) {
            return self.written(item.value.0, item.value.1);
        }
        let short = first.rsplit('.').next().unwrap_or(first);
        if path.len() > 1
            && let Some(item) = items.iter().find(|item| item.field == short)
        {
            return inner(self.written(item.value.0, item.value.1));
        }
        match bases.as_slice() {
            [(s, e)] => match self.written(*s, *e) {
                built @ Written::Built(..) => self.field_value(built, structure, path, field),
                Written::Stuck => Written::Stuck,
                _ => Written::Unknown,
            },
            _ => Written::Unknown,
        }
    }

    /// Adds the lemmas for the projections of a value written `value` of the structure
    /// `structure`, applied as `applied`, to names starting with `components`.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        simps: &Simps<'_, '_, 'a>,
        components: Vec<String>,
        structure: &'a str,
        applied: Term<'a>,
        value: Written,
        doubts: Doubts,
        depth: usize,
    ) {
        let Some(projections) = simps.projections(structure) else {
            self.emit(&components, doubts | DOUBT_STRUCTURE);
            return;
        };
        for projection in projections.iter().filter(|p| p.default) {
            let mut name = components.clone();
            let short = projection
                .name
                .rsplit('.')
                .next()
                .unwrap_or(&projection.name);
            match projection.prefix {
                true => name.insert(0, short.to_string()),
                false => name.push(short.to_string()),
            }
            let doubts = match projection.proof {
                Some(_) => doubts,
                None => doubts | DOUBT_PROOF,
            };
            let target = match projection.path.is_empty() {
                true => Err(()),
                false => self.target(simps, &applied, &projection.path),
            };
            let (nested, nested_applied) = match target {
                Err(()) => {
                    self.emit(&name, doubts | DOUBT_STRUCTURE);
                    continue;
                }
                Ok(Some((nested, _))) if NOT_RECURSIVE.contains(&nested) => {
                    self.emit(&name, doubts);
                    continue;
                }
                Ok(None) => {
                    self.emit(&name, doubts);
                    continue;
                }
                Ok(Some(found)) => found,
            };
            let written = self.field_value(value, structure, &projection.path, &projection.field);
            // Whether `whnf` of the value is a constructor, and whether that is a guess.
            let (constructor, guessed) = match written {
                Written::Built(..) | Written::Constructor => (true, false),
                Written::Stuck => (false, false),
                Written::Applied(reducible) => (self.unfold || reducible, self.unfold || reducible),
                Written::Unknown => (self.unfold, true),
            };
            let doubts = match guessed {
                true => doubts | DOUBT_UNFOLD,
                false => doubts,
            };
            match constructor && depth < MAX_NESTING {
                true => self.add(
                    simps,
                    name,
                    nested,
                    nested_applied,
                    written,
                    doubts,
                    depth + 1,
                ),
                false => self.emit(&name, doubts),
            }
        }
    }

    /// The structure that a projection of a value of type `applied` holds.
    fn target(
        &mut self,
        simps: &Simps<'_, '_, 'a>,
        applied: &Term<'a>,
        path: &[&'a str],
    ) -> Result<Option<(&'a str, Term<'a>)>, ()> {
        let local = self.elab.fresh(Some(applied.clone()));
        let mut value = Term::Local(local);
        let mut ty = applied.clone();
        for projection in path {
            let (next, found) = self.elab.project(projection, value, ty);
            let Some(found) = found else {
                return Err(());
            };
            value = next;
            ty = self.elab.zonk(&found);
        }
        simps.structure_of(&mut self.elab, ty)
    }

    /// Records the lemma named by `components`, joined as `NameStruct.toName` joins them.
    fn emit(&mut self, components: &[String], doubts: Doubts) {
        let last = match components {
            [] => return,
            [only] => format!("{only}_def"),
            _ => components.join("_"),
        };
        let name = match self.parent.is_empty() {
            true => last,
            false => format!("{}.{last}", self.parent),
        };
        self.out.push((name, doubts));
    }
}
