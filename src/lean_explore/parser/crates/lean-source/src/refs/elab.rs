//! As much elaboration as naming a declaration after its type needs.
//!
//! [`Sig`] is the signature of a constant read from its source: its parameters, with the
//! section variables it includes, and its type. [`Elab`] turns a [`Syn`] into a [`Term`]
//! with every argument in place: it fills the implicit arguments that unification with the
//! explicit ones determines, inserts the coercions to types and functions that Lean
//! inserts, and records the instances that the term asks for. What only type class
//! resolution, unfolding or a coercion it does not know could decide is marked uncertain.

use super::term::{Binder, LocalInfo, Reader, Syn, SynArg, Template};
use super::tokens::{Token, flatten, mentioned_names, tokenize_terms};
use super::walk::Lookup;
use super::{Project, Site, slice};
use crate::scan::DeclKind;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

/// The longest value of a definition that is read to unfold it, in tokens.
const UNFOLD_TOKENS: usize = 48;

/// How many definitions are unfolded to find the `SetLike` instance of a type.
const MAX_SET_UNFOLDING: usize = 4;

/// How deeply terms are elaborated inside each other.
const MAX_DEPTH: u32 = 32;

/// The operators that Lean's `binop%` elaborates with both operands at one type.
const BINARY_OPERATORS: [&str; 6] = [
    "HAdd.hAdd",
    "HSub.hSub",
    "HMul.hMul",
    "HDiv.hDiv",
    "HMod.hMod",
    "HAppend.hAppend",
];

/// The operators whose notation goes through `binop%`, `binop_lazy%`, `unop%`, `leftact%` or
/// `rightact%`. Lean elaborates their numeral operands without an expected type, so the
/// `OfNat` instance of each waits for a later synthesis step.
const OPERATOR_TREES: [&str; 15] = [
    "HAdd.hAdd",
    "HSub.hSub",
    "HMul.hMul",
    "HDiv.hDiv",
    "HMod.hMod",
    "HAppend.hAppend",
    "HAnd.hAnd",
    "HOr.hOr",
    "HXor.hXor",
    "HOrElse.hOrElse",
    "HAndThen.hAndThen",
    "SProd.sprod",
    "Neg.neg",
    "HPow.hPow",
    "HSMul.hSMul",
];

/// The relations whose notation goes through `binrel%` or `binrel_no_prop%`, which
/// synthesizes the instances its operands wait for once their types are known.
const RELATIONS: [&str; 11] = [
    "LE.le",
    "GE.ge",
    "LT.lt",
    "GT.gt",
    "Eq",
    "Ne",
    "BEq.beq",
    "bne",
    "ValuativeRel.vle",
    "ValuativeRel.vlt",
    "ValuativeRel.veq",
];

/// Wrappers of a parameter's type that do not change what it is.
const TYPE_WRAPPERS: [&str; 4] = ["outParam", "semiOutParam", "optParam", "autoParam"];

/// The signature of a constant.
#[derive(Debug)]
pub struct Sig<'a> {
    /// Its locals: the parameters and the locals bound inside their types.
    pub arena: Vec<LocalInfo<'a>>,
    /// The parameters, in order, as indexes into `arena`.
    pub params: Vec<u32>,
    /// Per parameter, whether its argument is a type or a type family.
    pub type_former: Vec<bool>,
    /// The type after the parameters, if it is written or known.
    pub result: Option<Syn<'a>>,
    /// Whether the definition may take further section variables, which only elaborating
    /// its value would show: implicit types that an instance variable it uses mentions.
    pub doubtful: bool,
    /// For a parent projection, whether it is surely a projection to a subobject: the
    /// first parent is.
    pub subobject: Option<bool>,
    /// The value of a short definition, which `whnf` would unfold to.
    pub value: Option<Syn<'a>>,
    /// Whether reading the value guessed, so that it may unfold to something else.
    pub value_uncertain: bool,
    /// Whether reading the binders and type of the declaration itself guessed or stopped
    /// short.
    pub uncertain: bool,
}

/// What instances of a project say about coercions.
#[derive(Default)]
pub struct Facts<'a> {
    /// Per structure, the `SetLike` instances whose first argument it heads.
    pub setlike: HashMap<&'a str, Arc<Sig<'a>>>,
    /// Per structure, a `FunLike`, `EquivLike` or `DFunLike` instance it heads.
    pub funlike: HashMap<&'a str, Arc<Sig<'a>>>,
    /// Per structure, the function a `CoeSort` instance coerces its terms with.
    pub coe_sort: HashMap<&'a str, &'a str>,
    /// The structures with a `CoeSort` instance whose function is not read.
    pub coe_sort_unread: HashSet<&'a str>,
    /// The structures with a `CoeOut` instance, through which a coercion to a type may go.
    pub coe_out: HashSet<&'a str>,
    /// Per structure that `to_additive` or `to_dual` translates and that has no coercion
    /// facts of its own, its source.
    pub translated: HashMap<&'a str, &'a str>,
}

/// Values read once per key and shared; `None` when there is nothing to read.
type Cache<K, V> = Mutex<HashMap<K, Option<Arc<V>>>>;

/// Shared state for reading and elaborating the terms of a project.
pub struct Naming<'n, 'a> {
    pub project: &'n Project<'a>,
    pub templates: Cache<(u32, u32, u32), Template<'a>>,
    sigs: Cache<(u32, u32), Sig<'a>>,
    ancestors: Mutex<HashMap<&'a str, Arc<Vec<&'a str>>>>,
    props: Mutex<HashMap<&'a str, bool>>,
    families: Mutex<HashMap<&'a str, bool>>,
    pub facts: OnceLock<Facts<'a>>,
}

/// An elaborated term.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Term<'a> {
    Const(&'a str),
    Local(u32),
    /// A metavariable, by index.
    Meta(u32),
    /// A constant applied to arguments for its parameters, in order.
    App(&'a str, Vec<Term<'a>>),
    /// Anything else applied to explicit arguments.
    AppLocal(Box<Term<'a>>, Vec<Term<'a>>),
    Pi(u32, Box<Term<'a>>, Box<Term<'a>>),
    Lam(u32, Box<Term<'a>>),
    Sort(u8),
    Lit,
    Unknown,
}

/// A term as the name generator sees it: variables, literals and whatever is not named
/// are all the same.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Shape<'a> {
    Hidden,
    Const(&'a str),
    App(Box<Shape<'a>>, Box<Shape<'a>>),
    Pi(Box<Shape<'a>>, Box<Shape<'a>>),
    Sort(u8),
}

/// An argument of an application being elaborated.
pub enum Input<'s, 'a> {
    Syntax(&'s SynArg<'a>),
    /// An elaborated value with its type, and the parameter it is for if named.
    Value(Option<&'s str>, Term<'a>, Option<Term<'a>>),
}

impl Input<'_, '_> {
    fn name(&self) -> Option<&str> {
        match self {
            Input::Syntax(arg) => arg.name.as_deref(),
            Input::Value(name, _, _) => *name,
        }
    }

    fn is_numeral(&self) -> bool {
        matches!(
            self,
            Input::Syntax(SynArg {
                value: Syn::Num,
                ..
            })
        )
    }
}

/// Where the locals of a [`Syn`] being elaborated come from: the elaborator's own, or a
/// signature's, which stand for the arguments of one application.
pub struct Frame<'f, 'a> {
    sig: Option<&'f Sig<'a>>,
    subst: Vec<Option<Term<'a>>>,
}

impl<'a> Frame<'_, 'a> {
    /// The frame of the elaborator's own locals.
    pub fn main() -> Self {
        Frame {
            sig: None,
            subst: Vec::new(),
        }
    }
}

/// The constant at the head of a written type.
pub fn syn_head<'a>(syn: &Syn<'a>) -> Option<&'a str> {
    match syn {
        Syn::Const(name) => Some(name),
        Syn::App(head, args) => match (&**head, args.as_slice()) {
            (Syn::Const(name), [first, ..]) if TYPE_WRAPPERS.contains(name) => {
                syn_head(&first.value)
            }
            (head, _) => syn_head(head),
        },
        Syn::Explicit(inner) => syn_head(inner),
        _ => None,
    }
}

/// The type after all arrows and binders of a written type.
pub fn codomain<'s, 'a>(syn: &'s Syn<'a>) -> &'s Syn<'a> {
    match syn {
        Syn::Arrow(_, body) | Syn::Pi(_, body) => codomain(body),
        other => other,
    }
}

impl<'a> Term<'a> {
    /// The term with a local replaced.
    pub fn replace(&self, local: u32, by: &Term<'a>) -> Term<'a> {
        let go = |term: &Term<'a>| term.replace(local, by);
        match self {
            Term::Local(index) if *index == local => by.clone(),
            Term::App(name, args) => Term::App(name, args.iter().map(go).collect()),
            Term::AppLocal(head, args) => {
                Term::AppLocal(Box::new(go(head)), args.iter().map(go).collect())
            }
            Term::Pi(bound, domain, body) => {
                Term::Pi(*bound, Box::new(go(domain)), Box::new(go(body)))
            }
            Term::Lam(bound, body) => Term::Lam(*bound, Box::new(go(body))),
            other => other.clone(),
        }
    }

    /// Whether the term mentions a local.
    pub fn mentions(&self, local: u32) -> bool {
        match self {
            Term::Local(index) => *index == local,
            Term::App(_, args) => args.iter().any(|arg| arg.mentions(local)),
            Term::AppLocal(head, args) => {
                head.mentions(local) || args.iter().any(|arg| arg.mentions(local))
            }
            Term::Pi(_, domain, body) => domain.mentions(local) || body.mentions(local),
            Term::Lam(_, body) => body.mentions(local),
            _ => false,
        }
    }

    /// The locals the term mentions.
    pub fn locals(&self, out: &mut Vec<u32>) {
        match self {
            Term::Local(index) => out.push(*index),
            Term::App(_, args) => args.iter().for_each(|arg| arg.locals(out)),
            Term::AppLocal(head, args) => {
                head.locals(out);
                args.iter().for_each(|arg| arg.locals(out));
            }
            Term::Pi(_, domain, body) => {
                domain.locals(out);
                body.locals(out);
            }
            Term::Lam(_, body) => body.locals(out),
            _ => {}
        }
    }

    /// The constant that heads the term.
    pub fn head(&self) -> Option<&'a str> {
        match self {
            Term::Const(name) | Term::App(name, _) => Some(name),
            _ => None,
        }
    }
}

impl<'n, 'a> Naming<'n, 'a> {
    pub fn new(project: &'n Project<'a>) -> Self {
        Naming {
            project,
            templates: Mutex::new(HashMap::new()),
            sigs: Mutex::new(HashMap::new()),
            ancestors: Mutex::new(HashMap::new()),
            props: Mutex::new(HashMap::new()),
            families: Mutex::new(HashMap::new()),
            facts: OnceLock::new(),
        }
    }

    /// Resolves an identifier where `site` is: the constant and the fields after it.
    pub fn resolve<'i>(
        &self,
        site: &Site<'_, 'a>,
        identifier: &'i str,
    ) -> Option<(&'a str, &'i str)> {
        let resolved = site.resolve(identifier)?;
        Some((resolved.name, resolved.fields))
    }

    /// A constant by its full name.
    pub fn constant(&self, name: &str) -> Option<&'a str> {
        self.project.table.get(name).map(|(name, _)| name)
    }

    /// What instances say about coercions; empty until they have been read.
    pub fn facts(&self) -> &Facts<'a> {
        static EMPTY: OnceLock<Facts<'static>> = OnceLock::new();
        match self.facts.get() {
            Some(facts) => facts,
            None => EMPTY.get_or_init(Facts::default),
        }
    }

    /// The signature of a constant.
    pub fn sig(&self, name: &str) -> Option<Arc<Sig<'a>>> {
        let (file, number) = self.project.table.get(name)?.1.source?;
        self.sig_of(file, number)
    }

    /// The signature of the declaration `number` of file `file`.
    pub fn sig_of(&self, file: u32, number: u32) -> Option<Arc<Sig<'a>>> {
        if let Some(known) = self.sigs.lock().ok()?.get(&(file, number)) {
            return known.clone();
        }
        let sig = self.read_sig(file, number).map(Arc::new);
        self.sigs.lock().ok()?.insert((file, number), sig.clone());
        sig
    }

    /// The structures a structure extends, directly or not, nearest first.
    pub fn ancestors(&self, name: &'a str) -> Arc<Vec<&'a str>> {
        if let Some(known) = self
            .ancestors
            .lock()
            .ok()
            .and_then(|map| map.get(name).cloned())
        {
            return known;
        }
        let mut found: Vec<&'a str> = Vec::new();
        let mut queue = vec![name];
        let mut index = 0;
        while index < queue.len() && queue.len() < 256 {
            for parent in self.project.parents(queue[index]) {
                if !queue.contains(&parent) {
                    queue.push(parent);
                    found.push(parent);
                }
            }
            index += 1;
        }
        let found = Arc::new(found);
        if let Ok(mut map) = self.ancestors.lock() {
            map.insert(name, found.clone());
        }
        found
    }

    /// The declaration that field notation `.field` names on a term whose type `owner`
    /// heads: `owner.field` or the same in a structure it extends.
    pub fn find_field(&self, owner: &'a str, field: &str) -> Option<&'a str> {
        let candidate = format!("{owner}.{field}");
        if let Some(name) = self.constant(&candidate) {
            return Some(name);
        }
        let ancestors = self.ancestors(owner);
        ancestors
            .iter()
            .find_map(|parent| self.constant(&format!("{parent}.{field}")))
    }

    /// Whether a constant's type ends in `Prop`, so that its applications are propositions.
    pub fn prop_valued(&self, name: &'a str) -> bool {
        if let Some(known) = self
            .props
            .lock()
            .ok()
            .and_then(|map| map.get(name).copied())
        {
            return known;
        }
        let value = self
            .sig(name)
            .is_some_and(|sig| matches!(sig.result.as_ref().map(codomain), Some(Syn::Sort(0))));
        if let Ok(mut map) = self.props.lock() {
            map.insert(name, value);
        }
        value
    }

    /// Whether arguments of this type are types or type families, as Lean's `isTypeFormer`
    /// decides after unfolding definitions: `Type`, `α → Prop`, `Set α`.
    pub fn is_type_former(&self, syn: &Syn<'a>) -> bool {
        match syn {
            Syn::Sort(_) => true,
            Syn::Arrow(_, body) | Syn::Pi(_, body) => self.is_type_former(body),
            Syn::App(head, args) => match (&**head, args.as_slice()) {
                (Syn::Const(name), [first, ..]) if TYPE_WRAPPERS.contains(name) => {
                    self.is_type_former(&first.value)
                }
                (head, _) => syn_head(head).is_some_and(|name| self.is_type_family(name)),
            },
            Syn::Const(name) => self.is_type_family(name),
            _ => false,
        }
    }

    /// Whether a constant is a definition whose value is a type family, as `Set` is.
    fn is_type_family(&self, name: &'a str) -> bool {
        if let Some(known) = self
            .families
            .lock()
            .ok()
            .and_then(|map| map.get(name).copied())
        {
            return known;
        }
        // A definition that unfolds to itself is not a type family.
        if let Ok(mut map) = self.families.lock() {
            map.insert(name, false);
        }
        let value = self.read_type_family(name).unwrap_or(false);
        if let Ok(mut map) = self.families.lock() {
            map.insert(name, value);
        }
        value
    }

    fn read_type_family(&self, name: &str) -> Option<bool> {
        let project = self.project;
        let (file, number) = project.table.get(name)?.1.source?;
        let index = &project.files[file as usize];
        let decl = &index.file.parsed.decls[number as usize];
        if !matches!(decl.kind, DeclKind::Def | DeclKind::Abbrev) {
            return Some(false);
        }
        let tokens = tokenize_terms(
            slice(index.file.source, decl.body?),
            &mut Vec::new(),
            &project.atoms,
        );
        if tokens.first().is_none_or(|t| t.text != ":=") {
            return Some(false);
        }
        let place = project.place(file, decl.range.start, Some(decl));
        let opened = project.table.open_namespaces(&place.scope.opened);
        let activated = project.activated(&project.notations, &place.scope.opened);
        let site = project.site(&place, &opened, &activated, None);
        let no_holes: [Box<str>; 0] = [];
        let mut reader = Reader::new(self, &site, &tokens, &no_holes, 0);
        reader.pos = 1;
        let value = reader.term(tokens.len(), 0);
        Some(self.is_type_former(&value))
    }

    /// Whether a constant is a theorem, whose applications are proofs.
    pub fn is_theorem(&self, name: &str) -> bool {
        let Some((file, number)) = self.project.table.get(name).and_then(|(_, e)| e.source) else {
            return false;
        };
        let decl = &self.project.files[file as usize].file.parsed.decls[number as usize];
        matches!(decl.kind, DeclKind::Theorem | DeclKind::Lemma)
    }

    /// Reads the signature of a declaration.
    fn read_sig(&self, file: u32, number: u32) -> Option<Sig<'a>> {
        let project = self.project;
        let index = &project.files[file as usize];
        let parsed = index.file.parsed;
        let source = index.file.source;
        let decl = parsed.decls.get(number as usize)?;
        let owned = matches!(
            decl.kind,
            DeclKind::Field | DeclKind::Constructor | DeclKind::ParentProjection
        );
        let owner = decl
            .parent
            .filter(|_| owned)
            .and_then(|parent| Some((parent, parsed.decls.get(parent as usize)?)));
        if owned && owner.is_none() {
            return None;
        }
        let head = owner.map_or(decl, |(_, owner)| owner);
        let place = project.place(file, head.range.start, Some(head));
        let opened = project.table.open_namespaces(&place.scope.opened);
        let activated = project.activated(&project.notations, &place.scope.opened);
        let site = project.site(&place, &opened, &activated, None);
        let mut buffer = Vec::new();
        let atoms = &project.atoms;
        let head_tokens = tokenize_terms(slice(source, head.signature), &mut buffer, atoms);
        // A definition includes the variables its value uses as well; a theorem does not.
        let body_tokens = match (head.kind, head.body) {
            (DeclKind::Theorem | DeclKind::Lemma, _) | (_, None) => Vec::new(),
            (_, Some(body)) => tokenize_terms(slice(source, body), &mut buffer, atoms),
        };
        let mut own_tokens = match owner {
            Some(_) => tokenize_terms(slice(source, decl.signature), &mut buffer, atoms),
            None => Vec::new(),
        };
        // The default value of a field is not part of its type.
        if decl.kind == DeclKind::Field {
            let mut depth = 0usize;
            let default = own_tokens.iter().position(|t| {
                match (t.is_identifier, &*t.text) {
                    (false, "(" | "[" | "{" | "⟨" | "⦃") => depth += 1,
                    (false, ")" | "]" | "}" | "⟩" | "⦄") => depth = depth.saturating_sub(1),
                    _ => {}
                }
                depth == 0 && !t.is_identifier && t.text == ":="
            });
            own_tokens.truncate(default.unwrap_or(own_tokens.len()));
        }
        let scope = place.scope;
        // A binder of the declaration hides the section variable of the same name.
        let head_name = head.name.as_deref().unwrap_or("");
        let own = own_binder_names(&head_tokens, header_start(&head_tokens, head_name));
        // A name that the value or the fields bind, as `s` in `∀ s : Set α, p s`, is not
        // the section variable of that name there; where it is used besides is not known.
        let bound = bound_names(&body_tokens);
        let first = |t: &Token<'_>| t.text.split('.').next().unwrap_or("").to_string();
        let shadowed = |t: &Token<'_>| t.is_identifier && bound.contains(first(t).as_str());
        let mentioned: Vec<Token<'_>> = head_tokens
            .iter()
            .chain(body_tokens.iter().filter(|t| !shadowed(t)))
            .filter(|t| !t.is_identifier || !own.contains(first(t).as_str()))
            .cloned()
            .collect();
        let included = included_variables(scope, &mentioned);
        let is_theorem = matches!(head.kind, DeclKind::Theorem | DeclKind::Lemma);
        let doubtful = !is_theorem && may_include_more(scope, &included);
        let variable_tokens: Vec<Vec<Token<'_>>> = included
            .iter()
            .map(|(index, _)| {
                let mut tokens = Vec::new();
                flatten(&scope.variables[*index].type_items, &mut tokens);
                tokens
            })
            .collect();
        let no_holes: [Box<str>; 0] = [];
        let mut reader = Reader::new(self, &site, &head_tokens, &no_holes, 0);
        let mut params = Vec::new();
        let demote = |binder: Binder| match (owned, binder) {
            (true, Binder::Instance) => Binder::Instance,
            (true, _) => Binder::Implicit,
            (false, binder) => binder,
        };
        for ((variable, names), tokens) in included.iter().zip(&variable_tokens) {
            let variable = &scope.variables[*variable];
            let binder = Binder::of_bracket(variable.opening).unwrap_or(Binder::Explicit);
            let ty = match tokens.is_empty() {
                true => None,
                false => {
                    reader.set_tokens(tokens);
                    Some(reader.span(tokens.len()))
                }
            };
            if names.is_empty() {
                params.push(reader.bind("", demote(binder), ty.clone()));
            }
            for name in names {
                params.push(reader.bind(name, demote(binder), ty.clone()));
            }
        }
        reader.set_tokens(&head_tokens);
        reader.pos = header_start(&head_tokens, head_name);
        reader.uncertain = false;
        let (head_params, head_type) = reader.header(head_tokens.len());
        let uncertain = reader.uncertain || reader.pos < head_tokens.len();
        for local in head_params {
            let binder = reader.arena[local as usize].binder;
            reader.arena[local as usize].binder = demote(binder);
            params.push(local);
        }
        let result = match owner {
            None => match decl.kind {
                DeclKind::Structure
                | DeclKind::Class
                | DeclKind::Inductive
                | DeclKind::ClassInductive
                | DeclKind::Coinductive => Some(head_type.unwrap_or(Syn::Sort(1))),
                _ => head_type,
            },
            Some((_, owner)) => {
                let owner_name = owner.name.as_deref()?;
                let owner_const = self.constant(owner_name)?;
                let is_class = matches!(owner.kind, DeclKind::Class | DeclKind::ClassInductive);
                // Section variables come first, as in the structure's own signature.
                let structure_params: Vec<SynArg<'a>> = params
                    .iter()
                    .map(|local| SynArg {
                        name: None,
                        value: Syn::Local(*local),
                    })
                    .collect();
                let self_type =
                    Syn::Explicit(Box::new(Syn::Const(owner_const))).apply(structure_params);
                reader.set_tokens(&own_tokens);
                match decl.kind {
                    DeclKind::Constructor => {
                        reader.pos =
                            usize::from(own_tokens.first().is_some_and(|t| t.is_identifier));
                        let (own, ty) = reader.header(own_tokens.len());
                        params.extend(own);
                        Some(ty.unwrap_or(self_type))
                    }
                    DeclKind::ParentProjection => {
                        let binder = if is_class {
                            Binder::Instance
                        } else {
                            Binder::Explicit
                        };
                        params.push(reader.bind("self", binder, Some(self_type)));
                        let colon = own_tokens
                            .iter()
                            .position(|t| !t.is_identifier && t.text == ":");
                        reader.pos = colon.map_or(0, |colon| colon + 1);
                        Some(reader.term(own_tokens.len(), 0))
                    }
                    _ => {
                        let binder = if is_class {
                            Binder::Instance
                        } else {
                            Binder::Explicit
                        };
                        params.push(reader.bind("self", binder, Some(self_type)));
                        let starts_binder = own_tokens
                            .first()
                            .is_some_and(|t| !t.is_identifier && t.text == "(");
                        if starts_binder {
                            reader.pos = 0;
                            let locals = reader.binder_group();
                            let local = locals.first().copied()?;
                            reader.arena[local as usize].ty.clone()
                        } else {
                            reader.pos = own_tokens.iter().take_while(|t| t.is_identifier).count();
                            let (own, ty) = reader.header(own_tokens.len());
                            params.extend(own);
                            ty
                        }
                    }
                }
            }
        };
        // The value of a definition, read with its parameters in scope.
        let value = match (owner, decl.kind) {
            (None, DeclKind::Def | DeclKind::Abbrev)
                if body_tokens.len() <= UNFOLD_TOKENS
                    && body_tokens.first().is_some_and(|t| t.text == ":=") =>
            {
                reader.set_tokens(&body_tokens);
                reader.pos = 1;
                reader.uncertain = false;
                Some(reader.span(body_tokens.len()))
            }
            _ => None,
        };
        let value_uncertain = value.is_some() && reader.uncertain;
        let subobject = match (decl.kind, decl.parent) {
            (DeclKind::ParentProjection, Some(parent)) => {
                let first = parsed.decls[parent as usize + 1..]
                    .iter()
                    .take_while(|d| d.parent == Some(parent) || d.parent.is_none_or(|p| p > parent))
                    .position(|d| d.kind == DeclKind::ParentProjection && d.parent == Some(parent));
                let this = number - parent - 1;
                Some(first.is_some_and(|first| first as u32 == this))
            }
            _ => None,
        };
        // A parameter written without a type is a type when another parameter has it as its
        // type, as `α` in `{α} (a : α)`: Lean infers `Sort u` for it.
        let as_types: HashSet<u32> = params
            .iter()
            .filter_map(|local| match reader.arena[*local as usize].ty.as_ref() {
                Some(Syn::Local(other)) => Some(*other),
                Some(Syn::App(head, _)) => match &**head {
                    Syn::Local(other) => Some(*other),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let type_former = params
            .iter()
            .map(|local| match reader.arena[*local as usize].ty.as_ref() {
                Some(ty) => self.is_type_former(ty),
                None => as_types.contains(local),
            })
            .collect();
        Some(Sig {
            arena: reader.arena,
            params,
            type_former,
            result,
            doubtful,
            subobject,
            value,
            value_uncertain,
            uncertain,
        })
    }
}

/// Where a signature's binders start: after the declaration's name and its universe
/// parameters `.{u, v}`, or after the keyword and a `(priority := n)` of an anonymous
/// instance.
pub fn header_start(tokens: &[Token<'_>], name: &str) -> usize {
    let is_name = |token: &Token<'_>| {
        token.is_identifier && !name.is_empty() && {
            let rest = name.strip_suffix(&*token.text);
            rest.is_some_and(|rest| rest.is_empty() || rest.ends_with('.'))
        }
    };
    if let Some(index) = tokens.iter().position(is_name) {
        let after = index + 1;
        if tokens
            .get(after)
            .is_some_and(|t| !t.is_identifier && t.text == ".{")
            && let Some(close) = tokens[after..]
                .iter()
                .position(|t| !t.is_identifier && t.text == "}")
        {
            return after + close + 1;
        }
        return after;
    }
    let mut index = usize::from(tokens.first().is_some_and(|t| t.is_identifier));
    // `(priority := n)` and `(name := n)` are options, not binders.
    while tokens
        .get(index)
        .is_some_and(|t| !t.is_identifier && t.text == "(")
        && tokens.get(index + 2).is_some_and(|t| t.text == ":=")
    {
        let mut depth = 0;
        while index < tokens.len() {
            match &*tokens[index].text {
                "(" => depth += 1,
                ")" => depth -= 1,
                _ => {}
            }
            index += 1;
            if depth == 0 {
                break;
            }
        }
    }
    index
}

/// The names that binder notation binds in a term, as `∀ x y, p`, `fun ⟨a, b⟩ ↦ e` or
/// `∃ (n : ℕ) (h : 0 < n), p` do, and set-builder notation `{x | p}`.
fn bound_names<'t>(tokens: &'t [Token<'_>]) -> HashSet<&'t str> {
    const HEADS: [&str; 18] = [
        "∀", "forall", "Π", "∃", "∃!", "exists", "fun", "λ", "Σ", "Σ'", "∑", "∏", "⋃", "⋂", "⨆",
        "⨅", "∑'", "∏'",
    ];
    let mut bound = HashSet::new();
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        let set_builder = !token.is_identifier
            && token.text == "{"
            && tokens[index + 1..]
                .iter()
                .take(4)
                .any(|t| !t.is_identifier && matches!(&*t.text, "|" | "//"));
        if !HEADS.contains(&&*token.text) && !set_builder {
            index += 1;
            continue;
        }
        // Names up to the end of the binders, outside the types written after `:`.
        let mut depth = 0usize;
        let mut typed_at: Option<usize> = None;
        index += 1;
        while index < tokens.len() {
            let token = &tokens[index];
            match (token.is_identifier, &*token.text) {
                (false, "(" | "[" | "{" | "⟨" | "⦃") => depth += 1,
                (false, ")" | "]" | "}" | "⟩" | "⦄") => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    if typed_at.is_some_and(|at| at > depth) {
                        typed_at = None;
                    }
                }
                (false, "," | "=>" | "↦" | "|" | "//") if depth == 0 => break,
                (false, ":") => typed_at = Some(typed_at.map_or(depth, |at| at.min(depth))),
                // A binder predicate, as `∈ s` in `∀ x ∈ s, p`, names no binder.
                (false, text) if depth == 0 && text != "_" => typed_at = Some(0),
                (true, name) if typed_at.is_none() && !token.after_dot => {
                    bound.insert(name);
                }
                _ => {}
            }
            index += 1;
        }
    }
    bound
}

/// The names that the bracketed binders of a signature bind, from `start` up to the type.
fn own_binder_names<'t>(tokens: &'t [Token<'_>], start: usize) -> HashSet<&'t str> {
    let mut names = HashSet::new();
    let mut index = start;
    while let Some(open) = tokens.get(index).filter(|t| !t.is_identifier) {
        if Binder::of_bracket(&open.text).is_none() {
            break;
        }
        let mut depth = 0usize;
        let mut before_colon = true;
        while let Some(token) = tokens.get(index) {
            index += 1;
            match (token.is_identifier, &*token.text) {
                (false, "(" | "{" | "[" | "⦃" | "⟨") => depth += 1,
                (false, ")" | "}" | "]" | "⦄" | "⟩") => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break;
                    }
                }
                (false, ":") if depth == 1 => before_colon = false,
                (true, name) if before_colon && depth == 1 && open.text != "[" => {
                    names.insert(name);
                }
                _ => {}
            }
        }
    }
    names
}

/// The section variables that a declaration with these signature tokens includes, each by
/// index with the names of it that are included: the ones it mentions, the ones their
/// types mention, the ones `include` adds, and the instance variables whose variables are
/// all included, unless omitted.
pub fn included_variables<'s>(
    scope: &'s super::scopes::Scope<'_>,
    tokens: &[Token<'_>],
) -> Vec<(usize, Vec<&'s str>)> {
    let variables = &scope.variables;
    if variables.is_empty() {
        return Vec::new();
    }
    let by_name = variables_by_name(scope);
    let mut included: HashSet<&str> = HashSet::new();
    let mut waiting: Vec<&str> = tokens
        .iter()
        .filter(|t| t.is_identifier && !t.after_dot)
        .map(|t| t.text.split('.').next().unwrap_or(""))
        .collect();
    waiting.extend(scope.included.iter().map(String::as_str));
    let omitted: HashSet<&str> = scope.omitted.iter().map(String::as_str).collect();
    while let Some(name) = waiting.pop() {
        let Some(&index) = by_name.get(name) else {
            continue;
        };
        let Some(name) = variables[index].names.iter().find(|n| **n == name) else {
            continue;
        };
        if omitted.contains(name.as_str()) || !included.insert(name) {
            continue;
        }
        let mut names = Vec::new();
        mentioned_names(&variables[index].type_items, &mut names);
        waiting.extend(names);
    }
    let mut found = Vec::new();
    for (index, variable) in variables.iter().enumerate() {
        let names: Vec<&str> = variable
            .names
            .iter()
            .map(String::as_str)
            .filter(|name| included.contains(name) && by_name.get(name) == Some(&index))
            .collect();
        let instance = variable.is_instance && names.is_empty() && {
            let mut mentioned = Vec::new();
            mentioned_names(&variable.type_items, &mut mentioned);
            let mentioned: Vec<&str> = mentioned
                .into_iter()
                .filter(|n| by_name.contains_key(n))
                .collect();
            let key = super::tokens::instance_key(&variable.type_items);
            !omitted.contains(key.as_str())
                && !mentioned.is_empty()
                && mentioned.iter().all(|name| included.contains(name))
        };
        if !names.is_empty() || instance {
            found.push((index, names));
        }
    }
    found
}

/// The section variables by name; a later one hides an earlier one of the same name.
fn variables_by_name<'s>(scope: &'s super::scopes::Scope<'_>) -> HashMap<&'s str, usize> {
    let mut by_name = HashMap::new();
    for (index, variable) in scope.variables.iter().enumerate() {
        for name in &variable.names {
            by_name.insert(name.as_str(), index);
        }
    }
    by_name
}

/// Whether a definition that includes these section variables may include more through
/// the instances its value uses: an instance variable left out mentions both an included
/// variable and one left out that is explicit or a type.
fn may_include_more(scope: &super::scopes::Scope<'_>, included: &[(usize, Vec<&str>)]) -> bool {
    let variables = &scope.variables;
    let by_name = variables_by_name(scope);
    let is_included = |name: &str| included.iter().any(|(_, names)| names.contains(&name));
    let is_type = |index: usize| {
        let variable = &variables[index];
        let mut names = Vec::new();
        mentioned_names(&variable.type_items, &mut names);
        variable.opening == "(" || names.iter().any(|name| matches!(*name, "Type" | "Sort"))
    };
    variables.iter().enumerate().any(|(index, variable)| {
        if !variable.is_instance || included.iter().any(|(other, _)| *other == index) {
            return false;
        }
        let mut names = Vec::new();
        mentioned_names(&variable.type_items, &mut names);
        let mentioned: Vec<&str> = names
            .into_iter()
            .filter(|name| by_name.contains_key(name))
            .collect();
        mentioned.iter().any(|name| is_included(name))
            && mentioned
                .iter()
                .any(|name| !is_included(name) && is_type(by_name[name]))
    })
}

impl<'e, 'n, 'a> Elab<'e, 'n, 'a> {
    pub fn new(naming: &'e Naming<'n, 'a>, locals: Vec<LocalInfo<'a>>) -> Self {
        let types = vec![None; locals.len()];
        Elab {
            naming,
            locals,
            types,
            metas: Vec::new(),
            uncertain: false,
            wild_guess: false,
            requirements: Vec::new(),
            pending: Vec::new(),
            origin: 0,
            scope: Vec::new(),
            settling: 0,
            exposing: 0,
            recording: true,
            depth: 0,
        }
    }

    /// Records a numeral of type `ty` whose type Lean did not know when it elaborated it.
    fn leave_pending(&mut self, ty: Option<Term<'a>>, operand: bool) {
        if self.recording {
            self.pending.push(Pending {
                origin: self.origin,
                scope: self.scope.clone(),
                ty: ty.unwrap_or(Term::Unknown),
                operand,
                settled: self.settling > 0,
                exposed: self.exposing > 0,
            });
        }
    }

    /// A new local of a known type.
    pub fn fresh(&mut self, ty: Option<Term<'a>>) -> u32 {
        let index = self.locals.len() as u32;
        self.locals.push(LocalInfo {
            name: "".into(),
            binder: Binder::Explicit,
            ty: None,
        });
        self.types.push(Some(ty));
        index
    }

    fn new_meta(&mut self) -> u32 {
        self.metas.push(None);
        self.metas.len() as u32 - 1
    }

    /// The type of one of the elaborator's locals.
    pub fn local_type(&mut self, local: u32) -> Option<Term<'a>> {
        let index = local as usize;
        if let Some(Some(known)) = self.types.get(index) {
            return known.clone();
        }
        if index >= self.types.len() {
            return None;
        }
        self.types[index] = Some(None);
        let syn = self.locals[index].ty.clone()?;
        let recording = std::mem::replace(&mut self.recording, false);
        let ty = self.elab_type(&syn, &mut Frame::main());
        self.recording = recording;
        self.types[index] = Some(Some(ty.clone()));
        Some(ty)
    }

    /// Elaborates a term written where a type stands, coercing it to a type as Lean does.
    fn elab_type(&mut self, syn: &Syn<'a>, frame: &mut Frame<'_, 'a>) -> Term<'a> {
        let (value, ty) = self.elab(syn, frame, None);
        match ty.map(|ty| self.zonk(&ty)) {
            Some(found) if !self.is_type(&found) => self.coerce_to_sort(value, Some(found)).0,
            _ => value,
        }
    }

    /// Elaborates the type of one of the elaborator's locals now, recording what it asks
    /// for, and returns it.
    pub fn elab_local_type(&mut self, local: u32) -> Option<Term<'a>> {
        let syn = self.locals.get(local as usize)?.ty.clone()?;
        let ty = self.elab_type(&syn, &mut Frame::main());
        self.types[local as usize] = Some(Some(ty.clone()));
        Some(ty)
    }

    /// The term with assigned metavariables replaced.
    pub fn zonk(&self, term: &Term<'a>) -> Term<'a> {
        self.zonk_within(term, 0)
    }

    fn zonk_within(&self, term: &Term<'a>, depth: u32) -> Term<'a> {
        if depth > 64 {
            return Term::Unknown;
        }
        let go = |term: &Term<'a>| self.zonk_within(term, depth + 1);
        match term {
            Term::Meta(index) => match &self.metas[*index as usize] {
                Some(value) => go(value),
                None => term.clone(),
            },
            Term::App(name, args) => Term::App(name, args.iter().map(go).collect()),
            Term::AppLocal(head, args) => {
                Term::AppLocal(Box::new(go(head)), args.iter().map(go).collect())
            }
            Term::Pi(local, domain, body) => {
                Term::Pi(*local, Box::new(go(domain)), Box::new(go(body)))
            }
            Term::Lam(local, body) => Term::Lam(*local, Box::new(go(body))),
            other => other.clone(),
        }
    }

    /// Follows assigned metavariables at the top of a term.
    fn shallow(&self, term: &Term<'a>) -> Term<'a> {
        let mut term = term.clone();
        for _ in 0..64 {
            match &term {
                Term::Meta(index) => match &self.metas[*index as usize] {
                    Some(value) => term = value.clone(),
                    None => return term,
                },
                _ => return term,
            }
        }
        Term::Unknown
    }

    fn occurs(&self, meta: u32, term: &Term<'a>) -> bool {
        match self.zonk(term) {
            Term::Meta(index) => index == meta,
            other => {
                let mut found = false;
                visit_metas(&other, &mut |index| found |= index == meta);
                found
            }
        }
    }

    /// Unifies two terms, assigning metavariables; `false` if they surely differ.
    pub fn unify(&mut self, a: &Term<'a>, b: &Term<'a>) -> bool {
        let a = self.shallow(a);
        let b = self.shallow(b);
        match (&a, &b) {
            (Term::Unknown, _) | (_, Term::Unknown) => true,
            (Term::Meta(x), Term::Meta(y)) if x == y => true,
            (Term::Meta(meta), other) | (other, Term::Meta(meta)) => {
                if !self.occurs(*meta, other) {
                    self.metas[*meta as usize] = Some(other.clone());
                }
                true
            }
            (Term::Const(x), Term::Const(y)) => x == y,
            (Term::Const(x), Term::App(y, _)) | (Term::App(y, _), Term::Const(x)) => x == y,
            (Term::App(x, xs), Term::App(y, ys)) => {
                if x != y {
                    return false;
                }
                let mut same = true;
                for (p, q) in xs.iter().zip(ys) {
                    same &= self.unify(p, q);
                }
                same
            }
            (Term::AppLocal(f, xs), Term::AppLocal(g, ys)) => {
                let mut same = self.unify(f, g) && xs.len() == ys.len();
                for (p, q) in xs.iter().zip(ys) {
                    same &= self.unify(p, q);
                }
                same
            }
            (Term::Local(x), Term::Local(y)) => x == y,
            (Term::Sort(_), Term::Sort(_)) | (Term::Lit, Term::Lit) => true,
            (Term::Pi(x, d1, b1), Term::Pi(y, d2, b2)) => {
                let b2 = b2.replace(*y, &Term::Local(*x));
                self.unify(d1, d2) & self.unify(b1, &b2)
            }
            (Term::Lam(x, b1), Term::Lam(y, b2)) => {
                let b2 = b2.replace(*y, &Term::Local(*x));
                self.unify(b1, &b2)
            }
            _ => false,
        }
    }

    /// Elaborates a term, with the type expected of it if known. Returns the term and its
    /// type if known.
    pub fn elab(
        &mut self,
        syn: &Syn<'a>,
        frame: &mut Frame<'_, 'a>,
        expected: Option<&Term<'a>>,
    ) -> (Term<'a>, Option<Term<'a>>) {
        if self.depth >= MAX_DEPTH {
            self.uncertain = true;
            return (Term::Unknown, None);
        }
        self.depth += 1;
        let result = self.elab_inner(syn, frame, expected);
        self.depth -= 1;
        result
    }

    fn elab_inner(
        &mut self,
        syn: &Syn<'a>,
        frame: &mut Frame<'_, 'a>,
        expected: Option<&Term<'a>>,
    ) -> (Term<'a>, Option<Term<'a>>) {
        match syn {
            Syn::Const(_) | Syn::Explicit(_) | Syn::Field(..) => {
                self.elab_app(syn, &[], frame, expected, false)
            }
            Syn::App(head, args) => self.elab_app(head, args, frame, expected, false),
            Syn::Local(index) => self.local(*index, frame),
            Syn::Hole(_) | Syn::Unknown => {
                self.uncertain = true;
                (Term::Unknown, None)
            }
            Syn::Pi(local, body) => self.binder(*local, body, frame, true, expected),
            Syn::Lam(local, body) => self.binder(*local, body, frame, false, expected),
            Syn::Arrow(domain, body) => {
                let domain = self.elab_type(domain, frame);
                let body = self.elab_type(body, frame);
                let local = self.fresh(Some(domain.clone()));
                let pi = Term::Pi(local, Box::new(domain), Box::new(body));
                (pi, Some(Term::Sort(1)))
            }
            Syn::Sort(level) => (Term::Sort(*level), Some(Term::Sort(1))),
            Syn::Num => {
                let known = expected.is_some_and(|e| is_known(&self.zonk(e)));
                let (value, ty) = self.numeral(expected);
                if !known {
                    self.leave_pending(ty.clone(), false);
                }
                (value, ty)
            }
            Syn::Lit => (Term::Lit, None),
            Syn::Coe(inner) => {
                let (value, ty) = self.elab(inner, frame, None);
                match expected {
                    Some(expected) => self.coerce(value, ty, Some(expected), true),
                    None => {
                        self.uncertain = true;
                        (value, None)
                    }
                }
            }
            Syn::CoeSort(inner) => {
                let (value, ty) = self.elab(inner, frame, None);
                self.coerce_to_sort(value, ty)
            }
            Syn::CoeFun(inner) => {
                let (value, ty) = self.elab(inner, frame, None);
                self.coerce_to_function(value, ty)
            }
            Syn::Ascribe(inner, ty) => {
                let ty = self.elab(ty, frame, None).0;
                let (value, found) = self.elab(inner, frame, Some(&ty));
                let (value, found) = self.coerce(value, found, Some(&ty), false);
                if let Some(found) = found
                    && !self.unify(&ty, &found)
                {
                    self.uncertain = true;
                }
                (value, Some(ty))
            }
            Syn::Placeholder => (Term::Meta(self.new_meta()), None),
        }
    }

    /// A local of the frame.
    fn local(&mut self, index: u32, frame: &mut Frame<'_, 'a>) -> (Term<'a>, Option<Term<'a>>) {
        let Some(sig) = frame.sig else {
            return (Term::Local(index), self.local_type(index));
        };
        let syn = sig
            .arena
            .get(index as usize)
            .and_then(|local| local.ty.clone());
        if let Some(Some(value)) = frame.subst.get(index as usize) {
            let value = value.clone();
            let ty = syn.map(|syn| self.elab_type(&syn, frame));
            return (value, ty);
        }
        let ty = syn.map(|syn| self.elab_type(&syn, frame));
        let local = self.fresh(ty.clone());
        if let Some(slot) = frame.subst.get_mut(index as usize) {
            *slot = Some(Term::Local(local));
        }
        (Term::Local(local), ty)
    }

    /// `Π` or `fun` over one local of the frame.
    fn binder(
        &mut self,
        local: u32,
        body: &Syn<'a>,
        frame: &mut Frame<'_, 'a>,
        is_pi: bool,
        expected: Option<&Term<'a>>,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let syn = match frame.sig {
            Some(sig) => sig.arena.get(local as usize).and_then(|l| l.ty.clone()),
            None => self.locals.get(local as usize).and_then(|l| l.ty.clone()),
        };
        let expected_domain = match expected.map(|e| self.shallow(e)) {
            Some(Term::Pi(_, domain, _)) if !is_pi => Some(*domain),
            // The binder's type comes from a type this reading could not follow, and the
            // body may need coercions that depend on it.
            Some(Term::Unknown) if !is_pi && syn.is_none() => {
                self.uncertain = true;
                None
            }
            _ => None,
        };
        let domain = match syn {
            Some(syn) => Some(self.elab_type(&syn, frame)),
            None => expected_domain,
        };
        let bound = match frame.sig {
            None => {
                if let Some(slot) = self.types.get_mut(local as usize) {
                    *slot = Some(domain.clone());
                }
                local
            }
            Some(_) => {
                let fresh = self.fresh(domain.clone());
                if let Some(slot) = frame.subst.get_mut(local as usize) {
                    *slot = Some(Term::Local(fresh));
                }
                fresh
            }
        };
        let own = frame.sig.is_none();
        if own {
            self.scope.push(bound);
        }
        // The body of a `Π` is a type, coerced to one as Lean does.
        let (body, body_type) = match is_pi {
            true => (self.elab_type(body, frame), None),
            false => self.elab(body, frame, None),
        };
        if own {
            self.scope.pop();
        }
        let domain = Box::new(domain.unwrap_or(Term::Unknown));
        match is_pi {
            true => (Term::Pi(bound, domain, Box::new(body)), Some(Term::Sort(1))),
            false => {
                let ty = Term::Pi(bound, domain, Box::new(body_type.unwrap_or(Term::Unknown)));
                (Term::Lam(bound, Box::new(body)), Some(ty))
            }
        }
    }

    /// A numeral of the expected type, or of `ℕ` when that could not be read. A type that
    /// is still a metavariable stays one: `elabType` applies no default instance, so the
    /// `OfNat` instance is left unsolved.
    fn numeral(&mut self, expected: Option<&Term<'a>>) -> (Term<'a>, Option<Term<'a>>) {
        let expected = expected.map(|e| self.zonk(e));
        if let (Some(Term::Meta(meta)), Some(of_nat)) =
            (&expected, self.naming.constant("OfNat.ofNat"))
        {
            let ty = Term::Meta(*meta);
            let term = Term::App(of_nat, vec![ty.clone(), Term::Lit, Term::Unknown]);
            return (term, Some(ty));
        }
        // A type that could not be read is not the default `ℕ`.
        if matches!(expected, None | Some(Term::Unknown)) {
            self.uncertain = true;
        }
        let known = expected.filter(|t| !matches!(t, Term::Meta(_) | Term::Unknown));
        let nat = self.naming.constant("Nat");
        let ty = known.or_else(|| nat.map(Term::Const));
        // A numeral of a type other than `ℕ` asks for an `OfNat` instance.
        if self.recording
            && let (Some(ty), Some(class)) = (&ty, self.naming.constant("OfNat"))
            && ty.head() != nat
        {
            self.requirements
                .push((self.origin, Term::App(class, vec![ty.clone(), Term::Lit])));
        }
        match (self.naming.constant("OfNat.ofNat"), ty) {
            (Some(of_nat), Some(ty)) => {
                let term = Term::App(of_nat, vec![ty.clone(), Term::Lit, Term::Unknown]);
                (term, Some(ty))
            }
            _ => {
                self.uncertain = true;
                (Term::Lit, None)
            }
        }
    }

    /// Elaborates an application.
    fn elab_app(
        &mut self,
        head: &Syn<'a>,
        args: &[SynArg<'a>],
        frame: &mut Frame<'_, 'a>,
        expected: Option<&Term<'a>>,
        explicit: bool,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let inputs = || args.iter().map(Input::Syntax).collect::<Vec<_>>();
        match head {
            Syn::Explicit(inner) => self.elab_app(inner, args, frame, expected, true),
            Syn::Const(name) => match self.naming.sig(name) {
                Some(sig) => self.apply_sig(name, &sig, None, inputs(), frame, expected, explicit),
                None => {
                    self.uncertain = true;
                    let values: Vec<Term<'a>> = args
                        .iter()
                        .map(|arg| self.elab(&arg.value, frame, None).0)
                        .collect();
                    match values.is_empty() {
                        true => (Term::Const(name), None),
                        false => (Term::AppLocal(Box::new(Term::Const(name)), values), None),
                    }
                }
            },
            Syn::Field(inner, field) => {
                let (value, ty) = self.elab(inner, frame, None);
                let owner = ty.as_ref().and_then(|ty| self.zonk(ty).head());
                let found = owner.and_then(|owner| self.naming.find_field(owner, field));
                let sig = found.and_then(|found| Some((found, self.naming.sig(found)?)));
                match sig {
                    Some((found, sig)) => self.apply_sig(
                        found,
                        &sig,
                        Some((value, ty)),
                        inputs(),
                        frame,
                        expected,
                        false,
                    ),
                    None => {
                        self.guess_wildly();
                        (Term::Unknown, None)
                    }
                }
            }
            _ => {
                let (value, ty) = self.elab(head, frame, None);
                self.apply_more(value, ty, inputs(), frame, expected, false)
            }
        }
    }

    /// The type of parameter `k` of a signature, under the frame of one application.
    fn param_type(
        &mut self,
        sig: &Sig<'a>,
        k: usize,
        frame: &mut Frame<'_, 'a>,
    ) -> Option<Term<'a>> {
        let syn = sig.arena[sig.params[k] as usize].ty.clone()?;
        let mut ty = self.quiet(|elab| elab.elab_type(&syn, frame));
        // `outParam α` and the other wrappers are `α` to elaboration.
        while let Term::App(name, args) = &ty
            && TYPE_WRAPPERS.contains(name)
            && let Some(inner) = args.first()
        {
            ty = inner.clone();
        }
        Some(ty)
    }

    /// Runs `f` without recording requirements or uncertainty: the types of a signature
    /// are read to unify, and what they ask for is met where the signature was written.
    fn quiet<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let recording = std::mem::replace(&mut self.recording, false);
        let (uncertain, wild_guess) = (self.uncertain, self.wild_guess);
        let value = f(self);
        self.recording = recording;
        self.uncertain = uncertain;
        self.wild_guess = wild_guess;
        value
    }

    /// Records a guess of a kind that is more often wrong than right.
    fn guess_wildly(&mut self) {
        self.uncertain = true;
        self.wild_guess = true;
    }

    /// The explicit parameter that field notation passes its term to: the first whose type
    /// is headed by the namespace of the field's declaration.
    fn receiver_slot(&self, sig: &Sig<'a>, found: &str) -> Option<usize> {
        let namespace = found
            .rsplit_once('.')
            .map_or("", |(namespace, _)| namespace);
        let explicit = |k: &usize| sig.arena[sig.params[*k] as usize].binder == Binder::Explicit;
        let heads = |k: &usize| {
            let ty = sig.arena[sig.params[*k] as usize].ty.as_ref();
            ty.and_then(syn_head) == Some(namespace)
        };
        let all = 0..sig.params.len();
        all.clone()
            .filter(explicit)
            .find(heads)
            .or_else(|| all.clone().find(explicit))
    }

    /// Applies a constant with a signature to arguments, within the depth limit, which
    /// coercions inside coercions would otherwise not meet.
    #[allow(clippy::too_many_arguments)]
    fn apply_sig(
        &mut self,
        name: &'a str,
        sig: &Arc<Sig<'a>>,
        receiver: Option<(Term<'a>, Option<Term<'a>>)>,
        inputs: Vec<Input<'_, 'a>>,
        frame: &mut Frame<'_, 'a>,
        expected: Option<&Term<'a>>,
        explicit: bool,
    ) -> (Term<'a>, Option<Term<'a>>) {
        if self.depth >= MAX_DEPTH {
            self.uncertain = true;
            return (Term::Unknown, None);
        }
        self.depth += 1;
        let relation = u32::from(RELATIONS.contains(&name));
        self.settling += relation;
        let result = self.apply_sig_within(name, sig, receiver, inputs, frame, expected, explicit);
        self.settling -= relation;
        self.depth -= 1;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_sig_within(
        &mut self,
        name: &'a str,
        sig: &Arc<Sig<'a>>,
        receiver: Option<(Term<'a>, Option<Term<'a>>)>,
        inputs: Vec<Input<'_, 'a>>,
        frame: &mut Frame<'_, 'a>,
        expected: Option<&Term<'a>>,
        explicit: bool,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let sig = sig.clone();
        let count = sig.params.len();
        let mut own = Frame {
            sig: Some(&sig),
            subst: vec![None; sig.arena.len()],
        };
        let base = self.metas.len() as u32;
        for (k, param) in sig.params.iter().enumerate() {
            self.metas.push(None);
            own.subst[*param as usize] = Some(Term::Meta(base + k as u32));
        }
        let slot = receiver
            .as_ref()
            .and_then(|_| self.receiver_slot(&sig, name));
        if receiver.is_some() && slot.is_none() {
            self.uncertain = true;
        }
        let mut receiver = receiver;
        let mut positional = inputs.iter().filter(|input| input.name().is_none());
        let mut cut = count;
        let mut numerals = Vec::new();
        for k in 0..count {
            let info = &sig.arena[sig.params[k] as usize];
            if slot == Some(k)
                && let Some((value, ty)) = receiver.take()
            {
                self.assign(k, base, &sig, &mut own, value, ty);
                continue;
            }
            let named = inputs
                .iter()
                .find(|input| !info.name.is_empty() && input.name() == Some(&*info.name));
            if let Some(input) = named {
                self.assign_input(k, base, &sig, &mut own, input, frame);
                continue;
            }
            if !explicit && info.binder != Binder::Explicit {
                continue;
            }
            match positional.next() {
                Some(input) if input.is_numeral() => {
                    // Lean elaborates arguments in order, so the arguments after a numeral
                    // do not fix its type in time for its `OfNat` instance.
                    let ty = self.param_type(&sig, k, &mut own);
                    let known = ty.is_some_and(|ty| is_known(&self.zonk(&ty)));
                    numerals.push((k, known));
                }
                Some(input) => self.assign_input(k, base, &sig, &mut own, input, frame),
                None => {
                    cut = k;
                    break;
                }
            }
        }
        if BINARY_OPERATORS.contains(&name) && count >= 3 {
            let first = Term::Meta(base);
            if !self.unify(&first, &Term::Meta(base + 1))
                || !self.unify(&first, &Term::Meta(base + 2))
            {
                self.uncertain = true;
            }
        }
        let operator = OPERATOR_TREES.contains(&name);
        for (k, known) in numerals {
            let ty = self.param_type(&sig, k, &mut own);
            let (value, found) = self.numeral(ty.as_ref());
            self.unify(&Term::Meta(base + k as u32), &value);
            if operator || !known {
                self.leave_pending(found.clone(), operator);
            }
            if let (Some(ty), Some(found)) = (ty, found) {
                self.unify(&ty, &found);
            }
        }
        let rest: Vec<&Input<'_, 'a>> = positional.collect();
        if self.recording {
            for k in 0..cut {
                if sig.arena[sig.params[k] as usize].binder == Binder::Instance
                    && let Some(ty) = self.param_type(&sig, k, &mut own)
                {
                    self.requirements.push((self.origin, ty));
                }
            }
        }
        let ty = match cut == count {
            true => {
                let result = sig.result.clone();
                result.map(|result| self.quiet(|elab| elab.elab(&result, &mut own, None).0))
            }
            false => self.remaining_pi(&sig, cut, &mut own),
        };
        let values: Vec<Term<'a>> = (0..cut).map(|k| Term::Meta(base + k as u32)).collect();
        let term = match count {
            0 => Term::Const(name),
            _ => Term::App(name, values),
        };
        if !rest.is_empty() {
            let rest = rest
                .into_iter()
                .map(|input| match input {
                    Input::Syntax(arg) => Input::Syntax(arg),
                    Input::Value(name, value, ty) => Input::Value(*name, value.clone(), ty.clone()),
                })
                .collect();
            return self.apply_more(term, ty, rest, frame, expected, operator);
        }
        if let (Some(expected), Some(ty)) = (expected, &ty) {
            self.unify(expected, ty);
        }
        (term, ty)
    }

    /// The type of a partial application: the remaining parameters, then the result.
    fn remaining_pi(
        &mut self,
        sig: &Sig<'a>,
        cut: usize,
        frame: &mut Frame<'_, 'a>,
    ) -> Option<Term<'a>> {
        let mut bound = Vec::new();
        for k in cut..sig.params.len() {
            let domain = self.param_type(sig, k, frame);
            let local = self.fresh(domain.clone());
            frame.subst[sig.params[k] as usize] = Some(Term::Local(local));
            bound.push((local, domain));
        }
        let result = sig.result.clone()?;
        let mut ty = self.quiet(|elab| elab.elab(&result, frame, None).0);
        for (local, domain) in bound.into_iter().rev() {
            ty = Term::Pi(
                local,
                Box::new(domain.unwrap_or(Term::Unknown)),
                Box::new(ty),
            );
        }
        Some(ty)
    }

    fn assign_input(
        &mut self,
        k: usize,
        base: u32,
        sig: &Sig<'a>,
        own: &mut Frame<'_, 'a>,
        input: &Input<'_, 'a>,
        frame: &mut Frame<'_, 'a>,
    ) {
        let (value, ty) = match input {
            Input::Syntax(arg) => {
                let expected = self.param_type(sig, k, own);
                let exposing = u32::from(depended_on(sig, k));
                self.exposing += exposing;
                let result = self.elab(&arg.value, frame, expected.as_ref());
                self.exposing -= exposing;
                result
            }
            Input::Value(_, value, ty) => (value.clone(), ty.clone()),
        };
        self.assign(k, base, sig, own, value, ty);
    }

    /// Gives parameter `k` its argument, coercing it to the parameter's type.
    fn assign(
        &mut self,
        k: usize,
        base: u32,
        sig: &Sig<'a>,
        own: &mut Frame<'_, 'a>,
        value: Term<'a>,
        ty: Option<Term<'a>>,
    ) {
        let expected = self.param_type(sig, k, own);
        // A parameter written without a type, or with one that cannot be read, may be a type
        // that the argument is coerced to.
        if matches!(expected, None | Some(Term::Unknown)) {
            let fine = match &ty {
                Some(ty) => self.is_type(&self.zonk(ty)),
                None => matches!(value, Term::Local(_)) || self.is_type_term(&value),
            };
            if !fine {
                self.guess_wildly();
            }
        }
        let (value, ty) = self.coerce(value, ty, expected.as_ref(), false);
        self.unify(&Term::Meta(base + k as u32), &value);
        if let (Some(expected), Some(ty)) = (&expected, &ty)
            && !self.unify(expected, ty)
        {
            self.uncertain = true;
        }
    }

    /// Applies a value to further arguments, through its function type. With `operator`,
    /// the value is an operator of a `binop%` tree, whose numeral operands Lean elaborates
    /// without an expected type.
    fn apply_more(
        &mut self,
        head: Term<'a>,
        ty: Option<Term<'a>>,
        inputs: Vec<Input<'_, 'a>>,
        frame: &mut Frame<'_, 'a>,
        expected: Option<&Term<'a>>,
        operator: bool,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let mut head = head;
        let mut ty = ty;
        let mut extra: Vec<Term<'a>> = Vec::new();
        let mut index = 0;
        let mut coerced = false;
        // Numerals wait for the other arguments to fix their type, as Lean's do.
        let mut numerals: Vec<(u32, Term<'a>, bool)> = Vec::new();
        while index < inputs.len() {
            let input = &inputs[index];
            let current = ty.as_ref().map(|ty| self.zonk(ty));
            match current {
                Some(Term::Pi(local, domain, body)) if input.is_numeral() => {
                    let meta = self.new_meta();
                    let known = is_known(&self.zonk(&domain));
                    numerals.push((meta, *domain, known));
                    ty = Some(body.replace(local, &Term::Meta(meta)));
                    extra.push(Term::Meta(meta));
                    index += 1;
                }
                Some(Term::Pi(local, domain, body)) => {
                    let (value, found) = match input {
                        Input::Syntax(arg) => {
                            let exposing = u32::from(body.mentions(local));
                            self.exposing += exposing;
                            let result = self.elab(&arg.value, frame, Some(&domain));
                            self.exposing -= exposing;
                            result
                        }
                        Input::Value(_, value, ty) => (value.clone(), ty.clone()),
                    };
                    if *domain == Term::Unknown
                        && found
                            .as_ref()
                            .is_some_and(|ty| !self.is_type(&self.zonk(ty)))
                    {
                        self.uncertain = true;
                    }
                    let (value, found) = self.coerce(value, found, Some(&domain), false);
                    if let Some(found) = &found
                        && !self.unify(&domain, found)
                    {
                        self.guess_wildly();
                    }
                    ty = Some(body.replace(local, &value));
                    extra.push(value);
                    index += 1;
                }
                Some(other) if !coerced && self.funlike(&other) => {
                    let applied = extend(head, std::mem::take(&mut extra));
                    let (value, found) = self.coerce_to_function(applied, Some(other));
                    head = value;
                    ty = found;
                    coerced = true;
                }
                _ => {
                    self.uncertain = true;
                    let value = match input {
                        Input::Syntax(arg) => self.elab(&arg.value, frame, None).0,
                        Input::Value(_, value, _) => value.clone(),
                    };
                    extra.push(value);
                    ty = None;
                    index += 1;
                }
            }
        }
        for (meta, domain, known) in numerals {
            let (value, found) = self.numeral(Some(&domain));
            self.unify(&Term::Meta(meta), &value);
            if operator || !known {
                self.leave_pending(found.clone(), operator);
            }
            if let Some(found) = found {
                self.unify(&domain, &found);
            }
        }
        if let (Some(expected), Some(ty)) = (expected, &ty) {
            self.unify(expected, ty);
        }
        (extend(head, extra), ty)
    }

    /// Whether terms of this type are coerced to functions.
    fn funlike(&self, ty: &Term<'a>) -> bool {
        ty.head()
            .is_some_and(|head| self.naming.facts().funlike.contains_key(head))
    }

    /// Whether a type is a sort, a function into one, or not known.
    fn is_type(&self, ty: &Term<'a>) -> bool {
        match ty {
            Term::Sort(_) | Term::Meta(_) | Term::Unknown => true,
            Term::Pi(_, _, body) => self.is_type(body),
            Term::App(name, args) if TYPE_WRAPPERS.contains(name) => {
                args.first().is_some_and(|inner| self.is_type(inner))
            }
            _ => false,
        }
    }

    /// Coerces a value whose type does not fit the expected one, as Lean would: to a type,
    /// to a function, from a set-like structure to a set, or from `ℕ` and `ℤ`. With
    /// `written`, the coercion arrow was written and is expected.
    fn coerce(
        &mut self,
        value: Term<'a>,
        ty: Option<Term<'a>>,
        expected: Option<&Term<'a>>,
        written: bool,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let expected = expected.map(|e| self.zonk(e));
        // A definition without a written type has the type of its value.
        let ty = match (&ty, &expected) {
            (None, Some(Term::Sort(_) | Term::Pi(..))) => self.value_type(&value),
            _ => ty,
        };
        let (Some(expected), Some(found)) = (expected.clone(), ty.as_ref().map(|t| self.zonk(t)))
        else {
            // A value of unknown type where a type or a function is expected may need a
            // coercion.
            let wants_coercion = matches!(expected, Some(Term::Sort(_) | Term::Pi(..)));
            let is_type = matches!(value, Term::Sort(_) | Term::Pi(..) | Term::Local(_));
            if written || (wants_coercion && !is_type) {
                self.uncertain = true;
            }
            return (value, ty);
        };
        if let Term::Sort(_) = expected {
            if self.is_type(&found) {
                return (value, ty);
            }
            return self.coerce_to_sort(value, Some(found));
        }
        match (expected.head(), found.head()) {
            (Some(want), Some(have)) if want != have => {
                if want == "Set" && self.naming.facts().setlike.contains_key(have) {
                    return self.apply_values(
                        "SetLike.coe",
                        vec![(value, Some(found))],
                        Some(&expected),
                    );
                }
                let cast = match have {
                    "Nat" => Some("Nat.cast"),
                    "Int" => Some("Int.cast"),
                    _ => None,
                };
                if let Some(cast) = cast {
                    // A cast that is not written may stand for a type this reading got wrong.
                    if !written {
                        self.uncertain = true;
                    }
                    return self.apply_values(cast, vec![(value, Some(found))], Some(&expected));
                }
                self.guess_wildly();
                // Where uncertainty is not recorded, as in the types of a signature, the
                // value stands under an unknown coercion, so that naming it is uncertain
                // only where the name shows it.
                if !self.recording {
                    let coerced = Term::AppLocal(Box::new(Term::Unknown), vec![value]);
                    return (coerced, Some(expected));
                }
                (value, ty)
            }
            (_, Some(_)) if matches!(expected, Term::Pi(..)) && self.funlike(&found) => {
                self.coerce_to_function(value, Some(found))
            }
            _ => {
                if written {
                    self.uncertain = true;
                }
                (value, ty)
            }
        }
    }

    /// The value of a field of a structure value and its type: the projection `field`
    /// applied to `value` of type `ty`.
    pub fn project(
        &mut self,
        field: &'a str,
        value: Term<'a>,
        ty: Term<'a>,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let Some(sig) = self.naming.sig(field) else {
            self.uncertain = true;
            return (Term::Unknown, None);
        };
        let inputs = vec![Input::Value(Some("self"), value, Some(ty))];
        self.apply_sig(field, &sig, None, inputs, &mut Frame::main(), None, false)
    }

    /// Unfolds the definition at the head of a term once, as `whnf` does, if its value is
    /// read and the term gives all its parameters.
    pub fn unfold(&mut self, term: &Term<'a>) -> Option<Term<'a>> {
        let (name, args) = match self.shallow(term) {
            Term::App(name, args) => (name, args),
            Term::Const(name) => (name, Vec::new()),
            _ => return None,
        };
        let sig = self.naming.sig(name)?;
        let value = sig.value.clone()?;
        if args.len() != sig.params.len() {
            return None;
        }
        let mut own = Frame {
            sig: Some(&sig),
            subst: vec![None; sig.arena.len()],
        };
        for (param, arg) in sig.params.iter().zip(args) {
            own.subst[*param as usize] = Some(arg);
        }
        Some(self.quiet(|elab| elab.elab(&value, &mut own, None).0))
    }

    /// The type of the value of a definition applied to all its parameters, for one whose
    /// type is not written, as `def sphere (x : α) (ε : ℝ) := {y | dist y x = ε}`.
    fn value_type(&mut self, term: &Term<'a>) -> Option<Term<'a>> {
        let (name, args) = match self.shallow(term) {
            Term::App(name, args) => (name, args),
            Term::Const(name) => (name, Vec::new()),
            _ => return None,
        };
        let sig = self.naming.sig(name)?;
        if sig.result.is_some() || args.len() != sig.params.len() {
            return None;
        }
        let value = sig.value.clone()?;
        let mut own = Frame {
            sig: Some(&sig),
            subst: vec![None; sig.arena.len()],
        };
        for (param, arg) in sig.params.iter().zip(args) {
            own.subst[*param as usize] = Some(arg);
        }
        self.quiet(|elab| elab.elab(&value, &mut own, None).1)
    }

    /// Applies a constant, by full name, to elaborated explicit arguments.
    pub fn apply_values(
        &mut self,
        name: &str,
        values: Vec<(Term<'a>, Option<Term<'a>>)>,
        expected: Option<&Term<'a>>,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let found = self
            .naming
            .constant(name)
            .and_then(|c| Some((c, self.naming.sig(c)?)));
        let Some((constant, sig)) = found else {
            self.uncertain = true;
            return (Term::Unknown, None);
        };
        let inputs = values
            .into_iter()
            .map(|(value, ty)| Input::Value(None, value, ty))
            .collect();
        self.apply_sig(
            constant,
            &sig,
            None,
            inputs,
            &mut Frame::main(),
            expected,
            false,
        )
    }

    /// The arguments of an instance's type, with its parameters solved so that the first
    /// explicit argument is `target`.
    fn instance_args(&mut self, sig: &Arc<Sig<'a>>, target: &Term<'a>) -> Option<Vec<Term<'a>>> {
        let sig = sig.clone();
        let mut own = Frame {
            sig: Some(&sig),
            subst: vec![None; sig.arena.len()],
        };
        for param in &sig.params {
            let meta = self.new_meta();
            own.subst[*param as usize] = Some(Term::Meta(meta));
        }
        let result = sig.result.clone()?;
        let ty = self.quiet(|elab| elab.elab(&result, &mut own, None).0);
        let Term::App(_, args) = self.zonk(&ty) else {
            return None;
        };
        self.unify(args.first()?, target);
        let Term::App(_, args) = self.zonk(&ty) else {
            return None;
        };
        Some(args)
    }

    /// The type of the elements of a type that `SetLike` makes a set of, `Some(None)` where
    /// the instance is known but not that argument.
    fn set_element(&mut self, ty: &Term<'a>) -> Option<Option<Term<'a>>> {
        let naming = self.naming;
        let facts = naming.facts();
        let mut ty = ty.clone();
        for _ in 0..MAX_SET_UNFOLDING {
            let head = ty.head()?;
            if head == "Finset" {
                return Some(match &ty {
                    Term::App(_, args) => args.first().cloned(),
                    _ => None,
                });
            }
            // A structure that `to_additive` or `to_dual` translates has the instance of its
            // source, with the same arguments.
            let found = match (facts.setlike.get(head), facts.translated.get(head)) {
                (Some(instance), _) => Some((instance.clone(), ty.clone())),
                (None, Some(source)) => facts.setlike.get(source).map(|instance| {
                    let renamed = match &ty {
                        Term::App(_, args) => Term::App(source, args.clone()),
                        _ => Term::Const(source),
                    };
                    (instance.clone(), renamed)
                }),
                (None, None) => None,
            };
            if let Some((instance, ty)) = found {
                let args = self.instance_args(&instance, &ty);
                return Some(args.and_then(|args| args.get(1).cloned()));
            }
            // An abbreviation such as `LieIdeal R L := LieSubmodule R L L` has the instance
            // of what it unfolds to.
            let next = self.unfold(&ty)?;
            ty = self.zonk(&next);
        }
        None
    }

    /// Coerces a value to a type, as `↥` does.
    pub fn coerce_to_sort(
        &mut self,
        value: Term<'a>,
        ty: Option<Term<'a>>,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let sort = Some(Term::Sort(1));
        let Some(ty) = ty.map(|ty| self.zonk(&ty)) else {
            self.guess_wildly();
            return (value, sort);
        };
        let Some(head) = ty.head() else {
            self.guess_wildly();
            return (value, sort);
        };
        if head == "Set" {
            let (term, _) = self.apply_values("Set.Elem", vec![(value, Some(ty))], None);
            return (term, sort);
        }
        let naming = self.naming;
        let facts = naming.facts();
        if facts.coe_sort_unread.contains(head) {
            self.guess_wildly();
        }
        if let Some(function) = facts.coe_sort.get(head).copied() {
            let (term, _) = self.apply_values(function, vec![(value, Some(ty))], None);
            return (term, sort);
        }
        let Some(element) = self.set_element(&ty) else {
            self.guess_wildly();
            // Where uncertainty is not recorded, the value stands under an unknown coercion.
            if !self.recording {
                let coerced = Term::AppLocal(Box::new(Term::Unknown), vec![value]);
                return (coerced, sort);
            }
            return (value, sort);
        };
        // With a `CoeOut` instance as well, Lean may coerce through its target instead.
        if facts.coe_out.contains(head) {
            self.uncertain = true;
        }
        let element = element.filter(|e| !matches!(e, Term::Meta(_)));
        if element.is_none() {
            self.guess_wildly();
        }
        let x = self.fresh(element.clone());
        let values = vec![(value, Some(ty)), (Term::Local(x), element.clone())];
        let (membership, _) = self.apply_values("Membership.mem", values, None);
        let bound = self.fresh(element.clone());
        let lambda_type = Term::Pi(
            bound,
            Box::new(element.unwrap_or(Term::Unknown)),
            Box::new(Term::Sort(0)),
        );
        let lambda = Term::Lam(x, Box::new(membership));
        let (term, _) = self.apply_values("Subtype", vec![(lambda, Some(lambda_type))], None);
        (term, sort)
    }

    /// Coerces a value to a function, as `⇑` does.
    pub fn coerce_to_function(
        &mut self,
        value: Term<'a>,
        ty: Option<Term<'a>>,
    ) -> (Term<'a>, Option<Term<'a>>) {
        let ty = ty.map(|ty| self.zonk(&ty));
        let instance = ty
            .as_ref()
            .and_then(Term::head)
            .and_then(|head| self.naming.facts().funlike.get(head).cloned());
        let (Some(ty), Some(instance)) = (ty, instance) else {
            self.uncertain = true;
            return (value, None);
        };
        let class = instance.result.as_ref().and_then(syn_head).unwrap_or("");
        let dependent = class.ends_with("DFunLike");
        let args = self.instance_args(&instance, &ty).unwrap_or_default();
        let domain = args.get(1).cloned().unwrap_or(Term::Unknown);
        let codomain = args.get(2).cloned().unwrap_or(Term::Unknown);
        let codomain = match dependent {
            true => codomain,
            false => {
                let bound = self.fresh(Some(domain.clone()));
                Term::Lam(bound, Box::new(codomain))
            }
        };
        let Some(coe) = self.naming.constant("DFunLike.coe") else {
            self.uncertain = true;
            return (value, None);
        };
        let Some(sig) = self.naming.sig(coe) else {
            self.uncertain = true;
            return (value, None);
        };
        let inputs = vec![
            Input::Value(Some("F"), ty.clone(), None),
            Input::Value(Some("α"), domain, None),
            Input::Value(Some("β"), codomain, None),
            Input::Value(None, value, Some(ty)),
        ];
        self.apply_sig(coe, &sig, None, inputs, &mut Frame::main(), None, false)
    }

    /// Whether a term is a type or a type family, as an object of the category of types
    /// is: an application of a constant whose type ends in a sort, or a `Π`.
    fn is_type_term(&self, term: &Term<'a>) -> bool {
        match term {
            Term::Pi(..) => true,
            Term::Const(name) | Term::App(name, _) => self.naming.sig(name).is_some_and(|sig| {
                sig.result
                    .as_ref()
                    .is_some_and(|result| self.naming.is_type_former(result))
            }),
            _ => false,
        }
    }

    /// Whether a term is a proof: an application of a theorem.
    fn is_proof(&self, term: &Term<'a>) -> bool {
        term.head().is_some_and(|head| self.naming.is_theorem(head))
    }

    /// The shape of a term for naming, after Lean's `winnowExpr`: proofs, variables and
    /// literals are hidden, a projection to a parent is its structure, and an application
    /// keeps its explicit arguments and the type arguments.
    pub fn shape(&mut self, term: &Term<'a>) -> Shape<'a> {
        if self.is_proof(term) {
            return Shape::Hidden;
        }
        match term {
            Term::Const(name) => Shape::Const(name),
            Term::App(name, args) => {
                let sig = self.naming.sig(name);
                if let Some(sig) = &sig
                    && let Some(subobject) = sig.subobject
                    && args.len() == sig.params.len()
                    && let Some(last) = args.last()
                {
                    if !subobject {
                        self.uncertain = true;
                    }
                    return self.shape(last);
                }
                if sig.as_ref().is_some_and(|sig| sig.doubtful) {
                    self.uncertain = true;
                }
                let mut shape = Shape::Const(name);
                for (k, arg) in args.iter().enumerate() {
                    let visit = match &sig {
                        Some(sig) if k < sig.params.len() => {
                            let info = &sig.arena[sig.params[k] as usize];
                            let is_type = sig.type_former[k]
                                || self.is_type_term(arg)
                                || (info.binder != Binder::Explicit
                                    && self.instantiated_former(sig, k, args));
                            let former = is_type && !matches!(arg, Term::Sort(_));
                            let proof = info.binder == Binder::Explicit
                                && info
                                    .ty
                                    .as_ref()
                                    .and_then(|ty| syn_head(codomain(ty)))
                                    .is_some_and(|head| self.naming.prop_valued(head));
                            (info.binder == Binder::Explicit || former) && !proof
                        }
                        _ => true,
                    };
                    if visit {
                        if matches!(arg, Term::Meta(_) | Term::Unknown) {
                            self.uncertain = true;
                        }
                        shape = Shape::App(Box::new(shape), Box::new(self.shape(arg)));
                    }
                }
                shape
            }
            Term::AppLocal(head, args) => {
                let mut shape = self.shape(head);
                for arg in args {
                    shape = Shape::App(Box::new(shape), Box::new(self.shape(arg)));
                }
                shape
            }
            Term::Pi(local, domain, body) => {
                let domain = match body.mentions(*local) {
                    true => Shape::Hidden,
                    false => self.shape(domain),
                };
                Shape::Pi(Box::new(domain), Box::new(self.shape(body)))
            }
            Term::Lam(_, body) => match eta(term) {
                Some(reduced) => self.shape(&reduced),
                None => self.shape(body),
            },
            Term::Sort(level) => Shape::Sort(*level),
            // What this reading could not settle may stand for any constant.
            Term::Meta(_) | Term::Unknown => {
                self.uncertain = true;
                Shape::Hidden
            }
            _ => Shape::Hidden,
        }
    }

    /// Whether parameter `k` of a signature takes a type in this application because its
    /// type is another parameter that the application gives a sort, as `{X : C}` with `Type`
    /// for `C`. Where that parameter's argument is not known, Lean may visit the argument,
    /// which is a guess.
    fn instantiated_former(&mut self, sig: &Sig<'a>, k: usize, args: &[Term<'a>]) -> bool {
        let Some(Syn::Local(depends)) = sig.arena[sig.params[k] as usize].ty.as_ref() else {
            return false;
        };
        let Some(j) = sig.params.iter().position(|param| param == depends) else {
            return false;
        };
        match args.get(j).map(|arg| self.zonk(arg)) {
            Some(Term::Sort(_)) => true,
            Some(Term::Meta(_) | Term::Unknown) => {
                self.uncertain = true;
                false
            }
            _ => false,
        }
    }
}

/// The state of elaborating one statement.
pub struct Elab<'e, 'n, 'a> {
    pub naming: &'e Naming<'n, 'a>,
    /// The locals: the statement's, then the ones elaboration adds.
    pub locals: Vec<LocalInfo<'a>>,
    /// Per local, its elaborated type once known.
    types: Vec<Option<Option<Term<'a>>>>,
    metas: Vec<Option<Term<'a>>>,
    /// Whether something only Lean's elaborator could decide was guessed.
    pub uncertain: bool,
    /// Whether one of the guesses is of a kind that is more often wrong than right.
    pub wild_guess: bool,
    /// The instance types the statement asks for, each with the `origin` in effect.
    pub requirements: Vec<(usize, Term<'a>)>,
    /// The `OfNat` instances of numerals that Lean may leave unsolved.
    pub pending: Vec<Pending<'a>>,
    /// A tag for the part of the statement being elaborated.
    pub origin: usize,
    /// The locals of the `Π` types of the statement around the term being elaborated.
    scope: Vec<u32>,
    /// How many relations being elaborated synthesize the instances their operands leave.
    settling: u32,
    /// How many arguments being elaborated have a type that a later parameter or the
    /// result depends on.
    exposing: u32,
    recording: bool,
    depth: u32,
}

/// The `OfNat` instance of a numeral whose type Lean did not know when it elaborated the
/// numeral. Lean's `elabType` synthesizes no instance after the fact, so the instance stays
/// a metavariable, and `mkForallFVars` abstracts it over every local in scope: the type
/// then depends on all of them.
#[derive(Clone, Debug)]
pub struct Pending<'a> {
    /// The `origin` in effect: the statement's binders before it are in scope.
    pub origin: usize,
    /// The locals of the `Π` types of the statement around it.
    pub scope: Vec<u32>,
    /// The type of the numeral.
    pub ty: Term<'a>,
    /// Whether the numeral is an operand of a `binop%` tree, which elaborates it without
    /// an expected type in any case.
    pub operand: bool,
    /// Whether a relation around it synthesizes the instance once the type is known.
    pub settled: bool,
    /// Whether it lies in an argument that a later parameter type or the result type
    /// depends on. Unifying that type may unfold the numeral, which synthesizes its
    /// instance.
    pub exposed: bool,
}

impl Pending<'_> {
    /// Whether Lean leaves the instance unsolved: surely (`Some(true)`), possibly
    /// (`Some(false)`), or not (`None`), given the type of the numeral after elaboration.
    pub fn unsolved(&self, final_type: &Term<'_>) -> Option<bool> {
        if !is_known(final_type) {
            return Some(true);
        }
        match (self.settled, self.operand) {
            (true, _) => None,
            (false, true) => Some(!self.exposed),
            // The expected type of the application may have fixed it first.
            (false, false) => Some(false),
        }
    }
}

/// Whether a later parameter type or the result type of a signature mentions parameter
/// `k`. A result type that is not written counts as mentioning it.
fn depended_on(sig: &Sig<'_>, k: usize) -> bool {
    let target = sig.params[k];
    let later = sig.params[k + 1..].iter().any(|param| {
        sig.arena[*param as usize]
            .ty
            .as_ref()
            .is_some_and(|ty| syn_mentions(ty, target, &sig.arena))
    });
    later
        || sig
            .result
            .as_ref()
            .is_none_or(|result| syn_mentions(result, target, &sig.arena))
}

/// Whether a written term mentions a local, the types of the locals it binds included.
fn syn_mentions(syn: &Syn<'_>, local: u32, arena: &[LocalInfo<'_>]) -> bool {
    let go = |syn: &Syn<'_>| syn_mentions(syn, local, arena);
    let bound = |index: &u32| {
        arena
            .get(*index as usize)
            .and_then(|info| info.ty.as_ref())
            .is_some_and(go)
    };
    match syn {
        Syn::Local(index) => *index == local,
        Syn::App(head, args) => go(head) || args.iter().any(|arg| go(&arg.value)),
        Syn::Explicit(inner)
        | Syn::Field(inner, _)
        | Syn::Coe(inner)
        | Syn::CoeSort(inner)
        | Syn::CoeFun(inner) => go(inner),
        Syn::Pi(index, body) | Syn::Lam(index, body) => bound(index) || go(body),
        Syn::Arrow(domain, body) | Syn::Ascribe(domain, body) => go(domain) || go(body),
        _ => false,
    }
}

/// Whether a term has no unassigned metavariable left, as `zonk` returns it.
fn is_known(term: &Term<'_>) -> bool {
    let mut found = false;
    visit_metas(term, &mut |_| found = true);
    !found
}

/// Calls `f` with every metavariable of a term.
fn visit_metas(term: &Term<'_>, f: &mut impl FnMut(u32)) {
    match term {
        Term::Meta(index) => f(*index),
        Term::App(_, args) => args.iter().for_each(|arg| visit_metas(arg, f)),
        Term::AppLocal(head, args) => {
            visit_metas(head, f);
            args.iter().for_each(|arg| visit_metas(arg, f));
        }
        Term::Pi(_, domain, body) => {
            visit_metas(domain, f);
            visit_metas(body, f);
        }
        Term::Lam(_, body) => visit_metas(body, f),
        _ => {}
    }
}

/// Applies a term to further arguments.
fn extend<'a>(head: Term<'a>, extra: Vec<Term<'a>>) -> Term<'a> {
    if extra.is_empty() {
        return head;
    }
    match head {
        Term::App(name, mut args) => {
            args.extend(extra);
            Term::App(name, args)
        }
        Term::Const(name) => Term::App(name, extra),
        Term::AppLocal(inner, mut args) => {
            args.extend(extra);
            Term::AppLocal(inner, args)
        }
        other => Term::AppLocal(Box::new(other), extra),
    }
}

/// `f` for `fun x₁ … xₙ => f x₁ … xₙ` when the `xᵢ` occur nowhere else, as Lean's
/// `Expr.etaExpandedStrict?`.
fn eta<'a>(term: &Term<'a>) -> Option<Term<'a>> {
    let mut bound = Vec::new();
    let mut body = term;
    while let Term::Lam(local, inner) = body {
        bound.push(*local);
        body = inner;
    }
    let (head, args): (Option<&Term<'a>>, &[Term<'a>]) = match body {
        Term::App(_, args) => (None, args),
        Term::AppLocal(head, args) => (Some(head), args),
        _ => return None,
    };
    if args.len() < bound.len() {
        return None;
    }
    let (kept, applied) = args.split_at(args.len() - bound.len());
    let matches = applied
        .iter()
        .zip(&bound)
        .all(|(arg, local)| *arg == Term::Local(*local));
    let free = !bound.iter().any(|local| {
        kept.iter().any(|arg| arg.mentions(*local)) || head.is_some_and(|h| h.mentions(*local))
    });
    if !matches || !free {
        return None;
    }
    Some(match (body, head) {
        (Term::App(name, _), _) if kept.is_empty() => Term::Const(name),
        (Term::App(name, _), _) => Term::App(name, kept.to_vec()),
        (_, Some(head)) if kept.is_empty() => head.clone(),
        (_, Some(head)) => Term::AppLocal(Box::new(head.clone()), kept.to_vec()),
        _ => return None,
    })
}
