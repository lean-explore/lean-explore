//! The structure of a term as source shows it.
//!
//! [`Reader`] turns the tokens of a signature into a [`Syn`] tree: binders become locals,
//! identifiers are resolved to constants, and a notation is replaced by the term it expands
//! to, read from its command as a [`Template`]. Whatever the reader cannot read is
//! [`Syn::Unknown`] and marks the result uncertain.

use super::Site;
use super::elab::Naming;
use super::notation::{Notation, Part};
use super::tokens::{Token, tokenize_terms};
use crate::lexer::{self, Kind};
use std::sync::Arc;

/// Lean's highest precedence, that of an argument.
pub const MAX: u32 = 1024;
/// The precedence of a term that can be applied.
const LEAD: u32 = 1022;
/// The precedence of `→`.
const ARROW: u32 = 25;
/// The precedence of `<|` and `|>`.
const PIPE: u32 = 10;
/// How deeply notations are expanded inside notations.
const MAX_TEMPLATE_DEPTH: u32 = 4;

/// The words that end a term.
const END_WORDS: [&str; 9] = [
    "where", "deriving", "with", "then", "else", "from", "extends", "at", "using",
];

/// The words that end a signature's binders.
const HEAD_ENDS: [&str; 4] = ["extends", "where", "deriving", "with"];

/// The words that start a term of their own and are not arguments.
const LEADING_WORDS: [&str; 9] = [
    "fun", "λ", "forall", "by", "if", "let", "have", "show", "match",
];

/// The words and symbols that start a term binding names up to a comma, such as `∀ i, f i`.
const BINDER_HEADS: [&str; 20] = [
    "∀", "forall", "Π", "∃", "∃!", "exists", "fun", "λ", "Σ", "Σ'", "Π₀", "⨁", "⋃", "⋂", "⨆", "⨅",
    "∑", "∏", "∑'", "∏'",
];

/// The elaborators that `binop%` and its relatives name; the term after them is read as
/// the application they build.
const OPERATOR_ELABORATORS: [&str; 7] = [
    "binop",
    "binop_lazy",
    "binrel",
    "binrel_no_prop",
    "unop",
    "leftact",
    "rightact",
];

/// How a binder passes its argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binder {
    Explicit,
    Implicit,
    Strict,
    Instance,
}

impl Binder {
    /// The binder that a bracket opens.
    pub fn of_bracket(opening: &str) -> Option<Binder> {
        match opening {
            "(" => Some(Binder::Explicit),
            "{" => Some(Binder::Implicit),
            "⦃" => Some(Binder::Strict),
            "[" => Some(Binder::Instance),
            _ => None,
        }
    }
}

/// A local of a term: a binder of the signature or one bound inside the term.
#[derive(Clone, Debug)]
pub struct LocalInfo<'a> {
    /// The name, empty for an anonymous instance binder.
    pub name: Box<str>,
    pub binder: Binder,
    pub ty: Option<Syn<'a>>,
}

/// A term as written, with names resolved.
#[derive(Clone, Debug)]
pub enum Syn<'a> {
    Const(&'a str),
    /// A local, by its index among the reader's locals.
    Local(u32),
    /// A hole of a notation's expansion, by its index in the pattern.
    Hole(u32),
    App(Box<Syn<'a>>, Vec<SynArg<'a>>),
    /// `@f`: every argument is given.
    Explicit(Box<Syn<'a>>),
    /// A binder, whose type is that of its local, and the body.
    Pi(u32, Box<Syn<'a>>),
    Arrow(Box<Syn<'a>>, Box<Syn<'a>>),
    Lam(u32, Box<Syn<'a>>),
    /// `Prop`, `Type` or another sort.
    Sort(u8),
    Num,
    /// A string, character or name literal.
    Lit,
    /// Field notation `e.f`.
    Field(Box<Syn<'a>>, Box<str>),
    /// `↑e`.
    Coe(Box<Syn<'a>>),
    /// `↥e`.
    CoeSort(Box<Syn<'a>>),
    /// `⇑e`.
    CoeFun(Box<Syn<'a>>),
    /// `(e : T)`.
    Ascribe(Box<Syn<'a>>, Box<Syn<'a>>),
    /// `_`.
    Placeholder,
    Unknown,
}

/// An argument, named as in `(x := e)` or not.
#[derive(Clone, Debug)]
pub struct SynArg<'a> {
    pub name: Option<Box<str>>,
    pub value: Syn<'a>,
}

impl<'a> Syn<'a> {
    /// Applies a term to arguments, extending an application that is already there.
    pub fn apply(self, mut args: Vec<SynArg<'a>>) -> Syn<'a> {
        if args.is_empty() {
            return self;
        }
        match self {
            Syn::App(head, mut before) => {
                before.append(&mut args);
                Syn::App(head, before)
            }
            head => Syn::App(Box::new(head), args),
        }
    }

    /// The term with holes replaced by `args` and locals moved up by `base`.
    fn substitute(&self, args: &[Syn<'a>], base: u32) -> Syn<'a> {
        let go = |syn: &Syn<'a>| Box::new(syn.substitute(args, base));
        match self {
            Syn::Hole(index) => args.get(*index as usize).cloned().unwrap_or(Syn::Unknown),
            Syn::Local(index) => Syn::Local(index + base),
            Syn::App(head, list) => {
                let list = list.iter().map(|arg| SynArg {
                    name: arg.name.clone(),
                    value: arg.value.substitute(args, base),
                });
                Syn::App(go(head), list.collect())
            }
            Syn::Explicit(inner) => Syn::Explicit(go(inner)),
            Syn::Pi(local, body) => Syn::Pi(local + base, go(body)),
            Syn::Arrow(domain, body) => Syn::Arrow(go(domain), go(body)),
            Syn::Lam(local, body) => Syn::Lam(local + base, go(body)),
            Syn::Field(inner, field) => Syn::Field(go(inner), field.clone()),
            Syn::Coe(inner) => Syn::Coe(go(inner)),
            Syn::CoeSort(inner) => Syn::CoeSort(go(inner)),
            Syn::CoeFun(inner) => Syn::CoeFun(go(inner)),
            Syn::Ascribe(inner, ty) => Syn::Ascribe(go(inner), go(ty)),
            other => other.clone(),
        }
    }
}

/// One part of a notation's pattern, as tokens show it.
#[derive(Clone, Debug)]
pub enum TemplatePart {
    /// The texts of the tokens an atom is read as.
    Atom(Vec<String>),
    /// A hole and the precedence of the term in it.
    Hole(u32),
}

/// A notation's pattern and the term it expands to.
#[derive(Debug)]
pub struct Template<'a> {
    pub parts: Vec<TemplatePart>,
    /// The expansion, with [`Syn::Hole`] for the holes.
    pub body: Syn<'a>,
    /// The locals bound inside the expansion.
    pub arena: Vec<LocalInfo<'a>>,
    /// The precedence of the notation.
    pub precedence: u32,
    /// Whether it comes from a macro, to which a notation for the same atom is preferred.
    pub is_macro: bool,
}

fn is_symbol(token: &Token<'_>, text: &str) -> bool {
    !token.is_identifier && token.text == text
}

fn is_word(token: &Token<'_>, text: &str) -> bool {
    token.is_identifier && token.text == text
}

fn is_opening(token: &Token<'_>) -> bool {
    !token.is_identifier && matches!(&*token.text, "(" | "[" | "{" | "⦃" | "⟨" | ".{")
}

fn is_closing(token: &Token<'_>) -> bool {
    !token.is_identifier && matches!(&*token.text, ")" | "]" | "}" | "⦄" | "⟩")
}

/// Whether a token is a literal that [`tokenize_terms`] kept.
fn literal(token: &Token<'_>) -> Option<bool> {
    if token.is_identifier {
        return None;
    }
    let first = token.text.chars().next()?;
    match first {
        '0'..='9' => Some(true),
        '"' | '`' => Some(false),
        '\'' if token.text.len() > 1 => Some(false),
        _ => None,
    }
}

/// For each opening bracket, the index of the bracket that closes it.
fn closing_brackets(tokens: &[Token<'_>]) -> Vec<usize> {
    let mut close = vec![usize::MAX; tokens.len()];
    let mut stack = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if is_opening(token) {
            stack.push(index);
        } else if is_closing(token)
            && let Some(open) = stack.pop()
        {
            close[open] = index;
        }
    }
    close
}

/// Reads terms from tokens.
pub struct Reader<'r, 'n, 'a> {
    naming: &'r Naming<'n, 'a>,
    site: &'r Site<'r, 'a>,
    tokens: &'r [Token<'r>],
    close: Vec<usize>,
    pub pos: usize,
    /// The locals in scope by name, innermost last.
    scope: Vec<(Box<str>, u32)>,
    /// The names of a template's holes.
    holes: &'r [Box<str>],
    pub arena: Vec<LocalInfo<'a>>,
    /// The texts of the tokens that end the term being read, as a notation's next atom.
    stops: Vec<String>,
    /// The locals that `·` has introduced in the innermost parentheses that have one.
    cdots: Option<Vec<u32>>,
    pub uncertain: bool,
    depth: u32,
}

impl<'r, 'n, 'a> Reader<'r, 'n, 'a> {
    pub fn new(
        naming: &'r Naming<'n, 'a>,
        site: &'r Site<'r, 'a>,
        tokens: &'r [Token<'r>],
        holes: &'r [Box<str>],
        depth: u32,
    ) -> Self {
        Reader {
            naming,
            site,
            tokens,
            close: closing_brackets(tokens),
            pos: 0,
            scope: Vec::new(),
            holes,
            arena: Vec::new(),
            stops: Vec::new(),
            cdots: None,
            uncertain: false,
            depth,
        }
    }

    /// Reads from other tokens, keeping the locals and the scope.
    pub fn set_tokens(&mut self, tokens: &'r [Token<'r>]) {
        self.tokens = tokens;
        self.close = closing_brackets(tokens);
        self.pos = 0;
    }

    /// The current token.
    pub fn peek(&self) -> Option<&'r Token<'r>> {
        self.token(self.pos)
    }

    /// Adds a local and brings it into scope.
    pub fn bind(&mut self, name: &str, binder: Binder, ty: Option<Syn<'a>>) -> u32 {
        let index = self.arena.len() as u32;
        self.arena.push(LocalInfo {
            name: name.into(),
            binder,
            ty,
        });
        if !name.is_empty() && name != "_" {
            self.scope.push((name.into(), index));
        }
        index
    }

    /// Takes locals out of scope again, back to `depth` locals in scope.
    fn unbind(&mut self, depth: usize) {
        self.scope.truncate(depth);
    }

    fn token(&self, index: usize) -> Option<&'r Token<'r>> {
        self.tokens.get(index)
    }

    fn close_of(&self, open: usize) -> usize {
        match self.close.get(open) {
            Some(&close) if close != usize::MAX => close,
            _ => self.tokens.len(),
        }
    }

    /// The first index in `[start, end)` whose token satisfies `test`, outside brackets.
    fn top_level(
        &self,
        start: usize,
        end: usize,
        test: impl Fn(&Token<'_>) -> bool,
    ) -> Option<usize> {
        let mut index = start;
        while index < end {
            let token = &self.tokens[index];
            if test(token) {
                return Some(index);
            }
            index = match is_opening(token) {
                true => self.close_of(index) + 1,
                false => index + 1,
            };
        }
        None
    }

    fn at_stop(&self) -> bool {
        self.token(self.pos)
            .is_some_and(|token| self.stops.iter().any(|stop| *token.text == **stop))
    }

    /// Whether the term ends at the current token.
    fn ends(&self, end: usize) -> bool {
        let Some(token) = self.token(self.pos).filter(|_| self.pos < end) else {
            return true;
        };
        if self.at_stop() || is_closing(token) {
            return true;
        }
        match token.is_identifier {
            true => END_WORDS.contains(&&*token.text),
            false => matches!(
                &*token.text,
                ":=" | "," | "|" | ":" | "=>" | "↦" | "//" | "<|" | "|>"
            ),
        }
    }

    /// Reads a term up to `end` whose precedence is at least `precedence`.
    pub fn term(&mut self, end: usize, precedence: u32) -> Syn<'a> {
        if self.ends(end) {
            self.uncertain = true;
            return Syn::Unknown;
        }
        let lhs = self.leading(end, precedence);
        self.trailing(lhs, end, precedence)
    }

    /// Reads a term that must fill the tokens up to `end`; one that stops short is unknown.
    pub fn span(&mut self, end: usize) -> Syn<'a> {
        let stops = std::mem::take(&mut self.stops);
        let term = self.term(end, 0);
        self.stops = stops;
        if self.pos < end {
            self.uncertain = true;
            return Syn::Unknown;
        }
        term
    }

    /// Reads what follows a term: arguments, field notation, arrows and trailing notations.
    fn trailing(&mut self, mut lhs: Syn<'a>, end: usize, precedence: u32) -> Syn<'a> {
        loop {
            // `f <| x` and `x |> f` apply `f` at the lowest precedence.
            if precedence <= PIPE
                && self.pos < end
                && !self.at_stop()
                && let Some(token) = self.token(self.pos)
                && (is_symbol(token, "<|") || is_symbol(token, "|>"))
            {
                self.pos += 1;
                lhs = match is_symbol(token, "<|") {
                    true => lhs.apply(vec![positional(self.term(end, PIPE))]),
                    false => self.term(end, PIPE + 1).apply(vec![positional(lhs)]),
                };
                continue;
            }
            if self.ends(end) {
                return lhs;
            }
            let token = &self.tokens[self.pos];
            if is_symbol(token, "→") || is_symbol(token, "->") {
                if precedence > ARROW {
                    return lhs;
                }
                self.pos += 1;
                let rhs = self.term(end, ARROW);
                lhs = Syn::Arrow(Box::new(lhs), Box::new(rhs));
                continue;
            }
            if is_symbol(token, ".")
                && let Some(next) = self.token(self.pos + 1)
            {
                self.pos += 2;
                if next.is_identifier && next.after_dot {
                    for field in next.text.split('.') {
                        lhs = Syn::Field(Box::new(lhs), field.into());
                    }
                } else {
                    self.uncertain = true;
                    lhs = Syn::Unknown;
                }
                continue;
            }
            if token.atom != 0
                && !self.starts_argument(self.pos)
                && let Some(expanded) = self.notation(end, precedence, Some(&lhs))
            {
                lhs = expanded;
                continue;
            }
            if precedence <= LEAD && self.starts_argument(self.pos) {
                let mut args = Vec::new();
                while !self.ends(end) && self.starts_argument(self.pos) {
                    args.push(self.argument(end));
                }
                lhs = lhs.apply(args);
                continue;
            }
            return lhs;
        }
    }

    /// Whether the token at `index` can start an argument.
    fn starts_argument(&self, index: usize) -> bool {
        let Some(token) = self.token(index) else {
            return false;
        };
        if literal(token).is_some() {
            return true;
        }
        if token.is_identifier {
            if END_WORDS.contains(&&*token.text) || LEADING_WORDS.contains(&&*token.text) {
                return false;
            }
            return token.atom == 0
                || !self.has_notation(token.atom)
                || self.leading_notation_at(token.atom, MAX);
        }
        match &*token.text {
            "(" | "{" | "⟨" | "@" | "_" | "·" | "↑" | "⇑" | "↥" | "$" => true,
            "[" => false,
            _ => token.atom != 0 && self.leading_notation_at(token.atom, MAX),
        }
    }

    /// Whether some active notation starts with the atom.
    fn has_notation(&self, atom: u32) -> bool {
        let notations = &self.site.project.notations;
        notations
            .by_first_atom(atom)
            .any(|notation| self.site.is_active(notation))
    }

    /// Whether some active notation starts with the atom and can stand at `precedence`,
    /// and no active notation continues a term with it, as `-` in `a - b` does.
    fn leading_notation_at(&self, atom: u32, precedence: u32) -> bool {
        let notations = &self.site.project.notations;
        let mut active = notations
            .by_first_atom(atom)
            .filter(|notation| self.site.is_active(notation));
        let mut leading = false;
        for notation in active.by_ref() {
            if !notation.leading {
                return false;
            }
            leading |= notation.precedence.unwrap_or(MAX) >= precedence;
        }
        leading
    }

    /// Reads one argument: `(x := e)` or a term of the highest precedence.
    fn argument(&mut self, end: usize) -> SynArg<'a> {
        let token = &self.tokens[self.pos];
        if is_symbol(token, "(")
            && let (Some(name), Some(assign)) = (self.token(self.pos + 1), self.token(self.pos + 2))
            && name.is_identifier
            && is_symbol(assign, ":=")
        {
            let close = self.close_of(self.pos);
            self.pos += 3;
            let value = self.term(close, 0);
            self.pos = close + 1;
            return SynArg {
                name: Some(name.text.as_ref().into()),
                value,
            };
        }
        SynArg {
            name: None,
            value: self.term(end, MAX),
        }
    }

    /// Reads a term that starts at the current token.
    fn leading(&mut self, end: usize, precedence: u32) -> Syn<'a> {
        let token = &self.tokens[self.pos];
        if let Some(is_number) = literal(token) {
            self.pos += 1;
            return if is_number { Syn::Num } else { Syn::Lit };
        }
        if let Some(binder) = self.arrow_binder(end) {
            return binder;
        }
        // Mathlib's `Type*`, `Sort*` and `Category*` give their word a universe of its own:
        // unless a notation reads the atom, the word is read and the `*` after it skipped.
        let starred = token.covers == 2
            && self
                .token(self.pos + 1)
                .is_some_and(|word| word.is_identifier)
            && self
                .token(self.pos + 2)
                .is_some_and(|star| is_symbol(star, "*"));
        if starred {
            let (start, uncertain) = (self.pos, self.uncertain);
            let expanded = self.notation(end, precedence, None);
            if let Some(expanded) = expanded.filter(|syn| !matches!(syn, Syn::Unknown)) {
                return expanded;
            }
            self.pos = start + 1;
            self.uncertain = uncertain;
            if matches!(&*self.tokens[self.pos].text, "Type" | "Sort") {
                return self.word(end, precedence);
            }
            let word = self.word(end, MAX);
            self.pos += 1;
            return word;
        }
        if token.is_identifier {
            return self.word(end, precedence);
        }
        match &*token.text {
            "(" => self.parenthesized(),
            "{" => self.braced(),
            "⟨" | "[" => {
                self.pos = self.close_of(self.pos) + 1;
                self.uncertain = true;
                Syn::Unknown
            }
            "@" => {
                self.pos += 1;
                let inner = self.term(end, MAX);
                Syn::Explicit(Box::new(inner))
            }
            "↑" | "⇑" | "↥" => {
                let text = token.text.clone();
                self.pos += 1;
                let inner = Box::new(self.term(end, MAX));
                match &*text {
                    "↑" => Syn::Coe(inner),
                    "⇑" => Syn::CoeFun(inner),
                    _ => Syn::CoeSort(inner),
                }
            }
            "∀" | "Π" => {
                self.pos += 1;
                self.quantifier(end, false)
            }
            "∃" => {
                self.pos += 1;
                self.quantifier(end, true)
            }
            "_" => {
                self.pos += 1;
                Syn::Placeholder
            }
            "·" => {
                self.pos += 1;
                match self.cdots.is_some() {
                    true => {
                        let local = self.bind("", Binder::Explicit, None);
                        if let Some(cdots) = &mut self.cdots {
                            cdots.push(local);
                        }
                        Syn::Local(local)
                    }
                    false => {
                        self.uncertain = true;
                        Syn::Unknown
                    }
                }
            }
            "$" => {
                self.pos += 1;
                match self.token(self.pos).filter(|token| token.is_identifier) {
                    Some(name) => {
                        self.pos += 1;
                        let hole = self.holes.iter().position(|hole| **hole == *name.text);
                        hole.map_or(Syn::Unknown, |hole| Syn::Hole(hole as u32))
                    }
                    None => Syn::Unknown,
                }
            }
            _ => {
                if token.atom != 0
                    && let Some(expanded) = self.notation(end, precedence, None)
                {
                    return expanded;
                }
                self.uncertain = true;
                self.pos += 1;
                Syn::Unknown
            }
        }
    }

    /// Reads a word: a keyword, a local, a hole, a constant or a notation.
    fn word(&mut self, end: usize, precedence: u32) -> Syn<'a> {
        let token = &self.tokens[self.pos];
        let text: &str = &token.text;
        match text {
            "Prop" => {
                self.pos += 1;
                return Syn::Sort(0);
            }
            "Type" | "Sort" => {
                self.pos += 1;
                let level = self.level(precedence);
                return Syn::Sort(match (text, level) {
                    ("Type", _) => 1,
                    (_, Some(true)) => 1,
                    _ => 2,
                });
            }
            "fun" | "λ" => {
                self.pos += 1;
                return self.lambda(end);
            }
            "forall" => {
                self.pos += 1;
                return self.quantifier(end, false);
            }
            "_" => {
                self.pos += 1;
                return Syn::Placeholder;
            }
            _ => {}
        }
        if LEADING_WORDS.contains(&text) {
            self.pos = end;
            self.uncertain = true;
            return Syn::Unknown;
        }
        if OPERATOR_ELABORATORS.contains(&text)
            && self.token(self.pos + 1).is_some_and(|t| is_symbol(t, "%"))
        {
            self.pos += 2;
            return self.term(end, MAX);
        }
        if token.atom != 0
            && let Some(expanded) = self.notation(end, precedence, None)
        {
            return expanded;
        }
        self.pos += 1;
        self.skip_universes();
        let (first, rest) = text.split_once('.').unwrap_or((text, ""));
        let found = self.scope.iter().rev().find(|(name, _)| **name == *first);
        if let Some(&(_, local)) = found {
            return fields(Syn::Local(local), rest);
        }
        if let Some(hole) = self.holes.iter().position(|hole| **hole == *text) {
            return Syn::Hole(hole as u32);
        }
        match self.naming.resolve(self.site, text) {
            Some((name, rest)) => fields(Syn::Const(name), rest),
            None => {
                self.uncertain = true;
                Syn::Unknown
            }
        }
    }

    /// Skips universe arguments `.{u, v}`.
    fn skip_universes(&mut self) {
        if self.token(self.pos).is_some_and(|t| is_symbol(t, ".{")) {
            self.pos = self.close_of(self.pos) + 1;
        }
    }

    /// Skips the level after `Type` or `Sort`; for `Sort`, says whether it is a successor,
    /// which makes the sort a `Type`. As an argument, the sort takes no level.
    fn level(&mut self, precedence: u32) -> Option<bool> {
        let token = self.token(self.pos)?;
        if precedence > LEAD {
            return None;
        }
        if is_symbol(token, "*") || is_symbol(token, "_") || is_word(token, "_") {
            self.pos += 1;
            return Some(false);
        }
        if literal(token) == Some(true) {
            self.pos += 1;
            return Some(token.text != "0");
        }
        let is_level_word = |token: &Token<'_>| {
            token.is_identifier
                && !token.text.contains('.')
                && !END_WORDS.contains(&&*token.text)
                && !LEADING_WORDS.contains(&&*token.text)
        };
        // `Type max u v` takes the levels after `max` without parentheses.
        if is_word(token, "max") || is_word(token, "imax") {
            self.pos += 1;
            while let Some(next) = self.token(self.pos) {
                if is_level_word(next) || literal(next) == Some(true) {
                    self.pos += 1;
                } else if is_symbol(next, "(") {
                    self.pos = self.close_of(self.pos) + 1;
                } else {
                    break;
                }
            }
            return Some(false);
        }
        if is_level_word(token) {
            self.pos += 1;
            return Some(false);
        }
        if is_symbol(token, "(") {
            let close = self.close_of(self.pos);
            let first = self.token(self.pos + 1);
            let is_level = first.is_some_and(|t| {
                is_word(t, "max")
                    || is_word(t, "imax")
                    || self.token(self.pos + 2).is_some_and(|t| is_symbol(t, "+"))
            });
            if is_level {
                let successor = (self.pos..close).any(|i| is_symbol(&self.tokens[i], "+"));
                self.pos = close + 1;
                return Some(successor);
            }
        }
        None
    }

    /// Reads `(x : α) → β`, `{x : α} → β`, `[C α] → β` or `⦃x⦄ → β` if it is there.
    fn arrow_binder(&mut self, end: usize) -> Option<Syn<'a>> {
        let token = self.token(self.pos)?;
        let binder = Binder::of_bracket(&token.text).filter(|_| !token.is_identifier)?;
        let close = self.close_of(self.pos);
        let after = self.token(close + 1)?;
        if close + 1 >= end || !(is_symbol(after, "→") || is_symbol(after, "->")) {
            return None;
        }
        let colon = self.top_level(self.pos + 1, close, |t| is_symbol(t, ":"));
        let names_only = |start: usize, stop: usize| {
            start < stop
                && self.tokens[start..stop]
                    .iter()
                    .all(|t| t.is_identifier || is_symbol(t, "_"))
        };
        let is_binder = match (binder, colon) {
            (Binder::Instance, _) => true,
            (_, Some(colon)) => names_only(self.pos + 1, colon),
            _ => false,
        };
        if !is_binder {
            return None;
        }
        let depth = self.scope.len();
        let locals = self.binder_group();
        self.pos += 1;
        let body = self.term(end, ARROW);
        self.unbind(depth);
        Some(pis(&locals, body))
    }

    /// Reads a bracketed binder at the current token, binds its locals and returns them.
    pub fn binder_group(&mut self) -> Vec<u32> {
        let open = self.pos;
        let close = self.close_of(open);
        self.pos = close + 1;
        let Some(binder) = Binder::of_bracket(&self.tokens[open].text) else {
            return Vec::new();
        };
        // `{{x}}` is a strict implicit binder.
        let (open, close, binder) = match self.token(open + 1) {
            Some(inner) if binder == Binder::Implicit && is_symbol(inner, "{") => {
                (open + 1, self.close_of(open + 1), Binder::Strict)
            }
            _ => (open, close, binder),
        };
        let colon = self.top_level(open + 1, close, |t| is_symbol(t, ":"));
        let names_end = colon.unwrap_or(close);
        let ty = match colon {
            Some(colon) => {
                let value = self.top_level(colon + 1, close, |t| is_symbol(t, ":="));
                let saved = self.pos;
                self.pos = colon + 1;
                let ty = self.span(value.unwrap_or(close));
                self.pos = saved;
                Some(ty)
            }
            None if binder == Binder::Instance => {
                let saved = self.pos;
                self.pos = open + 1;
                let ty = self.span(close);
                self.pos = saved;
                return vec![self.bind("", binder, Some(ty))];
            }
            None => None,
        };
        let names: Vec<&str> = self.tokens[open + 1..names_end]
            .iter()
            .filter(|t| t.is_identifier || is_symbol(t, "_"))
            .map(|t| &*t.text)
            .collect();
        if names.is_empty() && binder == Binder::Instance {
            return vec![self.bind("", binder, ty)];
        }
        names
            .into_iter()
            .map(|name| self.bind(name, binder, ty.clone()))
            .collect()
    }

    /// Reads binders up to one of `ends`: bracketed groups, or names with an optional type.
    /// Returns the locals, and a binder predicate such as `∈ s` per local if one is written.
    fn binders(&mut self, end: usize, ends: &[&str]) -> (Vec<u32>, Option<Vec<Syn<'a>>>) {
        let mut locals = Vec::new();
        let mut names: Vec<&'r str> = Vec::new();
        while self.pos < end {
            let token = &self.tokens[self.pos];
            if ends.iter().any(|e| is_symbol(token, e)) {
                break;
            }
            if !token.is_identifier && Binder::of_bracket(&token.text).is_some() {
                locals.extend(self.binder_group());
                continue;
            }
            if token.is_identifier || is_symbol(token, "_") {
                names.push(&token.text);
                self.pos += 1;
                continue;
            }
            if is_symbol(token, ":") {
                self.pos += 1;
                self.stops.extend(ends.iter().map(|e| e.to_string()));
                let ty = self.term(end, 0);
                self.stops.truncate(self.stops.len() - ends.len());
                for name in names.drain(..) {
                    locals.push(self.bind(name, Binder::Explicit, Some(ty.clone())));
                }
                continue;
            }
            // A binder predicate such as `x ∈ s`.
            let bound: Vec<u32> = names
                .drain(..)
                .map(|name| self.bind(name, Binder::Explicit, None))
                .collect();
            self.stops.extend(ends.iter().map(|e| e.to_string()));
            let predicates = bound
                .iter()
                .map(|local| {
                    let saved = self.pos;
                    let predicate = self.trailing(Syn::Local(*local), end, 0);
                    if *local != *bound.last().unwrap_or(local) {
                        self.pos = saved;
                    }
                    predicate
                })
                .collect();
            self.stops.truncate(self.stops.len() - ends.len());
            locals.extend(bound);
            return (locals, Some(predicates));
        }
        for name in names {
            locals.push(self.bind(name, Binder::Explicit, None));
        }
        (locals, None)
    }

    /// Reads the binders of a signature from the current token, and its type after `:`.
    pub fn header(&mut self, end: usize) -> (Vec<u32>, Option<Syn<'a>>) {
        let mut params = Vec::new();
        while let Some(token) = self.peek().filter(|_| self.pos < end) {
            if !token.is_identifier && Binder::of_bracket(&token.text).is_some() {
                params.extend(self.binder_group());
            } else if token.is_identifier && !HEAD_ENDS.contains(&&*token.text) {
                let name = token.text.to_string();
                self.pos += 1;
                params.push(self.bind(&name, Binder::Explicit, None));
            } else {
                break;
            }
        }
        let has_type = self
            .peek()
            .is_some_and(|t| !t.is_identifier && t.text == ":");
        if !has_type {
            return (params, None);
        }
        self.pos += 1;
        (params, Some(self.span(end)))
    }

    /// Reads `∀ x y, p` or `∃ x, p` after the quantifier.
    fn quantifier(&mut self, end: usize, exists: bool) -> Syn<'a> {
        let depth = self.scope.len();
        let (locals, predicates) = self.binders(end, &[","]);
        if !self.token(self.pos).is_some_and(|t| is_symbol(t, ",")) {
            self.unbind(depth);
            self.uncertain = true;
            return Syn::Unknown;
        }
        self.pos += 1;
        let mut body = self.term(end, 0);
        self.unbind(depth);
        if let Some(predicates) = predicates {
            for predicate in predicates.into_iter().rev() {
                body = match exists {
                    true => self
                        .constant("And")
                        .apply(vec![positional(predicate), positional(body)]),
                    false => Syn::Arrow(Box::new(predicate), Box::new(body)),
                };
            }
        }
        match exists {
            true => locals.iter().rev().fold(body, |body, local| {
                let lambda = Syn::Lam(*local, Box::new(body));
                self.constant("Exists").apply(vec![positional(lambda)])
            }),
            false => pis(&locals, body),
        }
    }

    /// Reads `fun x => e` after the keyword.
    fn lambda(&mut self, end: usize) -> Syn<'a> {
        let depth = self.scope.len();
        let (locals, predicates) = self.binders(end, &["=>", "↦"]);
        let arrow = self
            .token(self.pos)
            .is_some_and(|t| is_symbol(t, "=>") || is_symbol(t, "↦"));
        if !arrow || predicates.is_some() || locals.is_empty() {
            self.unbind(depth);
            self.uncertain = true;
            self.pos = end;
            return Syn::Unknown;
        }
        self.pos += 1;
        let body = self.term(end, 0);
        self.unbind(depth);
        locals
            .iter()
            .rev()
            .fold(body, |body, local| Syn::Lam(*local, Box::new(body)))
    }

    /// A constant by its full name, or unknown.
    fn constant(&mut self, name: &str) -> Syn<'a> {
        match self.naming.constant(name) {
            Some(name) => Syn::Const(name),
            None => {
                self.uncertain = true;
                Syn::Unknown
            }
        }
    }

    /// Reads a parenthesized term: `(e)`, `(e : T)`, a section `(· + 1)` or a tuple.
    fn parenthesized(&mut self) -> Syn<'a> {
        let open = self.pos;
        let close = self.close_of(open);
        self.pos = close + 1;
        if open + 1 >= close {
            self.uncertain = true;
            return Syn::Unknown;
        }
        let only = |text: &str| close == open + 2 && self.tokens[open + 1].text == text;
        if only("↑") || only("⇑") || only("↥") {
            self.uncertain = true;
            return Syn::Unknown;
        }
        let saved_stops = std::mem::take(&mut self.stops);
        let mut has_cdot = false;
        let mut index = open + 1;
        while index < close {
            let token = &self.tokens[index];
            if is_symbol(token, "·") {
                has_cdot = true;
                break;
            }
            index = match is_symbol(token, "(") {
                true => self.close_of(index) + 1,
                false => index + 1,
            };
        }
        let saved_cdots = std::mem::replace(&mut self.cdots, has_cdot.then(Vec::new));
        // In `(∀ i, f i)` or `(∃ x : α, p x)` the comma and colon belong to the binder, and
        // in `(if h : p then a else b)` to the term.
        let first = &self.tokens[open + 1];
        let binder = BINDER_HEADS.contains(&&*first.text)
            || (first.is_identifier
                && ["if", "let", "have", "show", "match"].contains(&&*first.text));
        let (comma, colon) = match binder {
            true => (None, None),
            false => (
                self.top_level(open + 1, close, |t| is_symbol(t, ",")),
                self.top_level(open + 1, close, |t| is_symbol(t, ":")),
            ),
        };
        self.pos = open + 1;
        let syn = if comma.is_some() {
            self.uncertain = true;
            Syn::Unknown
        } else if let Some(colon) = colon {
            let inner = self.span(colon);
            self.pos = colon + 1;
            match self.pos >= close {
                true => inner,
                false => {
                    let ty = self.term(close, 0);
                    Syn::Ascribe(Box::new(inner), Box::new(ty))
                }
            }
        } else {
            self.term(close, 0)
        };
        // A term read only in part stands for something else.
        let syn = match comma.is_none() && self.pos != close {
            true => {
                self.uncertain = true;
                Syn::Unknown
            }
            false => syn,
        };
        self.pos = close + 1;
        self.stops = saved_stops;
        let cdots = std::mem::replace(&mut self.cdots, saved_cdots).unwrap_or_default();
        cdots
            .iter()
            .rev()
            .fold(syn, |body, local| Syn::Lam(*local, Box::new(body)))
    }

    /// Reads `{x // p}` or `{x | p}`; other braces are unknown.
    fn braced(&mut self) -> Syn<'a> {
        let open = self.pos;
        let close = self.close_of(open);
        let saved_stops = std::mem::take(&mut self.stops);
        let separator =
            self.top_level(open + 1, close, |t| is_symbol(t, "//") || is_symbol(t, "|"));
        let result = match separator {
            Some(separator) => {
                let is_subtype = is_symbol(&self.tokens[separator], "//");
                self.pos = open + 1;
                let depth = self.scope.len();
                let ends: &[&str] = if is_subtype { &["//"] } else { &["|"] };
                let (locals, predicates) = self.binders(separator, ends);
                self.pos = separator + 1;
                let mut body = self.term(close, 0);
                self.unbind(depth);
                if let Some(predicates) = predicates {
                    for predicate in predicates.into_iter().rev() {
                        let and = self.constant("And");
                        body = and.apply(vec![positional(predicate), positional(body)]);
                    }
                }
                match (locals.as_slice(), is_subtype) {
                    ([local], true) => {
                        let lambda = Syn::Lam(*local, Box::new(body));
                        self.constant("Subtype").apply(vec![positional(lambda)])
                    }
                    ([local], false) => {
                        let lambda = Syn::Lam(*local, Box::new(body));
                        self.constant("setOf").apply(vec![positional(lambda)])
                    }
                    _ => {
                        self.uncertain = true;
                        Syn::Unknown
                    }
                }
            }
            None => {
                self.uncertain = true;
                Syn::Unknown
            }
        };
        self.stops = saved_stops;
        self.pos = close + 1;
        result
    }

    /// Reads the notation whose first atom is the current token, if one fits. `lhs` is the
    /// term before it for a notation that starts with a hole.
    fn notation(&mut self, end: usize, precedence: u32, lhs: Option<&Syn<'a>>) -> Option<Syn<'a>> {
        if self.depth > MAX_TEMPLATE_DEPTH {
            self.uncertain = true;
            return None;
        }
        let atom = self.tokens[self.pos].atom;
        let leading = lhs.is_none();
        let notations = &self.site.project.notations;
        let mut candidates: Vec<&Notation<'a>> = notations
            .by_first_atom(atom)
            .filter(|n| n.leading == leading && self.site.is_active(n))
            .collect();
        let highest = candidates.iter().map(|n| n.priority).max()?;
        candidates.retain(|n| n.priority == highest);
        let start = self.pos;
        let uncertain = std::mem::replace(&mut self.uncertain, false);
        // The longest match wins; a notation is preferred to a macro for the same text.
        let mut best: Option<(usize, bool, bool, Syn<'a>)> = None;
        let mut ambiguous = false;
        let mut known = false;
        for notation in candidates {
            let Some(template) = self.naming.template(notation, atom, self.depth) else {
                continue;
            };
            known = true;
            if template.precedence < precedence {
                continue;
            }
            self.pos = start;
            self.uncertain = false;
            let Some(syn) = self.expand(&template, end, lhs) else {
                continue;
            };
            let better = match &best {
                None => true,
                Some((pos, is_macro, _, _)) => {
                    self.pos > *pos || (self.pos == *pos && *is_macro && !template.is_macro)
                }
            };
            // Two notations that read the same text differently are a choice that Lean
            // settles by elaborating both.
            let tie = best.as_ref().is_some_and(|(pos, is_macro, _, other)| {
                self.pos == *pos
                    && *is_macro == template.is_macro
                    && format!("{other:?}") != format!("{syn:?}")
            });
            if better {
                best = Some((self.pos, template.is_macro, self.uncertain, syn));
                ambiguous = false;
            } else if tie {
                ambiguous = true;
            }
        }
        match best {
            Some((pos, _, was_uncertain, syn)) => {
                self.pos = pos;
                self.uncertain = uncertain || was_uncertain || ambiguous;
                Some(syn)
            }
            None => {
                self.pos = start;
                self.uncertain = true;
                if leading && !known {
                    // A notation that cannot be read takes the rest of the term.
                    self.pos = end;
                    return Some(Syn::Unknown);
                }
                None
            }
        }
    }

    /// Matches a template's pattern at the current token and returns its expansion.
    fn expand(
        &mut self,
        template: &Template<'a>,
        end: usize,
        lhs: Option<&Syn<'a>>,
    ) -> Option<Syn<'a>> {
        let mut args = Vec::new();
        for (index, part) in template.parts.iter().enumerate() {
            match part {
                TemplatePart::Hole(_) if index == 0 => args.push(lhs?.clone()),
                TemplatePart::Hole(precedence) => {
                    let stop = match template.parts.get(index + 1) {
                        Some(TemplatePart::Atom(texts)) => texts.first().cloned(),
                        _ => None,
                    };
                    let pushed = stop.is_some();
                    self.stops.extend(stop);
                    let before = self.pos;
                    let arg = self.term(end, *precedence);
                    if pushed {
                        self.stops.pop();
                    }
                    if self.pos == before {
                        return None;
                    }
                    args.push(arg);
                }
                TemplatePart::Atom(texts) => {
                    // An atom such as `ℝ≥0` comes before the tokens it covers.
                    let covering = self
                        .tokens
                        .get(self.pos)
                        .filter(|t| t.covers > 0 && self.pos < end);
                    if let Some(token) = covering
                        && *token.text == texts.concat()
                    {
                        self.pos += 1 + token.covers as usize;
                        continue;
                    }
                    for text in texts {
                        let matches = self.pos < end && *self.tokens[self.pos].text == **text;
                        if !matches {
                            return None;
                        }
                        self.pos += 1;
                    }
                }
            }
        }
        let base = self.arena.len() as u32;
        for local in &template.arena {
            let ty = local.ty.as_ref().map(|ty| ty.substitute(&args, base));
            self.arena.push(LocalInfo {
                name: local.name.clone(),
                binder: local.binder,
                ty,
            });
        }
        Some(template.body.substitute(&args, base))
    }
}

/// `head.f.g` for the fields `f.g`.
fn fields<'a>(head: Syn<'a>, rest: &str) -> Syn<'a> {
    rest.split('.')
        .filter(|field| !field.is_empty())
        .fold(head, |term, field| Syn::Field(Box::new(term), field.into()))
}

fn positional(value: Syn<'_>) -> SynArg<'_> {
    SynArg { name: None, value }
}

/// Binds locals around a body with one `Π` each.
fn pis<'a>(locals: &[u32], body: Syn<'a>) -> Syn<'a> {
    locals
        .iter()
        .rev()
        .fold(body, |body, local| Syn::Pi(*local, Box::new(body)))
}

/// The precedence that a word such as `max` stands for.
fn precedence_word(text: &str) -> Option<u32> {
    match text {
        "max" => Some(MAX),
        "arg" => Some(MAX - 1),
        "lead" => Some(LEAD),
        "min" => Some(10),
        "min1" => Some(11),
        _ => text.parse().ok(),
    }
}

/// The texts of the tokens that an atom is read as: brackets at its ends are tokens of
/// their own, and so is its core if it is read whole.
fn atom_tokens(text: &str, atoms: &super::notation::Atoms) -> Vec<String> {
    let core = atoms.number(text).map(|number| atoms.core(number));
    let Some(core) = core.filter(|core| !core.is_empty() && text.contains(*core)) else {
        return single_tokens(text);
    };
    let start = text.find(core).unwrap_or(0);
    let mut tokens = single_tokens(&text[..start]);
    if tokenize_terms(core.as_bytes(), &mut Vec::new(), atoms).len() <= 1 || core == text {
        tokens.push(core.to_string());
    } else {
        tokens.extend(single_tokens(core));
    }
    tokens.extend(single_tokens(&text[start + core.len()..]));
    tokens
}

/// The tokens of a text without notation atoms.
fn single_tokens(text: &str) -> Vec<String> {
    let tokens = super::tokens::tokenize(text.as_bytes());
    tokens
        .into_iter()
        .map(|token| token.text.into_owned())
        .collect()
}

impl<'n, 'a> Naming<'n, 'a> {
    /// Reads the template of the pattern of `notation` that starts with `atom`.
    pub fn read_template(
        &self,
        notation: &Notation<'a>,
        atom: u32,
        depth: u32,
    ) -> Option<Template<'a>> {
        let project = self.project;
        let file = &project.files[notation.file as usize];
        let first_atom = |pattern: &Vec<Part>| {
            pattern.iter().find_map(|part| match part {
                Part::Atom(text) => project.atoms.number(text),
                Part::Hole => None,
            })
        };
        let written = file.notations.iter().find(|written| {
            written.offset == notation.offset
                && written.patterns.iter().any(|p| first_atom(p) == Some(atom))
        })?;
        if written.binds || written.hides_binders || written.is_opaque {
            return None;
        }
        let pattern = written
            .patterns
            .iter()
            .find(|p| first_atom(p) == Some(atom))?;
        let source = file.file.source;
        let commands = &file.file.parsed.commands;
        let at = commands.partition_point(|command| command.range.start < written.offset);
        let command = commands
            .get(at)
            .filter(|c| c.range.start == written.offset)?;
        let keyword = std::str::from_utf8(super::slice(source, command.head)).ok()?;
        let holes = pattern
            .iter()
            .filter(|part| matches!(part, Part::Hole))
            .count();
        let short = matches!(
            keyword,
            "infixl" | "infixr" | "infix" | "prefix" | "postfix"
        );
        let leading = matches!(pattern.first(), Some(Part::Atom(_)));
        let precedence = written
            .precedence
            .unwrap_or(if leading { MAX } else { LEAD });
        let names: Vec<Box<str>> = match short {
            true if written.bound.is_empty() => Vec::new(),
            false if written.bound.len() == holes => written
                .bound
                .iter()
                .map(|name| name.as_str().into())
                .collect(),
            _ => return None,
        };
        let expansion = match written.expansions.as_slice() {
            [span] => *span,
            _ => return None,
        };
        // Hole precedences: for a short form from its associativity, otherwise as written
        // after the hole's name.
        let hole_precedences: Vec<u32> = if short {
            let (left, right) = match keyword {
                "infixl" => (precedence, precedence + 1),
                "infixr" => (precedence + 1, precedence),
                "prefix" | "postfix" => (precedence, precedence),
                _ => (precedence + 1, precedence + 1),
            };
            match holes {
                2 => vec![left, right],
                _ => vec![right; holes],
            }
        } else {
            let text = super::slice(source, command.range);
            let mut lexed = Vec::new();
            lexer::lex(text, &mut lexed);
            let written_precedence = |name: &str| {
                let index = lexed
                    .iter()
                    .position(|t| t.kind == Kind::Ident && t.text(text) == name.as_bytes())?;
                let colon = lexed
                    .get(index + 1)
                    .filter(|t| t.kind == Kind::Colon && t.start == lexed[index].end)?;
                let value = lexed.get(index + 2).filter(|t| t.start == colon.end)?;
                precedence_word(std::str::from_utf8(value.text(text)).ok()?)
            };
            names
                .iter()
                .map(|name| written_precedence(name).unwrap_or(0))
                .collect()
        };
        let mut parts = Vec::new();
        let mut hole = 0;
        for part in pattern {
            match part {
                Part::Atom(text) => {
                    parts.push(TemplatePart::Atom(atom_tokens(text, &project.atoms)))
                }
                Part::Hole => {
                    parts.push(TemplatePart::Hole(
                        hole_precedences.get(hole).copied().unwrap_or(0),
                    ));
                    hole += 1;
                }
            }
        }
        let mut place = project.place(notation.file, written.offset, None);
        if let Some(namespace) = &written.namespace {
            let names = project.table.namespace(namespace);
            place.namespaces = names.into_iter().chain(place.namespaces).collect();
        }
        let opened = project.table.open_namespaces(&place.scope.opened);
        let activated = project.activated(&project.notations, &place.scope.opened);
        let mut site = project.site(&place, &opened, &activated, None);
        site.names.position = None;
        let tokens = tokenize_terms(
            super::slice(source, expansion),
            &mut Vec::new(),
            &project.atoms,
        );
        let mut reader = Reader::new(self, &site, &tokens, &names, depth + 1);
        let mut body = reader.term(tokens.len(), 0);
        if reader.uncertain || reader.pos != tokens.len() {
            return None;
        }
        if short {
            let args = (0..holes as u32).map(|index| positional(Syn::Hole(index)));
            body = body.apply(args.collect());
        }
        Some(Template {
            parts,
            body,
            arena: reader.arena,
            precedence,
            is_macro: written.is_macro,
        })
    }

    /// The template of a notation, read once.
    pub fn template(
        &self,
        notation: &Notation<'a>,
        atom: u32,
        depth: u32,
    ) -> Option<Arc<Template<'a>>> {
        let key = (notation.file, notation.offset, atom);
        if let Some(known) = self.templates.lock().ok()?.get(&key) {
            return known.clone();
        }
        let template = self.read_template(notation, atom, depth).map(Arc::new);
        self.templates.lock().ok()?.insert(key, template.clone());
        template
    }
}
