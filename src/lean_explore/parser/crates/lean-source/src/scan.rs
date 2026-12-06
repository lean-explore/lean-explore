//! Command segmentation and declaration extraction.
//!
//! The scanner works on the token stream in two passes. The first pass splits the file into
//! commands. A command starts at a keyword that cannot occur inside a term (`theorem`, `def`,
//! `namespace`, `attribute`, ...) at bracket depth zero, at the doc comment, attributes and
//! modifiers in front of such a keyword, after the `in` of an `open ... in` style prefix, or at a
//! keyword or unknown command that begins a line at command indentation after a complete term.
//! The second pass reads each command: it tracks `namespace`, `section` and `end`, and for a
//! declaration it records the modifiers, the name, and the spans of the signature, type and
//! body, together with the nested declarations that the source names (structure fields,
//! constructors, `where` declarations) and those whose names Lean derives deterministically
//! (parent projections, default constructors).

#![allow(clippy::needless_range_loop)] // Token ranges read clearer as index loops.

use crate::keywords::{DeclKw, Kw, Modifier, ScopeKw, classify, expects_more, is_tactic_word};
use crate::lexer::{Kind, Token, lex};

/// Searchers for `where` and `rec`, built once.
fn finders() -> &'static (
    memchr::memmem::Finder<'static>,
    memchr::memmem::Finder<'static>,
) {
    static F: std::sync::OnceLock<(
        memchr::memmem::Finder<'static>,
        memchr::memmem::Finder<'static>,
    )> = std::sync::OnceLock::new();
    F.get_or_init(|| {
        (
            memchr::memmem::Finder::new(b"where"),
            memchr::memmem::Finder::new(b"rec"),
        )
    })
}

/// Byte span `[start, end)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    #[inline]
    pub fn new(start: u32, end: u32) -> Self {
        Span { start, end }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclKind {
    Theorem,
    Lemma,
    Def,
    Abbrev,
    Opaque,
    Axiom,
    Example,
    Instance,
    Structure,
    Class,
    ClassInductive,
    ClassAbbrev,
    Inductive,
    Coinductive,
    IrreducibleDef,
    Alias,
    ProofWanted,
    Initialize,
    RegisterOption,
    Syntax,
    Notation,
    Macro,
    Elab,
    Simproc,
    /// A constructor written in an `inductive` or after `::` in a `structure`.
    Constructor,
    /// A structure field, which Lean turns into a projection.
    Field,
    /// A `where` declaration of a definition (`foo.go`).
    WhereDecl,
    /// `toParent` projection of a structure, named by Lean from the `extends` clause.
    ParentProjection,
    /// A `let rec` declaration inside a value (`foo.go`).
    LetRec,
    /// `declare_config_elab`.
    ConfigElab,
    UnifHint,
    SyntaxCategory,
}

impl DeclKind {
    pub fn as_str(self) -> &'static str {
        use DeclKind::*;
        match self {
            Theorem => "theorem",
            Lemma => "lemma",
            Def => "def",
            Abbrev => "abbrev",
            Opaque => "opaque",
            Axiom => "axiom",
            Example => "example",
            Instance => "instance",
            Structure => "structure",
            Class => "class",
            ClassInductive => "class_inductive",
            ClassAbbrev => "class_abbrev",
            Inductive => "inductive",
            Coinductive => "coinductive",
            IrreducibleDef => "irreducible_def",
            Alias => "alias",
            ProofWanted => "proof_wanted",
            Initialize => "initialize",
            RegisterOption => "register_option",
            Syntax => "syntax",
            Notation => "notation",
            Macro => "macro",
            Elab => "elab",
            Simproc => "simproc",
            Constructor => "constructor",
            Field => "field",
            WhereDecl => "where_decl",
            ParentProjection => "parent_projection",
            LetRec => "let_rec",
            ConfigElab => "config_elab",
            UnifHint => "unif_hint",
            SyntaxCategory => "syntax_category",
        }
    }

    /// True if the declaration creates no constant (`example`, `proof_wanted`).
    pub fn is_virtual(self) -> bool {
        matches!(self, DeclKind::Example | DeclKind::ProofWanted)
    }

    /// Every kind.
    pub const ALL: [DeclKind; 32] = {
        use DeclKind::*;
        [
            Theorem,
            Lemma,
            Def,
            Abbrev,
            Opaque,
            Axiom,
            Example,
            Instance,
            Structure,
            Class,
            ClassInductive,
            ClassAbbrev,
            Inductive,
            Coinductive,
            IrreducibleDef,
            Alias,
            ProofWanted,
            Initialize,
            RegisterOption,
            Syntax,
            Notation,
            Macro,
            Elab,
            Simproc,
            Constructor,
            Field,
            WhereDecl,
            ParentProjection,
            LetRec,
            ConfigElab,
            UnifHint,
            SyntaxCategory,
        ]
    };

    /// The kind that [`DeclKind::as_str`] names `name`.
    pub fn from_name(name: &str) -> Option<DeclKind> {
        DeclKind::ALL.into_iter().find(|kind| kind.as_str() == name)
    }
}

/// One attribute instance inside `@[...]`.
#[derive(Clone, Copy, Debug)]
pub struct Attr {
    /// The whole attribute instance, e.g. `to_additive (attr := simp)`.
    pub span: Span,
    /// The attribute name, e.g. `to_additive`.
    pub name: Span,
    /// Token indices of the instance, `[first, end)`.
    pub toks: (u32, u32),
}

#[derive(Clone, Debug)]
pub struct Decl {
    pub kind: DeclKind,
    /// Fully qualified name, without the `_private` prefix Lean adds to private names.
    pub name: Option<String>,
    /// True if Lean derives the name (parent projections, default constructors).
    pub generated: bool,
    /// The whole declaration, modifiers included: Lean's `DeclarationRanges.range`.
    pub range: Span,
    /// The name as written, or the keyword when there is none: Lean's `selectionRange`.
    pub selection: Span,
    /// The declaration keyword.
    pub keyword: Span,
    /// From the keyword to the end of the signature (binders and type).
    pub signature: Span,
    /// The type after the top-level `:`.
    pub type_: Option<Span>,
    /// The value, proof, fields or constructors, from `:=`, `|` or `where`.
    pub body: Option<Span>,
    pub doc: Option<Span>,
    /// Index range into `Parsed::attrs`.
    pub attrs: (u32, u32),
    /// Bit set of `Modifier::bit`.
    pub modifiers: u16,
    /// Index of the enclosing declaration for nested declarations.
    pub parent: Option<u32>,
    /// The attribute that generates this declaration (`to_additive`, `simps`, `ext`, ...).
    pub origin: Option<Span>,
    /// True if the name comes from a naming rule that may differ from Lean's result.
    pub approximate: bool,
    /// True if an approximate name rests on a guess that is often wrong.
    pub low_confidence: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandKind {
    Declaration,
    Namespace,
    Section,
    End,
    Mutual,
    Open,
    Variable,
    Universe,
    SetOption,
    Attribute,
    Import,
    Module,
    ModuleDoc,
    Hash,
    Other,
}

impl CommandKind {
    pub fn as_str(self) -> &'static str {
        use CommandKind::*;
        match self {
            Declaration => "declaration",
            Namespace => "namespace",
            Section => "section",
            End => "end",
            Mutual => "mutual",
            Open => "open",
            Variable => "variable",
            Universe => "universe",
            SetOption => "set_option",
            Attribute => "attribute",
            Import => "import",
            Module => "module",
            ModuleDoc => "module_doc",
            Hash => "hash",
            Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Command {
    pub kind: CommandKind,
    pub range: Span,
    /// The keyword that determines the command.
    pub head: Span,
    /// Byte length of the namespace prefix in effect, into `Parsed::namespaces`.
    pub namespace: u32,
}

/// Fields visible on a structure, including inherited defaults written without a type.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StructureInfo {
    pub fields: std::collections::HashSet<String>,
    pub parents: Vec<String>,
    pub namespace: String,
    pub unknown_parents: bool,
}

/// Explicit projection naming configured by `initialize_simps_projections`.
#[derive(Clone, Debug, Default)]
pub struct SimpsProjectionConfig {
    pub target: String,
    pub namespace: String,
    pub prefixes: std::collections::HashSet<String>,
}

/// Result of parsing one file.
#[derive(Clone, Debug, Default)]
pub struct Parsed {
    pub decls: Vec<Decl>,
    pub commands: Vec<Command>,
    pub attrs: Vec<Attr>,
    /// Namespaces in effect at each command, deduplicated.
    pub namespaces: Vec<String>,
    /// Translations this file registers: `(0 for to_additive or 1 for to_dual, source, target)`.
    pub translations: Vec<(u8, String, String)>,
    /// Structure fields and parents used to resolve inherited field defaults.
    pub structures: std::collections::HashMap<String, StructureInfo>,
    /// An untyped field under `extends` may need another file's structure declarations.
    pub needs_structure_context: bool,
    /// Projection naming rules written in this file.
    pub simps_projections: Vec<SimpsProjectionConfig>,
    /// Explicit `simps` projections may be named by another file's configuration.
    pub needs_simps_context: bool,
}

impl Parsed {
    /// Whether the file, whose source is `src`, reads differently against the rest of its
    /// project, so that [`parse_in`] must read it again: it needs structures or `simps`
    /// configurations declared elsewhere, it generates declarations, or it uses `to_additive`
    /// or `to_dual`, whose names follow translations that other files register.
    pub fn needs_project(&self, src: &[u8]) -> bool {
        self.needs_structure_context
            || self.needs_simps_context
            || self.decls.iter().any(|decl| decl.origin.is_some())
            || memchr::memmem::find(src, b"to_additive").is_some()
            || memchr::memmem::find(src, b"to_dual").is_some()
    }
}

/// Parses a Lean source file.
pub fn parse(src: &[u8]) -> Parsed {
    thread_local! {
        // Reused across calls: a fresh buffer costs more in page faults than lexing.
        static TOKENS: std::cell::RefCell<Vec<Token>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    TOKENS.with(|cell| match cell.try_borrow_mut() {
        Ok(mut toks) => parse_with(src, &mut toks),
        Err(_) => parse_with(src, &mut Vec::new()),
    })
}

/// Parses a file using `toks` as the token buffer.
pub fn parse_with(src: &[u8], toks: &mut Vec<Token>) -> Parsed {
    toks.clear();
    toks.reserve(src.len() / 5);
    lex(src, toks);
    parse_tokens(src, toks)
}

/// What other files of a project tell about names: the declarations they write and the
/// translations `to_additive` and `to_dual` register. Build it with [`Context::add`] from a
/// first parse of every file, then parse again with [`parse_in`].
#[derive(Clone, Debug, Default)]
pub struct Context {
    /// Names of declarations written in the project (not generated).
    pub declared: std::collections::HashSet<String>,
    /// Structure declarations available to distinguish new fields from inherited defaults.
    pub structures: std::collections::HashMap<String, StructureInfo>,
    pub simps_projections: Vec<SimpsProjectionConfig>,
    /// Registered translations, `[to_additive, to_dual]`, source to target.
    pub translations: [std::collections::HashMap<String, String>; 2],
    /// Record the range of a `to_additive`/`to_dual` translation at the written name, as Mathlib
    /// does from November 2026 (master 3eae40f5), rather than at the attribute instance.
    pub translation_ranges_at_name: bool,
}

impl Context {
    /// The context of a project from a first parse of all its files. Only declared names that
    /// some file also generates are kept, since those are the ones that matter.
    pub fn build<'p>(
        files: impl IntoIterator<Item = &'p Parsed> + Clone,
        translation_ranges_at_name: bool,
    ) -> Context {
        let mut ctx = Context {
            translation_ranges_at_name,
            ..Default::default()
        };
        let mut generated = std::collections::HashSet::new();
        for p in files.clone() {
            ctx.add_structures(p);
            ctx.simps_projections
                .extend(p.simps_projections.iter().cloned());
            for d in &p.decls {
                if let (true, Some(n)) = (d.generated && d.origin.is_some(), &d.name) {
                    generated.insert(n.as_str());
                }
            }
            for (k, src, tgt) in &p.translations {
                ctx.translations[*k as usize].insert(src.clone(), tgt.clone());
            }
        }
        for p in files {
            for d in &p.decls {
                if let (false, Some(n)) = (d.generated, &d.name)
                    && generated.contains(n.as_str())
                {
                    ctx.declared.insert(n.clone());
                }
            }
        }
        ctx
    }

    /// Conflicting source declarations cannot identify a unique imported parent.
    fn add_structures(&mut self, parsed: &Parsed) {
        for (name, info) in &parsed.structures {
            if let Some(existing) = self.structures.get_mut(name) {
                if existing != info {
                    existing.fields.retain(|field| info.fields.contains(field));
                    existing.parents.clear();
                    existing.unknown_parents = true;
                }
            } else {
                self.structures.insert(name.clone(), info.clone());
            }
        }
    }

    /// Adds what one parsed file declares and registers.
    pub fn add(&mut self, parsed: &Parsed) {
        self.add_structures(parsed);
        self.simps_projections
            .extend(parsed.simps_projections.iter().cloned());
        for d in &parsed.decls {
            if let (false, Some(n)) = (d.generated, &d.name) {
                self.declared.insert(n.clone());
            }
        }
        for (k, src, tgt) in &parsed.translations {
            self.translations[*k as usize].insert(src.clone(), tgt.clone());
        }
    }
}

/// Parses a file of a project, resolving translated namespaces with `ctx` and leaving out
/// generated declarations that the project writes elsewhere.
pub fn parse_in(src: &[u8], ctx: &Context) -> Parsed {
    let mut toks = Vec::with_capacity(src.len() / 5);
    lex(src, &mut toks);
    let mut parsed = parse_tokens_in(src, &toks, Some(ctx));
    let before = parsed.decls.len();
    for d in parsed.decls.iter_mut() {
        if d.generated
            && d.origin.is_some()
            && d.name.as_ref().is_some_and(|n| ctx.declared.contains(n))
        {
            d.name = None;
        }
    }
    if parsed
        .decls
        .iter()
        .any(|d| d.generated && d.origin.is_some() && d.name.is_none())
    {
        let keep: Vec<bool> = parsed
            .decls
            .iter()
            .map(|d| !(d.generated && d.origin.is_some() && d.name.is_none()))
            .collect();
        remove_decls(&mut parsed.decls, &keep);
    }
    debug_assert!(parsed.decls.len() <= before);
    parsed
}

/// Parses a file whose tokens are already known.
pub fn parse_tokens(src: &[u8], toks: &[Token]) -> Parsed {
    parse_tokens_in(src, toks, None)
}

fn parse_tokens_in(src: &[u8], toks: &[Token], ctx: Option<&Context>) -> Parsed {
    let segs = segment(src, toks);
    let mut r = Reader {
        src,
        toks,
        parsed: Parsed::default(),
        prefix: String::new(),
        scopes: Vec::new(),
        dicts: [None, None],
        registry: Default::default(),
        ctx,
    };
    for (k, seg) in segs.iter().enumerate() {
        let end = segs.get(k + 1).map_or(toks.len(), |s| s.start);
        r.command(seg.start, seg.head, end);
    }
    for d in &mut r.parsed.decls {
        if let Some(n) = d.name.as_deref().and_then(lean_name) {
            d.name = Some(n);
        }
    }
    drop_shadowed(&mut r.parsed.decls);
    r.parsed
}

#[derive(Clone, Copy, Debug)]
struct Seg {
    start: usize,
    head: usize,
}

#[inline]
fn is_ident(src: &[u8], t: &Token, s: &[u8]) -> bool {
    t.kind == Kind::Ident && t.text(src) == s
}

/// Index of the token closing the bracket opened at `i`, or the last token.
fn matching_close(toks: &[Token], i: usize, limit: usize) -> usize {
    let mut depth = 0i32;
    let mut j = i;
    while j < limit {
        match toks[j].kind {
            Kind::Open => depth += 1,
            Kind::Close => {
                depth -= 1;
                if depth <= 0 {
                    return j;
                }
            }
            _ => {}
        }
        j += 1;
    }
    limit.saturating_sub(1).max(i)
}

/// Skips a doc comment, attributes and modifiers starting at `i`; returns the first other token.
fn skip_chain(src: &[u8], toks: &[Token], mut i: usize) -> usize {
    let n = toks.len();
    while i < n {
        let t = &toks[i];
        match t.kind {
            Kind::Doc => i += 1,
            Kind::Open if t.attr => i = matching_close(toks, i, n) + 1,
            Kind::Ident => match classify(t.text(src)) {
                Kw::Modifier(Modifier::Scoped) => {
                    i += 1;
                    if i + 2 < n
                        && toks[i].kind == Kind::Open
                        && src[toks[i].start as usize] == b'['
                        && toks[i + 1].kind == Kind::Ident
                        && toks[i + 2].kind == Kind::Close
                    {
                        i += 3;
                    }
                }
                Kw::Modifier(_) => i += 1,
                _ => return i,
            },
            _ => return i,
        }
    }
    i
}

/// True if the token ends a term, so a token after it at command indentation cannot continue it.
fn ends_term(src: &[u8], t: &Token) -> bool {
    match t.kind {
        Kind::Ident => {
            let s = t.text(src);
            !expects_more(s)
                && !matches!(
                    classify(s),
                    Kw::Decl(_) | Kw::Instance | Kw::Modifier(_) | Kw::Scope(ScopeKw::Namespace)
                )
        }
        Kind::Num
        | Kind::Str
        | Kind::Char
        | Kind::NameLit
        | Kind::Close
        | Kind::ModDoc
        | Kind::Hash => true,
        // The closing bar of `|x|`.
        Kind::Bar => !t.lead,
        Kind::ColonColon => true,
        Kind::Sym => {
            let s = t.text(src);
            let (c, _) = crate::chars::decode(s, 0);
            // Postfix operators and constants: `Type*`, `n !`, `..`, `x⁻¹`, `xᶜ`, `Rˣ`, `⊤`, `⊥`,
            // `∅`, `∞`, `‖x‖`, `⌊x⌋`, `⊢`.
            matches!(
                c,
                0x25 | 0x27 | 0x2a | 0x21 | 0x2e | 0xb2 | 0xb3 | 0xb9 | 0x2020 | 0x2032 | 0x2016 | 0x2205 | 0x221e | 0x2217
                    | 0x22a2 | 0x22a4 | 0x22a5 | 0x230b | 0x2309 | 0x02b0..=0x02ff | 0x1d2c..=0x1dbf
                    | 0x2070..=0x209f
            )
        }
        _ => false,
    }
}

/// Like [`ends_term`], also accepting the end of a JSX element (`</div>`, `/>`).
fn ends_term_at(src: &[u8], toks: &[Token], k: usize) -> bool {
    let t = &toks[k];
    if ends_term(src, t) {
        return true;
    }
    if t.kind == Kind::Sym && t.text(src) == b">" && k >= 1 {
        let p = &toks[k - 1];
        if p.kind == Kind::Sym && p.text(src) == b"/" {
            return true;
        }
        if p.kind == Kind::Ident
            && k >= 2
            && toks[k - 2].kind == Kind::Sym
            && toks[k - 2].text(src) == b"/"
        {
            return true;
        }
    }
    false
}

/// Splits the token stream into commands.
fn segment(src: &[u8], toks: &[Token]) -> Vec<Seg> {
    let n = toks.len();
    let mut segs: Vec<Seg> = Vec::with_capacity(n / 40 + 4);
    let mut depth = 0i32;
    let mut base_col = 0u32;
    let mut prefix_cmd = false;
    let mut col0_block = false;
    let mut watch_block = false;
    // Whether the command is a notation whose `=>` is still to come: its pattern can go on
    // at the start of a line, as `notation:max` followed by `α "ᵒᵖ" => Opposite α` does.
    let mut before_arrow = false;
    let mut i = 0usize;

    while i < n {
        let t = toks[i];
        if watch_block {
            watch_block = false;
            if t.lead && t.col <= base_col && is_block_content(src, &t) {
                col0_block = true;
            }
        }
        let continues_pattern = before_arrow
            && match t.kind {
                Kind::Ident => matches!(classify(t.text(src)), Kw::None),
                Kind::Str => true,
                _ => false,
            };
        // Commands begin a line; a token after others on its line starts one only after
        // `in`, which is handled below, or when it is a module doc.
        let start = if continues_pattern {
            None
        } else if t.lead || t.kind == Kind::ModDoc {
            let at_base = t.lead && t.col <= base_col;
            let prev_ends = i == 0 || ends_term_at(src, toks, i - 1);
            start_at(src, toks, i, depth, at_base, prev_ends, col0_block)
        } else {
            None
        };
        if let Some(head) = start {
            segs.push(Seg { start: i, head });
            if t.lead {
                base_col = t.col;
            }
            depth = 0;
            col0_block = false;
            prefix_cmd = takes_in(src, &toks[head]);
            before_arrow = awaits_arrow(src, &toks[head]);
            i = head + 1;
            continue;
        }
        match t.kind {
            Kind::FatArrow if depth == 0 => before_arrow = false,
            Kind::Open => depth += 1,
            Kind::Close => {
                if depth > 0 {
                    depth -= 1
                }
            }
            Kind::Ident if depth == 0 => {
                let s = t.text(src);
                if prefix_cmd && s == b"in" && i + 1 < n {
                    let head = skip_chain(src, toks, i + 1);
                    if head < n {
                        segs.push(Seg { start: i + 1, head });
                        depth = 0;
                        col0_block = false;
                        prefix_cmd = takes_in(src, &toks[head]);
                        before_arrow = awaits_arrow(src, &toks[head]);
                        i = head + 1;
                        continue;
                    }
                }
                if matches!(s, b"by" | b"where" | b"do") {
                    watch_block = true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    segs
}

/// True if a token at command indentation right after `by`, `where` or `do` belongs to that
/// block rather than to a new command.
fn is_block_content(src: &[u8], t: &Token) -> bool {
    match t.kind {
        Kind::Ident => matches!(classify(t.text(src)), Kw::None | Kw::Continue),
        Kind::Hash | Kind::Doc | Kind::ModDoc | Kind::Bar => false,
        Kind::Open => !t.attr,
        _ => true,
    }
}

/// Notation commands, whose pattern runs up to `=>`.
fn awaits_arrow(src: &[u8], t: &Token) -> bool {
    t.kind == Kind::Ident
        && matches!(
            t.text(src),
            b"notation" | b"notation3" | b"infix" | b"infixl" | b"infixr" | b"prefix" | b"postfix"
        )
}

/// Commands that can prefix another command with `in`.
fn takes_in(src: &[u8], t: &Token) -> bool {
    match t.kind {
        Kind::Ident => matches!(
            t.text(src),
            b"open"
                | b"set_option"
                | b"omit"
                | b"include"
                | b"variable"
                | b"attribute"
                | b"unseal"
                | b"seal"
                | b"suppress_compilation"
        ),
        Kind::Hash => t.text(src) == b"#guard_msgs",
        _ => false,
    }
}

/// Decides whether a command starts at token `i`; returns the index of its head keyword.
fn start_at(
    src: &[u8],
    toks: &[Token],
    i: usize,
    depth: i32,
    at_base: bool,
    prev_ends: bool,
    col0_block: bool,
) -> Option<usize> {
    let t = &toks[i];
    let n = toks.len();
    let free = depth == 0 || at_base;
    if t.kind == Kind::Ident && i > 0 {
        // `x.end`, `.opaque` and `| instance` use keywords as names.
        let p = &toks[i - 1];
        if (p.kind == Kind::Dot && p.end == t.start) || (p.kind == Kind::Bar && !t.lead) {
            return None;
        }
        // `| /-- doc -/ prefix (s : Seq)`: a constructor named by a keyword.
        if p.kind == Kind::Doc && i >= 2 && toks[i - 2].kind == Kind::Bar {
            return None;
        }
    }
    match t.kind {
        Kind::ModDoc => Some(i),
        Kind::Doc => {
            if !free || (!t.lead && i > 0) {
                return None;
            }
            // The doc comment argument of `#adaptation_note` and `library_note name`.
            if i > 0
                && toks[i - 1].kind == Kind::Hash
                && toks[i - 1].text(src) == b"#adaptation_note"
            {
                return None;
            }
            if i > 1 && is_ident(src, &toks[i - 2], b"library_note") {
                return None;
            }
            let head = skip_chain(src, toks, i);
            head_starts(src, toks, head, at_base && prev_ends && !col0_block).then_some(head)
        }
        Kind::Open if t.attr => {
            if !free {
                return None;
            }
            let head = skip_chain(src, toks, i);
            head_starts(src, toks, head, at_base && prev_ends && !col0_block).then_some(head)
        }
        Kind::Hash => {
            let after_where = i > 0 && is_ident(src, &toks[i - 1], b"where");
            (at_base && depth == 0 && (prev_ends || after_where) && !col0_block).then_some(i)
        }
        Kind::Ident => {
            let s = t.text(src);
            match classify(s) {
                Kw::Modifier(_) => {
                    if !free {
                        return None;
                    }
                    let head = skip_chain(src, toks, i);
                    head_starts(src, toks, head, at_base && prev_ends && !col0_block)
                        .then_some(head)
                }
                Kw::Decl(DeclKw::Deriving) => {
                    if !free {
                        return None;
                    }
                    let mut j = i + 1;
                    if j < n && is_ident(src, &toks[j], b"noncomputable") {
                        j += 1;
                    }
                    (j < n && is_ident(src, &toks[j], b"instance")).then_some(i)
                }
                Kw::Decl(d) => {
                    // Declarations begin a line; a keyword in the middle of one is text (JSX) or
                    // follows `in`, which `segment` handles.
                    if !free || !t.lead {
                        return None;
                    }
                    if i > 0 {
                        let p = &toks[i - 1];
                        if matches!(d, DeclKw::Inductive | DeclKw::Abbrev)
                            && is_ident(src, p, b"class")
                        {
                            return None;
                        }
                    }
                    Some(i)
                }
                Kw::Instance => {
                    if !free || !t.lead {
                        return None;
                    }
                    if i > 0 {
                        let p = &toks[i - 1];
                        if is_ident(src, p, b"deriving")
                            || is_ident(src, p, b"noncomputable")
                                && i > 1
                                && is_ident(src, &toks[i - 2], b"deriving")
                        {
                            return None;
                        }
                    }
                    Some(i)
                }
                Kw::Scope(_) | Kw::Command => (free && t.lead).then_some(i),
                Kw::SoftCommand => {
                    // An empty `where` structure instance can end a declaration.
                    let after_where = i > 0 && is_ident(src, &toks[i - 1], b"where");
                    (at_base && depth == 0 && (prev_ends || after_where) && !col0_block)
                        .then_some(i)
                }
                Kw::Continue => None,
                Kw::None => {
                    if !(at_base && depth == 0 && prev_ends && !col0_block) || is_tactic_word(s) {
                        return None;
                    }
                    if i + 1 < n && matches!(toks[i + 1].kind, Kind::Colon | Kind::Assign) {
                        return None;
                    }
                    Some(i)
                }
            }
        }
        _ => None,
    }
}

/// True if `head`, reached after a doc comment, attributes or modifiers, begins a command.
/// `may_be_custom` allows an unknown keyword (a user-defined command) when the chain starts a
/// line at command indentation after a complete term.
fn head_starts(src: &[u8], toks: &[Token], head: usize, may_be_custom: bool) -> bool {
    let n = toks.len();
    if head >= n {
        return false;
    }
    let t = &toks[head];
    match t.kind {
        Kind::Ident => match classify(t.text(src)) {
            Kw::Decl(_) | Kw::Instance | Kw::Scope(_) | Kw::Command => true,
            Kw::SoftCommand => may_be_custom,
            Kw::Continue | Kw::Modifier(_) => false,
            Kw::None => {
                may_be_custom
                    && !(head + 1 < n && matches!(toks[head + 1].kind, Kind::Colon | Kind::Assign))
            }
        },
        Kind::Hash => may_be_custom,
        _ => false,
    }
}

struct ScopeEntry {
    prefix_len: usize,
}

struct Reader<'a> {
    src: &'a [u8],
    toks: &'a [Token],
    parsed: Parsed,
    prefix: String,
    scopes: Vec<ScopeEntry>,
    /// `to_additive` and `to_dual` dictionaries with this file's name hints, made on first use.
    dicts: [Option<crate::translate::Dict>; 2],
    /// Translations registered so far in this file, for each attribute.
    registry: [std::collections::HashMap<String, String>; 2],
    /// The rest of the project, when known.
    ctx: Option<&'a Context>,
}

/// Removes generated declarations whose name the file declares itself, and repeated generated
/// names, renumbering `parent` indices.
fn drop_shadowed(decls: &mut Vec<Decl>) {
    if !decls.iter().any(|d| d.generated) {
        return;
    }
    let written: std::collections::HashSet<&str> = decls
        .iter()
        .filter(|d| !d.generated)
        .filter_map(|d| d.name.as_deref())
        .collect();
    let mut seen = std::collections::HashSet::new();
    let keep: Vec<bool> = decls
        .iter()
        .map(|d| match (&d.name, d.generated) {
            (Some(n), true) => !written.contains(n.as_str()) && seen.insert(n.clone()),
            _ => true,
        })
        .collect();
    if keep.iter().all(|&k| k) {
        return;
    }
    remove_decls(decls, &keep);
}

/// Removes the declarations not marked in `keep`, renumbering `parent` indices.
fn remove_decls(decls: &mut Vec<Decl>, keep: &[bool]) {
    let mut index = vec![u32::MAX; decls.len()];
    let mut next = 0u32;
    for (i, &k) in keep.iter().enumerate() {
        if k {
            index[i] = next;
            next += 1;
        }
    }
    let mut i = 0;
    decls.retain(|_| {
        let k = keep[i];
        i += 1;
        k
    });
    for d in decls.iter_mut() {
        d.parent = d
            .parent
            .and_then(|p| (index[p as usize] != u32::MAX).then(|| index[p as usize]));
    }
}

/// The name as Lean prints it: `«»` is dropped around components that are identifiers.
/// Returns `None` if nothing changes.
pub(crate) fn lean_name(name: &str) -> Option<String> {
    if !name.contains('«') {
        return None;
    }
    let parts: Vec<String> = components(name)
        .into_iter()
        .map(|c| {
            let inner = c.strip_prefix('«').and_then(|x| x.strip_suffix('»'));
            match inner {
                Some(x) if is_identifier(x) => x.to_string(),
                _ => c.to_string(),
            }
        })
        .collect();
    let out = parts.join(".");
    (out != name).then_some(out)
}

/// True if `s` is an identifier by Lean's `isIdFirst` and `isIdRest`.
fn is_identifier(s: &str) -> bool {
    let mut cs = s.chars();
    let Some(c) = cs.next() else { return false };
    let first = c.is_ascii_alphabetic() || c == '_' || crate::chars::is_letter_like(c as u32);
    first
        && cs.all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, '_' | '\'' | '!' | '?')
                || crate::chars::is_letter_like(c as u32)
                || crate::chars::is_subscript_alnum(c as u32)
        })
}

/// Splits a dotted name into components, keeping `«»`-escaped components whole.
pub fn name_components(s: &str) -> Vec<&str> {
    components(s)
}

/// Splits a dotted name into components, keeping `«»`-escaped components whole.
fn components(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut start = 0;
    let mut i = 0;
    let mut esc = false;
    while i < b.len() {
        if b[i] == 0xc2 && i + 1 < b.len() {
            if b[i + 1] == 0xab {
                esc = true;
            } else if b[i + 1] == 0xbb {
                esc = false;
            }
        } else if b[i] == b'.' && !esc {
            out.push(&s[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    out.push(&s[start..]);
    out
}

/// A name component as Lean prints it: in `«»` unless it reads as an identifier.
fn escape_component(s: &str) -> String {
    use crate::chars::{ASCII, ID_FIRST, ID_REST, is_id_first_wide, is_id_rest_wide};
    let first = |c: char| match c.is_ascii() {
        true => ASCII[c as usize] & ID_FIRST != 0,
        false => is_id_first_wide(c as u32),
    };
    let rest = |c: char| match c.is_ascii() {
        true => ASCII[c as usize] & ID_REST != 0,
        false => is_id_rest_wide(c as u32),
    };
    let mut chars = s.chars();
    let identifier = chars.next().is_some_and(first) && chars.all(rest);
    match identifier {
        true => s.to_string(),
        false => format!("«{s}»"),
    }
}

/// `text` without `«»` and with its first letter in ASCII upper case, as Lean's
/// `String.capitalize`.
fn capitalize_ascii(text: &str) -> String {
    let text = text.replace(['«', '»'], "");
    let mut chars = text.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_ascii_uppercase().to_string() + chars.as_str()
    })
}

/// The namespace `namespace` and its prefixes, shortest first.
fn namespace_prefixes(namespace: &str) -> Vec<&str> {
    namespace
        .match_indices('.')
        .map(|(at, _)| &namespace[..at])
        .chain((!namespace.is_empty()).then_some(namespace))
        .collect()
}

/// The value of a string literal's contents: `\\`, `\"`, `\'`, `\n`, `\t` and `\r` decoded,
/// other escapes kept as written.
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some(e @ ('\\' | '"' | '\'')) => out.push(e),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// Last component of a dotted name, with `«»` removed.
fn last_component(s: &str) -> String {
    let c = components(s);
    c.last().copied().unwrap_or("").replace(['«', '»'], "")
}

impl<'a> Reader<'a> {
    #[inline]
    fn text(&self, i: usize) -> &'a str {
        let t = &self.toks[i];
        // Token boundaries fall on UTF-8 boundaries of a `&str`; callers pass `&str` bytes.
        unsafe { std::str::from_utf8_unchecked(&self.src[t.start as usize..t.end as usize]) }
    }

    #[inline]
    fn ident_is(&self, i: usize, s: &[u8]) -> bool {
        i < self.toks.len() && is_ident(self.src, &self.toks[i], s)
    }

    fn qualify(&self, written: &str) -> String {
        if let Some(rest) = written.strip_prefix("_root_.") {
            return rest.to_string();
        }
        if self.prefix.is_empty() {
            written.to_string()
        } else {
            let mut s = String::with_capacity(self.prefix.len() + 1 + written.len());
            s.push_str(&self.prefix);
            s.push('.');
            s.push_str(written);
            s
        }
    }

    /// The declaration that `written` names in an `attribute` command, and whether the name is
    /// certain. Lean takes the first of the current namespace and its prefixes, innermost
    /// first, in which the name exists: one declared earlier in this file is taken as certain,
    /// otherwise the current namespace, which measured on Mathlib is most often right.
    fn attribute_target(&self, written: &str) -> (String, bool) {
        if let Some(rest) = written.strip_prefix("_root_.") {
            return (rest.to_string(), true);
        }
        let mut namespace = self.prefix.as_str();
        loop {
            let candidate = match namespace.is_empty() {
                true => written.to_string(),
                false => format!("{namespace}.{written}"),
            };
            let declared = self
                .parsed
                .decls
                .iter()
                .any(|d| d.name.as_deref() == Some(&candidate));
            if declared {
                return (candidate, true);
            }
            if namespace.is_empty() {
                return (self.qualify(written), false);
            }
            namespace = namespace.rsplit_once('.').map_or("", |(outer, _)| outer);
        }
    }

    fn namespace_index(&mut self) -> u32 {
        if let Some(last) = self.parsed.namespaces.last()
            && *last == self.prefix
        {
            return (self.parsed.namespaces.len() - 1) as u32;
        }
        self.parsed.namespaces.push(self.prefix.clone());
        (self.parsed.namespaces.len() - 1) as u32
    }

    fn command(&mut self, s: usize, h: usize, e: usize) {
        let toks = self.toks;
        let e = e.max(h + 1).min(toks.len());
        let range = Span::new(toks[s].start, toks[e - 1].end);
        let head = toks[h];
        let ns = self.namespace_index();
        let mut kind = CommandKind::Other;
        match head.kind {
            Kind::ModDoc => kind = CommandKind::ModuleDoc,
            Kind::Hash => kind = CommandKind::Hash,
            Kind::Ident => match classify(head.text(self.src)) {
                Kw::Scope(ScopeKw::Namespace) => {
                    kind = CommandKind::Namespace;
                    if h + 1 < e && toks[h + 1].kind == Kind::Ident {
                        let name = self.text(h + 1);
                        for c in components(name) {
                            self.scopes.push(ScopeEntry {
                                prefix_len: self.prefix.len(),
                            });
                            if !self.prefix.is_empty() {
                                self.prefix.push('.');
                            }
                            self.prefix.push_str(c);
                        }
                    }
                }
                Kw::Scope(ScopeKw::Section) => {
                    kind = CommandKind::Section;
                    let count = if h + 1 < e && toks[h + 1].kind == Kind::Ident {
                        components(self.text(h + 1)).len()
                    } else {
                        1
                    };
                    for _ in 0..count {
                        self.scopes.push(ScopeEntry {
                            prefix_len: self.prefix.len(),
                        });
                    }
                }
                Kw::Scope(ScopeKw::Mutual) => {
                    kind = CommandKind::Mutual;
                    self.scopes.push(ScopeEntry {
                        prefix_len: self.prefix.len(),
                    });
                }
                Kw::Scope(ScopeKw::End) => {
                    kind = CommandKind::End;
                    let count = if h + 1 < e && toks[h + 1].kind == Kind::Ident {
                        components(self.text(h + 1)).len()
                    } else {
                        1
                    };
                    let mut restore = None;
                    for _ in 0..count {
                        if let Some(sc) = self.scopes.pop() {
                            restore = Some(sc.prefix_len);
                        }
                    }
                    if let Some(len) = restore {
                        self.prefix.truncate(len);
                    }
                }
                Kw::Decl(_) | Kw::Instance => {
                    kind = CommandKind::Declaration;
                    self.declaration(s, h, e);
                }
                _ => {
                    self.special_command(h, e);
                    kind = match head.text(self.src) {
                        b"open" => CommandKind::Open,
                        b"variable" => CommandKind::Variable,
                        b"universe" => CommandKind::Universe,
                        b"set_option" => CommandKind::SetOption,
                        b"attribute" => CommandKind::Attribute,
                        b"import" => CommandKind::Import,
                        b"module" => CommandKind::Module,
                        _ => CommandKind::Other,
                    };
                }
            },
            _ => {}
        }
        self.parsed.commands.push(Command {
            kind,
            range,
            head: Span::new(head.start, head.end),
            namespace: ns,
        });
    }

    /// `attribute [...] names` and the translation hints of `to_additive` and `to_dual`.
    fn special_command(&mut self, h: usize, e: usize) {
        let toks = self.toks;
        match toks[h].text(self.src) {
            b"initialize_simps_projections" => {
                if h + 1 < e && toks[h + 1].kind == Kind::Ident {
                    let mut config = SimpsProjectionConfig {
                        target: self.text(h + 1).to_string(),
                        namespace: self.prefix.clone(),
                        ..Default::default()
                    };
                    for j in h + 2..e.saturating_sub(1) {
                        if self.ident_is(j, b"as_prefix") && toks[j + 1].kind == Kind::Ident {
                            config.prefixes.insert(self.text(j + 1).to_string());
                        }
                    }
                    self.parsed.simps_projections.push(config);
                }
            }
            b"attribute" => {
                if h + 1 >= e || toks[h + 1].kind != Kind::Open {
                    return;
                }
                let close = matching_close(toks, h + 1, e);
                let a0 = self.parsed.attrs.len() as u32;
                self.attributes(h + 2, close);
                let a1 = self.parsed.attrs.len() as u32;
                let mut j = close + 1;
                while j < e && toks[j].kind == Kind::Ident && toks[j].text(self.src) != b"in" {
                    let (full, declared) = self.attribute_target(self.text(j));
                    let last = last_component(&full);
                    let kind = if last.starts_with(|c: char| c.is_ascii_uppercase()) {
                        DeclKind::Structure
                    } else {
                        DeclKind::Theorem
                    };
                    let first = self.parsed.decls.len();
                    self.attribute_decls(None, Some(&full), kind, (a0, a1));
                    if !declared {
                        for decl in &mut self.parsed.decls[first..] {
                            decl.approximate = true;
                        }
                    }
                    j += 1;
                }
            }
            b"to_additive_name_hint" | b"to_dual_name_hint" => {
                let k = (toks[h].text(self.src) == b"to_dual_name_hint") as usize;
                let mut j = h + 1;
                while j + 1 < e && toks[j].kind == Kind::Ident && toks[j + 1].kind == Kind::Ident {
                    let (a, b) = (self.text(j).to_string(), self.text(j + 1).to_string());
                    let d = self.dict_mut(k);
                    d.add_hint(&a, &b);
                    if k == 1 {
                        d.add_hint(&b, &a);
                    }
                    j += 2;
                    if j < e && toks[j].kind == Kind::Comma {
                        j += 1;
                    }
                }
            }
            b"mk_iff_of_inductive_prop" => {
                if h + 2 < e && toks[h + 1].kind == Kind::Ident && toks[h + 2].kind == Kind::Ident {
                    let written = self.text(h + 2);
                    let name = if written.contains('.') {
                        written.trim_start_matches("_root_.").to_string()
                    } else {
                        self.qualify(written)
                    };
                    let sel = Span::new(toks[h + 2].start, toks[h + 2].end);
                    let range = Span::new(toks[h].start, toks[e - 1].end);
                    self.push(Decl {
                        kind: DeclKind::Theorem,
                        name: Some(name),
                        generated: true,
                        range,
                        selection: sel,
                        keyword: Span::new(toks[h].start, toks[h].end),
                        signature: range,
                        type_: None,
                        body: None,
                        doc: None,
                        attrs: (0, 0),
                        modifiers: 0,
                        parent: None,
                        origin: Some(Span::new(toks[h].start, toks[h].end)),
                        approximate: false,
                        low_confidence: false,
                    });
                }
            }
            b"insert_to_additive_translation" | b"insert_to_dual_translation" => {
                let k = (toks[h].text(self.src) == b"insert_to_dual_translation") as usize;
                if h + 2 < e && toks[h + 1].kind == Kind::Ident && toks[h + 2].kind == Kind::Ident {
                    let (a, b) = (self.text(h + 1).to_string(), self.text(h + 2).to_string());
                    self.register(k, a, b);
                }
            }
            // `library_note «my note»` defines `LibraryNote.my_note` whatever the namespace.
            b"library_note" if h + 1 < e && toks[h + 1].kind == Kind::Ident => {
                let note = self.text(h + 1).replace(['«', '»'], "").replace(' ', "_");
                let name = format!("LibraryNote.{}", escape_component(&note));
                self.command_decl(DeclKind::Def, name, h, e);
            }
            // `register_simp_attr foo` declares the attributes `foo` and `foo_proc`.
            b"register_simp_attr" if h + 1 < e && toks[h + 1].kind == Kind::Ident => {
                let attr = self.text(h + 1);
                for suffix in ["", "_proc"] {
                    let name = self.qualify(&format!("Parser.Attr.{attr}{suffix}"));
                    self.command_decl(DeclKind::Syntax, name, h, e);
                }
            }
            _ => {}
        }
    }

    /// Pushes the declaration `name` that the command in `[h, e)` generates; the token after
    /// the command's name is its selection.
    fn command_decl(&mut self, kind: DeclKind, name: String, h: usize, e: usize) {
        let toks = self.toks;
        let range = Span::new(toks[h].start, toks[e - 1].end);
        self.push(Decl {
            kind,
            name: Some(name),
            generated: true,
            range,
            selection: Span::new(toks[h + 1].start, toks[h + 1].end),
            keyword: Span::new(toks[h].start, toks[h].end),
            signature: range,
            type_: None,
            body: None,
            doc: None,
            attrs: (0, 0),
            modifiers: 0,
            parent: None,
            origin: None,
            approximate: false,
            low_confidence: false,
        });
    }

    /// Reads the doc comment, attributes and modifiers in `[s, h)`.
    fn modifiers(&mut self, s: usize, h: usize) -> (Option<Span>, (u32, u32), u16) {
        let toks = self.toks;
        let mut doc = None;
        let mut mods = 0u16;
        let a0 = self.parsed.attrs.len() as u32;
        let mut i = s;
        while i < h {
            let t = toks[i];
            match t.kind {
                Kind::Doc => {
                    doc = Some(Span::new(t.start, t.end));
                    i += 1;
                }
                Kind::Open if t.attr => {
                    let close = matching_close(toks, i, h);
                    self.attributes(i + 1, close);
                    i = close + 1;
                }
                Kind::Ident => {
                    if let Kw::Modifier(m) = classify(t.text(self.src)) {
                        mods |= m.bit();
                    }
                    i += 1;
                }
                _ => i += 1,
            }
        }
        (doc, (a0, self.parsed.attrs.len() as u32), mods)
    }

    /// Records the attribute instances between `@[` and `]`.
    fn attributes(&mut self, a: usize, b: usize) {
        let mut attrs = std::mem::take(&mut self.parsed.attrs);
        self.attribute_list(a, b, &mut attrs);
        self.parsed.attrs = attrs;
    }

    /// The attribute instances in `[a, b)`, separated by commas, appended to `out`.
    fn attribute_list(&self, a: usize, b: usize, out: &mut Vec<Attr>) {
        let toks = self.toks;
        let mut item = a;
        let mut depth = 0i32;
        let mut j = a;
        while j <= b {
            let at_end = j == b;
            if !at_end {
                match toks[j].kind {
                    Kind::Open => depth += 1,
                    Kind::Close => depth -= 1,
                    _ => {}
                }
            }
            if at_end || (depth == 0 && toks[j].kind == Kind::Comma) {
                if item < j {
                    let mut k = item;
                    while k < j
                        && (self.ident_is(k, b"scoped")
                            || self.ident_is(k, b"local")
                            || toks[k].kind == Kind::Sym)
                    {
                        k += 1;
                    }
                    let name = if k < j {
                        Span::new(toks[k].start, toks[k].end)
                    } else {
                        Span::new(toks[item].start, toks[item].end)
                    };
                    out.push(Attr {
                        span: Span::new(toks[item].start, toks[j - 1].end),
                        name,
                        toks: (item as u32, j as u32),
                    });
                }
                item = j + 1;
            }
            j += 1;
        }
    }

    fn push(&mut self, d: Decl) -> u32 {
        self.parsed.decls.push(d);
        (self.parsed.decls.len() - 1) as u32
    }

    /// The namespace named by a `scoped[NS]` modifier in `[s, h)`.
    fn scoped_namespace(&self, s: usize, h: usize) -> Option<String> {
        let toks = self.toks;
        let mut i = s;
        while i + 3 <= h && i + 3 < toks.len() {
            if self.ident_is(i, b"scoped")
                && toks[i + 1].kind == Kind::Open
                && self.src[toks[i + 1].start as usize] == b'['
                && toks[i + 2].kind == Kind::Ident
                && toks[i + 3].kind == Kind::Close
            {
                return Some(self.text(i + 2).to_string());
            }
            i += 1;
        }
        None
    }

    fn declaration(&mut self, s: usize, h: usize, e: usize) {
        // `scoped[NS] cmd` runs `cmd` in namespace `NS` (`with_weak_namespace`).
        let saved = self
            .scoped_namespace(s, h)
            .map(|ns| std::mem::replace(&mut self.prefix, ns));
        self.declaration_inner(s, h, e);
        if let Some(p) = saved {
            self.prefix = p;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn simple(
        &mut self,
        kind: DeclKind,
        name_tok: usize,
        range: Span,
        keyword: Span,
        doc: Option<Span>,
        attrs: (u32, u32),
        mods: u16,
        e: usize,
    ) -> u32 {
        let toks = self.toks;
        let sel = Span::new(toks[name_tok].start, toks[name_tok].end);
        let name = self.qualify(self.text(name_tok));
        self.push(Decl {
            kind,
            name: Some(name),
            generated: false,
            range,
            selection: sel,
            keyword,
            signature: Span::new(keyword.start, toks[e - 1].end),
            type_: None,
            body: None,
            doc,
            attrs,
            modifiers: mods,
            parent: None,
            origin: None,
            approximate: false,
            low_confidence: false,
        })
    }

    fn declaration_inner(&mut self, s: usize, h: usize, e: usize) {
        let toks = self.toks;
        let src = self.src;
        let (doc, attrs, mods) = self.modifiers(s, h);
        let range = Span::new(toks[s].start, toks[e - 1].end);
        let kw = toks[h];
        let keyword = Span::new(kw.start, kw.end);
        let mut p = h + 1;
        let kind = match classify(kw.text(src)) {
            Kw::Instance => DeclKind::Instance,
            Kw::Decl(d) => match d {
                DeclKw::Theorem => DeclKind::Theorem,
                DeclKw::Lemma => DeclKind::Lemma,
                DeclKw::Def => DeclKind::Def,
                DeclKw::Abbrev => DeclKind::Abbrev,
                DeclKw::Opaque => DeclKind::Opaque,
                DeclKw::Axiom => DeclKind::Axiom,
                DeclKw::Example => DeclKind::Example,
                DeclKw::Structure => DeclKind::Structure,
                DeclKw::Class => {
                    if self.ident_is(p, b"inductive") {
                        p += 1;
                        DeclKind::ClassInductive
                    } else if self.ident_is(p, b"abbrev") {
                        p += 1;
                        DeclKind::ClassAbbrev
                    } else {
                        DeclKind::Class
                    }
                }
                DeclKw::Inductive => DeclKind::Inductive,
                DeclKw::Coinductive => DeclKind::Coinductive,
                DeclKw::IrreducibleDef => DeclKind::IrreducibleDef,
                DeclKw::Alias => return self.alias(range, keyword, doc, attrs, mods, p, e),
                DeclKw::ProofWanted => DeclKind::ProofWanted,
                DeclKw::Initialize => DeclKind::Initialize,
                DeclKw::RegisterOption => {
                    if p < e && toks[p].kind == Kind::Ident {
                        self.simple(
                            DeclKind::RegisterOption,
                            p,
                            range,
                            keyword,
                            doc,
                            attrs,
                            mods,
                            e,
                        );
                    }
                    return;
                }
                DeclKw::ConfigElab => {
                    // The command expands to several declarations; Lean records the range from
                    // the keyword to the configuration type.
                    if p < e && toks[p].kind == Kind::Ident {
                        let end = if p + 1 < e {
                            toks[p + 1].end
                        } else {
                            range.end
                        };
                        let range = Span::new(keyword.start, end);
                        self.simple(DeclKind::ConfigElab, p, range, keyword, doc, attrs, mods, e);
                    }
                    return;
                }
                DeclKw::Syntax | DeclKw::Notation | DeclKw::Macro | DeclKw::Elab => {
                    return self.syntax_decl(d, range, keyword, doc, attrs, mods, p, e);
                }
                DeclKw::Simproc => DeclKind::Simproc,
                DeclKw::UnifHint => {
                    if p < e
                        && toks[p].kind == Kind::Ident
                        && classify(toks[p].text(src)) == Kw::None
                    {
                        self.simple(DeclKind::UnifHint, p, range, keyword, doc, attrs, mods, e);
                    }
                    return;
                }
                DeclKw::DeclareSyntaxCat => {
                    // Categories live in `Lean.Parser.Category` whatever the namespace.
                    if p < e && toks[p].kind == Kind::Ident {
                        let saved =
                            std::mem::replace(&mut self.prefix, "Lean.Parser.Category".to_string());
                        self.simple(
                            DeclKind::SyntaxCategory,
                            p,
                            range,
                            keyword,
                            doc,
                            attrs,
                            mods,
                            e,
                        );
                        self.prefix = saved;
                    }
                    return;
                }
                DeclKw::Deriving => return self.deriving_command(p, e),
                DeclKw::Recall | DeclKw::MacroRules | DeclKw::ElabRules => return,
            },
            _ => return,
        };

        // Name.
        let mut name_tok = None;
        let mut selection = keyword;
        let mut decl_id = keyword;
        match kind {
            DeclKind::Example => {}
            DeclKind::Instance => {
                if p < e && toks[p].kind == Kind::Open && self.ident_is(p + 1, b"priority") {
                    p = matching_close(toks, p, e) + 1;
                }
                if p < e
                    && toks[p].kind == Kind::Ident
                    && !matches!(classify(toks[p].text(src)), Kw::Continue)
                {
                    name_tok = Some(p);
                    selection = Span::new(toks[p].start, toks[p].end);
                    p += 1;
                    if let Some(q) = self.universe_params(p, e) {
                        selection.end = toks[q].end;
                        p = q + 1;
                    }
                }
            }
            DeclKind::Initialize => {
                if p + 1 < e && toks[p].kind == Kind::Ident && toks[p + 1].kind == Kind::Colon {
                    name_tok = Some(p);
                    selection = Span::new(toks[p].start, toks[p].end);
                    p += 1;
                } else {
                    return;
                }
            }
            DeclKind::Simproc => {
                while p < e && toks[p].kind == Kind::Sym {
                    p += 1;
                }
                if p < e && toks[p].kind == Kind::Open && src[toks[p].start as usize] == b'[' {
                    p = matching_close(toks, p, e) + 1;
                }
                while p < e && toks[p].kind == Kind::Sym {
                    p += 1;
                }
                if p < e && toks[p].kind == Kind::Ident {
                    name_tok = Some(p);
                    selection = Span::new(toks[p].start, toks[p].end);
                    p += 1;
                } else {
                    return;
                }
            }
            _ => {
                if p < e && toks[p].kind == Kind::Ident {
                    name_tok = Some(p);
                    selection = Span::new(toks[p].start, toks[p].end);
                    decl_id = selection;
                    p += 1;
                    if let Some(q) = self.universe_params(p, e) {
                        decl_id.end = toks[q].end;
                        p = q + 1;
                    }
                } else {
                    return;
                }
            }
        }
        let name = name_tok.map(|t| self.qualify(self.text(t)));

        // `irreducible_def f (lemma := f_eq)`
        let mut def_lemma = None;
        if kind == DeclKind::IrreducibleDef
            && p + 4 < e
            && toks[p].kind == Kind::Open
            && self.ident_is(p + 1, b"lemma")
            && toks[p + 2].kind == Kind::Assign
            && toks[p + 3].kind == Kind::Ident
        {
            def_lemma = Some(p + 3);
            p = matching_close(toks, p, e) + 1;
        }

        // Signature and body.
        let structure_like = matches!(kind, DeclKind::Structure | DeclKind::Class);
        let inductive_like = matches!(
            kind,
            DeclKind::Inductive | DeclKind::Coinductive | DeclKind::ClassInductive
        );
        let mut depth = 0i32;
        let mut colon = None;
        let mut body = None;
        let mut extends = None;
        let mut stop = e;
        let mut pending_binds = 0u32;
        struct MatchState {
            awaiting_with: bool,
            indent: Option<u32>,
        }
        let mut matches: Vec<MatchState> = Vec::new();
        let mut bar_checked_until = p;
        let mut q = p;
        while q < e {
            let t = toks[q];
            match t.kind {
                Kind::Open => depth += 1,
                Kind::Close => {
                    if depth > 0 {
                        depth -= 1
                    }
                }
                Kind::Colon if depth == 0 && colon.is_none() => {
                    let named_parent = extends.is_some()
                        && q >= 2
                        && toks[q - 1].kind == Kind::Ident
                        && (toks[q - 2].kind == Kind::Comma || Some(q - 2) == extends);
                    if !named_parent {
                        colon = Some(q);
                    }
                }
                Kind::Assign if depth == 0 => {
                    if pending_binds > 0 {
                        pending_binds -= 1;
                    } else {
                        body = Some(q);
                        break;
                    }
                }
                Kind::Bar if depth == 0 => {
                    if t.lead {
                        while matches
                            .last()
                            .is_some_and(|state| state.indent.is_some_and(|indent| t.col < indent))
                        {
                            matches.pop();
                        }
                    }
                    if let Some(state) = matches.last_mut() {
                        // Bars in the scrutinee, such as `match |x| with`, are not alternatives.
                        if !state.awaiting_with {
                            state.indent.get_or_insert(t.col);
                        }
                        q += 1;
                        continue;
                    }
                    let alternative = if inductive_like {
                        true
                    } else if q < bar_checked_until {
                        false
                    } else {
                        let (alternative, checked_until) = self.bar_is_alternative(q, e);
                        bar_checked_until = checked_until;
                        alternative
                    };
                    if alternative {
                        body = Some(
                            if inductive_like && q > p && toks[q - 1].kind == Kind::Doc {
                                q - 1
                            } else {
                                q
                            },
                        );
                        break;
                    }
                }
                Kind::Ident if depth == 0 => match t.text(src) {
                    b"where" => {
                        body = Some(q);
                        break;
                    }
                    b"extends" if structure_like => extends = Some(q),
                    b"deriving" if t.lead || structure_like || inductive_like => {
                        stop = q;
                        break;
                    }
                    b"let" | b"have" | b"letI" | b"haveI" | b"let_fun" => pending_binds += 1,
                    b"match" => matches.push(MatchState {
                        awaiting_with: true,
                        indent: None,
                    }),
                    b"with" => {
                        if let Some(at) = matches.iter().rposition(|state| state.awaiting_with) {
                            matches.truncate(at + 1);
                            matches[at].awaiting_with = false;
                        }
                    }
                    b"fun" if q + 1 < e && toks[q + 1].kind == Kind::Bar => {
                        matches.push(MatchState {
                            awaiting_with: false,
                            indent: None,
                        })
                    }
                    b"by" if q + 1 < e && toks[q + 1].lead => {
                        q = self.indented_tactic_end(q + 1, e);
                        continue;
                    }
                    _ => {}
                },
                _ => {}
            }
            q += 1;
        }
        let sig_end_tok = body.unwrap_or(stop).max(h + 1) - 1;
        let signature = Span::new(kw.start, toks[sig_end_tok].end);
        let type_ = colon
            .filter(|&c| c < sig_end_tok)
            .map(|c| Span::new(toks[c + 1].start, toks[sig_end_tok].end));
        let body_span = body.map(|b| Span::new(toks[b].start, range.end));

        let idx = self.push(Decl {
            kind,
            name: name.clone(),
            generated: false,
            range,
            selection,
            keyword,
            signature,
            type_,
            body: body_span,
            doc,
            attrs,
            modifiers: mods,
            parent: None,
            origin: None,
            approximate: false,
            low_confidence: false,
        });

        let Some(full) = name else {
            self.attribute_decls(Some(idx), None, kind, attrs);
            return;
        };
        if kind == DeclKind::IrreducibleDef {
            let (sel, lemma) = match def_lemma {
                Some(t) => (
                    Span::new(toks[t].start, toks[t].end),
                    self.qualify(self.text(t)),
                ),
                None => (selection, format!("{full}_def")),
            };
            self.push(Decl {
                kind: DeclKind::Theorem,
                name: Some(lemma),
                generated: def_lemma.is_none(),
                range,
                selection: sel,
                keyword,
                signature,
                type_: None,
                body: None,
                doc: None,
                attrs: (attrs.1, attrs.1),
                modifiers: mods,
                parent: Some(idx),
                origin: None,
                approximate: false,
                low_confidence: false,
            });
        }
        self.attribute_decls(Some(idx), Some(&full), kind, attrs);
        if kind == DeclKind::ClassAbbrev {
            self.default_constructor(idx, &full, decl_id, keyword, attrs);
        }
        if structure_like {
            let class_range = Span::new(kw.start, range.end);
            if let Some(x) = extends {
                let limit = colon.filter(|&c| c > x).or(body).unwrap_or(stop);
                self.parents(idx, &full, class_range, x + 1, limit);
            }
            let mut ctor_written = false;
            if let Some(b) = body {
                ctor_written = self.fields(idx, &full, b + 1, stop.min(e), extends.is_some());
            }
            if !ctor_written {
                self.default_constructor(idx, &full, decl_id, keyword, attrs);
            }
        } else if inductive_like {
            if let Some(b) = body {
                let first = if matches!(toks[b].kind, Kind::Bar | Kind::Doc) {
                    b
                } else {
                    b + 1
                };
                self.constructors(idx, &full, first, stop.min(e));
            }
        } else if let Some(b) = body {
            // Most values contain neither `where` nor `let rec`; look at the bytes first.
            let text = &self.src[toks[b].end as usize..range.end as usize];
            let w = if finders().0.find(text).is_some() {
                self.find_where(b + 1, e)
            } else {
                None
            };
            let w = w.filter(|&w| !self.ident_is(w + 1, b"finally"));
            if finders().1.find(text).is_some() {
                self.let_recs(idx, &full, b + 1, w.unwrap_or(e));
            }
            if let Some(w) = w {
                self.where_decls(idx, &full, w, e);
            }
        }
        if structure_like || inductive_like || matches!(kind, DeclKind::Def | DeclKind::Abbrev) {
            let rooted = name_tok.is_some_and(|t| self.text(t).starts_with("_root_."));
            self.derived_instances(idx, &full, rooted, h, e);
        }
    }

    /// `X.ext` and `X.ext_iff` generated by `@[ext]` on a structure, and `foo_iff` generated by
    /// `@[ext]` on a theorem `foo`, unless `(iff := false)`.
    fn ext_lemmas(&mut self, parent: Option<u32>, full: &str, kind: DeclKind, list: &[Attr]) {
        let at = list
            .iter()
            .find(|a| &self.src[a.name.start as usize..a.name.end as usize] == b"ext");
        let Some(&attr) = at else { return };
        let mut no_iff = false;
        let mut range = attr.name;
        let mut j = attr.toks.0 as usize;
        let end = attr.toks.1 as usize;
        while j < end && self.toks[j].start < attr.name.end {
            j += 1;
        }
        // Compound priorities have synthetic syntax; simple priorities retain their source range.
        while j < end && self.toks[j].kind == Kind::Open {
            let close = matching_close(self.toks, j, end);
            if j + 3 >= close || !(self.ident_is(j + 1, b"iff") || self.ident_is(j + 1, b"flat")) {
                break;
            }
            no_iff |= self.ident_is(j + 1, b"iff") && self.ident_is(j + 3, b"false");
            range.end = self.toks[close].end;
            j = close + 1;
        }
        if j + 1 == end {
            range.end = self.toks[j].end;
        }
        let names: Vec<String> = match kind {
            DeclKind::Structure | DeclKind::Class if no_iff => vec![format!("{full}.ext")],
            DeclKind::Structure | DeclKind::Class => {
                vec![format!("{full}.ext"), format!("{full}.ext_iff")]
            }
            DeclKind::Theorem | DeclKind::Lemma if !no_iff => {
                vec![format!("{}_iff", full)]
            }
            _ => return,
        };
        for name in names {
            self.push(Decl {
                kind: DeclKind::Theorem,
                name: Some(name),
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
                parent,
                origin: Some(attr.name),
                approximate: false,
                low_confidence: false,
            });
        }
    }

    #[inline]
    fn span_text(&self, s: Span) -> &'a str {
        std::str::from_utf8(&self.src[s.start as usize..s.end as usize]).unwrap_or("")
    }

    /// Arguments of an attribute instance after its name: a hint (`existing`, `self`, `none`)
    /// and the identifiers, skipping options in parentheses, `-flag`/`+flag` and doc strings.
    fn attr_args(&self, a: &Attr) -> (Option<&'a str>, Vec<usize>) {
        let toks = self.toks;
        let (mut j, end) = (a.toks.0 as usize, a.toks.1 as usize);
        while j < end && toks[j].start != a.name.start {
            j += 1;
        }
        j += 1;
        let mut hint = None;
        let mut idents = Vec::new();
        while j < end {
            let t = toks[j];
            match t.kind {
                Kind::Open => j = matching_close(toks, j, end),
                Kind::Sym if matches!(t.text(self.src), b"-" | b"+") => j += 1,
                Kind::Ident => match t.text(self.src) {
                    b"existing" | b"self" | b"none" if idents.is_empty() && hint.is_none() => {
                        hint = Some(self.text(j));
                    }
                    _ => idents.push(j),
                },
                _ => {}
            }
            j += 1;
        }
        (hint, idents)
    }

    /// Pushes a declaration generated by the attribute `a`. Lean records the attribute instance
    /// from its name on (without `local` or `scoped`) as the range, and the written name as the
    /// selection, or the whole instance when no name is written.
    #[allow(clippy::too_many_arguments)]
    fn generated(
        &mut self,
        parent: Option<u32>,
        kind: DeclKind,
        a: &Attr,
        name: String,
        sel: Span,
        approximate: bool,
    ) {
        let range = Span::new(a.name.start, a.span.end);
        // Translations select the attribute name; other attributes the whole instance.
        let translation = matches!(self.span_text(a.name), "to_additive" | "to_dual");
        let sel = if sel == a.name && !translation {
            range
        } else {
            sel
        };
        // Newer Mathlib records a translation's range at the written name (or the attribute
        // name) instead of the whole attribute instance.
        let range = if translation && self.ctx.is_some_and(|c| c.translation_ranges_at_name) {
            sel
        } else {
            range
        };
        self.push(Decl {
            kind,
            name: Some(name),
            generated: true,
            range,
            selection: sel,
            keyword: a.name,
            signature: a.span,
            type_: None,
            body: None,
            doc: None,
            attrs: (0, 0),
            modifiers: 0,
            parent,
            origin: Some(a.name),
            approximate,
            low_confidence: false,
        });
    }

    /// The dictionary in effect: Mathlib's, or this file's copy once it adds name hints.
    fn dict(&self, k: usize) -> &crate::translate::Dict {
        self.dicts[k]
            .as_ref()
            .unwrap_or_else(|| crate::translate::Dict::shared(k))
    }

    /// This file's own copy of a dictionary, for name hints.
    fn dict_mut(&mut self, k: usize) -> &mut crate::translate::Dict {
        if self.dicts[k].is_none() {
            self.dicts[k] = Some(crate::translate::Dict::shared(k).clone());
        }
        self.dicts[k].as_mut().unwrap()
    }

    /// The translated namespace: the longest prefix this file has registered, otherwise each
    /// component through the dictionary.
    /// Registers the translation `src ↦ tgt` (both ways for `to_dual`).
    fn register(&mut self, k: usize, src: String, tgt: String) {
        if k == 1 {
            self.registry[1].insert(tgt.clone(), src.clone());
            self.parsed.translations.push((1, tgt.clone(), src.clone()));
        }
        self.registry[k].insert(src.clone(), tgt.clone());
        self.parsed.translations.push((k as u8, src, tgt));
    }

    fn translate_namespace(&mut self, k: usize, pre: &[&str]) -> Vec<String> {
        for len in (1..=pre.len()).rev() {
            let key = pre[..len].join(".");
            let found = self.registry[k]
                .get(&key)
                .or_else(|| self.ctx.and_then(|c| c.translations[k].get(&key)));
            if let Some(t) = found {
                let mut out: Vec<String> = components(t).into_iter().map(str::to_string).collect();
                out.extend(pre[len..].iter().map(|c| c.to_string()));
                return out;
            }
        }
        // Lean translates a namespace only through registered translations. Without the rest of
        // the project, guess each component instead.
        if self.ctx.is_some() {
            return pre.iter().map(|c| c.to_string()).collect();
        }
        let d = self.dict(k);
        pre.iter()
            .map(|c| crate::translate::guess_name(d, c))
            .collect()
    }

    /// Declarations that attributes of `full` generate: `to_additive`, `to_dual`, `to_fun`,
    /// `to_app`, `simps`, `mk_iff`, `higher_order`, `reassoc`, `elementwise` and `ext`.
    fn attribute_decls(
        &mut self,
        parent: Option<u32>,
        full: Option<&str>,
        kind: DeclKind,
        attrs: (u32, u32),
    ) {
        let list = self.parsed.attrs[attrs.0 as usize..attrs.1 as usize].to_vec();
        self.generated_by(parent, full, kind, &list);
    }

    /// The attribute instances written in `(attr := …)` of `a`.
    fn inner_attrs(&self, a: &Attr) -> Vec<Attr> {
        let toks = self.toks;
        let mut out = Vec::new();
        let (mut j, end) = (a.toks.0 as usize, a.toks.1 as usize);
        while j + 3 < end {
            if toks[j].kind == Kind::Open
                && self.ident_is(j + 1, b"attr")
                && toks[j + 2].kind == Kind::Assign
            {
                let close = matching_close(toks, j, end);
                self.attribute_list(j + 3, close, &mut out);
                j = close;
            }
            j += 1;
        }
        out
    }

    /// Declarations that the attributes in `list` generate for `full`. The attributes written
    /// in `(attr := …)` of one that generates a declaration apply to both the source and the
    /// declarations generated, as in Mathlib.
    fn generated_by(
        &mut self,
        parent: Option<u32>,
        full: Option<&str>,
        kind: DeclKind,
        list: &[Attr],
    ) {
        if let Some(f) = full {
            self.ext_lemmas(parent, f, kind, list);
        }
        let kind = if kind == DeclKind::Lemma {
            DeclKind::Theorem
        } else {
            kind
        };
        for &a in list {
            // The declarations this attribute generates, which its inner attributes apply to,
            // and whether their names are approximate.
            let mut related: Vec<(String, DeclKind, bool)> = Vec::new();
            let (hint, idents) = self.attr_args(&a);
            let written = idents.first().map(|&j| {
                (
                    self.text(j),
                    Span::new(self.toks[j].start, self.toks[j].end),
                )
            });
            match self.span_text(a.name) {
                n @ ("to_additive" | "to_dual") => {
                    if hint.is_some() && hint != Some("existing") {
                        continue;
                    }
                    // An anonymous instance lives in the current namespace; only a written
                    // target can be named.
                    let anon;
                    let src = match full {
                        Some(f) => f,
                        None if written.is_some() => {
                            anon = format!("{}._", self.prefix);
                            anon.trim_start_matches('.')
                        }
                        None => continue,
                    };
                    let k = (n == "to_dual") as usize;
                    let parts = components(src);
                    let (last, pre) = parts
                        .split_last()
                        .map(|(l, p)| (*l, p))
                        .unwrap_or(("", &[]));
                    let ns = self.translate_namespace(k, pre);
                    let d = self.dict(k);
                    let target = crate::translate::target_name(last, &ns, written.map(|w| w.0), d);
                    self.register(k, src.to_string(), target.clone());
                    if hint != Some("existing") {
                        let sel = written.map_or(a.name, |w| w.1);
                        self.generated(parent, kind, &a, target.clone(), sel, written.is_none());
                    }
                    related.push((target, kind, written.is_none()));
                }
                "to_fun" => {
                    let Some(src) = full else {
                        continue;
                    };
                    let (target, sel) = match written {
                        Some((t, sel)) => {
                            let parts = components(src);
                            let pre: Vec<String> = parts[..parts.len().saturating_sub(1)]
                                .iter()
                                .map(|c| c.to_string())
                                .collect();
                            let d = self.dict(0);
                            (crate::translate::target_name("", &pre, Some(t), d), sel)
                        }
                        // `foo` gives `fun_foo`.
                        None => match src.rsplit_once('.') {
                            Some((namespace, last)) => (format!("{namespace}.fun_{last}"), a.name),
                            None => (format!("fun_{src}"), a.name),
                        },
                    };
                    self.generated(parent, kind, &a, target.clone(), sel, false);
                    related.push((target, kind, false));
                }
                "to_app" => {
                    if let Some(f) = full {
                        let name = format!("{f}_app");
                        self.generated(parent, DeclKind::Theorem, &a, name.clone(), a.name, false);
                        related.push((name, DeclKind::Theorem, false));
                    }
                }
                // `alias_in N k` on `A.B.c` drops the last `k` namespaces, by default as many as
                // `N` has, and puts `N` in their place.
                "alias_in" => {
                    let (Some(src), Some((namespace, _))) = (full, written) else {
                        continue;
                    };
                    let after = idents[0] + 1;
                    let count = (after < a.toks.1 as usize && self.toks[after].kind == Kind::Num)
                        .then(|| self.text(after).parse::<usize>().ok())
                        .flatten();
                    let inserted = components(namespace);
                    let count = count.unwrap_or(inserted.len());
                    let parts = components(src);
                    let Some((last, outer)) = parts.split_last() else {
                        continue;
                    };
                    if outer.len() < count {
                        continue;
                    }
                    let mut name: Vec<&str> = outer[..outer.len() - count].to_vec();
                    name.extend(inserted);
                    name.push(last);
                    self.generated(parent, kind, &a, name.join("."), a.name, false);
                }
                "simps" | "simps!" => {
                    self.parsed.needs_simps_context |= !idents.is_empty();
                    for &j in &idents {
                        let arg = self.text(j);
                        let sel = Span::new(self.toks[j].start, self.toks[j].end);
                        let (name, approximate) = match full {
                            Some(f) => self.simps_projection_name(parent, f, arg),
                            None => (self.qualify(arg), true),
                        };
                        self.generated(parent, DeclKind::Theorem, &a, name, sel, approximate);
                    }
                }
                "mk_iff" => match written {
                    Some((t, sel)) => {
                        let name = self.qualify(t);
                        self.generated(parent, DeclKind::Theorem, &a, name, sel, false);
                    }
                    None => {
                        if let Some(f) = full {
                            // `Foo` gives `foo_iff`.
                            let parts = components(f);
                            let last = parts.last().copied().unwrap_or("");
                            let mut name = parts[..parts.len().saturating_sub(1)].join(".");
                            if !name.is_empty() {
                                name.push('.');
                            }
                            let mut cs = last.chars();
                            if let Some(c) = cs.next() {
                                name.extend(c.to_lowercase());
                                name.push_str(cs.as_str());
                            }
                            name.push_str("_iff");
                            self.generated(parent, DeclKind::Theorem, &a, name, a.name, true);
                        }
                    }
                },
                "higher_order" => {
                    let (Some(f), Some((t, sel))) = (full, written) else {
                        continue;
                    };
                    let parts = components(f);
                    let mut name = parts[..parts.len().saturating_sub(1)].join(".");
                    if !name.is_empty() {
                        name.push('.');
                    }
                    name.push_str(t);
                    self.generated(parent, DeclKind::Theorem, &a, name, sel, false);
                }
                // `foo` gives `foo_assoc` and `foo_apply`.
                n @ ("reassoc" | "elementwise") => {
                    if let Some(f) = full {
                        let suffix = if n == "reassoc" { "assoc" } else { "apply" };
                        let name = format!("{f}_{suffix}");
                        self.generated(parent, DeclKind::Theorem, &a, name.clone(), a.name, false);
                        related.push((name, DeclKind::Theorem, false));
                    }
                }
                _ => {}
            }
            if related.is_empty() {
                continue;
            }
            let inner = self.inner_attrs(&a);
            if inner.is_empty() {
                continue;
            }
            if let Some(f) = full {
                self.generated_by(parent, Some(f), kind, &inner);
            }
            for (name, related_kind, approximate) in related {
                let first = self.parsed.decls.len();
                self.generated_by(parent, Some(&name), related_kind, &inner);
                if approximate {
                    for decl in &mut self.parsed.decls[first..] {
                        decl.approximate = true;
                    }
                }
            }
        }
    }

    /// The constructor `mk` that Lean adds to a structure without a written one. Its range is
    /// the structure's name with universe parameters.
    fn default_constructor(
        &mut self,
        parent: u32,
        full: &str,
        decl_id: Span,
        keyword: Span,
        attrs: (u32, u32),
    ) {
        self.push(Decl {
            kind: DeclKind::Constructor,
            name: Some(format!("{full}.mk")),
            generated: true,
            range: decl_id,
            selection: decl_id,
            keyword,
            signature: decl_id,
            type_: None,
            body: None,
            doc: None,
            attrs: (attrs.1, attrs.1),
            modifiers: 0,
            parent: Some(parent),
            origin: None,
            approximate: false,
            low_confidence: false,
        });
    }

    /// The first `where` at bracket depth zero in `[a, b)`.
    fn find_where(&self, a: usize, b: usize) -> Option<usize> {
        let toks = self.toks;
        let mut depth = 0i32;
        for j in a..b {
            match toks[j].kind {
                Kind::Open => depth += 1,
                Kind::Close => {
                    if depth > 0 {
                        depth -= 1
                    }
                }
                Kind::Ident if depth == 0 && toks[j].text(self.src) == b"where" => return Some(j),
                _ => {}
            }
        }
        None
    }

    /// Index of the `}` closing `.{u, v}` right after a declaration name, if present.
    fn universe_params(&self, p: usize, e: usize) -> Option<usize> {
        let toks = self.toks;
        if p + 1 < e
            && toks[p].kind == Kind::Dot
            && toks[p].start == toks[p - 1].end
            && toks[p + 1].kind == Kind::Open
            && self.src[toks[p + 1].start as usize] == b'{'
        {
            Some(matching_close(toks, p + 1, e))
        } else {
            None
        }
    }

    /// Whether `|` starts an equation, and the end of the lookahead. Cache failed lookaheads
    /// so a signature containing many absolute values is scanned only once.
    fn bar_is_alternative(&self, q: usize, e: usize) -> (bool, usize) {
        let toks = self.toks;
        let mut depth = 0i32;
        let mut j = q + 1;
        while j < e {
            match toks[j].kind {
                Kind::Open => depth += 1,
                Kind::Close if depth == 0 => return (false, j),
                Kind::Close => depth -= 1,
                Kind::Assign if depth == 0 => return (false, j),
                Kind::FatArrow if depth == 0 => return (true, j),
                // A closing absolute-value bar or a proposition operator cannot be a pattern.
                Kind::Bar if depth == 0 => {
                    if toks[j].lead && !toks[q].lead {
                        return (false, j);
                    }
                    if j + 1 < e && matches!(toks[j + 1].kind, Kind::Bar | Kind::Assign) {
                        return (false, j + 1);
                    }
                }
                Kind::Sym
                    if depth == 0
                        && matches!(
                            self.text(j),
                            "=" | "<"
                                | ">"
                                | "<="
                                | ">="
                                | "≤"
                                | "≥"
                                | "≠"
                                | "∧"
                                | "∨"
                                | "↔"
                                | "→"
                        ) =>
                {
                    return (false, j);
                }
                Kind::Ident
                    if depth == 0
                        && matches!(
                            toks[j].text(self.src),
                            b"where" | b"deriving" | b"fun" | b"match" | b"by"
                        ) =>
                {
                    return (false, j);
                }
                _ => {}
            }
            j += 1;
        }
        (false, e)
    }

    /// End of a multiline `by` block, starting at its first tactic.
    fn indented_tactic_end(&self, start: usize, e: usize) -> usize {
        let toks = self.toks;
        let indent = toks[start].col;
        let mut depth = 0i32;
        let mut line_col = indent;
        let mut pending_binds = Vec::new();
        let mut j = start;
        while j < e {
            let t = toks[j];
            if depth == 0 && ((t.lead && t.col < indent) || t.kind == Kind::Close) {
                break;
            }
            if t.lead {
                line_col = t.col;
                if depth == 0 && t.kind != Kind::Assign {
                    // A `have h : P` tactic can open a goal without an assignment.
                    pending_binds.retain(|&col| t.col > col);
                }
            }
            match t.kind {
                Kind::Open => depth += 1,
                Kind::Close => depth -= 1,
                Kind::Ident
                    if depth == 0
                        && matches!(
                            t.text(self.src),
                            b"let"
                                | b"have"
                                | b"obtain"
                                | b"set"
                                | b"letI"
                                | b"haveI"
                                | b"let_fun"
                                | b"suffices"
                                | b"replace"
                        ) =>
                {
                    pending_binds.push(line_col);
                }
                Kind::Ident if depth == 0 && t.text(self.src) == b"where" => break,
                Kind::Assign if depth == 0 && pending_binds.pop().is_none() => {
                    // The declaration's value may follow the last tactic on the same line.
                    break;
                }
                _ => {}
            }
            j += 1;
        }
        j
    }

    #[allow(clippy::too_many_arguments)]
    fn alias(
        &mut self,
        range: Span,
        keyword: Span,
        doc: Option<Span>,
        attrs: (u32, u32),
        mods: u16,
        p: usize,
        e: usize,
    ) {
        let toks = self.toks;
        let mut names = Vec::new();
        if p < e && toks[p].kind == Kind::Ident {
            let mut j = p;
            while j < e && toks[j].kind == Kind::Ident {
                names.push(j);
                j += 1;
            }
        } else if p < e && toks[p].kind == Kind::Open {
            let close = matching_close(toks, p, e);
            for j in p + 1..close {
                if toks[j].kind == Kind::Ident && toks[j].text(self.src) != b"_" {
                    names.push(j);
                }
            }
        }
        for j in names {
            let idx = self.simple(DeclKind::Alias, j, range, keyword, doc, attrs, mods, e);
            if attrs.0 < attrs.1 {
                let full = self.qualify(self.text(j));
                self.attribute_decls(Some(idx), Some(&full), DeclKind::Theorem, attrs);
            }
        }
    }

    /// `syntax`, `notation`, `macro`, `elab` with an explicit `(name := x)`, and the parser
    /// alias `syntax x := p`.
    #[allow(clippy::too_many_arguments)]
    fn syntax_decl(
        &mut self,
        d: DeclKw,
        range: Span,
        keyword: Span,
        doc: Option<Span>,
        attrs: (u32, u32),
        mods: u16,
        p: usize,
        e: usize,
    ) {
        let toks = self.toks;
        let kind = match d {
            DeclKw::Syntax => DeclKind::Syntax,
            DeclKw::Notation => DeclKind::Notation,
            DeclKw::Macro => DeclKind::Macro,
            _ => DeclKind::Elab,
        };
        if d == DeclKw::Syntax
            && p + 1 < e
            && toks[p].kind == Kind::Ident
            && toks[p + 1].kind == Kind::Assign
        {
            self.simple(kind, p, range, keyword, doc, attrs, mods, e);
            return;
        }
        // `macro` expands to `syntax` and `macro_rules`; Lean records the range from the keyword
        // on.
        let range = if d == DeclKw::Macro {
            Span::new(keyword.start, range.end)
        } else {
            range
        };
        let mut j = p;
        while j + 3 < e {
            let t = toks[j];
            if t.kind == Kind::Str {
                break;
            }
            if t.kind == Kind::Open
                && self.ident_is(j + 1, b"name")
                && toks[j + 2].kind == Kind::Assign
                && toks[j + 3].kind == Kind::Ident
            {
                self.simple(kind, j + 3, range, keyword, doc, attrs, mods, e);
                return;
            }
            j += 1;
        }
        let Some((short, approximate)) = self.syntax_name(self.span_text(keyword), p, e) else {
            return;
        };
        let mut name = self.qualify(&short);
        // Lean numbers a name that is taken, as `mkUnusedBaseName` does.
        let mut number = 0;
        while self
            .parsed
            .decls
            .iter()
            .any(|d| d.name.as_deref() == Some(&name))
        {
            number += 1;
            name = self.qualify(&format!("{short}_{number}"));
        }
        self.push(Decl {
            kind,
            name: Some(name),
            generated: true,
            range,
            selection: keyword,
            keyword,
            signature: Span::new(keyword.start, toks[e - 1].end),
            type_: None,
            body: None,
            doc,
            attrs,
            modifiers: mods,
            parent: None,
            origin: None,
            approximate,
            low_confidence: false,
        });
    }

    /// The name Lean derives for a syntax declaration without `(name := …)` from the pattern in
    /// `[p, e)` after `keyword`, as `mkNameFromParserSyntax` does: the category, then each atom
    /// trimmed, with spaces as `_` and its first letter capitalized, and `_` for each category
    /// or parser the pattern refers to. A notation's identifiers stand for terms. The name is
    /// approximate when the pattern holds a construct read here only in part.
    fn syntax_name(&self, keyword: &str, p: usize, e: usize) -> Option<(String, bool)> {
        let toks = self.toks;
        let mut j = p;
        // Precedence and options before the pattern.
        loop {
            if j < e && toks[j].kind == Kind::Colon {
                j = self.skip_precedence(j + 1, e);
            } else if j + 2 < e && toks[j].kind == Kind::Open && toks[j + 2].kind == Kind::Assign {
                j = matching_close(toks, j, e) + 1;
            } else {
                break;
            }
        }
        let mixfix = matches!(
            keyword,
            "infix" | "infixl" | "infixr" | "prefix" | "postfix"
        );
        let notation = mixfix || matches!(keyword, "notation" | "notation3");
        let top = |kind: Kind| (j..e).find(|&q| toks[q].kind == kind && self.depth_zero(j, q));
        // The end of the pattern and the category.
        let (end, category) = if notation {
            (top(Kind::FatArrow)?, "term".to_string())
        } else {
            let end = match keyword {
                "syntax" => e,
                _ => top(Kind::FatArrow)?,
            };
            if end < j + 2 || toks[end - 1].kind != Kind::Ident || toks[end - 2].kind != Kind::Colon
            {
                return None;
            }
            let category = self.text(end - 1);
            let category = category.rsplit('.').next().unwrap_or(category);
            (end - 2, category.to_string())
        };
        let atom = |q: usize| {
            let text = self.text(q);
            let inner = unescape(text.get(1..text.len().saturating_sub(1)).unwrap_or(""));
            let inner: String = inner
                .trim()
                .chars()
                .map(|c| if c.is_whitespace() { '_' } else { c })
                .collect();
            let mut chars = inner.chars();
            chars.next().map_or_else(String::new, |first| {
                first.to_ascii_uppercase().to_string() + chars.as_str()
            })
        };
        let mut out = category;
        let mut approximate = false;
        if mixfix {
            let op = (j..end).find(|&q| toks[q].kind == Kind::Str)?;
            approximate = op != j || op + 1 != end;
            let op = atom(op);
            out += &match keyword {
                "prefix" => format!("{op}_"),
                "postfix" => format!("_{op}"),
                _ => format!("_{op}_"),
            };
            return Some((escape_component(&out), approximate));
        }
        let macro_args = matches!(keyword, "macro" | "elab");
        let mut q = j;
        while q < end {
            let t = toks[q];
            match t.kind {
                Kind::Str => out += &atom(q),
                Kind::Ident => {
                    let next_open = q + 1 < end
                        && toks[q + 1].kind == Kind::Open
                        && toks[q + 1].start == t.end
                        && self.src[t.end as usize] == b'(';
                    // `x:stx` in a macro, unless the colon starts a precedence, as in `term:max`.
                    let binder = macro_args
                        && q + 2 < end
                        && toks[q + 1].kind == Kind::Colon
                        && !(self.is_precedence(q + 2) && toks[q + 2].kind != Kind::Open);
                    if binder {
                        q += 2;
                        continue;
                    }
                    if next_open {
                        // A parser that takes arguments, as `sepBy(term, ",")`, names nothing
                        // itself; `unicode(" ≥ ", " >= ")` names its first atom only.
                        if self.text(q) == "unicode" {
                            let close = matching_close(toks, q + 1, end);
                            if let Some(s) = (q + 2..close).find(|&s| toks[s].kind == Kind::Str) {
                                out += &atom(s);
                            }
                            q = close + 1;
                            continue;
                        }
                        approximate |= notation;
                    } else if self.text(q) != "allowTrailingSep" {
                        out.push('_');
                    }
                    // A precedence, as in `term:max`, and in `notation3` a scoped term, as in
                    // `r:67:(scoped f => sum f)`.
                    q += 1;
                    while q + 1 < end && toks[q].kind == Kind::Colon {
                        if toks[q + 1].kind == Kind::Open && self.ident_is(q + 2, b"scoped") {
                            q = matching_close(toks, q + 1, end) + 1;
                        } else if self.is_precedence(q + 1) {
                            q = self.skip_precedence(q + 1, end);
                        } else {
                            break;
                        }
                    }
                    continue;
                }
                // `notation3` items in parentheses: binders, or `(x ", " * => foldr …)`.
                Kind::Open if keyword == "notation3" => {
                    let close = matching_close(toks, q, end);
                    let arrow = (q + 1..close).find(|&a| toks[a].kind == Kind::FatArrow);
                    out.push('_');
                    if let Some(arrow) = arrow {
                        for s in q + 1..arrow {
                            if toks[s].kind == Kind::Str {
                                out += &atom(s);
                            }
                        }
                    }
                    q = close + 1;
                    continue;
                }
                Kind::Open if notation => approximate = true,
                // `p,*` and `p,+` separate repetitions with commas. `macro` and `elab`
                // expand them to `sepBy(p, ",", ", ")` first, whose two atoms name as `,,`;
                // a `syntax` command names them unexpanded, and they add nothing.
                Kind::Comma
                    if q + 1 < end
                        && toks[q + 1].start == t.end
                        && matches!(self.text(q + 1), "*" | "+") =>
                {
                    if macro_args {
                        out += ",,";
                    }
                    q += 2;
                    continue;
                }
                _ => {}
            }
            q += 1;
        }
        Some((escape_component(&out), approximate))
    }

    /// Whether the token at `q` is a precedence: a number, `max`, `arg`, `lead`, `min`,
    /// `min1` or a parenthesized expression.
    fn is_precedence(&self, q: usize) -> bool {
        let t = self.toks[q];
        t.kind == Kind::Num
            || t.kind == Kind::Open && self.src[t.start as usize] == b'('
            || t.kind == Kind::Ident
                && matches!(
                    self.text(q),
                    "max" | "arg" | "lead" | "min" | "min1" | "prec"
                )
    }

    /// The token after a precedence that starts at `q`, as `65`, `max` or `(max + 1)`.
    fn skip_precedence(&self, q: usize, e: usize) -> usize {
        if q >= e || !self.is_precedence(q) {
            return q;
        }
        let mut q = match self.toks[q].kind {
            Kind::Open => matching_close(self.toks, q, e) + 1,
            _ => q + 1,
        };
        // `max+1`, `arg-1`.
        while q + 1 < e
            && self.toks[q].kind == Kind::Sym
            && matches!(self.text(q), "+" | "-")
            && self.toks[q + 1].kind == Kind::Num
        {
            q += 2;
        }
        q
    }

    /// Whether no bracket opened at or after `a` is still open at `q`.
    fn depth_zero(&self, a: usize, q: usize) -> bool {
        let mut depth = 0i32;
        for t in &self.toks[a..q] {
            match t.kind {
                Kind::Open => depth += 1,
                Kind::Close => depth -= 1,
                _ => {}
            }
        }
        depth == 0
    }

    /// `toParent` projections from `extends` entries in `[a, b)`. Entries that are not a plain
    /// application of a name (`G ≃ H`) are skipped: their projection name depends on notation.
    fn parents(&mut self, parent: u32, full: &str, class_range: Span, a: usize, b: usize) {
        let toks = self.toks;
        let mut entry = a;
        let mut depth = 0i32;
        let mut plain = true;
        let mut j = a;
        while j <= b {
            let at_end = j == b || j >= toks.len();
            if !at_end {
                match toks[j].kind {
                    Kind::Open => depth += 1,
                    Kind::Close => depth -= 1,
                    Kind::Sym | Kind::FatArrow | Kind::Bar if depth == 0 && j > entry => {
                        plain = false
                    }
                    _ => {}
                }
            }
            if at_end || (depth == 0 && toks[j].kind == Kind::Comma) {
                if entry < j {
                    let named = entry + 1 < j
                        && toks[entry].kind == Kind::Ident
                        && toks[entry + 1].kind == Kind::Colon;
                    let sel = Span::new(
                        toks[entry].start,
                        if named {
                            toks[entry].end
                        } else {
                            toks[j - 1].end
                        },
                    );
                    let mut base = if named { entry + 2 } else { entry };
                    if base < j && toks[base].kind == Kind::Sym && toks[base].text(self.src) == b"@"
                    {
                        base += 1;
                    }
                    let parent_name = (plain && base < j && toks[base].kind == Kind::Ident)
                        .then(|| self.text(base).to_string());
                    let info = self.parsed.structures.entry(full.to_string()).or_default();
                    info.namespace.clone_from(&self.prefix);
                    if let Some(name) = parent_name {
                        info.parents.push(name);
                    } else {
                        info.unknown_parents = true;
                    }
                    let proj = if named {
                        Some(self.text(entry).to_string())
                    } else {
                        let mut k = entry;
                        if k < j
                            && toks[k].kind == Kind::Sym
                            && self.src[toks[k].start as usize] == b'@'
                        {
                            k += 1;
                        }
                        (plain && k < j && toks[k].kind == Kind::Ident)
                            .then(|| format!("to{}", last_component(self.text(k))))
                    };
                    if let Some(proj) = proj {
                        self.push(Decl {
                            kind: DeclKind::ParentProjection,
                            name: Some(format!("{full}.{proj}")),
                            generated: true,
                            range: class_range,
                            selection: sel,
                            keyword: sel,
                            signature: sel,
                            type_: None,
                            body: None,
                            doc: None,
                            attrs: (0, 0),
                            modifiers: 0,
                            parent: Some(parent),
                            origin: None,
                            approximate: false,
                            low_confidence: false,
                        });
                    }
                }
                entry = j + 1;
                plain = true;
                if at_end {
                    break;
                }
            }
            j += 1;
        }
    }

    /// Splits `[a, b)` into items that begin at lines indented like the first item. A doc
    /// comment, attributes and modifiers stay with the item they precede; match alternatives
    /// and termination clauses stay with the item before them.
    fn items(&self, a: usize, b: usize) -> Vec<(usize, usize)> {
        let toks = self.toks;
        let mut out = Vec::new();
        if a >= b {
            return out;
        }
        let col = toks[a].col;
        let mut start = a;
        let mut content = false;
        let mut depth = 0i32;
        let mut attr_depth = 0i32;
        let mut block_at_col = false;
        for j in a..b {
            let t = toks[j];
            if j > a && t.lead && t.col <= col && depth == 0 {
                let p = &toks[j - 1];
                if p.kind == Kind::Ident && matches!(p.text(self.src), b"do" | b"by") {
                    // `go := do` followed by items at the column of `go`: Lean reads every
                    // following line at that column as part of the block.
                    block_at_col = true;
                }
            }
            let continues = block_at_col
                || t.kind == Kind::Bar
                || (t.kind == Kind::Ident
                    && matches!(t.text(self.src), b"termination_by" | b"decreasing_by"));
            // A new item starts at the item column after a complete term, or at a doc comment
            // there, and begins with a name or a binder.
            let new_item =
                j > start && depth == 0 && t.lead && t.col == col && content && !continues && {
                    let head = skip_chain(self.src, toks, j);
                    let item_like = head < b
                        && match toks[head].kind {
                            Kind::Ident => {
                                matches!(
                                    classify(toks[head].text(self.src)),
                                    Kw::None | Kw::SoftCommand
                                )
                            }
                            Kind::Open => !toks[head].attr,
                            _ => false,
                        };
                    let after_term = t.kind == Kind::Doc || {
                        let mut k = j - 1;
                        while k > start && toks[k].kind == Kind::Doc {
                            k -= 1;
                        }
                        ends_term_at(self.src, toks, k)
                    };
                    item_like && after_term
                };
            if new_item {
                out.push((start, j));
                start = j;
                content = false;
            }
            let chain = attr_depth > 0
                || (t.kind == Kind::Open && t.attr)
                || t.kind == Kind::Doc
                || (t.kind == Kind::Ident && matches!(classify(t.text(self.src)), Kw::Modifier(_)));
            match t.kind {
                Kind::Open => {
                    depth += 1;
                    if t.attr || attr_depth > 0 {
                        attr_depth += 1;
                    }
                }
                Kind::Close => {
                    if depth > 0 {
                        depth -= 1
                    }
                    if attr_depth > 0 {
                        attr_depth -= 1;
                    }
                }
                _ => {}
            }
            if !chain {
                content = true;
            }
        }
        out.push((start, b));
        out
    }

    fn find_structure(&self, name: &str, namespace: &str) -> Option<(String, &StructureInfo)> {
        let lookup = |key: &str| {
            self.parsed
                .structures
                .get(key)
                .or_else(|| self.ctx.and_then(|c| c.structures.get(key)))
        };
        let mut prefix = namespace;
        loop {
            let key = if let Some(root) = name.strip_prefix("_root_.") {
                root.to_string()
            } else if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}.{name}")
            };
            if let Some(info) = lookup(&key) {
                return Some((key, info));
            }
            if prefix.is_empty() || name.starts_with("_root_.") {
                return None;
            }
            prefix = prefix.rsplit_once('.').map_or("", |(p, _)| p);
        }
    }

    /// Add known fields of a parent. A missing or ambiguous parent stays unresolved.
    fn structure_fields(
        &self,
        name: &str,
        namespace: &str,
        visited: &mut std::collections::HashSet<String>,
        fields: &mut std::collections::HashSet<String>,
    ) -> bool {
        let Some((key, info)) = self.find_structure(name, namespace) else {
            return false;
        };
        if !visited.insert(key.clone()) {
            return false;
        }
        fields.extend(info.fields.iter().cloned());
        let mut complete = !info.unknown_parents;
        for parent in &info.parents {
            complete &= self.structure_fields(parent, &info.namespace, visited, fields);
        }
        visited.remove(&key);
        complete
    }

    /// Resolve an explicitly requested projection on a directly annotated structure type.
    /// Default projection recursion and inferred result types still require elaboration.
    fn simps_projection_name(
        &self,
        parent: Option<u32>,
        full: &str,
        projection: &str,
    ) -> (String, bool) {
        let fallback = || (format!("{full}_{projection}"), true);
        let Some(decl) = parent.and_then(|p| self.parsed.decls.get(p as usize)) else {
            return fallback();
        };
        let Some(ty) = decl.type_ else {
            return fallback();
        };
        let start = self.toks.partition_point(|t| t.start < ty.start);
        let end = self.toks.partition_point(|t| t.start < ty.end);
        if start >= end || self.toks[start].kind != Kind::Ident {
            return fallback();
        }
        // An arrow or top-level operator makes this an expression rather than a direct type application.
        let mut depth = 0i32;
        for t in &self.toks[start + 1..end] {
            match t.kind {
                Kind::Open => depth += 1,
                Kind::Close => depth -= 1,
                Kind::Sym | Kind::FatArrow | Kind::Colon | Kind::Comma if depth == 0 => {
                    return fallback();
                }
                _ => {}
            }
        }
        let Some((target, _)) = self.find_structure(self.text(start), &self.prefix) else {
            return fallback();
        };
        let matches = |config: &&SimpsProjectionConfig| {
            self.find_structure(&config.target, &config.namespace)
                .is_some_and(|(name, _)| name == target)
        };
        let mut configs: Vec<_> = self
            .parsed
            .simps_projections
            .iter()
            .filter(matches)
            .collect();
        if configs.is_empty()
            && let Some(ctx) = self.ctx
        {
            configs.extend(ctx.simps_projections.iter().filter(matches));
        }
        if configs.is_empty() {
            return fallback();
        }
        let prefix = configs[0].prefixes.contains(projection);
        if configs
            .iter()
            .any(|c| c.prefixes.contains(projection) != prefix)
        {
            return fallback();
        }
        if prefix {
            let (namespace, short) = full.rsplit_once('.').unwrap_or(("", full));
            let name = if namespace.is_empty() {
                format!("{projection}_{short}")
            } else {
                format!("{namespace}.{projection}_{short}")
            };
            (name, false)
        } else if !projection.contains('_') {
            (format!("{full}_{projection}"), false)
        } else {
            fallback()
        }
    }

    /// Fields and an explicit constructor of a structure body in `[a, b)`.
    /// Returns true if the constructor is written (`mk ::`).
    fn fields(&mut self, parent: u32, full: &str, a: usize, b: usize, extends: bool) -> bool {
        let toks = self.toks;
        let mut a = a;
        let mut ctor = false;
        let info = self.parsed.structures.entry(full.to_string()).or_default();
        info.namespace.clone_from(&self.prefix);
        let parents = info.parents.clone();
        let mut inherited = std::collections::HashSet::new();
        let mut complete = !info.unknown_parents;
        for name in parents {
            complete &= self.structure_fields(
                &name,
                &self.prefix,
                &mut std::collections::HashSet::new(),
                &mut inherited,
            );
        }
        // Explicit constructor `mods ident binders* ::`.
        let c = skip_chain(self.src, toks, a);
        if c < b && toks[c].kind == Kind::Ident {
            let mut j = c + 1;
            while j < b && toks[j].kind == Kind::Open {
                j = matching_close(toks, j, b) + 1;
            }
            if j < b && toks[j].kind == Kind::ColonColon {
                let sel = Span::new(toks[c].start, toks[c].end);
                let (doc, attrs, mods) = self.modifiers(a, c);
                self.push(Decl {
                    kind: DeclKind::Constructor,
                    name: Some(format!("{full}.{}", self.text(c))),
                    generated: false,
                    range: sel,
                    selection: sel,
                    keyword: sel,
                    signature: Span::new(toks[c].start, toks[j].end),
                    type_: None,
                    body: None,
                    doc,
                    attrs,
                    modifiers: mods,
                    parent: Some(parent),
                    origin: None,
                    approximate: false,
                    low_confidence: false,
                });
                ctor = true;
                a = j + 1;
            }
        }
        for (s, e) in self.items(a, b) {
            let c = skip_chain(self.src, toks, s);
            if c >= e {
                continue;
            }
            let (doc, attrs, mods) = self.modifiers(s, c);
            let t = toks[c];
            let mut names = Vec::new();
            let mut type_ = None;
            let mut approximate = false;
            match t.kind {
                Kind::Open => {
                    // `(x y : T)`, `{K : Type} [inst : DecidableEq K]`: every binder group.
                    let mut g = c;
                    while g < e && toks[g].kind == Kind::Open && !toks[g].attr {
                        let close = matching_close(toks, g, e);
                        let mut j = g + 1;
                        while j < close && toks[j].kind == Kind::Ident {
                            names.push(j);
                            j += 1;
                        }
                        if j < close && toks[j].kind == Kind::Colon && j + 1 < close {
                            type_ = Some(Span::new(toks[j + 1].start, toks[close - 1].end));
                        }
                        g = close + 1;
                    }
                }
                Kind::Ident => {
                    let mut depth = 0i32;
                    let mut colon = None;
                    let mut assign = None;
                    for j in c + 1..e {
                        match toks[j].kind {
                            Kind::Open => depth += 1,
                            Kind::Close => depth -= 1,
                            Kind::Colon if depth == 0 && colon.is_none() => colon = Some(j),
                            Kind::Assign if depth == 0 => {
                                assign = Some(j);
                                break;
                            }
                            _ => {}
                        }
                    }
                    if colon.is_none() && assign.is_some() && extends {
                        self.parsed.needs_structure_context = true;
                        let name = self.text(c).replace(['«', '»'], "");
                        self.parsed
                            .structures
                            .get_mut(full)
                            .unwrap()
                            .fields
                            .insert(name.clone());
                        // A documented default still belongs to the inherited field. If a
                        // parent's source is unavailable, keep the candidate but mark it uncertain.
                        if inherited.contains(&name) {
                            continue;
                        }
                        approximate = !complete;
                    }
                    if colon.is_some() || assign.is_some() {
                        names.push(c);
                        let end = assign.unwrap_or(e);
                        if let Some(col) = colon
                            && col + 1 < end
                        {
                            type_ = Some(Span::new(toks[col + 1].start, toks[end - 1].end));
                        }
                    }
                }
                _ => {}
            }
            for j in names {
                let sel = Span::new(toks[j].start, toks[j].end);
                let short_name = self.text(j).replace(['«', '»'], "");
                self.parsed
                    .structures
                    .get_mut(full)
                    .unwrap()
                    .fields
                    .insert(short_name.clone());
                let field_name = format!("{full}.{short_name}");
                let field_idx = self.parsed.decls.len() as u32;
                self.push(Decl {
                    kind: DeclKind::Field,
                    name: Some(field_name.clone()),
                    generated: false,
                    range: sel,
                    selection: sel,
                    keyword: sel,
                    signature: Span::new(toks[s].start, toks[e - 1].end),
                    type_,
                    body: None,
                    doc,
                    attrs,
                    modifiers: mods,
                    parent: Some(parent),
                    origin: None,
                    approximate,
                    low_confidence: false,
                });
                if attrs.0 < attrs.1 {
                    self.attribute_decls(
                        Some(field_idx),
                        Some(&field_name),
                        DeclKind::Theorem,
                        attrs,
                    );
                }
            }
        }
        ctor
    }

    /// Constructors of an inductive type in `[a, b)`.
    fn constructors(&mut self, parent: u32, full: &str, a: usize, b: usize) {
        let toks = self.toks;
        let mut starts = Vec::new();
        let mut depth = 0i32;
        let mut j = a;
        let mut stop = b;
        while j < b {
            let t = toks[j];
            match t.kind {
                Kind::Open => depth += 1,
                Kind::Close => {
                    if depth > 0 {
                        depth -= 1
                    }
                }
                Kind::Bar if depth == 0 => {
                    if j > a && toks[j - 1].kind == Kind::Doc {
                        starts.push((j - 1, j));
                    } else {
                        starts.push((j, j));
                    }
                }
                Kind::Ident
                    if depth == 0
                        && t.lead
                        && matches!(
                            t.text(self.src),
                            b"with" | b"deriving" | b"monotonicity_by"
                        ) =>
                {
                    stop = j;
                    break;
                }
                _ => {}
            }
            j += 1;
        }
        for (k, &(s, bar)) in starts.iter().enumerate() {
            let e = starts.get(k + 1).map_or(stop, |x| x.0);
            let mut c = skip_chain(self.src, toks, bar + 1);
            // A modifier keyword is the constructor's name unless a name follows it.
            while c > bar + 1
                && toks[c - 1].kind == Kind::Ident
                && matches!(classify(toks[c - 1].text(self.src)), Kw::Modifier(_))
                && !(c < e && toks[c].kind == Kind::Ident)
            {
                c -= 1;
            }
            if c >= e || toks[c].kind != Kind::Ident {
                continue;
            }
            let (_, attrs, mods) = self.modifiers(bar + 1, c);
            let doc = (toks[s].kind == Kind::Doc).then(|| Span::new(toks[s].start, toks[s].end));
            let sel = Span::new(toks[c].start, toks[c].end);
            let mut depth = 0i32;
            let mut type_ = None;
            for q in c + 1..e {
                match toks[q].kind {
                    Kind::Open => depth += 1,
                    Kind::Close => depth -= 1,
                    Kind::Colon if depth == 0 => {
                        if q + 1 < e {
                            type_ = Some(Span::new(toks[q + 1].start, toks[e - 1].end));
                        }
                        break;
                    }
                    _ => {}
                }
            }
            self.push(Decl {
                kind: DeclKind::Constructor,
                name: Some(format!("{full}.{}", self.text(c))),
                generated: false,
                range: Span::new(toks[s].start, toks[e - 1].end),
                selection: sel,
                keyword: Span::new(toks[bar].start, toks[bar].end),
                signature: Span::new(toks[bar].start, toks[e - 1].end),
                type_,
                body: None,
                doc,
                attrs,
                modifiers: mods,
                parent: Some(parent),
                origin: None,
                approximate: false,
                low_confidence: false,
            });
        }
    }

    /// `deriving instance C₁, C₂ for T₁, T₂` in `[p, e)`: an instance of each class for each
    /// type, named as for a `deriving` clause in the current namespace, with the type as its
    /// range, the class as its keyword and, when the file declares the type before the
    /// command, the type as its parent.
    /// A class or a type with arguments, or one that may stand for a namespace prefix, gives
    /// an approximate name. So does a type the file does not declare: when the class and the
    /// type both come from other projects, Lean adds the project's suffix, as in
    /// `instFromJsonPUnit_mathlib`.
    fn deriving_command(&mut self, p: usize, e: usize) {
        let toks = self.toks;
        if !self.ident_is(p, b"instance") {
            return;
        }
        let Some(for_) = (p + 1..e).find(|&q| self.ident_is(q, b"for") && self.depth_zero(p, q))
        else {
            return;
        };
        // The comma-separated items in `[a, b)` that start with a name, and whether arguments
        // follow it.
        let items = |a: usize, b: usize| {
            let mut out = Vec::new();
            let (mut start, mut depth) = (a, 0i32);
            for q in a..=b {
                if q == b || depth == 0 && toks[q].kind == Kind::Comma {
                    if start < q && toks[start].kind == Kind::Ident {
                        out.push((start, q > start + 1));
                    }
                    start = q + 1;
                    continue;
                }
                match toks[q].kind {
                    Kind::Open => depth += 1,
                    Kind::Close => depth -= 1,
                    _ => {}
                }
            }
            out
        };
        let classes = items(p + 1, for_);
        let types = items(for_ + 1, e);
        let namespace = self.prefix.clone();
        let prefixes = namespace_prefixes(&namespace);
        // The part a name gives an instance name: empty if it may be a namespace prefix, which
        // is certain only if it is one as written.
        let part = |written: &str| {
            let last = written.rsplit('.').next().unwrap_or(written);
            let seen = prefixes.contains(&written);
            let may_be_seen = prefixes.iter().any(|p| p.rsplit('.').next() == Some(last));
            match may_be_seen {
                true => (String::new(), !seen),
                false => (capitalize_ascii(last), false),
            }
        };
        for &(t, type_arguments) in &types {
            let (type_part, type_unsure) = part(self.text(t));
            let span = Span::new(toks[t].start, toks[t].end);
            let (full, declared) = self.attribute_target(self.text(t));
            let parent = declared
                .then(|| {
                    let decls = &self.parsed.decls;
                    decls
                        .iter()
                        .position(|d| !d.generated && d.name.as_deref() == Some(full.as_str()))
                })
                .flatten()
                .map(|index| index as u32);
            for &(c, class_arguments) in &classes {
                let (class_part, class_unsure) = part(self.text(c));
                let short = format!("inst{class_part}{type_part}");
                let name = self.qualify(&short);
                let approximate =
                    type_arguments || class_arguments || type_unsure || class_unsure || !declared;
                self.push(Decl {
                    kind: DeclKind::Instance,
                    name: Some(name),
                    generated: true,
                    range: span,
                    selection: span,
                    keyword: Span::new(toks[c].start, toks[c].end),
                    signature: span,
                    type_: None,
                    body: None,
                    doc: None,
                    attrs: (0, 0),
                    modifiers: 0,
                    parent,
                    origin: None,
                    approximate,
                    low_confidence: false,
                });
            }
        }
    }

    /// The instances that the `deriving` clause of the type `full` in `[a, b)` asks for,
    /// named as Lean names an instance after its type `C T`: `inst`, then the class and the
    /// type, each capitalized and left out if it is the namespace or one of its prefixes. The
    /// namespace is the one the declaration opens, or the enclosing one if its name is
    /// `rooted` in `_root_`. Lean records the class name as their range. A class with
    /// arguments, which may add to the name, or one that may stand for a prefix gives an
    /// approximate name.
    fn derived_instances(&mut self, parent: u32, full: &str, rooted: bool, a: usize, b: usize) {
        let toks = self.toks;
        let mut depth = 0i32;
        let mut clause = None;
        for j in a..b {
            match toks[j].kind {
                Kind::Open => depth += 1,
                Kind::Close => depth -= 1,
                Kind::Ident if depth == 0 && toks[j].text(self.src) == b"deriving" => {
                    clause = Some(j);
                    break;
                }
                _ => {}
            }
        }
        let Some(clause) = clause else {
            return;
        };
        let (opened, last) = full.rsplit_once('.').unwrap_or(("", full));
        let enclosing = self.prefix.clone();
        let namespace = if rooted { enclosing.as_str() } else { opened };
        let prefixes = namespace_prefixes(namespace);
        let type_part = match prefixes.contains(&full) {
            true => String::new(),
            false => capitalize_ascii(last),
        };
        let definition = matches!(
            self.parsed.decls[parent as usize].kind,
            DeclKind::Def | DeclKind::Abbrev
        );
        let enumeration = self.is_enumeration(parent);
        let mut j = clause + 1;
        while j < b && toks[j].kind == Kind::Ident {
            let class = self.text(j);
            let span = Span::new(toks[j].start, toks[j].end);
            j += 1;
            let mut approximate = j < b && toks[j].kind != Kind::Comma && !toks[j].lead;
            // The arguments of a class, as in `deriving Algebra K`.
            while j < b && toks[j].kind != Kind::Comma && !toks[j].lead {
                j += 1;
            }
            let class_last = class.rsplit('.').next().unwrap_or(class);
            let seen = prefixes.contains(&class);
            let may_be_seen = prefixes
                .iter()
                .any(|prefix| prefix.rsplit('.').next() == Some(class_last));
            approximate |= may_be_seen && !seen;
            let class_part = match may_be_seen {
                true => String::new(),
                false => capitalize_ascii(class_last),
            };
            let short = format!("inst{class_part}{type_part}");
            let name = match namespace.is_empty() {
                true => short,
                false => format!("{namespace}.{short}"),
            };
            // The handlers for a structure or an inductive type define the instance's function
            // as an auxiliary, except `DecidableEq` on an enumeration, which compares indices.
            let auxiliary = match class_last {
                _ if definition => None,
                "BEq" => Some("beq"),
                "Repr" => Some("repr"),
                "Hashable" => Some("hash"),
                "DecidableEq" if !enumeration => Some("decEq"),
                _ => None,
            };
            let auxiliary = auxiliary.map(|function| format!("{name}.{function}"));
            for (kind, name) in [(DeclKind::Instance, Some(name)), (DeclKind::Def, auxiliary)] {
                let Some(name) = name else { continue };
                self.push(Decl {
                    kind,
                    name: Some(name),
                    generated: true,
                    range: span,
                    selection: span,
                    keyword: span,
                    signature: span,
                    type_: None,
                    body: None,
                    doc: None,
                    attrs: (0, 0),
                    modifiers: 0,
                    parent: Some(parent),
                    origin: None,
                    approximate,
                    low_confidence: false,
                });
            }
            match j < b && toks[j].kind == Kind::Comma {
                true => j += 1,
                false => break,
            }
        }
    }

    /// Whether the declaration `parent` is an enumeration as Lean defines it: an inductive type
    /// outside `Prop` without parameters or indices whose constructors, which follow it, have
    /// no fields.
    fn is_enumeration(&self, parent: u32) -> bool {
        let decls = &self.parsed.decls;
        let p = &decls[parent as usize];
        if p.kind != DeclKind::Inductive {
            return false;
        }
        let header_end = p.type_.map_or(p.signature.end, |t| t.start);
        let mut header = &self.src[p.selection.end as usize..header_end as usize];
        // Universe parameters, as in `Foo.{u}`, are not parameters of the type.
        if let Some(rest) = header.strip_prefix(b".{")
            && let Some(close) = rest.iter().position(|&c| c == b'}')
        {
            header = &rest[close + 1..];
        }
        let parameters = header
            .iter()
            .any(|&c| !c.is_ascii_whitespace() && c != b':');
        let sort = |t: &[u8]| {
            let t = std::str::from_utf8(t).unwrap_or("");
            (t.starts_with("Type") || t.starts_with("Sort"))
                && !t.contains('→')
                && !t.contains("->")
        };
        let type_ = p
            .type_
            .map(|t| self.src[t.start as usize..t.end as usize].trim_ascii());
        if parameters || type_.is_some_and(|t| !sort(t)) {
            return false;
        }
        let constructors: Vec<&Decl> = decls[parent as usize + 1..]
            .iter()
            .filter(|d| d.parent == Some(parent) && d.kind == DeclKind::Constructor)
            .collect();
        // A constructor without fields is its name alone, or its name typed as the type itself.
        let own = &self.src[p.selection.start as usize..p.selection.end as usize];
        let fieldless = |c: &&Decl| match c.type_ {
            None => c.signature.end == c.selection.end,
            Some(t) => {
                let between = &self.src[c.selection.end as usize..t.start as usize];
                between
                    .iter()
                    .all(|&b| b.is_ascii_whitespace() || b == b':')
                    && self.src[t.start as usize..t.end as usize].trim_ascii() == own
            }
        };
        !constructors.is_empty() && constructors.iter().all(fieldless)
    }

    /// `where` declarations after the `where` at `w`, up to `b`.
    fn where_decls(&mut self, parent: u32, full: &str, w: usize, b: usize) {
        let toks = self.toks;
        let mut stop = b;
        for j in w + 1..b {
            if toks[j].lead && toks[j].kind == Kind::Ident && toks[j].text(self.src) == b"deriving"
            {
                stop = j;
                break;
            }
        }
        for (s, e) in self.items(w + 1, stop) {
            let c = skip_chain(self.src, toks, s);
            if c >= e || toks[c].kind != Kind::Ident {
                continue;
            }
            if matches!(toks[c].text(self.src), b"termination_by" | b"decreasing_by") {
                continue;
            }
            let (doc, attrs, mods) = self.modifiers(s, c);
            let sel = Span::new(toks[c].start, toks[c].end);
            let mut depth = 0i32;
            let mut body = None;
            let mut colon = None;
            for q in c + 1..e {
                match toks[q].kind {
                    Kind::Open => depth += 1,
                    Kind::Close => depth -= 1,
                    Kind::Colon if depth == 0 && colon.is_none() => colon = Some(q),
                    Kind::Assign | Kind::Bar if depth == 0 => {
                        body = Some(q);
                        break;
                    }
                    _ => {}
                }
            }
            let sig_end = body.unwrap_or(e).max(c + 1) - 1;
            let name = format!("{full}.{}", self.text(c));
            // Lean's range for a `where` declaration ends before `termination_by`.
            let mut e = e;
            for q in body.unwrap_or(c) + 1..e {
                let t = toks[q];
                if t.lead
                    && t.kind == Kind::Ident
                    && match t.text(self.src) {
                        b"termination_by" | b"decreasing_by" => true,
                        b"finally" => t.col <= toks[c].col,
                        _ => false,
                    }
                {
                    e = q;
                    break;
                }
            }
            let idx = self.push(Decl {
                kind: DeclKind::WhereDecl,
                name: Some(name.clone()),
                generated: false,
                // Lean's range for a `where` declaration starts at its name.
                range: Span::new(toks[c].start, toks[e - 1].end),
                selection: sel,
                keyword: sel,
                signature: Span::new(toks[c].start, toks[sig_end].end),
                type_: colon
                    .filter(|&x| x < sig_end)
                    .map(|x| Span::new(toks[x + 1].start, toks[sig_end].end)),
                body: body.map(|x| Span::new(toks[x].start, toks[e - 1].end)),
                doc,
                attrs,
                modifiers: mods,
                parent: Some(parent),
                origin: None,
                approximate: false,
                low_confidence: false,
            });
            if let Some(bd) = body {
                self.let_recs(idx, &name, bd + 1, e);
            }
        }
    }

    /// `let rec` declarations in `[a, b)`. One `let rec` may declare several functions separated
    /// by a comma at the end of a line. A declaration ends before the next line indented no more
    /// than the line of its `let`.
    fn let_recs(&mut self, parent: u32, full: &str, a: usize, b: usize) {
        let toks = self.toks;
        let mut j = a;
        while j + 2 < b {
            if !(self.ident_is(j, b"let") && self.ident_is(j + 1, b"rec")) {
                j += 1;
                continue;
            }
            let mut k = j;
            while k > a && !toks[k].lead {
                k -= 1;
            }
            let line_col = toks[k].col;
            let keyword = Span::new(toks[j].start, toks[j + 1].end);
            let mut c = skip_chain(self.src, toks, j + 2);
            let first_col = if c < b { toks[c].col } else { 0 };
            j += 2;
            while c < b && toks[c].kind == Kind::Ident {
                let mut end = c + 1;
                let mut depth = 0i32;
                let mut next = None;
                while end < b
                    && !(toks[end].lead && toks[end].col <= line_col && toks[end].kind != Kind::Bar)
                {
                    match toks[end].kind {
                        Kind::Open => depth += 1,
                        Kind::Close => depth -= 1,
                        Kind::Comma if depth == 0 && end + 1 < b && toks[end + 1].lead => {
                            let n2 = skip_chain(self.src, toks, end + 1);
                            if n2 < b
                                && toks[n2].kind == Kind::Ident
                                && toks[n2].col.abs_diff(first_col) <= 1
                            {
                                next = Some(n2);
                                break;
                            }
                        }
                        _ => {}
                    }
                    end += 1;
                }
                let sel = Span::new(toks[c].start, toks[c].end);
                let mut depth = 0i32;
                let mut body = None;
                for q in c + 1..end {
                    match toks[q].kind {
                        Kind::Open => depth += 1,
                        Kind::Close => depth -= 1,
                        Kind::Assign | Kind::Bar if depth == 0 => {
                            body = Some(q);
                            break;
                        }
                        _ => {}
                    }
                }
                let sig_end = body.unwrap_or(end).max(c + 1) - 1;
                for q in body.unwrap_or(c) + 1..end {
                    let t = toks[q];
                    if t.lead
                        && t.kind == Kind::Ident
                        && match t.text(self.src) {
                            b"termination_by" | b"decreasing_by" => true,
                            b"finally" => t.col <= line_col,
                            _ => false,
                        }
                    {
                        end = q;
                        break;
                    }
                }
                let name = format!("{full}.{}", self.text(c));
                let idx = self.push(Decl {
                    kind: DeclKind::LetRec,
                    name: Some(name.clone()),
                    generated: false,
                    range: Span::new(toks[c].start, toks[end - 1].end),
                    selection: sel,
                    keyword,
                    signature: Span::new(toks[c].start, toks[sig_end].end),
                    type_: None,
                    body: body.map(|x| Span::new(toks[x].start, toks[end - 1].end)),
                    doc: None,
                    attrs: (0, 0),
                    modifiers: 0,
                    parent: Some(parent),
                    origin: None,
                    approximate: false,
                    low_confidence: false,
                });
                // A `let rec` inside this one is named after it (`f.go.loop`).
                if let Some(bd) = body {
                    self.let_recs(idx, &name, bd + 1, end);
                }
                j = end.max(c + 1);
                match next {
                    Some(n2) => c = n2,
                    None => break,
                }
            }
        }
    }
}
