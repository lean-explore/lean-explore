//! The section scope in force at each declaration of a file.
//!
//! A declaration's statement is more than its own source: the `variable` commands in force
//! add objects and assumptions, `include` and `omit` add and remove them, and `namespace`
//! and `open` decide what its names refer to. The scanner reports those commands in file
//! order; this module replays them and records the scope in force at each declaration.

use super::binders::{
    Binder, binder_groups, merge_binders, normalize, parse_binders, split_binder, type_key,
};
use super::classes::Classes;
use super::names::free_names;
use super::slice;
use super::text::{blank_comments, first_word, is_space, mask_strings, strip_end, words};
use super::tokens::{TokenIndex, is_identifier_character};
use crate::lexer::{self, Kind};
use crate::refs::notation::{Part, Reach, Written, read_command};
use crate::scan::{Command, CommandKind};
use std::collections::HashSet;
use std::sync::Arc;

/// A command that changes the scope and can be limited to one declaration with `… in`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeCommand {
    Variable,
    Open,
    Include,
    Omit,
}

/// An `include` or `omit` command: the variable names it lists, and the keys of the
/// instances that an `omit` selects by type among the binders in force at that command.
#[derive(Clone, Debug)]
struct Change {
    include: bool,
    names: Vec<String>,
    keys: HashSet<u64>,
}

/// A notation that the file declares, as statements use it: the tokens of its patterns and
/// the names its expansion mentions. `local notation "⟪" x ", " y "⟫" => inner 𝕜 x y` is
/// written with `⟪`, `,` and `⟫` and mentions `inner` and `𝕜`, so a declaration that writes
/// `⟪v, w⟫` mentions `𝕜`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Notation {
    /// The tokens of each of its patterns, in order.
    pub patterns: Vec<Vec<String>>,
    /// The names its expansion mentions freely, without the names its pattern binds.
    pub names: Vec<String>,
    /// For a `scoped` notation, the namespace that brings it into force.
    pub scoped: Option<String>,
}

impl Notation {
    /// The notation a command in namespace `namespace` declares, if its expansion is written
    /// down.
    fn read(source: &[u8], written: &Written, namespace: &str) -> Option<Notation> {
        let patterns: Vec<Vec<String>> = written
            .patterns
            .iter()
            .map(|pattern| {
                pattern
                    .iter()
                    .filter_map(|part| match part {
                        Part::Atom(atom) => Some(atom.clone()),
                        Part::Hole => None,
                    })
                    .collect::<Vec<_>>()
            })
            .filter(|atoms| !atoms.is_empty())
            .collect();
        let bound: HashSet<String> = written.bound.iter().cloned().collect();
        let mut names: Vec<String> = written
            .expansions
            .iter()
            .flat_map(|span| free_names(&blank_antiquotations(slice(source, *span)), &bound))
            .collect();
        names.sort();
        names.dedup();
        let scoped = match &written.reach {
            // A bare `scoped` takes the namespace the command is in.
            Reach::Scoped(written) if written.is_empty() => Some(namespace.to_string()),
            Reach::Scoped(written) => Some(written.clone()),
            _ => None,
        };
        (!patterns.is_empty() && !names.is_empty()).then_some(Notation {
            patterns,
            names,
            scoped,
        })
    }
}

/// The namespaces that `open` commands name, each as written.
pub(super) fn opened_namespaces(opens: &[String]) -> Vec<&str> {
    opens
        .iter()
        .flat_map(|open| open.split_whitespace().skip(1))
        .filter(|word| !matches!(*word, "scoped" | "hiding" | "renaming" | "in"))
        .map(|word| word.trim_matches(|c| c == '(' || c == ')'))
        .collect()
}

/// Whether the scoped syntax of `namespace` is in force in namespace `current` with the
/// namespaces `opened` open: where `namespace` is the current one, encloses it, or is opened,
/// by its full name or by a name relative to the current namespace.
pub(super) fn namespace_in_force(namespace: &str, current: &str, opened: &[&str]) -> bool {
    current == namespace
        || current.starts_with(namespace) && current[namespace.len()..].starts_with('.')
        || opened.iter().any(|name| {
            namespace == *name
                || namespace.ends_with(name)
                    && namespace[..namespace.len() - name.len()].ends_with('.')
        })
}

/// A macro's quotation with its antiquotations blanked. `$s` and `$(quote m)` are syntax
/// that the macro computes, not names the expansion mentions.
fn blank_antiquotations(quotation: &str) -> String {
    let mut out = String::with_capacity(quotation.len());
    let mut chars = quotation.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '$' {
            out.push(c);
            continue;
        }
        out.push(' ');
        match chars.peek() {
            Some('(' | '[') => {
                let mut depth = 0usize;
                for c in chars.by_ref() {
                    out.push(match c.is_whitespace() {
                        true => c,
                        false => ' ',
                    });
                    match c {
                        '(' | '[' => depth += 1,
                        ')' | ']' => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 {
                        break;
                    }
                }
            }
            _ => {
                while let Some(&c) = chars.peek() {
                    if !is_identifier_character(c) {
                        break;
                    }
                    out.push(' ');
                    chars.next();
                }
            }
        }
    }
    out
}

/// What one `section`, `namespace` or `mutual` adds to the scope.
#[derive(Clone, Debug, Default)]
struct Frame {
    binders: Vec<Binder>,
    opens: Vec<String>,
    changes: Vec<Change>,
    notations: Vec<Notation>,
}

/// The scope in force at one declaration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scope {
    /// The namespace the scanner reports at the declaration's command.
    pub namespace: String,
    /// The `open` commands in force, each with its whitespace collapsed.
    pub opens: Vec<String>,
    /// The variables in force, with redeclarations resolved.
    pub binders: Vec<Binder>,
    /// Variables that `include` adds whether or not they are mentioned.
    pub included: HashSet<String>,
    /// Variables, and named instances, that `omit` removes.
    pub omitted: HashSet<String>,
    /// Positions in `binders` of the instances that `omit [...]` removes by their type.
    pub omitted_positions: HashSet<usize>,
    /// The notations the file declares before the declaration that are still in force.
    pub notations: Vec<Notation>,
    /// The notation tokens with letters in force. This and the next two fields are filled in
    /// by [`statement_contexts`] from the whole project and its context files.
    ///
    /// [`statement_contexts`]: super::statement_contexts
    pub tokens: Arc<TokenIndex>,
    /// The first tokens in force of term syntax that an elaborator expands.
    pub elaborated: Arc<TokenIndex>,
    /// The classes of the project and its context files.
    pub classes: Arc<Classes>,
}

/// Replays the scope commands of a file.
#[derive(Clone, Debug)]
pub struct ScopeTracker {
    frames: Vec<Frame>,
}

impl Default for ScopeTracker {
    fn default() -> Self {
        ScopeTracker {
            frames: vec![Frame::default()],
        }
    }
}

impl ScopeTracker {
    /// A tracker at the top of a file, outside every section.
    pub fn new() -> Self {
        ScopeTracker::default()
    }

    /// Enters a `section`, `namespace` or `mutual` block.
    pub fn push(&mut self) {
        self.frames.push(Frame::default());
    }

    /// Leaves the innermost block. The file's own frame is never left.
    pub fn pop(&mut self) {
        if self.frames.len() > 1 {
            self.frames.pop();
        }
    }

    /// The variables in force, with redeclarations resolved.
    fn binders(&self) -> Vec<Binder> {
        merge_binders(self.frames.iter().flat_map(|frame| &frame.binders))
    }

    /// Applies one scope command, written out with its keyword, to the innermost frame.
    /// Comments inside the command are not read.
    pub fn apply(&mut self, kind: ScopeCommand, text: &str) {
        let text = &blank_comments(text);
        let body = first_word(text).and_then(|(_, rest)| rest).unwrap_or("");
        match kind {
            ScopeCommand::Variable => {
                let binders = parse_binders(body);
                self.innermost().binders.extend(binders);
            }
            ScopeCommand::Open => {
                let open = normalize(text);
                self.innermost().opens.push(open);
            }
            ScopeCommand::Include | ScopeCommand::Omit => {
                let change = self.change(kind == ScopeCommand::Include, body);
                self.innermost().changes.push(change);
            }
        }
    }

    /// Records a notation declared by the command just read. A `local` notation ends with
    /// its section; any other stays to the end of the file.
    pub fn declare(&mut self, notation: Notation, local: bool) {
        let frame = match local {
            true => self.innermost(),
            false => &mut self.frames[0],
        };
        frame.notations.push(notation);
    }

    fn innermost(&mut self) -> &mut Frame {
        self.frames
            .last_mut()
            .expect("the file's frame is never left")
    }

    /// Reads an `include` or `omit` command. A bracketed group names an instance, by its name
    /// (`omit [i : Fintype α]`) or by its type (`omit [Fintype α]`); a type selects the
    /// instances declared so far, not one declared later.
    fn change(&self, include: bool, body: &str) -> Change {
        let mut names: Vec<String> = words(&remove_square_groups(&mask_strings(body)))
            .map(String::from)
            .collect();
        let mut keys = HashSet::new();
        let selectors: Vec<&str> = binder_groups(body)
            .into_iter()
            .filter(|&(bracket, _)| bracket == '[')
            .map(|(_, inner)| inner)
            .collect();
        if !selectors.is_empty() {
            let binders = self.binders();
            for inner in selectors {
                let (selector_names, selector_type) = split_binder(inner);
                let instances = binders.iter().filter(|binder| binder.is_instance());
                if selector_names.is_empty() {
                    let wanted = type_key(selector_type);
                    keys.extend(
                        instances
                            .filter(|binder| type_key(&binder.type_) == wanted)
                            .map(|binder| binder.key),
                    );
                } else {
                    keys.extend(
                        instances
                            .filter(|binder| {
                                binder
                                    .names
                                    .iter()
                                    .any(|name| selector_names.contains(&name.as_str()))
                            })
                            .map(|binder| binder.key),
                    );
                    names.extend(selector_names.into_iter().map(String::from));
                }
            }
        }
        Change {
            include,
            names,
            keys,
        }
    }

    /// The scope in force, at a command whose namespace is `namespace`. Of the `include` and
    /// `omit` commands about a variable, the latest decides, as in Lean.
    pub fn snapshot(&self, namespace: &str) -> Scope {
        let binders = self.binders();
        let mut named = std::collections::HashMap::new();
        for binder in &binders {
            for name in &binder.names {
                named.insert(name.as_str(), binder.key);
            }
        }
        let mut included: HashSet<String> = HashSet::new();
        let mut omitted: HashSet<String> = HashSet::new();
        let mut omitted_keys: HashSet<u64> = HashSet::new();
        for change in self.frames.iter().flat_map(|frame| &frame.changes) {
            if change.include {
                for name in &change.names {
                    included.insert(name.clone());
                    omitted.remove(name);
                    if let Some(key) = named.get(name.as_str()) {
                        omitted_keys.remove(key);
                    }
                }
            } else {
                omitted.extend(change.names.iter().cloned());
                omitted_keys.extend(&change.keys);
                for name in &change.names {
                    included.remove(name);
                }
                for (name, key) in &named {
                    if change.keys.contains(key) {
                        included.remove(*name);
                    }
                }
            }
        }
        let omitted_positions = binders
            .iter()
            .enumerate()
            .filter(|(_, binder)| omitted_keys.contains(&binder.key))
            .map(|(position, _)| position)
            .collect();
        let opens: Vec<String> = self
            .frames
            .iter()
            .flat_map(|frame| frame.opens.iter().cloned())
            .collect();
        let opened = opened_namespaces(&opens);
        // A scoped notation is in force only where its namespace is.
        let notations = self
            .frames
            .iter()
            .flat_map(|frame| &frame.notations)
            .filter(|notation| {
                notation
                    .scoped
                    .as_deref()
                    .is_none_or(|scoped| namespace_in_force(scoped, namespace, &opened))
            })
            .cloned()
            .collect();
        Scope {
            namespace: namespace.to_string(),
            opens,
            binders,
            included,
            omitted,
            omitted_positions,
            notations,
            tokens: Arc::default(),
            elaborated: Arc::default(),
            classes: Arc::default(),
        }
    }

    /// The scope with commands limited to one declaration applied on top.
    fn snapshot_with(&mut self, pending: &[(ScopeCommand, String)], namespace: &str) -> Scope {
        if pending.is_empty() {
            return self.snapshot(namespace);
        }
        self.push();
        for (kind, text) in pending {
            self.apply(*kind, text);
        }
        let scope = self.snapshot(namespace);
        self.pop();
        scope
    }
}

/// `text` with every `[…]` replaced by a space; brackets do not nest.
fn remove_square_groups(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        match rest[open..].find(']') {
            Some(close) => {
                out.push_str(&rest[..open]);
                out.push(' ');
                rest = &rest[open + close + 1..];
            }
            None => {
                out.push_str(&rest[..open + 1]);
                rest = &rest[open + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// How the replay treats a command.
enum Role {
    /// `namespace`, `section` or `mutual`; true for `mutual`.
    Frame(bool),
    End,
    Scope(ScopeCommand),
    Other,
}

fn role(kind: CommandKind, text: &str) -> Role {
    match kind {
        CommandKind::Namespace | CommandKind::Section => Role::Frame(false),
        CommandKind::Mutual => Role::Frame(true),
        CommandKind::End => Role::End,
        CommandKind::Variable => Role::Scope(ScopeCommand::Variable),
        CommandKind::Open => Role::Scope(ScopeCommand::Open),
        // The scanner reports `include` and `omit` as other commands.
        CommandKind::Other => match first_word(text) {
            Some(("include", _)) => Role::Scope(ScopeCommand::Include),
            Some(("omit", _)) => Role::Scope(ScopeCommand::Omit),
            _ => Role::Other,
        },
        _ => Role::Other,
    }
}

/// How many scopes a `namespace`, `section` or `end` command opens or closes: one per
/// component of its name, as the lexer reads it. A dot inside `«»` separates nothing, so
/// `namespace «A.B»` opens one scope. Comments are not part of the name.
fn depth(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    lexer::lex(bytes, &mut tokens);
    let mut code = tokens
        .iter()
        .filter(|token| !matches!(token.kind, Kind::Doc | Kind::ModDoc));
    let Some(name) = code.nth(1).filter(|token| token.kind == Kind::Ident) else {
        return 1;
    };
    let mut escaped = false;
    let mut components = 1;
    for c in text[name.start as usize..name.end as usize].chars() {
        match c {
            '«' => escaped = true,
            '»' => escaped = false,
            '.' if !escaped => components += 1,
            _ => {}
        }
    }
    components
}

/// Whether a command ends in `in`, which limits it to the command that follows.
fn wraps_next(text: &str) -> bool {
    text.strip_suffix("in")
        .and_then(|before| before.chars().next_back())
        .is_some_and(is_space)
}

/// The scope in force at each command of a file that is not itself a scope command, keyed
/// by the byte offset where the command starts, in file order.
///
/// A scope command ending in `in` applies to the command it wraps only: the next
/// declaration, or every declaration of the `mutual` block that follows. Other commands
/// ending in `in`, such as `set_option … in`, wrap the same declaration and are passed over.
/// A scope command that is itself wrapped by any of them, as `open Nat` in
/// `include n in open Nat` or `set_option … in open Nat`, ends with its wrapper and changes
/// nothing. `namespace A.B` opens two scopes and `end A.B` closes two.
pub fn scopes_at_declarations(
    source: &[u8],
    commands: &[Command],
    namespaces: &[String],
) -> Vec<(u32, Scope)> {
    let mut tracker = ScopeTracker::new();
    let mut scopes = Vec::new();
    let mut pending: Vec<(ScopeCommand, String)> = Vec::new();
    let mut wrapped = false;
    let mut buffer = Vec::new();
    for command in commands {
        let end = (command.range.end as usize).min(source.len());
        let raw = &source[(command.range.start as usize).min(end)..end];
        let decoded = String::from_utf8_lossy(raw);
        let text = strip_end(&decoded);
        let wraps = wraps_next(text);
        match role(command.kind, text) {
            Role::Frame(mutual) => {
                for _ in 0..depth(text) {
                    tracker.push();
                }
                // `include h in mutual … end` covers the whole block.
                if mutual {
                    for (kind, text) in &pending {
                        tracker.apply(*kind, text);
                    }
                }
                pending.clear();
                wrapped = false;
            }
            Role::End => {
                for _ in 0..depth(text) {
                    tracker.pop();
                }
            }
            Role::Scope(kind) if wraps => {
                pending.push((kind, strip_end(&text[..text.len() - 2]).to_string()));
                wrapped = true;
            }
            Role::Scope(kind) => {
                if !wrapped {
                    tracker.apply(kind, text);
                }
                pending.clear();
                wrapped = false;
            }
            Role::Other if wraps => wrapped = true,
            Role::Other => {
                let namespace = namespaces
                    .get(command.namespace as usize)
                    .map_or("", String::as_str);
                scopes.push((
                    command.range.start,
                    tracker.snapshot_with(&pending, namespace),
                ));
                pending.clear();
                wrapped = false;
                for written in read_command(source, command, &mut buffer) {
                    if let Some(notation) = Notation::read(source, &written, namespace) {
                        tracker.declare(notation, matches!(written.reach, Reach::Local { .. }));
                    }
                }
            }
        }
    }
    scopes
}

/// The scope at the command a declaration starting at `start` belongs to: the last one
/// recorded at or before it, or an empty scope.
pub fn scope_for(scopes: &[(u32, Scope)], start: u32) -> Option<&Scope> {
    let after = scopes.partition_point(|(offset, _)| *offset <= start);
    after.checked_sub(1).map(|index| &scopes[index].1)
}
