//! The section scope in force at each declaration of a file.
//!
//! A declaration's statement is more than its own source: the `variable` commands in force
//! add objects and assumptions, `include` and `omit` add and remove them, and `namespace`
//! and `open` decide what its names refer to. The scanner reports those commands in file
//! order; this module replays them and records the scope in force at each declaration.

use super::binders::{
    Binder, binder_groups, merge_binders, normalize, parse_binders, split_binder, type_key,
};
use super::text::{blank_comments, first_word, is_space, mask_strings, strip_end, words};
use crate::scan::{Command, CommandKind};
use std::collections::HashSet;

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

/// What one `section`, `namespace` or `mutual` adds to the scope.
#[derive(Clone, Debug, Default)]
struct Frame {
    binders: Vec<Binder>,
    opens: Vec<String>,
    changes: Vec<Change>,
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
    pub fn apply(&mut self, kind: ScopeCommand, text: &str) {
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
        Scope {
            namespace: namespace.to_string(),
            opens: self
                .frames
                .iter()
                .flat_map(|frame| frame.opens.iter().cloned())
                .collect(),
            binders,
            included,
            omitted,
            omitted_positions,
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
/// component of its name. Comments are not part of the name.
fn depth(text: &str) -> usize {
    let blanked = blank_comments(text);
    words(&blanked)
        .nth(1)
        .map_or(1, |name| name.split('.').count())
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
