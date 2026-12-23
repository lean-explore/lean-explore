//! Replays the scope commands of a file: `variable`, `open`, `include`, `omit`, sections,
//! namespaces and local notation.

use super::binders::{Binder, binder_groups, declare, parse_binders, split_binder};
use super::hints::BinderFacts;
use super::text::{blank_comments, mask_strings, mentioned_names, normalize, strip, words};
use super::type_key::type_key;
use super::unicode::{is_space, is_word};
use super::variables::{NameSet, Variables};
use crate::{CommandKind, Parsed};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// An `include` or an `omit`: the names it lists, and the binders that an `omit` selects by
/// type among those in force at the command.
struct Change {
    include: bool,
    names: Vec<String>,
    keys: HashSet<u32>,
}

/// What one section or namespace adds to the scope.
#[derive(Default)]
struct Frame {
    /// All binders in force, those of the enclosing scopes included.
    binders: Rc<Vec<Rc<Binder>>>,
    opens: Vec<String>,
    changes: Vec<Change>,
    notations: Vec<String>,
}

/// The scope in force at a declaration, without its namespace.
#[derive(Default)]
pub struct Scope {
    pub opens: Vec<String>,
    pub binders: Rc<Vec<Rc<Binder>>>,
    /// The names the binders declare.
    pub variables: Variables,
    /// What each binder mentions, by its position.
    pub facts: Vec<BinderFacts>,
    /// Variables that `include` adds whether or not they are mentioned.
    pub included: NameSet,
    /// Variables that `omit` removes.
    pub omitted: NameSet,
    /// Per binder, whether `omit` removes it, by its name or by its type.
    pub is_omitted: Vec<bool>,
    /// The local notation commands in force, as written.
    pub notations: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Variable,
    Open,
    Include,
    Omit,
}

struct Tracker {
    frames: Vec<Frame>,
    next_key: u32,
    /// The scope in force, until a command changes it.
    current: Option<Rc<Scope>>,
}

impl Tracker {
    fn push(&mut self) {
        let binders = Rc::clone(self.binders());
        self.frames.push(Frame {
            binders,
            ..Frame::default()
        });
    }

    fn pop(&mut self) {
        if self.frames.len() > 1 {
            self.frames.pop();
            self.current = None;
        }
    }

    fn frame(&mut self) -> &mut Frame {
        self.current = None;
        self.frames.last_mut().expect("the file's own frame stays")
    }

    fn binders(&self) -> &Rc<Vec<Rc<Binder>>> {
        &self
            .frames
            .last()
            .expect("the file's own frame stays")
            .binders
    }

    fn apply(&mut self, kind: Kind, text: &str) {
        let trimmed = text.trim_start_matches(is_space);
        let body = trimmed
            .split_once(is_space)
            .map_or("", |(_, rest)| rest.trim_start_matches(is_space));
        match kind {
            Kind::Variable => {
                let binders = parse_binders(body, &mut self.next_key);
                let merged = Rc::make_mut(&mut self.frame().binders);
                for binder in binders {
                    declare(merged, binder);
                }
            }
            Kind::Open => self.frame().opens.push(normalize(text)),
            Kind::Include | Kind::Omit => {
                let change = self.change(kind == Kind::Include, body);
                self.frame().changes.push(change);
            }
        }
    }

    fn change(&self, include: bool, body: &str) -> Change {
        let masked = mask_strings(body);
        let mut names: Vec<String> = words(&outside_brackets(&masked))
            .map(str::to_owned)
            .collect();
        let mut keys = HashSet::new();
        for (_, inner) in binder_groups(body).into_iter().filter(|(b, _)| *b == '[') {
            let (selected, type_) = split_binder(inner);
            let wanted = type_key(type_);
            let instances = self.binders().iter().filter(|binder| binder.is_instance());
            // `omit [i : Fintype α]` names one instance, and `omit [Fintype α]` selects by
            // type among the instances declared so far.
            let matching = instances.filter(|binder| match selected.is_empty() {
                true => type_key(&binder.type_) == wanted,
                false => binder
                    .names
                    .iter()
                    .any(|name| selected.contains(&name.as_str())),
            });
            keys.extend(matching.map(|binder| binder.key));
            names.extend(selected.into_iter().map(str::to_owned));
        }
        Change {
            include,
            names,
            keys,
        }
    }

    fn scope(&mut self) -> Rc<Scope> {
        if self.current.is_none() {
            self.current = Some(Rc::new(self.snapshot()));
        }
        self.current.clone().expect("it was just set")
    }

    fn snapshot(&self) -> Scope {
        let binders = Rc::clone(self.binders());
        let named: HashMap<&str, u32> = binders
            .iter()
            .flat_map(|binder| binder.names.iter().map(|name| (name.as_str(), binder.key)))
            .collect();
        let mut included: HashSet<&str> = HashSet::new();
        let mut omitted: HashSet<&str> = HashSet::new();
        let mut omitted_keys: HashSet<u32> = HashSet::new();
        // The latest command about a variable decides, as in Lean.
        for change in self.frames.iter().flat_map(|frame| &frame.changes) {
            let names = change.names.iter().map(String::as_str);
            if change.include {
                for name in names {
                    included.insert(name);
                    omitted.remove(name);
                    named.get(name).map(|key| omitted_keys.remove(key));
                }
                continue;
            }
            for name in names {
                omitted.insert(name);
                included.remove(name);
            }
            omitted_keys.extend(&change.keys);
            included.retain(|name| !named.get(name).is_some_and(|key| change.keys.contains(key)));
        }
        let variables = Variables::of(&binders);
        let omitted = variables.set(omitted.iter().copied());
        let facts = BinderFacts::of(&binders, &variables, &named);
        Scope {
            opens: self
                .frames
                .iter()
                .flat_map(|frame| frame.opens.clone())
                .collect(),
            is_omitted: binders
                .iter()
                .zip(&facts)
                .map(|(binder, facts)| {
                    omitted_keys.contains(&binder.key) || facts.names.meets(&omitted)
                })
                .collect(),
            facts,
            included: variables.set(included.iter().copied()),
            omitted,
            variables,
            binders,
            notations: self
                .frames
                .iter()
                .flat_map(|frame| frame.notations.clone())
                .collect(),
        }
    }

    /// The scope with commands that apply to one declaration only on top.
    fn scope_with(&mut self, pending: &[(Kind, String)]) -> Rc<Scope> {
        if pending.is_empty() {
            return self.scope();
        }
        self.push();
        for (kind, text) in pending {
            self.apply(*kind, text);
        }
        let scope = self.scope();
        self.pop();
        scope
    }
}

/// The text with each `[…]` replaced by a space.
fn outside_brackets(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let Some(close) = rest[open..].find(']') else {
            break;
        };
        out.push_str(&rest[..open]);
        out.push(' ');
        rest = &rest[open + close + 1..];
    }
    out + rest
}

/// How many scopes a `namespace` or an `end` opens or closes: `namespace A.B` opens two.
fn depth(text: &str) -> usize {
    let text = blank_comments(text);
    words(&text)
        .nth(1)
        .map_or(1, |name| name.split('.').count())
}

/// Whether a command applies to the next one only, as `include h in` does.
fn wraps_next(text: &str) -> bool {
    text.strip_suffix("in")
        .is_some_and(|before| before.ends_with(is_space))
}

/// Whether a command declares notation that holds in its section only.
fn is_local_notation(text: &str) -> bool {
    let text = blank_comments(text);
    let mut rest = text.trim_start_matches(is_space);
    while let Some(attribute) = rest.strip_prefix("@[") {
        let Some(end) = attribute.find(']') else {
            return false;
        };
        rest = attribute[end + 1..].trim_start_matches(is_space);
    }
    let Some(rest) = rest
        .strip_prefix("local")
        .filter(|rest| rest.starts_with(is_space))
    else {
        return false;
    };
    let rest = rest.trim_start_matches(is_space);
    let keyword = &rest[..rest.find(|c| !is_word(c)).unwrap_or(rest.len())];
    matches!(
        keyword,
        "notation" | "notation3" | "infix" | "infixl" | "infixr" | "prefix" | "postfix"
    )
}

/// The scope at a command that is not itself a scope command.
pub struct ScopeAt<'p> {
    /// Where the command starts.
    pub start: u32,
    pub namespace: &'p str,
    pub scope: Rc<Scope>,
}

/// Visits the scope in force at each declaration of a file, in file order. One at a time is
/// kept: a file can change its scope before every declaration.
///
/// A scope command ending in `in` applies to the command it wraps only: the next
/// declaration, or all of the `mutual` block that follows. Other commands ending in `in`,
/// such as `set_option … in`, wrap the same declaration and are passed over, and a scope
/// command wrapped by any of them ends with its wrapper and changes nothing.
pub fn visit_scopes<'p>(source: &[u8], parsed: &'p Parsed, mut visit: impl FnMut(ScopeAt<'p>)) {
    let mut tracker = Tracker {
        frames: vec![Frame::default()],
        next_key: 0,
        current: None,
    };
    let mut pending: Vec<(Kind, String)> = Vec::new();
    let mut wrapped = false;
    for command in &parsed.commands {
        let range = command.range.start as usize..command.range.end as usize;
        let text = String::from_utf8_lossy(&source[range]);
        let text = text.trim_end_matches(is_space);
        let wraps = wraps_next(text);
        let scoped = match (command.kind, words(text).next()) {
            (CommandKind::Variable, _) => Some(Kind::Variable),
            (CommandKind::Open, _) => Some(Kind::Open),
            (CommandKind::Other, Some("include")) => Some(Kind::Include),
            (CommandKind::Other, Some("omit")) => Some(Kind::Omit),
            _ => None,
        };
        match (command.kind, scoped) {
            (CommandKind::Namespace | CommandKind::Section | CommandKind::Mutual, _) => {
                for _ in 0..depth(text) {
                    tracker.push();
                }
                if command.kind == CommandKind::Mutual {
                    for (kind, text) in &pending {
                        tracker.apply(*kind, text);
                    }
                }
            }
            (CommandKind::End, _) => {
                for _ in 0..depth(text) {
                    tracker.pop();
                }
                continue;
            }
            (_, Some(kind)) if wraps => {
                let wrapper = text[..text.len() - 2].trim_end_matches(is_space);
                pending.push((kind, wrapper.to_owned()));
                wrapped = true;
                continue;
            }
            (_, Some(kind)) => {
                if !wrapped {
                    tracker.apply(kind, text);
                }
            }
            _ if wraps => {
                wrapped = true;
                continue;
            }
            _ => {
                visit(ScopeAt {
                    start: command.range.start,
                    namespace: &parsed.namespaces[command.namespace as usize],
                    scope: tracker.scope_with(&pending),
                });
                // Wrapped by `set_option … in` it still holds afterwards.
                if is_local_notation(text) {
                    let notation = strip(&blank_comments(text)).to_owned();
                    tracker.frame().notations.push(notation);
                }
            }
        }
        pending.clear();
        wrapped = false;
    }
}

/// The names a text mentions that are variables.
pub fn mentioned(text: &str, variables: &Variables) -> NameSet {
    let mut names = variables.set([]);
    mentioned_names(text, |name| variables.mark(name, &mut names));
    names
}
