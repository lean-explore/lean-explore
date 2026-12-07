//! Notation tokens that change what a statement mentions.
//!
//! A token with letters in it, such as `→L[` in `E →L[𝕜] F` or `C(` in `C(X, Y)`: Lean reads
//! the longest token it knows, so the letters are part of the token and name no variable.
//!
//! The first token of `scoped` or `local` term syntax that an elaborator expands, such as
//! `MDiffAt`: what the elaborated term uses is not written, so a statement that writes it is
//! approximated.
//!
//! Both are read from the notation commands of the project and its context files: a plain
//! notation is in force everywhere, a `local` one in its file, and a `scoped` one where its
//! namespace is open.

use super::File;
use super::classes::Classes;
use super::scope::{Scope, namespace_in_force, opened_namespaces};
use super::text::{char_at, char_before};
use crate::chars::{ASCII, ID_FIRST, ID_REST, is_id_first_wide, is_id_rest_wide};
use crate::refs::notation::{Part, Reach, read_notations};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Whether `c` can continue an identifier.
pub(super) fn is_identifier_character(c: char) -> bool {
    match c.is_ascii() {
        true => ASCII[c as usize] & ID_REST != 0,
        false => is_id_rest_wide(c as u32),
    }
}

/// Whether Lean reads `token`, written in `text` at byte `at`, as that token. A token that
/// begins like an identifier is not read inside a longer identifier (`hatα` in `hatαβ`); any
/// other token is read whatever follows it (`⟫_` in `⟫_ℝ`).
pub(super) fn reads_token(text: &str, at: usize, token: &str) -> bool {
    if !token.chars().next().is_some_and(is_identifier_character) {
        return true;
    }
    let ends_word = token
        .chars()
        .next_back()
        .is_some_and(is_identifier_character);
    let joined_before =
        char_before(text, at).is_some_and(|c| is_identifier_character(c) || c == '.');
    let joined_after = char_at(text, at + token.len()).is_some_and(is_identifier_character);
    !joined_before && !(ends_word && joined_after)
}

/// Whether `c` can start an identifier.
fn is_identifier_start(c: char) -> bool {
    match c.is_ascii() {
        true => ASCII[c as usize] & ID_FIRST != 0,
        false => is_id_first_wide(c as u32),
    }
}

/// Whether an atom holds letters that a reading of identifiers would take for a name: it
/// has a letter and is not an identifier itself.
fn has_letters(atom: &str) -> bool {
    atom.chars().any(is_identifier_start) && !atom.chars().all(is_identifier_character)
}

/// A token that a notation command of a file declares.
struct Found {
    atom: String,
    reach: Reach,
    /// Whether the token starts syntax whose expansion is not written down.
    opaque: bool,
}

/// The tokens that the notation commands of one file declare: the atoms with letters, and
/// the leading atoms of `scoped` and `local` syntax that an elaborator expands.
fn file_tokens(file: &File<'_>) -> Vec<Found> {
    let mut found = Vec::new();
    for written in read_notations(file.source, file.commands) {
        let reach = match written.reach {
            // A bare `scoped` takes the namespace the command is in.
            Reach::Scoped(namespace) if namespace.is_empty() => {
                let at = file
                    .commands
                    .partition_point(|command| command.range.start <= written.offset);
                let command = at.checked_sub(1).map(|index| &file.commands[index]);
                Reach::Scoped(
                    command
                        .and_then(|command| file.namespaces.get(command.namespace as usize))
                        .cloned()
                        .unwrap_or_default(),
                )
            }
            reach => reach,
        };
        // Only syntax that a namespace or the file brings in counts as reading the context:
        // global syntax of this kind (`Type*`, `calc`, the coercion arrows, `(` and `{` of
        // Mathlib's term extensions) is written in most statements and elaborates the terms
        // it is given.
        let brought_in = !matches!(reach, Reach::Everywhere);
        for pattern in &written.patterns {
            for (position, part) in pattern.iter().enumerate() {
                let Part::Atom(atom) = part else {
                    continue;
                };
                let opaque = written.is_opaque && brought_in && position == 0;
                if opaque || has_letters(atom) {
                    found.push(Found {
                        atom: atom.clone(),
                        reach: reach.clone(),
                        opaque,
                    });
                }
            }
        }
    }
    found
}

/// Tokens by where they are in force.
#[derive(Debug, Default)]
struct Reaching {
    everywhere: Vec<String>,
    scoped: HashMap<String, Vec<String>>,
    /// Per file of the project, the tokens of its `local` notations.
    local: Vec<Vec<String>>,
    seen: HashSet<(String, String)>,
}

impl Reaching {
    fn add(&mut self, atom: String, reach: Reach, local: &mut Vec<String>) {
        match reach {
            Reach::Local { .. } => local.push(atom),
            Reach::Scoped(namespace) => {
                if self.seen.insert((atom.clone(), namespace.clone())) {
                    self.scoped.entry(namespace).or_default().push(atom);
                }
            }
            Reach::Everywhere => {
                if self.seen.insert((atom.clone(), String::new())) {
                    self.everywhere.push(atom);
                }
            }
        }
    }

    /// The tokens in force in file `file`, where `is_open` says which namespaces are open.
    fn in_force(&self, file: usize, is_open: &impl Fn(&str) -> bool) -> TokenIndex {
        let scoped = self
            .scoped
            .iter()
            .filter(|(namespace, _)| is_open(namespace))
            .flat_map(|(_, atoms)| atoms);
        let local = self.local.get(file).into_iter().flatten();
        TokenIndex::new(self.everywhere.iter().chain(scoped).chain(local))
    }
}

/// The notation tokens of a project and its context files.
#[derive(Debug, Default)]
pub struct Tokens {
    letters: Reaching,
    opaque: Reaching,
}

impl Tokens {
    /// Reads the tokens of every file of a project and of its context files. A context
    /// file's `local` notations are not in force in the project.
    pub fn new<'s>(files: &[File<'s>], context: &[File<'s>]) -> Tokens {
        let per_file: Vec<Vec<Found>> = files
            .par_iter()
            .chain(context.par_iter())
            .map(file_tokens)
            .collect();
        let mut tokens = Tokens::default();
        for (index, found) in per_file.into_iter().enumerate() {
            let (mut letters, mut opaque) = (Vec::new(), Vec::new());
            for token in found {
                match token.opaque {
                    true => tokens.opaque.add(token.atom, token.reach, &mut opaque),
                    false => tokens.letters.add(token.atom, token.reach, &mut letters),
                }
            }
            if index < files.len() {
                tokens.letters.local.push(letters);
                tokens.opaque.local.push(opaque);
            }
        }
        tokens
    }

    /// The tokens in force in file `file` within `scope`, those with letters and the opaque
    /// ones: a scoped token where its namespace is the current one, encloses it, or is
    /// opened, by its full name or by a name relative to the current namespace.
    pub fn in_force(&self, file: usize, scope: &Scope) -> (TokenIndex, TokenIndex) {
        let opened = opened_namespaces(&scope.opens);
        let is_open = |namespace: &str| namespace_in_force(namespace, &scope.namespace, &opened);
        (
            self.letters.in_force(file, &is_open),
            self.opaque.in_force(file, &is_open),
        )
    }
}

/// Tokens by their first character, longest first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenIndex {
    by_first: HashMap<char, Vec<String>>,
}

impl TokenIndex {
    pub fn new<'t>(tokens: impl Iterator<Item = &'t String>) -> TokenIndex {
        let mut by_first: HashMap<char, Vec<String>> = HashMap::new();
        for token in tokens {
            if let Some(first) = token.chars().next() {
                let list = by_first.entry(first).or_default();
                if !list.contains(token) {
                    list.push(token.clone());
                }
            }
        }
        for list in by_first.values_mut() {
            list.sort_by_key(|token| std::cmp::Reverse(token.len()));
        }
        TokenIndex { by_first }
    }

    pub fn is_empty(&self) -> bool {
        self.by_first.is_empty()
    }

    /// The token written at `at`, if any, longest first.
    fn token_at(&self, text: &str, at: usize) -> Option<usize> {
        let candidates = self.by_first.get(&char_at(text, at)?)?;
        candidates.iter().find_map(|token| {
            (text[at..].starts_with(token.as_str()) && reads_token(text, at, token))
                .then_some(at + token.len())
        })
    }

    /// The byte spans of the tokens written in `text`, from left to right.
    pub fn spans(&self, text: &str) -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        if self.is_empty() {
            return found;
        }
        let mut at = 0;
        while let Some(c) = char_at(text, at) {
            match self.token_at(text, at) {
                Some(end) => {
                    found.push((at, end));
                    at = end;
                }
                None => at += c.len_utf8(),
            }
        }
        found
    }

    /// Whether `text` writes one of the tokens.
    pub fn is_written(&self, text: &str) -> bool {
        !self.spans(text).is_empty()
    }

    /// `text` with the letters of the tokens written in it replaced by spaces, so that
    /// `E →L[𝕜] F` mentions `E`, `𝕜` and `F` only.
    pub fn blank<'t>(&self, text: &'t str) -> Cow<'t, str> {
        let found = self.spans(text);
        if found.is_empty() {
            return Cow::Borrowed(text);
        }
        let mut out = String::with_capacity(text.len());
        let mut copied = 0;
        for (start, end) in found {
            out.push_str(&text[copied..start]);
            for c in text[start..end].chars() {
                match is_identifier_character(c) {
                    true => out.push(' '),
                    false => out.push(c),
                }
            }
            copied = end;
        }
        out.push_str(&text[copied..]);
        Cow::Owned(out)
    }
}

/// Sets, at each scope of a file, the tokens in force and the project's classes. Scopes that
/// open the same namespaces share their tokens.
pub(super) fn assign(
    tokens: &Tokens,
    classes: &Arc<Classes>,
    file: usize,
    scopes: &mut [(u32, Scope)],
) {
    type Shared = (Arc<TokenIndex>, Arc<TokenIndex>);
    let mut cache: HashMap<(String, Vec<String>), Shared> = HashMap::new();
    for (_, scope) in scopes.iter_mut() {
        let key = (scope.namespace.clone(), scope.opens.clone());
        let (letters, opaque) = cache.entry(key).or_insert_with(|| {
            let (letters, opaque) = tokens.in_force(file, scope);
            (Arc::new(letters), Arc::new(opaque))
        });
        scope.tokens = Arc::clone(letters);
        scope.elaborated = Arc::clone(opaque);
        scope.classes = Arc::clone(classes);
    }
}
