//! The scope in effect at each declaration of a file.
//!
//! A statement such as `theorem mul_comm' : a * b = b * a` means nothing without the
//! `variable {G : Type*} [CommGroup G] (a b : G)` line above it. The scope is kept as Lean
//! keeps it: a stack with one frame per open `namespace` or `section` name component, each
//! holding the `open`, `variable`, `universe`, `include`, `omit` and notation commands written
//! in it, and `end` drops one frame per component of its name, with everything they held. A
//! command that ends in `in` applies only to the next command.

use lean_source::{Command, CommandKind, DeclKind, Parsed, Span};

/// A top-level declaration with the scope it is read in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    /// Index of the declaration in `Parsed::decls`.
    pub decl: usize,
    /// Every scope command in effect, outermost first, as a request that starts with this
    /// declaration shows them. `in` prefixes are not included.
    pub scope: Vec<String>,
    /// The scope commands written since the previous unit, in order, `in` prefixes included:
    /// what a request that already shows the previous unit adds before this one.
    pub between: Vec<String>,
    /// Commands ending in `in` written directly before the declaration.
    pub prefix: Vec<String>,
}

#[derive(Default)]
struct Frame {
    /// The command shown where the frame starts. A dotted name opens one frame per component,
    /// and only the innermost shows the command.
    header: Option<String>,
    /// The frame as a command of its own, such as `namespace A` for the first frame of
    /// `namespace A.B`, shown once an `end` has closed the frames inside it.
    alone: Option<String>,
    lines: Vec<String>,
}

#[derive(Default)]
struct Walk {
    stack: Vec<Frame>,
    between: Vec<String>,
    prefix: Vec<String>,
}

impl Walk {
    fn scope(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for frame in &self.stack {
            lines.extend(frame.header.iter().cloned());
            lines.extend(frame.lines.iter().cloned());
        }
        lines
    }

    /// Records a command that changes the scope, with the `in` prefixes written before it.
    fn scope_line(&mut self, text: &str) {
        let mut line = std::mem::take(&mut self.prefix);
        line.push(text.to_string());
        let line = line.join("\n");
        self.stack
            .last_mut()
            .expect("the root frame is never dropped")
            .lines
            .push(line.clone());
        self.between.push(line);
    }

    /// Opens one frame per component of `name`, or one frame if it has none.
    fn open_frame(&mut self, text: &str, keyword: &str, name: Option<&str>) {
        self.prefix.clear();
        self.between.push(text.to_string());
        let parts = name.map(components).unwrap_or_default();
        if parts.is_empty() {
            self.stack.push(Frame {
                header: Some(text.to_string()),
                ..Frame::default()
            });
            return;
        }
        for depth in 1..=parts.len() {
            self.stack.push(Frame {
                header: (depth == parts.len()).then(|| text.to_string()),
                alone: Some(format!("{keyword} {}", parts[..depth].join("."))),
                lines: Vec::new(),
            });
        }
    }

    /// Closes one frame per component of `name`, or one frame if it has none.
    fn close_frame(&mut self, text: &str, name: Option<&str>) {
        self.prefix.clear();
        self.between.push(text.to_string());
        let count = name.map_or(1, |name| components(name).len().max(1));
        for _ in 0..count {
            if self.stack.len() > 1 {
                self.stack.pop();
            }
        }
        if let Some(top) = self.stack.last_mut()
            && top.header.is_none()
        {
            top.header = top.alone.clone();
        }
    }

    fn unit(&mut self, decl: usize) -> Unit {
        let prefix = std::mem::take(&mut self.prefix);
        let mut between = std::mem::take(&mut self.between);
        between.extend(prefix.iter().cloned());
        Unit {
            decl,
            scope: self.scope(),
            between,
            prefix,
        }
    }
}

/// The source text of a span, or "" if it is not UTF-8.
pub fn text(src: &[u8], span: Span) -> &str {
    std::str::from_utf8(&src[span.start as usize..span.end as usize]).unwrap_or("")
}

/// True if a command ends with the keyword `in`, as in `open Real in`.
fn ends_with_in(text: &str) -> bool {
    let trimmed = text.trim_end();
    trimmed.ends_with(" in") || trimmed.ends_with("\nin") || trimmed == "in"
}

/// The name written after a command's keyword, as in `namespace A.B` or `end A.B`.
fn written_name(src: &[u8], command: &Command) -> Option<String> {
    let after = text(src, Span::new(command.head.end, command.range.end));
    let name = after.split_whitespace().next()?;
    (!name.starts_with("--") && !name.starts_with("/-")).then(|| name.to_string())
}

/// The components of a dotted name; `«...»` may hold dots.
fn components(name: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut escaped = false;
    for c in name.chars() {
        match c {
            '«' => escaped = true,
            '»' => escaped = false,
            '.' if !escaped => {
                parts.push(std::mem::take(&mut current));
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    parts.push(current);
    parts.retain(|part| !part.is_empty());
    parts
}

/// Commands of kind `Other` that change which variables a statement includes.
fn is_variable_command(head: &str) -> bool {
    matches!(head, "include" | "omit")
}

/// Declaration commands that introduce notation later statements are written in.
fn is_notation_command(head: &str) -> bool {
    matches!(
        head,
        "notation" | "notation3" | "infix" | "infixl" | "infixr" | "prefix" | "postfix"
    )
}

/// Start offsets of the top-level declarations with their indices, sorted by start.
fn top_level_starts(parsed: &Parsed) -> Vec<(u32, usize)> {
    let mut starts: Vec<(u32, usize)> = parsed
        .decls
        .iter()
        .enumerate()
        .filter(|(_, decl)| decl.parent.is_none())
        .map(|(index, decl)| (decl.range.start, index))
        .collect();
    starts.sort_unstable();
    starts
}

/// Index of the first top-level declaration that starts inside `range`, if any.
fn top_level_at(starts: &[(u32, usize)], range: Span) -> Option<usize> {
    let first = starts.partition_point(|(start, _)| *start < range.start);
    starts
        .get(first)
        .filter(|(start, _)| *start < range.end)
        .map(|(_, index)| *index)
}

/// The top-level declarations for which `wanted` holds, each with its scope.
///
/// Declarations that are not wanted are left out, but the scope commands written before them
/// are carried to the next wanted declaration.
pub fn units(src: &[u8], parsed: &Parsed, wanted: impl Fn(usize) -> bool) -> Vec<Unit> {
    let mut walk = Walk {
        stack: vec![Frame::default()],
        ..Walk::default()
    };
    let starts = top_level_starts(parsed);
    let mut out = Vec::new();
    for command in &parsed.commands {
        let command_text = text(src, command.range).trim_end();
        if command.kind != CommandKind::Declaration && ends_with_in(command_text) {
            // `set_option ... in` changes nothing a reader needs; any other such command,
            // `open ... in` or `attribute [local instance] ... in`, belongs to the next one.
            if command.kind != CommandKind::SetOption {
                walk.prefix.push(command_text.to_string());
            }
            continue;
        }
        match command.kind {
            CommandKind::Namespace => walk.open_frame(
                command_text,
                "namespace",
                written_name(src, command).as_deref(),
            ),
            CommandKind::Section => walk.open_frame(
                command_text,
                "section",
                written_name(src, command).as_deref(),
            ),
            CommandKind::Mutual => walk.open_frame(command_text, "mutual", None),
            CommandKind::End => {
                walk.close_frame(command_text, written_name(src, command).as_deref())
            }
            CommandKind::Open | CommandKind::Variable | CommandKind::Universe => {
                walk.scope_line(command_text)
            }
            CommandKind::Other if is_variable_command(text(src, command.head)) => {
                walk.scope_line(command_text)
            }
            CommandKind::Declaration if is_notation_command(text(src, command.head)) => {
                walk.scope_line(command_text)
            }
            CommandKind::Declaration => match top_level_at(&starts, command.range) {
                Some(index) if parsed.decls[index].kind == DeclKind::Notation => {
                    walk.scope_line(command_text)
                }
                Some(index) if wanted(index) => out.push(walk.unit(index)),
                _ => walk.prefix.clear(),
            },
            _ => walk.prefix.clear(),
        }
    }
    out
}
