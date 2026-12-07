//! JSON Lines output of parsed files.

use crate::keywords::Modifier;
use crate::pos::{LineIndex, Pos};
use crate::scan::{Parsed, Span};
use crate::statement::{Declaration, StatementContext};

/// Options for [`write_decls`].
#[derive(Clone, Copy, Debug, Default)]
pub struct JsonOptions {
    /// Include the source text of the signature, type, body and doc comment.
    pub text: bool,
}

/// Appends `s` to `out` as a JSON string literal.
pub fn push_str(out: &mut String, s: &str) {
    out.push('"');
    let b = s.as_bytes();
    let mut last = 0;
    for (i, &c) in b.iter().enumerate() {
        let esc: Option<&str> = match c {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0..=0x1f => None,
            _ => continue,
        };
        out.push_str(&s[last..i]);
        match esc {
            Some(e) => out.push_str(e),
            None => out.push_str(&format!("\\u{:04x}", c)),
        }
        last = i + 1;
    }
    out.push_str(&s[last..]);
    out.push('"');
}

fn push_pos(out: &mut String, p: Pos) {
    use std::fmt::Write;
    let _ = write!(out, "{},{},{}", p.byte, p.line, p.col);
}

/// `[start_byte, start_line, start_col, end_byte, end_line, end_col]`.
fn push_span(out: &mut String, src: &[u8], idx: &LineIndex, s: Span) {
    out.push('[');
    push_pos(out, idx.pos(src, s.start));
    out.push(',');
    push_pos(out, idx.pos(src, s.end));
    out.push(']');
}

fn push_opt_span(out: &mut String, src: &[u8], idx: &LineIndex, s: Option<Span>) {
    match s {
        Some(s) => push_span(out, src, idx, s),
        None => out.push_str("null"),
    }
}

fn slice(src: &[u8], s: Span) -> &str {
    std::str::from_utf8(&src[s.start as usize..s.end as usize]).unwrap_or("")
}

/// Writes one JSON object per declaration of `parsed` to `out`.
pub fn write_decls(
    out: &mut String,
    file: &str,
    module: &str,
    src: &[u8],
    parsed: &Parsed,
    opts: JsonOptions,
) {
    use std::fmt::Write;
    let idx = LineIndex::new(src);
    for (i, d) in parsed.decls.iter().enumerate() {
        out.push_str("{\"file\":");
        push_str(out, file);
        out.push_str(",\"module\":");
        push_str(out, module);
        let _ = write!(
            out,
            ",\"index\":{i},\"kind\":\"{}\",\"name\":",
            d.kind.as_str()
        );
        match &d.name {
            Some(n) => push_str(out, n),
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"generated\":{},\"approximate\":{},\"low_confidence\":{}",
            d.generated, d.approximate, d.low_confidence
        );
        out.push_str(",\"origin\":");
        match d.origin {
            Some(s) => push_str(out, slice(src, s)),
            None => out.push_str("null"),
        }
        out.push_str(",\"parent\":");
        match d.parent {
            Some(p) => {
                let _ = write!(out, "{p}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"modifiers\":[");
        let mut first = true;
        for m in Modifier::ALL {
            if d.modifiers & m.bit() != 0 {
                if !first {
                    out.push(',');
                }
                first = false;
                let _ = write!(out, "\"{}\"", m.name());
            }
        }
        out.push_str("],\"attributes\":[");
        for (k, a) in parsed.attrs[d.attrs.0 as usize..d.attrs.1 as usize]
            .iter()
            .enumerate()
        {
            if k > 0 {
                out.push(',');
            }
            push_str(out, slice(src, a.span));
        }
        out.push_str("],\"range\":");
        push_span(out, src, &idx, d.range);
        out.push_str(",\"selection\":");
        push_span(out, src, &idx, d.selection);
        out.push_str(",\"signature\":");
        push_span(out, src, &idx, d.signature);
        out.push_str(",\"type\":");
        push_opt_span(out, src, &idx, d.type_);
        out.push_str(",\"body\":");
        push_opt_span(out, src, &idx, d.body);
        out.push_str(",\"doc\":");
        push_opt_span(out, src, &idx, d.doc);
        if opts.text {
            out.push_str(",\"signature_text\":");
            push_str(out, slice(src, d.signature));
            out.push_str(",\"doc_text\":");
            match d.doc {
                Some(s) => push_str(out, slice(src, s)),
                None => out.push_str("null"),
            }
        }
        out.push_str("}\n");
    }
}

fn push_strs(out: &mut String, values: &[String]) {
    out.push('[');
    for (k, value) in values.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        push_str(out, value);
    }
    out.push(']');
}

/// Writes one JSON object per statement context of a file to `out`: the declaration's index
/// and name with its `approximate` and `low_confidence` flags, the `statement` as shown and
/// its `note`, the parts of the statement (`namespace`, `opens`, `variables` with their
/// `names`, `type` and `bracket`, `included` and `source`),
/// its `confidence` and `heuristics` (see [`crate::statement::Statement::confidence`]),
/// and the file and index of the declaration whose statement it is. `files` names the files
/// that [`StatementContext::shown`] indexes: the project's files, then its context files.
pub fn write_statements(
    out: &mut String,
    file: &str,
    module: &str,
    declarations: &[Declaration<'_>],
    contexts: &[(usize, StatementContext)],
    files: &[&str],
) {
    use std::fmt::Write;
    for (index, context) in contexts {
        let shown = &context.statement;
        out.push_str("{\"file\":");
        push_str(out, file);
        out.push_str(",\"module\":");
        push_str(out, module);
        let _ = write!(out, ",\"index\":{index},\"name\":");
        let declaration = declarations.get(*index);
        match declaration.and_then(|d| d.name) {
            Some(name) => push_str(out, name),
            None => out.push_str("null"),
        }
        let (approximate, low_confidence) =
            declaration.map_or((false, false), |d| (d.approximate, d.low_confidence));
        let _ = write!(
            out,
            ",\"approximate\":{approximate},\"low_confidence\":{low_confidence}"
        );
        out.push_str(",\"statement\":");
        push_str(out, &context.text());
        out.push_str(",\"note\":");
        match &context.note {
            Some(note) => push_str(out, note),
            None => out.push_str("null"),
        }
        out.push_str(",\"namespace\":");
        push_str(out, &shown.namespace);
        out.push_str(",\"opens\":");
        push_strs(out, &shown.opens);
        out.push_str(",\"variables\":[");
        for (k, binder) in shown.variables.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            out.push_str("{\"names\":");
            push_strs(out, &binder.names);
            out.push_str(",\"type\":");
            push_str(out, &binder.type_);
            out.push_str(",\"bracket\":");
            push_str(out, binder.bracket.encode_utf8(&mut [0; 4]));
            out.push('}');
        }
        out.push_str("],\"included\":");
        push_strs(out, &shown.included);
        out.push_str(",\"source\":");
        push_str(out, &shown.source);
        out.push_str(",\"confidence\":");
        push_str(out, shown.confidence());
        out.push_str(",\"heuristics\":[");
        for (k, heuristic) in shown.heuristics.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            push_str(out, heuristic.name());
        }
        out.push_str("],\"shown_file\":");
        push_str(out, files.get(context.shown.0).copied().unwrap_or(""));
        let _ = writeln!(out, ",\"shown_index\":{}}}", context.shown.1);
    }
}

/// Writes one JSON object per command of `parsed` to `out`: its kind, range, head keyword and
/// the namespace in effect.
pub fn write_commands(out: &mut String, file: &str, module: &str, src: &[u8], parsed: &Parsed) {
    let idx = LineIndex::new(src);
    for c in &parsed.commands {
        out.push_str("{\"file\":");
        push_str(out, file);
        out.push_str(",\"module\":");
        push_str(out, module);
        out.push_str(",\"command\":\"");
        out.push_str(c.kind.as_str());
        out.push_str("\",\"head\":");
        push_str(out, slice(src, c.head));
        out.push_str(",\"namespace\":");
        push_str(out, &parsed.namespaces[c.namespace as usize]);
        out.push_str(",\"range\":");
        push_span(out, src, &idx, c.range);
        out.push_str("}\n");
    }
}
