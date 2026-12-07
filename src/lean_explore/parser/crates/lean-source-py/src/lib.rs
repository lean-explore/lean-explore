//! Python bindings: `lean_source_parser._native`.

use lean_source::keywords::Modifier;
use lean_source::pos::LineIndex;
use lean_source::refs::{Project, References, SourceFile, apply_derived_names, derive_names};
use lean_source::statement::{self, Binder, Declaration, File, StatementContext};
use lean_source::{DeclKind, Parsed, Span};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

type SpanTuple = (u32, u32, u32, u32, u32, u32);
type ParsedFile = std::io::Result<(Vec<u8>, Parsed)>;
/// The parsed files of a project and the context files with their sources.
type ParsedProject = (Vec<ParsedFile>, Vec<(Vec<u8>, Parsed)>);

fn span(src: &[u8], idx: &LineIndex, s: Span) -> SpanTuple {
    let a = idx.pos(src, s.start);
    let b = idx.pos(src, s.end);
    (a.byte, a.line, a.col, b.byte, b.line, b.col)
}

fn slice(src: &[u8], s: Span) -> &str {
    std::str::from_utf8(&src[s.start as usize..s.end as usize]).unwrap_or("")
}

fn decls_to_py<'py>(
    py: Python<'py>,
    src: &[u8],
    parsed: &Parsed,
    file: &str,
    module: &str,
    text: bool,
    references: Option<&[References<'_>]>,
) -> PyResult<Bound<'py, PyList>> {
    let idx = LineIndex::new(src);
    let out = PyList::empty(py);
    for (i, d) in parsed.decls.iter().enumerate() {
        let o = PyDict::new(py);
        o.set_item("file", file)?;
        o.set_item("module", module)?;
        o.set_item("index", i)?;
        o.set_item("kind", d.kind.as_str())?;
        o.set_item("name", d.name.as_deref())?;
        o.set_item("generated", d.generated)?;
        o.set_item("approximate", d.approximate)?;
        o.set_item("low_confidence", d.low_confidence)?;
        o.set_item("origin", d.origin.map(|s| slice(src, s)))?;
        o.set_item("parent", d.parent)?;
        let mods: Vec<&str> = Modifier::ALL
            .iter()
            .filter(|m| d.modifiers & m.bit() != 0)
            .map(|m| m.name())
            .collect();
        o.set_item("modifiers", mods)?;
        let attrs: Vec<&str> = parsed.attrs[d.attrs.0 as usize..d.attrs.1 as usize]
            .iter()
            .map(|a| slice(src, a.span))
            .collect();
        o.set_item("attributes", attrs)?;
        o.set_item("range", span(src, &idx, d.range))?;
        o.set_item("selection", span(src, &idx, d.selection))?;
        o.set_item("signature", span(src, &idx, d.signature))?;
        o.set_item("type", d.type_.map(|s| span(src, &idx, s)))?;
        o.set_item("body", d.body.map(|s| span(src, &idx, s)))?;
        o.set_item("doc", d.doc.map(|s| span(src, &idx, s)))?;
        if text {
            o.set_item("text", slice(src, d.range))?;
            o.set_item("signature_text", slice(src, d.signature))?;
            o.set_item("type_text", d.type_.map(|s| slice(src, s)))?;
            o.set_item("doc_text", d.doc.map(|s| slice(src, s)))?;
        }
        if let Some(found) = references.and_then(|all| all.get(i)) {
            o.set_item("references", PyList::new(py, found.names.iter().copied())?)?;
            let in_type = found.names.iter().zip(&found.in_type);
            let names = in_type
                .filter(|(_, in_type)| **in_type)
                .map(|(name, _)| *name);
            o.set_item("type_references", PyList::new(py, names)?)?;
        }
        out.append(o)?;
    }
    Ok(out)
}

/// Parses Lean source text and returns one dict per declaration.
///
/// Spans are tuples `(start_byte, start_line, start_col, end_byte, end_line, end_col)`, with
/// 1-based lines and columns in code points, as Lean reports them. With `text=True` each dict
/// also carries the source of the declaration, its signature, type and doc comment.
#[pyfunction]
#[pyo3(signature = (source, file = "", module = "", text = false))]
fn parse<'py>(
    py: Python<'py>,
    source: &str,
    file: &str,
    module: &str,
    text: bool,
) -> PyResult<Bound<'py, PyList>> {
    let parsed = py.detach(|| lean_source::parse(source.as_bytes()));
    decls_to_py(py, source.as_bytes(), &parsed, file, module, text, None)
}

/// File name and module name of `path` relative to `root`: `Mathlib/Data/Nat.lean` gives
/// `Mathlib.Data.Nat`.
fn module_of(path: &Path, root: Option<&Path>) -> (String, String) {
    let rel = match root {
        Some(r) => path.strip_prefix(r).unwrap_or(path),
        None => path,
    };
    let file = rel.to_string_lossy().into_owned();
    let module = rel
        .with_extension("")
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(".");
    (file, module)
}

/// Reads and parses the files of a project and its context files, in parallel. Files that
/// [`Parsed::needs_project`] selects are read again against what every file declares, as the
/// command line does.
fn read_project(paths: &[PathBuf], context_paths: &[PathBuf]) -> std::io::Result<ParsedProject> {
    let context: Vec<(Vec<u8>, Parsed)> = context_paths
        .par_iter()
        .map(|path| {
            std::fs::read(path)
                .map(|src| {
                    let parsed = lean_source::parse(&src);
                    (src, parsed)
                })
                .map_err(|err| {
                    std::io::Error::new(err.kind(), format!("{}: {err}", path.display()))
                })
        })
        .collect::<std::io::Result<_>>()?;
    let first: Vec<ParsedFile> = paths
        .par_iter()
        .map(|p| {
            let src = std::fs::read(p)?;
            let parsed = lean_source::parse(&src);
            Ok((src, parsed))
        })
        .collect();
    let alone = paths.len() < 2
        && context.is_empty()
        && !first
            .iter()
            .flatten()
            .any(|(_, parsed)| parsed.needs_structure_context || parsed.needs_simps_context);
    if alone {
        return Ok((first, context));
    }
    // Imported structure fields and attribute translations may come from context files.
    let ctx = lean_source::Context::build(
        context
            .iter()
            .map(|(_, parsed)| parsed)
            .chain(first.iter().filter_map(|r| r.as_ref().ok().map(|(_, p)| p))),
        false,
    );
    let again = first
        .into_par_iter()
        .map(|r| {
            r.map(|(src, parsed)| {
                if parsed.needs_project(&src) {
                    let again = lean_source::parse_in(&src, &ctx);
                    (src, again)
                } else {
                    (src, parsed)
                }
            })
        })
        .collect();
    Ok((again, context))
}

/// A project's parsed files with their file and module names, and its parsed context files.
struct ParsedFiles {
    files: Vec<(String, String, Vec<u8>, Parsed)>,
    context: Vec<(Vec<u8>, Parsed)>,
    /// The module name of each context file: its whole path, which ends with its module name.
    context_modules: Vec<String>,
}

impl ParsedFiles {
    /// Reads the files and the context files; with `derive_names`, names the declarations
    /// that `lean-source --derive-names` names.
    fn read(
        py: Python<'_>,
        paths: &[PathBuf],
        root: Option<&Path>,
        context_paths: &[PathBuf],
        derive_names: bool,
    ) -> PyResult<ParsedFiles> {
        let (results, context) = py
            .detach(|| read_project(paths, context_paths))
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let mut files = Vec::with_capacity(paths.len());
        for (p, r) in paths.iter().zip(results) {
            let (src, parsed) =
                r.map_err(|e| PyValueError::new_err(format!("{}: {e}", p.display())))?;
            let (file, module) = module_of(p, root);
            files.push((file, module, src, parsed));
        }
        let context_modules = context_paths
            .iter()
            .map(|path| module_of(path, None).1)
            .collect();
        let mut parsed = ParsedFiles {
            files,
            context,
            context_modules,
        };
        if derive_names {
            py.detach(|| parsed.add_derived_names());
        }
        Ok(parsed)
    }

    /// The files of the project and the context files as reference resolution reads them.
    fn sources(&self) -> (Vec<SourceFile<'_>>, Vec<SourceFile<'_>>) {
        let sources = self
            .files
            .iter()
            .map(|(_, module, src, parsed)| SourceFile {
                module,
                source: src,
                parsed,
            })
            .collect();
        let context = self
            .context
            .iter()
            .zip(&self.context_modules)
            .map(|((src, parsed), module)| SourceFile {
                module,
                source: src,
                parsed,
            })
            .collect();
        (sources, context)
    }

    /// Names the anonymous instances and adds the default `simps` lemmas and the translations
    /// of anonymous instances, from the files and the context files.
    fn add_derived_names(&mut self) {
        let derived = {
            let (sources, context) = self.sources();
            derive_names(&sources, &context)
        };
        for ((_, _, _, parsed), names) in self.files.iter_mut().zip(&derived) {
            apply_derived_names(parsed, names, false);
        }
    }

    /// The references of every declaration of every file.
    fn references<'s>(
        &'s self,
        known_names: &'s [String],
        include_approximate: bool,
    ) -> Vec<Vec<References<'s>>> {
        let (sources, context) = self.sources();
        Project::with_context(&sources, &context, known_names, include_approximate)
            .detailed_references()
    }
}

/// Parses several files in parallel, without the GIL, as one project: names generated by
/// `to_additive` and `to_dual` are resolved against the other files. Returns one list of
/// declaration dicts per path, in order. Module names are relative to `root` when it is given.
/// `context_paths` supplies imported Lean files for name and field resolution without emitting
/// their declarations. A missing context file is an error.
///
/// With `references=True` each declaration dict also has `"references"`: the full names its
/// signature refers to, in order of first appearance, among the declarations of `paths`, of
/// `context_paths` and `known_names` (names declared elsewhere, such as in the project's
/// dependencies). They are the identifiers resolved by Lean's lookup rules, the constants
/// that notations declared in `paths` or `context_paths` stand for, and the fields of terms
/// whose type is written. `"type_references"` are the ones written in the type after the
/// signature's colon. A context file takes part in the modules that import it, so its path
/// must end with its module name; every file imports `Init`. The list includes names that
/// only shadow others, such as private declarations and structure fields, and can include
/// the declaration's own name. `include_approximate` lets names that a naming rule derived
/// be referred to as well.
///
/// With `derive_names=True` the files are read as `lean-source --derive-names` reads them:
/// anonymous instances are named, and the lemmas of `simps` attributes that list no
/// projections and the translations of anonymous instances are added, each with its
/// `approximate` and `low_confidence` flags. A named anonymous instance has `generated` set.
#[pyfunction]
#[pyo3(signature = (
    paths,
    root = None,
    text = false,
    context_paths = None,
    references = false,
    known_names = None,
    include_approximate = false,
    derive_names = false,
))]
#[allow(clippy::too_many_arguments)]
fn parse_files<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    root: Option<PathBuf>,
    text: bool,
    context_paths: Option<Vec<PathBuf>>,
    references: bool,
    known_names: Option<Vec<String>>,
    include_approximate: bool,
    derive_names: bool,
) -> PyResult<Bound<'py, PyList>> {
    let context_paths = context_paths.unwrap_or_default();
    let parsed = ParsedFiles::read(py, &paths, root.as_deref(), &context_paths, derive_names)?;
    let known_names = known_names.unwrap_or_default();
    let resolved =
        references.then(|| py.detach(|| parsed.references(&known_names, include_approximate)));
    let out = PyList::empty(py);
    for (index, (file, module, src, file_parsed)) in parsed.files.iter().enumerate() {
        let names = resolved.as_ref().map(|all| all[index].as_slice());
        out.append(decls_to_py(
            py,
            src,
            file_parsed,
            file,
            module,
            text,
            names,
        )?)?;
    }
    Ok(out)
}

/// Commands of a file: `kind`, `range`, `head` and the namespace in effect.
#[pyfunction]
fn commands<'py>(py: Python<'py>, source: &str) -> PyResult<Bound<'py, PyList>> {
    let src = source.as_bytes();
    let parsed = py.detach(|| lean_source::parse(src));
    let idx = LineIndex::new(src);
    let out = PyList::empty(py);
    for c in &parsed.commands {
        let o = PyDict::new(py);
        o.set_item("kind", c.kind.as_str())?;
        o.set_item("range", span(src, &idx, c.range))?;
        o.set_item("head", slice(src, c.head))?;
        o.set_item("namespace", &parsed.namespaces[c.namespace as usize])?;
        out.append(o)?;
    }
    Ok(out)
}

/// The scope in force at each command of a file that is not a scope command, as statement
/// contexts replay it. Returns one dict per such command, in order: `offset`, the byte offset
/// where the command starts; `namespace`; `opens`; `variables`, every section variable in
/// force (dicts with `names`, `type` and `bracket`); `included` and `omitted`, the names that
/// `include` adds and `omit` removes; and `omitted_positions`, the positions in `variables` of
/// the instances that `omit` removes by their type.
#[pyfunction]
fn scopes<'py>(py: Python<'py>, source: &[u8]) -> PyResult<Bound<'py, PyList>> {
    let found = py.detach(|| {
        let parsed = lean_source::parse(source);
        statement::scope::scopes_at_declarations(source, &parsed.commands, &parsed.namespaces)
    });
    let out = PyList::empty(py);
    for (offset, scope) in found {
        let entry = PyDict::new(py);
        entry.set_item("offset", offset)?;
        entry.set_item("namespace", &scope.namespace)?;
        entry.set_item("opens", &scope.opens)?;
        let variables = PyList::empty(py);
        for binder in &scope.binders {
            variables.append(binder_to_py(py, binder)?)?;
        }
        entry.set_item("variables", variables)?;
        let mut included: Vec<&String> = scope.included.iter().collect();
        included.sort();
        entry.set_item("included", included)?;
        let mut omitted: Vec<&String> = scope.omitted.iter().collect();
        omitted.sort();
        entry.set_item("omitted", omitted)?;
        let mut positions: Vec<usize> = scope.omitted_positions.iter().copied().collect();
        positions.sort_unstable();
        entry.set_item("omitted_positions", positions)?;
        out.append(entry)?;
    }
    Ok(out)
}

/// A declaration read from a dict that `parse_files` returned.
struct GivenDeclaration {
    kind: DeclKind,
    name: Option<String>,
    generated: bool,
    approximate: bool,
    low_confidence: bool,
    parent: Option<usize>,
    origin: Option<String>,
    private: bool,
    range: Span,
    selection: Span,
    signature: Span,
    doc: Option<Span>,
    references: Vec<String>,
}

fn byte_span(tuple: SpanTuple) -> Span {
    Span::new(tuple.0, tuple.3)
}

/// The value of an optional flag of a declaration dict, false when it is missing.
fn flag(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => value.extract(),
        _ => Ok(false),
    }
}

/// The value of a required key of a declaration dict.
fn required<'py, T: FromPyObjectOwned<'py>>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    match dict.get_item(key)? {
        Some(value) => value.extract().map_err(Into::into),
        None => Err(PyValueError::new_err(format!(
            "declaration dict has no {key:?}"
        ))),
    }
}

impl GivenDeclaration {
    fn from_dict(dict: &Bound<'_, PyDict>, position: usize) -> PyResult<GivenDeclaration> {
        let index: usize = required(dict, "index")?;
        if index != position {
            return Err(PyValueError::new_err(format!(
                "declaration at position {position} has index {index}"
            )));
        }
        let kind_name: String = required(dict, "kind")?;
        let kind = DeclKind::from_name(&kind_name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown kind {kind_name:?}")))?;
        let modifiers: Vec<String> = required(dict, "modifiers")?;
        // Only an alias reads its references.
        let references = match (kind, dict.get_item("references")?) {
            (DeclKind::Alias, Some(names)) if !names.is_none() => names.extract()?,
            _ => Vec::new(),
        };
        Ok(GivenDeclaration {
            kind,
            name: required(dict, "name")?,
            generated: required(dict, "generated")?,
            approximate: flag(dict, "approximate")?,
            low_confidence: flag(dict, "low_confidence")?,
            parent: required(dict, "parent")?,
            origin: required(dict, "origin")?,
            private: modifiers.iter().any(|modifier| modifier == "private"),
            range: byte_span(required(dict, "range")?),
            selection: byte_span(required(dict, "selection")?),
            signature: byte_span(required(dict, "signature")?),
            doc: required::<Option<SpanTuple>>(dict, "doc")?.map(byte_span),
            references,
        })
    }

    fn declaration(&self) -> Declaration<'_> {
        Declaration {
            kind: self.kind,
            name: self.name.as_deref(),
            generated: self.generated,
            approximate: self.approximate,
            low_confidence: self.low_confidence,
            parent: self.parent,
            origin: self.origin.as_deref(),
            private: self.private,
            range: self.range,
            selection: self.selection,
            signature: self.signature,
            doc: self.doc,
            references: self.references.iter().map(String::as_str).collect(),
        }
    }
}

/// Reads each file and parses it for its commands, which statement contexts replay. The
/// bytes are parsed as they are, as `parse_files` parses them, so that command offsets and
/// the given declaration spans agree when a file is not valid UTF-8.
fn read_for_commands(paths: &[PathBuf]) -> std::io::Result<Vec<(Vec<u8>, Parsed)>> {
    paths
        .par_iter()
        .map(|path| {
            let source = std::fs::read(path).map_err(|err| {
                std::io::Error::new(err.kind(), format!("{}: {err}", path.display()))
            })?;
            let parsed = lean_source::parse(&source);
            Ok((source, parsed))
        })
        .collect()
}

fn binder_to_py<'py>(py: Python<'py>, binder: &Binder) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("names", &binder.names)?;
    out.set_item("type", &binder.type_)?;
    out.set_item("bracket", binder.bracket.to_string())?;
    Ok(out)
}

fn contexts_to_py<'py>(
    py: Python<'py>,
    contexts: Vec<Vec<(usize, StatementContext)>>,
    structured: bool,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for file in contexts {
        let by_index = PyDict::new(py);
        for (index, context) in file {
            let text = context.text();
            if !structured {
                by_index.set_item(index, (text, context.note))?;
                continue;
            }
            let shown = &context.statement;
            let entry = PyDict::new(py);
            entry.set_item("statement", text)?;
            entry.set_item("note", context.note)?;
            entry.set_item("namespace", &shown.namespace)?;
            entry.set_item("opens", &shown.opens)?;
            let variables = PyList::empty(py);
            for binder in &shown.variables {
                variables.append(binder_to_py(py, binder)?)?;
            }
            entry.set_item("variables", variables)?;
            entry.set_item("included", &shown.included)?;
            entry.set_item("source", &shown.source)?;
            entry.set_item("confidence", shown.confidence())?;
            let heuristics: Vec<&str> = shown.heuristics.iter().map(|h| h.name()).collect();
            entry.set_item("heuristics", heuristics)?;
            entry.set_item("shown", context.shown)?;
            by_index.set_item(index, entry)?;
        }
        out.append(by_index)?;
    }
    Ok(out)
}

/// Writes the statement context of every named declaration of a project: the namespace, the
/// `open` commands, a `variable` line with exactly the section variables the declaration
/// uses, and the declaration up to its proof. An alias, or a constant that an attribute
/// generates, gets the statement it comes from and a note saying how it differs; a field or
/// a constructor gets the header of its type and a note saying which arguments Lean gives it.
///
/// Returns, per path, a dict from declaration index to `(statement, note)`, where `note` is
/// None for a declaration shown with its own statement. With `structured=True` each value is
/// a dict with `statement`, `note`, and the parts of the statement shown: `namespace`,
/// `opens`, `variables` (dicts with `names`, `type` and `bracket`), `included` (the section
/// variables that `include` adds), `source`, `confidence` (`"exact"` when Lean's rule decides
/// every variable on the text, `"approximated"` otherwise), `heuristics` (the names of the
/// heuristics that decide some), and `shown`, the path index and declaration index whose
/// statement it is. An alias may stand for a declaration of a context file, whose index
/// counts on from the last path: `len(paths)` is the first of `context_paths`.
///
/// The files are parsed as `parse_files(paths, root, context_paths=..., references=True,
/// known_names=..., include_approximate=...)` parses them, in parallel and without the GIL.
/// `declarations` takes that result instead, when the caller has it already: the declaration
/// dicts of each path, in order, with their references. The classes and notation tokens of
/// the context files count in either case. `derive_names` is passed on to the parse when
/// `declarations` is not given; given declarations carry the names they were parsed with.
#[pyfunction]
#[pyo3(signature = (
    paths,
    root = None,
    context_paths = None,
    known_names = None,
    include_approximate = false,
    declarations = None,
    structured = false,
    derive_names = false,
))]
#[allow(clippy::too_many_arguments)]
fn statement_contexts<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    root: Option<PathBuf>,
    context_paths: Option<Vec<PathBuf>>,
    known_names: Option<Vec<String>>,
    include_approximate: bool,
    declarations: Option<Vec<Vec<Bound<'py, PyDict>>>>,
    structured: bool,
    derive_names: bool,
) -> PyResult<Bound<'py, PyList>> {
    let contexts = match declarations {
        Some(declarations) => {
            if declarations.len() != paths.len() {
                return Err(PyValueError::new_err(format!(
                    "{} paths but declarations for {} files",
                    paths.len(),
                    declarations.len()
                )));
            }
            let given: Vec<Vec<GivenDeclaration>> = declarations
                .iter()
                .map(|file| {
                    file.iter()
                        .enumerate()
                        .map(|(position, dict)| GivenDeclaration::from_dict(dict, position))
                        .collect()
                })
                .collect::<PyResult<_>>()?;
            for (file, declarations) in given.iter().enumerate() {
                let mut parents = declarations.iter().filter_map(|d| d.parent);
                if let Some(parent) = parents.find(|&p| p >= declarations.len()) {
                    return Err(PyValueError::new_err(format!(
                        "declarations of path {file} name parent {parent} of {}",
                        declarations.len()
                    )));
                }
            }
            let context_paths = context_paths.unwrap_or_default();
            py.detach(|| -> std::io::Result<_> {
                let sources = read_for_commands(&paths)?;
                let context_sources = read_for_commands(&context_paths)?;
                let context: Vec<File> = context_sources
                    .iter()
                    .map(|(source, parsed)| File::new(source, parsed, None))
                    .collect();
                let files: Vec<File> = sources
                    .iter()
                    .zip(&given)
                    .map(|((source, parsed), declarations)| File {
                        source,
                        commands: &parsed.commands,
                        namespaces: &parsed.namespaces,
                        declarations: declarations
                            .iter()
                            .map(GivenDeclaration::declaration)
                            .collect(),
                    })
                    .collect();
                Ok(statement::statement_contexts_with(&files, &context))
            })
            .map_err(|err| PyValueError::new_err(err.to_string()))?
        }
        None => {
            let context_paths = context_paths.unwrap_or_default();
            let parsed =
                ParsedFiles::read(py, &paths, root.as_deref(), &context_paths, derive_names)?;
            let known_names = known_names.unwrap_or_default();
            py.detach(|| {
                let references = parsed.references(&known_names, include_approximate);
                let files: Vec<File> = parsed
                    .files
                    .iter()
                    .zip(&references)
                    .map(|((_, _, source, file), references)| {
                        File::new(source, file, Some(references))
                    })
                    .collect();
                let context: Vec<File> = parsed
                    .context
                    .iter()
                    .map(|(source, file)| File::new(source, file, None))
                    .collect();
                statement::statement_contexts_with(&files, &context)
            })
        }
    };
    contexts_to_py(py, contexts, structured)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(parse_files, m)?)?;
    m.add_function(wrap_pyfunction!(commands, m)?)?;
    m.add_function(wrap_pyfunction!(scopes, m)?)?;
    m.add_function(wrap_pyfunction!(statement_contexts, m)?)?;
    Ok(())
}
