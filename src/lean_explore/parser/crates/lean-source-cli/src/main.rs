//! `lean-source`: parse Lean files or whole trees and print one JSON object per declaration.

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use lean_source::json::{JsonOptions, write_commands, write_decls, write_statements};
use lean_source::refs::{Project, SourceFile, apply_derived_names, derive_names};
use lean_source::statement::{File as StatementFile, statement_contexts_with};
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "\
usage: lean-source [options] PATH...

Parses .lean files (directories are searched recursively) and writes one JSON object per
declaration to standard output.

options:
  --root DIR     compute module names relative to DIR (default: each directory argument)
  --context PATH import source declarations for project context without emitting them (repeatable)
  --jobs N       number of worker threads (default: all cores)
  --text         include signature and doc comment text
  --commands     write one object per command (kind, range, namespace) instead
  --statements   write one object per named declaration instead: its statement with the
                 namespace, opens and section variables it uses, and for an alias or a
                 generated constant the statement it comes from and a note; an alias may
                 be shown a declaration of a --context file; with --derive-names, the
                 declarations named by it too
  --known-names FILE
                 names declared outside the files and the context, one per line, that
                 --statements resolves alias targets against
  --no-project   read each file on its own: generated names and inherited fields are not
                 resolved against the other files
  --translation-ranges-at-name
                 record to_additive/to_dual ranges at the written name (newer Mathlib)
  --derive-names derive the names of anonymous instances and of the lemmas of `simps`
                 without projections from elaborated types; slower, as every name in the
                 project and its context is resolved
  --mmap         map files into memory instead of reading them
  --stats        parse only; print file, byte, declaration counts and timings to stderr
  -o FILE        write to FILE instead of standard output
";

const OUTPUT_BUFFER_BYTES: usize = 1024 * 1024;

struct Opts {
    paths: Vec<PathBuf>,
    context: Vec<PathBuf>,
    root: Option<PathBuf>,
    jobs: Option<usize>,
    text: bool,
    commands: bool,
    statements: bool,
    known_names: Option<PathBuf>,
    name_ranges: bool,
    derive_names: bool,
    no_project: bool,
    mmap: bool,
    stats: bool,
    out: Option<PathBuf>,
}

fn args() -> Result<Opts, String> {
    let mut o = Opts {
        paths: vec![],
        context: vec![],
        root: None,
        jobs: None,
        text: false,
        commands: false,
        statements: false,
        known_names: None,
        name_ranges: false,
        derive_names: false,
        no_project: false,
        mmap: false,
        stats: false,
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--root" => o.root = Some(it.next().ok_or("--root needs a value")?.into()),
            "--context" => o
                .context
                .push(it.next().ok_or("--context needs a value")?.into()),
            "--jobs" => {
                o.jobs = Some(
                    it.next()
                        .ok_or("--jobs needs a value")?
                        .parse()
                        .map_err(|_| "bad --jobs")?,
                )
            }
            "--text" => o.text = true,
            "--commands" => o.commands = true,
            "--statements" => o.statements = true,
            "--known-names" => {
                o.known_names = Some(it.next().ok_or("--known-names needs a value")?.into())
            }
            "--translation-ranges-at-name" => o.name_ranges = true,
            "--derive-names" => o.derive_names = true,
            "--no-project" => o.no_project = true,
            "--mmap" => o.mmap = true,
            "--stats" => o.stats = true,
            "-o" => o.out = Some(it.next().ok_or("-o needs a value")?.into()),
            "-h" | "--help" => return Err(String::new()),
            _ if a.starts_with('-') => return Err(format!("unknown option {a}")),
            _ => o.paths.push(a.into()),
        }
    }
    if o.paths.is_empty() {
        return Err(String::new());
    }
    if o.no_project && !o.context.is_empty() {
        return Err("--context cannot be combined with --no-project".into());
    }
    if o.statements && (o.commands || o.no_project || o.stats) {
        return Err(
            "--statements cannot be combined with --commands, --no-project or --stats".into(),
        );
    }
    if o.known_names.is_some() && !o.statements {
        return Err("--known-names needs --statements".into());
    }
    if o.no_project && o.derive_names {
        return Err("--derive-names cannot be combined with --no-project".into());
    }
    Ok(o)
}

/// A file to parse and the module name it gets.
struct Job {
    path: PathBuf,
    file: String,
    module: String,
}

fn module_name(rel: &Path) -> String {
    let s = rel.with_extension("");
    s.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(".")
}

fn collect(paths: &[PathBuf], root: Option<&Path>) -> std::io::Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for p in paths {
        if p.is_dir() {
            let root = root.unwrap_or(p);
            for e in walkdir::WalkDir::new(p).sort_by_file_name().into_iter() {
                let e = e.map_err(std::io::Error::other)?;
                let path = e.path();
                if e.file_type().is_file() && path.extension().is_some_and(|x| x == "lean") {
                    let rel = path.strip_prefix(root).unwrap_or(path);
                    jobs.push(Job {
                        path: path.to_path_buf(),
                        file: rel.to_string_lossy().into_owned(),
                        module: module_name(rel),
                    });
                }
            }
        } else {
            let rel = match root {
                Some(r) => p.strip_prefix(r).unwrap_or(p).to_path_buf(),
                None => PathBuf::from(p.file_name().unwrap_or_default()),
            };
            jobs.push(Job {
                path: p.clone(),
                file: rel.to_string_lossy().into_owned(),
                module: module_name(&rel),
            });
        }
    }
    Ok(jobs)
}

/// Mapped input must remain intact until every output batch has been serialized.
fn reject_output_alias(out: &Path, jobs: &[Job], context_jobs: &[Job]) -> std::io::Result<()> {
    let output = match same_file::Handle::from_path(out) {
        Ok(handle) => handle,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for job in jobs.iter().chain(context_jobs) {
        if same_file::Handle::from_path(&job.path)? == output {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("--mmap output aliases input: {}", job.path.display()),
            ));
        }
    }
    Ok(())
}

enum Data {
    Vec(Vec<u8>),
    Map(memmap2::Mmap),
}

impl std::ops::Deref for Data {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Data::Vec(v) => v,
            Data::Map(m) => m,
        }
    }
}

fn read(path: &Path, mmap: bool) -> std::io::Result<Data> {
    if mmap {
        let f = std::fs::File::open(path)?;
        if f.metadata()?.len() == 0 {
            return Ok(Data::Vec(Vec::new()));
        }
        // SAFETY: the file is only read; concurrent modification is the caller's responsibility.
        Ok(Data::Map(unsafe { memmap2::Mmap::map(&f)? }))
    } else {
        std::fs::read(path).map(Data::Vec)
    }
}

/// Reads and parses files in parallel, keeping their bytes.
fn read_parsed(jobs: &[Job], mmap: bool) -> std::io::Result<Vec<(Data, lean_source::Parsed)>> {
    jobs.par_iter()
        .map(|j| {
            let data = read(&j.path, mmap)
                .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", j.path.display())))?;
            let parsed = lean_source::parse(&data);
            Ok((data, parsed))
        })
        .collect()
}

/// The files of a project as reference resolution reads them.
fn source_files<'a>(
    parsed: &'a [(Data, lean_source::Parsed)],
    jobs: &'a [Job],
) -> Vec<SourceFile<'a>> {
    parsed
        .iter()
        .zip(jobs)
        .map(|((data, parsed), job)| SourceFile {
            module: &job.module,
            source: data,
            parsed,
        })
        .collect()
}

/// Context files as reference resolution reads them. Each takes part in the modules that
/// import it under its whole path, which ends with the name that imports use.
fn context_sources<'a>(
    context: &'a [(Data, lean_source::Parsed)],
    modules: &'a [String],
) -> Vec<SourceFile<'a>> {
    context
        .iter()
        .zip(modules)
        .map(|((data, parsed), module)| SourceFile {
            module,
            source: data,
            parsed,
        })
        .collect()
}

/// Reads the files as one project with the context files: after a first pass, the files that
/// read differently against what the project declares are read again
/// (`Parsed::needs_project`).
fn read_project(
    o: &Opts,
    jobs: &[Job],
    context: &[(Data, lean_source::Parsed)],
) -> std::io::Result<Vec<(Data, lean_source::Parsed)>> {
    let first = read_parsed(jobs, o.mmap)?;
    let needs_project = jobs.len() > 1
        || o.derive_names
        || !context.is_empty()
        || first
            .iter()
            .any(|(_, parsed)| parsed.needs_structure_context || parsed.needs_simps_context);
    if !needs_project {
        return Ok(first);
    }
    let ctx = lean_source::Context::build(
        context.iter().chain(&first).map(|(_, parsed)| parsed),
        o.name_ranges,
    );
    Ok(first
        .into_par_iter()
        .map(|(data, parsed)| {
            if parsed.needs_project(&data) {
                let again = lean_source::parse_in(&data, &ctx);
                (data, again)
            } else {
                (data, parsed)
            }
        })
        .collect())
}

/// Adds the names that `--derive-names` derives to the declarations of every file.
fn add_derived_names(
    files: &mut [(Data, lean_source::Parsed)],
    jobs: &[Job],
    context: &[(Data, lean_source::Parsed)],
    context_modules: &[String],
    ranges_at_name: bool,
) {
    let derived = derive_names(
        &source_files(files, jobs),
        &context_sources(context, context_modules),
    );
    for ((_, parsed), names) in files.iter_mut().zip(&derived) {
        apply_derived_names(parsed, names, ranges_at_name);
    }
}

/// Parses the files as one project with the context files, resolves the references of every
/// declaration, and writes the statement context of each named declaration in file order.
/// With `--derive-names` the derived names are added before references are resolved.
fn write_statement_contexts(o: &Opts, jobs: &[Job], context_jobs: &[Job]) -> std::io::Result<()> {
    let known_names: Vec<String> = match &o.known_names {
        Some(path) => std::fs::read_to_string(path)?
            .lines()
            .filter(|line| !line.is_empty())
            .map(String::from)
            .collect(),
        None => Vec::new(),
    };
    let context = read_parsed(context_jobs, o.mmap)?;
    let context_modules: Vec<String> = context_jobs.iter().map(|j| full_module(&j.path)).collect();
    let mut files = read_project(o, jobs, &context)?;
    if o.derive_names {
        add_derived_names(&mut files, jobs, &context, &context_modules, o.name_ranges);
    }
    let (sources, context_sources) = (
        source_files(&files, jobs),
        context_sources(&context, &context_modules),
    );
    let references = Project::with_context(&sources, &context_sources, &known_names, false)
        .detailed_references();
    let statement_files: Vec<StatementFile> = files
        .iter()
        .zip(&references)
        .map(|((data, parsed), references)| StatementFile::new(data, parsed, Some(references)))
        .collect();
    let context_files: Vec<StatementFile> = context
        .iter()
        .map(|(data, parsed)| StatementFile::new(data, parsed, None))
        .collect();
    let contexts = statement_contexts_with(&statement_files, &context_files);
    // An alias may be shown the statement of a declaration of a context file.
    let names: Vec<&str> = jobs
        .iter()
        .chain(context_jobs)
        .map(|job| job.file.as_str())
        .collect();
    let mut writer: Box<dyn Write> = match &o.out {
        Some(path) => Box::new(std::io::BufWriter::with_capacity(
            OUTPUT_BUFFER_BYTES,
            std::fs::File::create(path)?,
        )),
        None => Box::new(std::io::BufWriter::with_capacity(
            OUTPUT_BUFFER_BYTES,
            std::io::stdout().lock(),
        )),
    };
    let batches = jobs
        .chunks(1024)
        .zip(statement_files.chunks(1024))
        .zip(contexts.chunks(1024));
    for ((batch_jobs, batch_files), batch_contexts) in batches {
        let outputs: Vec<String> = batch_jobs
            .par_iter()
            .zip(batch_files)
            .zip(batch_contexts)
            .map(|((job, file), file_contexts)| {
                let mut out = String::new();
                write_statements(
                    &mut out,
                    &job.file,
                    &job.module,
                    &file.declarations,
                    file_contexts,
                    &names,
                );
                out
            })
            .collect();
        for output in outputs {
            writer.write_all(output.as_bytes())?;
        }
    }
    writer.flush()
}

/// A context file's module name: its whole path with dots, which ends with the name that
/// imports use.
fn full_module(path: &Path) -> String {
    let path = path.with_extension("");
    let parts = path.components().filter_map(|c| match c {
        std::path::Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
        _ => None,
    });
    parts.collect::<Vec<_>>().join(".")
}

fn main() {
    let o = match args() {
        Ok(o) => o,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("lean-source: {e}");
            }
            eprint!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Some(j) = o.jobs {
        rayon::ThreadPoolBuilder::new()
            .num_threads(j)
            .build_global()
            .ok();
    }
    let t0 = Instant::now();
    let jobs = collect(&o.paths, o.root.as_deref()).unwrap_or_else(|e| {
        eprintln!("lean-source: {e}");
        std::process::exit(1);
    });
    let context_jobs = collect(&o.context, None).unwrap_or_else(|e| {
        eprintln!("lean-source: {e}");
        std::process::exit(1);
    });
    if o.mmap
        && !o.stats
        && let Some(out) = &o.out
    {
        reject_output_alias(out, &jobs, &context_jobs).unwrap_or_else(|e| {
            eprintln!("lean-source: {e}");
            std::process::exit(1);
        });
    }
    if o.statements {
        write_statement_contexts(&o, &jobs, &context_jobs).unwrap_or_else(|e| {
            eprintln!("lean-source: {e}");
            std::process::exit(1);
        });
        return;
    }
    let t_walk = t0.elapsed();
    let opts = JsonOptions { text: o.text };
    let t1 = Instant::now();
    let context_first: Vec<Option<(usize, lean_source::Parsed, Option<Data>)>> = context_jobs
        .par_iter()
        .map(|j| match read(&j.path, o.mmap) {
            Ok(data) => Some((
                data.len(),
                lean_source::parse(&data),
                o.derive_names.then_some(data),
            )),
            Err(e) => {
                eprintln!("lean-source: {}: {e}", j.path.display());
                None
            }
        })
        .collect();
    if context_first.iter().any(Option::is_none) {
        std::process::exit(1);
    }
    let context_bytes: usize = context_first.iter().flatten().map(|x| x.0).sum();
    // With several files, a first pass collects what the project declares and translates.
    // First pass: every file on its own.
    let mut first: Vec<Option<(Data, lean_source::Parsed)>> = jobs
        .par_iter()
        .map(|j| match read(&j.path, o.mmap) {
            Ok(d) => {
                let p = lean_source::parse(&d);
                Some((d, p))
            }
            Err(e) => {
                eprintln!("lean-source: {}: {e}", j.path.display());
                None
            }
        })
        .collect();
    if first.iter().any(Option::is_none) {
        std::process::exit(1);
    }
    // With several files, the names that to_additive and to_dual generate depend on the rest of
    // the project; files that use them are read again with that context.
    let needs_project = jobs.len() > 1
        || o.derive_names
        || !context_jobs.is_empty()
        || first
            .iter()
            .flatten()
            .any(|(_, parsed)| parsed.needs_structure_context || parsed.needs_simps_context);
    let ctx = (needs_project && !o.no_project).then(|| {
        lean_source::Context::build(
            context_first
                .iter()
                .flatten()
                .map(|x| &x.1)
                .chain(first.iter().flatten().map(|x| &x.1)),
            o.name_ranges,
        )
    });
    let context_kept = match o.derive_names {
        true => context_first,
        false => Vec::new(),
    };
    let stdout = std::io::stdout();
    let mut writer: Option<Box<dyn Write>> = if o.stats {
        None
    } else {
        Some(match &o.out {
            Some(p) => Box::new(std::io::BufWriter::with_capacity(
                OUTPUT_BUFFER_BYTES,
                std::fs::File::create(p).expect("cannot create output"),
            )),
            None => Box::new(std::io::BufWriter::with_capacity(
                OUTPUT_BUFFER_BYTES,
                stdout.lock(),
            )),
        })
    };
    let mut bytes = 0;
    let mut decls = 0;
    if o.derive_names {
        let mut parsed: Vec<(Data, lean_source::Parsed)> = first
            .par_iter_mut()
            .map(|first| {
                let (data, parsed) = first.take().expect("all source files were read");
                let parsed = match &ctx {
                    Some(ctx) if parsed.needs_project(&data) => lean_source::parse_in(&data, ctx),
                    _ => parsed,
                };
                (data, parsed)
            })
            .collect();
        let context: Vec<(Data, lean_source::Parsed)> = context_kept
            .into_iter()
            .flatten()
            .map(|(_, parsed, data)| (data.expect("kept with --derive-names"), parsed))
            .collect();
        let modules: Vec<String> = context_jobs.iter().map(|j| full_module(&j.path)).collect();
        add_derived_names(&mut parsed, &jobs, &context, &modules, o.name_ranges);
        for (j, (data, parsed)) in jobs.iter().zip(&parsed) {
            bytes += data.len();
            decls += parsed.decls.len();
            if let Some(writer) = &mut writer {
                let mut out = String::new();
                write_decls(&mut out, &j.file, &j.module, data, parsed, opts);
                writer.write_all(out.as_bytes()).expect("write failed");
            }
        }
        first.clear();
    }
    // Preserve file order while limiting serialized output to one batch. Large projects no
    // longer need a second, corpus-sized allocation for JSON before the first write.
    for (batch_jobs, batch_first) in jobs.chunks(1024).zip(first.chunks_mut(1024)) {
        let results: Vec<(usize, usize, String)> = batch_jobs
            .par_iter()
            .zip(batch_first.par_iter_mut())
            .map(|(j, first)| {
                let (data, parsed) = first.take().expect("all source files were read");
                let parsed = match &ctx {
                    Some(ctx) if parsed.needs_project(&data) => lean_source::parse_in(&data, ctx),
                    _ => parsed,
                };
                let mut out = String::new();
                if !o.stats {
                    if o.commands {
                        write_commands(&mut out, &j.file, &j.module, &data, &parsed);
                    } else {
                        write_decls(&mut out, &j.file, &j.module, &data, &parsed, opts);
                    }
                }
                (data.len(), parsed.decls.len(), out)
            })
            .collect();
        for (file_bytes, file_decls, output) in results {
            bytes += file_bytes;
            decls += file_decls;
            if let Some(writer) = &mut writer {
                writer.write_all(output.as_bytes()).expect("write failed");
            }
        }
    }
    if let Some(writer) = &mut writer {
        writer.flush().expect("write failed");
    }
    let t_parse = t1.elapsed();
    if o.stats {
        if !context_jobs.is_empty() {
            eprintln!(
                "context files {} bytes {}",
                context_jobs.len(),
                context_bytes
            );
        }
        eprintln!(
            "files {} bytes {} declarations {} threads {} walk {:.1} ms parse {:.1} ms ({:.0} MB/s)",
            jobs.len(),
            bytes,
            decls,
            rayon::current_num_threads(),
            t_walk.as_secs_f64() * 1e3,
            t_parse.as_secs_f64() * 1e3,
            bytes as f64 / t_parse.as_secs_f64() / 1e6
        );
    }
}
