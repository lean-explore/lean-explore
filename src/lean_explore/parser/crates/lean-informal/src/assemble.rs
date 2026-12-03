//! Turns the model's answers into one description per target.
//!
//! Each answer should hold one `### Full.Name` section per name its request listed, the
//! description on the lines below the header; a JSON object keyed by the names is accepted
//! too. A name that is missing or empty is reported so that it can be asked for again; a name
//! that no request listed is counted as invented and ignored. Routed names are filled in
//! afterwards: an alias copies its target's description, and a `reassoc` or `elementwise`
//! lemma copies its parent's with one sentence added. A route whose source has no description
//! is reported as missing too, and so is an unmatched target the fallback did not describe.

use crate::plan::{Batch, Route};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The raw text the model returned for one request.
#[derive(Clone, Debug, Deserialize)]
pub struct Response {
    pub batch: String,
    pub content: String,
}

/// A description and where it came from.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Description {
    pub name: String,
    pub description: String,
    /// `model`, `fallback`, `alias`, `reassoc` or `elementwise`.
    pub route: String,
}

/// The result of assembling every request of a run.
#[derive(Debug, Default, Serialize)]
pub struct Assembly {
    pub descriptions: Vec<Description>,
    /// Names that still have no description.
    pub missing: Vec<String>,
    /// Keys the model returned that its request did not ask for.
    pub invented: usize,
    /// Requests whose answer was absent or not a JSON object.
    pub malformed: Vec<String>,
}

/// The JSON object in a model answer, with or without a Markdown code fence around it.
pub fn extract_object(content: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    let start = content.find('{')?;
    let end = content.rfind('}')?;
    if end < start {
        return None;
    }
    match serde_json::from_str(&content[start..=end]) {
        Ok(serde_json::Value::Object(object)) => Some(object),
        _ => None,
    }
}

/// Adds the fixed sentence of a derived lemma to its parent's description.
///
/// A description of the form `**Title.** Body` keeps that form, with the rule named in the
/// title.
pub fn derive(rule: &str, parent: &str) -> String {
    let (label, sentence) = match rule {
        "reassoc" => (
            "reassociated form",
            "The same equality also holds after composing both sides on the right with an \
             arbitrary further morphism, with the composites associated to the right.",
        ),
        _ => (
            "elementwise form",
            "The same equality also holds pointwise: both sides agree when applied to an \
             arbitrary element.",
        ),
    };
    let parent = parent.trim();
    if let Some(rest) = parent.strip_prefix("**")
        && let Some((title, body)) = rest.split_once("**")
    {
        let title = title.trim().trim_end_matches('.');
        return format!("**{title} ({label}).** {} {sentence}", body.trim());
    }
    format!("{parent} {sentence}")
}

/// The text of a Markdown heading line of any level, as in `### Name` or `## Name`.
fn heading(line: &str) -> Option<&str> {
    let line = line.trim_start();
    let level = line.len() - line.trim_start_matches('#').len();
    let rest = &line[level..];
    ((1..=6).contains(&level) && rest.starts_with(' ')).then(|| rest.trim())
}

/// The `### Name` sections of an answer, by name. A heading of another level also starts a
/// section, so that a name the model set at the wrong level does not end up in the text
/// above it. Code fence lines are dropped.
fn sections(content: &str) -> Vec<(String, Option<String>)> {
    let mut found = Vec::new();
    let mut current: Option<(String, Vec<&str>)> = None;
    let mut close = |section: Option<(String, Vec<&str>)>| {
        if let Some((name, body)) = section {
            found.push((name, Some(body.join("\n").trim().to_string())));
        }
    };
    for line in content.lines() {
        if line.trim() == "<!-- END DESCRIPTION -->" || line.trim() == "```" {
            close(current.take());
        } else if let Some(header) = heading(line) {
            close(current.take());
            current = Some((header.trim_matches('`').to_string(), Vec::new()));
        } else if let Some((_, body)) = current.as_mut()
            && !line.trim_start().starts_with("```")
        {
            body.push(line);
        }
    }
    close(current);
    found
}

/// Keeps duplicate JSON keys until their descriptions can be checked for conflicts.
struct AnswerEntries(Vec<(String, Option<String>)>);

impl<'de> Deserialize<'de> for AnswerEntries {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct EntriesVisitor;
        impl<'de> serde::de::Visitor<'de> for EntriesVisitor {
            type Value = AnswerEntries;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("an object mapping declaration names to descriptions")
            }

            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut entries = Vec::new();
                while let Some((name, value)) = map.next_entry::<String, serde_json::Value>()? {
                    entries.push((
                        name.trim_matches('`').to_string(),
                        value.as_str().map(str::to_string),
                    ));
                }
                Ok(AnswerEntries(entries))
            }
        }
        deserializer.deserialize_map(EntriesVisitor)
    }
}

fn extract_entries(content: &str) -> Option<Vec<(String, Option<String>)>> {
    let found = sections(content);
    if !found.is_empty() {
        return Some(found);
    }
    let start = content.find('{')?;
    let end = content.rfind('}')?;
    if end < start {
        return None;
    }
    serde_json::from_str::<AnswerEntries>(&content[start..=end])
        .ok()
        .map(|entries| entries.0)
}

/// A conflicting duplicate, including a non-string value, invalidates that name.
fn unambiguous_answers(
    entries: impl IntoIterator<Item = (String, Option<String>)>,
) -> HashMap<String, String> {
    let mut found: HashMap<String, Option<String>> = HashMap::new();
    for (name, text) in entries {
        use std::collections::hash_map::Entry;
        match found.entry(name) {
            Entry::Vacant(entry) => {
                entry.insert(text);
            }
            Entry::Occupied(mut entry) => {
                if entry.get().as_deref().map(str::trim) != text.as_deref().map(str::trim) {
                    entry.insert(None);
                }
            }
        }
    }
    found
        .into_iter()
        .filter_map(|(name, text)| text.map(|text| (name, text)))
        .collect()
}

/// The descriptions in a model answer, by name. Conflicting duplicates are omitted.
/// None if the answer has neither Markdown sections nor a JSON object.
pub fn extract_answers(content: &str) -> Option<HashMap<String, String>> {
    extract_entries(content).map(unambiguous_answers)
}

/// Accepts exact names and the exact annotated spelling used in the request's list.
/// The aliases belong only to this batch; arbitrary suffixes are never removed.
fn allowed_headers(batch: &Batch) -> HashMap<String, String> {
    unambiguous_answers(batch.items.iter().flat_map(|item| {
        let note = item.note.as_deref().filter(|note| !note.is_empty());
        let detail = match note {
            Some(note) => format!("{}; {note}", item.kind),
            None => item.kind.clone(),
        };
        [
            (item.name.clone(), Some(item.name.clone())),
            (format!("{} ({detail})", item.name), Some(item.name.clone())),
        ]
    }))
}

fn record_model_answers(
    batches: &[Batch],
    responses: &[Response],
    found: &mut BTreeMap<String, (String, String)>,
    assembly: &mut Assembly,
) {
    let by_batch = unambiguous_answers(
        responses
            .iter()
            .map(|response| (response.batch.clone(), Some(response.content.clone()))),
    );
    for batch in batches {
        let Some(entries) = by_batch
            .get(&batch.id)
            .and_then(|content| extract_entries(content))
        else {
            assembly.malformed.push(batch.id.clone());
            continue;
        };
        let allowed = allowed_headers(batch);
        let unknown: HashSet<&str> = entries
            .iter()
            .filter(|(name, _)| !allowed.contains_key(name))
            .map(|(name, _)| name.as_str())
            .collect();
        assembly.invented += unknown.len();
        let answers = unambiguous_answers(entries.into_iter().filter_map(|(name, text)| {
            allowed
                .get(&name)
                .map(|canonical| (canonical.clone(), text))
        }));
        for item in &batch.items {
            let text = answers.get(&item.name).map(|text| text.trim());
            if let Some(text) = text.filter(|text| !text.is_empty()) {
                found.insert(item.name.clone(), (text.to_string(), "model".to_string()));
            }
        }
    }
}

/// Resolves routes until no more can be resolved, so that chains such as an alias of a
/// `reassoc` lemma are followed. A route from a target waits for that target's new
/// description; only a route from outside the targets uses an existing one.
fn resolve_routes(
    routes: &[Route],
    found: &mut BTreeMap<String, (String, String)>,
    known: &HashMap<String, String>,
    targets: &HashSet<&str>,
) {
    loop {
        let mut progressed = false;
        for route in routes {
            if found.contains_key(&route.name) {
                continue;
            }
            let source = found
                .get(&route.from)
                .map(|(text, _)| text.clone())
                .or_else(|| {
                    (!targets.contains(route.from.as_str()))
                        .then(|| known.get(&route.from).cloned())
                        .flatten()
                });
            if let Some(source) = source {
                let text = match route.rule.as_str() {
                    "alias" => source,
                    rule => derive(rule, &source),
                };
                found.insert(route.name.clone(), (text, route.rule.clone()));
                progressed = true;
            }
        }
        if !progressed {
            return;
        }
    }
}

/// Assembles the descriptions of a run.
///
/// # Arguments
/// * `batches` - the requests of the plan.
/// * `routes` - the routed names of the plan.
/// * `responses` - the model's answer to each request.
/// * `fallback` - descriptions written one declaration at a time, for unmatched targets and
///   for names a request missed; a model answer takes precedence.
/// * `unmatched` - targets the plan left to the per-declaration prompt.
/// * `known` - existing descriptions of names outside the targets, for aliases of them.
pub fn assemble(
    batches: &[Batch],
    routes: &[Route],
    responses: &[Response],
    fallback: &HashMap<String, String>,
    unmatched: &[String],
    known: &HashMap<String, String>,
) -> Assembly {
    let mut assembly = Assembly::default();
    let mut found: BTreeMap<String, (String, String)> = BTreeMap::new();
    record_model_answers(batches, responses, &mut found, &mut assembly);
    let wanted: HashSet<&str> = batches
        .iter()
        .flat_map(|batch| batch.items.iter().map(|item| item.name.as_str()))
        .chain(routes.iter().map(|route| route.name.as_str()))
        .chain(unmatched.iter().map(String::as_str))
        .collect();
    for (name, text) in fallback {
        if wanted.contains(name.as_str()) && !text.trim().is_empty() {
            found
                .entry(name.clone())
                .or_insert_with(|| (text.trim().to_string(), "fallback".to_string()));
        }
    }
    resolve_routes(routes, &mut found, known, &wanted);
    for name in wanted {
        if !found.contains_key(name) {
            assembly.missing.push(name.to_string());
        }
    }
    assembly.missing.sort();
    assembly.missing.dedup();
    assembly.descriptions = found
        .into_iter()
        .map(|(name, (description, route))| Description {
            name,
            description,
            route,
        })
        .collect();
    assembly
}
