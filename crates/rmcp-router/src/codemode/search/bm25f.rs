//! Fielded BM25F indexing and deterministic retrieval over MCP tools.
//!
//! Most users configure this through [`SearchConfig`] and
//! [`CodeModeBuilder::search`](crate::codemode::CodeModeBuilder::search). The [`Bm25fSearcher`] type is the
//! built-in implementation for advanced standalone use; query semantics are documented in the
//! [`search` module](crate::codemode::search#query-modes).

use std::collections::{HashMap, HashSet};

use rmcp::model::{JsonObject, Tool};
use serde_json::Value;

use crate::codemode::config::SearchConfig;
use crate::codemode::search::tokenizer::Tokenizer;
use crate::codemode::search::{IndexedTool, SearchHit, SearchOutcome, SearchQuery, ToolSearcher};

#[derive(Debug)]
struct DocFields {
    tf: [HashMap<String, usize>; 5],
    len: [usize; 5],
}

/// Lightweight per-tool metadata retained after indexing so full `Tool` schemas
/// and `search_keywords` can be dropped immediately after `Bm25fSearcher::build`.
#[derive(Debug)]
struct IndexedMeta {
    mcp_name: String,
    js_path: String,
    group_segments: Vec<String>,
}

/// Pure-Rust fielded BM25F searcher with group filters and exact tool lookup.
///
/// The index is immutable after construction. It weights five fields independently—names,
/// search-only keywords, descriptions, schema names, and schema descriptions—and uses [`SearchConfig::weights`] for
/// field boosts, length normalization, and term saturation. Keyword matching is OR-based; equal
/// scores are ordered by JavaScript path.
///
/// Build a new value when the tool set or search configuration changes. [`Tokenizer::from_config`]
/// is used internally, so Chinese configuration and `search-zh` behavior are preserved.
#[derive(Debug)]
pub struct Bm25fSearcher {
    config: SearchConfig,
    root_namespace: String,
    tokenizer: Tokenizer,
    entries: Vec<IndexedMeta>,
    docs: Vec<DocFields>,
    avgdl: [f64; 5],
    df: HashMap<String, usize>,
    /// Fast lookup by raw MCP tool name or sanitized JS path (with or without root namespace).
    exact_lookup: HashMap<String, usize>,
}

impl Bm25fSearcher {
    /// Builds an immutable index over searchable `entries`.
    ///
    /// `root_namespace` must match the prefix used in each [`IndexedTool::js_path`]. It enables
    /// exact lookup by full path (`tools.github.pr.list`), path without root (`github.pr.list`),
    /// and original MCP name, and lets group filters optionally include that root.
    ///
    /// Entries are expected to have passed exposure filtering. Empty indexes are valid and simply
    /// produce empty outcomes.
    #[must_use]
    pub fn build(
        entries: Vec<IndexedTool>,
        config: SearchConfig,
        root_namespace: impl Into<String>,
    ) -> Self {
        let root_namespace = root_namespace.into();
        #[cfg(feature = "search-zh")]
        let tokenizer = {
            let mut effective = config.clone();
            for entry in &entries {
                for kw in &entry.search_keywords {
                    let trimmed = kw.trim();
                    if !trimmed.is_empty() {
                        effective.zh_domain_words.push(trimmed.to_string());
                    }
                }
            }
            Tokenizer::from_config(&effective)
        };
        #[cfg(not(feature = "search-zh"))]
        let tokenizer = Tokenizer::from_config(&config);

        let mut docs = Vec::with_capacity(entries.len());
        let mut metas = Vec::with_capacity(entries.len());
        let mut total_len = [0usize; 5];
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut exact_lookup = HashMap::new();
        let root_dot = format!("{root_namespace}.");

        for (idx, entry) in entries.into_iter().enumerate() {
            let mcp_name = entry.tool.name.to_string();
            exact_lookup.insert(mcp_name.clone(), idx);
            exact_lookup.insert(entry.js_path.clone(), idx);
            if let Some(stripped) = entry.js_path.strip_prefix(&root_dot) {
                exact_lookup.insert(stripped.to_string(), idx);
            }

            let fields = extract_doc_fields(
                &entry.tool,
                &entry.group_segments,
                &entry.search_keywords,
                &tokenizer,
            );
            let mut seen_in_doc: HashSet<&str> = HashSet::new();
            for f in 0..5 {
                total_len[f] += fields.len[f];
                for term in fields.tf[f].keys() {
                    seen_in_doc.insert(term.as_str());
                }
            }
            for term in seen_in_doc {
                *df.entry(term.to_string()).or_insert(0) += 1;
            }
            docs.push(fields);
            metas.push(IndexedMeta {
                mcp_name,
                js_path: entry.js_path,
                group_segments: entry.group_segments,
            });
        }

        let n = metas.len().max(1) as f64;
        let avgdl = [
            (total_len[0] as f64 / n).max(1.0),
            (total_len[1] as f64 / n).max(1.0),
            (total_len[2] as f64 / n).max(1.0),
            (total_len[3] as f64 / n).max(1.0),
            (total_len[4] as f64 / n).max(1.0),
        ];

        Self { config, root_namespace, tokenizer, entries: metas, docs, avgdl, df, exact_lookup }
    }

    pub(crate) fn clamped_limit(&self, limit: Option<usize>) -> usize {
        let max_limit = self.config.max_limit.max(1);
        limit.unwrap_or(self.config.default_limit).clamp(1, max_limit)
    }

    pub(crate) fn filter_candidates(&self, group: Option<&str>) -> (Option<String>, Vec<usize>) {
        let group_prefix = group.map(|g| self.normalize_group_prefix(g)).unwrap_or_default();
        let resolved_group =
            if group_prefix.is_empty() { None } else { Some(group_prefix.join(".")) };
        let candidate_indices: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| self.matches_group(entry, &group_prefix))
            .map(|(idx, _)| idx)
            .collect();
        (resolved_group, candidate_indices)
    }

    pub(crate) fn score_candidates(
        &self,
        candidate_indices: &[usize],
        trimmed_query: &str,
    ) -> Vec<(usize, f64)> {
        let query_terms = self.tokenizer.tokenize_query(trimmed_query);
        if query_terms.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(usize, f64)> = candidate_indices
            .iter()
            .copied()
            .filter_map(|idx| {
                let s = self.score_doc(idx, &query_terms);
                (s > 0.0).then_some((idx, s))
            })
            .collect();
        scored.sort_by(|(idx_a, sa), (idx_b, sb)| {
            sb.total_cmp(sa)
                .then_with(|| self.entries[*idx_a].js_path.cmp(&self.entries[*idx_b].js_path))
        });
        scored
    }

    pub(crate) fn entry_mcp_name(&self, idx: usize) -> &str {
        &self.entries[idx].mcp_name
    }

    pub(crate) fn entry_js_path(&self, idx: usize) -> &str {
        &self.entries[idx].js_path
    }

    fn normalize_group_prefix(&self, raw: &str) -> Vec<String> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case(&self.root_namespace) {
            return Vec::new();
        }
        let root_dot = format!("{}.", self.root_namespace);
        let without_root = if trimmed.len() >= root_dot.len()
            && trimmed.is_char_boundary(root_dot.len())
            && trimmed[..root_dot.len()].eq_ignore_ascii_case(&root_dot)
        {
            &trimmed[root_dot.len()..]
        } else {
            trimmed
        };
        let normalized = crate::codemode::config::normalize_group_key(without_root);
        let cleaned = normalized.trim_matches('.');
        if cleaned.is_empty() {
            return Vec::new();
        }
        cleaned.split('.').filter(|s| !s.is_empty()).map(ToString::to_string).collect()
    }

    fn matches_group(&self, entry: &IndexedMeta, prefix: &[String]) -> bool {
        if prefix.is_empty() {
            return true;
        }
        if prefix.iter().any(|seg| seg.contains('*')) {
            let full_segs: Vec<String> = entry
                .js_path
                .strip_prefix(&format!("{}.", self.root_namespace))
                .unwrap_or(&entry.js_path)
                .split('.')
                .map(ToString::to_string)
                .collect();
            return crate::codemode::browse::matches_glob_ci(&full_segs, prefix);
        }
        if entry.group_segments.len() < prefix.len() {
            return false;
        }
        entry.group_segments.iter().zip(prefix.iter()).all(|(a, b)| a.eq_ignore_ascii_case(b))
    }

    fn score_doc(&self, doc_idx: usize, query_terms: &[String]) -> f64 {
        let doc = &self.docs[doc_idx];
        let w = &self.config.weights;
        let weights = [w.name, w.keywords, w.description, w.schema_names, w.schema_descriptions];
        let bs =
            [w.b_name, w.b_keywords, w.b_description, w.b_schema_names, w.b_schema_descriptions];
        let n = self.entries.len() as f64;

        let mut total_score = 0.0;
        let mut seen_q: HashSet<&str> = HashSet::new();

        for term in query_terms {
            if !seen_q.insert(term.as_str()) {
                continue;
            }
            let Some(&doc_freq) = self.df.get(term) else {
                continue;
            };
            let idf = ((n - doc_freq as f64 + 0.5) / (doc_freq as f64 + 0.5) + 1.0).ln();

            let mut weighted_tf = 0.0;
            for f in 0..5 {
                if let Some(&tf) = doc.tf[f].get(term) {
                    let norm = (1.0 - bs[f]) + bs[f] * (doc.len[f] as f64 / self.avgdl[f]);
                    weighted_tf += weights[f] * (tf as f64 / norm.max(1e-6));
                }
            }
            if weighted_tf > 0.0 {
                total_score += idf * (weighted_tf * (w.k1 + 1.0)) / (weighted_tf + w.k1);
            }
        }

        total_score
    }
}

impl ToolSearcher for Bm25fSearcher {
    fn search(&self, query: &SearchQuery) -> SearchOutcome {
        let limit = self.clamped_limit(query.limit);

        // 1. Exact tool lookup mode (`tools: [...]`).
        if let Some(exact_names) = &query.tools
            && !exact_names.is_empty()
        {
            let mut hits = Vec::new();
            let mut not_found = Vec::new();
            let mut seen = HashSet::new();

            for raw_name in exact_names {
                let key = raw_name.trim();
                let resolved = self.exact_lookup.get(key).copied().or_else(|| {
                    key.strip_prefix(&format!("{}.", self.root_namespace))
                        .and_then(|s| self.exact_lookup.get(s).copied())
                });
                if let Some(idx) = resolved {
                    if seen.insert(idx) {
                        hits.push(SearchHit {
                            mcp_name: self.entries[idx].mcp_name.clone(),
                            js_path: self.entries[idx].js_path.clone(),
                            score: 1.0,
                        });
                    }
                } else {
                    not_found.push(raw_name.clone());
                }
            }

            let total_matched = hits.len();
            hits.truncate(limit);
            return SearchOutcome { hits, total_matched, not_found, resolved_group: None };
        }

        // 2. Group glob detection: either explicit `query.group` or a glob-like `query.query` (e.g. "github.pr.*").
        let mut effective_group = query.group.clone();
        let mut effective_query = query.query.clone().unwrap_or_default();

        let trimmed_q = effective_query.trim();
        if effective_group.is_none()
            && !trimmed_q.is_empty()
            && !trimmed_q.contains(char::is_whitespace)
            && trimmed_q.contains('*')
        {
            if trimmed_q != "*" {
                effective_group = Some(trimmed_q.to_string());
            }
            effective_query.clear();
        } else if trimmed_q == "*" {
            effective_query.clear();
        }

        let (resolved_group, candidate_indices) =
            self.filter_candidates(effective_group.as_deref());
        let has_explicit_query = !effective_query.trim().is_empty();

        // 3. Pure browse mode (no keyword query).
        if !has_explicit_query {
            let mut hits: Vec<SearchHit> = candidate_indices
                .into_iter()
                .map(|idx| SearchHit {
                    mcp_name: self.entries[idx].mcp_name.clone(),
                    js_path: self.entries[idx].js_path.clone(),
                    score: 1.0,
                })
                .collect();
            hits.sort_by(|a, b| a.js_path.cmp(&b.js_path));
            let total_matched = hits.len();
            hits.truncate(limit);
            return SearchOutcome { hits, total_matched, not_found: Vec::new(), resolved_group };
        }

        // 4. BM25F ranked retrieval within candidate set.
        let scored = self.score_candidates(&candidate_indices, &effective_query);
        let total_matched = scored.len();
        let hits = scored
            .into_iter()
            .take(limit)
            .map(|(idx, score)| SearchHit {
                mcp_name: self.entries[idx].mcp_name.clone(),
                js_path: self.entries[idx].js_path.clone(),
                score,
            })
            .collect();

        SearchOutcome { hits, total_matched, not_found: Vec::new(), resolved_group }
    }
}

fn extract_doc_fields(
    tool: &Tool,
    group_segments: &[String],
    search_keywords: &[String],
    tokenizer: &Tokenizer,
) -> DocFields {
    let mut name_text = String::from(tool.name.as_ref());
    for seg in group_segments {
        name_text.push(' ');
        name_text.push_str(seg);
    }
    if let Some(title) = &tool.title {
        name_text.push(' ');
        name_text.push_str(title);
    }
    if let Some(title) = tool.annotations.as_ref().and_then(|a| a.title.as_deref()) {
        name_text.push(' ');
        name_text.push_str(title);
    }

    let desc_text = tool.description.as_deref().unwrap_or_default();

    let mut schema_names = String::new();
    let mut schema_descs = String::new();
    extract_schema_text(&tool.input_schema, &mut schema_names, &mut schema_descs);
    if let Some(out_schema) = &tool.output_schema {
        extract_schema_text(out_schema, &mut schema_names, &mut schema_descs);
    }

    let keywords_text = search_keywords.join(" ");

    let raw_tokens = [
        tokenizer.tokenize_index(&name_text),
        tokenizer.tokenize_index(&keywords_text),
        tokenizer.tokenize_index(desc_text),
        tokenizer.tokenize_index(&schema_names),
        tokenizer.tokenize_index(&schema_descs),
    ];

    let mut tf = [HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new()];
    let mut len = [0usize; 5];

    for f in 0..5 {
        len[f] = raw_tokens[f].len();
        for tok in &raw_tokens[f] {
            *tf[f].entry(tok.clone()).or_insert(0) += 1;
        }
    }

    DocFields { tf, len }
}

fn extract_schema_text(schema: &JsonObject, names_out: &mut String, descs_out: &mut String) {
    let val = Value::Object(schema.clone());
    walk_schema_text(&val, names_out, descs_out);
}

fn walk_schema_text(val: &Value, names_out: &mut String, descs_out: &mut String) {
    match val {
        Value::Object(map) => {
            if let Some(Value::String(d)) = map.get("description") {
                descs_out.push(' ');
                descs_out.push_str(d);
            }
            if let Some(Value::String(t)) = map.get("title") {
                names_out.push(' ');
                names_out.push_str(t);
            }
            if let Some(Value::Array(enums)) = map.get("enum") {
                for item in enums {
                    if let Value::String(s) = item {
                        descs_out.push(' ');
                        descs_out.push_str(s);
                    }
                }
            }
            if let Some(Value::Object(props)) = map.get("properties") {
                for (prop_name, prop_schema) in props {
                    names_out.push(' ');
                    names_out.push_str(prop_name);
                    walk_schema_text(prop_schema, names_out, descs_out);
                }
            }
            for key in ["$defs", "definitions"] {
                if let Some(Value::Object(defs)) = map.get(key) {
                    for (def_name, def_schema) in defs {
                        names_out.push(' ');
                        names_out.push_str(def_name);
                        walk_schema_text(def_schema, names_out, descs_out);
                    }
                }
            }
            for key in ["items", "additionalProperties"] {
                if let Some(sub) = map.get(key) {
                    walk_schema_text(sub, names_out, descs_out);
                }
            }
            for key in ["oneOf", "anyOf", "allOf", "prefixItems"] {
                if let Some(Value::Array(arr)) = map.get(key) {
                    for sub in arr {
                        walk_schema_text(sub, names_out, descs_out);
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                walk_schema_text(item, names_out, descs_out);
            }
        }
        _ => {}
    }
}
