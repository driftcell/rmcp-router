use std::fmt;

use rmcp::model::{Tool, ToolAnnotations};

use crate::{Exposure, Separator};

const MAX_DERIVED_SUMMARY_CHARS: usize = 100;

/// Read-only snapshot of an [`crate::McpRouter`]'s hierarchical groups and flattened routes.
///
/// Produced by [`crate::McpRouter::manifest`] or [`crate::McpServer::manifest`], and implements
/// [`fmt::Display`] for human-readable startup summaries and snapshot testing.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use rmcp::model::{JsonObject, Tool};
/// use rmcp_router::McpRouter;
///
/// let tool = Tool::new("list", "List open pull requests", Arc::new(JsonObject::new()));
/// let pr = McpRouter::<()>::new()
///     .summary("Pull request tools")
///     .route("list", (tool, || async { "[]".to_string() }));
/// let manifest = McpRouter::new().nest("github.pr", pr).manifest();
///
/// assert_eq!(manifest.groups.len(), 1);
/// assert_eq!(manifest.groups[0].path, "github.pr");
/// assert_eq!(manifest.routes[0].path, "github.pr.list");
/// assert!(manifest.to_string().contains("github.pr.list"));
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RouterManifest {
    /// Separator configured for formatting `path` fields.
    pub separator: Separator,
    /// Described, summarized, annotated, or exposure-configured groups in deterministic lexicographical order.
    pub groups: Vec<GroupInfo>,
    /// Registered tool routes in deterministic lexicographical order.
    pub routes: Vec<RouteInfo>,
}

/// Metadata for a single namespace group in a [`RouterManifest`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GroupInfo {
    /// Group path formatted with [`RouterManifest::separator`] (e.g. `"github.pr"`).
    pub path: String,
    /// Raw path segments (e.g. `["github", "pr"]`).
    pub segments: Vec<String>,
    /// Optional concise one-line summary attached via [`crate::McpRouter::summary`].
    pub summary: Option<String>,
    /// Optional detailed description attached via [`crate::McpRouter::description`].
    pub description: Option<String>,
    /// Default [`ToolAnnotations`] configured on this group, if any.
    pub default_annotations: Option<ToolAnnotations>,
    /// Default [`Exposure`] configured on this group, if any.
    pub default_exposure: Option<Exposure>,
    /// Number of registered tools under this group subtree.
    pub tool_count: usize,
}

impl GroupInfo {
    /// Returns the concise one-line summary for top-level `instructions` and parent browse rows.
    ///
    /// Uses [`Self::summary`] when set; otherwise derives a single-line summary from the
    /// first sentence or line of [`Self::description`] (capped at 100 characters).
    #[must_use]
    pub fn effective_summary(&self) -> Option<String> {
        effective_summary_from(self.summary.as_deref(), self.description.as_deref())
    }
}

/// Derives a concise one-line summary from an optional explicit `summary` and fallback `description`.
pub(crate) fn effective_summary_from(
    summary: Option<&str>,
    description: Option<&str>,
) -> Option<String> {
    if let Some(text) = summary.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(text.split_whitespace().collect::<Vec<_>>().join(" "));
    }
    description.and_then(summarize_description)
}

/// Finds the end byte offset of the first sentence in `normalized`, ignoring ASCII `.`/`!`/`?`
/// inside dotted identifiers, version numbers, or inline code spans (such as `` `github.prs` ``).
pub(crate) fn find_sentence_end(normalized: &str) -> usize {
    let mut in_backtick = false;
    let mut remaining_backticks = normalized.bytes().filter(|byte| *byte == b'`').count();
    let mut iter = normalized.char_indices().peekable();
    while let Some((index, ch)) = iter.next() {
        if ch == '`' {
            remaining_backticks -= 1;
            if in_backtick {
                in_backtick = false;
            } else if remaining_backticks > 0 {
                in_backtick = true;
            }
            continue;
        }
        if matches!(ch, '。' | '！' | '？') {
            return index + ch.len_utf8();
        }
        if !in_backtick && matches!(ch, '.' | '!' | '?') {
            if ch == '.' && is_abbreviation_dot(&normalized[..index]) {
                continue;
            }
            match iter.peek() {
                None => return index + ch.len_utf8(),
                Some((_, next)) if next.is_whitespace() => return index + ch.len_utf8(),
                Some((_, next)) if matches!(next, ')' | ']' | '"' | '\'') => {
                    let after_punct = index + ch.len_utf8() + next.len_utf8();
                    let rest = &normalized[after_punct..];
                    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                        return after_punct;
                    }
                }
                _ => {}
            }
        }
    }
    normalized.len()
}

/// Extracts the first non-empty line/sentence from a multi-line description, capped on a UTF-8 boundary.
pub(crate) fn summarize_description(raw: &str) -> Option<String> {
    let first_line = raw.lines().map(str::trim).find(|line| !line.is_empty())?;
    let normalized = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return None;
    }
    let sentence_end = find_sentence_end(&normalized);
    let sentence = &normalized[..sentence_end];
    if sentence.chars().count() <= MAX_DERIVED_SUMMARY_CHARS {
        Some(sentence.to_string())
    } else {
        let mut truncated: String = sentence.chars().take(MAX_DERIVED_SUMMARY_CHARS - 1).collect();
        truncated.push('…');
        Some(truncated)
    }
}

/// Metadata for a single flattened tool route in a [`RouterManifest`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RouteInfo {
    /// Full tool name formatted with [`RouterManifest::separator`] (e.g. `"github.pr.create"`).
    pub path: String,
    /// Raw path segments (e.g. `["github", "pr", "create"]`).
    pub segments: Vec<String>,
    /// Complete MCP [`Tool`] definition (with `name` set to `path`, inherited annotations applied, and clean `_meta`).
    pub tool: Tool,
    /// Resolved per-route [`Exposure`] (leaf override > child group > parent group), or `None` to use global default.
    pub exposure: Option<Exposure>,
    /// Search-only keywords and aliases attached via `#[tool_fn(search_keywords = [...])]`.
    pub search_keywords: Vec<String>,
}

impl RouteInfo {
    /// Returns this route's explicit/inherited exposure, falling back to `default`.
    #[must_use]
    pub const fn resolved_exposure(&self, default: Exposure) -> Exposure {
        match self.exposure {
            Some(exp) => exp,
            None => default,
        }
    }
}

impl fmt::Display for RouterManifest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "McpRouter ({} groups, {} tools):", self.groups.len(), self.routes.len())?;
        if !self.groups.is_empty() {
            writeln!(f, "  Groups:")?;
            for g in &self.groups {
                match g.effective_summary() {
                    Some(summary) => {
                        writeln!(f, "    - {} ({}): {}", g.path, g.tool_count, summary)?;
                    }
                    None => writeln!(f, "    - {} ({})", g.path, g.tool_count)?,
                }
            }
        }
        if !self.routes.is_empty() {
            writeln!(f, "  Tools:")?;
            for r in &self.routes {
                match &r.tool.description {
                    Some(desc) => {
                        let first_line = desc.lines().next().unwrap_or("");
                        writeln!(f, "    - {}: {}", r.path, first_line)?;
                    }
                    None => writeln!(f, "    - {}", r.path)?,
                }
            }
        }
        Ok(())
    }
}

fn is_abbreviation_dot(before_dot: &str) -> bool {
    let bytes = before_dot.as_bytes();
    // Dotted abbreviations like `e.g.`, `i.e.`, `u.s.` (ends with `.<single ascii letter>`).
    if bytes.len() >= 2
        && bytes[bytes.len() - 1].is_ascii_alphabetic()
        && bytes[bytes.len() - 2] == b'.'
    {
        return true;
    }
    for abbr in ["etc", "vs", "eg", "ie", "mr", "mrs", "ms", "dr", "prof", "sr", "jr"] {
        if let Some(start) = before_dot.len().checked_sub(abbr.len())
            && let Some(suffix) = before_dot.get(start..)
            && suffix.eq_ignore_ascii_case(abbr)
            && before_dot[..start].chars().next_back().is_none_or(|c| !c.is_ascii_alphanumeric())
        {
            return true;
        }
    }
    false
}
