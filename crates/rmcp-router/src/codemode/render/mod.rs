//! Agent-facing text rendering for search and execution results.
//!
//! [`AskamaRenderer`] is the default and uses compile-time checked Askama templates.
//! [`PlainTextRenderer`] is also available as a lightweight alternative. Install a
//! custom [`OutputRenderer`] with [`CodeModeBuilder::renderer`](crate::codemode::CodeModeBuilder::renderer)
//! when the client needs a different text contract.
//!
//! Rendering is separate from retrieval and execution: search backends produce hits, executors
//! produce [`ExecuteOutput`], and renderers turn view models into text. The server attaches
//! optional MCP `structured_content` separately according to [`RenderConfig`]; custom renderers
//! do not need to attach it themselves.
//!
//! [`RenderConfig::max_result_bytes`] applies only to result JSON rendered by `render_execute`.
//! Exceeding it retains the head and tail of the serialized JSON with an omission notice between
//! them. It does not truncate structured content, console logs, detailed declarations, or concise
//! search output. Renderer errors are mapped by the server to an internal MCP error.
//!
//! ```rust
//! use rmcp_router::codemode::{ExecuteOutput, OutputRenderer, PlainTextRenderer, RenderConfig};
//!
//! let mut output = ExecuteOutput::success(serde_json::json!({ "answer": 42 }));
//! output.duration_ms = 1;
//! let text = PlainTextRenderer.render_execute(
//!     &output,
//!     "execute_code",
//!     &RenderConfig::default(),
//! )?;
//! assert!(text.contains("\"answer\":42"));
//! # Ok::<(), rmcp_router::codemode::CodeModeError>(())
//! ```

pub mod askama;

use crate::codemode::config::RenderConfig;
use crate::codemode::error::CodeModeError;
use crate::codemode::runtime::omission::{OutputOmission, format_logs_omission, split_head_tail};
use crate::codemode::runtime::{ConsoleEntry, ExecuteOutput, LogsOmission};

pub use self::askama::AskamaRenderer;

/// Summary row for a single tool in a `concise` search response.
#[derive(Debug, Clone)]
pub struct ConciseToolView {
    /// Original MCP tool name.
    pub mcp_name: String,
    /// Sanitized JS/TS path including root namespace (e.g. `"tools.github.pr.create"`).
    pub js_path: String,
    /// Single-line description fallback (`"(no description)"` when absent).
    pub description: String,
    /// Short annotation badges (e.g. `["read-only", "idempotent"]`).
    pub annotation_badges: Vec<String>,
}

/// View model passed to [`OutputRenderer::render_search_concise`].
#[derive(Debug, Clone)]
pub struct SearchConciseView {
    /// Normalized group prefix if a group filter was applied.
    pub group: Option<String>,
    /// Matched tool summaries truncated to `limit`.
    pub matched: Vec<ConciseToolView>,
    /// Total matched tool count prior to truncation.
    pub total_matched: usize,
    /// Requested exact tool names that were not found.
    pub not_found: Vec<String>,
    /// Available top-level groups for hint display when no results match.
    pub available_groups: Vec<String>,
    /// Configured `search_tools` meta-tool name.
    pub search_tool_name: String,
    /// Configured `execute_code` meta-tool name.
    pub execute_tool_name: String,
}

/// View model passed to [`OutputRenderer::render_search_detailed`].
#[derive(Debug, Clone)]
pub struct SearchDetailedView {
    /// Number of matched tools included in `dts`.
    pub matched_count: usize,
    /// Total matched tool count prior to truncation.
    pub total_matched: usize,
    /// Generated deduplicated TypeScript `.d.ts` declarations.
    pub dts: String,
    /// Requested exact tool names that were not found.
    pub not_found: Vec<String>,
    /// Available top-level groups for hint display when no results match.
    pub available_groups: Vec<String>,
    /// Configured `execute_code` meta-tool name.
    pub execute_tool_name: String,
}

/// A subgroup row in a hierarchical browse response.
#[derive(Debug, Clone)]
pub struct BrowseSubgroupView {
    /// Dotted subgroup path without the JavaScript root namespace.
    pub path: String,
    /// Number of visible descendant tools, excluding a leaf at the subgroup path itself.
    pub count: usize,
    /// Concise one-line summary looked up after Radix collapse.
    pub summary: Option<String>,
    /// Up to five sorted child segment names.
    pub children_preview: Vec<String>,
    /// Number of additional child segment names omitted from the preview.
    pub remaining_children: usize,
}

/// A direct tool row in a hierarchical browse response.
#[derive(Debug, Clone)]
pub struct BrowseToolView {
    /// Dotted tool path without the JavaScript root namespace.
    pub name: String,
    /// First description sentence, truncated on a UTF-8 character boundary.
    pub description: String,
}

/// View model passed to [`OutputRenderer::render_browse`].
#[derive(Debug, Clone)]
pub struct BrowseToolsView {
    /// Collapsed group prefix, or `None` at the root.
    pub prefix: Option<String>,
    /// Full detailed description of the entered group, shown only when drilling into `prefix`.
    pub description: Option<String>,
    /// Total visible tools matched before entry truncation.
    pub total_tools: usize,
    /// Sorted subgroup entries after truncation.
    pub subgroups: Vec<BrowseSubgroupView>,
    /// Sorted direct tool entries after subgroup truncation.
    pub tools: Vec<BrowseToolView>,
    /// Total subgroup and direct-tool entries before truncation.
    pub total_entries: usize,
    /// Total entries displayed across both sections.
    pub displayed_entries: usize,
    /// Configured `search_tools` meta-tool name.
    pub search_tool_name: String,
}

/// Pluggable conversion of search and execution outcomes into agent-facing text.
///
/// Implementations must be `Send + Sync` and should produce deterministic, self-correcting text.
/// Return [`CodeModeError::Render`] when formatting fails; the server converts that into an MCP
/// internal error. Do not mutate search/execution data or attach MCP structured content here.
pub trait OutputRenderer: Send + Sync {
    /// Renders concise search summaries, including misses and available-group hints.
    fn render_search_concise(&self, view: &SearchConciseView) -> Result<String, CodeModeError>;

    /// Renders generated TypeScript declarations for detailed search results.
    fn render_search_detailed(&self, view: &SearchDetailedView) -> Result<String, CodeModeError>;

    /// Renders one hierarchical browse level.
    ///
    /// The default implementation preserves compatibility with existing custom renderers.
    fn render_browse(&self, view: &BrowseToolsView) -> Result<String, CodeModeError> {
        render_browse_plain(view)
    }

    /// Renders execution success or failure, captured logs, and result JSON.
    ///
    /// Honor [`RenderConfig::pretty_json_result`] and [`RenderConfig::max_result_bytes`] to stay
    /// consistent with the built-in renderers.
    fn render_execute(
        &self,
        output: &ExecuteOutput,
        execute_tool_name: &str,
        config: &RenderConfig,
    ) -> Result<String, CodeModeError>;
}

impl<T: OutputRenderer + ?Sized> OutputRenderer for std::sync::Arc<T> {
    fn render_search_concise(&self, view: &SearchConciseView) -> Result<String, CodeModeError> {
        (**self).render_search_concise(view)
    }

    fn render_search_detailed(&self, view: &SearchDetailedView) -> Result<String, CodeModeError> {
        (**self).render_search_detailed(view)
    }

    fn render_browse(&self, view: &BrowseToolsView) -> Result<String, CodeModeError> {
        (**self).render_browse(view)
    }

    fn render_execute(
        &self,
        output: &ExecuteOutput,
        execute_tool_name: &str,
        config: &RenderConfig,
    ) -> Result<String, CodeModeError> {
        (**self).render_execute(output, execute_tool_name, config)
    }
}

/// Formats `result` as JSON and enforces [`RenderConfig::max_result_bytes`] by retaining head and
/// tail slices on valid UTF-8 boundaries.
pub(crate) fn format_result_json(result: &serde_json::Value, config: &RenderConfig) -> String {
    let json = if config.pretty_json_result {
        serde_json::to_string_pretty(result).unwrap_or_else(|_| "null".to_string())
    } else {
        serde_json::to_string(result).unwrap_or_else(|_| "null".to_string())
    };

    let limit = config.max_result_bytes;
    if limit == 0 || json.len() <= limit {
        return json;
    }

    let (head, tail, omission) = split_head_tail(&json, limit);
    format_result_omission(head, tail, json.len(), omission)
}

fn format_result_omission(
    head: &str,
    tail: &str,
    total_bytes: usize,
    omission: OutputOmission,
) -> String {
    let notice = format!(
        "... [output truncated: omitted {} of {} bytes (head {} + tail {}); narrow your script's return value] ...",
        omission.omitted_bytes,
        total_bytes,
        head.len(),
        tail.len()
    );
    join_head_tail(head, tail, &notice)
}

fn join_head_tail(head: &str, tail: &str, notice: &str) -> String {
    let mut out = String::with_capacity(head.len() + tail.len() + notice.len() + 2);
    if !head.is_empty() {
        out.push_str(head);
        out.push('\n');
    }
    out.push_str(notice);
    if !tail.is_empty() {
        out.push('\n');
        out.push_str(tail);
    }
    out
}

pub(crate) fn split_logs(
    output: &ExecuteOutput,
) -> (&[ConsoleEntry], &[ConsoleEntry], Option<LogsOmission>) {
    match output.logs_omission {
        Some(omission) => {
            let split = omission.head_entries.min(output.logs.len());
            let (head, tail) = output.logs.split_at(split);
            (head, tail, Some(omission))
        }
        None => (&output.logs, &[], None),
    }
}

fn render_browse_plain(view: &BrowseToolsView) -> Result<String, CodeModeError> {
    let mut out = match &view.prefix {
        Some(prefix) => format!("## Group: `{prefix}` ({} tools)\n", view.total_tools),
        None => format!("## Tool Groups ({} tools)\n", view.total_tools),
    };

    if let Some(description) = &view.description {
        out.push_str(&format!("\n{description}\n"));
    }

    if view.total_tools == 0 {
        if let Some(prefix) = &view.prefix {
            out.push_str(&format!("\nNo visible tools exist under `{prefix}`."));
        } else {
            out.push_str("\nNo visible tools are available.");
        }
        out.push_str(&format!(
            " Call `{}` without `query` or `group` to view top-level groups.",
            view.search_tool_name
        ));
        return Ok(out);
    }

    if !view.subgroups.is_empty() {
        out.push_str("\n### Subgroups\n");
        for group in &view.subgroups {
            out.push_str(&format!("- `{}` ({})", group.path, group.count));
            if let Some(summary) = &group.summary {
                out.push_str(&format!(" — {summary}"));
            }
            if !group.children_preview.is_empty() || group.remaining_children > 0 {
                out.push_str(if group.summary.is_some() { " (" } else { ": " });
                for (index, child) in group.children_preview.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&format!("`{child}`"));
                }
                if group.remaining_children > 0 {
                    if !group.children_preview.is_empty() {
                        out.push_str(", ");
                    }
                    out.push_str(&format!("+{}", group.remaining_children));
                }
                if group.summary.is_some() {
                    out.push(')');
                }
            }
            out.push('\n');
        }
    }

    if !view.tools.is_empty() {
        out.push_str("\n### Tools\n");
        for tool in &view.tools {
            out.push_str(&format!("- `{}` — {}\n", tool.name, tool.description));
        }
    }

    out.push('\n');
    if view.displayed_entries < view.total_entries {
        match &view.prefix {
            Some(prefix) => out.push_str(&format!(
                "Showing {} of {} entries under \"{prefix}\". Pass query to search or narrow group.",
                view.displayed_entries, view.total_entries
            )),
            None => out.push_str(&format!(
                "Showing {} of {} entries at the root. Pass query to search or narrow group.",
                view.displayed_entries, view.total_entries
            )),
        }
    } else {
        out.push_str(&format!(
            "Next step: call `{}` with `group: \"...\"` to drill down, or provide `query` to search.",
            view.search_tool_name
        ));
    }
    Ok(out)
}

/// Lightweight plain-text renderer available in every feature combination.
///
/// It can be selected explicitly via [`CodeModeBuilder::renderer`](crate::codemode::CodeModeBuilder::renderer). Detailed search results are wrapped in a TypeScript code fence; execution results and
/// errors include captured logs.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlainTextRenderer;

impl OutputRenderer for PlainTextRenderer {
    fn render_search_concise(&self, view: &SearchConciseView) -> Result<String, CodeModeError> {
        if view.matched.is_empty() {
            let mut out = match &view.group {
                Some(group) => {
                    format!("Tools in group `{group}` (0 of {} shown):\n\n", view.total_matched)
                }
                None => format!("Matched 0 of {} tool(s):\n\n", view.total_matched),
            };
            out.push_str("No matching tools found.");
            if !view.available_groups.is_empty() {
                out.push_str(&format!(" Available groups: {}.", view.available_groups.join(", ")));
            }
            if !view.not_found.is_empty() {
                out.push_str(&format!("\nNot found: {}", view.not_found.join(", ")));
            }
            return Ok(out);
        }

        let mut out =
            format!("Matched {} of {} tool(s):\n", view.matched.len(), view.total_matched);
        for t in &view.matched {
            out.push_str(&format!("- `{}`: {}\n", t.js_path, t.description));
        }
        if !view.not_found.is_empty() {
            out.push_str(&format!("Not found: {}\n", view.not_found.join(", ")));
        }
        Ok(out)
    }

    fn render_search_detailed(&self, view: &SearchDetailedView) -> Result<String, CodeModeError> {
        if view.matched_count == 0 {
            let mut out = String::from("No matching tools found.");
            if !view.available_groups.is_empty() {
                out.push_str(&format!(" Available groups: {}.", view.available_groups.join(", ")));
            }
            if !view.not_found.is_empty() {
                out.push_str(&format!(" Not found: {}.", view.not_found.join(", ")));
            }
            return Ok(out);
        }
        Ok(format!("```ts\n{}\n```", view.dts))
    }

    fn render_execute(
        &self,
        output: &ExecuteOutput,
        _execute_tool_name: &str,
        config: &RenderConfig,
    ) -> Result<String, CodeModeError> {
        let mut out = String::new();
        if output.ok {
            let json = format_result_json(&output.result, config);
            out.push_str(&format!("Result:\n```json\n{json}\n```\n"));
        } else if let Some(err) = &output.error {
            out.push_str(&format!("Error ({}): {}\n", err.kind, err.message));
        }
        let (logs_head, logs_tail, omission) = split_logs(output);
        let logs_truncated = output.logs_truncated || omission.is_some();
        if !output.logs.is_empty() || logs_truncated {
            out.push_str("\nLogs");
            if logs_truncated {
                out.push_str(" (truncated)");
            }
            out.push_str(":\n");
            for entry in logs_head {
                out.push_str(&format!("[{}] {}\n", entry.level, entry.message));
            }
            if let Some(omission) = omission {
                out.push_str(&format_logs_omission(&omission));
                out.push('\n');
            }
            for entry in logs_tail {
                out.push_str(&format!("[{}] {}\n", entry.level, entry.message));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codemode::render::AskamaRenderer;
    use crate::codemode::runtime::{ConsoleEntry, ConsoleLevel};
    use serde_json::json;

    fn render_both(output: &ExecuteOutput, config: &RenderConfig) -> (String, String) {
        let askama =
            AskamaRenderer.render_execute(output, "execute_code", config).expect("askama render");
        let plain =
            PlainTextRenderer.render_execute(output, "execute_code", config).expect("plain render");
        (askama, plain)
    }

    #[test]
    fn result_json_retains_head_and_tail_with_exact_omission() {
        let result = json!(format!("START-{}-END", "x".repeat(200)));
        let json = serde_json::to_string(&result).unwrap();
        let config = RenderConfig::builder().max_result_bytes(40).build();
        let rendered = format_result_json(&result, &config);
        let omitted = json.len() - 40;
        assert!(rendered.starts_with(&json[..20]));
        assert!(rendered.ends_with(&json[json.len() - 20..]));
        assert!(rendered.contains("START-"));
        assert!(rendered.ends_with("END\""));
        assert!(
            rendered.contains(&format!(
                "omitted {omitted} of {} bytes (head 20 + tail 20)",
                json.len()
            ))
        );
    }

    #[test]
    fn result_json_within_limit_or_zero_limit_is_unchanged() {
        let result = json!({ "answer": 42 });
        let json = serde_json::to_string(&result).unwrap();
        let within = RenderConfig::builder().max_result_bytes(json.len()).build();
        assert_eq!(format_result_json(&result, &within), json);
        let unlimited = RenderConfig::builder().max_result_bytes(0).build();
        assert_eq!(format_result_json(&result, &unlimited), json);
    }

    #[test]
    fn result_json_truncation_never_splits_utf8() {
        let result = json!(format!("头-{}-尾", "中😀é".repeat(30)));
        let json = serde_json::to_string(&result).unwrap();
        for budget in 1..80 {
            let config = RenderConfig::builder().max_result_bytes(budget).build();
            let rendered = format_result_json(&result, &config);
            assert!(!rendered.contains('\u{FFFD}'));
            assert!(rendered.contains("output truncated"));
            assert!(rendered.contains("... [output truncated: omitted "));
            let (head, tail, omission) = split_head_tail(&json, budget);
            assert!(head.len() + tail.len() <= budget);
            assert_eq!(head.len() + tail.len() + omission.omitted_bytes, json.len());
            assert!(rendered.starts_with(head));
            assert!(rendered.ends_with(tail));
        }
    }

    #[test]
    fn renderers_place_log_omission_notice_between_head_and_tail() {
        let mut output = ExecuteOutput::success(json!(1));
        output.logs = vec![
            ConsoleEntry { level: ConsoleLevel::Info, message: "first".into() },
            ConsoleEntry { level: ConsoleLevel::Error, message: "last".into() },
        ];
        output.logs_truncated = true;
        output.logs_omission =
            Some(LogsOmission { omitted_entries: 3, omitted_bytes: 50, head_entries: 1 });

        let (askama, plain) = render_both(&output, &RenderConfig::default());
        for (name, rendered) in [("askama", askama), ("plain", plain)] {
            let head = rendered.find("[info] first").expect("head entry");
            let notice = rendered
                .find("... [console output truncated: 3 entries, 50 bytes omitted] ...")
                .expect("notice");
            let tail = rendered.find("[error] last").expect("tail entry");
            assert!(head < notice && notice < tail, "{name} ordering:\n{rendered}");
            assert!(rendered.contains("(truncated)"), "{name} header:\n{rendered}");
        }
    }

    #[test]
    fn renderers_show_log_notice_with_zero_retained_entries() {
        let mut output = ExecuteOutput::success(json!(1));
        output.logs_truncated = true;
        output.logs_omission =
            Some(LogsOmission { omitted_entries: 2, omitted_bytes: 10, head_entries: 0 });

        let (askama, plain) = render_both(&output, &RenderConfig::default());
        for rendered in [askama, plain] {
            assert!(
                rendered.contains("Console Logs (truncated)")
                    || rendered.contains("Logs (truncated):")
            );
            assert!(rendered.contains("2 entries, 10 bytes omitted"), "{rendered}");
        }
    }

    #[test]
    fn structured_output_serializes_logs_omission_only_when_present() {
        let output = ExecuteOutput::success(json!(1));
        let value = serde_json::to_value(&output).unwrap();
        assert!(value.get("logs_omission").is_none());

        let mut output = output;
        output.logs_omission =
            Some(LogsOmission { omitted_entries: 1, omitted_bytes: 5, head_entries: 0 });
        let value = serde_json::to_value(&output).unwrap();
        assert_eq!(
            value["logs_omission"],
            json!({ "omitted_entries": 1, "omitted_bytes": 5, "head_entries": 0 })
        );
    }
}
