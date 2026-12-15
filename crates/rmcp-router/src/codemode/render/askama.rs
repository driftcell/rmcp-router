//! Askama-backed agent-facing output templates.
//!
//! The templates are embedded and type-checked at compile time. They add execution timing,
//! tool-call counts, error stacks, log truncation, and follow-up hints to the base information
//! supplied by the renderer view models. Output is unescaped plain text for MCP agents, not HTML.

use askama::Template;

use crate::codemode::config::RenderConfig;
use crate::codemode::error::CodeModeError;
use crate::codemode::render::{
    BrowseSubgroupView, BrowseToolView, BrowseToolsView, ConciseToolView, OutputRenderer,
    SearchConciseView, SearchDetailedView, format_result_json, split_logs,
};
use crate::codemode::runtime::ConsoleEntry;
use crate::codemode::runtime::ExecuteOutput;
use crate::codemode::runtime::omission::format_logs_omission;

#[derive(Template)]
#[template(path = "search_concise.txt", escape = "none")]
struct SearchConciseTemplate<'a> {
    group: Option<&'a str>,
    matched: &'a [ConciseToolView],
    total_matched: usize,
    not_found: &'a [String],
    available_groups: &'a [String],
    search_tool_name: &'a str,
    execute_tool_name: &'a str,
}

#[derive(Template)]
#[template(path = "search_detailed.txt", escape = "none")]
struct SearchDetailedTemplate<'a> {
    matched_count: usize,
    total_matched: usize,
    dts: &'a str,
    not_found: &'a [String],
    available_groups: &'a [String],
    execute_tool_name: &'a str,
}

#[derive(Template)]
#[template(path = "browse_tools.md", escape = "none")]
struct BrowseToolsTemplate<'a> {
    prefix: Option<&'a str>,
    description: Option<&'a str>,
    total_tools: usize,
    subgroups: &'a [BrowseSubgroupView],
    tools: &'a [BrowseToolView],
    total_entries: usize,
    displayed_entries: usize,
    search_tool_name: &'a str,
}

#[derive(Template)]
#[template(path = "execute_result.txt", escape = "none")]
struct ExecuteResultTemplate<'a> {
    ok: bool,
    duration_ms: u64,
    tool_calls: usize,
    result_json: String,
    result_is_null: bool,
    error_kind: String,
    error_message: &'a str,
    error_stack: Option<&'a str>,
    logs_head: &'a [ConsoleEntry],
    logs_tail: &'a [ConsoleEntry],
    logs_omission_notice: Option<&'a str>,
    show_logs: bool,
    logs_truncated: bool,
    execute_tool_name: &'a str,
}

/// Default [`OutputRenderer`] backed by compile-time Askama templates.
///
/// Selected automatically by
/// [`CodeModeBuilder::build`](crate::codemode::CodeModeBuilder::build). Template failures are returned as
/// [`CodeModeError::Render`]. This stateless value can be cloned and shared freely.
#[derive(Debug, Default, Clone, Copy)]
pub struct AskamaRenderer;

impl OutputRenderer for AskamaRenderer {
    fn render_search_concise(&self, view: &SearchConciseView) -> Result<String, CodeModeError> {
        let tpl = SearchConciseTemplate {
            group: view.group.as_deref(),
            matched: &view.matched,
            total_matched: view.total_matched,
            not_found: &view.not_found,
            available_groups: &view.available_groups,
            search_tool_name: &view.search_tool_name,
            execute_tool_name: &view.execute_tool_name,
        };
        tpl.render().map_err(|e| CodeModeError::Render(e.to_string()))
    }

    fn render_search_detailed(&self, view: &SearchDetailedView) -> Result<String, CodeModeError> {
        let tpl = SearchDetailedTemplate {
            matched_count: view.matched_count,
            total_matched: view.total_matched,
            dts: &view.dts,
            not_found: &view.not_found,
            available_groups: &view.available_groups,
            execute_tool_name: &view.execute_tool_name,
        };
        tpl.render().map_err(|e| CodeModeError::Render(e.to_string()))
    }

    fn render_browse(&self, view: &BrowseToolsView) -> Result<String, CodeModeError> {
        let tpl = BrowseToolsTemplate {
            prefix: view.prefix.as_deref(),
            description: view.description.as_deref(),
            total_tools: view.total_tools,
            subgroups: &view.subgroups,
            tools: &view.tools,
            total_entries: view.total_entries,
            displayed_entries: view.displayed_entries,
            search_tool_name: &view.search_tool_name,
        };
        tpl.render().map_err(|e| CodeModeError::Render(e.to_string()))
    }

    fn render_execute(
        &self,
        output: &ExecuteOutput,
        execute_tool_name: &str,
        config: &RenderConfig,
    ) -> Result<String, CodeModeError> {
        let result_json = format_result_json(&output.result, config);

        let (error_kind, error_message, error_stack) = match &output.error {
            Some(err) => (err.kind.to_string(), err.message.as_str(), err.stack.as_deref()),
            None => (String::new(), "", None),
        };

        let (logs_head, logs_tail, logs_omission) = split_logs(output);
        let logs_omission_notice = logs_omission.map(|omission| format_logs_omission(&omission));
        let logs_truncated = output.logs_truncated || logs_omission.is_some();
        let show_logs = !output.logs.is_empty() || logs_truncated;

        let tpl = ExecuteResultTemplate {
            ok: output.ok,
            duration_ms: output.duration_ms,
            tool_calls: output.tool_calls,
            result_json,
            result_is_null: output.result.is_null(),
            error_kind,
            error_message,
            error_stack,
            logs_head,
            logs_tail,
            logs_omission_notice: logs_omission_notice.as_deref(),
            show_logs,
            logs_truncated,
            execute_tool_name,
        };
        tpl.render().map_err(|e| CodeModeError::Render(e.to_string()))
    }
}
