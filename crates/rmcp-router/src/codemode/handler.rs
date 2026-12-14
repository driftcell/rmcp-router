//! The [`CodeMode`] server wrapper and its fluent [`CodeModeBuilder`].
//!
//! [`CodeMode`] wraps a compiled [`McpServer`] and implements [`rmcp::ServerHandler`]
//! with progressive tool discovery (`search_tools`) and sandboxed JavaScript execution
//! (`execute_code`).
//!
//! Its [`Catalog`] is compiled from [`McpServer::manifest`] at build time,
//! eliminating lazy `list_tools` fetches, runtime cache locks, and separate exposure/namespace
//! rule tables.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, OnceLock};

use rmcp::handler::server::{
    ServerHandler,
    common::schema_for_empty_input,
    router::tool::ToolRoute,
    tool::{DynCallToolHandler, ToolCallContext},
};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, DiscoverResult,
    ErrorData as McpError, InitializeRequestParams, InitializeResult, ListToolsResult,
    PaginatedRequestParams, ProtocolVersion, ServerConfig, Tool,
};
use rmcp::service::{MaybeSend, MaybeSendFuture, RequestContext, RoleServer};
use serde_json::{Map, Value};

use crate::codemode::browse::{
    BrowseOutcome, browse, entry_is_browsable, root_most_group_descriptions,
};
use crate::codemode::catalog::{Catalog, CatalogEntry, ValidationReport};
use crate::codemode::config::{
    CodeModeConfig, CodeModeConfigBuilder, ExecutionConfig, Exposure, MetaToolsConfig,
    RenderConfig, SearchConfig, SearchFormat,
};
use crate::codemode::error::{CodeModeError, ExecutionErrorKind, ValidationError};
use crate::codemode::render::{
    AskamaRenderer, BrowseToolsView, ConciseToolView, OutputRenderer, SearchConciseView,
    SearchDetailedView,
};
#[cfg(not(feature = "quickjs"))]
use crate::codemode::runtime::UnavailableExecutor;
#[cfg(feature = "quickjs")]
use crate::codemode::runtime::quickjs::ConcurrencyLimitedQuickJs;
use crate::codemode::runtime::{CodeExecutor, ExecuteCodeParams, ToolInvokeError, ToolInvoker};
use crate::codemode::search::{
    AsyncToolSearcher, Embedder, HybridSearchConfig, Reranker, SearchHit, SearchOutcome,
    SearchQuery, SearchToolsParams, SyncToolSearcherAdapter, ToolSearcher,
};
use crate::{McpServer, RouterManifest};

/// Ready-to-serve Code Mode [`ServerHandler`] built from an [`McpServer`].
///
/// Cloning is O(1) via internal [`Arc`] handles, making it cheap for `StreamableHttpService`
/// session factories.
pub struct CodeMode<S = ()> {
    inner: Arc<McpServer<S>>,
    config: Arc<CodeModeConfig>,
    catalog: Arc<Catalog>,
    executor: Arc<dyn CodeExecutor>,
    renderer: Arc<dyn OutputRenderer>,
    exec_semaphore: Option<Arc<tokio::sync::Semaphore>>,
    cached_instructions_suffix: Arc<OnceLock<String>>,
    tool_call_layer: Option<Arc<DynCallToolHandler<S>>>,
}

impl<S> Clone for CodeMode<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            config: Arc::clone(&self.config),
            catalog: Arc::clone(&self.catalog),
            executor: Arc::clone(&self.executor),
            renderer: Arc::clone(&self.renderer),
            exec_semaphore: self.exec_semaphore.as_ref().map(Arc::clone),
            cached_instructions_suffix: Arc::clone(&self.cached_instructions_suffix),
            tool_call_layer: self.tool_call_layer.as_ref().map(Arc::clone),
        }
    }
}

#[cfg(feature = "tracing")]
fn trace_execute_output(output: &crate::codemode::runtime::ExecuteOutput) {
    if output.ok {
        tracing::info!(
            target: "rmcp_router::codemode",
            ok = true,
            tool_calls = output.tool_calls,
            duration_ms = output.duration_ms,
            logs_truncated = output.logs_truncated,
            "execute_code succeeded"
        );
    } else {
        let error_kind = output
            .error
            .as_ref()
            .map(|error| error.kind.to_string())
            .unwrap_or_else(|| "unknown".to_string());
        tracing::warn!(
            target: "rmcp_router::codemode",
            ok = false,
            tool_calls = output.tool_calls,
            duration_ms = output.duration_ms,
            logs_truncated = output.logs_truncated,
            error_kind = %error_kind,
            "execute_code failed"
        );
    }
}

impl<S> CodeMode<S> {
    /// Wraps `server` with [`CodeModeConfig::default`] and the default executor, validating
    /// the compiled catalog synchronously.
    ///
    /// # Panics
    /// Panics if catalog validation fails. Use [`CodeModeBuilder::try_build`] for fallible
    /// construction, or [`Catalog::from_manifest`] to inspect all validation errors directly.
    #[must_use]
    pub fn new(server: McpServer<S>) -> Self
    where
        S: MaybeSend + Sync + 'static,
    {
        Self::builder(server).build()
    }

    /// Starts a [`CodeModeBuilder`] for customizing search, hybrid retrieval, execution limits,
    /// policy guards, meta-tool names, or output rendering.
    #[must_use]
    pub fn builder(server: McpServer<S>) -> CodeModeBuilder<S> {
        CodeModeBuilder::new(server)
    }

    /// Returns a reference to the wrapped [`McpServer<S>`].
    #[must_use]
    pub fn inner(&self) -> &McpServer<S> {
        &self.inner
    }

    /// Returns the read-only [`RouterManifest`] that compiled this server's catalog.
    #[must_use]
    pub fn manifest(&self) -> &RouterManifest {
        self.inner.manifest()
    }

    /// Returns the immutable [`CodeModeConfig`] used by this server.
    #[must_use]
    pub fn config(&self) -> &CodeModeConfig {
        &self.config
    }

    /// Returns the compiled [`Catalog`].
    #[must_use]
    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    /// Validates the compiled catalog and returns a [`ValidationReport`] when valid.
    ///
    /// # Errors
    ///
    /// Returns [`CodeModeError::Validation`] containing every structural problem found while
    /// compiling [`RouterManifest`].
    pub fn validate(&self) -> Result<ValidationReport, CodeModeError> {
        if !self.catalog.validation_errors.is_empty() {
            return Err(CodeModeError::Validation(self.catalog.validation_errors.clone()));
        }
        Ok(self.catalog.report())
    }

    /// Renders TypeScript `.d.ts` declarations for every `code_mode = true` tool, sorted by MCP name.
    #[must_use]
    pub fn render_dts(&self) -> String {
        self.catalog.render_all_dts(&self.config)
    }

    async fn handle_search_tools(
        &self,
        arguments: Option<Map<String, Value>>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let params: SearchToolsParams = match arguments {
            Some(map) => serde_json::from_value(Value::Object(map)).map_err(|e| {
                McpError::invalid_params(format!("invalid search_tools parameters: {e}"), None)
            })?,
            None => SearchToolsParams::default(),
        };

        let exact_lookup = params.tools.as_ref().is_some_and(|tools| !tools.is_empty());
        let browse_mode =
            !exact_lookup && params.query.as_deref().is_none_or(|query| query.trim().is_empty());
        if browse_mode {
            let outcome = browse(
                self.catalog.entries.values(),
                params.group.as_deref(),
                params.limit,
                &self.catalog.group_summaries,
                &self.catalog.group_descriptions,
                &self.config,
            );
            return self.render_browse_outcome(outcome, params.limit);
        }

        let format = params.format.unwrap_or(self.config.search.default_format);
        let query = SearchQuery {
            query: params.query,
            group: params.group,
            tools: params.tools,
            limit: params.limit,
        };
        let outcome = tokio::select! {
            res = self.catalog.searcher.search(&query) => {
                res.map_err(|e| McpError::internal_error(e.to_string(), None))?
            }
            () = context.ct.cancelled() => {
                return Err(McpError::internal_error("search_tools cancelled", None));
            }
        };
        self.render_search_outcome(outcome, format)
    }

    fn render_browse_outcome<'a>(
        &self,
        outcome: BrowseOutcome<'a>,
        limit: Option<usize>,
    ) -> Result<CallToolResponse, McpError> {
        match outcome {
            BrowseOutcome::Inline { tools, prefix, group_description } => {
                let outcome = Self::browse_search_outcome(tools, None);
                let mut resp = self.render_search_outcome(outcome, SearchFormat::Detailed)?;
                if let Some(desc) = group_description
                    && let CallToolResponse::Complete(ref mut result) = resp
                {
                    let header = match prefix {
                        Some(ref p) => format!("## Group: `{p}`\n\n{desc}\n\n"),
                        None => format!("{desc}\n\n"),
                    };
                    if let Some(existing) = result
                        .content
                        .first()
                        .and_then(|block| block.as_text())
                        .map(|t| t.text.as_str())
                    {
                        let combined = format!("{header}{existing}");
                        result.content[0] = ContentBlock::text(combined);
                    } else {
                        result.content.insert(0, ContentBlock::text(header));
                    }
                    if let Some(Value::Object(ref mut obj)) = result.structured_content {
                        if let Some(p) = prefix {
                            obj.insert("group".to_string(), Value::String(p));
                        }
                        obj.insert("description".to_string(), Value::String(desc));
                    }
                }
                Ok(resp)
            }
            BrowseOutcome::Flat(tools) => {
                let max_entries =
                    self.config.browse_max_entries.max(self.config.search.max_limit).max(1);
                let limit =
                    Some(limit.unwrap_or(self.config.browse_max_entries).clamp(1, max_entries));
                let outcome = Self::browse_search_outcome(tools, limit);
                self.render_search_outcome(outcome, SearchFormat::Concise)
            }
            BrowseOutcome::Level(view) => {
                let rendered_text = self
                    .renderer
                    .render_browse(&view)
                    .map_err(|error| McpError::internal_error(error.to_string(), None))?;
                let mut result = CallToolResult::success(vec![ContentBlock::text(rendered_text)]);
                if self.config.render.include_structured_search_result {
                    result.structured_content = Some(browse_structured_content(&view));
                }
                #[cfg(feature = "tracing")]
                tracing::debug!(
                    target: "rmcp_router::codemode",
                    prefix = view.prefix.as_deref().unwrap_or(""),
                    subgroups = view.subgroups.len(),
                    tools = view.tools.len(),
                    total_tools = view.total_tools,
                    "browse_tools completed"
                );
                Ok(result.into())
            }
        }
    }

    fn browse_search_outcome(tools: Vec<&CatalogEntry>, limit: Option<usize>) -> SearchOutcome {
        let total_matched = tools.len();
        let mut hits: Vec<SearchHit> = tools
            .into_iter()
            .map(|entry| SearchHit {
                mcp_name: entry.tool.name.to_string(),
                js_path: entry.js_path.clone(),
                score: 1.0,
            })
            .collect();
        if let Some(limit) = limit {
            hits.truncate(limit);
        }
        SearchOutcome { hits, total_matched, not_found: Vec::new(), resolved_group: None }
    }

    fn render_search_outcome(
        &self,
        outcome: SearchOutcome,
        format: SearchFormat,
    ) -> Result<CallToolResponse, McpError> {
        let available_groups = self.catalog.available_groups.clone();
        let rendered_text = match format {
            SearchFormat::Concise => {
                let matched: Vec<ConciseToolView> = outcome
                    .hits
                    .iter()
                    .filter_map(|hit| {
                        let entry = self.catalog.entries.get(&hit.mcp_name)?;
                        let desc = entry
                            .tool
                            .description
                            .as_deref()
                            .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| "(no description)".to_string());
                        Some(ConciseToolView {
                            mcp_name: hit.mcp_name.clone(),
                            js_path: hit.js_path.clone(),
                            description: desc,
                            annotation_badges: entry.annotation_badges.clone(),
                        })
                    })
                    .collect();

                let view = SearchConciseView {
                    group: outcome.resolved_group.clone(),
                    matched,
                    total_matched: outcome.total_matched,
                    not_found: outcome.not_found.clone(),
                    available_groups,
                    search_tool_name: self.config.meta_tools.search_tool_name.clone(),
                    execute_tool_name: self.config.meta_tools.execute_tool_name.clone(),
                };
                self.renderer
                    .render_search_concise(&view)
                    .map_err(|error| McpError::internal_error(error.to_string(), None))?
            }
            SearchFormat::Detailed => {
                let hit_names: Vec<String> =
                    outcome.hits.iter().map(|hit| hit.mcp_name.clone()).collect();
                let dts = if hit_names.is_empty() {
                    String::new()
                } else {
                    self.catalog.render_dts_for(&hit_names, &self.config)
                };
                let view = SearchDetailedView {
                    matched_count: hit_names.len(),
                    total_matched: outcome.total_matched,
                    dts,
                    not_found: outcome.not_found.clone(),
                    available_groups,
                    execute_tool_name: self.config.meta_tools.execute_tool_name.clone(),
                };
                self.renderer
                    .render_search_detailed(&view)
                    .map_err(|error| McpError::internal_error(error.to_string(), None))?
            }
        };

        #[cfg(feature = "tracing")]
        tracing::debug!(
            target: "rmcp_router::codemode",
            matched = outcome.hits.len(),
            total_matched = outcome.total_matched,
            group = outcome.resolved_group.as_deref().unwrap_or(""),
            format = ?format,
            "search_tools completed"
        );
        let mut result = CallToolResult::success(vec![ContentBlock::text(rendered_text)]);
        if self.config.render.include_structured_search_result {
            result.structured_content = Some(serde_json::json!({
                "total_matched": outcome.total_matched,
                "hits": outcome.hits,
                "not_found": outcome.not_found,
                "group": outcome.resolved_group,
            }));
        }
        Ok(result.into())
    }

    async fn handle_execute_code(
        &self,
        arguments: Option<Map<String, Value>>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError>
    where
        S: MaybeSend + Sync + 'static,
    {
        let params: ExecuteCodeParams = match arguments {
            Some(map) => serde_json::from_value(Value::Object(map)).map_err(|e| {
                McpError::invalid_params(format!("invalid execute_code parameters: {e}"), None)
            })?,
            None => {
                return Err(McpError::invalid_params(
                    "execute_code requires a 'code' parameter",
                    None,
                ));
            }
        };

        let exec_ct = context.ct.child_token();
        // Cancel the child token even if this future is dropped before completion (e.g. client disconnect).
        let exec_cancel_guard = exec_ct.clone().drop_guard();

        let _permit = if let Some(sem) = &self.exec_semaphore {
            let acquired = tokio::select! {
                res = Arc::clone(sem).acquire_owned() => res.ok(),
                () = exec_ct.cancelled() => None,
            };
            match acquired {
                Some(permit) => Some(permit),
                None => {
                    let output = crate::codemode::runtime::ExecuteOutput {
                        ok: false,
                        result: Value::Null,
                        error: Some(crate::codemode::runtime::ExecuteError {
                            kind: ExecutionErrorKind::Cancelled,
                            message: "execution cancelled while waiting for concurrency slot"
                                .to_string(),
                            stack: None,
                        }),
                        logs: Vec::new(),
                        logs_truncated: false,
                        duration_ms: 0,
                        tool_calls: 0,
                    };
                    let rendered = self
                        .renderer
                        .render_execute(
                            &output,
                            &self.config.meta_tools.execute_tool_name,
                            &self.config.render,
                        )
                        .map_err(|e| McpError::internal_error(e.to_string(), None))?;
                    let mut result = CallToolResult::error(vec![ContentBlock::text(rendered)]);
                    if self.config.render.include_structured_execute_result
                        && let Ok(val) = serde_json::to_value(&output)
                    {
                        result.structured_content = Some(val);
                    }
                    #[cfg(feature = "tracing")]
                    trace_execute_output(&output);
                    return Ok(result.into());
                }
            }
        } else {
            None
        };

        let mut invoker_context = context;
        invoker_context.ct = exec_ct.clone();
        let invoker: Arc<dyn ToolInvoker> = Arc::new(ServerHandlerInvoker {
            inner: Arc::clone(&self.inner),
            context: invoker_context,
        });

        let output = self
            .executor
            .execute(
                &params.code,
                &self.catalog.code_mode_bindings,
                invoker,
                &self.config.execution,
                exec_ct.clone(),
            )
            .await;
        drop(exec_cancel_guard);

        let rendered = self
            .renderer
            .render_execute(&output, &self.config.meta_tools.execute_tool_name, &self.config.render)
            .map_err(|e| McpError::internal_error(e.to_string(), None))?;

        let mut result = if output.ok {
            CallToolResult::success(vec![ContentBlock::text(rendered)])
        } else {
            CallToolResult::error(vec![ContentBlock::text(rendered)])
        };

        if self.config.render.include_structured_execute_result
            && let Ok(val) = serde_json::to_value(&output)
        {
            result.structured_content = Some(val);
        }

        #[cfg(feature = "tracing")]
        trace_execute_output(&output);
        Ok(result.into())
    }

    fn code_mode_note(&self) -> String {
        format!(
            "Code Mode is enabled. Use `{search}` to discover tools (omit query to browse, pass group to drill down, or provide a keyword query; pass format: \"detailed\" for full TypeScript declarations) and `{exec}` to run JavaScript calling `await {ns}.<group>.<tool>(args)` with `return {{ ... }}`.",
            search = self.config.meta_tools.search_tool_name,
            exec = self.config.meta_tools.execute_tool_name,
            ns = self.config.namespace,
        )
    }

    fn group_overview_note(&self) -> String {
        let search = &self.config.meta_tools.search_tool_name;
        let roots = browsable_root_group_descriptions(&self.catalog, &self.config);
        let mut lines = Vec::new();

        if !roots.is_empty() {
            let omitted = roots.len().saturating_sub(12);
            lines.push(format!(
                "Tool groups available via `{search}` (omit `query` to browse, or pass `group` to drill down):"
            ));
            for (prefix, summary) in roots.into_iter().take(12) {
                lines.push(format!("- `{prefix}`: {summary}"));
            }
            if omitted > 0 {
                lines.push(format!("...and {omitted} more groups"));
            }
        } else {
            let mut groups = BTreeMap::new();
            for entry in self
                .catalog
                .entries
                .values()
                .filter(|entry| entry_is_browsable(entry, &self.config))
            {
                if let Some(group) = entry.path_segments.get(1)
                    && entry.path_segments.len() > 2
                {
                    *groups.entry(group.clone()).or_insert(0_usize) += 1;
                }
            }
            let omitted = groups.len().saturating_sub(12);
            if !groups.is_empty() {
                lines.push(format!(
                    "Tool groups available via `{search}` (omit `query` to browse, or pass `group` to drill down):"
                ));
                for (group, count) in groups.into_iter().take(12) {
                    lines.push(format!("- `{group}` ({count} tools)"));
                }
                if omitted > 0 {
                    lines.push(format!("...and {omitted} more groups"));
                }
            }
        }

        if lines.is_empty() {
            format!("Use `{search}` without `query` to browse visible tool groups.")
        } else {
            lines.join("\n")
        }
    }

    fn apply_code_mode_instructions(&self, instructions: Option<String>) -> Option<String> {
        if !self.config.meta_tools.append_server_instructions {
            return instructions;
        }
        let note = self.cached_instructions_suffix.get_or_init(|| {
            let base = self.code_mode_note();
            if self.config.inject_instructions && !self.inner.l0_instructions_injected {
                format!("{base}\n\n{}", self.group_overview_note())
            } else {
                base
            }
        });
        Some(match instructions {
            Some(existing) => format!("{existing}\n\n{note}"),
            None => note.clone(),
        })
    }

    fn apply_code_mode_info(&self, mut info: ServerConfig) -> ServerConfig {
        if info.capabilities.tools.is_none() {
            info.capabilities.tools = Some(Default::default());
        }
        info.instructions = self.apply_code_mode_instructions(info.instructions);
        info
    }

    fn apply_code_mode_discovery(&self, mut result: DiscoverResult) -> DiscoverResult {
        if result.capabilities.tools.is_none() {
            result.capabilities.tools = Some(Default::default());
        }
        result.instructions = self.apply_code_mode_instructions(result.instructions);
        result
    }
}

fn browsable_root_group_descriptions<'a>(
    catalog: &'a Catalog,
    config: &CodeModeConfig,
) -> Vec<(&'a str, &'a str)> {
    let browsable_groups: Vec<&[String]> = catalog
        .entries
        .values()
        .filter(|entry| entry_is_browsable(entry, config))
        .map(|entry| entry.group_segments.as_slice())
        .collect();
    root_most_group_descriptions(&catalog.group_summaries)
        .into_iter()
        .filter(|(prefix, _)| {
            let prefix_segs: Vec<&str> = prefix.split('.').filter(|s| !s.is_empty()).collect();
            browsable_groups.iter().any(|group_segs| {
                group_segs.len() >= prefix_segs.len()
                    && group_segs.iter().zip(prefix_segs.iter()).all(|(a, b)| a.as_str() == *b)
            })
        })
        .collect()
}

fn plain_group_overview_note(catalog: &Catalog, config: &CodeModeConfig) -> Option<String> {
    let roots = browsable_root_group_descriptions(catalog, config);
    if roots.is_empty() {
        return None;
    }
    let total = roots.len();
    let mut lines = vec!["Available tool groups:".to_string()];
    lines.extend(
        roots.into_iter().take(12).map(|(prefix, summary)| format!("- `{prefix}`: {summary}")),
    );
    if total > 12 {
        lines.push(format!("- ...and {} more groups", total - 12));
    }
    Some(lines.join("\n"))
}

struct ServerHandlerInvoker<S> {
    inner: Arc<McpServer<S>>,
    context: RequestContext<RoleServer>,
}

impl<S> ToolInvoker for ServerHandlerInvoker<S>
where
    S: MaybeSend + Sync + 'static,
{
    fn invoke<'a>(
        &'a self,
        mcp_tool_name: &'a str,
        arguments: Option<Map<String, Value>>,
    ) -> crate::BoxFuture<'a, Result<Value, ToolInvokeError>> {
        let name = mcp_tool_name.to_string();
        Box::pin(async move {
            let mut req = CallToolRequestParams::new(name.clone());
            req.arguments = arguments;

            let resp = self.inner.call_tool(req, self.context.clone()).await.map_err(|e| {
                ToolInvokeError {
                    kind: ExecutionErrorKind::ToolError,
                    message: format!("MCP tool '{name}' failed: {}", e.message),
                }
            })?;

            unpack_call_tool_response(&name, resp)
        })
    }
}

fn unpack_call_tool_response(
    tool_name: &str,
    resp: CallToolResponse,
) -> Result<Value, ToolInvokeError> {
    let result = match resp {
        CallToolResponse::Complete(r) => r,
        CallToolResponse::InputRequired(_) => {
            return Err(ToolInvokeError {
                kind: ExecutionErrorKind::ToolError,
                message: format!(
                    "tool '{tool_name}' requested interactive client input, which is not supported inside execute_code"
                ),
            });
        }
        CallToolResponse::Task(t) => {
            return serde_json::to_value(&t).map_err(|e| ToolInvokeError {
                kind: ExecutionErrorKind::Internal,
                message: format!("failed to serialize task result: {e}"),
            });
        }
        _ => {
            return Err(ToolInvokeError {
                kind: ExecutionErrorKind::ToolError,
                message: format!("tool '{tool_name}' returned an unsupported response variant"),
            });
        }
    };

    if result.is_error == Some(true) {
        let err_text = extract_text_from_blocks(&result.content);
        let msg = if !err_text.is_empty() {
            err_text
        } else if let Some(sc) = result.structured_content {
            sc.to_string()
        } else {
            format!("tool '{tool_name}' returned an error")
        };
        return Err(ToolInvokeError { kind: ExecutionErrorKind::ToolError, message: msg });
    }

    if let Some(structured) = result.structured_content {
        return Ok(structured);
    }

    if result.content.is_empty() {
        return Ok(Value::Null);
    }

    if result.content.len() == 1
        && let Some(text) = extract_single_text(&result.content[0])
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(text) {
            return Ok(parsed);
        }
        return Ok(Value::String(text.to_string()));
    }

    serde_json::to_value(&result.content).map_err(|e| ToolInvokeError {
        kind: ExecutionErrorKind::Internal,
        message: format!("failed to serialize content blocks: {e}"),
    })
}

fn extract_single_text(block: &ContentBlock) -> Option<&str> {
    block.as_text().map(|t| t.text.as_str())
}

fn extract_text_from_blocks(blocks: &[ContentBlock]) -> String {
    blocks.iter().filter_map(extract_single_text).collect::<Vec<_>>().join("\n")
}

#[cfg(not(feature = "local"))]
type CodeModeLayer<S> = Box<dyn FnOnce(ToolRoute<S>) -> ToolRoute<S> + Send + Sync>;
#[cfg(feature = "local")]
type CodeModeLayer<S> = Box<dyn FnOnce(ToolRoute<S>) -> ToolRoute<S>>;

/// Fluent builder for [`CodeMode`].
///
/// Group summaries, descriptions, and per-route [`Exposure`] policies are read directly from
/// the wrapped [`McpServer`]'s [`RouterManifest`]. Use this builder to customize the JS root
/// namespace, fallback exposure, search/hybrid/execution/render configs, or plug in custom backends.
pub struct CodeModeBuilder<S = ()> {
    inner: McpServer<S>,
    config: CodeModeConfigBuilder,
    custom_searcher: Option<Arc<dyn AsyncToolSearcher>>,
    embedder: Option<Arc<dyn Embedder>>,
    reranker: Option<Arc<dyn Reranker>>,
    executor: Option<Arc<dyn CodeExecutor>>,
    renderer: Option<Arc<dyn OutputRenderer>>,
    layers: Vec<CodeModeLayer<S>>,
}

impl<S> CodeModeBuilder<S> {
    /// Creates a new [`CodeModeBuilder`] wrapping `server`.
    #[must_use]
    pub fn new(server: McpServer<S>) -> Self {
        let inject_instructions = server.inject_instructions;
        Self {
            inner: server,
            config: CodeModeConfig::builder().inject_instructions(inject_instructions),
            custom_searcher: None,
            embedder: None,
            reranker: None,
            executor: None,
            renderer: None,
            layers: Vec::new(),
        }
    }

    /// Replaces all configuration with a pre-built [`CodeModeConfig`].
    ///
    /// Note that this overwrites any individual builder settings (such as [`Self::namespace`] or
    /// [`Self::inject_instructions`]) chained before it; prefer calling `.config(...)` first.
    #[must_use]
    pub fn config(mut self, config: CodeModeConfig) -> Self {
        self.config = CodeModeConfig::builder()
            .namespace(config.namespace)
            .default_exposure(config.default_exposure)
            .browse_inline_limit(config.browse_inline_limit)
            .browse_max_entries(config.browse_max_entries)
            .inject_instructions(config.inject_instructions)
            .meta_tools(config.meta_tools)
            .search(config.search)
            .hybrid_search(config.hybrid_search)
            .execution(config.execution)
            .render(config.render);
        self
    }

    /// Sets the root JS/TS namespace (default `"tools"`).
    #[must_use]
    pub fn namespace(mut self, namespace: impl Into<String>) -> Self {
        self.config = self.config.namespace(namespace);
        self
    }

    /// Sets the fallback [`Exposure`] for routes without an explicit exposure on the router
    /// (default [`Exposure::CODE_MODE_ONLY`]).
    #[must_use]
    pub fn default_exposure(mut self, exposure: Exposure) -> Self {
        self.config = self.config.default_exposure(exposure);
        self
    }

    /// Sets the small-match threshold for expanding browse results to full definitions.
    /// Zero disables the short-circuit.
    #[must_use]
    pub fn browse_inline_limit(mut self, limit: usize) -> Self {
        self.config = self.config.browse_inline_limit(limit);
        self
    }

    /// Sets the default maximum number of entries displayed per browse level.
    #[must_use]
    pub fn browse_max_entries(mut self, limit: usize) -> Self {
        self.config = self.config.browse_max_entries(limit);
        self
    }

    /// Controls whether the top-level group overview is appended to server instructions.
    #[must_use]
    pub fn inject_instructions(mut self, enabled: bool) -> Self {
        self.config = self.config.inject_instructions(enabled);
        self
    }

    /// Sets the [`MetaToolsConfig`].
    #[must_use]
    pub fn meta_tools(mut self, meta_tools: MetaToolsConfig) -> Self {
        self.config = self.config.meta_tools(meta_tools);
        self
    }

    /// Sets the [`SearchConfig`].
    #[must_use]
    pub fn search(mut self, search: SearchConfig) -> Self {
        self.config = self.config.search(search);
        self
    }

    /// Sets the [`HybridSearchConfig`] used when an [`Embedder`] or [`Reranker`] is configured.
    #[must_use]
    pub fn hybrid_search(mut self, hybrid_search: HybridSearchConfig) -> Self {
        self.config = self.config.hybrid_search(hybrid_search);
        self
    }

    /// Sets the [`ExecutionConfig`].
    #[must_use]
    pub fn execution(mut self, execution: ExecutionConfig) -> Self {
        self.config = self.config.execution(execution);
        self
    }

    /// Sets the [`RenderConfig`].
    #[must_use]
    pub fn render(mut self, render: RenderConfig) -> Self {
        self.config = self.config.render(render);
        self
    }

    /// Installs a custom synchronous search backend instead of the built-in BM25F index.
    ///
    /// Cannot be combined with [`Self::embedder`] or [`Self::reranker`].
    #[must_use]
    pub fn searcher(mut self, searcher: impl ToolSearcher + 'static) -> Self {
        self.custom_searcher = Some(Arc::new(SyncToolSearcherAdapter(searcher)));
        self
    }

    /// Installs a custom asynchronous search backend instead of the built-in BM25F index.
    ///
    /// Cannot be combined with [`Self::embedder`] or [`Self::reranker`].
    #[must_use]
    pub fn async_searcher(mut self, searcher: impl AsyncToolSearcher + 'static) -> Self {
        self.custom_searcher = Some(Arc::new(searcher));
        self
    }

    /// Enables dense vector recall alongside BM25F via Reciprocal Rank Fusion (RRF).
    ///
    /// Because tool documents are batch-embedded during catalog construction, builders with an
    /// embedder must be finalized with [`Self::try_build_async`] or [`Self::build_async`].
    /// Cannot be combined with [`Self::searcher`] or [`Self::async_searcher`].
    #[must_use]
    pub fn embedder(mut self, embedder: impl Embedder + 'static) -> Self {
        self.embedder = Some(Arc::new(embedder));
        self
    }

    /// Enables second-stage reranking over Stage-1 candidates (BM25F alone, or BM25F + dense
    /// vector RRF when [`Self::embedder`] is also configured).
    ///
    /// When configured without an [`Embedder`], this works with both synchronous [`Self::try_build`]
    /// and asynchronous [`Self::try_build_async`]. Cannot be combined with [`Self::searcher`] or
    /// [`Self::async_searcher`].
    #[must_use]
    pub fn reranker(mut self, reranker: impl Reranker + 'static) -> Self {
        self.reranker = Some(Arc::new(reranker));
        self
    }

    /// Installs a custom execution backend instead of the default QuickJS executor.
    #[must_use]
    pub fn executor(mut self, executor: impl CodeExecutor + 'static) -> Self {
        self.executor = Some(Arc::new(executor));
        self
    }

    /// Installs a custom output renderer instead of [`AskamaRenderer`].
    #[must_use]
    pub fn renderer(mut self, renderer: impl OutputRenderer + 'static) -> Self {
        self.renderer = Some(Arc::new(renderer));
        self
    }

    /// Wraps every MCP `tools/call` entering this [`CodeMode`] server — including
    /// `search_tools`, `execute_code`, direct tools, and fallback requests — with an
    /// Axum-style middleware layer.
    ///
    /// Pairs with [`crate::middleware::from_fn`] and [`crate::middleware::from_fn_with_state`].
    /// Tools invoked from inside `execute_code` still run [`crate::McpRouter::layer`]
    /// middleware without re-entering this outer layer.
    ///
    /// Note that this outer layer wraps a single synthetic dispatch route (`route.attr.name ==
    /// "__codemode"`): inspect `ctx.name` at call time to distinguish `search_tools`,
    /// `execute_code`, and direct tools rather than relying on `route.attr` at build time.
    #[cfg(not(feature = "local"))]
    #[must_use]
    pub fn layer<F>(mut self, wrapper: F) -> Self
    where
        S: MaybeSend + Sync + 'static,
        F: FnMut(ToolRoute<S>) -> ToolRoute<S> + Send + Sync + 'static,
    {
        self.layers.push(Box::new(wrapper));
        self
    }

    /// Wraps every MCP `tools/call` with a thread-local Axum-style middleware layer.
    #[cfg(feature = "local")]
    #[must_use]
    pub fn layer<F>(mut self, wrapper: F) -> Self
    where
        S: MaybeSend + Sync + 'static,
        F: FnMut(ToolRoute<S>) -> ToolRoute<S> + 'static,
    {
        self.layers.push(Box::new(wrapper));
        self
    }

    /// Compiles and validates the [`Catalog`] synchronously from [`McpServer::manifest`],
    /// returning [`CodeMode`].
    ///
    /// # Panics
    /// Panics if the configuration or compiled catalog contains validation errors, or if an
    /// [`Embedder`] was configured (use [`Self::build_async`] instead).
    /// Use [`Self::try_build`] for fallible construction.
    #[must_use]
    pub fn build(self) -> CodeMode<S>
    where
        S: MaybeSend + Sync + 'static,
    {
        self.try_build().unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Compiles the [`Catalog`] synchronously and validates it immediately.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`CodeModeError::Validation`] if the configuration (including
    ///   `max_concurrent_executions`) or compiled catalog contains structural errors.
    /// - [`CodeModeError::Search`] if an [`Embedder`] was configured (use
    ///   [`Self::try_build_async`] instead), a custom searcher was combined with an embedder or
    ///   reranker, or [`HybridSearchConfig`] validation fails.
    pub fn try_build(mut self) -> Result<CodeMode<S>, CodeModeError>
    where
        S: MaybeSend + Sync + 'static,
    {
        if self.custom_searcher.is_some() && (self.embedder.is_some() || self.reranker.is_some()) {
            return Err(CodeModeError::Search(
                "cannot combine a custom searcher with an embedder or reranker".to_string(),
            ));
        }
        if self.embedder.is_some() {
            return Err(CodeModeError::Search(
                "embedder requires async initialization; use CodeModeBuilder::try_build_async() or build_async()"
                    .to_string(),
            ));
        }

        let config = self.validate_config()?;
        if self.custom_searcher.is_none() {
            config.hybrid_search.validate(false)?;
        }
        #[cfg_attr(feature = "local", expect(clippy::arc_with_non_send_sync))]
        let catalog = if let Some(reranker) = self.reranker.take() {
            Arc::new(Catalog::from_manifest_with_reranker(
                self.inner.manifest(),
                &config,
                reranker,
                config.hybrid_search.clone(),
            )?)
        } else {
            Arc::new(Catalog::from_manifest_with_async_searcher(
                self.inner.manifest(),
                &config,
                self.custom_searcher.take(),
            ))
        };

        self.finish_build(config, catalog)
    }

    /// Compiles and validates the [`Catalog`] asynchronously (batch-embedding searchable tools
    /// when an [`Embedder`] is configured), returning [`CodeMode`].
    ///
    /// # Panics
    /// Panics if catalog validation or startup embedding fails. Use [`Self::try_build_async`] for
    /// fallible construction.
    pub async fn build_async(self) -> CodeMode<S>
    where
        S: MaybeSend + Sync + 'static,
    {
        self.try_build_async()
            .await
            .unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Compiles the [`Catalog`] asynchronously and validates it immediately.
    ///
    /// When an [`Embedder`] is configured, structural validation runs first so invalid catalogs
    /// fail fast before invoking the embedding backend.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use rmcp::model::{JsonObject, Tool};
    /// use rmcp_router::{BoxFuture, McpRouter};
    /// use rmcp_router::codemode::{
    ///     CodeModeError, EmbedPurpose, Embedder, HybridSearchConfig,
    /// };
    ///
    /// struct StubEmbedder;
    /// impl Embedder for StubEmbedder {
    ///     fn embed<'a>(
    ///         &'a self,
    ///         _purpose: EmbedPurpose,
    ///         texts: &'a [&'a str],
    ///     ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
    ///         Box::pin(async move { Ok(vec![vec![1.0_f32, 0.0]; texts.len()]) })
    ///     }
    /// }
    ///
    /// # async fn demo() -> Result<(), CodeModeError> {
    /// let tool = Tool::new("list", "List invoices", Arc::new(JsonObject::new()));
    /// let router = McpRouter::new().route("billing.list", (tool, || async { "[]".to_string() }));
    ///
    /// let codemode = router
    ///     .try_into_server()?
    ///     .codemode()
    ///     .embedder(StubEmbedder)
    ///     .hybrid_search(HybridSearchConfig::builder().min_vector_similarity(0.25).build())
    ///     .try_build_async()
    ///     .await?;
    /// # let _ = codemode;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`CodeModeError::Validation`] for structural catalog or concurrency-limit errors.
    /// - [`CodeModeError::Search`] if startup embedding fails, a custom searcher is combined
    ///   with an embedder or reranker, or [`HybridSearchConfig`] validation fails.
    pub async fn try_build_async(mut self) -> Result<CodeMode<S>, CodeModeError>
    where
        S: MaybeSend + Sync + 'static,
    {
        if self.custom_searcher.is_some() && (self.embedder.is_some() || self.reranker.is_some()) {
            return Err(CodeModeError::Search(
                "cannot combine a custom searcher with an embedder or reranker".to_string(),
            ));
        }

        let config = self.validate_config()?;
        if self.custom_searcher.is_none() {
            config.hybrid_search.validate(self.embedder.is_some())?;
        }
        #[cfg_attr(feature = "local", expect(clippy::arc_with_non_send_sync))]
        let catalog = if let Some(custom) = self.custom_searcher.take() {
            Arc::new(Catalog::from_manifest_with_async_searcher(
                self.inner.manifest(),
                &config,
                Some(custom),
            ))
        } else if self.embedder.is_some() || self.reranker.is_some() {
            Arc::new(
                Catalog::from_manifest_hybrid(
                    self.inner.manifest(),
                    &config,
                    self.embedder.take(),
                    self.reranker.take(),
                    config.hybrid_search.clone(),
                )
                .await?,
            )
        } else {
            Arc::new(Catalog::from_manifest_with_async_searcher(
                self.inner.manifest(),
                &config,
                None,
            ))
        };

        self.finish_build(config, catalog)
    }

    fn validate_config(&mut self) -> Result<Arc<CodeModeConfig>, CodeModeError> {
        let config = std::mem::take(&mut self.config).build();
        let limit = config.execution.max_concurrent_executions;
        if limit > tokio::sync::Semaphore::MAX_PERMITS {
            return Err(CodeModeError::Validation(vec![
                ValidationError::InvalidConcurrencyLimit {
                    limit,
                    maximum: tokio::sync::Semaphore::MAX_PERMITS,
                },
            ]));
        }
        Ok(Arc::new(config))
    }

    fn finish_build(
        mut self,
        config: Arc<CodeModeConfig>,
        catalog: Arc<Catalog>,
    ) -> Result<CodeMode<S>, CodeModeError>
    where
        S: MaybeSend + Sync + 'static,
    {
        let had_router_overview = self.inner.l0_instructions_injected;
        if had_router_overview {
            self.inner.config.instructions = self.inner.base_instructions.clone();
            self.inner.l0_instructions_injected = false;
        }
        if had_router_overview
            && !config.meta_tools.append_server_instructions
            && config.inject_instructions
            && let Some(overview) = plain_group_overview_note(&catalog, &config)
        {
            self.inner.config.instructions = Some(match self.inner.config.instructions.take() {
                Some(existing) if !existing.trim().is_empty() => {
                    format!("{existing}\n\n{overview}")
                }
                _ => overview,
            });
            self.inner.l0_instructions_injected = true;
        }
        let exec_semaphore = (config.execution.max_concurrent_executions > 0).then(|| {
            Arc::new(tokio::sync::Semaphore::new(config.execution.max_concurrent_executions))
        });
        let executor_owns_permits = self.executor.is_none() && cfg!(feature = "quickjs");
        let executor: Arc<dyn CodeExecutor> = self.executor.unwrap_or_else(|| {
            #[cfg(feature = "quickjs")]
            {
                let root_ns = crate::codemode::schema::sanitize_identifier(&config.namespace);
                Arc::new(ConcurrencyLimitedQuickJs::new(exec_semaphore.clone(), root_ns))
            }
            #[cfg(not(feature = "quickjs"))]
            {
                Arc::new(UnavailableExecutor)
            }
        });
        let renderer: Arc<dyn OutputRenderer> =
            self.renderer.unwrap_or_else(|| Arc::new(AskamaRenderer));

        let mut code_mode = CodeMode {
            inner: Arc::new(self.inner),
            config,
            catalog,
            executor,
            renderer,
            exec_semaphore: if executor_owns_permits { None } else { exec_semaphore },
            cached_instructions_suffix: Arc::new(OnceLock::new()),
            tool_call_layer: None,
        };
        code_mode.validate()?;

        if !self.layers.is_empty() {
            let base = code_mode.clone();
            let mut route = ToolRoute::new_dyn(
                Tool::new("__codemode", "", schema_for_empty_input()),
                move |ctx: ToolCallContext<'_, S>| {
                    let cm = base.clone();
                    Box::pin(async move {
                        let (req, request_context) = crate::router::into_call_parts(ctx);
                        cm.dispatch_call_tool(req, request_context).await
                    })
                },
            );
            for layer in self.layers {
                route = layer(route);
            }
            code_mode.tool_call_layer = Some(route.call);
        }

        Ok(code_mode)
    }
}

fn browse_structured_content(view: &BrowseToolsView) -> Value {
    serde_json::json!({
        "mode": "browse",
        "total_matched": view.total_tools,
        "group": view.prefix.as_deref(),
        "description": view.description.as_deref(),
        "subgroups": view.subgroups.iter().map(|group| serde_json::json!({
            "path": group.path,
            "count": group.count,
            "summary": group.summary,
            "children_preview": group.children_preview,
            "remaining_children": group.remaining_children,
        })).collect::<Vec<_>>(),
        "tools": view.tools.iter().map(|tool| serde_json::json!({
            "name": tool.name,
            "description": tool.description,
        })).collect::<Vec<_>>(),
        "total_entries": view.total_entries,
        "displayed_entries": view.displayed_entries,
        "truncated": view.displayed_entries < view.total_entries,
    })
}

fn non_direct_tool_message(config: &CodeModeConfig, entry: &CatalogEntry) -> String {
    let name = &entry.tool.name;
    match (entry.exposure.search, entry.exposure.code_mode) {
        (true, true) => format!(
            "Tool '{name}' is not directly exposed in `tools/list`. Discover its TypeScript signature with '{}' and invoke it via `await {}(args)` inside '{}'.",
            config.meta_tools.search_tool_name, entry.js_path, config.meta_tools.execute_tool_name,
        ),
        (true, false) => format!(
            "Tool '{name}' is not directly exposed in `tools/list`. Discover its TypeScript signature with '{}'.",
            config.meta_tools.search_tool_name,
        ),
        (false, true) => format!(
            "Tool '{name}' is not directly exposed in `tools/list`. Invoke it via `await {}(args)` inside '{}'.",
            entry.js_path, config.meta_tools.execute_tool_name,
        ),
        (false, false) => format!("Tool '{name}' is not available."),
    }
}

impl<S> CodeMode<S>
where
    S: MaybeSend + Sync + 'static,
{
    async fn dispatch_call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let name = request.name.as_ref();

        if name == self.config.meta_tools.search_tool_name {
            return self.handle_search_tools(request.arguments, context).await;
        }

        if name == self.config.meta_tools.execute_tool_name {
            return self.handle_execute_code(request.arguments, context).await;
        }

        if let Some(entry) = self.catalog.entries.get(name) {
            if !entry.exposure.direct {
                if !entry.exposure.search && !entry.exposure.code_mode {
                    return Err(McpError::invalid_params("tool not found", None));
                }
                let msg = non_direct_tool_message(&self.config, entry);
                return Ok(CallToolResult::error(vec![ContentBlock::text(msg)]).into());
            }
            return self.inner.call_tool(request, context).await;
        }

        self.inner.call_tool(request, context).await
    }
}

impl<S> ServerHandler for CodeMode<S>
where
    S: MaybeSend + Sync + 'static,
{
    fn get_info(&self) -> ServerConfig {
        self.apply_code_mode_info(self.inner.get_info())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(self.catalog.listed_tools().to_vec()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        if let Some(ref layer) = self.tool_call_layer {
            let ctx = ToolCallContext::new(self.inner.state.as_ref(), request, context);
            return (layer)(ctx).await;
        }
        self.dispatch_call_tool(request, context).await
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        if name == self.config.meta_tools.search_tool_name {
            return Some(self.catalog.search_meta_tool.clone());
        }
        if name == self.config.meta_tools.execute_tool_name {
            return Some(self.catalog.execute_meta_tool.clone());
        }
        self.catalog.entries.get(name).filter(|e| e.exposure.direct).map(|e| e.tool.clone())
    }

    fn ping(
        &self,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<(), McpError>> + MaybeSendFuture + '_ {
        self.inner.ping(context)
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, McpError> {
        let info = self.inner.initialize(request, context).await?;
        Ok(self.apply_code_mode_info(info))
    }

    fn negotiate_initialize(
        &self,
        request: &InitializeRequestParams,
    ) -> Result<InitializeResult, McpError> {
        Ok(self.apply_code_mode_info(self.inner.negotiate_initialize(request)?))
    }

    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        self.inner.supported_protocol_versions()
    }

    async fn discover(
        &self,
        context: RequestContext<RoleServer>,
    ) -> Result<DiscoverResult, McpError> {
        let result = self.inner.discover(context).await?;
        Ok(self.apply_code_mode_discovery(result))
    }
}

#[cfg(test)]
mod tests {
    use rmcp::model::JsonObject;

    use super::*;

    fn entry(exposure: Exposure) -> CatalogEntry {
        CatalogEntry {
            tool: Tool::new("system.secret", "Internal operation", Arc::new(JsonObject::new())),
            exposure,
            path_segments: vec!["tools".into(), "system".into(), "secret".into()],
            js_path: "tools.system.secret".into(),
            group_segments: vec!["system".into()],
            annotation_badges: Vec::new(),
        }
    }

    #[test]
    fn searchable_code_mode_message_mentions_both_meta_tools() {
        let msg =
            non_direct_tool_message(&CodeModeConfig::default(), &entry(Exposure::CODE_MODE_ONLY));

        assert!(msg.contains("search_tools"));
        assert!(msg.contains("await tools.system.secret(args)"));
        assert!(msg.contains("execute_code"));
    }

    #[test]
    fn internal_code_mode_message_does_not_recommend_search() {
        let msg = non_direct_tool_message(
            &CodeModeConfig::default(),
            &entry(Exposure::INTERNAL_CODE_ONLY),
        );

        assert!(!msg.contains("search_tools"));
        assert!(msg.contains("await tools.system.secret(args)"));
        assert!(msg.contains("execute_code"));
    }

    #[test]
    fn hidden_message_does_not_expose_execution_path_or_meta_tools() {
        let msg = non_direct_tool_message(&CodeModeConfig::default(), &entry(Exposure::HIDDEN));

        assert_eq!(msg, "Tool 'system.secret' is not available.");
        assert!(!msg.contains("tools.system.secret"));
        assert!(!msg.contains("search_tools"));
        assert!(!msg.contains("execute_code"));
    }
}
