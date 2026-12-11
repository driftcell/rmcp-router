//! The [`CodeMode`] server wrapper and its fluent builder.
//!
//! [`CodeMode<S>`] implements
//! [`rmcp::ServerHandler`](https://docs.rs/rmcp/3.13.0/rmcp/handler/server/trait.ServerHandler.html)
//! by delegating to an inner server while
//! changing tool discovery and invocation. It is transport-independent: use the wrapped value
//! anywhere the original handler was used, including stdio and network services.
//!
//! # MCP behavior
//!
//! | Operation | Wrapper behavior |
//! | --- | --- |
//! | `list_tools` | Returns all direct tools plus synthesized meta-tools; caller pagination is ignored. `search_tools` appears only with `search`. |
//! | `call_tool` | Handles meta-tools first, forwards direct tools, returns exposure-aware errors for known non-direct tools, and forwards unknown names to the inner server. |
//! | `get_tool` | Uses a cached global catalog when possible; otherwise applies context-free exposure without rebuilding request-specific catalogs. |
//! | `get_info`, `initialize`, `negotiate_initialize`, `discover` | Delegates, ensures tool capability is present, and optionally appends Code Mode instructions. |
//! | Prompts, resources, tasks, notifications, and other methods | Forwards to the inner server unchanged. |
//!
//! # Catalog lifecycle and concurrency
//!
//! Catalogs are built lazily from all inner `list_tools` pages, up to
//! [`CodeModeConfig::max_list_pages`]. [`CatalogScope`] selects one global snapshot, a fresh
//! catalog per request, or bounded keyed snapshots. Clones share the inner server, immutable
//! configuration, executor, renderer, custom searcher, and every cache. Invalidating through one
//! clone therefore affects all clones.
//!
//! Cold concurrent requests can build the same catalog more than once; the first inserted global
//! or keyed snapshot wins. Invalidation clears retained snapshots for future requests but does not
//! cancel work already in flight. Choose [`CatalogScope::PerRequest`] when request-specific tool
//! visibility must never be shared.
//!
//! # Construction and features
//!
//! `CodeMode::new` is the default-config shortcut with `quickjs`. [`CodeMode::builder`] is always
//! available and is required for custom configuration or executors. With no `quickjs`, install a
//! [`CodeExecutor`] before building. See the [crate quick start](crate#quick-start) and
//! [feature table](crate#feature-flags).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, CancelTaskParams,
    CancelledNotificationParam, CompleteRequestParams, CompleteResult, ContentBlock,
    CustomNotification, CustomRequest, CustomResult, DiscoverResult, ErrorData as McpError,
    GetPromptRequestParams, GetPromptResponse, GetSkillRequestParams, GetSkillResult,
    GetTaskParams, GetTaskResult, InitializeRequestParams, InitializeResult, ListPromptsResult,
    ListResourceTemplatesResult, ListResourcesResult, ListSkillsResult, ListToolsResult,
    PaginatedRequestParams, ProgressNotificationParam, ProtocolVersion,
    ReadResourceDirectoryRequestParams, ReadResourceDirectoryResult, ReadResourceRequestParams,
    ReadResourceResponse, ServerConfig, SubscribeRequestParams, SubscriptionFilter, Tool,
    UnsubscribeRequestParams, UpdateTaskParams,
};
use rmcp::service::{NotificationContext, RequestContext, RoleServer, SubscriptionContext};
use serde_json::{Map, Value};
use tokio::sync::RwLock;

use crate::codemode::browse::{
    BrowseOutcome, browse, entry_is_browsable, root_most_group_descriptions,
};
use crate::codemode::catalog::{Catalog, CatalogEntry, ValidationReport};
use crate::codemode::config::{
    CatalogScope, CodeModeConfig, CodeModeConfigBuilder, ExecutionConfig, Exposure,
    MetaToolsConfig, NamespaceStrategy, RenderConfig, SearchConfig,
};
use crate::codemode::error::{CodeModeError, ExecutionErrorKind};
use crate::codemode::render::AskamaRenderer;
use crate::codemode::render::OutputRenderer;
#[cfg(any())]
use crate::codemode::render::PlainTextRenderer;
use crate::codemode::render::{
    BrowseToolsView, ConciseToolView, SearchConciseView, SearchDetailedView,
};
use crate::codemode::runtime::QuickJsExecutor;
use crate::codemode::runtime::{CodeExecutor, ExecuteCodeParams, ToolInvokeError, ToolInvoker};
use crate::codemode::search::{
    SearchHit, SearchOutcome, SearchQuery, SearchToolsParams, ToolSearcher,
};

/// Drop-in
/// [`ServerHandler`](https://docs.rs/rmcp/3.13.0/rmcp/handler/server/trait.ServerHandler.html)
/// wrapper that adds progressive discovery and Code Mode execution.
///
/// By default, tools are [`Exposure::CODE_MODE_ONLY`]: hidden from direct listing, searchable
/// when `search` is enabled, and callable under the configured JavaScript namespace. Direct tools
/// let selected operations retain the conventional MCP interface. With default features, the
/// wrapper synthesizes `search_tools` and `execute_code`; without `search`, only the latter is
/// listed.
///
/// # Cloning and caching
///
/// Cloning is cheap and shares the inner server, configuration, executor, renderer, and catalog
/// caches. It does not create an independent view of dynamic tools. Use
/// [`invalidate_catalog`](Self::invalidate_catalog) after a global tool-set change, or select a
/// request/keyed [`CatalogScope`] during construction. See the [module guide](self) for MCP
/// forwarding, cold-start concurrency, and `get_tool` caveats.
///
/// # Construction
///
/// Use `CodeMode::new` for defaults with `quickjs`, or [`CodeMode::builder`] to configure the
/// wrapper. Configuration is fixed at build time; validation and declaration helpers below build
/// ephemeral catalogs unless their documentation explicitly mentions caching.
pub struct CodeMode<S> {
    inner: Arc<S>,
    config: Arc<CodeModeConfig>,
    global_catalog: Arc<RwLock<Option<Arc<Catalog>>>>,
    keyed_catalogs: Arc<RwLock<HashMap<String, Arc<Catalog>>>>,
    custom_searcher: Option<Arc<dyn ToolSearcher>>,
    executor: Arc<dyn CodeExecutor>,
    renderer: Arc<dyn OutputRenderer>,
}

impl<S> Clone for CodeMode<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            config: Arc::clone(&self.config),
            global_catalog: Arc::clone(&self.global_catalog),
            keyed_catalogs: Arc::clone(&self.keyed_catalogs),
            custom_searcher: self.custom_searcher.clone(),
            executor: Arc::clone(&self.executor),
            renderer: Arc::clone(&self.renderer),
        }
    }
}

impl<S: ServerHandler> CodeMode<S> {
    /// Wraps `inner` with [`CodeModeConfig::default`] and the default QuickJS executor.
    ///
    /// Available with `quickjs`. Tools default to [`Exposure::CODE_MODE_ONLY`], root namespace
    /// `tools`, and dot-delimited groups. For another executor or any custom setting, use
    /// [`CodeMode::builder`].
    #[must_use]
    pub fn new(inner: S) -> Self {
        Self::builder(inner).build()
    }

    /// Starts a [`CodeModeBuilder`] for customizing exposure, namespace, search,
    /// execution limits, policy guards, and output rendering.
    #[must_use]
    pub fn builder(inner: S) -> CodeModeBuilder<S> {
        CodeModeBuilder::new(inner)
    }

    /// Returns a shared reference to the wrapped inner `ServerHandler`.
    #[must_use]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Returns the immutable configuration snapshot used for catalogs and execution.
    #[must_use]
    pub fn config(&self) -> &CodeModeConfig {
        &self.config
    }

    /// Clears global and keyed catalog snapshots shared by all clones.
    ///
    /// Subsequent requests fetch and compile tools again. This does not change configuration,
    /// replace a custom searcher, or cancel a build already in flight. `PerRequest` catalogs are
    /// not retained, so there is nothing to invalidate for that scope.
    pub async fn invalidate_catalog(&self) {
        *self.global_catalog.write().await = None;
        self.keyed_catalogs.write().await.clear();
    }

    /// Removes exactly `key` from the shared keyed cache.
    ///
    /// This is a no-op for `Global` and `PerRequest` scopes and when the key is absent. The next
    /// request with that key rebuilds its catalog.
    pub async fn invalidate_catalog_for(&self, key: &str) {
        self.keyed_catalogs.write().await.remove(key);
    }

    /// Builds an ephemeral catalog for `tools` and returns its summary when valid.
    ///
    /// Checks identifier and namespace-prefix collisions, unreachable exposure, invalid root
    /// namespace, and dangling local JSON Schema references. This does not populate a catalog
    /// cache; with `search` it may still build the configured search index.
    ///
    /// # Errors
    ///
    /// Returns [`CodeModeError::Validation`] containing every detected problem. Structural errors
    /// are collected during catalog compilation rather than returned one at a time.
    pub fn validate_tools(&self, tools: Vec<Tool>) -> Result<ValidationReport, CodeModeError> {
        let catalog = Catalog::build(tools, &self.config, self.custom_searcher.clone());
        if !catalog.validation_errors.is_empty() {
            return Err(CodeModeError::Validation(catalog.validation_errors));
        }
        Ok(catalog.report())
    }

    /// Fetches the context's tools, obtains the configured catalog, and validates it.
    ///
    /// With [`CatalogScope::Global`] or `Keyed`, this may populate the corresponding shared cache.
    /// Use [`CodeMode::validate_tools`] for a context-free check with no cache side effects.
    ///
    /// # Errors
    ///
    /// Returns [`CodeModeError::Mcp`] when the inner server cannot list tools and
    /// [`CodeModeError::Validation`] when the resulting catalog is structurally invalid.
    pub async fn validate_with_context(
        &self,
        context: RequestContext<RoleServer>,
    ) -> Result<ValidationReport, CodeModeError> {
        let catalog = self.get_or_build_catalog(context).await?;
        if !catalog.validation_errors.is_empty() {
            return Err(CodeModeError::Validation(catalog.validation_errors.clone()));
        }
        Ok(catalog.report())
    }

    /// Renders declarations for every code-mode-enabled tool in `tools`, sorted by MCP name.
    ///
    /// This builds an ephemeral catalog without populating caches. It is useful for snapshots and
    /// preflight tooling. Validation errors are not returned by this rendering helper; call
    /// [`CodeMode::validate_tools`] first when they must be rejected.
    #[must_use]
    pub fn render_dts_for_tools(&self, tools: Vec<Tool>) -> String {
        let catalog = Catalog::build(tools, &self.config, self.custom_searcher.clone());
        catalog.render_all_dts(&self.config)
    }

    /// Fetches all pages from `inner.list_tools` by following `next_cursor` up to
    /// `config.max_list_pages`.
    async fn fetch_all_inner_tools(
        &self,
        context: RequestContext<RoleServer>,
    ) -> Result<Vec<Tool>, McpError> {
        let max_pages = self.config.max_list_pages.max(1);
        let mut all_tools = Vec::new();
        let mut cursor: Option<String> = None;

        for _ in 0..max_pages {
            let params = cursor.take().map(|c| {
                let mut p = PaginatedRequestParams::default();
                p.cursor = Some(c);
                p
            });
            let page = self.inner.list_tools(params, context.clone()).await?;
            all_tools.extend(page.tools);

            match page.next_cursor {
                Some(next) if !next.is_empty() => cursor = Some(next),
                _ => break,
            }
        }

        Ok(all_tools)
    }

    async fn get_or_build_catalog(
        &self,
        context: RequestContext<RoleServer>,
    ) -> Result<Arc<Catalog>, McpError> {
        match &self.config.catalog_scope {
            CatalogScope::Global => {
                if let Some(existing) = self.global_catalog.read().await.as_ref() {
                    return Ok(Arc::clone(existing));
                }

                let tools = self.fetch_all_inner_tools(context).await?;
                let built =
                    Arc::new(Catalog::build(tools, &self.config, self.custom_searcher.clone()));

                let mut guard = self.global_catalog.write().await;
                let cached = guard.get_or_insert_with(|| Arc::clone(&built));
                Ok(Arc::clone(cached))
            }
            CatalogScope::PerRequest => {
                let tools = self.fetch_all_inner_tools(context).await?;
                Ok(Arc::new(Catalog::build(tools, &self.config, self.custom_searcher.clone())))
            }
            CatalogScope::Keyed { extractor, max_entries } => {
                let Some(key) = extractor(&context) else {
                    let tools = self.fetch_all_inner_tools(context).await?;
                    return Ok(Arc::new(Catalog::build(
                        tools,
                        &self.config,
                        self.custom_searcher.clone(),
                    )));
                };

                if let Some(existing) = self.keyed_catalogs.read().await.get(&key) {
                    return Ok(Arc::clone(existing));
                }

                let tools = self.fetch_all_inner_tools(context).await?;
                let built =
                    Arc::new(Catalog::build(tools, &self.config, self.custom_searcher.clone()));

                let mut guard = self.keyed_catalogs.write().await;
                if let Some(existing) = guard.get(&key) {
                    return Ok(Arc::clone(existing));
                }
                if guard.len() >= (*max_entries).max(1)
                    && let Some(evict_key) = guard.keys().next().cloned()
                {
                    guard.remove(&evict_key);
                }
                guard.insert(key, Arc::clone(&built));
                Ok(built)
            }
        }
    }

    fn handle_search_tools(
        &self,
        catalog: &Catalog,
        arguments: Option<Map<String, Value>>,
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
                catalog.entries.values(),
                params.group.as_deref(),
                params.limit,
                &self.config,
            );
            return self.render_browse_outcome(catalog, outcome, params.limit);
        }

        let format = params.format.unwrap_or(self.config.search.default_format);
        let outcome = catalog.searcher.search(&SearchQuery {
            query: params.query,
            group: params.group,
            tools: params.tools,
            limit: params.limit,
        });
        self.render_search_outcome(catalog, outcome, format)
    }

    fn render_browse_outcome<'a>(
        &self,
        catalog: &Catalog,
        outcome: BrowseOutcome<'a>,
        limit: Option<usize>,
    ) -> Result<CallToolResponse, McpError> {
        match outcome {
            BrowseOutcome::Inline(tools) => {
                let outcome = Self::browse_search_outcome(tools, None);
                self.render_search_outcome(
                    catalog,
                    outcome,
                    crate::codemode::config::SearchFormat::Detailed,
                )
            }
            BrowseOutcome::Flat(tools) => {
                let limit = Some(limit.unwrap_or(self.config.browse_max_entries));
                let outcome = Self::browse_search_outcome(tools, limit);
                self.render_search_outcome(
                    catalog,
                    outcome,
                    crate::codemode::config::SearchFormat::Concise,
                )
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
        catalog: &Catalog,
        outcome: SearchOutcome,
        format: crate::codemode::config::SearchFormat,
    ) -> Result<CallToolResponse, McpError> {
        let available_groups: Vec<String> = catalog.top_level_groups.keys().cloned().collect();
        let rendered_text = match format {
            crate::codemode::config::SearchFormat::Concise => {
                let matched: Vec<ConciseToolView> = outcome
                    .hits
                    .iter()
                    .filter_map(|hit| {
                        let entry = catalog.entries.get(&hit.mcp_name)?;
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
            crate::codemode::config::SearchFormat::Detailed => {
                let hit_names: Vec<String> =
                    outcome.hits.iter().map(|hit| hit.mcp_name.clone()).collect();
                let dts = if hit_names.is_empty() {
                    String::new()
                } else {
                    catalog.render_dts_for(&hit_names, &self.config)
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
        catalog: &Catalog,
        arguments: Option<Map<String, Value>>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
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

        let cancel = context.ct.clone();
        let invoker: Arc<dyn ToolInvoker> =
            Arc::new(ServerHandlerInvoker { inner: Arc::clone(&self.inner), context });

        let output = self
            .executor
            .execute(
                &params.code,
                &catalog.code_mode_bindings,
                invoker,
                &self.config.execution,
                cancel,
            )
            .await;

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

        Ok(result.into())
    }
}

struct ServerHandlerInvoker<S> {
    inner: Arc<S>,
    context: RequestContext<RoleServer>,
}

impl<S: ServerHandler> ToolInvoker for ServerHandlerInvoker<S> {
    fn invoke<'a>(
        &'a self,
        mcp_tool_name: &'a str,
        arguments: Option<Map<String, Value>>,
    ) -> Pin<Box<dyn Future<Output = Result<Value, ToolInvokeError>> + Send + 'a>> {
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

/// Fluent builder for a configured [`CodeMode<S>`] wrapper.
///
/// Configuration starts from [`CodeModeConfig::default`]. Each setter consumes and returns the
/// builder, so construction is a single expression. Exposure overrides are ordered and the last
/// match wins.
///
/// # Default components
///
/// - Executor: `QuickJsExecutor` with `quickjs`; otherwise a custom executor is mandatory.
/// - Renderer: `AskamaRenderer` with `templates`, otherwise [`crate::codemode::render::PlainTextRenderer`].
/// - Searcher: a new catalog-specific BM25F index with `search`, unless `CodeModeBuilder::searcher` is used.
///
/// # Custom dynamic catalogs
///
/// A custom searcher installed through `CodeModeBuilder::searcher` is shared wrapper-wide across
/// catalog scopes and reused as-is;
/// it is not rebuilt from each global, per-request, or keyed tool list. It must already contain
/// the appropriate index and implement any dynamic behavior itself. For tool sets that vary by
/// request or tenant, leave the default per-catalog BM25F backend enabled instead of sharing one
/// fixed custom index.
pub struct CodeModeBuilder<S> {
    inner: S,
    config: CodeModeConfigBuilder,
    custom_searcher: Option<Arc<dyn ToolSearcher>>,
    executor: Option<Arc<dyn CodeExecutor>>,
    renderer: Option<Arc<dyn OutputRenderer>>,
}

impl<S: ServerHandler> CodeModeBuilder<S> {
    /// Creates a new [`CodeModeBuilder`] wrapping `inner`.
    #[must_use]
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            config: CodeModeConfig::builder(),
            custom_searcher: None,
            executor: None,
            renderer: None,
        }
    }

    /// Replaces all common configuration with a pre-built [`CodeModeConfig`].
    ///
    /// Custom executor, renderer, and searcher selections on this builder are preserved. The
    /// `max_list_pages` value is normalized through [`CodeModeConfig::builder`].
    #[must_use]
    pub fn config(mut self, config: CodeModeConfig) -> Self {
        let mut b = CodeModeConfig::builder()
            .namespace(config.namespace)
            .namespace_strategy(config.namespace_strategy)
            .default_exposure(config.default_exposure)
            .catalog_scope(config.catalog_scope)
            .max_list_pages(config.max_list_pages)
            .group_descriptions(config.group_descriptions)
            .browse_inline_limit(config.browse_inline_limit)
            .browse_max_entries(config.browse_max_entries)
            .inject_instructions(config.inject_instructions)
            .meta_tools(config.meta_tools)
            .search(config.search)
            .execution(config.execution)
            .render(config.render);
        for rule in config.exposure_overrides {
            b = b.override_exposure(rule.pattern, rule.exposure);
        }
        self.config = b;
        self
    }

    /// Sets the root JS/TS namespace (default `"tools"`).
    #[must_use]
    pub fn namespace(mut self, namespace: impl Into<String>) -> Self {
        self.config = self.config.namespace(namespace);
        self
    }

    /// Sets the [`NamespaceStrategy`] (default `Delimiter(".")`).
    #[must_use]
    pub fn namespace_strategy(mut self, strategy: NamespaceStrategy) -> Self {
        self.config = self.config.namespace_strategy(strategy);
        self
    }

    /// Sets the default [`Exposure`] for unannotated tools (default [`Exposure::CODE_MODE_ONLY`]).
    #[must_use]
    pub fn default_exposure(mut self, exposure: Exposure) -> Self {
        self.config = self.config.default_exposure(exposure);
        self
    }

    /// Appends an exposure override for an exact MCP name or prefix pattern.
    ///
    /// Later matching rules take precedence over earlier rules and tool metadata. See
    /// [`ExposureRule`](crate::codemode::config::ExposureRule) for syntax.
    #[must_use]
    pub fn override_exposure(mut self, pattern: impl Into<String>, exposure: Exposure) -> Self {
        self.config = self.config.override_exposure(pattern, exposure);
        self
    }

    /// Convenience alias for [`Self::override_exposure`] when matching a group glob.
    #[must_use]
    pub fn override_group(self, group_glob: impl Into<String>, exposure: Exposure) -> Self {
        self.override_exposure(group_glob, exposure)
    }

    /// Sets the [`CatalogScope`] controlling multi-tenant / per-request catalog caching.
    #[must_use]
    pub fn catalog_scope(mut self, scope: CatalogScope) -> Self {
        self.config = self.config.catalog_scope(scope);
        self
    }

    /// Sets the maximum inner `list_tools` pages followed per build, clamped to at least one.
    #[must_use]
    pub fn max_list_pages(mut self, max_pages: usize) -> Self {
        self.config = self.config.max_list_pages(max_pages);
        self
    }

    /// Adds or replaces a group description used by browsing and server instructions.
    #[must_use]
    pub fn group_description(
        mut self,
        prefix: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        self.config = self.config.group_description(prefix, description);
        self
    }

    /// Adds or replaces group descriptions from an iterator.
    #[must_use]
    pub fn group_descriptions<I, K, V>(mut self, descriptions: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.config = self.config.group_descriptions(descriptions);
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

    /// Uses a custom search backend instead of building BM25F for each catalog.
    ///
    /// Available with `search`. The supplied index is shared wrapper-wide and reused unchanged for
    /// every catalog scope; it is **not** rebuilt from per-request or keyed tool lists. For tool
    /// sets that vary by request or tenant, use the default per-catalog BM25F index rather than a
    /// fixed custom searcher. A custom backend with interior mutability must manage its own index
    /// lifecycle and receives no request context from [`ToolSearcher::search`].
    #[must_use]
    pub fn searcher(mut self, searcher: Arc<dyn ToolSearcher>) -> Self {
        self.custom_searcher = Some(searcher);
        self
    }

    /// Installs a custom execution backend.
    ///
    /// This overrides the QuickJS default when that feature is present and is required when it is
    /// absent. The executor receives an unrestricted host invoker and must enforce the binding
    /// allowlist, policies, limits, cancellation, and output bounds documented on [`CodeExecutor`].
    #[must_use]
    pub fn executor(mut self, executor: Arc<dyn CodeExecutor>) -> Self {
        self.executor = Some(executor);
        self
    }

    /// Installs a custom renderer instead of the feature-dependent default.
    ///
    /// The default is `AskamaRenderer` with `templates` and [`crate::codemode::render::PlainTextRenderer`] otherwise.
    #[must_use]
    pub fn renderer(mut self, renderer: Arc<dyn OutputRenderer>) -> Self {
        self.renderer = Some(renderer);
        self
    }

    /// Builds the wrapper with an immutable configuration and empty catalog caches.
    ///
    /// No tools are fetched until an operation needs a catalog or an explicit validation/rendering
    /// helper is called.
    ///
    /// # Panics
    ///
    /// Panics when `quickjs` is disabled and [`Self::executor`] was not supplied. Install a custom
    /// executor to use a no-default-features build.
    #[must_use]
    pub fn build(self) -> CodeMode<S> {
        let executor: Arc<dyn CodeExecutor> = match self.executor {
            Some(exec) => exec,
            None => {
                {
                    Arc::new(QuickJsExecutor::new())
                }
                #[cfg(any())]
                {
                    panic!(
                        "`CodeMode` requires an executor when QuickJS is unavailable; call `.executor(...)`"
                    );
                }
            }
        };

        let renderer: Arc<dyn OutputRenderer> = match self.renderer {
            Some(r) => r,
            None => {
                {
                    Arc::new(AskamaRenderer)
                }
                #[cfg(any())]
                {
                    Arc::new(PlainTextRenderer)
                }
            }
        };

        CodeMode {
            inner: Arc::new(self.inner),
            config: Arc::new(self.config.build()),
            global_catalog: Arc::new(RwLock::new(None)),
            keyed_catalogs: Arc::new(RwLock::new(HashMap::new())),
            custom_searcher: self.custom_searcher,
            executor,
            renderer,
        }
    }
}

impl<S: ServerHandler> CodeMode<S> {
    fn code_mode_note(&self) -> String {
        {
            format!(
                "Code Mode is enabled. Use `{search}` to discover tools (omit query to browse, pass group to drill down, or provide a keyword query; pass format: \"detailed\" for full TypeScript declarations) and `{exec}` to run JavaScript calling `await {ns}.<group>.<tool>(args)` with `return {{ ... }}`.",
                search = self.config.meta_tools.search_tool_name,
                exec = self.config.meta_tools.execute_tool_name,
                ns = self.config.namespace,
            )
        }
        #[cfg(any())]
        {
            format!(
                "Code Mode is enabled. Use `{exec}` to run JavaScript calling `await {ns}.<group>.<tool>(args)` with `return {{ ... }}`.",
                exec = self.config.meta_tools.execute_tool_name,
                ns = self.config.namespace,
            )
        }
    }

    fn group_overview_note(&self) -> String {
        let search = &self.config.meta_tools.search_tool_name;
        let roots = root_most_group_descriptions(&self.config.group_descriptions);
        let mut lines = Vec::new();

        if !roots.is_empty() {
            let omitted = roots.len().saturating_sub(12);
            lines.push(format!(
                "Tool groups available via `{search}` (omit `query` to browse, or pass `group` to drill down):"
            ));
            for (prefix, description) in roots.into_iter().take(12) {
                lines.push(format!("- `{prefix}`: {description}"));
            }
            if omitted > 0 {
                lines.push(format!("...and {omitted} more groups"));
            }
        } else if matches!(self.config.catalog_scope, CatalogScope::Global)
            && let Ok(guard) = self.global_catalog.try_read()
            && let Some(catalog) = guard.as_ref()
        {
            let mut groups = BTreeMap::new();
            for entry in
                catalog.entries.values().filter(|entry| entry_is_browsable(entry, &self.config))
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
        let note = self.code_mode_note();
        let note = if self.config.inject_instructions {
            format!("{note}\n\n{}", self.group_overview_note())
        } else {
            note
        };
        Some(match instructions {
            Some(existing) => format!("{existing}\n\n{note}"),
            None => note,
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

fn browse_structured_content(view: &BrowseToolsView) -> Value {
    serde_json::json!({
        "mode": "browse",
        "total_matched": view.total_tools,
        "group": view.prefix.as_deref(),
        "subgroups": view.subgroups.iter().map(|group| serde_json::json!({
            "path": group.path,
            "count": group.count,
            "description": group.description,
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
    let discoverable = entry.exposure.search;

    match (discoverable, entry.exposure.code_mode) {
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

impl<S: ServerHandler> ServerHandler for CodeMode<S> {
    /// Returns inner server information augmented with tool capability and Code Mode instructions.
    ///
    /// Set [`MetaToolsConfig::append_server_instructions`] to `false` to preserve instructions
    /// unchanged. Existing inner capabilities and information are otherwise retained.
    fn get_info(&self) -> ServerConfig {
        self.apply_code_mode_info(self.inner.get_info())
    }

    /// Returns every direct tool and synthesized meta-tool in one unpaginated result.
    ///
    /// The request's cursor is ignored. `search_tools` is included only with `search`;
    /// `execute_code` is always included. Internal exposure metadata is stripped from direct
    /// tools.
    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        let catalog = self.get_or_build_catalog(context).await?;
        let mut tools = catalog.direct_tools.clone();
        tools.push(catalog.search_meta_tool.clone());
        tools.push(catalog.execute_meta_tool.clone());
        Ok(ListToolsResult::with_all_items(tools))
    }

    /// Dispatches meta-tools and enforces direct exposure before delegating to the inner server.
    ///
    /// Meta-tool names take precedence over inner tools. A known non-direct tool returns
    /// `CallToolResult::error` rather than a protocol error. Guidance includes only the search and
    /// execution surfaces available to that tool and the current build; fully hidden tools get a
    /// generic unavailable-tool message without a JavaScript path. Unknown names are forwarded
    /// unchanged so the inner server retains its own dynamic/custom tool behavior.
    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let catalog = self.get_or_build_catalog(context.clone()).await?;
        let name = request.name.as_ref();

        if name == self.config.meta_tools.search_tool_name {
            return self.handle_search_tools(&catalog, request.arguments);
        }

        if name == self.config.meta_tools.execute_tool_name {
            return self.handle_execute_code(&catalog, request.arguments, context).await;
        }

        if let Some(entry) = catalog.entries.get(name) {
            if !entry.exposure.direct {
                // Return a tool-level error (`is_error: Some(true)`) instead of a JSON-RPC
                // protocol error so MCP clients surface the self-correction hint to the LLM.
                let msg = non_direct_tool_message(&self.config, entry);
                return Ok(CallToolResult::error(vec![ContentBlock::text(msg)]).into());
            }
            return self.inner.call_tool(request, context).await;
        }

        self.inner.call_tool(request, context).await
    }

    /// Looks up one visible tool without performing asynchronous catalog construction.
    ///
    /// A cached global catalog provides the most complete answer. Otherwise this applies
    /// context-free exposure to the inner server's `get_tool` implementation and synthesizes
    /// meta-tools. For `PerRequest` and `Keyed`, it cannot reflect a tenant's exact tool set;
    /// synthesized meta-tools consequently have no request-specific bindings.
    fn get_tool(&self, name: &str) -> Option<Tool> {
        if matches!(self.config.catalog_scope, CatalogScope::Global)
            && let Ok(guard) = self.global_catalog.try_read()
            && let Some(cat) = guard.as_ref()
        {
            if name == self.config.meta_tools.search_tool_name {
                return Some(cat.search_meta_tool.clone());
            }
            if name == self.config.meta_tools.execute_tool_name {
                return Some(cat.execute_meta_tool.clone());
            }
            return cat.direct_tools.iter().find(|t| t.name.as_ref() == name).cloned();
        }

        // The synchronous trait method has no RequestContext, so request-scoped catalogs
        // cannot be rebuilt here. Use the same context-free exposure policy instead.
        if name == self.config.meta_tools.search_tool_name {
            return Some(crate::codemode::catalog::build_search_meta_tool(&self.config));
        }
        if name == self.config.meta_tools.execute_tool_name {
            return Some(crate::codemode::catalog::build_execute_meta_tool(&self.config, &[]));
        }

        let tool = self.inner.get_tool(name)?;
        if crate::codemode::catalog::resolve_exposure(&tool, &self.config, self.config.delimiter())
            .direct
        {
            Some(tool)
        } else {
            None
        }
    }

    fn ping(
        &self,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<(), McpError>> + Send + '_ {
        self.inner.ping(context)
    }

    /// Delegates initialization, then applies the same capability/instruction augmentation as
    /// [`ServerHandler::get_info`](https://docs.rs/rmcp/3.13.0/rmcp/handler/server/trait.ServerHandler.html#method.get_info).
    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, McpError> {
        let info = self.inner.initialize(request, context).await?;
        Ok(self.apply_code_mode_info(info))
    }

    /// Delegates protocol negotiation and augments the resulting server information.
    fn negotiate_initialize(
        &self,
        request: &InitializeRequestParams,
    ) -> Result<InitializeResult, McpError> {
        Ok(self.apply_code_mode_info(self.inner.negotiate_initialize(request)?))
    }

    /// Returns the inner server's supported protocol versions unchanged.
    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        self.inner.supported_protocol_versions()
    }

    /// Delegates discovery and augments discovered server information with Code Mode metadata.
    async fn discover(
        &self,
        context: RequestContext<RoleServer>,
    ) -> Result<DiscoverResult, McpError> {
        let result = self.inner.discover(context).await?;
        Ok(self.apply_code_mode_discovery(result))
    }

    fn complete(
        &self,
        request: CompleteRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<CompleteResult, McpError>> + Send + '_ {
        self.inner.complete(request, context)
    }

    #[allow(deprecated)]
    fn set_level(
        &self,
        request: rmcp::model::SetLevelRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<(), McpError>> + Send + '_ {
        self.inner.set_level(request, context)
    }

    fn get_prompt(
        &self,
        request: GetPromptRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<GetPromptResponse, McpError>> + Send + '_ {
        self.inner.get_prompt(request, context)
    }

    fn list_prompts(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListPromptsResult, McpError>> + Send + '_ {
        self.inner.list_prompts(request, context)
    }

    fn list_resources(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListResourcesResult, McpError>> + Send + '_ {
        self.inner.list_resources(request, context)
    }

    fn list_resource_templates(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListResourceTemplatesResult, McpError>> + Send + '_ {
        self.inner.list_resource_templates(request, context)
    }

    fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ReadResourceResponse, McpError>> + Send + '_ {
        self.inner.read_resource(request, context)
    }

    fn accepted_subscription_filter(
        &self,
        requested: &SubscriptionFilter,
    ) -> Option<SubscriptionFilter> {
        self.inner.accepted_subscription_filter(requested)
    }

    fn listen(
        &self,
        context: SubscriptionContext,
    ) -> impl Future<Output = Result<(), McpError>> + Send + '_ {
        self.inner.listen(context)
    }

    #[allow(deprecated)]
    fn subscribe(
        &self,
        request: SubscribeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<(), McpError>> + Send + '_ {
        self.inner.subscribe(request, context)
    }

    #[allow(deprecated)]
    fn unsubscribe(
        &self,
        request: UnsubscribeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<(), McpError>> + Send + '_ {
        self.inner.unsubscribe(request, context)
    }

    fn on_custom_request(
        &self,
        request: CustomRequest,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<CustomResult, McpError>> + Send + '_ {
        self.inner.on_custom_request(request, context)
    }

    fn on_cancelled(
        &self,
        notification: CancelledNotificationParam,
        context: NotificationContext<RoleServer>,
    ) -> impl Future<Output = ()> + Send + '_ {
        self.inner.on_cancelled(notification, context)
    }

    fn on_progress(
        &self,
        notification: ProgressNotificationParam,
        context: NotificationContext<RoleServer>,
    ) -> impl Future<Output = ()> + Send + '_ {
        self.inner.on_progress(notification, context)
    }

    fn on_initialized(
        &self,
        context: NotificationContext<RoleServer>,
    ) -> impl Future<Output = ()> + Send + '_ {
        self.inner.on_initialized(context)
    }

    fn on_roots_list_changed(
        &self,
        context: NotificationContext<RoleServer>,
    ) -> impl Future<Output = ()> + Send + '_ {
        self.inner.on_roots_list_changed(context)
    }

    fn on_custom_notification(
        &self,
        notification: CustomNotification,
        context: NotificationContext<RoleServer>,
    ) -> impl Future<Output = ()> + Send + '_ {
        self.inner.on_custom_notification(notification, context)
    }

    /// Forwards task-state lookup to the inner server unchanged.
    fn get_task(
        &self,
        request: GetTaskParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<GetTaskResult, McpError>> + Send + '_ {
        self.inner.get_task(request, context)
    }

    fn update_task(
        &self,
        request: UpdateTaskParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<(), McpError>> + Send + '_ {
        self.inner.update_task(request, context)
    }

    fn cancel_task(
        &self,
        request: CancelTaskParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<(), McpError>> + Send + '_ {
        self.inner.cancel_task(request, context)
    }

    fn list_skills(
        &self,
        request: Option<PaginatedRequestParams>,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListSkillsResult, McpError>> + Send + '_ {
        self.inner.list_skills(request, context)
    }

    fn get_skill(
        &self,
        request: GetSkillRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<GetSkillResult, McpError>> + Send + '_ {
        self.inner.get_skill(request, context)
    }

    fn read_resource_directory(
        &self,
        request: ReadResourceDirectoryRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ReadResourceDirectoryResult, McpError>> + Send + '_ {
        self.inner.read_resource_directory(request, context)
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

    #[cfg(any())]
    #[test]
    fn code_mode_message_omits_search_without_the_feature() {
        let msg =
            non_direct_tool_message(&CodeModeConfig::default(), &entry(Exposure::CODE_MODE_ONLY));

        assert!(!msg.contains("search_tools"));
        assert!(msg.contains("await tools.system.secret(args)"));
        assert!(msg.contains("execute_code"));
    }
}
