use std::sync::Arc;

use rmcp::{
    ErrorData as McpError, RoleServer, ServerHandler,
    handler::server::{
        router::tool::ToolRouter,
        tool::{DynCallToolHandler, ToolCallContext},
    },
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorCode,
        ListToolsResult, PaginatedRequestParams, ServerConfig, Tool,
    },
    service::{MaybeSend, MaybeSendFuture, RequestContext},
};

use crate::RouterManifest;

// Match rmcp's private argument-error conversion in `ToolRouter::call`, including its message prefix check.
const TOOL_ARGUMENT_DESERIALIZATION_ERROR_PREFIX: &str = "failed to deserialize parameters:";

fn into_tool_argument_error(
    result: Result<CallToolResponse, McpError>,
) -> Result<CallToolResponse, McpError> {
    match result {
        Err(err)
            if err.code == ErrorCode::INVALID_PARAMS
                && err.message.starts_with(TOOL_ARGUMENT_DESERIALIZATION_ERROR_PREFIX) =>
        {
            Ok(CallToolResult::error(vec![ContentBlock::text(err.message)]).into())
        }
        other => other,
    }
}

pub(crate) struct ScopedFallback<S> {
    pub(crate) prefix: String,
    pub(crate) prefix_with_sep: String,
    pub(crate) handler: Arc<DynCallToolHandler<S>>,
}

impl<S> Clone for ScopedFallback<S> {
    fn clone(&self) -> Self {
        Self {
            prefix: self.prefix.clone(),
            prefix_with_sep: self.prefix_with_sep.clone(),
            handler: Arc::clone(&self.handler),
        }
    }
}

/// A ready-to-serve [`ServerHandler`] produced by [`crate::McpRouter::into_server`] or
/// [`crate::McpRouter::into_server_with_state`].
///
/// Cloning `McpServer` is O(1) via internal [`Arc`] handles, making it cheap for
/// `StreamableHttpService` session factories.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use rmcp::ServerHandler;
/// use rmcp::model::{JsonObject, Tool};
/// use rmcp_router::McpRouter;
///
/// let ping = Tool::new("ping", "Health check", Arc::new(JsonObject::new()));
/// let server = McpRouter::new()
///     .route("system.ping", (ping, || async { "pong".to_string() }))
///     .try_into_server()?;
///
/// assert!(server.get_tool("system.ping").is_some());
/// assert_eq!(server.manifest().routes.len(), 1);
/// # Ok::<(), rmcp_router::RouterError>(())
/// ```
pub struct McpServer<S = ()> {
    pub(crate) router: Arc<ToolRouter<S>>,
    pub(crate) state: Arc<S>,
    pub(crate) config: ServerConfig,
    pub(crate) base_instructions: Option<String>,
    pub(crate) inject_instructions: bool,
    pub(crate) manifest: Arc<RouterManifest>,
    pub(crate) scoped_fallbacks: Arc<[ScopedFallback<S>]>,
    pub(crate) root_fallback: Option<Arc<DynCallToolHandler<S>>>,
    pub(crate) l0_instructions_injected: bool,
}

impl<S> Clone for McpServer<S> {
    fn clone(&self) -> Self {
        Self {
            router: Arc::clone(&self.router),
            state: Arc::clone(&self.state),
            config: self.config.clone(),
            base_instructions: self.base_instructions.clone(),
            inject_instructions: self.inject_instructions,
            manifest: Arc::clone(&self.manifest),
            scoped_fallbacks: Arc::clone(&self.scoped_fallbacks),
            root_fallback: self.root_fallback.as_ref().map(Arc::clone),
            l0_instructions_injected: self.l0_instructions_injected,
        }
    }
}

impl<S> McpServer<S> {
    /// Returns a reference to the underlying compiled [`ToolRouter`].
    pub fn tool_router(&self) -> &ToolRouter<S> {
        &self.router
    }

    /// Returns the server configuration returned by [`ServerHandler::get_info`].
    pub fn server_config(&self) -> &ServerConfig {
        &self.config
    }

    /// Returns the read-only [`RouterManifest`] captured when this server was built.
    pub fn manifest(&self) -> &RouterManifest {
        &self.manifest
    }

    /// Starts a [`crate::codemode::CodeModeBuilder`] wrapping this server.
    ///
    /// Automatically preserves the router's `inject_instructions` preference and replaces any
    /// plain-MCP group overview with Code Mode's `search_tools`-aware overview once.
    ///
    /// Note that middleware attached via [`crate::McpRouter::layer`] wraps underlying business
    /// tools; to also wrap `search_tools` and `execute_code`, attach middleware via
    /// [`crate::codemode::CodeModeBuilder::layer`].
    #[cfg(feature = "codemode-core")]
    #[cfg_attr(docsrs, doc(cfg(feature = "codemode-core")))]
    #[must_use]
    pub fn codemode(self) -> crate::codemode::CodeModeBuilder<S> {
        crate::codemode::CodeMode::builder(self)
    }

    /// Wraps this server in a [`crate::codemode::CodeMode`] handler with default configuration,
    /// validating the catalog synchronously.
    ///
    /// # Panics
    /// Panics if catalog validation fails.
    #[cfg(feature = "codemode-core")]
    #[cfg_attr(docsrs, doc(cfg(feature = "codemode-core")))]
    #[must_use]
    pub fn into_codemode(self) -> crate::codemode::CodeMode<S>
    where
        S: MaybeSend + Sync + 'static,
    {
        self.try_into_codemode().unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Fallible variant of [`Self::into_codemode`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::codemode::CodeModeError::Validation`] if the compiled catalog contains
    /// structural errors (such as identifier collisions, unreachable exposure, or dangling
    /// `$ref` pointers).
    #[cfg(feature = "codemode-core")]
    #[cfg_attr(docsrs, doc(cfg(feature = "codemode-core")))]
    pub fn try_into_codemode(
        self,
    ) -> Result<crate::codemode::CodeMode<S>, crate::codemode::CodeModeError>
    where
        S: MaybeSend + Sync + 'static,
    {
        self.codemode().try_build()
    }

    fn resolve_fallback(&self, tool_name: &str) -> Option<&Arc<DynCallToolHandler<S>>> {
        for scoped in self.scoped_fallbacks.iter() {
            if tool_name == scoped.prefix || tool_name.starts_with(&scoped.prefix_with_sep) {
                return Some(&scoped.handler);
            }
        }
        self.root_fallback.as_ref()
    }
}

impl<S> ServerHandler for McpServer<S>
where
    S: MaybeSend + Sync + 'static,
{
    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        #[cfg(feature = "tracing")]
        let tool_name = request.name.clone();
        let ctx = ToolCallContext::new(self.state.as_ref(), request, context);
        let route_registered = self.router.get(ctx.name()).is_some();
        if !route_registered && let Some(fallback) = self.resolve_fallback(ctx.name()) {
            #[cfg(feature = "tracing")]
            tracing::debug!(target: "rmcp_router::server", tool = "<unregistered>", fallback = true, route_registered, "dispatching tool to fallback");
            let res = into_tool_argument_error((fallback)(ctx).await);
            #[cfg(feature = "tracing")]
            if let Err(ref err) = res {
                tracing::warn!(target: "rmcp_router::server", tool = "<unregistered>", fallback = true, route_registered, error_code = err.code.0, "fallback tool call failed");
            }
            return res;
        }
        #[cfg(feature = "tracing")]
        let logged_tool_name = if route_registered { tool_name.as_ref() } else { "<unregistered>" };
        #[cfg(feature = "tracing")]
        tracing::debug!(target: "rmcp_router::server", tool = logged_tool_name, fallback = false, route_registered, "dispatching tool");
        let res = self.router.call(ctx).await;
        #[cfg(feature = "tracing")]
        if let Err(ref err) = res {
            tracing::warn!(target: "rmcp_router::server", tool = logged_tool_name, route_registered, error_code = err.code.0, "tool call failed");
        }
        res
    }

    fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<ListToolsResult, McpError>> + MaybeSendFuture + '_ {
        std::future::ready(Ok(ListToolsResult {
            tools: self.router.list_all(),
            ..Default::default()
        }))
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.router.get(name).cloned()
    }

    fn get_info(&self) -> ServerConfig {
        self.config.clone()
    }
}
