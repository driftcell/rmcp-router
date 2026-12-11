use std::sync::Arc;

use rmcp::{
    ErrorData as McpError, RoleServer, ServerHandler,
    handler::server::{router::tool::ToolRouter, tool::ToolCallContext},
    model::{
        CallToolRequestParams, CallToolResponse, ListToolsResult, PaginatedRequestParams,
        ServerConfig, Tool,
    },
    service::{MaybeSend, MaybeSendFuture, RequestContext},
};

use crate::RouterManifest;

/// A ready-to-serve [`ServerHandler`] produced by [`crate::McpRouter::into_server`].
///
/// Cloning `McpServer` is O(1) via internal [`Arc`] handles, making it cheap for
/// `StreamableHttpService` session factories.
pub struct McpServer<S = ()> {
    pub(crate) router: Arc<ToolRouter<S>>,
    pub(crate) state: Arc<S>,
    pub(crate) config: ServerConfig,
    pub(crate) manifest: Arc<RouterManifest>,
}

impl<S> Clone for McpServer<S> {
    fn clone(&self) -> Self {
        Self {
            router: Arc::clone(&self.router),
            state: Arc::clone(&self.state),
            config: self.config.clone(),
            manifest: Arc::clone(&self.manifest),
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
}

impl<S> ServerHandler for McpServer<S>
where
    S: MaybeSend + Sync + 'static,
{
    fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> impl Future<Output = Result<CallToolResponse, McpError>> + MaybeSendFuture + '_ {
        let ctx = ToolCallContext::new(self.state.as_ref(), request, context);
        self.router.call(ctx)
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
