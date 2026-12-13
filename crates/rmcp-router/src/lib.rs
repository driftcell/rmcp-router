#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(rustdoc::private_intra_doc_links)]
#![deny(rustdoc::bare_urls)]
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Axum-style hierarchical namespace routing, scoped state, typed middleware,
//! first-class exposure policies, and optional built-in Code Mode for [`rmcp`].
//!
//! # Core capabilities (always enabled, zero heavy dependencies)
//!
//! - **Hierarchical routing ([`McpRouter`])**: organize tools with `.nest()`, `.merge()`,
//!   `.route()`, `.nest_tool_router()`, and `.fallback()` (with longest-prefix namespace fallback
//!   matching) instead of hardcoding flat `a.b.c` names.
//! - **Zero-clone borrowed state & scoped [`State`]**: bind per-domain state via
//!   [`McpRouter::with_state`] or borrow slices via [`McpRouter::map_state`], and take `state: &S`
//!   directly in `#[tool_fn]` handlers without requiring `S: Clone`.
//! - **Typed middleware ([`middleware`])**: wrap routes with Axum-style [`middleware::from_fn`] or
//!   [`middleware::from_fn_with_state`] and [`middleware::Next`] for both stateful and stateless
//!   routers without manual `Box::pin`.
//! - **Standalone handler macros (`macros` feature, default)**: write plain `fn` / `async fn`
//!   handlers with `#[tool_fn]` and register them with `tool!(my_fn)`.
//! - **First-class [`Exposure`]**: declare visibility policies on `#[tool_fn(exposure = ...)]`
//!   and router subtrees ([`McpRouter::exposure`]) without polluting MCP wire `Tool._meta`.
//! - **Two-tier group metadata & introspection ([`RouterManifest`])**: separate concise
//!   [`McpRouter::summary`] (for `instructions` and parent browse lists) from detailed
//!   [`McpRouter::description`] (shown when entering a group).
//!
//! # Optional Code Mode (`codemode` / `codemode-core` / `search-zh` / `codemode-zh` features)
//!
//! Enable `codemode` to compile an [`McpServer`] into a self-contained progressive-disclosure
//! server (`search_tools` with BM25F + grouped browsing, TypeScript `.d.ts` generation, Askama
//! templates, and sandboxed `rquickjs` `execute_code`) with zero external Code Mode crate
//! dependencies. Enable `search-zh` (or the `codemode-zh` bundle) to add Jieba Chinese
//! segmentation, including on `codemode-core` with custom executors and no `rquickjs` dependency.
//!
//! For semantic tool discovery, plug any embedding or cross-encoder reranking backend into
//! `CodeModeBuilder` via `codemode::Embedder`, `codemode::Reranker`, and
//! `codemode::HybridSearchConfig`, then finalize with `CodeModeBuilder::try_build_async`.

/// Router validation and compilation error types.
pub mod error;
/// First-class tool exposure policies and route specification adapters.
pub mod exposure;
/// Read-only router manifest introspection types.
pub mod manifest;
pub mod middleware;
/// Hierarchical MCP tool router and builder APIs.
pub mod router;
/// Ready-to-serve [`rmcp::ServerHandler`] implementation.
pub mod server;
/// Scoped state extractor for standalone tool handlers.
pub mod state;

#[cfg(feature = "codemode-core")]
#[cfg_attr(docsrs, doc(cfg(feature = "codemode-core")))]
pub mod codemode;

pub use error::RouterError;
pub use exposure::{
    Exposure, IntoRouterRoute, NormalizedRouteAdapter, RmcpRouteAdapter, RouterRoute, ToolSpec,
    ToolSpecAdapter,
};
pub use manifest::{GroupInfo, RouteInfo, RouterManifest};
pub use middleware::{BoxFuture, MiddlewareFn, MiddlewareFnWithState, Next};
pub use router::{ConflictPolicy, McpRouter, Separator};
pub use server::McpServer;
pub use state::State;

#[cfg(feature = "macros")]
#[cfg_attr(docsrs, doc(cfg(feature = "macros")))]
pub use rmcp_router_macros::{tool, tool_fn, tools};

#[cfg(all(doctest, feature = "macros"))]
mod macro_compile_fail_tests {
    /// Rejects an invalid `exposure` value at compile time.
    ///
    /// ```compile_fail
    /// use rmcp_router::tool_fn;
    ///
    /// #[tool_fn(exposure = "invalid_mode")]
    /// async fn ping() -> String {
    ///     "pong".into()
    /// }
    /// ```
    pub struct InvalidExposure;

    /// Rejects `self` receiver methods on `#[tool_fn]`.
    ///
    /// ```compile_fail
    /// use rmcp_router::tool_fn;
    ///
    /// struct Svc;
    /// impl Svc {
    ///     #[tool_fn]
    ///     async fn ping(&self) -> String {
    ///         "pong".into()
    ///     }
    /// }
    /// ```
    pub struct RejectsSelfReceiver;

    /// Rejects specifying both `output` and `output_schema`.
    ///
    /// ```compile_fail
    /// use rmcp_router::tool_fn;
    /// use schemars::JsonSchema;
    /// use serde::Serialize;
    ///
    /// #[derive(Serialize, JsonSchema)]
    /// struct Out { ok: bool }
    ///
    /// #[tool_fn(output = Out, output_schema = rmcp::handler::server::tool::schema_for_output::<Out>())]
    /// async fn ping() -> String {
    ///     "pong".into()
    /// }
    /// ```
    pub struct RejectsOutputAndOutputSchema;
}
