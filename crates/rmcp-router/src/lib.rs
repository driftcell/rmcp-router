#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(rustdoc::private_intra_doc_links)]
#![deny(rustdoc::bare_urls)]
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Axum-style hierarchical namespace routing, scoped state, first-class exposure policies,
//! and optional built-in Code Mode for [`rmcp`].
//!
//! # Core capabilities (always enabled, zero heavy dependencies)
//!
//! - **Hierarchical routing ([`McpRouter`])**: organize tools with `.nest()`, `.merge()`,
//!   `.route()`, and `.nest_tool_router()` instead of hardcoding flat `a.b.c` names.
//! - **Scoped state ([`State`])**: bind per-domain state via [`McpRouter::with_state`] or borrow
//!   slices of a shared `AppState` via [`McpRouter::map_state`].
//! - **Standalone handler macros (`macros` feature, default)**: write plain `fn` / `async fn`
//!   handlers with `#[tool_fn]` and register them with `tool!(my_fn)`.
//! - **First-class [`Exposure`]**: declare visibility policies on `#[tool_fn(exposure = ...)]`
//!   and router subtrees ([`McpRouter::exposure`]) without polluting MCP wire `Tool._meta`.
//! - **Read-only introspection ([`RouterManifest`])**: inspect groups, counts, resolved exposures,
//!   and flattened tool definitions via [`McpRouter::manifest`] or [`McpServer::manifest`].
//!
//! # Optional Code Mode (`codemode` / `codemode-zh` features)
//!
//! Enable `codemode` to compile an [`McpRouter<()>`] into a self-contained progressive-disclosure
//! server (`search_tools` with BM25F + grouped browsing, TypeScript `.d.ts` generation, Askama
//! templates, and sandboxed `rquickjs` `execute_code`) with zero external Code Mode crate
//! dependencies. Enable `codemode-zh` to add Jieba Chinese segmentation.

/// Router validation and compilation error types.
pub mod error;
/// First-class tool exposure policies and route specification adapters.
pub mod exposure;
/// Read-only router manifest introspection types.
pub mod manifest;
/// Hierarchical MCP tool router and builder APIs.
pub mod router;
/// Ready-to-serve [`rmcp::ServerHandler`] implementation.
pub mod server;
/// Scoped state extractor for standalone tool handlers.
pub mod state;

#[cfg(feature = "codemode")]
#[cfg_attr(docsrs, doc(cfg(feature = "codemode")))]
pub mod codemode;

pub use error::RouterError;
pub use exposure::{Exposure, IntoRouterRoute, RmcpRouteAdapter, ToolSpec, ToolSpecAdapter};
pub use manifest::{GroupInfo, RouteInfo, RouterManifest};
pub use router::{ConflictPolicy, McpRouter, Separator};
pub use server::McpServer;
pub use state::State;

#[cfg(feature = "macros")]
#[cfg_attr(docsrs, doc(cfg(feature = "macros")))]
pub use rmcp_router_macros::{tool, tool_fn};
