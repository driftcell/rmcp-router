#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(rustdoc::private_intra_doc_links)]
#![deny(rustdoc::bare_urls)]
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Axum-style hierarchical namespace routing, zero-clone borrowed state, typed middleware,
//! first-class exposure policies, and optional built-in Code Mode for [`rmcp`].
//!
//! `rmcp-router` lets you compose large MCP servers out of small, testable modules instead of
//! registering flat `service.domain.action` names in one monolithic `impl` block.
//!
//! # Quick Start
//!
//! Define standalone tool handlers with `#[tool_fn]` (borrowing `&S` directly without
//! requiring `S: Clone`), group them with [`McpRouter::nest`], bind scoped state via
//! [`McpRouter::with_state`], and compile into a ready-to-serve [`McpServer`]:
//!
//! ```rust
//! # #[cfg(feature = "macros")]
//! # fn main() -> Result<(), rmcp_router::RouterError> {
//! use rmcp::handler::server::wrapper::{Json, Parameters};
//! use rmcp::model::ToolAnnotations;
//! use rmcp_router::{McpRouter, tool, tool_fn, tools};
//! use schemars::JsonSchema;
//! use serde::{Deserialize, Serialize};
//!
//! struct RepoState {
//!     org: String,
//! }
//!
//! #[derive(Deserialize, JsonSchema)]
//! struct GetPrInput {
//!     number: u64,
//! }
//!
//! #[derive(Serialize, JsonSchema)]
//! struct PrSummary {
//!     url: String,
//! }
//!
//! /// Fetch a pull request by number.
//! #[tool_fn(name = "get", annotations(read_only_hint = true))]
//! async fn get_pr(state: &RepoState, Parameters(input): Parameters<GetPrInput>) -> Json<PrSummary> {
//!     Json(PrSummary {
//!         url: format!("https://github.com/{}/repo/pull/{}", state.org, input.number),
//!     })
//! }
//!
//! /// List open pull requests.
//! #[tool_fn(name = "list", annotations(read_only_hint = true))]
//! async fn list_prs(state: &RepoState) -> String {
//!     format!("open PRs for {}", state.org)
//! }
//!
//! let pr_router = McpRouter::new()
//!     .summary("Pull request workflows")
//!     .annotations(ToolAnnotations::new().read_only(true))
//!     .tools(tools![get_pr, list_prs])
//!     .with_state(RepoState { org: "driftcell".into() });
//!
//! let server = McpRouter::new()
//!     .nest("github.pr", pr_router)
//!     .try_into_server()?;
//!
//! assert_eq!(server.manifest().routes.len(), 2);
//! assert_eq!(server.manifest().routes[0].path, "github.pr.get");
//! assert_eq!(server.manifest().routes[1].path, "github.pr.list");
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "macros"))]
//! # fn main() {}
//! ```
//!
//! # Architecture Overview
//!
//! - **Hierarchical routing ([`McpRouter`])**: organize tools with [`McpRouter::tool`],
//!   [`McpRouter::tools`], [`McpRouter::route`], [`McpRouter::nest`], [`McpRouter::merge`],
//!   [`McpRouter::nest_tool_router`], and longest-prefix [`McpRouter::fallback`].
//! - **Zero-clone borrowed state & [`State`]**: bind per-domain state via
//!   [`McpRouter::with_state`] or project slices via [`McpRouter::map_state`]. Handlers marked
//!   with `#[tool_fn]` can borrow `state: &S` directly without `S: Clone`, while [`State<S>`]
//!   supports owned extraction when needed.
//! - **Typed middleware ([`middleware`])**: wrap routes and fallbacks with
//!   [`middleware::from_fn`] or [`middleware::from_fn_with_state`] and [`middleware::Next`]
//!   without manual `Box::pin` boilerplate.
//! - **First-class [`Exposure`]**: declare orthogonal `direct`, `search`, and `code_mode`
//!   visibility on `#[tool_fn(exposure = ...)]` or router subtrees ([`McpRouter::exposure`])
//!   without polluting MCP wire `Tool._meta`.
//! - **Two-tier group metadata & introspection ([`RouterManifest`])**: separate concise
//!   [`McpRouter::summary`] (for `ServerConfig::instructions` and parent browse rows) from
//!   detailed [`McpRouter::description`] (shown when drilling into a group).
//! - **Built-in Code Mode (`codemode` / `codemode-core`)**: compile any [`McpServer`] into a
//!   progressive-disclosure server with BM25F + optional dense vector/reranker hybrid search,
//!   TypeScript `.d.ts` generation, Askama templates, and sandboxed QuickJS execution.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | :---: | --- |
//! | `macros` | **yes** | Re-exports `#[tool_fn]`, `tool!`, and `tools!` from `rmcp-router-macros`. |
//! | `codemode-core` | no | Pure-Rust Code Mode core: BM25F + hybrid/vector search traits, grouped browsing, `.d.ts` generation, Askama templates, and pluggable `CodeExecutor` (no C toolchain or `rquickjs`). |
//! | `quickjs` | no | Enables `codemode-core` plus the default sandboxed `QuickJsExecutor` (`rquickjs`). |
//! | `codemode` | no | Convenience bundle enabling `codemode-core` + `quickjs`. |
//! | `search-zh` | no | Enables `codemode-core` plus Jieba Chinese segmentation (`jieba-rs`) for Han text in BM25F search (usable with custom executors without `rquickjs`). |
//! | `codemode-zh` | no | Convenience bundle enabling `codemode` + `search-zh`. |
//! | `local` | no | Enables `!Send` handlers and state via `rmcp/local` (composable with `codemode` and `codemode-zh`). |
//! | `tracing` | no | Emits structured `tracing` events for tool dispatch, `search_tools`, browse, and `execute_code` outcomes (zero overhead when disabled). |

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

    /// Verifies the basic `#[tool_fn]` + `tool!` example compiles.
    ///
    /// ```rust
    /// use rmcp::handler::server::wrapper::Parameters;
    /// use rmcp_router::{McpRouter, tool, tool_fn};
    /// use schemars::JsonSchema;
    /// use serde::Deserialize;
    ///
    /// #[derive(Deserialize, JsonSchema)]
    /// struct GreetInput {
    ///     name: String,
    /// }
    ///
    /// /// Greet a user by name.
    /// #[tool_fn(annotations(read_only_hint = true, idempotent_hint = true))]
    /// async fn greet(Parameters(input): Parameters<GreetInput>) -> String {
    ///     format!("Hello, {}!", input.name)
    /// }
    ///
    /// let router = McpRouter::<()>::new().tool(tool!(greet));
    /// assert_eq!(router.manifest().routes.len(), 1);
    /// ```
    pub struct MacroBasicExample;

    /// Verifies the stateful `#[tool_fn]` example with `Json<T>`, `exposure`, and `search_keywords` compiles.
    ///
    /// ```rust
    /// use rmcp::handler::server::wrapper::{Json, Parameters};
    /// use rmcp_router::{McpRouter, tool, tool_fn};
    /// use schemars::JsonSchema;
    /// use serde::{Deserialize, Serialize};
    ///
    /// struct AppState {
    ///     org: String,
    /// }
    ///
    /// #[derive(Deserialize, JsonSchema)]
    /// struct CreateIssueInput {
    ///     title: String,
    /// }
    ///
    /// #[derive(Serialize, JsonSchema)]
    /// struct IssueOutput {
    ///     url: String,
    /// }
    ///
    /// /// Create a new issue in the configured organization.
    /// #[tool_fn(
    ///     name = "create",
    ///     title = "Create Issue",
    ///     annotations(read_only_hint = false, destructive_hint = false),
    ///     exposure = "code_mode_only",
    ///     search_keywords = ["bug", "ticket", "issue tracker"],
    /// )]
    /// async fn create_issue(
    ///     state: &AppState,
    ///     Parameters(input): Parameters<CreateIssueInput>,
    /// ) -> Json<IssueOutput> {
    ///     Json(IssueOutput {
    ///         url: format!("https://example.com/{}/issues?title={}", state.org, input.title),
    ///     })
    /// }
    ///
    /// let router = McpRouter::new()
    ///     .nest("issues", McpRouter::new().tool(tool!(create_issue)))
    ///     .with_state::<()>(AppState { org: "driftcell".into() });
    /// assert_eq!(router.manifest().routes[0].path, "issues.create");
    /// ```
    pub struct MacroStatefulExample;

    /// Verifies the `tool!` and `tools!` examples compile.
    ///
    /// ```rust
    /// use rmcp_router::{McpRouter, tool, tool_fn, tools};
    ///
    /// #[tool_fn]
    /// async fn list() -> String {
    ///     "[]".into()
    /// }
    ///
    /// #[tool_fn(name = "get")]
    /// async fn get_item() -> String {
    ///     "{}".into()
    /// }
    ///
    /// let router = McpRouter::<()>::new()
    ///     .summary("Item operations")
    ///     .tools(tools![list, get_item])
    ///     .route("health.check", tool!(list));
    /// assert_eq!(router.manifest().routes.len(), 3);
    /// ```
    pub struct MacroToolsExample;
}
