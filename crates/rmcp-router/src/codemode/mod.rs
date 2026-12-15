//! Built-in Code Mode runtime: BM25F and optional two-stage hybrid (vector + reranker) tool
//! search, grouped progressive-disclosure browsing, TypeScript `.d.ts` generation, Askama
//! templates, and sandboxed `rquickjs` execution.
//!
//! Enabled via `codemode` (or `codemode-core` for custom executors without `rquickjs`, plus
//! optional `search-zh` / `codemode-zh` for Jieba Chinese segmentation). Compiles its [`Catalog`]
//! from [`crate::RouterManifest`] so [`crate::Exposure`], group summaries, and group
//! descriptions flow directly from [`crate::McpRouter`] without polluting `Tool._meta`.
//!
//! # Quick Start
//!
//! ```rust
//! use std::sync::Arc;
//! use std::time::Duration;
//! use rmcp::model::{JsonObject, Tool};
//! use rmcp_router::McpRouter;
//! use rmcp_router::codemode::{CodeModeError, ExecutionConfig};
//!
//! let list_tool = Tool::new("list", "List open pull requests", Arc::new(JsonObject::new()));
//! let pr = McpRouter::<()>::new()
//!     .summary("Pull request workflows")
//!     .route("list", (list_tool, || async { "[]".to_string() }));
//!
//! let codemode = McpRouter::new()
//!     .nest("github.pr", pr)
//!     .try_into_server()?
//!     .codemode()
//!     .execution(ExecutionConfig::builder().timeout(Duration::from_secs(5)).build())
//!     .try_build()?;
//!
//! assert!(codemode.render_dts().contains("namespace github"));
//! # Ok::<(), CodeModeError>(())
//! ```

pub mod browse;
pub mod catalog;
pub mod config;
pub mod error;
pub mod handler;
pub mod render;
pub mod runtime;
pub mod schema;
pub mod search;

pub use catalog::{Catalog, CatalogEntry, ValidationReport};
pub use config::{
    Bm25fWeights, Bm25fWeightsBuilder, CodeModeConfig, CodeModeConfigBuilder, DEFAULT_STOP_WORDS,
    DEFAULT_ZH_STOP_WORDS, ExecutionConfig, ExecutionConfigBuilder, Exposure, MetaToolsConfig,
    MetaToolsConfigBuilder, RenderConfig, RenderConfigBuilder, SearchConfig, SearchConfigBuilder,
    SearchFormat,
};
pub use error::{CodeModeError, ExecutionErrorKind, ValidationError};
pub use handler::{CodeMode, CodeModeBuilder};
pub use render::{AskamaRenderer, OutputRenderer, PlainTextRenderer};
#[cfg(feature = "quickjs")]
#[cfg_attr(docsrs, doc(cfg(feature = "quickjs")))]
pub use runtime::QuickJsExecutor;
pub use runtime::{
    CodeExecutor, ConsoleEntry, ConsoleLevel, ExecuteCodeParams, ExecuteError, ExecuteOutput,
    LogsOmission, OutputOmission, ToolBinding, ToolInvokeError, ToolInvoker,
    preprocess::{preprocess_code, strip_markdown_fence},
};
pub use schema::{TsGenOptions, generate_dts, sanitize_identifier};
pub use search::{
    AsyncToolSearcher, Bm25fSearcher, EmbedPurpose, Embedder, HybridSearchConfig,
    HybridSearchConfigBuilder, HybridSearcher, IndexedTool, RecallMode, RerankResult, Reranker,
    SearchHit, SearchOutcome, SearchQuery, SyncToolSearcherAdapter, Tokenizer, ToolSearcher,
    format_tool_document,
};

use rmcp::service::MaybeSend;

use crate::McpRouter;

impl<S> McpRouter<S>
where
    S: MaybeSend + Sync + 'static,
{
    /// Compiles this stateful router into a built-in [`CodeMode<S>`] server with default settings.
    ///
    /// For custom Code Mode configuration, build an [`crate::McpServer`] first and chain
    /// [`crate::McpServer::codemode`]:
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use std::time::Duration;
    /// use rmcp::model::{JsonObject, Tool};
    /// use rmcp_router::McpRouter;
    /// use rmcp_router::codemode::{CodeModeError, ExecutionConfig};
    ///
    /// struct AppState;
    ///
    /// let tool = Tool::new("ping", "Health check", Arc::new(JsonObject::new()));
    /// let router = McpRouter::<AppState>::new()
    ///     .route("system.ping", (tool, || async { "pong".to_string() }));
    /// let exec_cfg = ExecutionConfig::builder().timeout(Duration::from_secs(5)).build();
    ///
    /// let codemode = router
    ///     .try_into_server_with_state(AppState)?
    ///     .codemode()
    ///     .execution(exec_cfg)
    ///     .try_build()?;
    /// # let _ = codemode;
    /// # Ok::<(), CodeModeError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if route validation or Code Mode catalog validation fails. Use
    /// [`Self::try_into_codemode_with_state`] for fallible construction.
    pub fn into_codemode_with_state(self, state: S) -> CodeMode<S> {
        self.try_into_codemode_with_state(state)
            .unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Fallible variant of [`Self::into_codemode_with_state`].
    ///
    /// # Errors
    ///
    /// Returns [`CodeModeError::Router`] if compiling the underlying [`crate::McpServer`] fails,
    /// or [`CodeModeError::Validation`] if the compiled Code Mode catalog has structural errors.
    pub fn try_into_codemode_with_state(self, state: S) -> Result<CodeMode<S>, CodeModeError> {
        self.try_into_server_with_state(state)?.try_into_codemode()
    }
}

impl McpRouter<()> {
    /// Compiles this stateless router into a built-in [`CodeMode`] server with default settings.
    ///
    /// # Panics
    /// Panics if route validation or Code Mode catalog validation fails.
    pub fn into_codemode(self) -> CodeMode {
        self.try_into_codemode().unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Fallible variant of [`Self::into_codemode`].
    ///
    /// # Errors
    ///
    /// Returns [`CodeModeError::Router`] if compiling the underlying [`crate::McpServer`] fails,
    /// or [`CodeModeError::Validation`] if the compiled Code Mode catalog has structural errors.
    pub fn try_into_codemode(self) -> Result<CodeMode, CodeModeError> {
        self.try_into_server()?.try_into_codemode()
    }
}
