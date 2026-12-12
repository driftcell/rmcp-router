//! Built-in Code Mode runtime: BM25F tool search, grouped progressive-disclosure browsing,
//! TypeScript `.d.ts` generation, Askama templates, and sandboxed `rquickjs` execution.
//!
//! Enabled via the `codemode` Cargo feature (plus optional `codemode-zh` for Jieba Chinese
//! segmentation). Compiles its [`Catalog`] synchronously from [`crate::RouterManifest`] so
//! [`crate::Exposure`], group summaries, and group descriptions flow directly from
//! [`crate::McpRouter`] without polluting `Tool._meta`.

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
    Bm25fWeights, CodeModeConfig, CodeModeConfigBuilder, DEFAULT_STOP_WORDS, ExecutionConfig,
    ExecutionConfigBuilder, Exposure, MetaToolsConfig, RenderConfig, SearchConfig,
    SearchConfigBuilder,
};
pub use error::{CodeModeError, ExecutionErrorKind, ValidationError};
pub use handler::{CodeMode, CodeModeBuilder};
pub use render::{AskamaRenderer, OutputRenderer, PlainTextRenderer};
#[cfg(feature = "quickjs")]
#[cfg_attr(docsrs, doc(cfg(feature = "quickjs")))]
pub use runtime::QuickJsExecutor;
pub use runtime::{
    CodeExecutor, ConsoleEntry, ConsoleLevel, ExecuteCodeParams, ExecuteError, ExecuteOutput,
    ToolBinding, ToolInvokeError, ToolInvoker,
    preprocess::{preprocess_code, strip_markdown_fence},
};
pub use schema::{TsGenOptions, generate_dts, sanitize_identifier};
pub use search::{Bm25fSearcher, IndexedTool, SearchHit, SearchQuery, Tokenizer, ToolSearcher};

use crate::{McpRouter, RouterError, Separator};

impl McpRouter<()> {
    /// Compiles this stateless router into a built-in [`CodeMode`] server with default settings.
    ///
    /// For custom Code Mode configuration or stateful `CodeMode<S>`, build an [`crate::McpServer`]
    /// first and chain [`crate::McpServer::codemode`]:
    ///
    /// ```rust,ignore
    /// let codemode = router
    ///     .into_server_with_state(state)
    ///     .codemode()
    ///     .config(cfg)
    ///     .try_build()?;
    /// ```
    ///
    /// # Panics
    /// Panics if the separator is not [`crate::Separator::Dot`], route validation fails, or
    /// Code Mode catalog validation fails.
    pub fn into_codemode(self) -> CodeMode {
        self.try_into_codemode().unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Fallible variant of [`Self::into_codemode`].
    pub fn try_into_codemode(self) -> Result<CodeMode, RouterError> {
        if self.config.separator != Separator::Dot {
            return Err(RouterError::IncompatibleSeparatorForCodeMode {
                found: self.config.separator.as_str(),
            });
        }
        let server = self.try_into_server()?;
        server.try_into_codemode().map_err(|error| match error {
            CodeModeError::Validation(errors) => RouterError::CodeModeValidation { errors },
            other => RouterError::CodeModeBuild { message: other.to_string() },
        })
    }
}
