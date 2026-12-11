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
pub use runtime::{
    CodeExecutor, ConsoleLevel, ExecuteCodeParams, ExecuteOutput, QuickJsExecutor, ToolBinding,
    ToolInvokeError, ToolInvoker,
    preprocess::{preprocess_code, strip_markdown_fence},
};
pub use schema::{TsGenOptions, generate_dts, sanitize_identifier};
pub use search::{Bm25fSearcher, IndexedTool, SearchHit, SearchQuery, Tokenizer, ToolSearcher};

use crate::{McpRouter, RouterError, Separator};

impl McpRouter<()> {
    /// Compiles this stateless router into a built-in [`CodeMode`] server.
    ///
    /// Automatically reads all group summaries/descriptions from [`Self::summary`] /
    /// [`Self::description`] and all resolved per-tool/per-group [`Exposure`] policies from
    /// [`crate::RouterManifest`], coordinates `inject_instructions` so group overviews are
    /// never duplicated, and validates the compiled catalog synchronously.
    ///
    /// Requires [`Separator::Dot`] so tool paths map 1:1 to `tools.<group>.<action>` in
    /// the JavaScript sandbox.
    ///
    /// # Panics
    /// Panics if the separator is not [`Separator::Dot`], route validation fails, or
    /// Code Mode catalog validation fails.
    pub fn into_codemode(self) -> CodeMode {
        self.try_into_codemode().unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Fallible variant of [`Self::into_codemode`].
    pub fn try_into_codemode(self) -> Result<CodeMode, RouterError> {
        self.try_into_codemode_with(|b| b)
    }

    /// Compiles this stateless router into a [`CodeMode`] server with custom
    /// [`CodeModeBuilder`] configuration, validating the compiled catalog immediately.
    ///
    /// Automatically suppresses the inner router's own group-list injection so `CodeMode`
    /// injects the top-level group overview at most once (honoring [`Self::inject_instructions`]
    /// as the initial default for [`CodeModeBuilder::inject_instructions`]).
    pub fn try_into_codemode_with(
        mut self,
        configure: impl FnOnce(CodeModeBuilder) -> CodeModeBuilder,
    ) -> Result<CodeMode, RouterError> {
        if self.config.separator != Separator::Dot {
            return Err(RouterError::IncompatibleSeparatorForCodeMode {
                found: self.config.separator.as_str(),
            });
        }

        let router_inject = self.config.inject_instructions;
        self.config.inject_instructions = false;

        let server = self.try_into_server()?;
        let code_mode =
            configure(CodeMode::builder(server).inject_instructions(router_inject)).build();
        if !code_mode.catalog().validation_errors.is_empty() {
            return Err(RouterError::CodeModeValidation {
                errors: code_mode.catalog().validation_errors.clone(),
            });
        }
        Ok(code_mode)
    }
}
