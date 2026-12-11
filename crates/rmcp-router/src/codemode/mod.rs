//! Built-in Code Mode runtime: BM25F tool search, grouped progressive-disclosure browsing,
//! TypeScript `.d.ts` generation, Askama templates, and sandboxed `rquickjs` execution.
//!
//! Enabled via the `codemode` Cargo feature (plus optional `codemode-zh` for Jieba Chinese
//! segmentation). Consumes [`crate::RouterManifest`] directly so [`crate::Exposure`] and
//! group descriptions flow from [`crate::McpRouter`] without polluting `Tool._meta`.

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
    Bm25fWeights, CatalogScope, CodeModeConfig, CodeModeConfigBuilder, DEFAULT_STOP_WORDS,
    ExecutionConfig, ExecutionConfigBuilder, Exposure, ExposureRule, MetaToolsConfig,
    NamespaceStrategy, RenderConfig, SearchConfig, SearchConfigBuilder,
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

use crate::{McpRouter, McpServer, RouterError, Separator};

impl McpRouter<()> {
    /// Compiles this stateless router into a built-in [`CodeMode<McpServer<()>>`] server.
    ///
    /// Automatically forwards all group descriptions from [`Self::description`] and all
    /// resolved per-tool/per-group [`Exposure`] policies from `#[tool_fn(exposure = ...)]`
    /// and [`Self::exposure`].
    ///
    /// Requires [`Separator::Dot`] so tool paths map 1:1 to `tools.<group>.<action>` in
    /// the JavaScript sandbox.
    ///
    /// # Panics
    /// Panics if the separator is not [`Separator::Dot`] or if route validation fails.
    pub fn into_codemode(self) -> CodeMode<McpServer<()>> {
        self.try_into_codemode().unwrap_or_else(|e| panic!("failed to build CodeMode server: {e}"))
    }

    /// Fallible variant of [`Self::into_codemode`].
    pub fn try_into_codemode(self) -> Result<CodeMode<McpServer<()>>, RouterError> {
        self.try_into_codemode_with(|b| b)
    }

    /// Compiles this stateless router into a [`CodeMode<McpServer<()>>`] with custom
    /// [`CodeModeBuilder`] configuration.
    pub fn try_into_codemode_with(
        self,
        configure: impl FnOnce(CodeModeBuilder<McpServer<()>>) -> CodeModeBuilder<McpServer<()>>,
    ) -> Result<CodeMode<McpServer<()>>, RouterError> {
        if self.config.separator != Separator::Dot {
            return Err(RouterError::IncompatibleSeparatorForCodeMode {
                found: self.config.separator.as_str(),
            });
        }

        let manifest = self.manifest();
        let group_descriptions = self.group_descriptions();
        let server = self.try_into_server()?;

        let mut builder = CodeMode::builder(server);
        for (group, desc) in group_descriptions {
            builder = builder.group_description(group, desc);
        }
        for route in &manifest.routes {
            if let Some(exp) = route.exposure {
                builder = builder.override_exposure(route.path.clone(), exp);
            }
        }

        Ok(configure(builder).build())
    }
}
