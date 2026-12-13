//! Tool discovery with exact lookup, namespace filters, fielded BM25F, and optional two-stage
//! hybrid (vector + reranker) retrieval.
//!
//! This module is available with `codemode-core`. [`CodeMode`](crate::codemode::CodeMode) automatically builds a
//! [`Bm25fSearcher`] (or [`HybridSearcher`] when an [`Embedder`] or [`Reranker`] is configured)
//! for tools whose [`Exposure::search`](crate::Exposure::search) flag is true;
//! the types here are also useful for standalone indexes and custom backends.
//!
//! # Query modes
//!
//! [`SearchQuery`] supports four related retrieval modes:
//!
//! | Input | Behavior |
//! | --- | --- |
//! | Non-empty `tools` list | Exact lookup by original MCP name, full JS path, or JS path without the root. Bypasses keyword/group ranking and reports missing names. |
//! | `query` containing `*` and no whitespace | Group filter such as `github.*` or `github.pr.*`; `*` alone browses all groups. |
//! | `group` with or without a keyword query | Restrict candidates by a case-insensitive group-segment prefix, then browse or rank within it. |
//! | Ordinary non-blank `query` | Ranked by BM25F (or BM25F + dense vector RRF + optional reranker in [`HybridSearcher`]). |
//! | Missing, empty, or whitespace-only `query` | Browse candidates in deterministic JS-path order. |
//!
//! Exact lookup takes precedence over all other modes. Group filters accept an optional root
//! namespace and trailing `.*`. Results are truncated to a limit clamped between one and
//! [`SearchConfig::max_limit`](crate::codemode::SearchConfig::max_limit); [`SearchOutcome::total_matched`]
//! remains the pre-truncation count. Exact and browse hits have score `1.0`; keyword hits use
//! descending relevance score with JS path as the deterministic tie-breaker.
//!
//! The synthesized `search_tools` meta-tool intercepts missing or blank queries before calling
//! this backend. It browses the current catalog hierarchically, automatically expanding small
//! groups and exact tool paths to detailed declarations. Non-empty queries retain the retrieval
//! behavior above.
//!
//! # Standalone example
//!
//! ```rust
//! use std::sync::Arc;
//! use rmcp::model::{JsonObject, Tool};
//! use rmcp_router::codemode::{
//!     Bm25fSearcher, IndexedTool, SearchConfig, SearchQuery, ToolSearcher,
//! };
//!
//! let entry = IndexedTool {
//!     tool: Tool::new(
//!         "github.pr.list",
//!         "List pull requests in a repository",
//!         Arc::new(JsonObject::new()),
//!     ),
//!     js_path: "tools.github.pr.list".into(),
//!     group_segments: vec!["github".into(), "pr".into()],
//!     search_keywords: vec!["merge request".into()],
//! };
//! let searcher = Bm25fSearcher::build(vec![entry], SearchConfig::default(), "tools");
//! let outcome = searcher.search(&SearchQuery {
//!     query: Some("pull request".into()),
//!     ..SearchQuery::default()
//! });
//!
//! assert_eq!(outcome.total_matched, 1);
//! assert_eq!(outcome.hits[0].mcp_name, "github.pr.list");
//! assert!(outcome.hits[0].score > 0.0);
//! ```
//!
//! # Indexed fields and output formats
//!
//! BM25F indexes five weighted fields: MCP name/groups/title, search-only keywords, description, schema property and
//! definition names, and schema descriptions. Defaults and tuning guidance are documented on
//! [`SearchConfig`](crate::codemode::SearchConfig) and [`Bm25fWeights`](crate::codemode::config::Bm25fWeights).
//!
//! The MCP meta-tool can render concise summaries or detailed TypeScript declarations. Search
//! backends return [`SearchOutcome`]; [`OutputRenderer`](crate::codemode::OutputRenderer) and the catalog
//! handle presentation. This separation also lets custom renderers reuse a different backend.
//!
//! # Chinese and Unicode text
//!
//! [`Tokenizer`] applies NFKD normalization, removes combining marks, lowercases text, splits
//! identifiers, and conservatively normalizes English plurals. Without `search-zh`, Han, Kana,
//! and Hangul runs become overlapping bigrams (or one token for a single character). With
//! `search-zh`, Han runs use Jieba search-mode indexing and precise query segmentation; Kana and
//! Hangul retain bigram fallback.
//!
//! ```rust
//! use rmcp_router::codemode::SearchConfig;
//!
//! let config = SearchConfig::builder()
//!     .zh_domain_words(["工作项", "流水线", "合并请求"])
//!     .zh_stop_words(["的", "了", "和"])
//!     .build();
//! let tokenizer = rmcp_router::codemode::Tokenizer::from_config(&config);
//! # let _ = tokenizer;
//! ```
//!
//! The Chinese fields are inert without `search-zh`. A single base Jieba dictionary is shared
//! process-wide, with per-router domain words applied as a lightweight longest-match overlay.
//!
//! # Custom backends and hybrid retrieval
//!
//! - For dense vector recall and/or second-stage reranking, implement [`Embedder`] and/or
//!   [`Reranker`] and register them on [`CodeModeBuilder`](crate::codemode::CodeModeBuilder)
//!   with `.embedder(...)`, `.reranker(...)`, and `.try_build_async().await`.
//! - For a fully custom synchronous backend, implement [`ToolSearcher`] and install it with
//!   [`CodeModeBuilder::searcher`](crate::codemode::CodeModeBuilder::searcher).
//! - For a fully custom asynchronous backend (for example, backed by an external vector database),
//!   implement [`AsyncToolSearcher`] and install it with
//!   [`CodeModeBuilder::async_searcher`](crate::codemode::CodeModeBuilder::async_searcher).

pub mod bm25f;
pub mod hybrid;
pub mod tokenizer;
#[cfg(feature = "search-zh")]
mod zh;

use rmcp::model::Tool;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use bm25f::Bm25fSearcher;
pub use hybrid::{
    EmbedPurpose, Embedder, HybridSearchConfig, HybridSearchConfigBuilder, HybridSearcher,
    RecallMode, RerankResult, Reranker, format_tool_document,
};
pub use tokenizer::Tokenizer;

use crate::codemode::config::SearchFormat;
use crate::codemode::error::CodeModeError;

/// A single tool prepared for indexing by a [`ToolSearcher`] or [`HybridSearcher`].
///
/// Entries passed to [`Bm25fSearcher::build`] should already be searchable. `js_path` includes
/// the root namespace, while `group_segments` excludes both that root and the final function
/// segment; keeping these forms consistent makes exact and group queries predictable.
#[derive(Debug, Clone)]
pub struct IndexedTool {
    /// Original `rmcp::model::Tool` declaration.
    pub tool: Tool,
    /// Sanitized JavaScript/TypeScript path including root namespace (e.g. `"tools.github.pr.create"`).
    pub js_path: String,
    /// Group segments without root namespace or final function name (e.g. `["github", "pr"]`).
    pub group_segments: Vec<String>,
    /// Search-only keywords and aliases indexed independently of `Tool::description` and `Tool::_meta`.
    pub search_keywords: Vec<String>,
}

/// Parameters accepted by the `search_tools` meta-tool.
#[derive(Debug, Default, Clone, Deserialize, Serialize, JsonSchema)]
pub struct SearchToolsParams {
    /// Keyword or semantic search query. Also accepts glob patterns like `"github.pr.*"`.
    /// Non-blank text with no matching tools returns zero hits; omit it or pass whitespace to
    /// hierarchically browse the selected group.
    #[serde(default)]
    pub query: Option<String>,
    /// Restrict search or browsing to a group prefix or glob, e.g. `"github"`, `"github.pr.*"`,
    /// or `"*.pr"`. Trailing globs are normalized to a segment-aware prefix in browse mode.
    #[serde(default)]
    pub group: Option<String>,
    /// Fetch exact tools by MCP name or JS path, bypassing fuzzy ranking.
    #[serde(default)]
    pub tools: Option<Vec<String>>,
    /// Output verbosity for keyword and exact lookup: `"concise"` (default) or `"detailed"`.
    /// Small browse matches automatically use detailed output; larger levels use grouped Markdown.
    #[serde(default)]
    pub format: Option<SearchFormat>,
    /// Maximum number of search results or displayed browse entries. The built-in search backend
    /// clamps search limits to `1..=max_limit`; browse mode uses `browse_max_entries` by default.
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Backend-neutral query passed to [`ToolSearcher::search`] and [`AsyncToolSearcher::search`].
///
/// This is the programmatic counterpart of [`SearchToolsParams`], without presentation options.
/// See the [query-mode table](crate::codemode::search#query-modes) for precedence and examples.
#[derive(Debug, Default, Clone)]
pub struct SearchQuery {
    /// Optional keyword or semantic query string.
    pub query: Option<String>,
    /// Optional group prefix/glob filter.
    pub group: Option<String>,
    /// Optional exact-name list. A non-empty list takes precedence over `query` and `group`.
    pub tools: Option<Vec<String>>,
    /// Optional result limit override.
    pub limit: Option<usize>,
}

/// A single ranked search hit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    /// Original MCP tool name.
    pub mcp_name: String,
    /// Sanitized JS/TS path including root namespace.
    pub js_path: String,
    /// Relevance score. Exact and browse hits use `1.0`; ranked hits use positive BM25F, RRF, or reranker scores.
    pub score: f64,
}

/// Outcome returned by [`ToolSearcher::search`] and [`AsyncToolSearcher::search`].
#[derive(Debug, Clone)]
pub struct SearchOutcome {
    /// Matched tools truncated to `limit`.
    pub hits: Vec<SearchHit>,
    /// Total matched count prior to truncation.
    pub total_matched: usize,
    /// Requested exact tool names that did not exist in the index.
    pub not_found: Vec<String>,
    /// Normalized group prefix that was applied, if any.
    pub resolved_group: Option<String>,
}

/// Pluggable synchronous backend for `search_tools`.
///
/// Implementations should honor the documented [`SearchQuery`] precedence: non-empty exact
/// `tools`, inline group glob, explicit group filtering, then tokenless-query versus browse or
/// ranked retrieval. Clamp limits, return pre-truncation totals, populate `not_found` for exact
/// misses, and use deterministic ordering so agents receive stable results.
///
/// For backends that perform async network or model I/O (such as embedding APIs, rerankers, or
/// external vector databases), implement [`AsyncToolSearcher`] or use [`HybridSearcher`].
pub trait ToolSearcher: Send + Sync {
    /// Searches the backend's current immutable index.
    ///
    /// This method cannot rebuild its index from a request context. A builder-installed backend is
    /// shared wrapper-wide; use the default per-catalog BM25F index for request-varying tool sets
    /// or manage a custom backend's interior index lifecycle explicitly.
    fn search(&self, query: &SearchQuery) -> SearchOutcome;
}

impl<T: ToolSearcher + ?Sized> ToolSearcher for std::sync::Arc<T> {
    fn search(&self, query: &SearchQuery) -> SearchOutcome {
        (**self).search(query)
    }
}

impl<T: ToolSearcher + ?Sized> ToolSearcher for Box<T> {
    fn search(&self, query: &SearchQuery) -> SearchOutcome {
        (**self).search(query)
    }
}

/// Pluggable asynchronous backend for `search_tools`.
///
/// Used natively by [`HybridSearcher`] and available for custom backends that perform async I/O
/// (such as remote embedding/reranking services or external vector databases). Synchronous
/// [`ToolSearcher`] implementations can be adapted via [`SyncToolSearcherAdapter`].
#[cfg(not(feature = "local"))]
pub trait AsyncToolSearcher: Send + Sync {
    /// Executes an asynchronous search over the backend's index.
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>>;
}

/// Pluggable asynchronous backend for `search_tools` (thread-local variant).
#[cfg(feature = "local")]
pub trait AsyncToolSearcher {
    /// Executes an asynchronous search over the backend's index.
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>>;
}

#[cfg(not(feature = "local"))]
impl<T: AsyncToolSearcher + ?Sized> AsyncToolSearcher for std::sync::Arc<T> {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
        (**self).search(query)
    }
}

#[cfg(feature = "local")]
impl<T: AsyncToolSearcher + ?Sized> AsyncToolSearcher for std::sync::Arc<T> {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
        (**self).search(query)
    }
}

#[cfg(not(feature = "local"))]
impl<T: AsyncToolSearcher + ?Sized> AsyncToolSearcher for Box<T> {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
        (**self).search(query)
    }
}

#[cfg(feature = "local")]
impl<T: AsyncToolSearcher + ?Sized> AsyncToolSearcher for Box<T> {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
        (**self).search(query)
    }
}

/// Adapter that exposes any synchronous [`ToolSearcher`] as an [`AsyncToolSearcher`].
#[derive(Debug, Clone)]
pub struct SyncToolSearcherAdapter<T>(pub T);

impl<T: ToolSearcher> AsyncToolSearcher for SyncToolSearcherAdapter<T> {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
        let outcome = self.0.search(query);
        Box::pin(std::future::ready(Ok(outcome)))
    }
}
