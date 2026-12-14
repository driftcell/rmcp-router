//! Two-stage hybrid and pure-vector tool retrieval: in-memory BM25F + dense vector RRF recall
//! (or pure cosine-similarity vector recall via [`RecallMode::VectorOnly`]) with optional
//! second-stage reranking.
//!
//! This module provides thin, dependency-free traits ([`Embedder`] and [`Reranker`]) so
//! applications can plug in any remote or local embedding and reranking model without adding
//! HTTP or ML runtime dependencies to `rmcp-router`.
//!
//! # Retrieval pipeline
//!
//! 1. **Fast-path bypass**: exact tool lookups (`tools: [...]`), group globs (`github.*`), and
//!    blank browse queries delegate directly to [`Bm25fSearcher`] with zero model calls.
//! 2. **Stage 1 (Recall)**: filters candidates by `group`, then runs either:
//!    - [`RecallMode::Hybrid`] (default): scores candidates with BM25F and pre-normalized dense
//!      vector cosine similarity and merges both rankings with Reciprocal Rank Fusion (RRF).
//!    - [`RecallMode::VectorOnly`]: skips BM25F scoring and returns raw cosine similarity scores
//!      directly.
//! 3. **Stage 2 (Optional reranking)**: sends up to `stage1_candidates` documents to
//!    [`Reranker::rerank`] and truncates to the requested `limit`.
//! 4. **Resilient fallback**: when [`HybridSearchConfig::fallback_on_error`] is enabled
//!    (the default), live [`Embedder`] failures degrade to BM25F lexical recall and live
//!    [`Reranker`] failures degrade to Stage-1 ordering instead of failing `search_tools`.
//!
//! # Quick start
//!
//! Implement [`Embedder`] and/or [`Reranker`] around your HTTP client or local inference runtime
//! and attach them to [`CodeModeBuilder`](crate::codemode::CodeModeBuilder):
//!
//! ```rust
//! use std::time::Duration;
//! use rmcp::model::{JsonObject, Tool};
//! use rmcp_router::{BoxFuture, McpRouter};
//! use rmcp_router::codemode::{
//!     CodeModeError, EmbedPurpose, Embedder, HybridSearchConfig, RerankResult, Reranker,
//! };
//!
//! struct MyEmbedder;
//!
//! impl Embedder for MyEmbedder {
//!     fn embed<'a>(
//!         &'a self,
//!         purpose: EmbedPurpose,
//!         texts: &'a [&'a str],
//!     ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
//!         Box::pin(async move {
//!             let _prefix = match purpose {
//!                 EmbedPurpose::Document => "passage: ",
//!                 EmbedPurpose::Query => "query: ",
//!             };
//!             // Replace with your real OpenAI / SiliconFlow / Ollama / ONNX call.
//!             Ok(vec![vec![1.0_f32, 0.0]; texts.len()])
//!         })
//!     }
//! }
//!
//! struct MyReranker;
//!
//! impl Reranker for MyReranker {
//!     fn rerank<'a>(
//!         &'a self,
//!         _query: &'a str,
//!         documents: &'a [&'a str],
//!         top_n: usize,
//!     ) -> BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
//!         Box::pin(async move {
//!             Ok(documents
//!                 .iter()
//!                 .enumerate()
//!                 .take(top_n)
//!                 .map(|(index, _)| RerankResult { index, score: 1.0 })
//!                 .collect())
//!         })
//!     }
//! }
//!
//! # async fn demo() -> Result<(), CodeModeError> {
//! let tool = Tool::new("list_invoices", "Fetch monthly invoices", std::sync::Arc::new(JsonObject::new()));
//! let router = McpRouter::new().route("billing.list_invoices", (tool, || async { "ok".to_string() }));
//!
//! // Hybrid BM25F + dense vector RRF + reranker:
//! let codemode = router
//!     .try_into_server()?
//!     .codemode()
//!     .embedder(MyEmbedder)
//!     .reranker(MyReranker)
//!     .hybrid_search(
//!         HybridSearchConfig::builder()
//!             .min_vector_similarity(0.25)
//!             .stage1_candidates(30)
//!             .max_document_chars(2000)
//!             .query_timeout(Some(Duration::from_secs(5)))
//!             .fallback_on_error(true)
//!             .build(),
//!     )
//!     .try_build_async()
//!     .await?;
//! # let _ = codemode;
//! # Ok(())
//! # }
//! ```
//!
//! For pure embedding-only retrieval without BM25F lexical fusion, pass
//! [`HybridSearchConfig::vector_only()`] (or `.vector_only()` on [`HybridSearchConfigBuilder`]).
//! When using only a [`Reranker`] (BM25F Stage 1 → Reranker Stage 2) without an [`Embedder`],
//! synchronous [`CodeModeBuilder::try_build`](crate::codemode::CodeModeBuilder::try_build) also
//! works directly. See `examples/codemode_hybrid_search.rs` for a full end-to-end MCP session.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use crate::codemode::config::SearchConfig;
use crate::codemode::error::CodeModeError;
use crate::codemode::search::bm25f::Bm25fSearcher;
use crate::codemode::search::{
    AsyncToolSearcher, IndexedTool, SearchHit, SearchOutcome, SearchQuery, ToolSearcher,
};

/// Distinguishes document indexing from live query encoding for asymmetric embedding models.
///
/// Modern embedding models (such as Qwen3-Embedding, BGE-M3, E5, Nomic, and Cohere) often expect
/// different instruction prefixes for stored tool documents versus user queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedPurpose {
    /// Encoding tool metadata documents during catalog indexing.
    Document,
    /// Encoding a live search query during `search_tools`.
    Query,
}

/// Pluggable async embedding backend for dense vector tool retrieval.
///
/// Implementations receive batches of plain-text slices and must return one dense `f32` vector
/// per input text in the same order, with identical non-zero dimensionality and finite values.
#[cfg(not(feature = "local"))]
pub trait Embedder: Send + Sync {
    /// Computes dense embeddings for `texts` in order.
    fn embed<'a>(
        &'a self,
        purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> crate::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>>;
}

/// Pluggable async embedding backend for dense vector tool retrieval (thread-local variant).
#[cfg(feature = "local")]
pub trait Embedder {
    /// Computes dense embeddings for `texts` in order.
    fn embed<'a>(
        &'a self,
        purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> crate::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>>;
}

#[cfg(not(feature = "local"))]
impl<T: Embedder + ?Sized> Embedder for Arc<T> {
    fn embed<'a>(
        &'a self,
        purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> crate::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
        (**self).embed(purpose, texts)
    }
}

#[cfg(feature = "local")]
impl<T: Embedder + ?Sized> Embedder for Arc<T> {
    fn embed<'a>(
        &'a self,
        purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> crate::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
        (**self).embed(purpose, texts)
    }
}

#[cfg(not(feature = "local"))]
impl<T: Embedder + ?Sized> Embedder for Box<T> {
    fn embed<'a>(
        &'a self,
        purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> crate::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
        (**self).embed(purpose, texts)
    }
}

#[cfg(feature = "local")]
impl<T: Embedder + ?Sized> Embedder for Box<T> {
    fn embed<'a>(
        &'a self,
        purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> crate::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
        (**self).embed(purpose, texts)
    }
}

/// A single reranked candidate returned by [`Reranker::rerank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankResult {
    /// Zero-based index into the `documents` slice passed to [`Reranker::rerank`].
    pub index: usize,
    /// Relevance score assigned by the reranker (higher is more relevant).
    pub score: f64,
}

/// Pluggable async second-stage reranker (such as a Cross-Encoder) for two-stage retrieval.
#[cfg(not(feature = "local"))]
pub trait Reranker: Send + Sync {
    /// Scores `documents` against `query` and returns up to `top_n` ranked results.
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [&'a str],
        top_n: usize,
    ) -> crate::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>>;
}

/// Pluggable async second-stage reranker for two-stage retrieval (thread-local variant).
#[cfg(feature = "local")]
pub trait Reranker {
    /// Scores `documents` against `query` and returns up to `top_n` ranked results.
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [&'a str],
        top_n: usize,
    ) -> crate::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>>;
}

#[cfg(not(feature = "local"))]
impl<T: Reranker + ?Sized> Reranker for Arc<T> {
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [&'a str],
        top_n: usize,
    ) -> crate::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
        (**self).rerank(query, documents, top_n)
    }
}

#[cfg(feature = "local")]
impl<T: Reranker + ?Sized> Reranker for Arc<T> {
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [&'a str],
        top_n: usize,
    ) -> crate::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
        (**self).rerank(query, documents, top_n)
    }
}

#[cfg(not(feature = "local"))]
impl<T: Reranker + ?Sized> Reranker for Box<T> {
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [&'a str],
        top_n: usize,
    ) -> crate::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
        (**self).rerank(query, documents, top_n)
    }
}

#[cfg(feature = "local")]
impl<T: Reranker + ?Sized> Reranker for Box<T> {
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [&'a str],
        top_n: usize,
    ) -> crate::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
        (**self).rerank(query, documents, top_n)
    }
}

/// Stage-1 candidate recall strategy for [`HybridSearcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RecallMode {
    /// Reciprocal Rank Fusion (RRF) combining BM25F lexical recall and dense vector recall.
    Hybrid {
        /// Reciprocal Rank Fusion smoothing constant `k` (default `60.0`, must be `>= 1.0`).
        rrf_k: f64,
        /// Relative weight of the BM25F lexical ranking in RRF fusion (default `1.0`).
        bm25_weight: f64,
        /// Relative weight of the dense vector ranking in RRF fusion (default `1.0`).
        vector_weight: f64,
    },
    /// Pure dense vector recall (cosine similarity) without BM25F lexical fusion.
    ///
    /// Skips BM25F scoring on normal queries and returns raw cosine similarity scores directly
    /// (unless a [`Reranker`] rescores them). Exact tool lookups (`tools: [...]`), group globs
    /// (`github.*`), and blank browse queries still use the fast-path catalog index with zero
    /// embedding calls.
    VectorOnly,
}

impl RecallMode {
    /// Default hybrid RRF recall (`rrf_k = 60.0`, `bm25_weight = 1.0`, `vector_weight = 1.0`).
    #[must_use]
    pub const fn hybrid() -> Self {
        Self::Hybrid { rrf_k: 60.0, bm25_weight: 1.0, vector_weight: 1.0 }
    }
}

impl Default for RecallMode {
    fn default() -> Self {
        Self::hybrid()
    }
}

/// Configuration for two-stage hybrid or pure-vector retrieval ([`HybridSearcher`]).
///
/// Defaults use [`RecallMode::Hybrid`] (`rrf_k = 60.0`, equal BM25F and vector weights `1.0`),
/// a cosine similarity floor of `0.0`, `30` Stage-1 candidates, batch size `64` during startup
/// indexing, a `5s` per-stage query timeout, `2000`-character document truncation, and automatic
/// fallback when live model calls fail.
///
/// For pure dense vector retrieval without BM25F fusion, use [`HybridSearchConfig::vector_only()`]
/// or [`HybridSearchConfigBuilder::vector_only`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HybridSearchConfig {
    /// Stage-1 recall strategy: BM25F + vector RRF fusion ([`RecallMode::Hybrid`], default) or
    /// pure dense vector cosine similarity ([`RecallMode::VectorOnly`]).
    pub recall_mode: RecallMode,
    /// Minimum cosine similarity in `[-1.0, 1.0]` required for a vector candidate to contribute
    /// to Stage-1 recall (default `0.0`).
    pub min_vector_similarity: f32,
    /// Maximum number of Stage-1 vector candidates retained and maximum Stage-1 candidates passed
    /// to a configured [`Reranker`] (default `30`).
    pub stage1_candidates: usize,
    /// Maximum number of tool documents sent per [`Embedder::embed`] batch at startup (default `64`).
    pub embed_batch_size: usize,
    /// Whether live [`Embedder`] or [`Reranker`] failures/timeouts degrade gracefully instead of
    /// failing `search_tools` (default `true`).
    ///
    /// When enabled, live [`Embedder`] errors fall back to BM25F lexical recall, and live
    /// [`Reranker`] errors fall back to Stage-1 ordering (RRF or cosine similarity).
    pub fallback_on_error: bool,
    /// Optional per-call timeout applied to live [`Embedder`] and [`Reranker`] calls during
    /// `search_tools` (default `Some(5s)`). `None` disables the timeout.
    pub query_timeout: Option<Duration>,
    /// Maximum UTF-8 character length of each formatted tool document sent to [`Embedder`] and
    /// [`Reranker`] (default `2000`; `0` disables truncation).
    pub max_document_chars: usize,
}

impl Default for HybridSearchConfig {
    fn default() -> Self {
        Self {
            recall_mode: RecallMode::default(),
            min_vector_similarity: 0.0,
            stage1_candidates: 30,
            embed_batch_size: 64,
            fallback_on_error: true,
            query_timeout: Some(Duration::from_secs(5)),
            max_document_chars: 2000,
        }
    }
}

impl HybridSearchConfig {
    /// Creates a new [`HybridSearchConfigBuilder`].
    #[must_use]
    pub fn builder() -> HybridSearchConfigBuilder {
        HybridSearchConfigBuilder::default()
    }

    /// Creates a preset configuration for pure dense vector retrieval ([`RecallMode::VectorOnly`]).
    ///
    /// Skips BM25F scoring on normal queries and returns raw cosine similarity scores directly
    /// (unless a [`Reranker`] is also configured). Requires an [`Embedder`].
    #[must_use]
    pub fn vector_only() -> Self {
        Self { recall_mode: RecallMode::VectorOnly, ..Self::default() }
    }

    pub(crate) fn validate(&self, has_embedder: bool) -> Result<(), CodeModeError> {
        match self.recall_mode {
            RecallMode::VectorOnly => {
                if !has_embedder {
                    return Err(CodeModeError::Search(
                        "RecallMode::VectorOnly requires an Embedder".to_string(),
                    ));
                }
            }
            RecallMode::Hybrid { rrf_k, bm25_weight, vector_weight } => {
                if !rrf_k.is_finite() || rrf_k < 1.0 {
                    return Err(CodeModeError::Search(
                        "RecallMode::Hybrid requires a finite rrf_k >= 1.0".to_string(),
                    ));
                }
                if !bm25_weight.is_finite()
                    || bm25_weight < 0.0
                    || !vector_weight.is_finite()
                    || vector_weight < 0.0
                {
                    return Err(CodeModeError::Search(
                        "RecallMode::Hybrid weights must be finite and non-negative".to_string(),
                    ));
                }
                if bm25_weight == 0.0 && vector_weight == 0.0 {
                    return Err(CodeModeError::Search(
                        "RecallMode::Hybrid requires at least one positive weight (bm25_weight or vector_weight)"
                            .to_string(),
                    ));
                }
                if bm25_weight == 0.0 && !has_embedder {
                    return Err(CodeModeError::Search(
                        "RecallMode::Hybrid with bm25_weight == 0.0 requires an Embedder"
                            .to_string(),
                    ));
                }
            }
        }
        if !self.min_vector_similarity.is_finite()
            || !(-1.0..=1.0).contains(&self.min_vector_similarity)
        {
            return Err(CodeModeError::Search(
                "HybridSearchConfig::min_vector_similarity must be finite and within [-1.0, 1.0]"
                    .to_string(),
            ));
        }
        if self.stage1_candidates == 0 {
            return Err(CodeModeError::Search(
                "HybridSearchConfig::stage1_candidates must be at least 1".to_string(),
            ));
        }
        if self.embed_batch_size == 0 {
            return Err(CodeModeError::Search(
                "HybridSearchConfig::embed_batch_size must be at least 1".to_string(),
            ));
        }
        Ok(())
    }

    fn vector_enabled(&self) -> bool {
        match self.recall_mode {
            RecallMode::VectorOnly => true,
            RecallMode::Hybrid { vector_weight, .. } => {
                vector_weight.is_finite() && vector_weight > 0.0
            }
        }
    }

    fn is_pure_vector(&self) -> bool {
        matches!(self.recall_mode, RecallMode::VectorOnly)
    }
}

/// Builder for [`HybridSearchConfig`].
#[derive(Debug, Clone, Default)]
pub struct HybridSearchConfigBuilder {
    inner: HybridSearchConfig,
}

impl HybridSearchConfigBuilder {
    /// Sets the Stage-1 [`RecallMode`].
    #[must_use]
    pub fn recall_mode(mut self, mode: RecallMode) -> Self {
        self.inner.recall_mode = mode;
        self
    }

    /// Configures pure dense vector recall ([`RecallMode::VectorOnly`]), skipping BM25F fusion
    /// and returning raw cosine similarity scores directly.
    #[must_use]
    pub fn vector_only(mut self) -> Self {
        self.inner.recall_mode = RecallMode::VectorOnly;
        self
    }

    /// Sets the Reciprocal Rank Fusion constant `k` (clamped to `>= 1.0`).
    ///
    /// Switches [`RecallMode::VectorOnly`] back to [`RecallMode::Hybrid`] if previously set.
    #[must_use]
    pub fn rrf_k(mut self, k: f64) -> Self {
        let clamped = if k.is_finite() { k.max(1.0) } else { 60.0 };
        let (bm25_weight, vector_weight) = match self.inner.recall_mode {
            RecallMode::Hybrid { bm25_weight, vector_weight, .. } => (bm25_weight, vector_weight),
            RecallMode::VectorOnly => (1.0, 1.0),
        };
        self.inner.recall_mode = RecallMode::Hybrid { rrf_k: clamped, bm25_weight, vector_weight };
        self
    }

    /// Sets the BM25F lexical weight in RRF fusion (clamped to `>= 0.0`).
    ///
    /// Switches [`RecallMode::VectorOnly`] back to [`RecallMode::Hybrid`] if previously set.
    #[must_use]
    pub fn bm25_weight(mut self, weight: f64) -> Self {
        let clamped = if weight.is_finite() { weight.max(0.0) } else { 1.0 };
        let (rrf_k, vector_weight) = match self.inner.recall_mode {
            RecallMode::Hybrid { rrf_k, vector_weight, .. } => (rrf_k, vector_weight),
            RecallMode::VectorOnly => (60.0, 1.0),
        };
        self.inner.recall_mode = RecallMode::Hybrid { rrf_k, bm25_weight: clamped, vector_weight };
        self
    }

    /// Sets the dense vector weight in RRF fusion (clamped to `>= 0.0`).
    ///
    /// Switches [`RecallMode::VectorOnly`] back to [`RecallMode::Hybrid`] if previously set.
    #[must_use]
    pub fn vector_weight(mut self, weight: f64) -> Self {
        let clamped = if weight.is_finite() { weight.max(0.0) } else { 1.0 };
        let (rrf_k, bm25_weight) = match self.inner.recall_mode {
            RecallMode::Hybrid { rrf_k, bm25_weight, .. } => (rrf_k, bm25_weight),
            RecallMode::VectorOnly => (60.0, 1.0),
        };
        self.inner.recall_mode = RecallMode::Hybrid { rrf_k, bm25_weight, vector_weight: clamped };
        self
    }

    /// Sets the minimum cosine similarity threshold in `[-1.0, 1.0]`.
    #[must_use]
    pub fn min_vector_similarity(mut self, threshold: f32) -> Self {
        self.inner.min_vector_similarity =
            if threshold.is_finite() { threshold.clamp(-1.0, 1.0) } else { 0.0 };
        self
    }

    /// Sets how many Stage-1 candidates are retained for dense recall and sent to
    /// [`Reranker::rerank`] (clamped to `>= 1`).
    #[must_use]
    pub fn stage1_candidates(mut self, count: usize) -> Self {
        self.inner.stage1_candidates = count.max(1);
        self
    }

    /// Sets the batch size for startup document embedding (clamped to `>= 1`).
    #[must_use]
    pub fn embed_batch_size(mut self, batch_size: usize) -> Self {
        self.inner.embed_batch_size = batch_size.max(1);
        self
    }

    /// Controls whether runtime [`Embedder`] and [`Reranker`] errors/timeouts degrade gracefully
    /// to BM25F / Stage-1 ordering instead of failing `search_tools`.
    #[must_use]
    pub fn fallback_on_error(mut self, enable: bool) -> Self {
        self.inner.fallback_on_error = enable;
        self
    }

    /// Sets an optional timeout for live [`Embedder`] and [`Reranker`] calls.
    #[must_use]
    pub fn query_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.inner.query_timeout = timeout;
        self
    }

    /// Sets the maximum UTF-8 character length of formatted tool documents sent to [`Embedder`]
    /// and [`Reranker`] (`0` disables truncation).
    #[must_use]
    pub fn max_document_chars(mut self, max_chars: usize) -> Self {
        self.inner.max_document_chars = max_chars;
        self
    }

    /// Builds the [`HybridSearchConfig`].
    #[must_use]
    pub fn build(self) -> HybridSearchConfig {
        self.inner
    }
}

/// Formats an [`IndexedTool`] into a compact plain-text document for embedding and reranking.
///
/// Combines the tool name, namespace group (and optional group summary), title, description,
/// search-only keywords, and top-level `input_schema` property names/descriptions.
#[must_use]
pub fn format_tool_document(entry: &IndexedTool, group_summary: Option<&str>) -> String {
    let mut parts: Vec<String> = Vec::new();
    parts.push(format!("tool: {}", entry.tool.name));
    if !entry.group_segments.is_empty() {
        let group_path = entry.group_segments.join(".");
        if let Some(summary) = group_summary.map(str::trim).filter(|s| !s.is_empty()) {
            parts.push(format!("group: {group_path} ({summary})"));
        } else {
            parts.push(format!("group: {group_path}"));
        }
    }
    let effective_title = entry
        .tool
        .title
        .as_deref()
        .or_else(|| entry.tool.annotations.as_ref().and_then(|a| a.title.as_deref()))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(title) = effective_title {
        parts.push(format!("title: {title}"));
    }
    if let Some(desc) = entry.tool.description.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(format!("description: {desc}"));
    }
    if !entry.search_keywords.is_empty() {
        parts.push(format!("keywords: {}", entry.search_keywords.join(", ")));
    }
    if let Some(Value::Object(props)) = entry.tool.input_schema.get("properties")
        && !props.is_empty()
    {
        let mut keys: Vec<&str> = props.keys().map(String::as_str).collect();
        keys.sort_unstable();
        let params: Vec<String> = keys
            .into_iter()
            .map(|k| {
                let pdesc = props
                    .get(k)
                    .and_then(|v| v.get("description"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match pdesc {
                    Some(d) => format!("{k} ({d})"),
                    None => k.to_string(),
                }
            })
            .collect();
        parts.push(format!("params: {}", params.join(", ")));
    }
    parts.join("\n")
}

struct VectorIndex {
    dim: usize,
    /// Unit-normalized document vectors parallel to `Bm25fSearcher` entries.
    /// Zero-norm source vectors remain all-zero so dot products cleanly yield `0.0`.
    vectors: Vec<Vec<f32>>,
}

impl VectorIndex {
    fn cosine_sim(&self, doc_idx: usize, normalized_query: &[f32]) -> f32 {
        self.vectors[doc_idx].iter().zip(normalized_query.iter()).map(|(a, b)| a * b).sum()
    }
}

fn validate_and_normalize_vector(
    mut vec: Vec<f32>,
    expected_dim: Option<usize>,
) -> Result<(Vec<f32>, usize), CodeModeError> {
    if vec.is_empty() {
        return Err(CodeModeError::Search("embedder returned an empty vector".to_string()));
    }
    if let Some(dim) = expected_dim
        && vec.len() != dim
    {
        return Err(CodeModeError::Search(format!(
            "embedder returned vector of dimension {}, expected {dim}",
            vec.len()
        )));
    }
    if vec.iter().any(|v| !v.is_finite()) {
        return Err(CodeModeError::Search(
            "embedder returned non-finite vector values (NaN or Inf)".to_string(),
        ));
    }
    let dim = vec.len();
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        for v in &mut vec {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
    Ok((vec, dim))
}

/// Two-stage hybrid or pure-vector searcher combining [`Bm25fSearcher`] with optional dense vector
/// recall ([`Embedder`]) and optional second-stage reranking ([`Reranker`]).
pub struct HybridSearcher {
    bm25: Bm25fSearcher,
    documents: Vec<String>,
    embedder: Option<Arc<dyn Embedder>>,
    vector_index: Option<VectorIndex>,
    reranker: Option<Arc<dyn Reranker>>,
    config: HybridSearchConfig,
}

impl HybridSearcher {
    /// Builds a synchronous two-stage searcher using [`Bm25fSearcher`] for Stage 1 and
    /// `reranker` for Stage 2 (no startup embedding required).
    ///
    /// # Errors
    /// Returns [`CodeModeError::Search`] if `hybrid_config` requires an [`Embedder`] or has
    /// invalid recall weights.
    pub fn build_with_reranker(
        entries: Vec<IndexedTool>,
        search_config: SearchConfig,
        root_namespace: impl Into<String>,
        group_summaries: &BTreeMap<String, String>,
        reranker: Arc<dyn Reranker>,
        hybrid_config: HybridSearchConfig,
    ) -> Result<Self, CodeModeError> {
        hybrid_config.validate(false)?;
        let documents =
            build_documents(&entries, group_summaries, hybrid_config.max_document_chars);
        let bm25 = Bm25fSearcher::build(entries, search_config, root_namespace);
        Ok(Self {
            bm25,
            documents,
            embedder: None,
            vector_index: None,
            reranker: Some(reranker),
            config: hybrid_config,
        })
    }

    /// Builds a hybrid or pure-vector searcher asynchronously, batch-embedding all searchable
    /// tools when `embedder` is provided and vector recall is enabled.
    ///
    /// # Errors
    /// Returns [`CodeModeError::Search`] if `hybrid_config` is invalid (for example,
    /// [`RecallMode::VectorOnly`] without an [`Embedder`], or non-positive hybrid weights), or if
    /// startup embedding fails or returns mismatched counts, empty vectors, inconsistent
    /// dimensions, or non-finite values.
    pub async fn build_async(
        entries: Vec<IndexedTool>,
        search_config: SearchConfig,
        root_namespace: impl Into<String>,
        group_summaries: &BTreeMap<String, String>,
        embedder: Option<Arc<dyn Embedder>>,
        reranker: Option<Arc<dyn Reranker>>,
        hybrid_config: HybridSearchConfig,
    ) -> Result<Self, CodeModeError> {
        hybrid_config.validate(embedder.is_some())?;

        let documents =
            build_documents(&entries, group_summaries, hybrid_config.max_document_chars);
        let bm25 = Bm25fSearcher::build(entries, search_config, root_namespace);

        let vector_index = if hybrid_config.vector_enabled()
            && let Some(ref emb) = embedder
        {
            if documents.is_empty() {
                None
            } else {
                let batch_size = hybrid_config.embed_batch_size.max(1);
                let mut normalized_vectors = Vec::with_capacity(documents.len());
                let mut expected_dim: Option<usize> = None;

                for chunk in documents.chunks(batch_size) {
                    let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
                    let batch = emb.embed(EmbedPurpose::Document, &refs).await?;
                    if batch.len() != chunk.len() {
                        return Err(CodeModeError::Search(format!(
                            "embedder returned {} vectors for batch of {} documents",
                            batch.len(),
                            chunk.len()
                        )));
                    }
                    for raw_vec in batch {
                        let (norm_vec, dim) = validate_and_normalize_vector(raw_vec, expected_dim)?;
                        expected_dim = Some(dim);
                        normalized_vectors.push(norm_vec);
                    }
                }

                Some(VectorIndex { dim: expected_dim.unwrap_or(0), vectors: normalized_vectors })
            }
        } else {
            None
        };

        Ok(Self { bm25, documents, embedder, vector_index, reranker, config: hybrid_config })
    }

    async fn embed_query(&self, query: &str) -> Result<Option<Vec<f32>>, CodeModeError> {
        if !self.config.vector_enabled() {
            return Ok(None);
        }
        let (Some(embedder), Some(index)) = (&self.embedder, &self.vector_index) else {
            return Ok(None);
        };
        let texts = [query];
        let fut = embedder.embed(EmbedPurpose::Query, &texts);
        let batch_res = match self.config.query_timeout {
            Some(dur) => match tokio::time::timeout(dur, fut).await {
                Ok(res) => res,
                Err(_) => Err(CodeModeError::Search(format!(
                    "query embedding timed out after {}ms",
                    dur.as_millis()
                ))),
            },
            None => fut.await,
        };
        let batch = match batch_res {
            Ok(b) => b,
            Err(err) => {
                if self.config.fallback_on_error {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        target: "rmcp_router::codemode::search",
                        error = %err,
                        "query embedding failed; falling back to BM25F"
                    );
                    return Ok(None);
                }
                return Err(err);
            }
        };
        if batch.len() != 1 {
            let err = CodeModeError::Search(format!(
                "embedder returned {} vectors for single query",
                batch.len()
            ));
            if self.config.fallback_on_error {
                #[cfg(feature = "tracing")]
                tracing::warn!(
                    target: "rmcp_router::codemode::search",
                    error = %err,
                    "invalid query embedding count; falling back to BM25F"
                );
                return Ok(None);
            }
            return Err(err);
        }
        match validate_and_normalize_vector(batch.into_iter().next().unwrap(), Some(index.dim)) {
            Ok((vec, _)) => Ok(Some(vec)),
            Err(err) => {
                if self.config.fallback_on_error {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        target: "rmcp_router::codemode::search",
                        error = %err,
                        "invalid query embedding vector; falling back to BM25F"
                    );
                    return Ok(None);
                }
                Err(err)
            }
        }
    }

    async fn rerank_candidates(
        &self,
        query: &str,
        stage1: &[(usize, f64)],
    ) -> Result<Option<Vec<(usize, f64)>>, CodeModeError> {
        let Some(reranker) = &self.reranker else {
            return Ok(None);
        };
        if stage1.is_empty() {
            return Ok(None);
        }
        let cand_count = self.config.stage1_candidates.min(stage1.len());
        if cand_count == 0 {
            return Ok(Some(Vec::new()));
        }
        let candidates = &stage1[..cand_count];
        let docs: Vec<&str> =
            candidates.iter().map(|(doc_idx, _)| self.documents[*doc_idx].as_str()).collect();
        let fut = reranker.rerank(query, &docs, cand_count);
        let raw_res = match self.config.query_timeout {
            Some(dur) => match tokio::time::timeout(dur, fut).await {
                Ok(res) => res,
                Err(_) => Err(CodeModeError::Search(format!(
                    "reranker timed out after {}ms",
                    dur.as_millis()
                ))),
            },
            None => fut.await,
        };
        let raw = match raw_res {
            Ok(results) => results,
            Err(err) => {
                if self.config.fallback_on_error {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        target: "rmcp_router::codemode::search",
                        error = %err,
                        "reranker failed; falling back to stage-1 ranking"
                    );
                    return Ok(None);
                }
                return Err(err);
            }
        };

        // Deduplicate by candidate index (keeping highest finite score) and ignore out-of-bounds indices.
        let raw_non_empty = !raw.is_empty();
        let mut best_by_cand: HashMap<usize, f64> = HashMap::new();
        for item in raw {
            if item.index >= candidates.len() || !item.score.is_finite() {
                continue;
            }
            best_by_cand
                .entry(item.index)
                .and_modify(|s| {
                    if item.score > *s {
                        *s = item.score;
                    }
                })
                .or_insert(item.score);
        }

        if raw_non_empty && best_by_cand.is_empty() {
            let err = CodeModeError::Search(
                "reranker returned only out-of-bounds indices or non-finite scores".to_string(),
            );
            if self.config.fallback_on_error {
                #[cfg(feature = "tracing")]
                tracing::warn!(
                    target: "rmcp_router::codemode::search",
                    error = %err,
                    "malformed reranker output; falling back to stage-1 ranking"
                );
                return Ok(None);
            }
            return Err(err);
        }

        let mut ranked: Vec<(usize, usize, f64)> = best_by_cand
            .into_iter()
            .map(|(cand_idx, score)| (candidates[cand_idx].0, cand_idx, score))
            .collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        Ok(Some(ranked.into_iter().map(|(doc_idx, _, score)| (doc_idx, score)).collect()))
    }

    fn stage1_rank(
        &self,
        candidate_indices: &[usize],
        trimmed_query: &str,
        query_vec: Option<&[f32]>,
    ) -> Vec<(usize, f64)> {
        let pure_vector = self.config.is_pure_vector();

        let Some((qvec, index)) = query_vec.zip(self.vector_index.as_ref()) else {
            return self.bm25.score_candidates(candidate_indices, trimmed_query);
        };

        let qvec_nonzero = qvec.iter().any(|&v| v != 0.0);
        if !qvec_nonzero {
            if pure_vector && !self.config.fallback_on_error {
                return Vec::new();
            }
            return self.bm25.score_candidates(candidate_indices, trimmed_query);
        }

        let min_sim = self.config.min_vector_similarity;
        let mut vec_ranked: Vec<(usize, f32)> = candidate_indices
            .iter()
            .filter_map(|&idx| {
                let sim = index.cosine_sim(idx, qvec);
                (sim.is_finite() && sim >= min_sim).then_some((idx, sim))
            })
            .collect();
        vec_ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| self.bm25.entry_js_path(a.0).cmp(self.bm25.entry_js_path(b.0)))
        });
        vec_ranked.truncate(self.config.stage1_candidates);

        // Pure dense vector mode: skip BM25F scoring completely and return raw cosine similarity.
        if pure_vector {
            return vec_ranked
                .into_iter()
                .map(|(doc_idx, sim)| (doc_idx, f64::from(sim)))
                .collect();
        }

        let bm25_ranked = self.bm25.score_candidates(candidate_indices, trimmed_query);

        let (rrf_k, bm25_w, vec_w) = match self.config.recall_mode {
            RecallMode::Hybrid { rrf_k, bm25_weight, vector_weight } => (
                if rrf_k.is_finite() { rrf_k.max(1.0) } else { 60.0 },
                if bm25_weight.is_finite() { bm25_weight.max(0.0) } else { 1.0 },
                if vector_weight.is_finite() { vector_weight.max(0.0) } else { 1.0 },
            ),
            RecallMode::VectorOnly => unreachable!("handled by pure_vector early return"),
        };

        if vec_w == 0.0 {
            return bm25_ranked;
        }

        let mut fused: HashMap<usize, f64> = HashMap::new();
        if bm25_w > 0.0 {
            for (rank, &(doc_idx, _)) in bm25_ranked.iter().enumerate() {
                *fused.entry(doc_idx).or_insert(0.0) += bm25_w / (rrf_k + (rank + 1) as f64);
            }
        }
        for (rank, &(doc_idx, _)) in vec_ranked.iter().enumerate() {
            *fused.entry(doc_idx).or_insert(0.0) += vec_w / (rrf_k + (rank + 1) as f64);
        }

        let mut out: Vec<(usize, f64)> = fused.into_iter().collect();
        out.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| self.bm25.entry_js_path(a.0).cmp(self.bm25.entry_js_path(b.0)))
        });
        out
    }
}

impl AsyncToolSearcher for HybridSearcher {
    fn search<'a>(
        &'a self,
        query: &'a SearchQuery,
    ) -> crate::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
        Box::pin(async move {
            // Fast-path bypass: exact lookup, blank browse, or inline group glob never invoke
            // external embedding or reranker models.
            if query.tools.as_ref().is_some_and(|t| !t.is_empty()) {
                return Ok(self.bm25.search(query));
            }

            let trimmed_q = query.query.as_deref().map(str::trim).unwrap_or("");
            let is_inline_glob = query.group.is_none()
                && !trimmed_q.is_empty()
                && !trimmed_q.contains(char::is_whitespace)
                && trimmed_q.contains('*');
            if trimmed_q.is_empty() || trimmed_q == "*" || is_inline_glob {
                return Ok(self.bm25.search(query));
            }

            let (resolved_group, candidate_indices) =
                self.bm25.filter_candidates(query.group.as_deref());
            if candidate_indices.is_empty() {
                return Ok(SearchOutcome {
                    hits: Vec::new(),
                    total_matched: 0,
                    not_found: Vec::new(),
                    resolved_group,
                });
            }

            let limit = self.bm25.clamped_limit(query.limit);
            let query_vec = self.embed_query(trimmed_q).await?;
            let stage1 = self.stage1_rank(&candidate_indices, trimmed_q, query_vec.as_deref());
            let stage1_len = stage1.len();

            let (final_ranked, total_matched) =
                match self.rerank_candidates(trimmed_q, &stage1).await? {
                    Some(reranked) => {
                        let accepted = reranked.len();
                        (reranked.into_iter().take(limit).collect::<Vec<_>>(), accepted)
                    }
                    None => (stage1.into_iter().take(limit).collect(), stage1_len),
                };

            let hits = final_ranked
                .into_iter()
                .map(|(doc_idx, score)| SearchHit {
                    mcp_name: self.bm25.entry_mcp_name(doc_idx).to_string(),
                    js_path: self.bm25.entry_js_path(doc_idx).to_string(),
                    score,
                })
                .collect();

            Ok(SearchOutcome { hits, total_matched, not_found: Vec::new(), resolved_group })
        })
    }
}

fn build_documents(
    entries: &[IndexedTool],
    group_summaries: &BTreeMap<String, String>,
    max_document_chars: usize,
) -> Vec<String> {
    entries
        .iter()
        .map(|entry| {
            let summary = (1..=entry.group_segments.len()).rev().find_map(|len| {
                let key = entry.group_segments[..len].join(".");
                group_summaries.get(&key).map(String::as_str)
            });
            let doc = format_tool_document(entry, summary);
            truncate_chars(&doc, max_document_chars)
        })
        .collect()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return text.to_string();
    }
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => text[..byte_idx].to_string(),
        None => text.to_string(),
    }
}
