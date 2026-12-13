//! Two-stage hybrid tool retrieval: in-memory BM25F + dense vector RRF recall with optional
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
//! 2. **Stage 1 (Hybrid recall)**: filters candidates by `group`, scores them with BM25F and
//!    pre-normalized dense vector cosine similarity, and merges both rankings with Reciprocal
//!    Rank Fusion (RRF).
//! 3. **Stage 2 (Optional reranking)**: sends the top `stage1_candidates` documents to
//!    [`Reranker::rerank`] and truncates to the requested `limit`.
//! 4. **Resilient fallback**: when [`HybridSearchConfig::fallback_to_bm25_on_error`] is enabled
//!    (the default), live [`Embedder`] or [`Reranker`] errors and timeouts degrade cleanly to
//!    BM25F / Stage-1 ordering instead of failing `search_tools`.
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
//!             .fallback_to_bm25_on_error(true)
//!             .build(),
//!     )
//!     .try_build_async()
//!     .await?;
//! # let _ = codemode;
//! # Ok(())
//! # }
//! ```
//!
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

/// Configuration for two-stage hybrid retrieval ([`HybridSearcher`]).
///
/// Defaults use Reciprocal Rank Fusion (`rrf_k = 60.0`, equal BM25F and vector weights `1.0`),
/// a cosine similarity floor of `0.0`, `30` Stage-1 candidates for reranking, batch size `64`
/// during startup indexing, a `5s` per-stage query timeout, and automatic fallback to BM25F /
/// Stage-1 results when live model calls fail.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HybridSearchConfig {
    /// Reciprocal Rank Fusion smoothing constant `k` (default `60.0`).
    pub rrf_k: f64,
    /// Relative weight of the BM25F lexical ranking in RRF fusion (default `1.0`).
    pub bm25_weight: f64,
    /// Relative weight of the dense vector ranking in RRF fusion (default `1.0`).
    pub vector_weight: f64,
    /// Minimum cosine similarity in `[-1.0, 1.0]` required for a vector candidate to contribute
    /// to Stage-1 recall (default `0.0`).
    pub min_vector_similarity: f32,
    /// Maximum number of Stage-1 fused candidates passed to a configured [`Reranker`] (default `30`).
    pub stage1_candidates: usize,
    /// Maximum number of tool documents sent per [`Embedder::embed`] batch at startup (default `64`).
    pub embed_batch_size: usize,
    /// Whether live [`Embedder`] or [`Reranker`] failures/timeouts degrade gracefully to BM25F /
    /// Stage-1 ordering instead of failing `search_tools` (default `true`).
    pub fallback_to_bm25_on_error: bool,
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
            rrf_k: 60.0,
            bm25_weight: 1.0,
            vector_weight: 1.0,
            min_vector_similarity: 0.0,
            stage1_candidates: 30,
            embed_batch_size: 64,
            fallback_to_bm25_on_error: true,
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
}

/// Builder for [`HybridSearchConfig`].
#[derive(Debug, Clone, Default)]
pub struct HybridSearchConfigBuilder {
    inner: HybridSearchConfig,
}

impl HybridSearchConfigBuilder {
    /// Sets the Reciprocal Rank Fusion constant `k` (clamped to `>= 1.0`).
    #[must_use]
    pub fn rrf_k(mut self, k: f64) -> Self {
        self.inner.rrf_k = if k.is_finite() { k.max(1.0) } else { 60.0 };
        self
    }

    /// Sets the BM25F lexical weight in RRF fusion (clamped to `>= 0.0`).
    #[must_use]
    pub fn bm25_weight(mut self, weight: f64) -> Self {
        self.inner.bm25_weight = if weight.is_finite() { weight.max(0.0) } else { 1.0 };
        self
    }

    /// Sets the dense vector weight in RRF fusion (clamped to `>= 0.0`).
    #[must_use]
    pub fn vector_weight(mut self, weight: f64) -> Self {
        self.inner.vector_weight = if weight.is_finite() { weight.max(0.0) } else { 1.0 };
        self
    }

    /// Sets the minimum cosine similarity threshold in `[-1.0, 1.0]`.
    #[must_use]
    pub fn min_vector_similarity(mut self, threshold: f32) -> Self {
        self.inner.min_vector_similarity =
            if threshold.is_finite() { threshold.clamp(-1.0, 1.0) } else { 0.0 };
        self
    }

    /// Sets how many Stage-1 candidates are sent to [`Reranker::rerank`] (clamped to `>= 1`).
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

    /// Controls whether runtime model errors/timeouts fall back to BM25F / Stage-1 ordering.
    #[must_use]
    pub fn fallback_to_bm25_on_error(mut self, enable: bool) -> Self {
        self.inner.fallback_to_bm25_on_error = enable;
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

/// Two-stage hybrid searcher combining [`Bm25fSearcher`] with optional dense vector recall
/// ([`Embedder`]) and optional second-stage reranking ([`Reranker`]).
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
    #[must_use]
    pub fn build_with_reranker(
        entries: Vec<IndexedTool>,
        search_config: SearchConfig,
        root_namespace: impl Into<String>,
        group_summaries: &BTreeMap<String, String>,
        reranker: Arc<dyn Reranker>,
        hybrid_config: HybridSearchConfig,
    ) -> Self {
        let documents =
            build_documents(&entries, group_summaries, hybrid_config.max_document_chars);
        let bm25 = Bm25fSearcher::build(entries, search_config, root_namespace);
        Self {
            bm25,
            documents,
            embedder: None,
            vector_index: None,
            reranker: Some(reranker),
            config: hybrid_config,
        }
    }

    /// Builds a hybrid searcher asynchronously, batch-embedding all searchable tools when
    /// `embedder` is provided.
    ///
    /// # Errors
    /// Returns [`CodeModeError::Search`] if startup embedding fails or returns mismatched counts,
    /// empty vectors, inconsistent dimensions, or non-finite values.
    pub async fn build_async(
        entries: Vec<IndexedTool>,
        search_config: SearchConfig,
        root_namespace: impl Into<String>,
        group_summaries: &BTreeMap<String, String>,
        embedder: Option<Arc<dyn Embedder>>,
        reranker: Option<Arc<dyn Reranker>>,
        hybrid_config: HybridSearchConfig,
    ) -> Result<Self, CodeModeError> {
        let documents =
            build_documents(&entries, group_summaries, hybrid_config.max_document_chars);
        let bm25 = Bm25fSearcher::build(entries, search_config, root_namespace);

        let vector_index = if let Some(ref emb) = embedder {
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
        if !self.config.vector_weight.is_finite() || self.config.vector_weight <= 0.0 {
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
                if self.config.fallback_to_bm25_on_error {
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
            if self.config.fallback_to_bm25_on_error {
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
                if self.config.fallback_to_bm25_on_error {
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
        limit: usize,
    ) -> Result<Option<Vec<(usize, f64)>>, CodeModeError> {
        let Some(reranker) = &self.reranker else {
            return Ok(None);
        };
        if stage1.is_empty() {
            return Ok(None);
        }
        let cand_count = self.config.stage1_candidates.max(limit).min(stage1.len());
        let candidates = &stage1[..cand_count];
        let docs: Vec<&str> =
            candidates.iter().map(|(doc_idx, _)| self.documents[*doc_idx].as_str()).collect();
        let fut = reranker.rerank(query, &docs, limit);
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
                if self.config.fallback_to_bm25_on_error {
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
            if self.config.fallback_to_bm25_on_error {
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
        ranked.truncate(limit);
        Ok(Some(ranked.into_iter().map(|(doc_idx, _, score)| (doc_idx, score)).collect()))
    }

    fn stage1_rank(
        &self,
        candidate_indices: &[usize],
        trimmed_query: &str,
        query_vec: Option<&[f32]>,
        limit: usize,
    ) -> Vec<(usize, f64)> {
        let bm25_ranked = self.bm25.score_candidates(candidate_indices, trimmed_query);

        let Some((qvec, index)) = query_vec.zip(self.vector_index.as_ref()) else {
            return bm25_ranked;
        };

        let qvec_nonzero = qvec.iter().any(|&v| v != 0.0);
        if !qvec_nonzero {
            return bm25_ranked;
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
        let vec_cap = self.config.stage1_candidates.max(limit);
        vec_ranked.truncate(vec_cap);

        let rrf_k = if self.config.rrf_k.is_finite() { self.config.rrf_k.max(1.0) } else { 60.0 };
        let bm25_w = if self.config.bm25_weight.is_finite() {
            self.config.bm25_weight.max(0.0)
        } else {
            1.0
        };
        let vec_w = if self.config.vector_weight.is_finite() {
            self.config.vector_weight.max(0.0)
        } else {
            1.0
        };

        if bm25_w == 0.0 && vec_w == 0.0 {
            return bm25_ranked;
        }

        let mut fused: HashMap<usize, f64> = HashMap::new();
        if bm25_w > 0.0 {
            for (rank, &(doc_idx, _)) in bm25_ranked.iter().enumerate() {
                *fused.entry(doc_idx).or_insert(0.0) += bm25_w / (rrf_k + (rank + 1) as f64);
            }
        }
        if vec_w > 0.0 {
            for (rank, &(doc_idx, _)) in vec_ranked.iter().enumerate() {
                *fused.entry(doc_idx).or_insert(0.0) += vec_w / (rrf_k + (rank + 1) as f64);
            }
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
            let stage1 =
                self.stage1_rank(&candidate_indices, trimmed_q, query_vec.as_deref(), limit);
            let stage1_len = stage1.len();

            let (final_ranked, total_matched) =
                match self.rerank_candidates(trimmed_q, &stage1, limit).await? {
                    Some(reranked) => {
                        let matched = if reranked.len() < limit {
                            reranked.len()
                        } else {
                            stage1_len.max(reranked.len())
                        };
                        (reranked, matched)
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
