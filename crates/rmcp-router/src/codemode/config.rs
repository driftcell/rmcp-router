//! Configuration types and builders for catalogs, discovery, execution, and rendering.
//!
//! Most applications configure the wrapper fluently through [`CodeModeBuilder`](crate::codemode::CodeModeBuilder)
//! rather than constructing [`CodeModeConfig`] field by field. The standalone builders are useful
//! when a configuration is shared between servers or tests.
//!
//! # Exposure and precedence
//!
//! [`Exposure`] controls three independent surfaces. Its default is code-mode-only so wrapping a
//! server does not continue to expose every full schema through `tools/list`. Builder overrides
//! take precedence over router/tool-level [`Exposure`] declarations, which take precedence over
//! [`CodeModeConfig::default_exposure`]. Later matching override rules win.
//!
//! # Defaults and mutation
//!
//! Each configuration type documents its defaults and normalization. Builders clamp only the
//! values explicitly documented; they do not perform catalog validation. Changing a Rust
//! configuration value after a [`Catalog`](crate::codemode::Catalog) has been built does not retroactively
//! update that catalog's search index, generated declarations, or bindings. Install the new
//! configuration when constructing the wrapper and invalidate/rebuild catalogs when tool data or
//! request-specific inputs change.
//!
//! # Feature-independent configuration
//!
//! [`SearchConfig`] and [`ExecutionConfig`] exist in every feature combination so applications can
//! share setup code. Search settings affect the built-in index only with `search`; Jieba settings
//! additionally require `search-zh`. Execution settings are a contract passed to custom executors
//! even without `quickjs`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use rmcp::service::{RequestContext, RoleServer};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use crate::Exposure;

/// Shared closure that splits a raw MCP tool name into `[group..., function]` segments.
///
/// Used by [`NamespaceStrategy::Custom`]. Returned segments are filtered for emptiness and then
/// sanitized by declaration generation; an empty result falls back to one flat raw-name segment.
pub type NamespaceSplitter = Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>;

/// Shared closure extracting a tenant/session cache key from an incoming server request.
///
/// Return `None` to build that request's catalog without cross-request caching. Keys must not mix
/// callers that can receive different tool sets or authorization scopes.
pub type CatalogKeyExtractor =
    Arc<dyn Fn(&RequestContext<RoleServer>) -> Option<String> + Send + Sync>;

/// Caching scope for a compiled tool [`Catalog`](crate::codemode::Catalog).
///
/// | Scope | Behavior | Choose when |
/// | --- | --- | --- |
/// | `Global` (default) | Lazily builds one snapshot shared by requests and clones | The inner tool set is stable or explicitly invalidated |
/// | `PerRequest` | Rebuilds for every operation that needs a catalog; no cross-request reuse | Tools vary by caller/request and caching would be unsafe |
/// | `Keyed` | Builds and caches by tenant/session key, with bounded entries | A bounded number of callers have distinct stable tool sets |
///
/// For keyed catalogs, `None` from the extractor means an uncached build, `max_entries = 0` is
/// treated as one, and eviction at capacity is arbitrary rather than LRU. Concurrent cold
/// requests may perform duplicate builds; invalidation does not cancel builds already in flight.
/// Size `max_entries` for the expected active tenants; for unbounded or untrusted key cardinality,
/// `PerRequest` avoids retaining attacker-selected keys and is often safer.
///
/// ```rust
/// use rmcp_router::codemode::CatalogScope;
///
/// fn tenant_scope() -> CatalogScope {
///     CatalogScope::keyed(
///         |_context| todo!("extract a stable tenant key from the request"),
///         32,
///     )
/// }
/// ```
///
/// # `get_tool` limitation
///
/// `ServerHandler::get_tool` is synchronous and has no request context. For `PerRequest` and
/// `Keyed`, it reports context-free exposure policy—meta-tools plus tools whose statically
/// resolved exposure is direct—rather than a tenant's exact `list_tools` set.
#[derive(Clone, Default)]
pub enum CatalogScope {
    /// Single process-wide cached catalog shared across all requests (default).
    #[default]
    Global,
    /// Rebuild the catalog on every request without cross-request caching.
    PerRequest,
    /// Cache compiled catalogs keyed by an extractor closure (e.g. tenant or session ID).
    ///
    /// When `extractor` returns `None`, the catalog is built for that request without caching.
    /// `max_entries` bounds the in-memory cache size; zero is treated as one.
    Keyed {
        /// Closure extracting a cache key from the incoming `RequestContext`.
        extractor: CatalogKeyExtractor,
        /// Maximum number of distinct keys retained in memory.
        max_entries: usize,
    },
}

impl CatalogScope {
    /// Convenience constructor for [`CatalogScope::Global`].
    #[must_use]
    pub const fn global() -> Self {
        Self::Global
    }

    /// Convenience constructor for [`CatalogScope::PerRequest`].
    #[must_use]
    pub const fn per_request() -> Self {
        Self::PerRequest
    }

    /// Convenience constructor for [`CatalogScope::Keyed`].
    #[must_use]
    pub fn keyed<F>(extractor: F, max_entries: usize) -> Self
    where
        F: Fn(&RequestContext<RoleServer>) -> Option<String> + Send + Sync + 'static,
    {
        Self::Keyed { extractor: Arc::new(extractor), max_entries: max_entries.max(1) }
    }
}

impl fmt::Debug for CatalogScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Global => f.write_str("Global"),
            Self::PerRequest => f.write_str("PerRequest"),
            Self::Keyed { max_entries, .. } => {
                f.debug_struct("Keyed").field("max_entries", max_entries).finish()
            }
        }
    }
}

/// Strategy for grouping raw MCP tool names into JavaScript/TypeScript namespaces.
///
/// The default splits on `.`: `github.pr.create` becomes `tools.github.pr.create(...)`.
/// Splitting happens before identifier sanitization. Empty delimiter segments are removed; an
/// empty delimiter behaves like [`NamespaceStrategy::Flat`], and an empty custom result falls
/// back to the raw name as one segment.
///
/// ```rust
/// use rmcp_router::codemode::NamespaceStrategy;
///
/// assert_eq!(
///     NamespaceStrategy::default().split("github.pr.create"),
///     ["github", "pr", "create"],
/// );
/// let slash = NamespaceStrategy::custom(|name| {
///     name.split('/').map(str::to_string).collect::<Vec<_>>()
/// });
/// assert_eq!(slash.split("github/pr/create"), ["github", "pr", "create"]);
/// ```
#[derive(Clone)]
pub enum NamespaceStrategy {
    /// Split tool names on a delimiter (default `"."`) into nested namespaces.
    ///
    /// Example: `"github.pr.create"` becomes `tools.github.pr.create(...)`.
    Delimiter(String),

    /// Keep every tool flat under the root namespace without nested sub-namespaces.
    ///
    /// Example: `"github-list-pr"` becomes `tools.github_list_pr(...)`.
    Flat,

    /// Custom path splitter returning `[group_segments..., function_name]`.
    ///
    /// If the closure returns an empty `Vec`, the raw tool name is used as a single flat segment.
    Custom(NamespaceSplitter),
}

impl NamespaceStrategy {
    /// Convenience constructor for [`NamespaceStrategy::Delimiter`].
    #[must_use]
    pub fn delimiter(sep: impl Into<String>) -> Self {
        Self::Delimiter(sep.into())
    }

    /// Convenience constructor for [`NamespaceStrategy::Flat`].
    #[must_use]
    pub const fn flat() -> Self {
        Self::Flat
    }

    /// Convenience constructor for [`NamespaceStrategy::Custom`].
    #[must_use]
    pub fn custom<F>(f: F) -> Self
    where
        F: Fn(&str) -> Vec<String> + Send + Sync + 'static,
    {
        Self::Custom(Arc::new(f))
    }

    /// Splits a raw MCP name into unsanitized `[group..., function]` segments.
    ///
    /// Use [`sanitize_identifier`](crate::codemode::schema::sanitize_identifier) on each result when constructing
    /// declarations manually. Empty returned segments are filtered.
    #[must_use]
    pub fn split(&self, raw_name: &str) -> Vec<String> {
        match self {
            Self::Delimiter(sep) if !sep.is_empty() => {
                let parts: Vec<String> = raw_name
                    .split(sep.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect();
                if parts.is_empty() { vec![raw_name.to_string()] } else { parts }
            }
            Self::Delimiter(_) | Self::Flat => vec![raw_name.to_string()],
            Self::Custom(f) => {
                let parts: Vec<String> =
                    f(raw_name).into_iter().filter(|s| !s.is_empty()).collect();
                if parts.is_empty() { vec![raw_name.to_string()] } else { parts }
            }
        }
    }
}

impl Default for NamespaceStrategy {
    fn default() -> Self {
        Self::Delimiter(".".to_string())
    }
}

pub(crate) fn normalize_group_key(raw: &str) -> String {
    let mut key = raw.trim();
    loop {
        let stripped = if let Some(value) = key.strip_suffix(".**") {
            value
        } else if let Some(value) = key.strip_suffix(".*") {
            value
        } else if let Some(value) = key.strip_suffix('*') {
            value
        } else if let Some(value) = key.strip_suffix('.').or_else(|| key.strip_suffix('/')) {
            value
        } else {
            break;
        };
        key = stripped;
    }
    key.to_string()
}

impl fmt::Debug for NamespaceStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Delimiter(sep) => f.debug_tuple("Delimiter").field(sep).finish(),
            Self::Flat => f.write_str("Flat"),
            Self::Custom(_) => f.write_str("Custom(<fn>)"),
        }
    }
}

/// Output verbosity for `search_tools`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchFormat {
    /// Return tool names, JavaScript paths, descriptions, and renderer-supported annotation hints.
    ///
    /// This is the default. The plain-text fallback omits annotation badges.
    #[default]
    Concise,
    /// Return deduplicated TypeScript `.d.ts` declarations for matched tools.
    Detailed,
}

/// Field weights, length normalization, and term saturation for BM25F search.
///
/// Defaults:
///
/// | Parameter | Value | Parameter | Value |
/// | --- | ---: | --- | ---: |
/// | `name` | 3.0 | `description` | 1.5 |
/// | `schema_names` | 1.2 | `schema_descriptions` | 0.8 |
/// | `b_name` | 0.3 | `b_description` | 0.6 |
/// | `b_schema_names` | 0.4 | `b_schema_descriptions` | 0.7 |
/// | `k1` | 1.2 | | |
///
/// Increase a field weight to boost matches in that field. `b` controls field-length
/// normalization (conventionally `0..=1`) and `k1` controls term-frequency saturation. Values are
/// passed to the scoring formula without validation, so tune them deliberately and test ranking
/// against representative queries.
#[derive(Debug, Clone)]
pub struct Bm25fWeights {
    /// Weight for tool name, namespace segments, `Tool::title`, and `annotations.title`.
    pub name: f64,
    /// Weight for tool-level `description`.
    pub description: f64,
    /// Weight for input/output JSON Schema property names.
    pub schema_names: f64,
    /// Weight for input/output JSON Schema field descriptions and enum literals.
    pub schema_descriptions: f64,
    /// Length normalization parameter `b` for the `name` field.
    pub b_name: f64,
    /// Length normalization parameter `b` for the `description` field.
    pub b_description: f64,
    /// Length normalization parameter `b` for the `schema_names` field.
    pub b_schema_names: f64,
    /// Length normalization parameter `b` for the `schema_descriptions` field.
    pub b_schema_descriptions: f64,
    /// Term-frequency saturation parameter `k1`.
    pub k1: f64,
}

impl Default for Bm25fWeights {
    fn default() -> Self {
        Self {
            name: 3.0,
            description: 1.5,
            schema_names: 1.2,
            schema_descriptions: 0.8,
            b_name: 0.3,
            b_description: 0.6,
            b_schema_names: 0.4,
            b_schema_descriptions: 0.7,
            k1: 1.2,
        }
    }
}

/// Configuration for `search_tools` and the built-in BM25F index.
///
/// Defaults are concise output, a limit of 10, a maximum limit of 30,
/// [`Bm25fWeights::default`], [`DEFAULT_STOP_WORDS`], [`DEFAULT_ZH_STOP_WORDS`], and no custom
/// domain words. Use [`SearchConfig::builder`] to replace individual settings.
///
/// The builder clamps both limits to at least one and then clamps `default_limit` to
/// `max_limit`. Direct field mutation of `max_limit` to zero is also treated as one by the
/// built-in backend. `stop_words` is independent of `zh_stop_words`; replacing one does not
/// replace the other. Chinese fields remain present without `search-zh` but have no effect.
///
/// A built [`CodeMode`](crate::codemode::CodeMode) has immutable configuration. To apply a different search
/// configuration, construct a new wrapper or call [`Catalog::build`](crate::codemode::Catalog::build) with
/// the new configuration. Catalog invalidation only refreshes tool data under the existing
/// configuration.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    /// Default output format when the caller omits `format`.
    pub default_format: SearchFormat,
    /// Default maximum number of tools returned when `limit` is omitted.
    pub default_limit: usize,
    /// Hard upper bound on `limit`. Zero is treated as one, including direct field mutation.
    pub max_limit: usize,
    /// Legacy group-hint switch retained for source compatibility.
    ///
    /// Group discovery now belongs in server instructions and browse responses; the synthesized
    /// `search_tools` description is always static. Use
    /// [`CodeModeConfig::inject_instructions`] to control the instructions overview.
    pub inject_group_hints: bool,
    /// BM25F field weights and parameters.
    pub weights: Bm25fWeights,
    /// General stop words removed during tokenization. Defaults to [`DEFAULT_STOP_WORDS`].
    pub stop_words: Vec<String>,
    /// Chinese function words removed from Jieba tokens with `search-zh`.
    ///
    /// Defaults to [`DEFAULT_ZH_STOP_WORDS`]; inert without that feature.
    pub zh_stop_words: Vec<String>,
    /// Han-only domain terms added to Jieba with `search-zh`; empty by default and otherwise inert.
    ///
    /// Terms are trimmed, normalized as a set, and cached process-wide with at most eight custom
    /// dictionaries. Non-Han terms are ignored when the segmenter is materialized.
    pub zh_domain_words: Vec<String>,
}

/// Default minimal tool-domain stop words (preserves action verbs like `get`, `list`, `create`, `delete`).
pub const DEFAULT_STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with",
];

/// Default Chinese function words used when `search-zh` is enabled. Action verbs are preserved.
pub const DEFAULT_ZH_STOP_WORDS: &[&str] = &[
    "的", "了", "和", "与", "或", "在", "中", "为", "对", "将", "把", "等", "及", "用于", "通过",
    "以及", "并且", "而", "也", "都", "就", "被", "从", "到",
];

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            default_format: SearchFormat::Concise,
            default_limit: 10,
            max_limit: 30,
            inject_group_hints: true,
            weights: Bm25fWeights::default(),
            stop_words: DEFAULT_STOP_WORDS.iter().map(|s| (*s).to_string()).collect(),
            zh_stop_words: DEFAULT_ZH_STOP_WORDS.iter().map(|s| (*s).to_string()).collect(),
            zh_domain_words: Vec::new(),
        }
    }
}

impl SearchConfig {
    /// Creates a new [`SearchConfigBuilder`].
    #[must_use]
    pub fn builder() -> SearchConfigBuilder {
        SearchConfigBuilder::default()
    }
}

/// Builder for [`SearchConfig`].
#[derive(Debug, Clone, Default)]
pub struct SearchConfigBuilder {
    inner: SearchConfig,
}

impl SearchConfigBuilder {
    /// Sets the default [`SearchFormat`] (`Concise` by default).
    #[must_use]
    pub fn default_format(mut self, format: SearchFormat) -> Self {
        self.inner.default_format = format;
        self
    }

    /// Sets the default result limit, clamped to at least one and later to `max_limit`.
    #[must_use]
    pub fn default_limit(mut self, limit: usize) -> Self {
        self.inner.default_limit = limit.max(1);
        self
    }

    /// Sets the maximum allowed result limit, clamped to at least one.
    #[must_use]
    pub fn max_limit(mut self, limit: usize) -> Self {
        self.inner.max_limit = limit.max(1);
        self
    }

    /// Retains the legacy group-hint setting without making the tool description dynamic.
    #[must_use]
    pub fn inject_group_hints(mut self, enable: bool) -> Self {
        self.inner.inject_group_hints = enable;
        self
    }

    /// Replaces the BM25F field weights.
    #[must_use]
    pub fn weights(mut self, weights: Bm25fWeights) -> Self {
        self.inner.weights = weights;
        self
    }

    /// Replaces general stop words, lowercasing each entry.
    ///
    /// This does not change [`SearchConfig::zh_stop_words`]. Use normalized singular terms for the
    /// most predictable match with the tokenizer pipeline.
    #[must_use]
    pub fn stop_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner.stop_words = words.into_iter().map(|s| s.into().to_lowercase()).collect();
        self
    }

    /// Replaces Chinese stop words used with `search-zh`.
    ///
    /// Entries are trimmed and empty entries removed. Replacing this list removes the Chinese
    /// defaults; it does not change general [`SearchConfig::stop_words`].
    #[must_use]
    pub fn zh_stop_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner.zh_stop_words = words
            .into_iter()
            .map(Into::into)
            .map(|word: String| word.trim().to_string())
            .filter(|word| !word.is_empty())
            .collect();
        self
    }

    /// Replaces Han domain terms added to Jieba with `search-zh`.
    ///
    /// Entries are trimmed and empty entries removed. Dictionary materialization additionally
    /// rejects non-Han terms and deduplicates the complete set.
    #[must_use]
    pub fn zh_domain_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner.zh_domain_words = {
            let mut normalized: Vec<String> = words
                .into_iter()
                .map(Into::into)
                .map(|word: String| word.trim().to_string())
                .filter(|word| !word.is_empty())
                .collect();
            normalized.dedup();
            normalized
        };
        self
    }

    /// Builds the configuration and clamps `default_limit` down to `max_limit` if necessary.
    #[must_use]
    pub fn build(mut self) -> SearchConfig {
        if self.inner.default_limit > self.inner.max_limit {
            self.inner.default_limit = self.inner.max_limit;
        }
        self.inner
    }
}

/// Resource limits, tool policies, and preprocessing for `execute_code`.
///
/// # Defaults
///
/// | Setting | Default | Setting | Default |
/// | --- | ---: | --- | ---: |
/// | `timeout` | 10 seconds | `max_steps` | 10,000 interrupt callbacks |
/// | `memory_limit` | 64 MiB | `max_stack_size` | 1 MiB |
/// | `max_tool_calls` | 50 | `max_console_entries` | 200 |
/// | `max_console_bytes` | 32 KiB | `strip_typescript` | `true` |
/// | `read_only_only` | `false` | `deny_destructive` | `false` |
///
/// `max_steps = 0` disables the step limit, `max_tool_calls = 0` denies every tool call, and a
/// zero console entry/byte budget starts truncation immediately. Within `ExecutionConfig`, other
/// zero values are passed to
/// the executor without builder normalization; do not treat them as portable “unlimited” flags.
///
/// The policy flags are annotation-based guards, not authorization. `read_only_only` accepts only
/// explicit `read_only_hint = true`. `deny_destructive` fails closed unless a tool is explicitly
/// read-only or non-destructive. A custom [`CodeExecutor`](crate::codemode::CodeExecutor) is responsible for
/// enforcing these settings in its own runtime.
///
/// ```rust
/// use std::time::Duration;
/// use rmcp_router::codemode::ExecutionConfig;
///
/// let execution = ExecutionConfig::builder()
///     .timeout(Duration::from_secs(5))
///     .max_tool_calls(20)
///     .deny_destructive(true)
///     .build();
/// assert_eq!(execution.timeout, Duration::from_secs(5));
/// assert_eq!(execution.max_tool_calls, 20);
/// assert!(execution.deny_destructive);
/// ```
#[derive(Debug, Clone)]
pub struct ExecutionConfig {
    /// Maximum wall-clock duration for a single execution.
    pub timeout: Duration,
    /// Maximum QuickJS interrupt-handler callback ticks per execution; `0` disables this limit.
    ///
    /// This counts engine interrupt callbacks, not source statements or a stable number of VM
    /// instructions. Use the wall-clock timeout as the primary CPU-loop deadline as well.
    pub max_steps: u64,
    /// Maximum QuickJS heap memory in bytes.
    pub memory_limit: usize,
    /// Maximum QuickJS call stack size in bytes.
    pub max_stack_size: usize,
    /// Maximum MCP tool invocations per execution. `0` denies every tool call.
    pub max_tool_calls: usize,
    /// Maximum captured `console.*` entries. `0` marks log output truncated before the first entry.
    pub max_console_entries: usize,
    /// Maximum total UTF-8 message bytes retained across `console.*` entries.
    ///
    /// A truncation marker is additional to this budget. Zero starts truncation immediately.
    pub max_console_bytes: usize,
    /// Whether to permit only tools explicitly annotated `read_only_hint = true`.
    ///
    /// Unannotated and explicitly non-read-only tools are blocked when enabled.
    pub read_only_only: bool,
    /// Optional fail-closed policy guard: if `true`, blocks any tool that is NOT explicitly
    /// marked safe (`read_only_hint == Some(true)` or `destructive_hint == Some(false)`),
    /// matching the MCP specification default where `destructiveHint` defaults to `true`.
    pub deny_destructive: bool,
    /// Whether to strip common TypeScript type syntax (`: Type`, `as Type`, `satisfies Type`,
    /// `interface`, `type` aliases, and non-null `!`) before evaluating in QuickJS.
    /// Enabled by default (`true`) so LLM-generated TypeScript executes cleanly.
    /// One outer Markdown code fence is always removed, independently of this setting.
    pub strip_typescript: bool,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(10),
            max_steps: 10_000,
            memory_limit: 64 * 1024 * 1024,
            max_stack_size: 1024 * 1024,
            max_tool_calls: 50,
            max_console_entries: 200,
            max_console_bytes: 32 * 1024,
            read_only_only: false,
            deny_destructive: false,
            strip_typescript: true,
        }
    }
}

impl ExecutionConfig {
    /// Creates a new [`ExecutionConfigBuilder`].
    #[must_use]
    pub fn builder() -> ExecutionConfigBuilder {
        ExecutionConfigBuilder::default()
    }
}

/// Builder for [`ExecutionConfig`].
#[derive(Debug, Clone, Default)]
pub struct ExecutionConfigBuilder {
    inner: ExecutionConfig,
}

impl ExecutionConfigBuilder {
    /// Sets the wall-clock execution timeout.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.inner.timeout = timeout;
        self
    }

    /// Sets the step budget in QuickJS interrupt callbacks; `0` disables this limit.
    #[must_use]
    pub fn max_steps(mut self, max_steps: u64) -> Self {
        self.inner.max_steps = max_steps;
        self
    }

    /// Sets the QuickJS heap memory limit in bytes.
    #[must_use]
    pub fn memory_limit(mut self, bytes: usize) -> Self {
        self.inner.memory_limit = bytes;
        self
    }

    /// Sets the QuickJS call stack limit in bytes.
    #[must_use]
    pub fn max_stack_size(mut self, bytes: usize) -> Self {
        self.inner.max_stack_size = bytes;
        self
    }

    /// Sets the maximum number of MCP tool calls allowed per script run.
    #[must_use]
    pub fn max_tool_calls(mut self, max_calls: usize) -> Self {
        self.inner.max_tool_calls = max_calls;
        self
    }

    /// Sets the maximum number of `console.*` log entries captured.
    #[must_use]
    pub fn max_console_entries(mut self, max_entries: usize) -> Self {
        self.inner.max_console_entries = max_entries;
        self
    }

    /// Sets the maximum total UTF-8 byte budget for captured `console.*` logs.
    #[must_use]
    pub fn max_console_bytes(mut self, max_bytes: usize) -> Self {
        self.inner.max_console_bytes = max_bytes;
        self
    }

    /// Enables or disables read-only sandbox mode (blocks tools without `read_only_hint == Some(true)`).
    #[must_use]
    pub fn read_only_only(mut self, enable: bool) -> Self {
        self.inner.read_only_only = enable;
        self
    }

    /// Enables or disables fail-closed destructive tool blocking.
    ///
    /// Per the MCP specification, `destructiveHint` defaults to `true` when omitted.
    /// When enabled, only tools explicitly marked `read_only_hint == Some(true)` or
    /// `destructive_hint == Some(false)` are permitted.
    #[must_use]
    pub fn deny_destructive(mut self, enable: bool) -> Self {
        self.inner.deny_destructive = enable;
        self
    }

    /// Enables or disables lightweight TypeScript syntax erasure before QuickJS evaluation.
    ///
    /// One outer Markdown fence is always removed independently of this setting.
    #[must_use]
    pub fn strip_typescript(mut self, enable: bool) -> Self {
        self.inner.strip_typescript = enable;
        self
    }

    /// Builds the [`ExecutionConfig`].
    #[must_use]
    pub fn build(self) -> ExecutionConfig {
        self.inner
    }
}

/// Naming, descriptions, and server-instruction settings for synthesized meta-tools.
///
/// Defaults to `search_tools` and `execute_code`, built-in descriptions, and appending a concise
/// usage note to server instructions. Names should be distinct and must not collide with inner
/// tool names: meta-tool names take precedence in `call_tool`, and no uniqueness validation is
/// performed here. Search descriptions remain static across catalog builds.
#[derive(Debug, Clone)]
pub struct MetaToolsConfig {
    /// Tool name for discovery (default `"search_tools"`).
    pub search_tool_name: String,
    /// Tool name for sandboxed code execution (default `"execute_code"`).
    pub execute_tool_name: String,
    /// Optional custom description for `search_tools`.
    pub search_tool_description: Option<String>,
    /// Optional custom description for `execute_code`.
    pub execute_tool_description: Option<String>,
    /// Whether to append Code Mode usage guidance to `ServerConfig::instructions` (default `true`).
    pub append_server_instructions: bool,
}

impl Default for MetaToolsConfig {
    fn default() -> Self {
        Self {
            search_tool_name: "search_tools".to_string(),
            execute_tool_name: "execute_code".to_string(),
            search_tool_description: None,
            execute_tool_description: None,
            append_server_instructions: true,
        }
    }
}

/// Output formatting, optional structured content, and rendered-result truncation.
///
/// Structured-content flags default to `false`, JSON pretty-printing to `true`, and
/// `max_result_bytes` to 64 KiB. Structured keyword/exact search content has `total_matched`,
/// `hits`, `not_found`, and `group` fields. Hierarchical browse responses instead include `mode`,
/// visible `subgroups` and `tools`, entry counts, and truncation state. Structured execution
/// content is the complete [`ExecuteOutput`](crate::codemode::ExecuteOutput). None is truncated by
/// `max_result_bytes`.
#[derive(Debug, Clone)]
pub struct RenderConfig {
    /// Whether to attach the full `ExecuteOutput` as `CallToolResult::structured_content`.
    /// This is not truncated by `max_result_bytes`.
    pub include_structured_execute_result: bool,
    /// Whether to also populate `CallToolResult::structured_content` alongside rendered text for `search_tools`.
    pub include_structured_search_result: bool,
    /// Whether to pretty-print rendered result JSON (default `true`).
    pub pretty_json_result: bool,
    /// Maximum UTF-8 byte length of the serialized JSON return payload rendered into text output.
    ///
    /// Helps bound LLM context usage. Set to `0` for unlimited. The truncation marker is appended
    /// outside this budget. Structured content, console logs, and errors are not limited by it.
    /// Default is `64 KiB` (`65_536` bytes).
    pub max_result_bytes: usize,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            include_structured_execute_result: false,
            include_structured_search_result: false,
            pretty_json_result: true,
            max_result_bytes: 64 * 1024,
        }
    }
}

impl RenderConfig {
    /// Creates a new [`RenderConfigBuilder`].
    #[must_use]
    pub fn builder() -> RenderConfigBuilder {
        RenderConfigBuilder::default()
    }
}

/// Builder for [`RenderConfig`].
#[derive(Debug, Clone, Default)]
pub struct RenderConfigBuilder {
    inner: RenderConfig,
}

impl RenderConfigBuilder {
    /// Controls whether `execute_code` also attaches `structured_content`.
    #[must_use]
    pub fn include_structured_execute_result(mut self, enable: bool) -> Self {
        self.inner.include_structured_execute_result = enable;
        self
    }

    /// Controls whether `search_tools` also attaches `structured_content`.
    #[must_use]
    pub fn include_structured_search_result(mut self, enable: bool) -> Self {
        self.inner.include_structured_search_result = enable;
        self
    }

    /// Controls whether JSON result payloads are pretty-printed in rendered output.
    #[must_use]
    pub fn pretty_json_result(mut self, enable: bool) -> Self {
        self.inner.pretty_json_result = enable;
        self
    }

    /// Sets the maximum UTF-8 byte budget for rendered JSON result payloads (`0` = unlimited).
    #[must_use]
    pub fn max_result_bytes(mut self, max_bytes: usize) -> Self {
        self.inner.max_result_bytes = max_bytes;
        self
    }

    /// Builds the [`RenderConfig`].
    #[must_use]
    pub fn build(self) -> RenderConfig {
        self.inner
    }
}

/// Ordered exposure override for exact names and prefix patterns.
///
/// Patterns match original MCP tool names, not sanitized JavaScript paths:
///
/// | Pattern | Meaning |
/// | --- | --- |
/// | `*` | Every tool |
/// | `github.*` | `github` itself or names below `github` using the configured delimiter |
/// | `github*` | Raw string prefix match, including names such as `github-enterprise.list` |
/// | Anything else | Exact tool name |
///
/// Later matching rules in [`CodeModeConfig::exposure_overrides`] take precedence over earlier
/// rules, tool metadata, and the default exposure.
///
/// ```rust
/// use rmcp_router::codemode::{Exposure, ExposureRule};
///
/// let rule = ExposureRule { pattern: "github.*".into(), exposure: Exposure::ALL };
/// assert!(rule.matches("github.pr.create", Some(".")));
/// assert!(rule.matches("github", Some(".")));
/// assert!(!rule.matches("github-enterprise.list", Some(".")));
/// ```
#[derive(Debug, Clone)]
pub struct ExposureRule {
    /// Exact tool name or prefix glob such as `"github.*"` or `"github.pr.*"`.
    pub pattern: String,
    /// Exposure applied when the rule matches.
    pub exposure: Exposure,
}

impl ExposureRule {
    /// Checks a raw MCP tool name using an optional namespace delimiter.
    ///
    /// `None` defaults the `prefix.*` form to `.`. This method performs matching only; it does not
    /// apply exposure precedence or validate the configured exposure.
    #[must_use]
    pub fn matches(&self, tool_name: &str, delimiter: Option<&str>) -> bool {
        if self.pattern == "*" {
            return true;
        }
        if let Some(prefix) = self.pattern.strip_suffix(".*") {
            let sep = delimiter.unwrap_or(".");
            if tool_name == prefix {
                return true;
            }
            return tool_name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with(sep));
        }
        if let Some(prefix) = self.pattern.strip_suffix('*') {
            return tool_name.starts_with(prefix);
        }
        tool_name == self.pattern
    }
}

/// Complete immutable configuration used by [`CodeMode`](crate::codemode::CodeMode).
///
/// The defaults are root namespace `tools`, dot-delimited groups,
/// [`Exposure::CODE_MODE_ONLY`], no overrides, [`CatalogScope::Global`], at most 100 inner
/// `list_tools` pages, no group descriptions, a browse inline limit of 5, at most 20 browse
/// entries, instruction injection enabled, and the defaults of [`MetaToolsConfig`],
/// [`SearchConfig`], [`ExecutionConfig`], and [`RenderConfig`]. Prefer [`CodeModeConfig::builder`] or the more
/// convenient [`CodeModeBuilder`](crate::codemode::CodeModeBuilder) for construction.
///
/// Exposure precedence is last matching override, then tool metadata, then `default_exposure`.
/// Building this value does not validate the namespace or tools. Use explicit catalog validation
/// to reject invalid roots, collisions, unreachable exposure, or dangling schema references.
#[derive(Debug, Clone)]
pub struct CodeModeConfig {
    /// Root JS/TS namespace (default `"tools"`).
    pub namespace: String,
    /// Strategy for splitting tool names into nested namespaces.
    pub namespace_strategy: NamespaceStrategy,
    /// Default exposure for tools without a `Tool.meta` or builder override.
    pub default_exposure: Exposure,
    /// Ordered exposure overrides (later rules win).
    pub exposure_overrides: Vec<ExposureRule>,
    /// Caching scope for the compiled tool catalog (default [`CatalogScope::Global`]).
    pub catalog_scope: CatalogScope,
    /// Maximum inner `list_tools` pages followed during one catalog build (default 100).
    ///
    /// The builder clamps this to at least one. The limit bounds work against misbehaving
    /// pagination; once it is reached, later cursor pages are not included in that catalog.
    pub max_list_pages: usize,
    /// Descriptions for group prefixes, keyed by their dotted JavaScript path without the root.
    ///
    /// Keys are normalized by builders and iterated deterministically. Descriptions are used by
    /// hierarchical browsing and the optional top-level server-instructions overview.
    pub group_descriptions: BTreeMap<String, String>,
    /// Maximum number of visible tools that browse mode expands directly to full definitions.
    /// Zero disables this short-circuit. Defaults to 5.
    pub browse_inline_limit: usize,
    /// Default maximum number of subgroup and tool entries shown per browse level. Defaults to 20.
    pub browse_max_entries: usize,
    /// Whether to append the top-level group overview to server instructions. Defaults to `true`.
    pub inject_instructions: bool,
    /// Meta-tool naming and instructions configuration.
    pub meta_tools: MetaToolsConfig,
    /// BM25F search configuration.
    pub search: SearchConfig,
    /// Sandboxed JavaScript execution configuration.
    pub execution: ExecutionConfig,
    /// Output template rendering configuration.
    pub render: RenderConfig,
}

impl Default for CodeModeConfig {
    fn default() -> Self {
        Self {
            namespace: "tools".to_string(),
            namespace_strategy: NamespaceStrategy::default(),
            default_exposure: Exposure::CODE_MODE_ONLY,
            exposure_overrides: Vec::new(),
            catalog_scope: CatalogScope::Global,
            max_list_pages: 100,
            group_descriptions: BTreeMap::new(),
            browse_inline_limit: 5,
            browse_max_entries: 20,
            inject_instructions: true,
            meta_tools: MetaToolsConfig::default(),
            search: SearchConfig::default(),
            execution: ExecutionConfig::default(),
            render: RenderConfig::default(),
        }
    }
}

impl CodeModeConfig {
    /// Creates a new [`CodeModeConfigBuilder`].
    #[must_use]
    pub fn builder() -> CodeModeConfigBuilder {
        CodeModeConfigBuilder::default()
    }

    /// Returns the delimiter only for a non-empty [`NamespaceStrategy::Delimiter`].
    ///
    /// Flat, custom, and empty-delimiter strategies return `None`.
    #[must_use]
    pub fn delimiter(&self) -> Option<&str> {
        match &self.namespace_strategy {
            NamespaceStrategy::Delimiter(s) if !s.is_empty() => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Builder for [`CodeModeConfig`].
#[derive(Debug, Clone, Default)]
pub struct CodeModeConfigBuilder {
    inner: CodeModeConfig,
}

impl CodeModeConfigBuilder {
    /// Sets the root JS/TS namespace (default `"tools"`).
    #[must_use]
    pub fn namespace(mut self, namespace: impl Into<String>) -> Self {
        self.inner.namespace = namespace.into();
        self
    }

    /// Sets the [`NamespaceStrategy`].
    #[must_use]
    pub fn namespace_strategy(mut self, strategy: NamespaceStrategy) -> Self {
        self.inner.namespace_strategy = strategy;
        self
    }

    /// Sets the default [`Exposure`] for unannotated tools.
    #[must_use]
    pub fn default_exposure(mut self, exposure: Exposure) -> Self {
        self.inner.default_exposure = exposure;
        self
    }

    /// Appends an override for an exact tool name or prefix pattern.
    ///
    /// Later appended rules win when several rules match. See [`ExposureRule`] for pattern syntax.
    #[must_use]
    pub fn override_exposure(mut self, pattern: impl Into<String>, exposure: Exposure) -> Self {
        self.inner.exposure_overrides.push(ExposureRule { pattern: pattern.into(), exposure });
        self
    }

    /// Sets the [`CatalogScope`] controlling multi-tenant / per-request catalog caching.
    #[must_use]
    pub fn catalog_scope(mut self, scope: CatalogScope) -> Self {
        self.inner.catalog_scope = scope;
        self
    }

    /// Sets the maximum inner `list_tools` pages followed per build, clamped to at least one.
    #[must_use]
    pub fn max_list_pages(mut self, max_pages: usize) -> Self {
        self.inner.max_list_pages = max_pages.max(1);
        self
    }

    /// Adds or replaces a group description. Trailing glob and separator characters are removed.
    #[must_use]
    pub fn group_description(
        mut self,
        prefix: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        let key = normalize_group_key(&prefix.into());
        self.inner.group_descriptions.insert(key, description.into());
        self
    }

    /// Adds or replaces group descriptions from an iterator.
    #[must_use]
    pub fn group_descriptions<I, K, V>(mut self, descriptions: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (prefix, description) in descriptions {
            self = self.group_description(prefix, description);
        }
        self
    }

    /// Sets the small-match threshold for expanding browse results to full definitions.
    /// Zero disables the short-circuit.
    #[must_use]
    pub fn browse_inline_limit(mut self, limit: usize) -> Self {
        self.inner.browse_inline_limit = limit;
        self
    }

    /// Sets the default maximum number of entries displayed per browse level.
    #[must_use]
    pub fn browse_max_entries(mut self, limit: usize) -> Self {
        self.inner.browse_max_entries = limit;
        self
    }

    /// Controls whether the top-level group overview is appended to server instructions.
    #[must_use]
    pub fn inject_instructions(mut self, enabled: bool) -> Self {
        self.inner.inject_instructions = enabled;
        self
    }

    /// Sets the [`MetaToolsConfig`].
    #[must_use]
    pub fn meta_tools(mut self, meta_tools: MetaToolsConfig) -> Self {
        self.inner.meta_tools = meta_tools;
        self
    }

    /// Sets the [`SearchConfig`].
    #[must_use]
    pub fn search(mut self, search: SearchConfig) -> Self {
        self.inner.search = search;
        self
    }

    /// Sets the [`ExecutionConfig`].
    #[must_use]
    pub fn execution(mut self, execution: ExecutionConfig) -> Self {
        self.inner.execution = execution;
        self
    }

    /// Sets the [`RenderConfig`].
    #[must_use]
    pub fn render(mut self, render: RenderConfig) -> Self {
        self.inner.render = render;
        self
    }

    /// Builds the [`CodeModeConfig`].
    #[must_use]
    pub fn build(self) -> CodeModeConfig {
        self.inner
    }
}
