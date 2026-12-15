//! Configuration types and builders for catalogs, discovery, execution, and rendering.
//!
//! Most applications configure Code Mode fluently through [`CodeModeBuilder`](crate::codemode::CodeModeBuilder)
//! via [`crate::McpServer::codemode`] rather than constructing [`CodeModeConfig`]
//! field by field.
//!
//! # Exposure and precedence
//!
//! [`Exposure`] controls three independent surfaces. Per-tool and per-group exposure policies are
//! declared on [`crate::McpRouter`] and `#[tool_fn(exposure = ...)]` and read directly from
//! [`crate::RouterManifest`]. Any route without an explicit exposure falls back to
//! [`CodeModeConfig::default_exposure`] (default [`Exposure::CODE_MODE_ONLY`]).

use std::time::Duration;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use crate::Exposure;
use crate::codemode::search::HybridSearchConfig;

pub(crate) fn normalize_group_key(raw: &str) -> String {
    let mut key = raw.trim();
    if key.chars().all(|c| c == '*') {
        return String::new();
    }
    loop {
        let stripped = if let Some(value) = key.strip_suffix(".**") {
            value
        } else if let Some(value) = key.strip_suffix(".*") {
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
/// | `name` | 3.0 | `keywords` | 2.5 |
/// | `description` | 1.5 | `schema_names` | 1.2 |
/// | `schema_descriptions` | 0.8 | `k1` | 1.2 |
/// | `b_name` | 0.3 | `b_keywords` | 0.3 |
/// | `b_description` | 0.6 | `b_schema_names` | 0.4 |
/// | `b_schema_descriptions` | 0.7 | | |
///
/// Increase a field weight to boost matches in that field. `b` controls field-length
/// normalization (conventionally `0..=1`) and `k1` controls term-frequency saturation. Values are
/// passed to the scoring formula without validation, so tune them deliberately and test ranking
/// against representative queries.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Bm25fWeights {
    /// Weight for tool name, namespace segments, `Tool::title`, and `annotations.title`.
    pub name: f64,
    /// Weight for search-only `search_keywords` declared on `#[tool_fn]` / [`crate::ToolSpec`].
    pub keywords: f64,
    /// Weight for tool-level `description`.
    pub description: f64,
    /// Weight for input/output JSON Schema property names.
    pub schema_names: f64,
    /// Weight for input/output JSON Schema field descriptions and enum literals.
    pub schema_descriptions: f64,
    /// Length normalization parameter `b` for the `name` field.
    pub b_name: f64,
    /// Length normalization parameter `b` for the `keywords` field.
    pub b_keywords: f64,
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
            keywords: 2.5,
            description: 1.5,
            schema_names: 1.2,
            schema_descriptions: 0.8,
            b_name: 0.3,
            b_keywords: 0.3,
            b_description: 0.6,
            b_schema_names: 0.4,
            b_schema_descriptions: 0.7,
            k1: 1.2,
        }
    }
}

impl Bm25fWeights {
    /// Creates a new [`Bm25fWeightsBuilder`] initialized with [`Bm25fWeights::default`].
    #[must_use]
    pub fn builder() -> Bm25fWeightsBuilder {
        Bm25fWeightsBuilder::default()
    }
}

/// Builder for [`Bm25fWeights`].
#[derive(Debug, Clone, Default)]
pub struct Bm25fWeightsBuilder {
    inner: Bm25fWeights,
}

impl Bm25fWeightsBuilder {
    /// Sets the weight for tool name, namespace segments, `Tool::title`, and `annotations.title`.
    #[must_use]
    pub fn name(mut self, value: f64) -> Self {
        self.inner.name = value;
        self
    }

    /// Sets the weight for search-only `search_keywords`.
    #[must_use]
    pub fn keywords(mut self, value: f64) -> Self {
        self.inner.keywords = value;
        self
    }

    /// Sets the weight for tool-level `description`.
    #[must_use]
    pub fn description(mut self, value: f64) -> Self {
        self.inner.description = value;
        self
    }

    /// Sets the weight for input/output JSON Schema property names.
    #[must_use]
    pub fn schema_names(mut self, value: f64) -> Self {
        self.inner.schema_names = value;
        self
    }

    /// Sets the weight for input/output JSON Schema field descriptions and enum literals.
    #[must_use]
    pub fn schema_descriptions(mut self, value: f64) -> Self {
        self.inner.schema_descriptions = value;
        self
    }

    /// Sets the length normalization parameter `b` for the `name` field.
    #[must_use]
    pub fn b_name(mut self, value: f64) -> Self {
        self.inner.b_name = value;
        self
    }

    /// Sets the length normalization parameter `b` for the `keywords` field.
    #[must_use]
    pub fn b_keywords(mut self, value: f64) -> Self {
        self.inner.b_keywords = value;
        self
    }

    /// Sets the length normalization parameter `b` for the `description` field.
    #[must_use]
    pub fn b_description(mut self, value: f64) -> Self {
        self.inner.b_description = value;
        self
    }

    /// Sets the length normalization parameter `b` for the `schema_names` field.
    #[must_use]
    pub fn b_schema_names(mut self, value: f64) -> Self {
        self.inner.b_schema_names = value;
        self
    }

    /// Sets the length normalization parameter `b` for the `schema_descriptions` field.
    #[must_use]
    pub fn b_schema_descriptions(mut self, value: f64) -> Self {
        self.inner.b_schema_descriptions = value;
        self
    }

    /// Sets the term-frequency saturation parameter `k1`.
    #[must_use]
    pub fn k1(mut self, value: f64) -> Self {
        self.inner.k1 = value;
        self
    }

    /// Builds the configured [`Bm25fWeights`].
    #[must_use]
    pub fn build(self) -> Bm25fWeights {
        self.inner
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
/// configuration, construct a new wrapper or call [`Catalog::from_manifest`](crate::codemode::Catalog::from_manifest) with
/// the new configuration. Catalog invalidation only refreshes tool data under the existing
/// configuration.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SearchConfig {
    /// Default output format when the caller omits `format`.
    pub default_format: SearchFormat,
    /// Default maximum number of tools returned when `limit` is omitted.
    pub default_limit: usize,
    /// Hard upper bound on `limit`. Zero is treated as one, including direct field mutation.
    pub max_limit: usize,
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
/// | `max_concurrent_executions` | `16` (`0` = unlimited) | | |
///
/// `max_steps = 0` disables the step limit, `max_tool_calls = 0` denies every tool call, and a
/// zero console entry/byte budget omits every entry. Console collection retains a prefix plus a
/// rolling tail so failures near the end remain visible. Within `ExecutionConfig`, other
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
#[non_exhaustive]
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
    /// Maximum retained `console.*` entries across the prefix and rolling tail. `0` omits every entry.
    pub max_console_entries: usize,
    /// Maximum total UTF-8 message bytes retained across `console.*` entries.
    ///
    /// The collector retains an early prefix using at most half of this budget and a rolling tail
    /// using the remainder. Truncation markers are additional to this budget. Zero omits every
    /// entry.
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
    /// Maximum number of concurrent `execute_code` runs allowed by [`CodeMode`](crate::codemode::CodeMode).
    ///
    /// Defaults to `16` to prevent burst timeouts from saturating Tokio's blocking thread pool
    /// or QuickJS heap memory. Set to `0` to disable the concurrency cap.
    pub max_concurrent_executions: usize,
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
            max_concurrent_executions: 16,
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

    /// Sets the maximum number of concurrent `execute_code` executions (`0` = unlimited).
    #[must_use]
    pub fn max_concurrent_executions(mut self, limit: usize) -> Self {
        self.inner.max_concurrent_executions = limit;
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
#[non_exhaustive]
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

impl MetaToolsConfig {
    /// Creates a new [`MetaToolsConfigBuilder`].
    #[must_use]
    pub fn builder() -> MetaToolsConfigBuilder {
        MetaToolsConfigBuilder::default()
    }
}

/// Builder for [`MetaToolsConfig`].
#[derive(Debug, Clone, Default)]
pub struct MetaToolsConfigBuilder {
    inner: MetaToolsConfig,
}

impl MetaToolsConfigBuilder {
    /// Sets the tool name for discovery (default `"search_tools"`).
    #[must_use]
    pub fn search_tool_name(mut self, name: impl Into<String>) -> Self {
        self.inner.search_tool_name = name.into();
        self
    }

    /// Sets the tool name for sandboxed code execution (default `"execute_code"`).
    #[must_use]
    pub fn execute_tool_name(mut self, name: impl Into<String>) -> Self {
        self.inner.execute_tool_name = name.into();
        self
    }

    /// Sets a custom description for `search_tools`.
    #[must_use]
    pub fn search_tool_description(mut self, description: impl Into<String>) -> Self {
        self.inner.search_tool_description = Some(description.into());
        self
    }

    /// Sets a custom description for `execute_code`.
    #[must_use]
    pub fn execute_tool_description(mut self, description: impl Into<String>) -> Self {
        self.inner.execute_tool_description = Some(description.into());
        self
    }

    /// Controls whether Code Mode usage guidance is appended to `ServerConfig::instructions`.
    #[must_use]
    pub fn append_server_instructions(mut self, enable: bool) -> Self {
        self.inner.append_server_instructions = enable;
        self
    }

    /// Builds the [`MetaToolsConfig`].
    #[must_use]
    pub fn build(self) -> MetaToolsConfig {
        self.inner
    }
}

/// Output formatting, optional structured content, and rendered-result truncation.
///
/// Structured-content flags default to `false`, JSON pretty-printing to `false`, and
/// `max_result_bytes` to 64 KiB. Structured keyword/exact search content has `total_matched`,
/// `hits`, `not_found`, and `group` fields. Hierarchical browse responses instead include `mode`,
/// visible `subgroups` and `tools`, entry counts, and truncation state. Structured execution
/// content is the complete [`ExecuteOutput`](crate::codemode::ExecuteOutput). None is truncated by
/// `max_result_bytes`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RenderConfig {
    /// Whether to attach the full `ExecuteOutput` as `CallToolResult::structured_content`.
    /// This is not truncated by `max_result_bytes`.
    pub include_structured_execute_result: bool,
    /// Whether to also populate `CallToolResult::structured_content` alongside rendered text for `search_tools`.
    pub include_structured_search_result: bool,
    /// Whether to pretty-print rendered result JSON (default `false`; compact JSON is
    /// smaller for agent-visible output and parses identically).
    pub pretty_json_result: bool,
    /// Maximum retained UTF-8 byte length of the serialized JSON return payload rendered into text
    /// output.
    ///
    /// Helps bound LLM context usage. Set to `0` for unlimited. When exceeded, the head and tail of
    /// the serialized JSON are retained and an omission notice is inserted between them outside
    /// this budget. Structured content, console logs, and errors are not limited by it.
    /// Default is `64 KiB` (`65_536` bytes).
    pub max_result_bytes: usize,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            include_structured_execute_result: false,
            include_structured_search_result: false,
            pretty_json_result: false,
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

/// Complete immutable configuration used by [`CodeMode`](crate::codemode::CodeMode).
///
/// The defaults are root namespace `tools`, [`Exposure::CODE_MODE_ONLY`] for routes without an
/// explicit [`crate::McpRouter`] exposure, a browse inline limit of 5, at most 20 browse entries,
/// instruction injection enabled, and the defaults of [`MetaToolsConfig`], [`SearchConfig`],
/// [`ExecutionConfig`], and [`RenderConfig`]. Prefer [`CodeModeConfig::builder`] or
/// [`CodeModeBuilder`](crate::codemode::CodeModeBuilder) for construction.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CodeModeConfig {
    /// Root JS/TS namespace (default `"tools"`).
    pub namespace: String,
    /// Default exposure for routes without an explicit or group-inherited [`Exposure`].
    pub default_exposure: Exposure,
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
    /// Hybrid / vector search configuration used when an [`Embedder`](crate::codemode::Embedder)
    /// or [`Reranker`](crate::codemode::Reranker) is configured.
    pub hybrid_search: HybridSearchConfig,
    /// Sandboxed JavaScript execution configuration.
    pub execution: ExecutionConfig,
    /// Output template rendering configuration.
    pub render: RenderConfig,
}

impl Default for CodeModeConfig {
    fn default() -> Self {
        Self {
            namespace: "tools".to_string(),
            default_exposure: Exposure::CODE_MODE_ONLY,
            browse_inline_limit: 5,
            browse_max_entries: 20,
            inject_instructions: true,
            meta_tools: MetaToolsConfig::default(),
            search: SearchConfig::default(),
            hybrid_search: HybridSearchConfig::default(),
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

    /// Sets the default [`Exposure`] for routes without an explicit exposure on the router.
    #[must_use]
    pub fn default_exposure(mut self, exposure: Exposure) -> Self {
        self.inner.default_exposure = exposure;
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

    /// Sets the [`HybridSearchConfig`].
    #[must_use]
    pub fn hybrid_search(mut self, hybrid_search: HybridSearchConfig) -> Self {
        self.inner.hybrid_search = hybrid_search;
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
