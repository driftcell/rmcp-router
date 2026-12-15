//! Code execution, tool invocation, and structured runtime results.
//!
//! The `execute_code` meta-tool accepts an async JavaScript function body through
//! [`ExecuteCodeParams`]. A [`CodeExecutor`] receives that source together with the exact
//! [`ToolBinding`] allowlist for the current catalog, a [`ToolInvoker`] connected to the inner
//! MCP server, resource policy in [`ExecutionConfig`], and cooperative cancellation. It returns
//! an [`ExecuteOutput`] for both successful scripts and expected execution failures.
//!
//! With `quickjs`, `QuickJsExecutor` supplies the default implementation. Other runtimes can be
//! installed with [`CodeModeBuilder::executor`](crate::codemode::CodeModeBuilder::executor), including in
//! builds with no default features. Rendering execution output is deliberately separate; see
//! [`OutputRenderer`](crate::codemode::OutputRenderer).
//!
//! # Script model
//!
//! ```javascript
//! const repositories = await tools.github.repo.list({ owner: "example" });
//! console.log(`found ${repositories.length} repositories`);
//! return repositories.map(({ name, url }) => ({ name, url }));
//! ```
//!
//! The default executor supports top-level `await`, `Promise.all`, explicit `return`, and
//! `console.log/info/warn/error/debug`. [`preprocess_code`](crate::codemode::runtime::preprocess::preprocess_code) can remove one Markdown fence and
//! common erasable TypeScript syntax before evaluation; it is not a TypeScript compiler.
//!
//! # Errors and limits
//!
//! Expected failures such as timeout, cancellation, policy denial, or an invoked tool returning
//! an error are represented by [`ExecuteOutput::error`] and [`ExecutionErrorKind`], not by a
//! transport-level MCP failure. Logs captured before a failure remain available in the output.
//! Configuration defaults and zero-value behavior are documented on [`ExecutionConfig`].
//!
//! # Implementing an executor
//!
//! A custom executor is responsible for the complete security contract: expose only `bindings`,
//! enforce annotation policies and tool-call limits, honor timeout/cancellation, bound runtime
//! resources and output, and populate logs, duration, and call counts honestly. The supplied
//! [`ToolInvoker`] is a host capability, not a sandbox. Review the runtime sandbox boundaries before executing untrusted code.

pub mod console;
pub mod omission;
pub mod preprocess;
#[cfg(feature = "quickjs")]
#[cfg_attr(docsrs, doc(cfg(feature = "quickjs")))]
pub mod quickjs;

pub use omission::{LogsOmission, OutputOmission};

use std::fmt;
use std::sync::Arc;

use rmcp::model::ToolAnnotations;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::codemode::config::ExecutionConfig;
use crate::codemode::error::ExecutionErrorKind;

#[cfg(feature = "quickjs")]
#[cfg_attr(docsrs, doc(cfg(feature = "quickjs")))]
pub use quickjs::QuickJsExecutor;

pub(crate) fn read_only_allowed(annotations: Option<&ToolAnnotations>) -> bool {
    annotations.and_then(|value| value.read_only_hint) == Some(true)
}

pub(crate) fn explicitly_non_destructive(annotations: Option<&ToolAnnotations>) -> bool {
    annotations.is_some_and(|value| {
        value.read_only_hint == Some(true) || value.destructive_hint == Some(false)
    })
}

pub(crate) fn execution_policy_allows(
    annotations: Option<&ToolAnnotations>,
    config: &ExecutionConfig,
) -> bool {
    (!config.read_only_only || read_only_allowed(annotations))
        && (!config.deny_destructive || explicitly_non_destructive(annotations))
}

/// Parameters accepted by the `execute_code` meta-tool.
///
/// The wrapper evaluates `code` as the body of an async function. Use top-level `await` for
/// tools and `return value` for a result; falling off the end produces `null` in the default
/// executor.
///
/// ```rust
/// use rmcp_router::codemode::ExecuteCodeParams;
///
/// let params: ExecuteCodeParams = serde_json::from_value(serde_json::json!({
///     "code": "const health = await tools.system.health({}); return health;"
/// }))?;
/// assert!(params.code.starts_with("const health"));
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
pub struct ExecuteCodeParams {
    /// JavaScript (or TypeScript with erasable type annotations) code body.
    /// Supports top-level `await`; return output with `return { ... }`.
    pub code: String,
}

/// Severity level for a captured `console.*` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConsoleLevel {
    /// `console.log(...)`
    Log,
    /// `console.info(...)`
    Info,
    /// `console.warn(...)`
    Warn,
    /// `console.error(...)`
    Error,
    /// `console.debug(...)`
    Debug,
}

impl fmt::Display for ConsoleLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Log => "log",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
            Self::Debug => "debug",
        };
        f.write_str(s)
    }
}

/// A single captured `console.*` log line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsoleEntry {
    /// Log level (`log`, `info`, `warn`, `error`, `debug`).
    pub level: ConsoleLevel,
    /// Formatted message string.
    pub message: String,
}

/// Structured execution failure details returned inside [`ExecuteOutput`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecuteError {
    /// Categorized error kind.
    pub kind: ExecutionErrorKind,
    /// Human-readable error message.
    pub message: String,
    /// Optional JavaScript stack trace.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stack: Option<String>,
}

impl ExecuteError {
    /// Creates an [`ExecuteError`] with no stack trace.
    #[must_use]
    pub fn new(kind: ExecutionErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), stack: None }
    }
}

/// Complete outcome of a single `execute_code` invocation.
///
/// This is a value rather than a `Result`: a script that fails normally has `ok == false`,
/// `result == null`, and a populated [`ExecuteOutput::error`]. Serialization of JavaScript
/// values into [`ExecuteOutput::result`] is runtime-specific; `QuickJsExecutor` documents its
/// conversions for values JSON cannot represent directly.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ExecuteOutput {
    /// Whether the script completed without uncaught errors or resource violations.
    pub ok: bool,
    /// JSON value returned by the script's `return ...` statement (`null` on error or implicit return).
    pub result: Value,
    /// Failure details when `ok == false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ExecuteError>,
    /// Retained `console.*` logs captured before completion or failure, ordered head then tail.
    pub logs: Vec<ConsoleEntry>,
    /// `true` if `console.*` output was truncated due to entry or byte limits.
    pub logs_truncated: bool,
    /// Exact console omission counts and the head/tail split in [`ExecuteOutput::logs`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logs_omission: Option<LogsOmission>,
    /// Wall-clock execution duration in milliseconds.
    pub duration_ms: u64,
    /// Number of MCP tool invocations attempted during this run.
    pub tool_calls: usize,
}

impl ExecuteOutput {
    /// Creates a successful [`ExecuteOutput`] with empty logs and zero counters.
    #[must_use]
    pub fn success(result: Value) -> Self {
        Self {
            ok: true,
            result,
            error: None,
            logs: Vec::new(),
            logs_truncated: false,
            logs_omission: None,
            duration_ms: 0,
            tool_calls: 0,
        }
    }

    /// Creates a failed [`ExecuteOutput`] carrying `error`, empty logs, and zero counters.
    #[must_use]
    pub fn failure(error: ExecuteError) -> Self {
        Self {
            ok: false,
            result: Value::Null,
            error: Some(error),
            logs: Vec::new(),
            logs_truncated: false,
            logs_omission: None,
            duration_ms: 0,
            tool_calls: 0,
        }
    }
}

/// Metadata binding an authorized MCP tool into the JavaScript namespace tree.
#[derive(Debug, Clone)]
pub struct ToolBinding {
    /// Original MCP tool name passed to `ServerHandler::call_tool`.
    pub mcp_name: String,
    /// Sanitized path segments including root namespace (e.g. `["tools", "github", "create_pr"]`).
    pub path_segments: Vec<String>,
    /// Optional tool annotations used for sandbox policy enforcement (`read_only_only`, `deny_destructive`).
    pub annotations: Option<ToolAnnotations>,
}

/// Error returned by [`ToolInvoker::invoke`].
///
/// The executor should preserve `kind` when translating the invocation failure into script or
/// structured execution errors. Common kinds are [`ExecutionErrorKind::ToolError`],
/// [`ExecutionErrorKind::PolicyDenied`], [`ExecutionErrorKind::ToolCallLimit`], and
/// [`ExecutionErrorKind::Internal`]; cancellation, timeout, and runtime failures are also valid.
#[derive(Debug, Clone)]
pub struct ToolInvokeError {
    /// Categorized invocation failure preserved by the execution bridge.
    pub kind: ExecutionErrorKind,
    /// Error message surfaced into JavaScript as an `Error`.
    pub message: String,
}

/// Dyn-compatible async host bridge used by an executor to invoke MCP tools.
///
/// Implementations receive original MCP names, not JavaScript paths. Calls may be concurrent:
/// the default executor uses them for `Promise.all`, so implementations and returned futures
/// must be `Send`. A call with no arguments is normalized to `Some(empty_map)` by the default
/// JavaScript bridge.
///
/// On success, return the tool's unpacked JSON value. On failure, return [`ToolInvokeError`]
/// with the most specific category and a message suitable for an agent. The invoker does not
/// decide which names are allowed; the [`CodeExecutor`] must enforce its [`ToolBinding`]
/// allowlist and annotation policies before calling this trait.
#[cfg(not(feature = "local"))]
pub trait ToolInvoker: Send + Sync {
    /// Invokes an MCP tool by its original name and returns its unpacked JSON value.
    ///
    /// The future borrows both the invoker and tool name for its lifetime. Implementations
    /// should honor their own request cancellation and avoid blocking the async executor.
    fn invoke<'a>(
        &'a self,
        mcp_tool_name: &'a str,
        arguments: Option<Map<String, Value>>,
    ) -> crate::BoxFuture<'a, Result<Value, ToolInvokeError>>;
}

#[cfg(feature = "local")]
#[allow(missing_docs)]
pub trait ToolInvoker {
    /// Invokes an MCP tool by its original name and returns its unpacked JSON value.
    fn invoke<'a>(
        &'a self,
        mcp_tool_name: &'a str,
        arguments: Option<Map<String, Value>>,
    ) -> crate::BoxFuture<'a, Result<Value, ToolInvokeError>>;
}

/// Pluggable execution backend for the `execute_code` meta-tool.
///
/// `QuickJsExecutor` is used automatically with the `quickjs` feature (included in `codemode`).
/// A custom implementation can target another JavaScript engine or an external isolation mechanism
/// and is installed with [`CodeModeBuilder::executor`](crate::codemode::CodeModeBuilder::executor).
///
/// # Implementation contract
///
/// - Treat `bindings` as the complete tool allowlist and map JavaScript paths to their original
///   MCP names. Do not invoke arbitrary names through `invoker`.
/// - Enforce [`ExecutionConfig::read_only_only`], [`ExecutionConfig::deny_destructive`],
///   tool-call, time, memory, stack, and console limits as applicable to the backend.
/// - Observe `cancel` cooperatively, including while a tool call is in flight.
/// - Return expected script/tool/resource failures in [`ExecuteOutput::error`] rather than
///   panicking. Preserve [`ExecutionErrorKind`] from [`ToolInvokeError`] where possible.
/// - Apply output bounds and serialization rules appropriate to the runtime, and populate
///   duration, tool-call count, logs, and truncation metadata accurately. When logs are truncated,
///   set [`ExecuteOutput::logs_omission`] so renderers can place the omission notice between the
///   retained head and tail entries.
///
/// The source string is passed **before** preprocessing. Use [`preprocess_code`](crate::codemode::runtime::preprocess::preprocess_code) when Markdown
/// fences and lightweight TypeScript erasure should match the default executor.
#[cfg(not(feature = "local"))]
pub trait CodeExecutor: Send + Sync {
    /// Executes one script with an explicit tool allowlist and cancellation scope.
    ///
    /// Dropping the returned future is not a substitute for honouring the cancellation token;
    /// implementations should define and document their cleanup behavior.
    fn execute<'a>(
        &'a self,
        code: &'a str,
        bindings: &'a [ToolBinding],
        invoker: Arc<dyn ToolInvoker>,
        config: &'a ExecutionConfig,
        cancel: CancellationToken,
    ) -> crate::BoxFuture<'a, ExecuteOutput>;
}

#[cfg(feature = "local")]
#[allow(missing_docs)]
pub trait CodeExecutor {
    /// Executes one script with an explicit tool allowlist and cancellation scope.
    fn execute<'a>(
        &'a self,
        code: &'a str,
        bindings: &'a [ToolBinding],
        invoker: Arc<dyn ToolInvoker>,
        config: &'a ExecutionConfig,
        cancel: CancellationToken,
    ) -> crate::BoxFuture<'a, ExecuteOutput>;
}

impl<T: CodeExecutor + ?Sized> CodeExecutor for Arc<T> {
    fn execute<'a>(
        &'a self,
        code: &'a str,
        bindings: &'a [ToolBinding],
        invoker: Arc<dyn ToolInvoker>,
        config: &'a ExecutionConfig,
        cancel: CancellationToken,
    ) -> crate::BoxFuture<'a, ExecuteOutput> {
        (**self).execute(code, bindings, invoker, config, cancel)
    }
}

#[cfg(not(feature = "quickjs"))]
pub(crate) struct UnavailableExecutor;

#[cfg(not(feature = "quickjs"))]
impl CodeExecutor for UnavailableExecutor {
    fn execute<'a>(
        &'a self,
        _code: &'a str,
        _bindings: &'a [ToolBinding],
        _invoker: Arc<dyn ToolInvoker>,
        _config: &'a ExecutionConfig,
        _cancel: CancellationToken,
    ) -> crate::BoxFuture<'a, ExecuteOutput> {
        Box::pin(std::future::ready(ExecuteOutput::failure(ExecuteError {
            kind: ExecutionErrorKind::Internal,
            message: "no CodeExecutor is configured: enable the `quickjs` feature or install a custom executor via `CodeModeBuilder::executor(...)`".to_string(),
            stack: None,
        })))
    }
}
