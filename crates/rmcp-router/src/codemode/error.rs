//! Validation diagnostics and execution error categories.
//!
//! The crate separates failures by the layer that handles them:
//!
//! | Failure | Representation |
//! | --- | --- |
//! | Router compilation or separator failure | [`CodeModeError::Router`] wrapping [`crate::RouterError`] |
//! | Invalid catalog structure | [`CodeModeError::Validation`] containing [`ValidationError`] values |
//! | Schema conversion in a custom flow | [`CodeModeError::Schema`] |
//! | Search / embedding / reranking backend failure | [`CodeModeError::Search`], mapped by the server to an internal MCP error |
//! | Renderer failure | [`CodeModeError::Render`], mapped by the server to an internal MCP error |
//! | Inner MCP list/fetch failure during explicit validation | [`CodeModeError::Mcp`] |
//! | Script timeout, policy denial, tool failure, and similar expected execution outcomes | [`ExecuteOutput::error`](crate::codemode::ExecuteOutput::error) with [`ExecutionErrorKind`] |
//! | Invalid meta-tool parameters | `rmcp::ErrorData` with invalid-parameters semantics |
//!
//! Catalog validation runs automatically during `McpRouter::try_into_codemode*` and can also be
//! inspected via [`CodeMode::validate`](crate::codemode::CodeMode::validate). Normal script
//! failures do not become [`CodeModeError::Execution`]; that variant is available to custom
//! execution flows that need a top-level error. This distinction lets an MCP client receive a
//! structured, self-correctable execution result without losing the session.

use std::fmt;

/// Top-level error for explicit validation, schema/render extensions, and MCP conversion.
///
/// Most server request handling uses MCP errors or structured execution output instead. Match on
/// the variant to decide whether to fix tool declarations, rendering code, or transport setup.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CodeModeError {
    /// Router validation, server compilation, or separator compatibility error.
    #[error(transparent)]
    Router(#[from] crate::RouterError),

    /// One or more structural errors returned by explicit catalog validation.
    #[error("catalog validation failed with {} error(s): {}", .0.len(), format_validation_errors(.0))]
    Validation(Vec<ValidationError>),

    /// JSON Schema conversion failed in a custom schema flow.
    ///
    /// The built-in declaration generator reports unresolved references as validation diagnostics
    /// instead of constructing this variant.
    #[error("schema conversion error: {0}")]
    Schema(String),

    /// A custom execution flow failed before producing structured output.
    ///
    /// The built-in `QuickJsExecutor` instead returns [`ExecuteOutput`](crate::codemode::ExecuteOutput) with
    /// [`ExecutionErrorKind`] so script failures remain self-correctable by the client.
    #[error("code execution error ({kind}): {message}")]
    Execution {
        /// Structured category of execution failure.
        kind: ExecutionErrorKind,
        /// Human-readable error message.
        message: String,
    },

    /// A search, embedding, or reranking backend failed during index construction or live search.
    #[error("search backend error: {0}")]
    Search(String),

    /// An [`OutputRenderer`](crate::codemode::OutputRenderer) could not produce agent-facing text.
    ///
    /// The server maps this to an internal MCP error rather than returning partial output.
    #[error("output rendering error: {0}")]
    Render(String),

    /// Underlying `rmcp` protocol or handler error.
    #[error("rmcp error: {0}")]
    Mcp(#[from] rmcp::ErrorData),
}

fn format_validation_errors(errors: &[ValidationError]) -> String {
    errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")
}

/// Structural problem discovered while compiling or validating a tool catalog.
///
/// Each variant identifies the original MCP tool names and generated paths or references needed
/// to fix the declaration. Collisions are never silently repaired because doing so would make
/// the JavaScript API ambiguous.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ValidationError {
    /// Two distinct MCP tools normalized to the exact same sanitized JavaScript/TypeScript path.
    #[error(
        "identifier collision: tools '{first_tool}' and '{second_tool}' both map to '{sanitized_path}'"
    )]
    IdentifierCollision {
        /// First colliding MCP tool name.
        first_tool: String,
        /// Second colliding MCP tool name.
        second_tool: String,
        /// Sanitized JavaScript/TypeScript path they both mapped to.
        sanitized_path: String,
    },

    /// One tool's sanitized path is a strict prefix of another tool's path, so a node would
    /// need to act simultaneously as both a function and a nested namespace.
    #[error(
        "namespace path collision: tool '{prefix_tool}' ('{prefix_path}') conflicts with nested tool '{nested_tool}' ('{nested_path}')"
    )]
    NamespacePathCollision {
        /// Tool whose path acts as a prefix.
        prefix_tool: String,
        /// Sanitized path of the prefix tool.
        prefix_path: String,
        /// Nested tool under that prefix.
        nested_tool: String,
        /// Sanitized path of the nested tool.
        nested_path: String,
    },

    /// A tool is marked searchable (`search = true`) but callable neither directly (`direct = false`)
    /// nor in Code Mode (`code_mode = false`).
    #[error(
        "unreachable searchable tool '{tool}': exposure has search=true while direct=false and code_mode=false"
    )]
    UnreachableSearchableTool {
        /// MCP tool name with the invalid exposure combination.
        tool: String,
    },

    /// A `$ref` pointer inside a tool's input or output JSON Schema could not be resolved.
    #[error("dangling JSON Schema $ref '{reference}' in tool '{tool}' ({schema_kind})")]
    DanglingSchemaRef {
        /// MCP tool name containing the dangling reference.
        tool: String,
        /// Either `"input_schema"` or `"output_schema"`.
        schema_kind: &'static str,
        /// Unresolved `$ref` string.
        reference: String,
    },

    /// The configured root namespace is not a valid JavaScript/TypeScript identifier.
    #[error("invalid root namespace '{namespace}': must be a valid non-reserved JS/TS identifier")]
    InvalidRootNamespace {
        /// The invalid root namespace string.
        namespace: String,
    },

    /// A configured meta-tool name is empty, duplicates the other meta-tool, or collides with a
    /// registered tool name.
    #[error("invalid meta-tool name '{name}': {reason}")]
    InvalidMetaToolName {
        /// The offending meta-tool name.
        name: String,
        /// Human-readable reason explaining the conflict.
        reason: String,
    },

    /// The configured execution concurrency exceeds the underlying semaphore's capacity.
    #[error("invalid max_concurrent_executions {limit}: exceeds the maximum of {maximum} permits")]
    InvalidConcurrencyLimit {
        /// Requested maximum number of concurrent executions.
        limit: usize,
        /// Largest supported concurrency limit.
        maximum: usize,
    },
}

/// Stable, machine-readable category for an execution failure.
///
/// Serialized form names use `snake_case`, and [`fmt::Display`] produces the same strings.
///
/// ```rust
/// use rmcp_router::codemode::ExecutionErrorKind;
///
/// let kind = ExecutionErrorKind::ToolCallLimit;
/// assert_eq!(kind.to_string(), "tool_call_limit");
/// assert_eq!(serde_json::to_string(&kind)?, "\"tool_call_limit\"");
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExecutionErrorKind {
    /// Execution exceeded the configured wall-clock timeout.
    Timeout,
    /// Execution was cancelled by the MCP client's `CancellationToken`.
    Cancelled,
    /// Execution exceeded the configured QuickJS interrupt step budget.
    StepLimit,
    /// Execution exceeded the configured QuickJS heap memory limit.
    MemoryLimit,
    /// Script exceeded the maximum number of MCP tool invocations per run.
    ToolCallLimit,
    /// A tool invocation was blocked by a sandbox policy guard (`read_only_only` or `deny_destructive`).
    PolicyDenied,
    /// JavaScript syntax error while parsing the submitted code.
    SyntaxError,
    /// Uncaught runtime JavaScript exception.
    RuntimeError,
    /// An invoked MCP tool returned an error.
    ToolError,
    /// Internal runtime or bridge failure.
    Internal,
}

impl fmt::Display for ExecutionErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Timeout => "timeout",
            Self::Cancelled => "cancelled",
            Self::StepLimit => "step_limit",
            Self::MemoryLimit => "memory_limit",
            Self::ToolCallLimit => "tool_call_limit",
            Self::PolicyDenied => "policy_denied",
            Self::SyntaxError => "syntax_error",
            Self::RuntimeError => "runtime_error",
            Self::ToolError => "tool_error",
            Self::Internal => "internal",
        };
        f.write_str(s)
    }
}
