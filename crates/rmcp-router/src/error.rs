use thiserror::Error;

/// Errors produced when building or validating an [`crate::McpRouter`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RouterError {
    /// A route name or namespace prefix was empty or contained an empty segment.
    #[error("route segment cannot be empty (input: `{input}`)")]
    EmptySegment {
        /// The raw route path or prefix string that failed validation.
        input: String,
    },

    /// A route segment contained characters outside `[A-Za-z0-9_-]`.
    #[error(
        "invalid route segment `{segment}` in `{input}`: allowed characters are A-Z, a-z, 0-9, `_`, and `-`"
    )]
    InvalidSegment {
        /// The offending segment within `input`.
        segment: String,
        /// The full raw route path or prefix string that failed validation.
        input: String,
    },

    /// Two routes resolved to the same full tool path under [`crate::ConflictPolicy::Fail`].
    #[error("duplicate tool route `{path}`")]
    DuplicateRoute {
        /// The conflicting flattened tool name.
        path: String,
    },

    /// Two fallback handlers resolved to the same namespace prefix under [`crate::ConflictPolicy::Fail`].
    #[error("duplicate fallback handler for namespace `{prefix}`")]
    DuplicateFallback {
        /// The conflicting namespace prefix (empty string for the root fallback).
        prefix: String,
    },

    /// A scoped fallback's flattened prefix also matches a different logical route or namespace.
    #[error(
        "ambiguous scoped fallback namespace `{prefix}`: logical path `{conflicting_path}` overlaps when flattened with separator `{separator}`"
    )]
    AmbiguousFallback {
        /// The fallback namespace formatted with the configured separator.
        prefix: String,
        /// A logical route or namespace with an overlapping flattened prefix.
        conflicting_path: String,
        /// The separator that makes the logical paths overlap.
        separator: &'static str,
    },

    /// A flattened tool name exceeded MCP's 128-character limit.
    #[error("flattened tool name `{name}` exceeds 128 characters ({len} bytes)")]
    ToolNameTooLong {
        /// The flattened tool name that exceeded the limit.
        name: String,
        /// The byte length of `name`.
        len: usize,
    },

    /// A custom separator was empty or contained whitespace.
    #[error("invalid separator `{separator}`: separator cannot be empty or contain whitespace")]
    InvalidSeparator {
        /// The invalid separator string.
        separator: &'static str,
    },

    /// Built-in Code Mode requires [`crate::Separator::Dot`].
    #[error("codemode requires `Separator::Dot`, found `{found}`")]
    IncompatibleSeparatorForCodeMode {
        /// The separator string configured on the router.
        found: &'static str,
    },
}
