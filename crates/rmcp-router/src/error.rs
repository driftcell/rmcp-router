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

    /// Code Mode catalog validation failed when compiling the router manifest.
    #[cfg(feature = "codemode-core")]
    #[cfg_attr(docsrs, doc(cfg(feature = "codemode-core")))]
    #[error("codemode catalog validation failed ({} error(s)): {}", errors.len(), format_validation_errors(errors))]
    CodeModeValidation {
        /// Structural validation errors detected in the compiled catalog.
        errors: Vec<crate::codemode::ValidationError>,
    },

    /// Code Mode construction failed for a reason outside catalog validation.
    #[cfg(feature = "codemode-core")]
    #[cfg_attr(docsrs, doc(cfg(feature = "codemode-core")))]
    #[error("failed to build Code Mode: {message}")]
    CodeModeBuild {
        /// Human-readable construction failure.
        message: String,
    },
}

#[cfg(feature = "codemode-core")]
fn format_validation_errors(errors: &[crate::codemode::ValidationError]) -> String {
    errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")
}
