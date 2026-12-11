//! Standalone JSON Schema to TypeScript declaration generation.
//!
//! Use this module when an agent or another consumer needs typed MCP tool signatures without
//! running a [`CodeMode`](crate::codemode::CodeMode) server. It is available with no default features and
//! has no QuickJS, search, or template dependency.
//!
//! [`generate_dts`] groups original MCP names according to [`NamespaceStrategy`](crate::codemode::NamespaceStrategy), sanitizes each
//! path segment, and emits async functions inside a `declare namespace` block. Input and output
//! JSON Schemas become TypeScript types; structurally identical local definitions are hoisted and
//! deduplicated. Descriptions, defaults, deprecation markers, original MCP names, and annotation
//! hints are retained as JSDoc where applicable.
//!
//! ```rust
//! use std::sync::Arc;
//! use rmcp::model::{JsonObject, Tool};
//! use rmcp_router::codemode::{TsGenOptions, generate_dts};
//!
//! let input: JsonObject = serde_json::from_value(serde_json::json!({
//!     "type": "object",
//!     "properties": {
//!         "state": { "type": "string", "description": "Pull request state" }
//!     },
//!     "required": ["state"]
//! }))?;
//! let tool = Tool::new("github.pr.list", "List pull requests", Arc::new(input));
//!
//! let dts = generate_dts(&[&tool], &TsGenOptions::default());
//! assert!(dts.contains("declare namespace tools {"));
//! assert!(dts.contains("namespace github {"));
//! assert!(dts.contains("export function list("));
//! assert!(dts.contains("Pull request state"));
//! # Ok::<(), serde_json::Error>(())
//! ```
//!
//! # Schema behavior
//!
//! Empty object inputs omit the function argument; missing output schemas produce
//! `Promise<unknown>`. Local `$defs`/`definitions` references are resolved, while
//! [`find_dangling_refs`] reports unresolved or external references. Object schemas combining
//! properties with an open `additionalProperties` use intersections where needed to avoid
//! TypeScript index-signature conflicts. Unsupported or ambiguous schema shapes fall back to
//! conservative types such as `unknown` rather than pretending to provide stronger guarantees.
//!
//! Identifier helpers are also public for custom generators. They implement the same ASCII-only
//! sanitization and reserved-word protection used by the built-in generator.

pub mod sanitize;
pub mod ts_gen;

pub use sanitize::{is_reserved_word, is_valid_js_identifier, sanitize_identifier, to_pascal_case};
pub use ts_gen::{
    TsGenOptions, find_dangling_refs, format_annotation_badges, format_annotation_pairs,
    generate_dts,
};
