//! Compiled tool catalogs, exposure resolution, generated bindings, and validation.
//!
//! A [`Catalog`] is an immutable snapshot derived from raw rmcp tools and [`CodeModeConfig`].
//! [`CodeMode`](crate::codemode::CodeMode) normally builds and caches it automatically. Use this module
//! directly for preflight validation, snapshots, standalone declaration generation, or custom
//! server integration.
//!
//! # Compilation pipeline
//!
//! 1. Resolve exposure as last matching builder override, tool metadata, then default.
//! 2. Split and sanitize JavaScript paths and collect searchable groups.
//! 3. Build direct tools, code-mode bindings, meta-tool declarations, and the search index.
//! 4. Record invalid roots, unreachable exposure, path collisions, and dangling schema references
//!    in [`Catalog::validation_errors`].
//!
//! Construction returns a catalog even when validation errors exist; serving does not
//! automatically reject that snapshot. Call [`CodeMode::validate_tools`](crate::codemode::CodeMode::validate_tools)
//! or inspect `validation_errors` when invalid input must be fatal.
//!
//! # Feature-dependent search
//!
//! With `search`, [`Catalog::build`] accepts a third `Option<Arc<dyn ToolSearcher>>` argument and
//! the catalog has a `Catalog::searcher` field. `None` builds BM25F from the searchable entries;
//! a supplied custom backend is stored as-is. Without `search`, `Catalog::build(raw_tools,
//! config)` has two arguments and no searcher field. The search meta-tool definition is still
//! compiled internally but is not exposed by the server without the feature.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use rmcp::model::{Tool, ToolAnnotations};

use crate::codemode::config::{CodeModeConfig, Exposure};
use crate::codemode::error::ValidationError;
use crate::codemode::runtime::ToolBinding;
use crate::codemode::schema::{
    TsGenOptions, find_dangling_refs, format_annotation_badges, generate_dts,
    is_valid_js_identifier, sanitize_identifier,
};
use crate::codemode::search::{Bm25fSearcher, IndexedTool, ToolSearcher};

/// A single resolved tool entry inside [`Catalog`].
///
/// `tool` retains the original declaration, including internal exposure metadata. Only
/// [`Catalog::direct_tools`] has that metadata stripped for wire output.
#[derive(Debug, Clone)]
pub struct CatalogEntry {
    /// Original tool declaration from the wrapped `ServerHandler`.
    pub tool: Tool,
    /// Effective resolved [`Exposure`].
    pub exposure: Exposure,
    /// Sanitized path segments including root namespace (e.g. `["tools", "github", "pr", "create"]`).
    pub path_segments: Vec<String>,
    /// Dotted JS/TS call path (e.g. `"tools.github.pr.create"`).
    pub js_path: String,
    /// Sanitized group segments excluding root namespace and final function name (e.g. `["github", "pr"]`).
    pub group_segments: Vec<String>,
    /// Short annotation badges for concise search output.
    pub annotation_badges: Vec<String>,
}

/// Summary returned by explicit catalog validation.
///
/// `top_level_groups` counts searchable tools only; direct-only and internal-code-only tools do
/// not contribute to these discovery hints.
#[derive(Debug, Clone)]
pub struct ValidationReport {
    /// Total tools discovered from the inner `ServerHandler`.
    pub total_tools: usize,
    /// Number of tools exposed directly in `tools/list`.
    pub direct_tools: usize,
    /// Number of tools indexed for `search_tools`.
    pub searchable_tools: usize,
    /// Number of tools bound inside `execute_code`.
    pub code_mode_tools: usize,
    /// Top-level group counts (group name -> tool count).
    pub top_level_groups: BTreeMap<String, usize>,
}

/// Immutable compiled snapshot of an inner server's tools.
///
/// Entries are keyed by original MCP name. Direct tools have internal metadata removed, code-mode
/// bindings contain only `code_mode = true` tools, and group counts contain only searchable tools.
/// Validation errors are retained alongside otherwise usable data so callers can choose whether
/// to reject or inspect the snapshot.
pub struct Catalog {
    /// All resolved entries by original MCP tool name.
    pub entries: HashMap<String, CatalogEntry>,
    /// Tools visible in `tools/list`.
    pub direct_tools: Vec<Tool>,
    /// Tool bindings passed into [`crate::codemode::runtime::CodeExecutor`].
    pub code_mode_bindings: Vec<ToolBinding>,
    /// Top-level group counts for searchable tools (sorted alphabetically).
    pub top_level_groups: BTreeMap<String, usize>,
    /// Synthesized discovery meta-tool definition.
    ///
    /// Built in every feature combination, but exposed by `CodeMode` only with `search`.
    pub search_meta_tool: Tool,
    /// Synthesized `execute_code` meta-tool definition.
    pub execute_meta_tool: Tool,
    /// Search index over `exposure.search == true` tools.
    pub searcher: Arc<dyn ToolSearcher>,
    /// Validation errors found during compilation (empty when valid).
    pub validation_errors: Vec<ValidationError>,
}

impl Catalog {
    /// Compiles raw rmcp tool definitions with `config`.
    ///
    /// Validation problems are collected in [`Catalog::validation_errors`]; this function does
    /// not return `Result` or silently repair collisions.
    ///
    /// # Feature-dependent signature
    ///
    /// With `search`, pass `None` as the third argument for BM25F or `Some(custom)` to store a
    /// prepared backend unchanged. Without `search`, call `Catalog::build(raw_tools, config)`.
    /// A custom backend is not rebuilt from `raw_tools` and should be indexed appropriately.
    #[must_use]
    pub fn build(
        raw_tools: Vec<Tool>,
        config: &CodeModeConfig,
        custom_searcher: Option<Arc<dyn ToolSearcher>>,
    ) -> Self {
        let mut validation_errors = Vec::new();
        if !is_valid_js_identifier(&config.namespace) {
            validation_errors.push(ValidationError::InvalidRootNamespace {
                namespace: config.namespace.clone(),
            });
        }

        let root_ident = sanitize_identifier(&config.namespace);
        let delimiter = config.delimiter();

        let mut entries = HashMap::with_capacity(raw_tools.len());
        let mut direct_tools = Vec::new();
        let mut code_mode_bindings = Vec::new();
        let mut top_level_groups: BTreeMap<String, usize> = BTreeMap::new();
        let mut indexed_tools = Vec::new();

        // Track sanitized path -> original MCP name for collision detection.
        let mut path_owners: HashMap<String, String> = HashMap::new();
        let mut all_paths: Vec<(Vec<String>, String, String)> = Vec::new();

        for tool in raw_tools {
            let exposure = resolve_exposure(&tool, config, delimiter);
            if !exposure.is_valid() {
                validation_errors.push(ValidationError::UnreachableSearchableTool {
                    tool: tool.name.to_string(),
                });
            }

            // Check dangling $refs in input & output schemas.
            for ref_str in find_dangling_refs(&tool.input_schema) {
                validation_errors.push(ValidationError::DanglingSchemaRef {
                    tool: tool.name.to_string(),
                    schema_kind: "input_schema",
                    reference: ref_str,
                });
            }
            if let Some(out_schema) = &tool.output_schema {
                for ref_str in find_dangling_refs(out_schema) {
                    validation_errors.push(ValidationError::DanglingSchemaRef {
                        tool: tool.name.to_string(),
                        schema_kind: "output_schema",
                        reference: ref_str,
                    });
                }
            }

            let raw_segments = config.namespace_strategy.split(tool.name.as_ref());
            let sanitized_segments: Vec<String> =
                raw_segments.iter().map(|s| sanitize_identifier(s)).collect();

            let group_segments = if sanitized_segments.len() > 1 {
                sanitized_segments[..sanitized_segments.len() - 1].to_vec()
            } else {
                Vec::new()
            };

            let mut path_segments = Vec::with_capacity(sanitized_segments.len() + 1);
            path_segments.push(root_ident.clone());
            path_segments.extend(sanitized_segments);
            let js_path = path_segments.join(".");

            // Only check JS/TS namespace collisions for tools participating in search or code_mode.
            if exposure.search || exposure.code_mode {
                if let Some(prev) = path_owners.get(&js_path) {
                    validation_errors.push(ValidationError::IdentifierCollision {
                        first_tool: prev.clone(),
                        second_tool: tool.name.to_string(),
                        sanitized_path: js_path.clone(),
                    });
                } else {
                    path_owners.insert(js_path.clone(), tool.name.to_string());
                    all_paths.push((path_segments.clone(), js_path.clone(), tool.name.to_string()));
                }
            }

            let annotation_badges =
                tool.annotations.as_ref().map(format_annotation_badges).unwrap_or_default();

            if exposure.direct {
                direct_tools.push(tool.clone());
            }

            if exposure.code_mode {
                code_mode_bindings.push(ToolBinding {
                    mcp_name: tool.name.to_string(),
                    path_segments: path_segments.clone(),
                    annotations: tool.annotations.clone(),
                });
            }

            if exposure.search {
                if let Some(top_group) = group_segments.first() {
                    *top_level_groups.entry(top_group.clone()).or_insert(0) += 1;
                }
                indexed_tools.push(IndexedTool {
                    tool: tool.clone(),
                    js_path: js_path.clone(),
                    group_segments: group_segments.clone(),
                });
            }

            entries.insert(
                tool.name.to_string(),
                CatalogEntry {
                    tool,
                    exposure,
                    path_segments,
                    js_path,
                    group_segments,
                    annotation_badges,
                },
            );
        }

        // Prefix collision check: e.g. `tools.github` vs `tools.github.create_pr`.
        for (segs_a, path_a, name_a) in &all_paths {
            for (segs_b, path_b, name_b) in &all_paths {
                if segs_a.len() < segs_b.len() && segs_b.starts_with(segs_a.as_slice()) {
                    validation_errors.push(ValidationError::NamespacePathCollision {
                        prefix_tool: name_a.clone(),
                        prefix_path: path_a.clone(),
                        nested_tool: name_b.clone(),
                        nested_path: path_b.clone(),
                    });
                }
            }
        }

        let search_meta_tool = build_search_meta_tool(config);
        let execute_meta_tool = build_execute_meta_tool(config, &code_mode_bindings);

        let searcher: Arc<dyn ToolSearcher> = custom_searcher.unwrap_or_else(|| {
            Arc::new(Bm25fSearcher::build(indexed_tools, config.search.clone(), root_ident))
        });

        Self {
            entries,
            direct_tools,
            code_mode_bindings,
            top_level_groups,
            search_meta_tool,
            execute_meta_tool,
            searcher,
            validation_errors,
        }
    }

    /// Generates declarations for original MCP `mcp_names` present in this snapshot.
    ///
    /// Unknown names are ignored. Names are split again using `config`'s namespace strategy;
    /// structural type definitions are deduplicated by the declaration generator. Pass the same
    /// configuration used to build the catalog for consistent paths.
    #[must_use]
    pub fn render_dts_for(&self, mcp_names: &[String], config: &CodeModeConfig) -> String {
        let tools: Vec<&Tool> =
            mcp_names.iter().filter_map(|name| self.entries.get(name).map(|e| &e.tool)).collect();
        let opts = TsGenOptions {
            root_namespace: config.namespace.clone(),
            namespace_strategy: config.namespace_strategy.clone(),
        };
        generate_dts(&tools, &opts)
    }

    /// Generates declarations for every `code_mode = true` tool, sorted by original MCP name.
    #[must_use]
    pub fn render_all_dts(&self, config: &CodeModeConfig) -> String {
        let mut names: Vec<String> = self
            .entries
            .values()
            .filter(|e| e.exposure.code_mode)
            .map(|e| e.tool.name.to_string())
            .collect();
        names.sort();
        self.render_dts_for(&names, config)
    }

    /// Summarizes direct, searchable, and code-mode exposure in this snapshot.
    #[must_use]
    pub fn report(&self) -> ValidationReport {
        ValidationReport {
            total_tools: self.entries.len(),
            direct_tools: self.direct_tools.len(),
            searchable_tools: self.entries.values().filter(|e| e.exposure.search).count(),
            code_mode_tools: self.code_mode_bindings.len(),
            top_level_groups: self.top_level_groups.clone(),
        }
    }
}

pub(crate) fn resolve_exposure(
    tool: &Tool,
    config: &CodeModeConfig,
    delimiter: Option<&str>,
) -> Exposure {
    // Precedence: Builder overrides (last match wins) > Tool.meta > default_exposure
    if let Some(rule) =
        config.exposure_overrides.iter().rev().find(|r| r.matches(tool.name.as_ref(), delimiter))
    {
        return rule.exposure;
    }

    config.default_exposure
}

pub(crate) fn build_search_meta_tool(config: &CodeModeConfig) -> Tool {
    let description = config.meta_tools.search_tool_description.clone().unwrap_or_else(|| {
        format!(
            "Search available tools by keyword (BM25F), group glob, or exact tool names. \
             Omit query to browse groups and tools, optionally passing group to drill down. \
             Provide query to search; pass format: \"detailed\" to retrieve full TypeScript declarations under `{}`.",
            config.namespace
        )
    });

    let mut annotations = ToolAnnotations::new();
    annotations.title = Some("Search Tools".to_string());
    annotations.read_only_hint = Some(true);
    annotations.destructive_hint = Some(false);
    annotations.idempotent_hint = Some(true);
    annotations.open_world_hint = Some(false);

    let schema = rmcp::handler::server::tool::schema_for_type::<
        crate::codemode::search::SearchToolsParams,
    >();
    #[cfg(any())]
    let schema = Arc::new(rmcp::model::JsonObject::new());

    Tool::new(config.meta_tools.search_tool_name.clone(), description, schema).annotate(annotations)
}

pub(crate) fn build_execute_meta_tool(config: &CodeModeConfig, bindings: &[ToolBinding]) -> Tool {
    let description = config
        .meta_tools
        .execute_tool_description
        .clone()
        .unwrap_or_else(|| {
            format!(
                "Execute JavaScript (erasable TypeScript annotations supported) in an isolated sandbox with async/await. \
                 Invoke discovered tools via `await {ns}.<group>.<tool>(args)` and return the final value with `return {{ ... }}`. \
                 Captured `console.log`/`warn`/`error` output is returned alongside the result.",
                ns = config.namespace
            )
        });

    let all_read_only = config.execution.read_only_only
        || (!bindings.is_empty()
            && bindings
                .iter()
                .all(|b| b.annotations.as_ref().and_then(|a| a.read_only_hint) == Some(true)));

    // Fail-closed per MCP spec: a tool is potentially destructive unless explicitly marked
    // `read_only_hint == Some(true)` or `destructive_hint == Some(false)`.
    let any_destructive = !config.execution.deny_destructive
        && !all_read_only
        && bindings.iter().any(|b| {
            !b.annotations.as_ref().is_some_and(|a| {
                a.read_only_hint == Some(true) || a.destructive_hint == Some(false)
            })
        });

    let any_open_world = bindings
        .iter()
        .any(|b| b.annotations.as_ref().and_then(|a| a.open_world_hint) != Some(false));

    let mut annotations = ToolAnnotations::new();
    annotations.title = Some("Execute Code".to_string());
    annotations.read_only_hint = Some(all_read_only);
    annotations.destructive_hint = Some(any_destructive);
    annotations.idempotent_hint = Some(false);
    annotations.open_world_hint = Some(any_open_world);

    let schema = rmcp::handler::server::tool::schema_for_type::<
        crate::codemode::runtime::ExecuteCodeParams,
    >();

    Tool::new(config.meta_tools.execute_tool_name.clone(), description, schema)
        .annotate(annotations)
}
