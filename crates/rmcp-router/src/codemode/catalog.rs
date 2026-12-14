//! Compiled tool catalogs, generated bindings, and build-time validation.
//!
//! A [`Catalog`] is an immutable snapshot compiled from a [`RouterManifest`] and
//! [`CodeModeConfig`]. [`CodeMode`](crate::codemode::CodeMode) builds it once during
//! construction, so there is no lazy `list_tools` fetch or runtime lock contention.
//!
//! # Compilation pipeline
//!
//! 1. Resolve each route's [`Exposure`] from [`crate::RouteInfo::resolved_exposure`] using
//!    [`CodeModeConfig::default_exposure`] as the fallback.
//! 2. Collect concise group summaries and full group descriptions directly from
//!    [`RouterManifest::groups`].
//! 3. Sanitize dot-separated path segments and build direct tools, code-mode bindings,
//!    meta-tool declarations, and the search index (BM25F by default, or two-stage hybrid
//!    retrieval when an [`Embedder`] / [`Reranker`] is configured).
//! 4. Record invalid roots, unreachable exposure, path collisions, and dangling schema references
//!    in [`Catalog::validation_errors`].

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

use rmcp::model::{JsonObject, Tool, ToolAnnotations};

use crate::RouterManifest;
use crate::codemode::config::{CodeModeConfig, Exposure, normalize_group_key};
use crate::codemode::error::{CodeModeError, ValidationError};
use crate::codemode::runtime::{ToolBinding, execution_policy_allows};
use crate::codemode::schema::{
    TsGenOptions, find_dangling_refs, format_annotation_badges, is_valid_js_identifier,
    sanitize_identifier,
};
use crate::codemode::search::{
    AsyncToolSearcher, Bm25fSearcher, Embedder, HybridSearchConfig, HybridSearcher, IndexedTool,
    Reranker, SyncToolSearcherAdapter, ToolSearcher,
};

/// A single resolved tool entry inside [`Catalog`].
#[derive(Debug, Clone)]
pub struct CatalogEntry {
    /// Complete MCP tool declaration from [`crate::RouteInfo`].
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

/// Summary returned by catalog validation.
///
/// `top_level_groups` counts searchable tools only; direct-only and internal-code-only tools do
/// not contribute to these discovery hints.
#[derive(Debug, Clone)]
pub struct ValidationReport {
    /// Total tools compiled from [`RouterManifest`].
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

/// Immutable compiled snapshot derived directly from a [`RouterManifest`].
pub struct Catalog {
    /// All resolved entries keyed by original MCP tool name.
    pub entries: HashMap<String, CatalogEntry>,
    /// Tools visible in `tools/list`.
    pub direct_tools: Vec<Tool>,
    /// Tool bindings passed into [`crate::codemode::runtime::CodeExecutor`].
    pub code_mode_bindings: Vec<ToolBinding>,
    /// Concise one-line group summaries (explicit or derived from description) for L0 instructions
    /// and parent browse rows, keyed by dotted group path.
    pub group_summaries: BTreeMap<String, String>,
    /// Full detailed group descriptions shown only when drilling into a group, keyed by dotted group path.
    pub group_descriptions: BTreeMap<String, String>,
    /// Top-level group counts for searchable tools (sorted alphabetically).
    pub top_level_groups: BTreeMap<String, usize>,
    /// Synthesized discovery meta-tool definition.
    pub search_meta_tool: Tool,
    /// Synthesized `execute_code` meta-tool definition.
    pub execute_meta_tool: Tool,
    /// Search index over `exposure.search == true` tools.
    pub searcher: Arc<dyn AsyncToolSearcher>,
    /// Validation errors found during compilation (empty when valid).
    pub validation_errors: Vec<ValidationError>,
    /// Number of tools indexed for search (exposed to search and allowed by execution policy).
    searchable_tools_count: usize,
    /// Precomputed sorted list of top-level searchable group names.
    pub(crate) available_groups: Vec<String>,
    /// Lazily cached `tools/list` payload (`direct_tools` + meta-tools).
    listed_tools: OnceLock<Vec<Tool>>,
}

struct CompiledCatalogParts {
    entries: HashMap<String, CatalogEntry>,
    direct_tools: Vec<Tool>,
    code_mode_bindings: Vec<ToolBinding>,
    group_summaries: BTreeMap<String, String>,
    group_descriptions: BTreeMap<String, String>,
    top_level_groups: BTreeMap<String, usize>,
    search_meta_tool: Tool,
    execute_meta_tool: Tool,
    validation_errors: Vec<ValidationError>,
    searchable_tools_count: usize,
    available_groups: Vec<String>,
    indexed_tools: Vec<IndexedTool>,
    root_ident: String,
}

impl CompiledCatalogParts {
    fn compile(
        manifest: &RouterManifest,
        config: &CodeModeConfig,
        is_hybrid: bool,
        search_open_world: bool,
    ) -> Self {
        let mut validation_errors = Vec::new();
        if !is_valid_js_identifier(&config.namespace)
            || crate::codemode::schema::sanitize::is_shadowed_global(&config.namespace)
        {
            validation_errors.push(ValidationError::InvalidRootNamespace {
                namespace: config.namespace.clone(),
            });
        }

        let search_name = &config.meta_tools.search_tool_name;
        let execute_name = &config.meta_tools.execute_tool_name;
        if search_name.trim().is_empty() {
            validation_errors.push(ValidationError::InvalidMetaToolName {
                name: search_name.clone(),
                reason: "search_tool_name must not be empty".to_string(),
            });
        }
        if execute_name.trim().is_empty() {
            validation_errors.push(ValidationError::InvalidMetaToolName {
                name: execute_name.clone(),
                reason: "execute_tool_name must not be empty".to_string(),
            });
        }
        if !search_name.trim().is_empty() && search_name == execute_name {
            validation_errors.push(ValidationError::InvalidMetaToolName {
                name: search_name.clone(),
                reason: "search_tool_name and execute_tool_name must be distinct".to_string(),
            });
        }

        let root_ident = sanitize_identifier(&config.namespace);

        let mut group_summaries = BTreeMap::new();
        let mut group_descriptions = BTreeMap::new();
        for group in &manifest.groups {
            let sanitized_path =
                group.segments.iter().map(|s| sanitize_identifier(s)).collect::<Vec<_>>().join(".");
            let key = normalize_group_key(&sanitized_path);
            if key.is_empty() {
                continue;
            }
            if let Some(summary) = group.effective_summary() {
                group_summaries.entry(key.clone()).or_insert(summary);
            }
            if let Some(desc) = &group.description {
                group_descriptions.entry(key).or_insert_with(|| desc.clone());
            }
        }

        let mut entries = HashMap::with_capacity(manifest.routes.len());
        let mut direct_tools = Vec::new();
        let mut code_mode_bindings = Vec::new();
        let mut top_level_groups: BTreeMap<String, usize> = BTreeMap::new();
        let mut indexed_tools = Vec::new();

        let mut path_owners: HashMap<String, String> = HashMap::new();
        let mut all_paths: Vec<(Vec<String>, String, String)> = Vec::new();

        for route in &manifest.routes {
            let tool = route.tool.clone();
            if tool.name.as_ref() == search_name.as_str()
                || tool.name.as_ref() == execute_name.as_str()
            {
                validation_errors.push(ValidationError::InvalidMetaToolName {
                    name: tool.name.to_string(),
                    reason: format!("collides with registered tool '{}'", tool.name),
                });
            }
            let exposure = route.resolved_exposure(config.default_exposure);
            if !exposure.is_valid() {
                validation_errors.push(ValidationError::UnreachableSearchableTool {
                    tool: tool.name.to_string(),
                });
            }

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

            let sanitized_segments: Vec<String> = if route.segments.is_empty() {
                vec![sanitize_identifier(tool.name.as_ref())]
            } else {
                route.segments.iter().map(|s| sanitize_identifier(s)).collect()
            };

            let group_segments = if sanitized_segments.len() > 1 {
                sanitized_segments[..sanitized_segments.len() - 1].to_vec()
            } else {
                Vec::new()
            };

            let mut path_segments = Vec::with_capacity(sanitized_segments.len() + 1);
            path_segments.push(root_ident.clone());
            path_segments.extend(sanitized_segments);
            let js_path = path_segments.join(".");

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

            if exposure.code_mode
                && execution_policy_allows(tool.annotations.as_ref(), &config.execution)
            {
                code_mode_bindings.push(ToolBinding {
                    mcp_name: tool.name.to_string(),
                    path_segments: path_segments.clone(),
                    annotations: tool.annotations.clone(),
                });
            }

            if exposure.search
                && execution_policy_allows(tool.annotations.as_ref(), &config.execution)
            {
                if let Some(top_group) = group_segments.first() {
                    *top_level_groups.entry(top_group.clone()).or_insert(0) += 1;
                }
                indexed_tools.push(IndexedTool {
                    tool: tool.clone(),
                    js_path: js_path.clone(),
                    group_segments: group_segments.clone(),
                    search_keywords: route.search_keywords.clone(),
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

        // Prefix collision check in O(N log N): e.g. `tools.github` vs `tools.github.create_pr`.
        // Sorting by path segments places every descendant contiguously after its prefix.
        all_paths.sort_by(|a, b| a.0.cmp(&b.0));
        for i in 0..all_paths.len() {
            let (segs_a, path_a, name_a) = &all_paths[i];
            for (segs_b, path_b, name_b) in &all_paths[i + 1..] {
                if !segs_b.starts_with(segs_a.as_slice()) {
                    break;
                }
                if segs_b.len() > segs_a.len() {
                    validation_errors.push(ValidationError::NamespacePathCollision {
                        prefix_tool: name_a.clone(),
                        prefix_path: path_a.clone(),
                        nested_tool: name_b.clone(),
                        nested_path: path_b.clone(),
                    });
                }
            }
        }

        let search_meta_tool = build_search_meta_tool(config, is_hybrid, search_open_world);
        let execute_meta_tool = build_execute_meta_tool(config, &code_mode_bindings);

        let searchable_tools_count = indexed_tools.len();
        let available_groups: Vec<String> = top_level_groups.keys().cloned().collect();

        Self {
            entries,
            direct_tools,
            code_mode_bindings,
            group_summaries,
            group_descriptions,
            top_level_groups,
            search_meta_tool,
            execute_meta_tool,
            validation_errors,
            searchable_tools_count,
            available_groups,
            indexed_tools,
            root_ident,
        }
    }

    fn into_catalog(self, searcher: Arc<dyn AsyncToolSearcher>) -> Catalog {
        Catalog {
            entries: self.entries,
            direct_tools: self.direct_tools,
            code_mode_bindings: self.code_mode_bindings,
            group_summaries: self.group_summaries,
            group_descriptions: self.group_descriptions,
            top_level_groups: self.top_level_groups,
            search_meta_tool: self.search_meta_tool,
            execute_meta_tool: self.execute_meta_tool,
            searcher,
            validation_errors: self.validation_errors,
            searchable_tools_count: self.searchable_tools_count,
            available_groups: self.available_groups,
            listed_tools: OnceLock::new(),
        }
    }
}

impl Catalog {
    /// Compiles a [`RouterManifest`] with `config` and an optional custom synchronous [`ToolSearcher`].
    ///
    /// Pass `None` as `custom_searcher` to build the default BM25F index over searchable entries,
    /// or `Some(searcher)` to plug in a prepared backend.
    ///
    /// Validation problems are collected in [`Catalog::validation_errors`] rather than silently
    /// repaired.
    #[must_use]
    pub fn from_manifest(
        manifest: &RouterManifest,
        config: &CodeModeConfig,
        custom_searcher: Option<Arc<dyn ToolSearcher>>,
    ) -> Self {
        let async_searcher = custom_searcher
            .map(|s| Arc::new(SyncToolSearcherAdapter(s)) as Arc<dyn AsyncToolSearcher>);
        Self::from_manifest_with_async_searcher(manifest, config, async_searcher)
    }

    /// Compiles a [`RouterManifest`] with `config` and an optional custom [`AsyncToolSearcher`].
    ///
    /// Pass `None` as `custom_searcher` to build the default BM25F index over searchable entries.
    #[must_use]
    pub fn from_manifest_with_async_searcher(
        manifest: &RouterManifest,
        config: &CodeModeConfig,
        custom_searcher: Option<Arc<dyn AsyncToolSearcher>>,
    ) -> Self {
        let search_open_world = custom_searcher.is_some();
        let mut parts = CompiledCatalogParts::compile(manifest, config, false, search_open_world);
        let indexed_tools = std::mem::take(&mut parts.indexed_tools);
        let root_ident = parts.root_ident.clone();
        let searcher: Arc<dyn AsyncToolSearcher> = custom_searcher.unwrap_or_else(|| {
            Arc::new(SyncToolSearcherAdapter(Bm25fSearcher::build(
                indexed_tools,
                config.search.clone(),
                root_ident,
            )))
        });
        parts.into_catalog(searcher)
    }

    pub(crate) fn from_manifest_with_reranker(
        manifest: &RouterManifest,
        config: &CodeModeConfig,
        reranker: Arc<dyn Reranker>,
        hybrid_config: HybridSearchConfig,
    ) -> Result<Self, CodeModeError> {
        let mut parts = CompiledCatalogParts::compile(manifest, config, true, true);
        if !parts.validation_errors.is_empty() {
            return Err(CodeModeError::Validation(parts.validation_errors));
        }
        let indexed_tools = std::mem::take(&mut parts.indexed_tools);
        let root_ident = parts.root_ident.clone();
        #[cfg_attr(feature = "local", expect(clippy::arc_with_non_send_sync))]
        let searcher: Arc<dyn AsyncToolSearcher> = Arc::new(HybridSearcher::build_with_reranker(
            indexed_tools,
            config.search.clone(),
            root_ident,
            &parts.group_summaries,
            reranker,
            hybrid_config,
        )?);
        Ok(parts.into_catalog(searcher))
    }

    pub(crate) async fn from_manifest_hybrid(
        manifest: &RouterManifest,
        config: &CodeModeConfig,
        embedder: Option<Arc<dyn Embedder>>,
        reranker: Option<Arc<dyn Reranker>>,
        hybrid_config: HybridSearchConfig,
    ) -> Result<Self, CodeModeError> {
        let mut parts = CompiledCatalogParts::compile(manifest, config, true, true);
        // Fail fast on structural validation errors before spending embedding API calls.
        if !parts.validation_errors.is_empty() {
            return Err(CodeModeError::Validation(parts.validation_errors));
        }
        let indexed_tools = std::mem::take(&mut parts.indexed_tools);
        let root_ident = parts.root_ident.clone();
        #[cfg_attr(feature = "local", expect(clippy::arc_with_non_send_sync))]
        let searcher: Arc<dyn AsyncToolSearcher> = Arc::new(
            HybridSearcher::build_async(
                indexed_tools,
                config.search.clone(),
                root_ident,
                &parts.group_summaries,
                embedder,
                reranker,
                hybrid_config,
            )
            .await?,
        );
        Ok(parts.into_catalog(searcher))
    }

    /// Generates declarations for original MCP `mcp_names` present in this snapshot.
    #[must_use]
    pub fn render_dts_for(&self, mcp_names: &[String], config: &CodeModeConfig) -> String {
        let tools: Vec<(&Tool, &[String])> = mcp_names
            .iter()
            .filter_map(|name| {
                self.entries.get(name).map(|e| (&e.tool, e.path_segments.get(1..).unwrap_or(&[])))
            })
            .collect();
        let opts = TsGenOptions { root_namespace: config.namespace.clone() };
        crate::codemode::schema::ts_gen::generate_dts_with_paths(&tools, &opts)
    }

    /// Generates declarations for every `code_mode = true` tool, sorted by original MCP name.
    #[must_use]
    pub fn render_all_dts(&self, config: &CodeModeConfig) -> String {
        let mut names: Vec<String> = self
            .entries
            .values()
            .filter(|e| {
                e.exposure.code_mode
                    && execution_policy_allows(e.tool.annotations.as_ref(), &config.execution)
            })
            .map(|e| e.tool.name.to_string())
            .collect();
        names.sort();
        self.render_dts_for(&names, config)
    }

    pub(crate) fn listed_tools(&self) -> &[Tool] {
        self.listed_tools.get_or_init(|| {
            let mut tools = Vec::with_capacity(self.direct_tools.len() + 2);
            tools.extend(self.direct_tools.iter().cloned());
            tools.push(self.search_meta_tool.clone());
            tools.push(self.execute_meta_tool.clone());
            tools
        })
    }

    /// Summarizes direct, searchable, and code-mode exposure in this snapshot.
    #[must_use]
    pub fn report(&self) -> ValidationReport {
        ValidationReport {
            total_tools: self.entries.len(),
            direct_tools: self.direct_tools.len(),
            searchable_tools: self.searchable_tools_count,
            code_mode_tools: self.code_mode_bindings.len(),
            top_level_groups: self.top_level_groups.clone(),
        }
    }
}

pub(crate) fn build_search_meta_tool(
    config: &CodeModeConfig,
    is_hybrid: bool,
    open_world: bool,
) -> Tool {
    let description = config.meta_tools.search_tool_description.clone().unwrap_or_else(|| {
        let mode_hint = if is_hybrid {
            "natural-language or keyword query"
        } else {
            "keyword (BM25F)"
        };
        format!(
            "Search available tools by {mode_hint}, group glob, or exact tool names. \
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
    annotations.open_world_hint = Some(open_world);

    static SEARCH_PARAMS_SCHEMA: OnceLock<Arc<JsonObject>> = OnceLock::new();
    let schema =
        Arc::clone(
            SEARCH_PARAMS_SCHEMA.get_or_init(|| {
                rmcp::handler::server::tool::schema_for_type::<
                    crate::codemode::search::SearchToolsParams,
                >()
            }),
        );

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

    let allowed_bindings: Vec<&ToolBinding> = bindings
        .iter()
        .filter(|b| execution_policy_allows(b.annotations.as_ref(), &config.execution))
        .collect();

    let all_read_only = config.execution.read_only_only
        || (!allowed_bindings.is_empty()
            && allowed_bindings
                .iter()
                .all(|b| b.annotations.as_ref().and_then(|a| a.read_only_hint) == Some(true)));

    // Fail-closed per MCP spec: a tool is potentially destructive unless explicitly marked
    // `read_only_hint == Some(true)` or `destructive_hint == Some(false)`.
    let any_destructive = !config.execution.deny_destructive
        && !all_read_only
        && allowed_bindings.iter().any(|b| {
            !b.annotations.as_ref().is_some_and(|a| {
                a.read_only_hint == Some(true) || a.destructive_hint == Some(false)
            })
        });

    let any_open_world = allowed_bindings
        .iter()
        .any(|b| b.annotations.as_ref().and_then(|a| a.open_world_hint) != Some(false));

    let mut annotations = ToolAnnotations::new();
    annotations.title = Some("Execute Code".to_string());
    annotations.read_only_hint = Some(all_read_only);
    annotations.destructive_hint = Some(any_destructive);
    annotations.idempotent_hint = Some(false);
    annotations.open_world_hint = Some(any_open_world);

    static EXECUTE_PARAMS_SCHEMA: OnceLock<Arc<JsonObject>> = OnceLock::new();
    let schema = Arc::clone(EXECUTE_PARAMS_SCHEMA.get_or_init(|| {
        rmcp::handler::server::tool::schema_for_type::<crate::codemode::runtime::ExecuteCodeParams>(
        )
    }));

    Tool::new(config.meta_tools.execute_tool_name.clone(), description, schema)
        .annotate(annotations)
}
