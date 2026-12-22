use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

use rmcp::{
    RoleServer,
    handler::server::{
        common::schema_for_empty_input,
        router::tool::{ToolRoute, ToolRouter},
        tool::{CallToolHandler, DynCallToolHandler, ToolCallContext},
    },
    model::{
        CallToolRequestParams, Implementation, ServerCapabilities, ServerConfig, Tool,
        ToolAnnotations,
    },
    service::{MaybeSend, RequestContext},
};

use crate::{
    Exposure, GroupInfo, IntoRouterRoute, McpServer, RouteInfo, RouterError, RouterManifest,
    manifest::effective_summary_from, server::ScopedFallback,
};

const MAX_TOOL_NAME_LEN: usize = 128;
const MAX_L0_INSTRUCTIONS_GROUPS: usize = 12;

/// Separator used when flattening logical path segments into MCP tool names.
///
/// Custom separators are validated when compiling the router via
/// [`McpRouter::try_into_tool_router`] or [`McpRouter::try_into_server_with_state`]: empty
/// strings and strings containing whitespace or control characters return
/// [`RouterError::InvalidSeparator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Separator {
    /// Dot-separated names (e.g. `github.pr.create`). Default separator for hierarchical tool names.
    #[default]
    Dot,
    /// Underscore-separated names (e.g. `github_pr_create`). Compatible with strict legacy clients.
    Underscore,
    /// Dash-separated names (e.g. `github-pr-create`).
    Dash,
    /// Custom separator string (must be non-empty and free of whitespace or control characters).
    Custom(&'static str),
}

impl Separator {
    /// Returns the string representation of this separator.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dot => ".",
            Self::Underscore => "_",
            Self::Dash => "-",
            Self::Custom(s) => s,
        }
    }
}

/// Strategy when two routes or scoped fallbacks resolve to the same path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConflictPolicy {
    /// Return [`RouterError::DuplicateRoute`] or [`RouterError::DuplicateFallback`]
    /// (or panic in infallible builder methods).
    #[default]
    Fail,
    /// Replace the earlier route or scoped fallback with the later one.
    Overwrite,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct GroupMeta {
    pub(crate) summary: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) default_annotations: Option<ToolAnnotations>,
    pub(crate) default_exposure: Option<Exposure>,
}

impl GroupMeta {
    fn effective_summary(&self) -> Option<String> {
        effective_summary_from(self.summary.as_deref(), self.description.as_deref())
    }
}

pub(crate) struct RouteEntry<S> {
    pub(crate) route: ToolRoute<S>,
    pub(crate) exposure: Option<Exposure>,
    pub(crate) search_keywords: Vec<String>,
    seq: u64,
    // Exclusive upper bound on ancestor group length this route may inherit from per axis.
    // `None` = unrestricted; `Some(0)` = frozen; `Some(1)` = root group only; etc.
    exposure_inherit_limit: Option<usize>,
    annotations_inherit_limit: Option<usize>,
}

impl<S> Clone for RouteEntry<S> {
    fn clone(&self) -> Self {
        Self {
            route: self.route.clone(),
            exposure: self.exposure,
            search_keywords: self.search_keywords.clone(),
            seq: self.seq,
            exposure_inherit_limit: self.exposure_inherit_limit,
            annotations_inherit_limit: self.annotations_inherit_limit,
        }
    }
}

pub(crate) struct FallbackEntry<S> {
    pub(crate) seq: u64,
    pub(crate) handler: Arc<DynCallToolHandler<S>>,
}

#[derive(Debug, Clone)]
pub(crate) struct RouterConfig {
    pub(crate) separator: Separator,
    pub(crate) conflict_policy: ConflictPolicy,
    pub(crate) inject_instructions: bool,
    pub(crate) server_info: Implementation,
    pub(crate) base_instructions: Option<String>,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            separator: Separator::default(),
            conflict_policy: ConflictPolicy::default(),
            inject_instructions: true,
            server_info: Implementation::from_build_env(),
            base_instructions: None,
        }
    }
}

/// An Axum-style hierarchical MCP tool router that compiles down to [`ToolRouter`],
/// [`McpServer`], or (with `codemode-core`) a built-in Code Mode server.
///
/// # Path format & validation
///
/// Route names and [`Self::nest`] prefixes use dot-separated segments (for example,
/// `"github.pr.create"`). Each segment must be non-empty and contain only ASCII alphanumeric
/// characters, `_`, or `-`. When compiled, segments are joined with the configured
/// [`Separator`] (default [`Separator::Dot`]) and must not exceed MCP's 128-byte tool name
/// limit.
///
/// # Policy inheritance & composition
///
/// - **Exposure**: leaf tool overrides (`#[tool_fn(exposure = ...)]` or
///   [`ToolSpec::with_exposure`](crate::ToolSpec::with_exposure)) take precedence over closer
///   child groups, which take precedence over parent groups.
/// - **Annotations**: merged per-field from outermost group to leaf tool; parent defaults only
///   fill `None` fields on children.
/// - **Isolation on [`Self::merge`]**: merging materializes each side's existing group defaults
///   onto its own routes so sibling routers do not leak policies into each other, while a
///   subsequent [`Self::exposure`] or [`Self::annotations`] call on the combined router still
///   applies as a new root fallback.
///
/// # Fallback routing
///
/// [`Self::fallback`] registers a handler for unregistered tool calls within the current
/// router's namespace. Nested fallbacks are matched longest-prefix-first before the root
/// fallback. Overlapping flattened prefixes under a custom or underscore separator are
/// rejected with [`RouterError::AmbiguousFallback`], except that identical flattened fallback
/// prefixes replace the earlier fallback under [`ConflictPolicy::Overwrite`].
///
/// # Group overview injection
///
/// When [`Self::inject_instructions`] is enabled (the default), compiling into [`McpServer`]
/// appends up to 12 root-most described groups (using [`Self::summary`], or a derived first
/// sentence from [`Self::description`]) to `ServerConfig::instructions`.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use rmcp::model::{JsonObject, Tool};
/// use rmcp_router::{McpRouter, Separator};
///
/// let list_tool = Tool::new("list", "List pull requests", Arc::new(JsonObject::new()));
/// let pr_router = McpRouter::<()>::new()
///     .summary("Pull request workflows")
///     .route("list", (list_tool, || async { "[]".to_string() }));
///
/// let server = McpRouter::new()
///     .separator(Separator::Dot)
///     .nest("github.pr", pr_router)
///     .try_into_server()?;
///
/// assert_eq!(server.manifest().routes[0].path, "github.pr.list");
/// # Ok::<(), rmcp_router::RouterError>(())
/// ```
pub struct McpRouter<S = ()> {
    pub(crate) routes: BTreeMap<Vec<String>, RouteEntry<S>>,
    pub(crate) groups: BTreeMap<Vec<String>, GroupMeta>,
    pub(crate) config: RouterConfig,
    pub(crate) fallbacks: BTreeMap<Vec<String>, FallbackEntry<S>>,
    next_seq: u64,
}

impl<S> Default for McpRouter<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Clone for McpRouter<S> {
    fn clone(&self) -> Self {
        Self {
            routes: self.routes.clone(),
            groups: self.groups.clone(),
            config: self.config.clone(),
            fallbacks: self
                .fallbacks
                .iter()
                .map(|(k, v)| {
                    (k.clone(), FallbackEntry { seq: v.seq, handler: Arc::clone(&v.handler) })
                })
                .collect(),
            next_seq: self.next_seq,
        }
    }
}

impl<S> McpRouter<S> {
    /// Creates an empty [`McpRouter`].
    pub fn new() -> Self {
        Self {
            routes: BTreeMap::new(),
            groups: BTreeMap::new(),
            config: RouterConfig::default(),
            fallbacks: BTreeMap::new(),
            next_seq: 0,
        }
    }

    /// Attaches a concise one-line summary to the current router group.
    ///
    /// Displayed in top-level `ServerInfo.instructions` and parent-level Code Mode browse
    /// listings. Pair with [`Self::description`] to show full routing rules, prerequisites,
    /// and boundaries only when drilling into this group.
    pub fn summary(mut self, summary: impl Into<String>) -> Self {
        self.groups.entry(Vec::new()).or_default().summary = Some(summary.into());
        self
    }

    /// Attaches a detailed human-readable description to the current router group.
    ///
    /// Shown in full when drilling into this group during Code Mode browsing. If
    /// [`Self::summary`] is not set, top-level `instructions` and parent browse listings
    /// automatically derive a concise one-line summary from the first sentence or line.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.groups.entry(Vec::new()).or_default().description = Some(description.into());
        self
    }

    /// Sets default [`ToolAnnotations`] inherited by tools in this router and nested sub-routers.
    ///
    /// Leaf tool annotations always take precedence per-field; parent defaults only fill `None` fields.
    pub fn annotations(mut self, annotations: ToolAnnotations) -> Self {
        self.allow_root_annotations_inheritance();
        self.groups.entry(Vec::new()).or_default().default_annotations = Some(annotations);
        self
    }

    /// Sets default [`Exposure`] inherited by tools in this router and nested sub-routers.
    ///
    /// Leaf tool exposure (`#[tool_fn(exposure = ...)]`) and closer child groups take precedence.
    pub fn exposure(mut self, exposure: Exposure) -> Self {
        self.allow_root_exposure_inheritance();
        self.groups.entry(Vec::new()).or_default().default_exposure = Some(exposure);
        self
    }

    /// Sets the separator used when flattening tool names. Defaults to [`Separator::Dot`].
    pub fn separator(mut self, separator: Separator) -> Self {
        self.config.separator = separator;
        self
    }

    /// Sets how duplicate route paths are handled. Defaults to [`ConflictPolicy::Fail`].
    pub fn conflict_policy(mut self, policy: ConflictPolicy) -> Self {
        self.config.conflict_policy = policy;
        self
    }

    /// Controls whether top-level group summaries are appended to `ServerInfo.instructions`.
    /// Defaults to `true`.
    pub fn inject_instructions(mut self, enabled: bool) -> Self {
        self.config.inject_instructions = enabled;
        self
    }

    /// Sets the [`Implementation`] metadata reported by `ServerHandler::get_info`.
    pub fn server_info(mut self, info: Implementation) -> Self {
        self.config.server_info = info;
        self
    }

    /// Sets base `instructions` for `ServerHandler::get_info`.
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.config.base_instructions = Some(instructions.into());
        self
    }

    /// Returns a deterministic map of `group_path -> effective_summary` formatted with the current [`Separator`].
    pub fn group_summaries(&self) -> BTreeMap<String, String> {
        let sep = self.config.separator.as_str();
        self.groups
            .iter()
            .filter_map(|(path, meta)| {
                if path.is_empty() {
                    return None;
                }
                meta.effective_summary().map(|summary| (path.join(sep), summary))
            })
            .collect()
    }

    /// Returns a deterministic map of `group_path -> description` formatted with the current [`Separator`].
    pub fn group_descriptions(&self) -> BTreeMap<String, String> {
        let sep = self.config.separator.as_str();
        self.groups
            .iter()
            .filter_map(|(path, meta)| {
                if path.is_empty() {
                    return None;
                }
                meta.description.as_ref().map(|desc| (path.join(sep), desc.clone()))
            })
            .collect()
    }

    /// Builds a read-only [`RouterManifest`] snapshot of all groups and flattened routes.
    ///
    /// Note that `manifest()` is a non-validating snapshot: separator validity, 128-byte tool
    /// name limits, and flattened-name collisions under [`ConflictPolicy::Fail`] are enforced
    /// when compiling via [`Self::try_into_tool_router`] or [`Self::try_into_server_with_state`].
    pub fn manifest(&self) -> RouterManifest {
        let sep = self.config.separator.as_str();
        let groups = self
            .groups
            .iter()
            .filter(|(path, _)| !path.is_empty())
            .map(|(path, meta)| {
                let tool_count = self
                    .routes
                    .keys()
                    .filter(|route_path| route_path.starts_with(path.as_slice()))
                    .count();
                GroupInfo {
                    path: path.join(sep),
                    segments: path.clone(),
                    summary: meta.summary.clone(),
                    description: meta.description.clone(),
                    default_annotations: self.resolve_group_annotations(path),
                    default_exposure: self.resolve_group_exposure(path),
                    tool_count,
                }
            })
            .collect();

        let mut routes: Vec<RouteInfo> = Vec::with_capacity(self.routes.len());
        let mut seen_flattened: HashMap<String, usize> = HashMap::new();
        let mut ordered_routes: Vec<_> = self.routes.iter().collect();
        if self.config.conflict_policy == ConflictPolicy::Overwrite {
            ordered_routes.sort_by_key(|(_, entry)| entry.seq);
        }
        for (segments, entry) in ordered_routes {
            let path = segments.join(sep);
            let mut tool = entry.route.attr.clone();
            tool.name = Cow::Owned(path.clone());
            tool.annotations = self.resolve_route_annotations(
                segments,
                tool.annotations,
                entry.annotations_inherit_limit,
            );
            let info = RouteInfo {
                path: path.clone(),
                segments: segments.clone(),
                tool,
                exposure: self.resolve_route_exposure(
                    segments,
                    entry.exposure,
                    entry.exposure_inherit_limit,
                ),
                search_keywords: entry.search_keywords.clone(),
            };
            if self.config.conflict_policy == ConflictPolicy::Overwrite
                && let Some(&existing_idx) = seen_flattened.get(&path)
            {
                routes[existing_idx] = info;
            } else {
                seen_flattened.insert(path, routes.len());
                routes.push(info);
            }
        }

        RouterManifest { separator: self.config.separator, groups, routes }
    }

    /// Wraps every route currently registered in this router (and any configured [`Self::fallback`]
    /// handlers, including nested ones) with a transformation function.
    ///
    /// Apply common authentication, audit, or rate-limiting middleware after all [`Self::nest`]
    /// and [`Self::merge`] calls so it covers routes and scoped fallbacks added during composition.
    /// A root fallback is not a middleware layer for more specific fallbacks.
    ///
    /// When wrapped in Code Mode, this middleware wraps business tool calls (both direct MCP
    /// calls and calls made from inside `execute_code`). To also intercept the `search_tools`
    /// and `execute_code` meta-tools themselves, attach middleware on
    /// `CodeModeBuilder::layer`.
    ///
    /// Stacking multiple `.layer(...)` calls wraps earlier layers inside later ones:
    /// `.layer(a).layer(b)` runs `b` first on request entry and last on response exit.
    ///
    /// For ergonomic async middleware, pair with [`crate::middleware::from_fn`] or
    /// [`crate::middleware::from_fn_with_state`].
    pub fn layer<F>(mut self, mut wrapper: F) -> Self
    where
        S: MaybeSend + 'static,
        F: FnMut(ToolRoute<S>) -> ToolRoute<S>,
    {
        self.routes = self
            .routes
            .into_iter()
            .map(|(path, mut entry)| {
                entry.route = wrapper(entry.route);
                (path, entry)
            })
            .collect();
        self.fallbacks = self
            .fallbacks
            .into_iter()
            .map(|(prefix, fb)| {
                let inner_fb = fb.handler;
                let synthetic = ToolRoute::new_dyn(
                    Tool::new("__fallback", "", schema_for_empty_input()),
                    move |ctx: ToolCallContext<'_, S>| (inner_fb)(ctx),
                );
                (prefix, FallbackEntry { seq: fb.seq, handler: wrapper(synthetic).call })
            })
            .collect();
        self
    }

    /// Sets a fallback handler invoked by [`McpServer`] when a `tools/call` request targets
    /// an unregistered tool name within this router's namespace.
    ///
    /// When nested via [`Self::nest`], the fallback remains scoped to the nested namespace prefix
    /// and is matched using longest-prefix-first lookup before falling back to the root fallback.
    ///
    /// Accepts any [`CallToolHandler<S, A>`] — including functions taking
    /// [`ToolName`](rmcp::handler::server::tool::ToolName), [`State`](crate::State),
    /// [`Parameters`](rmcp::handler::server::wrapper::Parameters), or [`JsonObject`](rmcp::model::JsonObject).
    ///
    /// When not configured, unregistered tool names return `rmcp`'s default protocol-level
    /// `tool not found` error.
    pub fn fallback<H, A>(mut self, handler: H) -> Self
    where
        S: MaybeSend + 'static,
        H: CallToolHandler<S, A> + MaybeSend + Clone + 'static,
    {
        let route = ToolRoute::new(Tool::new("__fallback", "", schema_for_empty_input()), handler);
        let seq = self.next_sequence();
        self.fallbacks.insert(Vec::new(), FallbackEntry { seq, handler: route.call });
        self
    }

    /// Registers a tool route under `name` (supports dotted paths like `"pr.create"`).
    ///
    /// # Panics
    /// Panics if `name` is invalid or conflicts with an existing route under [`ConflictPolicy::Fail`].
    pub fn route<R, M>(self, name: impl AsRef<str>, route: R) -> Self
    where
        R: IntoRouterRoute<S, M>,
    {
        self.try_route(name, route).unwrap_or_else(|e| panic!("failed to register route: {e}"))
    }

    /// Fallible variant of [`Self::route`].
    ///
    /// # Errors
    ///
    /// Returns [`RouterError::EmptySegment`] or [`RouterError::InvalidSegment`] if `name` is
    /// malformed, or [`RouterError::DuplicateRoute`] if the path already exists under
    /// [`ConflictPolicy::Fail`].
    pub fn try_route<R, M>(mut self, name: impl AsRef<str>, route: R) -> Result<Self, RouterError>
    where
        R: IntoRouterRoute<S, M>,
    {
        let segments = parse_segments(name.as_ref())?;
        let normalized = route.into_router_route();
        self.insert_route(
            segments,
            RouteEntry {
                route: normalized.route,
                exposure: normalized.exposure,
                search_keywords: normalized.search_keywords,
                seq: 0,
                exposure_inherit_limit: None,
                annotations_inherit_limit: None,
            },
        )?;
        Ok(self)
    }

    /// Registers a tool using its own declared name (from `#[tool_fn]` or `Tool::name`).
    ///
    /// Prefer this over [`Self::route`] when the tool's name is defined cohesively on the
    /// handler function itself; use [`Self::route`] when overriding or aliasing the path.
    ///
    /// # Panics
    /// Panics if the tool's name is invalid or conflicts with an existing route.
    pub fn tool<R, M>(self, route: R) -> Self
    where
        R: IntoRouterRoute<S, M>,
    {
        self.try_tool(route).unwrap_or_else(|e| panic!("failed to register tool: {e}"))
    }

    /// Fallible variant of [`Self::tool`].
    ///
    /// # Errors
    ///
    /// Returns [`RouterError::EmptySegment`] or [`RouterError::InvalidSegment`] if the tool's
    /// declared name is malformed, or [`RouterError::DuplicateRoute`] on conflict under
    /// [`ConflictPolicy::Fail`].
    pub fn try_tool<R, M>(mut self, route: R) -> Result<Self, RouterError>
    where
        R: IntoRouterRoute<S, M>,
    {
        let normalized = route.into_router_route();
        let segments = parse_segments(normalized.route.attr.name.as_ref())?;
        self.insert_route(
            segments,
            RouteEntry {
                route: normalized.route,
                exposure: normalized.exposure,
                search_keywords: normalized.search_keywords,
                seq: 0,
                exposure_inherit_limit: None,
                annotations_inherit_limit: None,
            },
        )?;
        Ok(self)
    }

    /// Registers a batch of tools using each tool's own declared name.
    ///
    /// Pairs with `tools![fn_a, fn_b, ...]` (under the default `macros` feature) for concise,
    /// explicit group registration.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # #[cfg(feature = "macros")]
    /// # fn main() {
    /// use rmcp_router::{McpRouter, tool_fn, tools};
    ///
    /// #[tool_fn]
    /// async fn list_prs() -> String { "[]".into() }
    ///
    /// #[tool_fn]
    /// async fn get_pr() -> String { "{}".into() }
    ///
    /// let router = McpRouter::<()>::new()
    ///     .summary("Pull request workflows")
    ///     .tools(tools![list_prs, get_pr]);
    /// assert_eq!(router.manifest().routes.len(), 2);
    /// # }
    /// # #[cfg(not(feature = "macros"))]
    /// # fn main() {}
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if any tool name is invalid or conflicts with an existing route under
    /// [`ConflictPolicy::Fail`].
    pub fn tools<I, R, M>(self, routes: I) -> Self
    where
        I: IntoIterator<Item = R>,
        R: IntoRouterRoute<S, M>,
    {
        self.try_tools(routes).unwrap_or_else(|e| panic!("failed to register tools: {e}"))
    }

    /// Fallible variant of [`Self::tools`].
    ///
    /// # Errors
    ///
    /// Returns [`RouterError::EmptySegment`] or [`RouterError::InvalidSegment`] if any tool's
    /// name is malformed, or [`RouterError::DuplicateRoute`] on conflict under
    /// [`ConflictPolicy::Fail`].
    pub fn try_tools<I, R, M>(mut self, routes: I) -> Result<Self, RouterError>
    where
        I: IntoIterator<Item = R>,
        R: IntoRouterRoute<S, M>,
    {
        for route in routes {
            self = self.try_tool(route)?;
        }
        Ok(self)
    }

    /// Nests a sub-router under `prefix` (supports dotted prefixes like `"github.pr"`).
    ///
    /// # Panics
    /// Panics if `prefix` is invalid or any nested route conflicts under [`ConflictPolicy::Fail`].
    pub fn nest(self, prefix: impl AsRef<str>, sub: McpRouter<S>) -> Self {
        self.try_nest(prefix, sub).unwrap_or_else(|e| panic!("failed to nest router: {e}"))
    }

    /// Fallible variant of [`Self::nest`].
    ///
    /// # Errors
    ///
    /// Returns [`RouterError::EmptySegment`] or [`RouterError::InvalidSegment`] if `prefix` is
    /// malformed, or [`RouterError::DuplicateRoute`] / [`RouterError::DuplicateFallback`] on
    /// conflict under [`ConflictPolicy::Fail`].
    pub fn try_nest(
        mut self,
        prefix: impl AsRef<str>,
        mut sub: McpRouter<S>,
    ) -> Result<Self, RouterError> {
        let prefix_segs = parse_segments(prefix.as_ref())?;
        sub.shift_inherit_limits_for_nest(prefix_segs.len());
        let occupied = self.groups.contains_key(&prefix_segs)
            || self.routes.keys().any(|path| path.starts_with(&prefix_segs));
        if occupied {
            self.materialize_route_policies(&prefix_segs);
        }

        for (sub_group_path, meta) in sub.groups {
            let mut full_group_path = prefix_segs.clone();
            full_group_path.extend(sub_group_path);
            let entry = self.groups.entry(full_group_path).or_default();
            if meta.summary.is_some() {
                entry.summary = meta.summary;
            }
            if meta.description.is_some() {
                entry.description = meta.description;
            }
            entry.default_annotations =
                merge_annotations(entry.default_annotations.as_ref(), meta.default_annotations);
            entry.default_exposure = meta.default_exposure.or(entry.default_exposure);
        }

        let mut sub_routes: Vec<_> = sub.routes.into_iter().collect();
        sub_routes.sort_by_key(|(_, entry)| entry.seq);
        for (sub_path, entry) in sub_routes {
            let mut full_path = prefix_segs.clone();
            full_path.extend(sub_path);
            self.insert_route(full_path, entry)?;
        }

        let mut sub_fallbacks: Vec<_> = sub.fallbacks.into_iter().collect();
        sub_fallbacks.sort_by_key(|(_, fb)| fb.seq);
        for (sub_fb_prefix, fb) in sub_fallbacks {
            let mut full_prefix = prefix_segs.clone();
            full_prefix.extend(sub_fb_prefix);
            self.insert_fallback(full_prefix, fb.handler)?;
        }

        Ok(self)
    }

    /// Merges another router at the same namespace level.
    ///
    /// An existing root fallback is retained for compatibility; scoped fallbacks use the configured
    /// conflict policy.
    ///
    /// # Panics
    /// Panics if any route conflicts under [`ConflictPolicy::Fail`].
    pub fn merge(self, other: McpRouter<S>) -> Self {
        self.try_merge(other).unwrap_or_else(|e| panic!("failed to merge router: {e}"))
    }

    /// Fallible variant of [`Self::merge`].
    ///
    /// # Errors
    ///
    /// Returns [`RouterError::DuplicateRoute`] or [`RouterError::DuplicateFallback`] if `other`
    /// collides with an existing route or scoped fallback under [`ConflictPolicy::Fail`].
    pub fn try_merge(mut self, mut other: McpRouter<S>) -> Result<Self, RouterError> {
        self.materialize_route_policies(&[]);
        other.materialize_route_policies(&[]);
        for (group_path, meta) in other.groups {
            let entry = self.groups.entry(group_path).or_default();
            if entry.summary.is_none() {
                entry.summary = meta.summary;
            }
            if entry.description.is_none() {
                entry.description = meta.description;
            }
            entry.default_annotations = merge_annotations(
                meta.default_annotations.as_ref(),
                entry.default_annotations.take(),
            );
            if entry.default_exposure.is_none() {
                entry.default_exposure = meta.default_exposure;
            }
        }

        let mut other_routes: Vec<_> = other.routes.into_iter().collect();
        other_routes.sort_by_key(|(_, entry)| entry.seq);
        for (path, entry) in other_routes {
            self.insert_route(path, entry)?;
        }

        let mut other_fallbacks: Vec<_> = other.fallbacks.into_iter().collect();
        other_fallbacks.sort_by_key(|(_, fb)| fb.seq);
        for (fb_prefix, fb) in other_fallbacks {
            if fb_prefix.is_empty() && self.fallbacks.contains_key(&fb_prefix) {
                continue;
            }
            self.insert_fallback(fb_prefix, fb.handler)?;
        }

        Ok(self)
    }

    /// Mounts an existing `rmcp::ToolRouter<S>` under `prefix`.
    /// Disabled routes in `router` are automatically excluded.
    ///
    /// # Panics
    /// Panics if `prefix` or any tool name is invalid, or on route conflict.
    pub fn nest_tool_router(self, prefix: impl AsRef<str>, router: ToolRouter<S>) -> Self {
        self.try_nest_tool_router(prefix, router)
            .unwrap_or_else(|e| panic!("failed to nest ToolRouter: {e}"))
    }

    /// Fallible variant of [`Self::nest_tool_router`].
    ///
    /// # Errors
    ///
    /// Returns [`RouterError::EmptySegment`] or [`RouterError::InvalidSegment`] if `prefix` or
    /// any tool name in `router` is malformed, or [`RouterError::DuplicateRoute`] on conflict
    /// under [`ConflictPolicy::Fail`].
    pub fn try_nest_tool_router(
        mut self,
        prefix: impl AsRef<str>,
        router: ToolRouter<S>,
    ) -> Result<Self, RouterError> {
        let prefix_segs = parse_segments(prefix.as_ref())?;

        for route in router {
            let tool_segs = parse_segments(route.attr.name.as_ref())?;
            let mut full_path = prefix_segs.clone();
            full_path.extend(tool_segs);
            self.insert_route(
                full_path,
                RouteEntry {
                    route,
                    exposure: None,
                    search_keywords: Vec::new(),
                    seq: 0,
                    exposure_inherit_limit: None,
                    annotations_inherit_limit: None,
                },
            )?;
        }

        Ok(self)
    }

    fn resolve_group_exposure(&self, group_path: &[String]) -> Option<Exposure> {
        for len in (0..=group_path.len()).rev() {
            if let Some(exp) = self.groups.get(&group_path[..len]).and_then(|g| g.default_exposure)
            {
                return Some(exp);
            }
        }
        None
    }

    fn resolve_group_annotations(&self, group_path: &[String]) -> Option<ToolAnnotations> {
        let mut acc: Option<ToolAnnotations> = None;
        for len in 0..=group_path.len() {
            if let Some(ann) =
                self.groups.get(&group_path[..len]).and_then(|g| g.default_annotations.clone())
            {
                acc = merge_annotations(acc.as_ref(), Some(ann));
            }
        }
        acc
    }

    fn resolve_route_exposure(
        &self,
        route_path: &[String],
        explicit: Option<Exposure>,
        inherit_limit: Option<usize>,
    ) -> Option<Exposure> {
        explicit.or_else(|| {
            let parent = &route_path[..route_path.len().saturating_sub(1)];
            let max_len = match inherit_limit {
                None => parent.len() + 1,
                Some(limit) => limit.min(parent.len() + 1),
            };
            for len in (0..max_len).rev() {
                if let Some(exp) = self.groups.get(&parent[..len]).and_then(|g| g.default_exposure)
                {
                    return Some(exp);
                }
            }
            None
        })
    }

    fn resolve_route_annotations(
        &self,
        route_path: &[String],
        leaf: Option<ToolAnnotations>,
        inherit_limit: Option<usize>,
    ) -> Option<ToolAnnotations> {
        let parent = &route_path[..route_path.len().saturating_sub(1)];
        let max_len = match inherit_limit {
            None => parent.len() + 1,
            Some(limit) => limit.min(parent.len() + 1),
        };
        let mut acc: Option<ToolAnnotations> = None;
        for len in 0..max_len {
            if let Some(ann) =
                self.groups.get(&parent[..len]).and_then(|g| g.default_annotations.clone())
            {
                acc = merge_annotations(acc.as_ref(), Some(ann));
            }
        }
        merge_annotations(acc.as_ref(), leaf)
    }

    fn allow_root_exposure_inheritance(&mut self) {
        for entry in self.routes.values_mut() {
            if entry.exposure_inherit_limit == Some(0) {
                entry.exposure_inherit_limit = Some(1);
            }
        }
    }

    fn allow_root_annotations_inheritance(&mut self) {
        for entry in self.routes.values_mut() {
            if entry.annotations_inherit_limit == Some(0) {
                entry.annotations_inherit_limit = Some(1);
            }
        }
    }

    fn shift_inherit_limits_for_nest(&mut self, prefix_len: usize) {
        for entry in self.routes.values_mut() {
            if let Some(limit) = entry.exposure_inherit_limit {
                entry.exposure_inherit_limit = Some(prefix_len + limit.max(1));
            }
            if let Some(limit) = entry.annotations_inherit_limit {
                entry.annotations_inherit_limit = Some(prefix_len + limit.max(1));
            }
        }
    }

    fn materialize_route_policies(&mut self, prefix: &[String]) {
        let resolved: Vec<_> = self
            .routes
            .iter()
            .filter(|(path, _)| path.starts_with(prefix))
            .map(|(path, entry)| {
                (
                    path.clone(),
                    self.resolve_route_exposure(path, entry.exposure, entry.exposure_inherit_limit),
                    self.resolve_route_annotations(
                        path,
                        entry.route.attr.annotations.clone(),
                        entry.annotations_inherit_limit,
                    ),
                )
            })
            .collect();
        for (path, exposure, annotations) in resolved {
            let entry = self.routes.get_mut(&path).expect("route was collected from this map");
            entry.exposure = exposure;
            entry.route.attr.annotations = annotations;
            entry.exposure_inherit_limit = Some(0);
            entry.annotations_inherit_limit = Some(0);
        }
    }

    fn next_sequence(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        seq
    }

    fn insert_route(
        &mut self,
        path: Vec<String>,
        mut entry: RouteEntry<S>,
    ) -> Result<(), RouterError> {
        if self.config.conflict_policy == ConflictPolicy::Fail && self.routes.contains_key(&path) {
            return Err(RouterError::DuplicateRoute {
                path: path.join(self.config.separator.as_str()),
            });
        }
        entry.seq = self.next_sequence();
        self.routes.insert(path, entry);
        Ok(())
    }

    fn insert_fallback(
        &mut self,
        prefix: Vec<String>,
        handler: Arc<DynCallToolHandler<S>>,
    ) -> Result<(), RouterError> {
        if self.config.conflict_policy == ConflictPolicy::Fail
            && self.fallbacks.contains_key(&prefix)
        {
            return Err(RouterError::DuplicateFallback {
                prefix: prefix.join(self.config.separator.as_str()),
            });
        }
        let seq = self.next_sequence();
        self.fallbacks.insert(prefix, FallbackEntry { seq, handler });
        Ok(())
    }

    fn validate_scoped_fallback_namespaces(&self) -> Result<(), RouterError> {
        let sep = self.config.separator.as_str();
        let overwrite = self.config.conflict_policy == ConflictPolicy::Overwrite;
        let mut paths = BTreeSet::new();
        paths.extend(self.groups.keys().cloned());
        paths.extend(self.fallbacks.keys().cloned());
        for route in self.routes.keys() {
            for len in 1..=route.len() {
                paths.insert(route[..len].to_vec());
            }
        }

        for prefix in self.fallbacks.keys().filter(|prefix| !prefix.is_empty()) {
            let flattened_prefix = prefix.join(sep);
            let prefix_with_sep = format!("{flattened_prefix}{sep}");
            let conflict = paths.iter().find(|path| {
                if path.starts_with(prefix.as_slice()) || prefix.starts_with(path.as_slice()) {
                    return false;
                }
                let flattened_path = path.join(sep);
                if overwrite
                    && flattened_path == flattened_prefix
                    && self.fallbacks.contains_key(path.as_slice())
                {
                    return false;
                }
                let path_with_sep = format!("{flattened_path}{sep}");
                prefix_with_sep.starts_with(&path_with_sep)
                    || path_with_sep.starts_with(&prefix_with_sep)
            });
            if let Some(path) = conflict {
                return Err(RouterError::AmbiguousFallback {
                    prefix: flattened_prefix,
                    conflicting_path: path.join(sep),
                    separator: sep,
                });
            }
        }
        Ok(())
    }

    pub(crate) fn build_server_config(&self) -> (ServerConfig, bool) {
        let mut config = ServerConfig::default();
        config.capabilities = ServerCapabilities::builder().enable_tools().build();
        config.server_info = self.config.server_info.clone();
        config.instructions = self.config.base_instructions.clone();
        let mut injected = false;

        if self.config.inject_instructions {
            let l0 = self.format_l0_instructions();
            if let Some(l0) = l0 {
                config.instructions = Some(match config.instructions {
                    Some(existing) if !existing.trim().is_empty() => format!("{existing}\n\n{l0}"),
                    _ => l0,
                });
                injected = true;
            }
        }

        (config, injected)
    }

    fn format_l0_instructions(&self) -> Option<String> {
        let sep = self.config.separator.as_str();
        let mut described_roots: Vec<(&Vec<String>, String)> = Vec::new();

        for (path, meta) in &self.groups {
            if path.is_empty() || !self.routes.keys().any(|r| r.starts_with(path.as_slice())) {
                continue;
            }
            let Some(summary) = meta.effective_summary() else {
                continue;
            };
            let has_described_ancestor = (1..path.len()).any(|len| {
                self.groups
                    .get(&path[..len])
                    .is_some_and(|ancestor| ancestor.effective_summary().is_some())
            });
            if !has_described_ancestor {
                described_roots.push((path, summary));
            }
        }

        if described_roots.is_empty() {
            return None;
        }

        let total = described_roots.len();
        let shown = total.min(MAX_L0_INSTRUCTIONS_GROUPS);
        let mut out = String::from("Available tool groups:\n");
        for (path, summary) in described_roots.into_iter().take(shown) {
            out.push_str(&format!("- `{}`: {}\n", path.join(sep), summary));
        }
        if total > shown {
            out.push_str(&format!("- ...and {} more groups\n", total - shown));
        }
        Some(out.trim_end().to_string())
    }
}

impl<S> McpRouter<S>
where
    S: MaybeSend + Sync + 'static,
{
    /// Binds `state` into every route (and any configured [`Self::fallback`]) in this router,
    /// producing an [`McpRouter<NewS>`].
    ///
    /// `state` is wrapped once in an [`Arc`] and borrowed as `&S` by each route without
    /// requiring `S: Clone`. This lets domain sub-routers encapsulate their own state and
    /// convert to `McpRouter<()>` (or any outer state `NewS`) before being nested into a root
    /// router.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use rmcp::model::{JsonObject, Tool};
    /// use rmcp_router::{McpRouter, State};
    ///
    /// #[derive(Clone)]
    /// struct DbState { url: String }
    ///
    /// let tool = Tool::new("ping", "Ping database", Arc::new(JsonObject::new()));
    /// let db_router: McpRouter<()> = McpRouter::new()
    ///     .route("ping", (tool, |State(db): State<DbState>| async move { db.url }))
    ///     .with_state(DbState { url: "postgres://localhost/app".into() });
    ///
    /// let root = McpRouter::new().nest("db", db_router);
    /// assert_eq!(root.manifest().routes[0].path, "db.ping");
    /// ```
    pub fn with_state<NewS>(self, state: S) -> McpRouter<NewS>
    where
        NewS: MaybeSend + 'static,
    {
        let state = Arc::new(state);
        let routes = self
            .routes
            .into_iter()
            .map(|(path, entry)| {
                let inner_call = entry.route.call;
                let state = Arc::clone(&state);
                let wrapped =
                    ToolRoute::new_dyn(entry.route.attr, move |ctx: ToolCallContext<'_, NewS>| {
                        let inner_call = Arc::clone(&inner_call);
                        let state = Arc::clone(&state);
                        Box::pin(async move {
                            let (params, request_context) = into_call_parts(ctx);
                            let inner_ctx =
                                ToolCallContext::new(state.as_ref(), params, request_context);
                            (inner_call)(inner_ctx).await
                        })
                    });
                (
                    path,
                    RouteEntry {
                        route: wrapped,
                        exposure: entry.exposure,
                        search_keywords: entry.search_keywords,
                        seq: entry.seq,
                        exposure_inherit_limit: entry.exposure_inherit_limit,
                        annotations_inherit_limit: entry.annotations_inherit_limit,
                    },
                )
            })
            .collect();

        let fallbacks = self
            .fallbacks
            .into_iter()
            .map(|(prefix, fb)| {
                let inner_fb = fb.handler;
                let state = Arc::clone(&state);
                let wrapped = ToolRoute::new_dyn(
                    Tool::new("__fallback", "", schema_for_empty_input()),
                    move |ctx: ToolCallContext<'_, NewS>| {
                        let inner_fb = Arc::clone(&inner_fb);
                        let state = Arc::clone(&state);
                        Box::pin(async move {
                            let (params, request_context) = into_call_parts(ctx);
                            let inner_ctx =
                                ToolCallContext::new(state.as_ref(), params, request_context);
                            (inner_fb)(inner_ctx).await
                        })
                    },
                );
                (prefix, FallbackEntry { seq: fb.seq, handler: wrapped.call })
            })
            .collect();

        McpRouter {
            routes,
            groups: self.groups,
            config: self.config,
            fallbacks,
            next_seq: self.next_seq,
        }
    }

    /// Maps an outer state `Outer` to `&S` for every route (and any configured [`Self::fallback`])
    /// in this router.
    ///
    /// Unlike [`Self::with_state`], `map_state` borrows a sub-slice from a shared root state
    /// without duplicating or cloning it.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::sync::Arc;
    /// use rmcp::model::{JsonObject, Tool};
    /// use rmcp_router::{McpRouter, State};
    ///
    /// struct AppState { billing: BillingState }
    /// #[derive(Clone)]
    /// struct BillingState { currency: String }
    ///
    /// let tool = Tool::new("currency", "Show currency", Arc::new(JsonObject::new()));
    /// let billing = McpRouter::<BillingState>::new()
    ///     .route("currency", (tool, |State(b): State<BillingState>| async move { b.currency }))
    ///     .map_state(|app: &AppState| &app.billing);
    ///
    /// let server = McpRouter::new()
    ///     .nest("billing", billing)
    ///     .into_server_with_state(AppState {
    ///         billing: BillingState { currency: "USD".into() },
    ///     });
    /// assert_eq!(server.manifest().routes[0].path, "billing.currency");
    /// ```
    pub fn map_state<Outer, F>(self, mapper: F) -> McpRouter<Outer>
    where
        Outer: MaybeSend + 'static,
        F: Fn(&Outer) -> &S + MaybeSend + Sync + Clone + 'static,
    {
        let routes = self
            .routes
            .into_iter()
            .map(|(path, entry)| {
                let inner_call = entry.route.call;
                let mapper = mapper.clone();
                let wrapped =
                    ToolRoute::new_dyn(entry.route.attr, move |ctx: ToolCallContext<'_, Outer>| {
                        let inner_call = Arc::clone(&inner_call);
                        let mapper = mapper.clone();
                        Box::pin(async move {
                            let inner_service = mapper(ctx.service);
                            let (params, request_context) = into_call_parts(ctx);
                            let inner_ctx =
                                ToolCallContext::new(inner_service, params, request_context);
                            (inner_call)(inner_ctx).await
                        })
                    });
                (
                    path,
                    RouteEntry {
                        route: wrapped,
                        exposure: entry.exposure,
                        search_keywords: entry.search_keywords,
                        seq: entry.seq,
                        exposure_inherit_limit: entry.exposure_inherit_limit,
                        annotations_inherit_limit: entry.annotations_inherit_limit,
                    },
                )
            })
            .collect();

        let fallbacks = self
            .fallbacks
            .into_iter()
            .map(|(prefix, fb)| {
                let inner_fb = fb.handler;
                let mapper = mapper.clone();
                let wrapped = ToolRoute::new_dyn(
                    Tool::new("__fallback", "", schema_for_empty_input()),
                    move |ctx: ToolCallContext<'_, Outer>| {
                        let inner_fb = Arc::clone(&inner_fb);
                        let mapper = mapper.clone();
                        Box::pin(async move {
                            let inner_service = mapper(ctx.service);
                            let (params, request_context) = into_call_parts(ctx);
                            let inner_ctx =
                                ToolCallContext::new(inner_service, params, request_context);
                            (inner_fb)(inner_ctx).await
                        })
                    },
                );
                (prefix, FallbackEntry { seq: fb.seq, handler: wrapped.call })
            })
            .collect();

        McpRouter {
            routes,
            groups: self.groups,
            config: self.config,
            fallbacks,
            next_seq: self.next_seq,
        }
    }
}

impl<S> McpRouter<S>
where
    S: MaybeSend + 'static,
{
    /// Compiles this router into a standard [`ToolRouter<S>`].
    ///
    /// # Panics
    ///
    /// Panics if separator validation, tool name length validation, or flattened route
    /// uniqueness validation fails. Use [`Self::try_into_tool_router`] for fallible compilation.
    pub fn into_tool_router(self) -> ToolRouter<S> {
        self.try_into_tool_router().unwrap_or_else(|e| panic!("failed to build ToolRouter: {e}"))
    }

    /// Fallible variant of [`Self::into_tool_router`].
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`RouterError::InvalidSeparator`] if a custom separator is empty or contains
    ///   whitespace/control characters.
    /// - [`RouterError::ToolNameTooLong`] if any flattened tool name exceeds 128 bytes.
    /// - [`RouterError::DuplicateRoute`] if two distinct logical paths flatten to the same
    ///   name under [`ConflictPolicy::Fail`].
    pub fn try_into_tool_router(self) -> Result<ToolRouter<S>, RouterError> {
        let sep = self.config.separator.as_str();
        validate_separator(sep)?;
        let conflict_policy = self.config.conflict_policy;
        let mut out = ToolRouter::new();
        let mut seen: HashMap<String, ()> = HashMap::new();

        let groups = self.groups;
        let resolve_ann =
            |route_path: &[String], leaf: Option<ToolAnnotations>, inherit_limit: Option<usize>| {
                let parent = &route_path[..route_path.len().saturating_sub(1)];
                let max_len = match inherit_limit {
                    None => parent.len() + 1,
                    Some(limit) => limit.min(parent.len() + 1),
                };
                let mut acc: Option<ToolAnnotations> = None;
                for len in 0..max_len {
                    if let Some(ann) =
                        groups.get(&parent[..len]).and_then(|g| g.default_annotations.clone())
                    {
                        acc = merge_annotations(acc.as_ref(), Some(ann));
                    }
                }
                merge_annotations(acc.as_ref(), leaf)
            };

        let mut ordered_routes: Vec<_> = self.routes.into_iter().collect();
        if conflict_policy == ConflictPolicy::Overwrite {
            ordered_routes.sort_by_key(|(_, entry)| entry.seq);
        }

        for (segments, mut entry) in ordered_routes {
            let full_name = segments.join(sep);
            if full_name.len() > MAX_TOOL_NAME_LEN {
                return Err(RouterError::ToolNameTooLong { len: full_name.len(), name: full_name });
            }
            if conflict_policy == ConflictPolicy::Fail && seen.contains_key(&full_name) {
                return Err(RouterError::DuplicateRoute { path: full_name });
            }
            seen.insert(full_name.clone(), ());
            entry.route.attr.name = Cow::Owned(full_name);
            entry.route.attr.annotations = resolve_ann(
                &segments,
                entry.route.attr.annotations.take(),
                entry.annotations_inherit_limit,
            );
            out.add_route(entry.route);
        }

        Ok(out)
    }

    /// Compiles this router with `state` into a ready-to-serve [`McpServer<S>`].
    ///
    /// # Panics
    ///
    /// Panics if separator validation, scoped fallback validation, tool name length validation,
    /// or flattened route uniqueness validation fails. Use [`Self::try_into_server_with_state`]
    /// for fallible compilation.
    pub fn into_server_with_state(self, state: S) -> McpServer<S>
    where
        S: Sync,
    {
        self.try_into_server_with_state(state)
            .unwrap_or_else(|e| panic!("failed to build McpServer: {e}"))
    }

    /// Fallible variant of [`Self::into_server_with_state`].
    ///
    /// # Errors
    ///
    /// Returns [`RouterError::InvalidSeparator`], [`RouterError::AmbiguousFallback`],
    /// [`RouterError::DuplicateFallback`], [`RouterError::ToolNameTooLong`], or
    /// [`RouterError::DuplicateRoute`] if compilation validation fails.
    pub fn try_into_server_with_state(mut self, state: S) -> Result<McpServer<S>, RouterError>
    where
        S: Sync,
    {
        let sep = self.config.separator.as_str();
        validate_separator(sep)?;
        self.validate_scoped_fallback_namespaces()?;
        let (config, l0_instructions_injected) = self.build_server_config();
        let base_instructions = self.config.base_instructions.clone();
        let inject_instructions = self.config.inject_instructions;
        let conflict_policy = self.config.conflict_policy;
        let manifest = Arc::new(self.manifest());
        let mut raw_fallbacks = std::mem::take(&mut self.fallbacks);
        let root_fallback = raw_fallbacks.remove(&Vec::new()).map(|fb| fb.handler);
        let router = self.try_into_tool_router()?;

        let mut ordered_fallbacks: Vec<_> = raw_fallbacks.into_iter().collect();
        if conflict_policy == ConflictPolicy::Overwrite {
            ordered_fallbacks.sort_by_key(|(_, fb)| fb.seq);
        }

        let mut seen_fallbacks: HashMap<String, usize> = HashMap::new();
        let mut scoped_fallbacks: Vec<ScopedFallback<S>> =
            Vec::with_capacity(ordered_fallbacks.len());
        for (segments, fb) in ordered_fallbacks {
            let prefix = segments.join(sep);
            if let Some(&existing_idx) = seen_fallbacks.get(&prefix) {
                if conflict_policy == ConflictPolicy::Fail {
                    return Err(RouterError::DuplicateFallback { prefix });
                }
                scoped_fallbacks[existing_idx].handler = fb.handler;
            } else {
                let prefix_with_sep = format!("{prefix}{sep}");
                seen_fallbacks.insert(prefix.clone(), scoped_fallbacks.len());
                scoped_fallbacks.push(ScopedFallback {
                    prefix,
                    prefix_with_sep,
                    handler: fb.handler,
                });
            }
        }
        scoped_fallbacks.sort_by(|a, b| {
            b.prefix.len().cmp(&a.prefix.len()).then_with(|| a.prefix.cmp(&b.prefix))
        });

        Ok(McpServer {
            router: Arc::new(router),
            state: Arc::new(state),
            config,
            base_instructions,
            inject_instructions,
            manifest,
            scoped_fallbacks: Arc::from(scoped_fallbacks),
            root_fallback,
            l0_instructions_injected,
        })
    }
}

impl McpRouter<()> {
    /// Compiles this stateless router into a ready-to-serve [`McpServer<()>`].
    ///
    /// # Panics
    ///
    /// Panics if compilation validation fails. Use [`Self::try_into_server`] for fallible
    /// compilation.
    pub fn into_server(self) -> McpServer<()> {
        self.into_server_with_state(())
    }

    /// Fallible variant of [`Self::into_server`].
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`Self::try_into_server_with_state`].
    pub fn try_into_server(self) -> Result<McpServer<()>, RouterError> {
        self.try_into_server_with_state(())
    }
}

fn validate_separator(separator: &'static str) -> Result<(), RouterError> {
    if separator.is_empty() || separator.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(RouterError::InvalidSeparator { separator });
    }
    Ok(())
}

pub(crate) fn parse_segments(input: &str) -> Result<Vec<String>, RouterError> {
    if input.is_empty() {
        return Err(RouterError::EmptySegment { input: input.to_string() });
    }

    let mut segments = Vec::new();
    for raw in input.split('.') {
        if raw.is_empty() {
            return Err(RouterError::EmptySegment { input: input.to_string() });
        }
        if !raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            return Err(RouterError::InvalidSegment {
                segment: raw.to_string(),
                input: input.to_string(),
            });
        }
        segments.push(raw.to_string());
    }

    Ok(segments)
}

fn merge_annotations(
    parent: Option<&ToolAnnotations>,
    child: Option<ToolAnnotations>,
) -> Option<ToolAnnotations> {
    match (parent, child) {
        (None, child) => child,
        (Some(parent), None) => Some(parent.clone()),
        (Some(parent), Some(mut child)) => {
            if child.title.is_none() {
                child.title.clone_from(&parent.title);
            }
            if child.read_only_hint.is_none() {
                child.read_only_hint = parent.read_only_hint;
            }
            if child.destructive_hint.is_none() {
                child.destructive_hint = parent.destructive_hint;
            }
            if child.idempotent_hint.is_none() {
                child.idempotent_hint = parent.idempotent_hint;
            }
            if child.open_world_hint.is_none() {
                child.open_world_hint = parent.open_world_hint;
            }
            Some(child)
        }
    }
}

pub(crate) fn into_call_parts<S>(
    ctx: ToolCallContext<'_, S>,
) -> (CallToolRequestParams, RequestContext<RoleServer>) {
    let ToolCallContext {
        service: _,
        name,
        arguments,
        request_context,
        input_responses,
        request_state,
        ..
    } = ctx;
    let mut params = CallToolRequestParams::new(name);
    params.arguments = arguments;
    params.input_responses = input_responses;
    params.request_state = request_state;
    (params, request_context)
}
