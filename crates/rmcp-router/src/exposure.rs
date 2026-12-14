use std::marker::PhantomData;

use rmcp::{
    handler::server::{
        router::tool::{IntoToolRoute, ToolRoute},
        tool::CallToolHandler,
    },
    model::Tool,
    service::MaybeSend,
};
use serde::{Deserialize, Serialize};

/// Orthogonal visibility and invocation controls for one MCP tool.
///
/// Always available in core `rmcp-router` with zero runtime overhead when `codemode-core` is
/// disabled. When Code Mode is enabled, this policy is read directly from
/// [`RouterManifest`](crate::RouterManifest) without polluting MCP wire `Tool._meta`.
///
/// # Presets
///
/// | Preset | `direct` | `search` | `code_mode` | Use case |
/// | --- | :---: | :---: | :---: | --- |
/// | [`Self::CODE_MODE_ONLY`] *(default)* | `false` | `true` | `true` | Progressive discovery & sandboxed execution |
/// | [`Self::DIRECT`] | `true` | `false` | `false` | Classic MCP `tools/list` + `tools/call` only |
/// | [`Self::ALL`] | `true` | `true` | `true` | Available both directly and in Code Mode |
/// | [`Self::INTERNAL_CODE_ONLY`] | `false` | `false` | `true` | Hidden from search, callable by known JS path |
/// | [`Self::HIDDEN`] | `false` | `false` | `false` | Disabled across all surfaces |
///
/// # Examples
///
/// ```rust
/// use rmcp_router::Exposure;
///
/// let custom = Exposure::DIRECT.with_search(true);
/// assert!(custom.is_valid());
///
/// // A tool that is searchable but callable nowhere is invalid:
/// let invalid = Exposure::HIDDEN.with_search(true);
/// assert!(!invalid.is_valid());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exposure {
    /// If `true`, the tool is listed in MCP `tools/list` and directly callable via `tools/call`.
    pub direct: bool,
    /// If `true`, the tool is indexed and discoverable via `search_tools`.
    pub search: bool,
    /// If `true`, the tool is bound and callable inside `execute_code`.
    pub code_mode: bool,
}

impl Exposure {
    /// Default for Code Mode: hidden from `tools/list`, discoverable via `search_tools`,
    /// and callable inside `execute_code`.
    pub const CODE_MODE_ONLY: Self = Self { direct: false, search: true, code_mode: true };

    /// Classic direct MCP tool: listed in `tools/list` and directly callable, excluded from Code Mode.
    pub const DIRECT: Self = Self { direct: true, search: false, code_mode: false };

    /// Exposed everywhere: directly listed/callable AND discoverable/callable in Code Mode.
    pub const ALL: Self = Self { direct: true, search: true, code_mode: true };

    /// Unlisted and unsearchable, but callable inside `execute_code` if the script knows its name.
    pub const INTERNAL_CODE_ONLY: Self = Self { direct: false, search: false, code_mode: true };

    /// Completely hidden and disabled across all surfaces.
    pub const HIDDEN: Self = Self { direct: false, search: false, code_mode: false };

    /// Returns a copy with [`Self::direct`] updated.
    #[must_use]
    pub const fn with_direct(mut self, direct: bool) -> Self {
        self.direct = direct;
        self
    }

    /// Returns a copy with [`Self::search`] updated.
    #[must_use]
    pub const fn with_search(mut self, search: bool) -> Self {
        self.search = search;
        self
    }

    /// Returns a copy with [`Self::code_mode`] updated.
    #[must_use]
    pub const fn with_code_mode(mut self, code_mode: bool) -> Self {
        self.code_mode = code_mode;
        self
    }

    /// Returns whether this combination leaves every searchable tool callable.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        !(self.search && !self.direct && !self.code_mode)
    }
}

impl Default for Exposure {
    fn default() -> Self {
        Self::CODE_MODE_ONLY
    }
}

/// First-class router metadata produced by `#[tool_fn]` / `tool!()`, keeping
/// [`Exposure`] and search-only keywords separate from MCP wire [`Tool::_meta`](Tool::meta).
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use rmcp::model::{JsonObject, Tool};
/// use rmcp_router::{Exposure, ToolSpec};
///
/// let tool = Tool::new("create_pr", "Create a pull request", Arc::new(JsonObject::new()));
/// let spec = ToolSpec::new(tool)
///     .with_exposure(Exposure::CODE_MODE_ONLY)
///     .with_search_keywords(["merge request", "pr", "  "]);
///
/// assert_eq!(spec.exposure, Some(Exposure::CODE_MODE_ONLY));
/// assert_eq!(spec.search_keywords, vec!["merge request", "pr"]);
/// ```
#[derive(Debug, Clone)]
pub struct ToolSpec {
    /// Pure MCP tool declaration (with clean `_meta`).
    pub tool: Tool,
    /// Optional per-tool exposure override; `None` inherits from parent router group.
    pub exposure: Option<Exposure>,
    /// Optional search-only keywords and aliases indexed by Code Mode without polluting
    /// MCP wire `Tool::description` or `Tool::_meta`.
    pub search_keywords: Vec<String>,
}

impl ToolSpec {
    /// Creates a new [`ToolSpec`] with no explicit exposure override or search keywords.
    pub fn new(tool: Tool) -> Self {
        Self { tool, exposure: None, search_keywords: Vec::new() }
    }

    /// Attaches an explicit [`Exposure`] override to this tool.
    #[must_use]
    pub fn with_exposure(mut self, exposure: Exposure) -> Self {
        self.exposure = Some(exposure);
        self
    }

    /// Attaches search-only keywords/aliases indexed by Code Mode without appearing in
    /// MCP wire `Tool::description` or `Tool::_meta`.
    #[must_use]
    pub fn with_search_keywords<I, S>(mut self, keywords: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.search_keywords = keywords
            .into_iter()
            .map(Into::into)
            .map(|kw| kw.trim().to_string())
            .filter(|kw| !kw.is_empty())
            .collect();
        self
    }
}

/// Normalized route bundle produced by [`IntoRouterRoute`] (and `tools![]`).
pub struct RouterRoute<S> {
    /// Underlying `rmcp` tool route.
    pub route: ToolRoute<S>,
    /// Optional per-tool exposure override; `None` inherits from parent router group.
    pub exposure: Option<Exposure>,
    /// Search-only keywords and aliases indexed by Code Mode.
    pub search_keywords: Vec<String>,
}

impl<S> Clone for RouterRoute<S> {
    fn clone(&self) -> Self {
        Self {
            route: self.route.clone(),
            exposure: self.exposure,
            search_keywords: self.search_keywords.clone(),
        }
    }
}

/// Marker adapter for standard `rmcp::IntoToolRoute` values.
pub struct RmcpRouteAdapter<A>(PhantomData<fn(A)>);

/// Marker adapter for `(ToolSpec, Handler)` pairs emitted by `tool!()`.
pub struct ToolSpecAdapter<A>(PhantomData<fn(A)>);

/// Marker adapter for pre-normalized [`RouterRoute`] values emitted by `tools![]`.
pub struct NormalizedRouteAdapter;

/// Trait implemented by anything that can be registered on [`crate::McpRouter::tool`]
/// or [`crate::McpRouter::route`].
///
/// Accepts `tool!(my_fn)` (carrying first-class [`Exposure`] and `search_keywords`),
/// [`RouterRoute`] values from `tools![]`, and standard `rmcp` [`IntoToolRoute`] values
/// (such as `(Tool, handler)` or `ToolRoute<S>`).
pub trait IntoRouterRoute<S, M> {
    /// Converts `self` into a normalized [`RouterRoute`].
    fn into_router_route(self) -> RouterRoute<S>;
}

impl<S, A, R> IntoRouterRoute<S, RmcpRouteAdapter<A>> for R
where
    R: IntoToolRoute<S, A>,
{
    fn into_router_route(self) -> RouterRoute<S> {
        RouterRoute { route: self.into_tool_route(), exposure: None, search_keywords: Vec::new() }
    }
}

impl<S, C, A> IntoRouterRoute<S, ToolSpecAdapter<A>> for (ToolSpec, C)
where
    S: MaybeSend + 'static,
    C: CallToolHandler<S, A> + MaybeSend + Clone + 'static,
{
    fn into_router_route(self) -> RouterRoute<S> {
        let (spec, handler) = self;
        RouterRoute {
            route: ToolRoute::new(spec.tool, handler),
            exposure: spec.exposure,
            search_keywords: spec.search_keywords,
        }
    }
}

impl<S> IntoRouterRoute<S, NormalizedRouteAdapter> for RouterRoute<S> {
    fn into_router_route(self) -> RouterRoute<S> {
        self
    }
}
