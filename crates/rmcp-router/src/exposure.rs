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
/// Always available in core `rmcp-router` with zero runtime overhead when the
/// `codemode` feature is disabled. When `codemode` is enabled, this policy is
/// consumed directly from the router manifest without polluting `Tool._meta`.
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
/// [`Exposure`] separate from MCP wire [`Tool::_meta`](Tool::meta).
#[derive(Debug, Clone)]
pub struct ToolSpec {
    /// Pure MCP tool declaration (with clean `_meta`).
    pub tool: Tool,
    /// Optional per-tool exposure override; `None` inherits from parent router group.
    pub exposure: Option<Exposure>,
}

impl ToolSpec {
    /// Creates a new [`ToolSpec`] with no explicit exposure override.
    pub fn new(tool: Tool) -> Self {
        Self { tool, exposure: None }
    }

    /// Attaches an explicit [`Exposure`] override to this tool.
    #[must_use]
    pub fn with_exposure(mut self, exposure: Exposure) -> Self {
        self.exposure = Some(exposure);
        self
    }
}

/// Marker adapter for standard `rmcp::IntoToolRoute` values.
pub struct RmcpRouteAdapter<A>(PhantomData<fn(A)>);

/// Marker adapter for `(ToolSpec, Handler)` pairs emitted by `tool!()`.
pub struct ToolSpecAdapter<A>(PhantomData<fn(A)>);

/// Trait implemented by anything that can be registered on [`crate::McpRouter::route`].
///
/// Accepts both `tool!(my_fn)` (carrying first-class [`Exposure`]) and standard
/// `rmcp` [`IntoToolRoute`] values (such as `(Tool, handler)` or `ToolRoute<S>`).
pub trait IntoRouterRoute<S, M> {
    /// Converts `self` into an `rmcp` [`ToolRoute`] and an optional [`Exposure`] policy.
    fn into_router_route(self) -> (ToolRoute<S>, Option<Exposure>);
}

impl<S, A, R> IntoRouterRoute<S, RmcpRouteAdapter<A>> for R
where
    R: IntoToolRoute<S, A>,
{
    fn into_router_route(self) -> (ToolRoute<S>, Option<Exposure>) {
        (self.into_tool_route(), None)
    }
}

impl<S, C, A> IntoRouterRoute<S, ToolSpecAdapter<A>> for (ToolSpec, C)
where
    S: MaybeSend + 'static,
    C: CallToolHandler<S, A> + MaybeSend + Clone + 'static,
{
    fn into_router_route(self) -> (ToolRoute<S>, Option<Exposure>) {
        let (spec, handler) = self;
        (ToolRoute::new(spec.tool, handler), spec.exposure)
    }
}

/// Marker adapter for pre-normalized `(ToolRoute<S>, Option<Exposure>)` pairs emitted by `tools![]`.
pub struct NormalizedRouteAdapter;

impl<S> IntoRouterRoute<S, NormalizedRouteAdapter> for (ToolRoute<S>, Option<Exposure>) {
    fn into_router_route(self) -> (ToolRoute<S>, Option<Exposure>) {
        self
    }
}
