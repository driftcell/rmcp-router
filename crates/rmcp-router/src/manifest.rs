use std::fmt;

use rmcp::model::{Tool, ToolAnnotations};

use crate::{Exposure, Separator};

/// Read-only snapshot of an [`crate::McpRouter`]'s hierarchical groups and flattened routes.
#[derive(Debug, Clone)]
pub struct RouterManifest {
    /// Separator configured for formatting `path` fields.
    pub separator: Separator,
    /// Described, annotated, or exposure-configured groups in deterministic lexicographical order.
    pub groups: Vec<GroupInfo>,
    /// Registered tool routes in deterministic lexicographical order.
    pub routes: Vec<RouteInfo>,
}

/// Metadata for a single namespace group in a [`RouterManifest`].
#[derive(Debug, Clone)]
pub struct GroupInfo {
    /// Group path formatted with [`RouterManifest::separator`] (e.g. `"github.pr"`).
    pub path: String,
    /// Raw path segments (e.g. `["github", "pr"]`).
    pub segments: Vec<String>,
    /// Optional description attached via [`crate::McpRouter::description`].
    pub description: Option<String>,
    /// Default [`ToolAnnotations`] configured on this group, if any.
    pub default_annotations: Option<ToolAnnotations>,
    /// Default [`Exposure`] configured on this group, if any.
    pub default_exposure: Option<Exposure>,
    /// Number of registered tools under this group subtree.
    pub tool_count: usize,
}

/// Metadata for a single flattened tool route in a [`RouterManifest`].
#[derive(Debug, Clone)]
pub struct RouteInfo {
    /// Full tool name formatted with [`RouterManifest::separator`] (e.g. `"github.pr.create"`).
    pub path: String,
    /// Raw path segments (e.g. `["github", "pr", "create"]`).
    pub segments: Vec<String>,
    /// Complete MCP [`Tool`] definition (with `name` set to `path`, inherited annotations applied, and clean `_meta`).
    pub tool: Tool,
    /// Resolved per-route [`Exposure`] (leaf override > child group > parent group), or `None` to use global default.
    pub exposure: Option<Exposure>,
}

impl RouteInfo {
    /// Returns this route's explicit/inherited exposure, falling back to `default`.
    #[must_use]
    pub const fn resolved_exposure(&self, default: Exposure) -> Exposure {
        match self.exposure {
            Some(exp) => exp,
            None => default,
        }
    }
}

impl fmt::Display for RouterManifest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "McpRouter ({} groups, {} tools):", self.groups.len(), self.routes.len())?;
        if !self.groups.is_empty() {
            writeln!(f, "  Groups:")?;
            for g in &self.groups {
                match &g.description {
                    Some(desc) => writeln!(f, "    - {} ({}): {}", g.path, g.tool_count, desc)?,
                    None => writeln!(f, "    - {} ({})", g.path, g.tool_count)?,
                }
            }
        }
        if !self.routes.is_empty() {
            writeln!(f, "  Tools:")?;
            for r in &self.routes {
                match &r.tool.description {
                    Some(desc) => {
                        let first_line = desc.lines().next().unwrap_or("");
                        writeln!(f, "    - {}: {}", r.path, first_line)?;
                    }
                    None => writeln!(f, "    - {}", r.path)?,
                }
            }
        }
        Ok(())
    }
}
