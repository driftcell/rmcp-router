use std::ops::{Deref, DerefMut};

use rmcp::{
    ErrorData,
    handler::server::{common::FromContextPart, tool::ToolCallContext},
};

/// Extracts a cloned copy of the router-scoped state `S` in tool handlers.
///
/// `State<S>` is resolved from [`ToolCallContext::service`] via `S::clone` and does not
/// appear in the tool's JSON input schema.
///
/// # Avoiding per-call state clones
///
/// - In `#[tool_fn]` handlers registered via `tool!(my_fn)`, prefer taking a borrowed
///   first parameter `state: &S` instead of `State(state): State<S>`. This borrows
///   directly from `ToolCallContext::service` with zero cloning and does not require
///   `S: Clone`.
/// - When an owned handle is required (for example, in non-macro closures or when spawning
///   detached tasks), store `Arc<MyState>` on the router and extract `State<Arc<MyState>>`
///   so cloning only increments a reference count.
#[derive(Debug, Clone, Copy, Default)]
pub struct State<S>(pub S);

impl<S> Deref for State<S> {
    type Target = S;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<S> DerefMut for State<S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<S> FromContextPart<ToolCallContext<'_, S>> for State<S>
where
    S: Clone,
{
    fn from_context_part(context: &mut ToolCallContext<'_, S>) -> Result<Self, ErrorData> {
        Ok(Self(context.service.clone()))
    }
}
