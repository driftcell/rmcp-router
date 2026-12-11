use std::ops::{Deref, DerefMut};

use rmcp::{
    ErrorData,
    handler::server::{common::FromContextPart, tool::ToolCallContext},
};

/// Extracts the router-scoped state `S` in standalone `#[tool_fn]` handlers.
///
/// `State<S>` is resolved from [`ToolCallContext::service`] and does not appear
/// in the tool's JSON input schema.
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
