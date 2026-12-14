//! Axum-style typed middleware helpers ([`from_fn`], [`from_fn_with_state`], and [`Next`])
//! for [`crate::McpRouter::layer`].
//!
//! Both [`from_fn`] and [`from_fn_with_state`] work uniformly on stateful [`crate::McpRouter<S>`]
//! and stateless [`crate::McpRouter<()>`] without requiring manual `Box::pin`, `ToolRoute::new_dyn`,
//! or `Arc::clone` boilerplate. Write a plain named `async fn` borrowing `ToolCallContext<'_, S>`
//! and pass it directly to [`from_fn`] or [`from_fn_with_state`].
//!
//! # Layer ordering
//!
//! Each [`crate::McpRouter::layer`] call wraps all previously registered routes and layers, so
//! `.layer(inner).layer(outer)` runs `outer` first on request entry and last on response exit.

use std::{future::Future, pin::Pin, sync::Arc};

use rmcp::{
    ErrorData as McpError,
    handler::server::{
        router::tool::ToolRoute,
        tool::{DynCallToolHandler, ToolCallContext},
    },
    model::CallToolResponse,
    service::{MaybeSend, MaybeSendFuture},
};

/// Boxed future type matching `rmcp`'s handler signature (`Send` by default, `!Send` under the
/// `local` feature).
#[cfg(not(feature = "local"))]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Boxed future type matching `rmcp`'s handler signature (`!Send` under the `local` feature).
#[cfg(feature = "local")]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Continuation handle passed into [`from_fn`] and [`from_fn_with_state`] middleware representing
/// the remaining middleware stack and target tool handler.
pub struct Next<S = ()> {
    inner: Arc<DynCallToolHandler<S>>,
}

impl<S> Clone for Next<S> {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

impl<S> Next<S> {
    /// Invokes the next middleware or tool handler in the chain.
    pub fn run<'s>(
        self,
        ctx: ToolCallContext<'s, S>,
    ) -> BoxFuture<'s, Result<CallToolResponse, McpError>> {
        (self.inner)(ctx)
    }
}

/// Async middleware function receiving a borrowed [`ToolCallContext<'s, S>`] and [`Next<S>`].
///
/// Implemented automatically for any named `async fn` with signature:
/// `async fn(ToolCallContext<'_, S>, Next<S>) -> Result<CallToolResponse, McpError>`.
pub trait MiddlewareFn<'s, S: 's>: MaybeSend + Clone + 'static {
    /// Future returned by this middleware invocation.
    type Future: Future<Output = Result<CallToolResponse, McpError>> + MaybeSendFuture + 's;

    /// Invokes the middleware with the borrowed call context and continuation.
    fn call(&self, ctx: ToolCallContext<'s, S>, next: Next<S>) -> Self::Future;
}

impl<'s, S: 's, F, Fut> MiddlewareFn<'s, S> for F
where
    F: Fn(ToolCallContext<'s, S>, Next<S>) -> Fut + MaybeSend + Clone + 'static,
    Fut: Future<Output = Result<CallToolResponse, McpError>> + MaybeSendFuture + 's,
{
    type Future = Fut;

    fn call(&self, ctx: ToolCallContext<'s, S>, next: Next<S>) -> Self::Future {
        (self)(ctx, next)
    }
}

/// Async middleware function receiving an extra cloned middleware state `T`, a borrowed
/// [`ToolCallContext<'s, S>`], and [`Next<S>`].
///
/// Implemented automatically for any named `async fn` with signature:
/// `async fn(T, ToolCallContext<'_, S>, Next<S>) -> Result<CallToolResponse, McpError>`.
pub trait MiddlewareFnWithState<'s, T, S: 's>: MaybeSend + Clone + 'static {
    /// Future returned by this middleware invocation.
    type Future: Future<Output = Result<CallToolResponse, McpError>> + MaybeSendFuture + 's;

    /// Invokes the middleware with middleware state, borrowed call context, and continuation.
    fn call(&self, state: T, ctx: ToolCallContext<'s, S>, next: Next<S>) -> Self::Future;
}

impl<'s, T, S: 's, F, Fut> MiddlewareFnWithState<'s, T, S> for F
where
    F: Fn(T, ToolCallContext<'s, S>, Next<S>) -> Fut + MaybeSend + Clone + 'static,
    Fut: Future<Output = Result<CallToolResponse, McpError>> + MaybeSendFuture + 's,
{
    type Future = Fut;

    fn call(&self, state: T, ctx: ToolCallContext<'s, S>, next: Next<S>) -> Self::Future {
        (self)(state, ctx, next)
    }
}

/// Builds a [`crate::McpRouter::layer`] wrapper from an `async fn` middleware for any router
/// state `S` (both stateful `McpRouter<S>` with zero-clone `ctx.service: &S` and stateless
/// `McpRouter<()>`).
///
/// ```rust
/// use rmcp::{
///     ErrorData as McpError,
///     handler::server::tool::ToolCallContext,
///     model::CallToolResponse,
/// };
/// use rmcp_router::{McpRouter, Next, middleware};
///
/// async fn audit<S>(
///     ctx: ToolCallContext<'_, S>,
///     next: Next<S>,
/// ) -> Result<CallToolResponse, McpError> {
///     let _tool_name = ctx.name.clone();
///     next.run(ctx).await
/// }
///
/// let router = McpRouter::<()>::new().layer(middleware::from_fn(audit));
/// # let _ = router;
/// ```
pub fn from_fn<S, F>(f: F) -> impl FnMut(ToolRoute<S>) -> ToolRoute<S>
where
    S: MaybeSend + 'static,
    F: for<'s> MiddlewareFn<'s, S>,
{
    move |route: ToolRoute<S>| {
        let inner = route.call;
        let f = f.clone();
        ToolRoute::new_dyn(route.attr, move |ctx: ToolCallContext<'_, S>| {
            let next = Next { inner: Arc::clone(&inner) };
            Box::pin(f.call(ctx, next))
        })
    }
}

/// Like [`from_fn`], but passes a cloned middleware state handle `T` (such as an
/// `Arc<AuditLogger>`) into every invocation for any router state `S`.
///
/// ```rust
/// use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
/// use rmcp::{
///     ErrorData as McpError,
///     handler::server::tool::ToolCallContext,
///     model::CallToolResponse,
/// };
/// use rmcp_router::{McpRouter, Next, middleware};
///
/// async fn count_calls<S>(
///     hits: Arc<AtomicUsize>,
///     ctx: ToolCallContext<'_, S>,
///     next: Next<S>,
/// ) -> Result<CallToolResponse, McpError> {
///     hits.fetch_add(1, Ordering::Relaxed);
///     next.run(ctx).await
/// }
///
/// let hits = Arc::new(AtomicUsize::new(0));
/// let router = McpRouter::<()>::new()
///     .layer(middleware::from_fn_with_state(hits, count_calls));
/// # let _ = router;
/// ```
pub fn from_fn_with_state<T, S, F>(state: T, f: F) -> impl FnMut(ToolRoute<S>) -> ToolRoute<S>
where
    T: Clone + MaybeSend + 'static,
    S: MaybeSend + 'static,
    F: for<'s> MiddlewareFnWithState<'s, T, S>,
{
    move |route: ToolRoute<S>| {
        let inner = route.call;
        let f = f.clone();
        let state = state.clone();
        ToolRoute::new_dyn(route.attr, move |ctx: ToolCallContext<'_, S>| {
            let next = Next { inner: Arc::clone(&inner) };
            Box::pin(f.call(state.clone(), ctx, next))
        })
    }
}
