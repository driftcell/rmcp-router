//! Axum-style typed middleware helpers ([`from_fn`], [`from_fn_with_state`],
//! [`from_fn_borrowed`], and [`Next`]) for [`crate::McpRouter::layer`].
//!
//! These helpers remove the need to manually call `ToolRoute::new_dyn`, clone `Arc`
//! handler handles, or manage `ToolCallContext` plumbing when writing cross-cutting
//! audit, authentication, rate-limiting, or metrics middleware.

use std::{future::Future, pin::Pin, sync::Arc};

use rmcp::{
    ErrorData as McpError,
    handler::server::{
        router::tool::ToolRoute,
        tool::{DynCallToolHandler, ToolCallContext},
    },
    model::{CallToolRequestParams, CallToolResponse},
    service::{MaybeSend, MaybeSendFuture},
};

/// Boxed future type matching `rmcp`'s handler signature (`Send` by default, `!Send` under the
/// `local` feature).
#[cfg(not(feature = "local"))]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Boxed future type matching `rmcp`'s handler signature (`!Send` under the `local` feature).
#[cfg(feature = "local")]
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Continuation handle passed into [`from_fn`], [`from_fn_with_state`], and
/// [`from_fn_borrowed`] middleware representing the remaining middleware stack and
/// target tool handler.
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

/// Builds a [`crate::McpRouter::layer`] wrapper for a stateless [`crate::McpRouter<()>`]
/// from a plain async closure or `async fn`.
///
/// Apply this after `.with_state(...)` (or on a stateless root router) to write concise
/// audit, auth, or metrics middleware without `ToolRoute::new_dyn`, `Arc::clone`, or `Box::pin`:
///
/// ```rust
/// use rmcp_router::{McpRouter, middleware};
///
/// let router = McpRouter::<()>::new().layer(middleware::from_fn(|ctx, next| async move {
///     let _tool_name = ctx.name.clone();
///     next.run(ctx).await
/// }));
/// # let _ = router;
/// ```
pub fn from_fn<F, Fut>(f: F) -> impl FnMut(ToolRoute<()>) -> ToolRoute<()>
where
    F: Fn(ToolCallContext<'static, ()>, Next<()>) -> Fut + MaybeSend + Clone + 'static,
    Fut: Future<Output = Result<CallToolResponse, McpError>> + MaybeSendFuture + 'static,
{
    move |route: ToolRoute<()>| {
        let inner = route.call;
        let f = f.clone();
        ToolRoute::new_dyn(route.attr, move |ctx: ToolCallContext<'_, ()>| {
            static UNIT: () = ();
            let next = Next { inner: Arc::clone(&inner) };
            let mut params = CallToolRequestParams::new(ctx.name);
            params.arguments = ctx.arguments;
            params.input_responses = ctx.input_responses;
            params.request_state = ctx.request_state;
            let owned_ctx = ToolCallContext::new(&UNIT, params, ctx.request_context);
            Box::pin(f(owned_ctx, next))
        })
    }
}

/// Like [`from_fn`], but passes a cloned middleware state handle `T` (such as an
/// `Arc<AuditLogger>`) into every invocation, making named `async fn` middleware ergonomic.
pub fn from_fn_with_state<T, F, Fut>(state: T, f: F) -> impl FnMut(ToolRoute<()>) -> ToolRoute<()>
where
    T: Clone + MaybeSend + 'static,
    F: Fn(T, ToolCallContext<'static, ()>, Next<()>) -> Fut + MaybeSend + Clone + 'static,
    Fut: Future<Output = Result<CallToolResponse, McpError>> + MaybeSendFuture + 'static,
{
    move |route: ToolRoute<()>| {
        let inner = route.call;
        let f = f.clone();
        let state = state.clone();
        ToolRoute::new_dyn(route.attr, move |ctx: ToolCallContext<'_, ()>| {
            static UNIT: () = ();
            let next = Next { inner: Arc::clone(&inner) };
            let mut params = CallToolRequestParams::new(ctx.name);
            params.arguments = ctx.arguments;
            params.input_responses = ctx.input_responses;
            params.request_state = ctx.request_state;
            let owned_ctx = ToolCallContext::new(&UNIT, params, ctx.request_context);
            Box::pin(f(state.clone(), owned_ctx, next))
        })
    }
}

/// Builds a [`crate::McpRouter::layer`] wrapper for a stateful [`crate::McpRouter<S>`]
/// before `.with_state(...)`, providing zero-clone access to `ctx.service: &S` alongside
/// a typed [`Next<S>`] continuation.
///
/// Because `ctx` borrows `&S` for the lifetime of the call, the closure returns a
/// [`BoxFuture`] (typically via `Box::pin(async move { ... })`), while still
/// eliminating `ToolRoute::new_dyn` and manual `Arc::clone` boilerplate.
pub fn from_fn_borrowed<S, F>(f: F) -> impl FnMut(ToolRoute<S>) -> ToolRoute<S>
where
    S: MaybeSend + 'static,
    F: for<'s> Fn(
            ToolCallContext<'s, S>,
            Next<S>,
        ) -> BoxFuture<'s, Result<CallToolResponse, McpError>>
        + MaybeSend
        + Clone
        + 'static,
{
    move |route: ToolRoute<S>| {
        let inner = route.call;
        let f = f.clone();
        ToolRoute::new_dyn(route.attr, move |ctx: ToolCallContext<'_, S>| {
            let next = Next { inner: Arc::clone(&inner) };
            f(ctx, next)
        })
    }
}
