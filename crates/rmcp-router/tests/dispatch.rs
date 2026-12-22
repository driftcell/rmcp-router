#[expect(dead_code)]
mod common;

use common::*;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::schemars;
use rmcp_router::{McpRouter, RouterError, Separator, tool, tool_fn};
use serde::Deserialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[tokio::test]
async fn borrowed_state_zero_clone_async_and_sync_tool_fn() {
    run_compat(async {
        use rmcp::{ServiceExt, model::CallToolRequestParams, schemars::JsonSchema};

        // Intentionally does NOT implement `Clone` to prove zero-clone borrowed state `&S`.
        struct NonCloneState {
            prefix: String,
            hits: AtomicUsize,
        }

        #[derive(Deserialize, JsonSchema)]
        struct EchoInput {
            msg: String,
        }

        /// Async tool borrowing `&NonCloneState` directly.
        #[tool_fn(title = "Async Borrowed Echo")]
        async fn async_echo(
            state: &NonCloneState,
            Parameters(input): Parameters<EchoInput>,
        ) -> String {
            let n = state.hits.fetch_add(1, Ordering::SeqCst) + 1;
            format!("{}:{}#{n}", state.prefix, input.msg)
        }

        /// Sync tool borrowing `&NonCloneState` directly.
        #[tool_fn]
        fn sync_count(state: &NonCloneState) -> String {
            format!("count={}", state.hits.load(Ordering::SeqCst))
        }

        // Original functions remain directly callable in unit tests without any macro wrapper.
        let direct_state = NonCloneState { prefix: "unit".into(), hits: AtomicUsize::new(0) };
        assert_eq!(
            async_echo(&direct_state, Parameters(EchoInput { msg: "hi".into() })).await,
            "unit:hi#1"
        );
        assert_eq!(sync_count(&direct_state), "count=1");

        let router = McpRouter::new()
            .route("echo", tool!(async_echo))
            .route("count", tool!(sync_count))
            .with_state(NonCloneState { prefix: "live".into(), hits: AtomicUsize::new(0) });

        let server = McpRouter::new().nest("svc", router).into_server();

        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = spawn_server_task(async move {
            let running = server.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let mut req = CallToolRequestParams::new("svc.echo");
        req.arguments = serde_json::json!({ "msg": "hello" }).as_object().cloned();
        let res = client.call_tool(req).await.expect("svc.echo");
        assert!(format!("{res:?}").contains("live:hello#1"));

        let count_res =
            client.call_tool(CallToolRequestParams::new("svc.count")).await.expect("svc.count");
        assert!(format!("{count_res:?}").contains("count=1"));

        let _ = client.cancel().await;
        server_task.abort();
    })
    .await;
}
#[tokio::test]
async fn typed_middleware_from_fn_with_state_and_borrowed() {
    run_compat(async {
        use std::sync::Mutex;

        use rmcp::{
            ServiceExt,
            handler::server::tool::ToolCallContext,
            model::{CallToolRequestParams, CallToolResponse},
        };
        use rmcp_router::{Next, middleware};

        struct BorrowedCfg {
            tag: String,
        }

        #[tool_fn]
        async fn read_tag(cfg: &BorrowedCfg) -> String {
            cfg.tag.clone()
        }

        let trace = Arc::new(Mutex::new(Vec::<String>::new()));

        async fn named_audit<S>(
            log: Arc<Mutex<Vec<String>>>,
            ctx: ToolCallContext<'_, S>,
            next: Next<S>,
        ) -> Result<CallToolResponse, rmcp::ErrorData> {
            let name = ctx.name.to_string();
            log.lock().unwrap().push(format!("named:before:{name}"));
            let res = next.run(ctx).await;
            log.lock().unwrap().push(format!("named:after:{name}"));
            res
        }

        async fn borrowed_tag_audit(
            log: Arc<Mutex<Vec<String>>>,
            ctx: ToolCallContext<'_, BorrowedCfg>,
            next: Next<BorrowedCfg>,
        ) -> Result<CallToolResponse, rmcp::ErrorData> {
            log.lock().unwrap().push(format!("borrowed:{}", ctx.service.tag));
            next.run(ctx).await
        }

        async fn passthrough_borrowed(
            ctx: ToolCallContext<'_, BorrowedCfg>,
            next: Next<BorrowedCfg>,
        ) -> Result<CallToolResponse, rmcp::ErrorData> {
            assert_eq!(ctx.service.tag, "alpha");
            next.run(ctx).await
        }

        async fn outer_audit<S>(
            log: Arc<Mutex<Vec<String>>>,
            ctx: ToolCallContext<'_, S>,
            next: Next<S>,
        ) -> Result<CallToolResponse, rmcp::ErrorData> {
            log.lock().unwrap().push(format!("outer:{}", ctx.name));
            next.run(ctx).await
        }

        let inner = McpRouter::new()
            .route("tag", tool!(read_tag))
            .layer(middleware::from_fn(passthrough_borrowed))
            .layer(middleware::from_fn_with_state(Arc::clone(&trace), borrowed_tag_audit))
            .with_state(BorrowedCfg { tag: "alpha".into() });

        let server = McpRouter::new()
            .nest("mw", inner)
            .layer(middleware::from_fn_with_state(Arc::clone(&trace), named_audit))
            .layer(middleware::from_fn_with_state(Arc::clone(&trace), outer_audit))
            .into_server();

        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = spawn_server_task(async move {
            let running = server.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res = client.call_tool(CallToolRequestParams::new("mw.tag")).await.expect("mw.tag");
        assert!(format!("{res:?}").contains("alpha"));

        let events = trace.lock().unwrap().clone();
        assert_eq!(
            events,
            vec!["outer:mw.tag", "named:before:mw.tag", "borrowed:alpha", "named:after:mw.tag",]
        );

        let _ = client.cancel().await;
        server_task.abort();
    })
    .await;
}
#[tokio::test]
async fn fallback_hook_handles_unregistered_tools_and_integrates_with_layer() {
    run_compat(async {
        use rmcp::{
            ServiceExt,
            handler::server::tool::ToolName,
            model::{CallToolRequestParams, CallToolResult, ContentBlock},
        };
        use rmcp_router::middleware;

        async fn structured_not_found(ToolName(name): ToolName) -> CallToolResult {
            CallToolResult::error(vec![ContentBlock::text(
                serde_json::json!({
                    "code": "TOOL_NOT_AVAILABLE",
                    "tool": name,
                })
                .to_string(),
            )])
        }

        async fn count_audit<S>(
            counter: Arc<AtomicUsize>,
            ctx: rmcp::handler::server::tool::ToolCallContext<'_, S>,
            next: rmcp_router::Next<S>,
        ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
            counter.fetch_add(1, Ordering::SeqCst);
            next.run(ctx).await
        }

        let audited = Arc::new(AtomicUsize::new(0));

        let server = McpRouter::new()
            .route("health.ping", tool!(ping))
            .fallback(structured_not_found)
            .layer(middleware::from_fn_with_state(Arc::clone(&audited), count_audit))
            .into_server();

        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = spawn_server_task(async move {
            let running = server.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res = client
            .call_tool(CallToolRequestParams::new("does.not.exist"))
            .await
            .expect("fallback should return structured tool error instead of protocol error");
        assert_eq!(res.is_error, Some(true));
        let text = format!("{res:?}");
        assert!(text.contains("TOOL_NOT_AVAILABLE"));
        assert!(text.contains("does.not.exist"));
        assert_eq!(audited.load(Ordering::SeqCst), 1);

        let _ = client.cancel().await;
        server_task.abort();
    })
    .await;
}
#[tokio::test]
async fn nested_fallback_longest_prefix_and_conflict_handling() {
    run_compat(async {
        use rmcp::{
            ServiceExt,
            handler::server::tool::ToolName,
            model::{CallToolRequestParams, CallToolResult, ContentBlock},
        };
        use rmcp_router::{ConflictPolicy, middleware};

        #[derive(Clone)]
        struct ChildState {
            label: &'static str,
        }

        async fn root_fb(ToolName(name): ToolName) -> CallToolResult {
            CallToolResult::success(vec![ContentBlock::text(format!("root:{name}"))])
        }

        async fn child_fb(
            rmcp_router::State(state): rmcp_router::State<ChildState>,
            ToolName(name): ToolName,
        ) -> CallToolResult {
            CallToolResult::success(vec![ContentBlock::text(format!(
                "child({}):{name}",
                state.label
            ))])
        }

        async fn deep_fb(ToolName(name): ToolName) -> CallToolResult {
            CallToolResult::success(vec![ContentBlock::text(format!("deep:{name}"))])
        }

        async fn count_hits<S>(
            hits: Arc<AtomicUsize>,
            ctx: rmcp::handler::server::tool::ToolCallContext<'_, S>,
            next: rmcp_router::Next<S>,
        ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
            hits.fetch_add(1, Ordering::SeqCst);
            next.run(ctx).await
        }

        // Duplicate fallback on nest under ConflictPolicy::Fail returns DuplicateFallback.
        let dup_a = McpRouter::<()>::new().fallback(deep_fb);
        let dup_b = McpRouter::<()>::new().fallback(deep_fb);
        let dup_err = McpRouter::<()>::new()
            .nest("dup", dup_a)
            .try_nest("dup", dup_b)
            .err()
            .expect("duplicate nested fallback should fail");
        assert!(
            matches!(dup_err, RouterError::DuplicateFallback { ref prefix } if prefix == "dup")
        );

        // Merging root fallbacks keeps the receiving handler under either conflict policy.
        let merged =
            McpRouter::<()>::new().fallback(root_fb).try_merge(McpRouter::new().fallback(deep_fb));
        let overwritten = McpRouter::<()>::new()
            .conflict_policy(ConflictPolicy::Overwrite)
            .fallback(root_fb)
            .try_merge(McpRouter::new().fallback(deep_fb));
        assert!(overwritten.is_ok());

        let child_hits = Arc::new(AtomicUsize::new(0));
        let parent_hits = Arc::new(AtomicUsize::new(0));
        let deep = McpRouter::<()>::new().fallback(deep_fb);
        let child = McpRouter::<ChildState>::new()
            .fallback(child_fb)
            .layer(middleware::from_fn_with_state(Arc::clone(&child_hits), count_hits))
            .with_state(ChildState { label: "v1" })
            .nest("v2", deep);

        let server = merged
            .expect("root fallback merge should succeed")
            .route("health.ping", tool!(ping))
            .nest("child", child)
            .layer(middleware::from_fn_with_state(Arc::clone(&parent_hits), count_hits))
            .into_server();

        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = spawn_server_task(async move {
            let running = server.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        // 1. Deepest namespace prefix wins (`child.v2.*` -> `deep_fb`, NOT `child_fb`).
        let r_deep = client
            .call_tool(CallToolRequestParams::new("child.v2.missing"))
            .await
            .expect("deep fallback");
        assert!(format!("{r_deep:?}").contains("deep:child.v2.missing"));
        assert_eq!(parent_hits.load(Ordering::SeqCst), 1);

        // 2. Parent namespace fallback matches `child.*` and triggers child's scoped middleware.
        let r_child = client
            .call_tool(CallToolRequestParams::new("child.unknown"))
            .await
            .expect("child fallback");
        assert!(format!("{r_child:?}").contains("child(v1):child.unknown"));
        assert_eq!(child_hits.load(Ordering::SeqCst), 1);
        assert_eq!(parent_hits.load(Ordering::SeqCst), 2);

        // 3. Delimiter boundary safety: `child_other.foo` must NOT match `child` namespace!
        let r_boundary = client
            .call_tool(CallToolRequestParams::new("child_other.foo"))
            .await
            .expect("root fallback for sibling prefix");
        assert!(format!("{r_boundary:?}").contains("root:child_other.foo"));
        assert_eq!(child_hits.load(Ordering::SeqCst), 1);
        assert_eq!(parent_hits.load(Ordering::SeqCst), 3);

        // 4. Unrelated tool falls through to root fallback.
        let r_root = client
            .call_tool(CallToolRequestParams::new("other.missing"))
            .await
            .expect("root fallback");
        assert!(format!("{r_root:?}").contains("root:other.missing"));
        assert_eq!(parent_hits.load(Ordering::SeqCst), 4);

        let _ = client.cancel().await;
        server_task.abort();
    })
    .await;
}
#[tokio::test]
async fn fallback_argument_errors_match_route_tool_errors() {
    run_compat(async {
        use rmcp::{
            ErrorData as McpError, ServiceExt,
            model::{CallToolRequestParams, ErrorCode},
            service::ServiceError,
        };

        #[derive(Deserialize, schemars::JsonSchema)]
        struct CountInput {
            x: u32,
        }

        #[tool_fn]
        async fn typed_count(Parameters(input): Parameters<CountInput>) -> String {
            format!("count={}", input.x)
        }

        async fn typed_fallback(
            Parameters(input): Parameters<CountInput>,
        ) -> Result<String, McpError> {
            match input.x {
                1 => Err(McpError::internal_error("fallback internal failure", None)),
                2 => Err(McpError::invalid_params("custom invalid params", None)),
                _ => Ok(format!("count={}", input.x)),
            }
        }

        fn request(name: &'static str, arg: serde_json::Value) -> CallToolRequestParams {
            let mut req = CallToolRequestParams::new(name);
            req.arguments = serde_json::json!({ "x": arg }).as_object().cloned();
            req
        }

        let server = McpRouter::new()
            .route("typed.count", tool!(typed_count))
            .fallback(typed_fallback)
            .into_server();

        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = spawn_server_task(async move {
            let running = server.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let route_err = client
            .call_tool(request("typed.count", serde_json::json!("not_a_number")))
            .await
            .expect("route argument error should be a tool result");
        assert_eq!(route_err.is_error, Some(true));

        let fallback_err = client
            .call_tool(request("unregistered.count", serde_json::json!("not_a_number")))
            .await
            .expect("fallback argument error should be a tool result like normal routes");
        assert_eq!(fallback_err.is_error, Some(true));
        let route_text = route_err.content[0].as_text().expect("text content").text.as_str();
        let fallback_text = fallback_err.content[0].as_text().expect("text content").text.as_str();
        assert_eq!(fallback_text, route_text);

        let internal = client
            .call_tool(request("unregistered.count", serde_json::json!(1)))
            .await
            .expect_err("non-deserialization internal error must remain protocol Err");
        assert!(matches!(
            internal,
            ServiceError::McpError(ref err) if err.code == ErrorCode::INTERNAL_ERROR
        ));

        let custom_invalid = client
            .call_tool(request("unregistered.count", serde_json::json!(2)))
            .await
            .expect_err("custom INVALID_PARAMS without deserialization prefix must remain Err");
        assert!(matches!(
            custom_invalid,
            ServiceError::McpError(ref err) if err.code == ErrorCode::INVALID_PARAMS
                && err.message == "custom invalid params"
        ));

        let _ = client.cancel().await;
        server_task.abort();
    })
    .await;
}

#[test]
fn scoped_fallback_rejects_ambiguous_flattened_namespaces() {
    for separator in [Separator::Underscore, Separator::Dash, Separator::Custom("__")] {
        let sep = separator.as_str();
        let sibling = format!("foo{sep}bar");
        let err = McpRouter::new()
            .separator(separator)
            .nest("foo", McpRouter::new().fallback(ok_handler))
            .nest(&sibling, McpRouter::new().route("ping", tool!(ping)))
            .try_into_server()
            .err()
            .expect("fallback matching a sibling namespace must be rejected");
        assert!(
            matches!(
                &err,
                RouterError::AmbiguousFallback { prefix, conflicting_path, .. }
                    if prefix == "foo" && conflicting_path == &sibling
            ),
            "unexpected error for {separator:?}: {err}"
        );

        let nested = format!("bar{sep}baz");
        let expected_prefix = format!("foo{sep}{nested}");
        let expected_conflict = format!("foo{sep}bar");
        let err = McpRouter::new()
            .separator(separator)
            .nest(
                "foo",
                McpRouter::new()
                    .nest(&nested, McpRouter::new().fallback(ok_handler))
                    .nest("bar", McpRouter::new().summary("Sibling").route("ping", tool!(ping))),
            )
            .try_into_server()
            .err()
            .expect("fallback contained in a sibling's flattened namespace must be rejected");
        assert!(
            matches!(
                &err,
                RouterError::AmbiguousFallback { prefix, conflicting_path, .. }
                    if prefix == &expected_prefix && conflicting_path == &expected_conflict
            ),
            "unexpected reverse-overlap error for {separator:?}: {err}"
        );
    }

    let err = McpRouter::new()
        .separator(Separator::Custom("__"))
        .nest("foo", McpRouter::new().fallback(ok_handler))
        .nest("foo_", McpRouter::new().fallback(ok_handler))
        .try_into_server()
        .err()
        .expect("separator-qualified fallback prefixes must not overlap");
    assert!(
        matches!(
            &err,
            RouterError::AmbiguousFallback { prefix, conflicting_path, .. }
                if prefix == "foo" && conflicting_path == "foo_"
        ),
        "unexpected qualified-prefix error: {err}"
    );

    let valid = McpRouter::new()
        .separator(Separator::Underscore)
        .nest(
            "foo",
            McpRouter::new()
                .summary("Foo")
                .fallback(ok_handler)
                .route("bar_ping", tool!(ping))
                .nest("nested", McpRouter::new().fallback(ok_handler)),
        )
        .nest("other_bar", McpRouter::new().route("ping", tool!(ping)))
        .try_into_server();
    assert!(valid.is_ok(), "unrelated and same-namespace routes must remain valid");
}
