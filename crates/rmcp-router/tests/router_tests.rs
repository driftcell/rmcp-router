use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use rmcp::{
    ErrorData as McpError, ServerHandler,
    handler::server::{
        router::tool::ToolRoute,
        tool::ToolCallContext,
        wrapper::{Json, Parameters},
    },
    model::{Implementation, ToolAnnotations},
    schemars, tool_router as rmcp_tool_router,
};
use rmcp_router::{
    ConflictPolicy, Exposure, McpRouter, RouterError, Separator, State, tool, tool_fn,
};
use serde::{Deserialize, Serialize};

#[derive(Clone)]
struct GitHubState {
    org: String,
    calls: Arc<AtomicUsize>,
}

#[derive(Clone)]
struct K8sState {
    cluster: String,
}

#[derive(Clone)]
struct AppState {
    github: GitHubState,
    k8s: K8sState,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct CreatePrInput {
    title: String,
}

#[derive(Debug, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
struct PrOutput {
    org: String,
    title: String,
}

/// Create a new pull request in the configured org.
#[tool_fn(annotations(destructive_hint = false))]
async fn create_pr(
    State(gh): State<GitHubState>,
    Parameters(input): Parameters<CreatePrInput>,
) -> Result<Json<PrOutput>, McpError> {
    gh.calls.fetch_add(1, Ordering::SeqCst);
    Ok(Json(PrOutput { org: gh.org, title: input.title }))
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct ListPodsInput {
    namespace: String,
}

/// List pods in a Kubernetes namespace.
#[tool_fn]
async fn list_pods(
    State(k8s): State<K8sState>,
    Parameters(input): Parameters<ListPodsInput>,
) -> String {
    format!("{}:{}", k8s.cluster, input.namespace)
}

/// Health check without parameters.
#[tool_fn(exposure = "direct")]
async fn ping() -> String {
    "pong".to_string()
}

#[derive(Clone)]
struct LegacyService {
    prefix: String,
}

#[rmcp_tool_router]
impl LegacyService {
    #[rmcp::tool(name = "echo", description = "Legacy echo tool")]
    async fn echo(&self) -> String {
        format!("legacy:{}", self.prefix)
    }

    #[rmcp::tool(name = "secret", description = "Disabled legacy tool")]
    async fn secret(&self) -> String {
        "hidden".to_string()
    }
}

#[tokio::test]
async fn tool_fn_macro_keeps_fn_callable_and_builds_clean_schema() {
    let gh = GitHubState { org: "driftcell".to_string(), calls: Arc::new(AtomicUsize::new(0)) };

    let direct = create_pr(
        State(gh.clone()),
        Parameters(CreatePrInput { title: "feat: router".to_string() }),
    )
    .await
    .expect("direct call should succeed");
    assert_eq!(direct.0.org, "driftcell");
    assert_eq!(gh.calls.load(Ordering::SeqCst), 1);

    let (spec, _) = tool!(create_pr);
    assert_eq!(
        spec.tool.description.as_deref(),
        Some("Create a new pull request in the configured org.")
    );
    assert!(spec.exposure.is_none());
    assert!(spec.tool.meta.is_none());

    let props = spec
        .tool
        .input_schema
        .get("properties")
        .and_then(|v| v.as_object())
        .expect("properties should exist");
    assert!(props.contains_key("title"));
    assert_eq!(props.len(), 1);
    assert!(spec.tool.output_schema.is_some());

    let (ping_spec, _) = tool!(ping);
    assert_eq!(ping_spec.exposure, Some(Exposure::DIRECT));
    // Exposure never pollutes MCP wire Tool._meta
    assert!(ping_spec.tool.meta.is_none());
}

#[test]
fn exposure_inheritance_follows_leaf_over_child_over_parent_without_meta_pollution() {
    let pr_router = McpRouter::new()
        .description("PR operations")
        .exposure(Exposure::CODE_MODE_ONLY)
        .route("create", tool!(create_pr))
        .route("ping", tool!(ping)); // leaf explicitly set Exposure::DIRECT

    let gh_router = McpRouter::new()
        .description("GitHub tools")
        .exposure(Exposure::ALL)
        .nest("pr", pr_router)
        .route("fallback", tool!(create_pr))
        .with_state(GitHubState {
            org: "driftcell".to_string(),
            calls: Arc::new(AtomicUsize::new(0)),
        });

    let manifest = McpRouter::stateless().nest("github", gh_router).manifest();

    let create = manifest.routes.iter().find(|r| r.path == "github.pr.create").unwrap();
    assert_eq!(create.exposure, Some(Exposure::CODE_MODE_ONLY));
    assert!(create.tool.meta.is_none());

    let ping_route = manifest.routes.iter().find(|r| r.path == "github.pr.ping").unwrap();
    assert_eq!(ping_route.exposure, Some(Exposure::DIRECT));
    assert!(ping_route.tool.meta.is_none());

    let fallback = manifest.routes.iter().find(|r| r.path == "github.fallback").unwrap();
    assert_eq!(fallback.exposure, Some(Exposure::ALL));
}

#[tokio::test]
async fn nested_routers_with_isolated_states_and_legacy_interop() {
    let gh_calls = Arc::new(AtomicUsize::new(0));
    let gh_state = GitHubState { org: "driftcell".to_string(), calls: Arc::clone(&gh_calls) };
    let k8s_state = K8sState { cluster: "prod-hk".to_string() };
    let mut legacy_router = LegacyService::tool_router();
    legacy_router.disable_route("secret");

    let pr_router =
        McpRouter::new().description("Pull request operations").route("create", tool!(create_pr));

    let github_router = McpRouter::new()
        .description("GitHub repository and PR tools")
        .nest("pr", pr_router)
        .with_state(gh_state);

    let k8s_router = McpRouter::new()
        .description("Kubernetes diagnostics")
        .annotations(ToolAnnotations::new().read_only(true))
        .route("pods.list", tool!(list_pods))
        .with_state(k8s_state);

    let legacy_mounted = McpRouter::new()
        .nest_tool_router("legacy", legacy_router)
        .with_state(LegacyService { prefix: "v1".to_string() });

    let server = McpRouter::new()
        .server_info(Implementation::new("test-server", "0.1.0"))
        .instructions("Primary system instructions.")
        .nest("github", github_router)
        .nest("k8s", k8s_router)
        .merge(legacy_mounted)
        .route("health.ping", tool!(ping))
        .into_server();

    let info = server.get_info();
    let instructions = info.instructions.expect("instructions should be set");
    assert!(instructions.contains("Primary system instructions."));
    assert!(instructions.contains("- `github`: GitHub repository and PR tools"));
    assert!(instructions.contains("- `k8s`: Kubernetes diagnostics"));
    assert!(!instructions.contains("`github.pr`"));

    let compiled = server.tool_router();
    let names: Vec<_> = compiled.list_all().into_iter().map(|t| t.name.to_string()).collect();
    assert_eq!(names, vec!["github.pr.create", "health.ping", "k8s.pods.list", "legacy.echo"]);
    assert!(compiled.get("legacy.secret").is_none());

    let k8s_tool = compiled.get("k8s.pods.list").unwrap();
    assert_eq!(k8s_tool.annotations.as_ref().and_then(|a| a.read_only_hint), Some(true));
    assert_eq!(gh_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn map_state_borrows_from_shared_app_state() {
    let app = AppState {
        github: GitHubState { org: "acme".to_string(), calls: Arc::new(AtomicUsize::new(0)) },
        k8s: K8sState { cluster: "staging".to_string() },
    };

    let gh = McpRouter::new().route("create", tool!(create_pr)).map_state(|s: &AppState| &s.github);
    let k8s = McpRouter::new().route("list", tool!(list_pods)).map_state(|s: &AppState| &s.k8s);

    let server = McpRouter::new().nest("gh", gh).nest("k8s", k8s).into_server_with_state(app);
    let names: Vec<_> =
        server.tool_router().list_all().into_iter().map(|t| t.name.to_string()).collect();
    assert_eq!(names, vec!["gh.create", "k8s.list"]);
}

#[test]
fn separator_switches_export_names_and_group_descriptions() {
    let router = McpRouter::stateless()
        .nest("github.pr", McpRouter::new().description("PR tools").route("create", tool!(ping)))
        .separator(Separator::Underscore);

    let groups = router.group_descriptions();
    assert_eq!(groups.get("github_pr").map(String::as_str), Some("PR tools"));

    let compiled = router.into_tool_router();
    assert!(compiled.get("github_pr_create").is_some());
}

#[test]
fn annotation_inheritance_never_overwrites_explicit_leaf_fields() {
    let parent_ann = ToolAnnotations::new().read_only(true).destructive(true).idempotent(true);

    let router = McpRouter::new()
        .annotations(parent_ann)
        .route("create_pr", tool!(create_pr))
        .into_tool_router();

    let tool = router.get("create_pr").unwrap();
    let ann = tool.annotations.as_ref().unwrap();
    assert_eq!(ann.destructive_hint, Some(false));
    assert_eq!(ann.read_only_hint, Some(true));
    assert_eq!(ann.idempotent_hint, Some(true));
}

#[test]
fn layer_wraps_subtree_routes() {
    let wrapped_count = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&wrapped_count);

    let sub = McpRouter::new().route("ping", tool!(ping)).layer(move |route: ToolRoute<()>| {
        let counter = Arc::clone(&counter);
        let inner = route.call;
        ToolRoute::new_dyn(route.attr, move |ctx: ToolCallContext<'_, ()>| {
            counter.fetch_add(1, Ordering::SeqCst);
            (inner)(ctx)
        })
    });

    let router = McpRouter::stateless().nest("sys", sub).into_tool_router();
    assert!(router.get("sys.ping").is_some());
    assert_eq!(wrapped_count.load(Ordering::SeqCst), 0);
}

#[test]
fn validates_empty_invalid_duplicate_and_overlong_routes() {
    let err = McpRouter::stateless().try_route("", tool!(ping)).err().unwrap();
    assert!(matches!(err, RouterError::EmptySegment { .. }));

    let err = McpRouter::stateless().try_route("a..b", tool!(ping)).err().unwrap();
    assert!(matches!(err, RouterError::EmptySegment { .. }));

    let err = McpRouter::stateless().try_route("a/b", tool!(ping)).err().unwrap();
    assert!(matches!(err, RouterError::InvalidSegment { .. }));

    let err = McpRouter::stateless()
        .route("a.b", tool!(ping))
        .try_route("a.b", tool!(ping))
        .err()
        .unwrap();
    assert!(matches!(err, RouterError::DuplicateRoute { ref path } if path == "a.b"));

    let ok = McpRouter::stateless()
        .conflict_policy(ConflictPolicy::Overwrite)
        .route("a.b", tool!(ping))
        .try_route("a.b", tool!(ping));
    assert!(ok.is_ok());

    let long_seg = "a".repeat(129);
    let err =
        McpRouter::stateless().route(long_seg, tool!(ping)).try_into_tool_router().err().unwrap();
    assert!(matches!(err, RouterError::ToolNameTooLong { len: 129, .. }));
}

#[test]
fn l0_instructions_caps_at_12_and_respects_disable_flag() {
    let mut router = McpRouter::stateless();
    for i in 0..15 {
        router = router.nest(
            format!("grp_{i:02}"),
            McpRouter::new().description(format!("Group {i}")).route("ping", tool!(ping)),
        );
    }

    let server = router.clone().into_server();
    let instr = server.get_info().instructions.unwrap();
    assert!(instr.contains("grp_00"));
    assert!(instr.contains("grp_11"));
    assert!(!instr.contains("grp_12"));
    assert!(instr.contains("...and 3 more groups"));

    let no_instr = router.inject_instructions(false).into_server();
    assert!(no_instr.get_info().instructions.is_none());
}

#[test]
fn manifest_captures_groups_tool_counts_and_formats_display() {
    let pr = McpRouter::new().description("PR tools").route("create", tool!(create_pr));
    let github =
        McpRouter::new().description("GitHub root").nest("pr", pr).route("ping", tool!(ping));

    let server = McpRouter::stateless()
        .nest(
            "github",
            github.with_state(GitHubState {
                org: "driftcell".to_string(),
                calls: Arc::new(AtomicUsize::new(0)),
            }),
        )
        .into_server();

    let manifest = server.manifest();
    assert_eq!(manifest.groups.len(), 2);
    assert_eq!(manifest.routes.len(), 2);

    let gh_group = manifest.groups.iter().find(|g| g.path == "github").unwrap();
    assert_eq!(gh_group.segments, vec!["github"]);
    assert_eq!(gh_group.tool_count, 2);

    let pr_group = manifest.groups.iter().find(|g| g.path == "github.pr").unwrap();
    assert_eq!(pr_group.segments, vec!["github", "pr"]);
    assert_eq!(pr_group.tool_count, 1);

    let rendered = manifest.to_string();
    assert!(rendered.contains("McpRouter (2 groups, 2 tools):"));
    assert!(rendered.contains("github.pr (1): PR tools"));
    assert!(rendered.contains("github.pr.create"));
}

#[tokio::test]
async fn end_to_end_duplex_call_tool_dispatches_state_and_layer() {
    use rmcp::{ServiceExt, model::CallToolRequestParams};

    let calls = Arc::new(AtomicUsize::new(0));
    let layer_hits = Arc::new(AtomicUsize::new(0));
    let layer_hits_clone = Arc::clone(&layer_hits);

    let gh_router = McpRouter::new()
        .route("pr.create", tool!(create_pr))
        .layer(move |route: ToolRoute<GitHubState>| {
            let hits = Arc::clone(&layer_hits_clone);
            let inner = route.call;
            ToolRoute::new_dyn(route.attr, move |ctx: ToolCallContext<'_, GitHubState>| {
                hits.fetch_add(1, Ordering::SeqCst);
                (inner)(ctx)
            })
        })
        .with_state(GitHubState { org: "driftcell".to_string(), calls: Arc::clone(&calls) });

    let server = McpRouter::stateless().nest("github", gh_router).into_server();

    let (server_io, client_io) = tokio::io::duplex(4096);
    let server_task = tokio::spawn(async move {
        let running = server.serve(server_io).await.expect("server serve");
        let _ = running.waiting().await;
    });

    let client = ().serve(client_io).await.expect("client serve");
    let listed = client.list_all_tools().await.expect("list_all_tools");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].name, "github.pr.create");

    let mut req = CallToolRequestParams::new("github.pr.create");
    req.arguments = serde_json::json!({ "title": "feat: end-to-end" }).as_object().cloned();
    let res = client.call_tool(req).await.expect("call_tool");
    assert_ne!(res.is_error, Some(true));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(layer_hits.load(Ordering::SeqCst), 1);

    let _ = client.cancel().await;
    server_task.abort();
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn builtin_codemode_end_to_end_browse_search_and_execute() {
    use rmcp::{ServiceExt, model::CallToolRequestParams};

    // Reject non-dot separator
    let bad = McpRouter::stateless()
        .separator(Separator::Underscore)
        .route("sys.ping", tool!(ping))
        .try_into_codemode();
    assert!(matches!(
        bad.err(),
        Some(RouterError::IncompatibleSeparatorForCodeMode { found: "_" })
    ));

    let calls = Arc::new(AtomicUsize::new(0));
    let pr_router = McpRouter::new()
        .description("Pull request creation and management")
        .exposure(Exposure::CODE_MODE_ONLY)
        .route("create", tool!(create_pr));

    let github_router = McpRouter::new()
        .description("GitHub domain tools")
        .nest("pr", pr_router)
        .with_state(GitHubState { org: "driftcell".to_string(), calls: Arc::clone(&calls) });

    let server = McpRouter::stateless()
        .nest("github", github_router)
        .route("health.ping", tool!(ping)) // Exposure::DIRECT
        .into_codemode();

    let (server_io, client_io) = tokio::io::duplex(8192);
    let server_task = tokio::spawn(async move {
        let running = server.serve(server_io).await.expect("codemode serve");
        let _ = running.waiting().await;
    });

    let client = ().serve(client_io).await.expect("client serve");

    // 1. tools/list exposes search_tools, execute_code, and direct health.ping (not github.pr.create)
    let listed: Vec<String> = client
        .list_all_tools()
        .await
        .expect("list_all_tools")
        .into_iter()
        .map(|t| t.name.to_string())
        .collect();
    assert!(listed.contains(&"search_tools".to_string()));
    assert!(listed.contains(&"execute_code".to_string()));
    assert!(listed.contains(&"health.ping".to_string()));
    assert!(!listed.contains(&"github.pr.create".to_string()));

    // 2. BM25F search finds github.pr.create
    let mut search_req = CallToolRequestParams::new("search_tools");
    search_req.arguments = serde_json::json!({ "query": "pull request" }).as_object().cloned();
    let search_res = client.call_tool(search_req).await.expect("search_tools");
    let search_text = format!("{search_res:?}");
    assert!(search_text.contains("github.pr.create"));

    // 3. execute_code runs JS in rquickjs and dispatches into GitHubState
    let mut exec_req = CallToolRequestParams::new("execute_code");
    exec_req.arguments = serde_json::json!({
        "code": "return await tools.github.pr.create({ title: 'from quickjs' });"
    })
    .as_object()
    .cloned();
    let exec_res = client.call_tool(exec_req).await.expect("execute_code");
    assert_ne!(exec_res.is_error, Some(true));
    let exec_text = format!("{exec_res:?}");
    assert!(exec_text.contains("from quickjs"));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let _ = client.cancel().await;
    server_task.abort();
}

#[cfg(feature = "codemode")]
#[test]
fn codemode_validates_synchronously_at_build_time() {
    use rmcp_router::codemode::ValidationError;

    let err = McpRouter::stateless()
        .route("sys.ping", tool!(ping))
        .try_into_codemode_with(|b| b.namespace("123-invalid"))
        .err()
        .expect("invalid JS root namespace should fail at build time");

    match err {
        RouterError::CodeModeValidation { errors } => {
            assert!(errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidRootNamespace { namespace } if namespace == "123-invalid"
            )));
        }
        other => panic!("expected CodeModeValidation, got {other:?}"),
    }

    #[tool_fn(exposure = "code_mode_only")]
    async fn internal_check() -> String {
        "ok".to_string()
    }

    let code_mode = McpRouter::stateless()
        .route("sys.ping", tool!(ping))
        .route("sys.check", tool!(internal_check))
        .into_codemode();

    let report = code_mode.validate().expect("valid catalog");
    assert_eq!(report.total_tools, 2);
    assert_eq!(report.direct_tools, 1);
    assert_eq!(report.code_mode_tools, 1);

    let dts = code_mode.render_dts();
    assert!(dts.contains("declare namespace tools"));
    assert!(dts.contains("check"));
}

#[tokio::test]
async fn borrowed_state_zero_clone_async_and_sync_tool_fn() {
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
    async fn async_echo(state: &NonCloneState, Parameters(input): Parameters<EchoInput>) -> String {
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

    let server = McpRouter::stateless().nest("svc", router).into_server();

    let (server_io, client_io) = tokio::io::duplex(4096);
    let server_task = tokio::spawn(async move {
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
}

#[tokio::test]
async fn typed_middleware_from_fn_with_state_and_borrowed() {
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

    async fn named_audit(
        log: Arc<Mutex<Vec<String>>>,
        ctx: ToolCallContext<'static, ()>,
        next: Next<()>,
    ) -> Result<CallToolResponse, rmcp::ErrorData> {
        let name = ctx.name.to_string();
        log.lock().unwrap().push(format!("named:before:{name}"));
        let res = next.run(ctx).await;
        log.lock().unwrap().push(format!("named:after:{name}"));
        res
    }

    let trace_borrowed = Arc::clone(&trace);
    let inner = McpRouter::new()
        .route("tag", tool!(read_tag))
        .layer(middleware::from_fn_borrowed(move |ctx: ToolCallContext<'_, BorrowedCfg>, next| {
            let log = Arc::clone(&trace_borrowed);
            Box::pin(async move {
                log.lock().unwrap().push(format!("borrowed:{}", ctx.service.tag));
                next.run(ctx).await
            })
        }))
        .with_state(BorrowedCfg { tag: "alpha".into() });

    let trace_outer = Arc::clone(&trace);
    let server = McpRouter::stateless()
        .nest("mw", inner)
        .layer(middleware::from_fn_with_state(Arc::clone(&trace), named_audit))
        .layer(middleware::from_fn(move |ctx, next| {
            let log = Arc::clone(&trace_outer);
            async move {
                log.lock().unwrap().push(format!("outer:{}", ctx.name));
                next.run(ctx).await
            }
        }))
        .into_server();

    let (server_io, client_io) = tokio::io::duplex(4096);
    let server_task = tokio::spawn(async move {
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
}

#[tokio::test]
async fn fallback_hook_handles_unregistered_tools_and_integrates_with_layer() {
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

    let audited = Arc::new(AtomicUsize::new(0));
    let audited_clone = Arc::clone(&audited);

    let server = McpRouter::stateless()
        .route("health.ping", tool!(ping))
        .fallback(structured_not_found)
        .layer(middleware::from_fn(move |ctx, next| {
            let counter = Arc::clone(&audited_clone);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                next.run(ctx).await
            }
        }))
        .into_server();

    let (server_io, client_io) = tokio::io::duplex(4096);
    let server_task = tokio::spawn(async move {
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
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_coordinates_instructions_two_tier_descriptions_and_fallback() {
    use rmcp::{
        ServiceExt,
        handler::server::tool::ToolName,
        model::{CallToolRequestParams, CallToolResult, ContentBlock},
    };

    #[tool_fn(exposure = "code_mode_only")]
    async fn doc_get() -> String {
        "get".into()
    }

    #[tool_fn(exposure = "code_mode_only")]
    async fn doc_search() -> String {
        "search".into()
    }

    #[tool_fn(exposure = "code_mode_only")]
    async fn bill_list() -> String {
        "list".into()
    }

    async fn tool_not_available(ToolName(name): ToolName) -> CallToolResult {
        CallToolResult::error(vec![ContentBlock::text(format!("TOOL_NOT_AVAILABLE:{name}"))])
    }

    // Group 1: explicit `summary` + detailed `description`
    let docs_group = McpRouter::new()
        .summary("Document search and retrieval")
        .description(
            "Full routing rules for docs.\n\nPrerequisites: call doc_search before doc_get.",
        )
        .route("get", tool!(doc_get))
        .route("search", tool!(doc_search));

    // Group 2: only multi-sentence `description` (summary auto-derived from first sentence)
    let billing_group = McpRouter::new()
        .description(
            "Billing queries and invoices. Never mutate closed periods.\n\nExtra boundaries.",
        )
        .route("list", tool!(bill_list));

    let router = McpRouter::stateless()
        .instructions("HDI base instructions")
        .nest("docs", docs_group)
        .nest("billing", billing_group)
        .fallback(tool_not_available);

    // 1. Default `into_codemode()` must NOT duplicate group summaries
    let cm = router.clone().try_into_codemode_with(|b| b.browse_inline_limit(0)).expect("codemode");
    let info = cm.get_info();
    let instr = info.instructions.expect("instructions");
    assert!(instr.contains("HDI base instructions"));
    assert!(!instr.contains("Available tool groups:"), "router-side list must be suppressed");
    assert_eq!(instr.matches("Document search and retrieval").count(), 1);
    assert!(!instr.contains("Prerequisites: call doc_search"), "full description stays out of L0");
    assert_eq!(instr.matches("Billing queries and invoices.").count(), 1);
    assert!(!instr.contains("Never mutate closed periods"), "only first sentence derived for L0");

    // 2. Respects `router.inject_instructions(false)`
    let cm_no_inject = router.clone().inject_instructions(false).into_codemode();
    let instr_no_inject = cm_no_inject.get_info().instructions.expect("instructions");
    assert!(instr_no_inject.contains("HDI base instructions"));
    assert!(!instr_no_inject.contains("Document search and retrieval"));

    // 3. End-to-end browse: root shows summaries only; entering `docs` shows full description;
    //    unknown tool triggers fallback.
    let (server_io, client_io) = tokio::io::duplex(8192);
    let server_task = tokio::spawn(async move {
        let running = cm.serve(server_io).await.expect("serve");
        let _ = running.waiting().await;
    });
    let client = ().serve(client_io).await.expect("client");

    // Root browse
    let root_res =
        client.call_tool(CallToolRequestParams::new("search_tools")).await.expect("root browse");
    let root_text = format!("{root_res:?}");
    assert!(root_text.contains("Document search and retrieval"));
    assert!(!root_text.contains("Prerequisites: call doc_search"));
    assert!(root_text.contains("Billing queries and invoices."));
    assert!(!root_text.contains("Never mutate closed periods"));

    // Drill into `docs` -> full description rendered
    let mut docs_req = CallToolRequestParams::new("search_tools");
    docs_req.arguments = serde_json::json!({ "group": "docs" }).as_object().cloned();
    let docs_res = client.call_tool(docs_req).await.expect("docs browse");
    let docs_text = format!("{docs_res:?}");
    assert!(docs_text.contains("Full routing rules for docs."));
    assert!(docs_text.contains("Prerequisites: call doc_search before doc_get."));

    // Unknown tool in CodeMode delegates to inner fallback
    let missing_res = client
        .call_tool(CallToolRequestParams::new("unknown.tool"))
        .await
        .expect("codemode fallback");
    assert_eq!(missing_res.is_error, Some(true));
    assert!(format!("{missing_res:?}").contains("TOOL_NOT_AVAILABLE:unknown.tool"));

    let _ = client.cancel().await;
    server_task.abort();

    // 4. Small-group inline browse also surfaces full group description
    let cm_inline = router.into_codemode();
    let (server_io2, client_io2) = tokio::io::duplex(8192);
    let server_task2 = tokio::spawn(async move {
        let running = cm_inline.serve(server_io2).await.expect("serve inline");
        let _ = running.waiting().await;
    });
    let client2 = ().serve(client_io2).await.expect("client inline");

    let mut inline_req = CallToolRequestParams::new("search_tools");
    inline_req.arguments = serde_json::json!({ "group": "docs" }).as_object().cloned();
    let inline_res = client2.call_tool(inline_req).await.expect("docs inline browse");
    let inline_text = format!("{inline_res:?}");
    assert!(inline_text.contains("Prerequisites: call doc_search before doc_get."));
    assert!(inline_text.contains("declare namespace tools"));

    let _ = client2.cancel().await;
    server_task2.abort();
}

#[tokio::test]
async fn cohesive_tool_and_batch_tools_macro_registration() {
    use rmcp::{ServiceExt, model::CallToolRequestParams};
    use rmcp_router::tools;

    struct DemandState {
        tenant: String,
    }

    #[tool_fn]
    async fn list_demands(state: &DemandState) -> String {
        format!("list:{}", state.tenant)
    }

    #[tool_fn(name = "get")]
    async fn get_demand(state: &DemandState) -> String {
        format!("get:{}", state.tenant)
    }

    #[tool_fn(exposure = "direct")]
    async fn health() -> String {
        "ok".into()
    }

    let demands = McpRouter::new()
        .summary("Demand workflows")
        .tools(tools![list_demands, get_demand, health])
        .tools(tools![]) // empty batch compiles cleanly without type annotations
        .with_state(DemandState { tenant: "acme".into() });

    let server = McpRouter::stateless().tool(tool!(ping)).nest("demands", demands).into_server();

    let names: Vec<String> = server.manifest().routes.iter().map(|r| r.path.clone()).collect();
    assert_eq!(names, vec!["demands.get", "demands.health", "demands.list_demands", "ping"]);

    let (server_io, client_io) = tokio::io::duplex(4096);
    let server_task = tokio::spawn(async move {
        let running = server.serve(server_io).await.expect("serve");
        let _ = running.waiting().await;
    });
    let client = ().serve(client_io).await.expect("client");

    let list_res = client
        .call_tool(CallToolRequestParams::new("demands.list_demands"))
        .await
        .expect("demands.list_demands");
    assert!(format!("{list_res:?}").contains("list:acme"));

    let get_res =
        client.call_tool(CallToolRequestParams::new("demands.get")).await.expect("demands.get");
    assert!(format!("{get_res:?}").contains("get:acme"));

    let ping_res = client.call_tool(CallToolRequestParams::new("ping")).await.expect("ping");
    assert!(format!("{ping_res:?}").contains("pong"));

    let _ = client.cancel().await;
    server_task.abort();
}

#[test]
fn tool_fn_output_shorthand_generates_output_schema() {
    use rmcp::model::CallToolResult;

    #[derive(serde::Serialize, schemars::JsonSchema)]
    struct UniversityMatch {
        university_id: String,
        official_name: String,
    }

    #[tool_fn(
        title = "University lookup",
        output = UniversityMatch
    )]
    async fn lookup_university() -> CallToolResult {
        CallToolResult::success(vec![])
    }

    #[tool_fn(title = "University lookup (string type)", output = "UniversityMatch")]
    async fn lookup_university_str() -> CallToolResult {
        CallToolResult::success(vec![])
    }

    let server = McpRouter::stateless()
        .tools(rmcp_router::tools![lookup_university, lookup_university_str])
        .into_server();

    for name in ["lookup_university", "lookup_university_str"] {
        let route =
            server.manifest().routes.iter().find(|r| r.path == name).expect("route present");
        let schema = route.tool.output_schema.as_ref().expect("output_schema populated");
        let json = serde_json::to_string(schema).expect("serialize schema");
        assert!(json.contains("university_id"), "schema missing university_id: {json}");
        assert!(json.contains("official_name"), "schema missing official_name: {json}");
    }
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn search_keywords_boost_bm25f_without_polluting_wire_metadata() {
    use rmcp::{ServiceExt, model::CallToolRequestParams};

    /// Search institutional records in the catalog.
    #[tool_fn(
        title = "高校 ID 搜索",
        search_keywords = ["高校编号", "校名查询", "university entity"]
    )]
    async fn university_search() -> String {
        "u1".into()
    }

    /// Search institutional records and general catalog entities with broad university metadata.
    #[tool_fn(title = "General catalog search")]
    async fn generic_catalog_search() -> String {
        "g1".into()
    }

    let router = McpRouter::stateless()
        .tools(rmcp_router::tools![university_search, generic_catalog_search]);

    // 1. Manifest carries search_keywords, while MCP wire Tool description & _meta remain clean.
    let manifest = router.manifest();
    let uni = manifest
        .routes
        .iter()
        .find(|r| r.path == "university_search")
        .expect("university_search route");
    assert_eq!(
        uni.search_keywords,
        vec!["高校编号".to_string(), "校名查询".to_string(), "university entity".to_string()]
    );
    let wire_desc = uni.tool.description.as_deref().unwrap_or("");
    assert!(!wire_desc.contains("高校编号"));
    assert!(!wire_desc.contains("university entity"));
    assert!(uni.tool.meta.is_none(), "search_keywords must not pollute Tool._meta");

    // 2. BM25F ranks university_search #1 for English keyword alias.
    let cm = router.into_codemode();
    let (server_io, client_io) = tokio::io::duplex(8192);
    let server_task = tokio::spawn(async move {
        let running = cm.serve(server_io).await.expect("serve codemode");
        let _ = running.waiting().await;
    });
    let client = ().serve(client_io).await.expect("client");

    let mut req = CallToolRequestParams::new("search_tools");
    req.arguments =
        serde_json::json!({ "query": "university entity", "limit": 2 }).as_object().cloned();
    let res = client.call_tool(req).await.expect("search university entity");
    let text = format!("{res:?}");
    let uni_pos = text.find("university_search").expect("university_search in results");
    if let Some(gen_pos) = text.find("generic_catalog_search") {
        assert!(
            uni_pos < gen_pos,
            "expected university_search before generic_catalog_search: {text}"
        );
    }

    // 3. Under codemode-zh, Chinese search_keywords are also auto-registered as domain words.
    #[cfg(feature = "codemode-zh")]
    {
        let mut zh_req = CallToolRequestParams::new("search_tools");
        zh_req.arguments =
            serde_json::json!({ "query": "高校编号", "limit": 2 }).as_object().cloned();
        let zh_res = client.call_tool(zh_req).await.expect("search 高校编号");
        let zh_text = format!("{zh_res:?}");
        let zh_uni_pos =
            zh_text.find("university_search").expect("university_search in zh results");
        if let Some(zh_gen_pos) = zh_text.find("generic_catalog_search") {
            assert!(
                zh_uni_pos < zh_gen_pos,
                "expected university_search before generic_catalog_search for zh query: {zh_text}"
            );
        }
    }

    let _ = client.cancel().await;
    server_task.abort();
}
