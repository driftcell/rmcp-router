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

#[cfg(not(feature = "local"))]
async fn run_compat<F: std::future::Future<Output = ()>>(fut: F) {
    fut.await;
}

#[cfg(feature = "local")]
async fn run_compat<F: std::future::Future<Output = ()>>(fut: F) {
    tokio::task::LocalSet::new().run_until(fut).await;
}

#[cfg(not(feature = "local"))]
fn spawn_server_task<F>(fut: F) -> tokio::task::JoinHandle<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    tokio::spawn(fut)
}

#[cfg(not(feature = "local"))]
#[cfg(feature = "codemode")]
fn spawn_task<F, T>(fut: F) -> tokio::task::JoinHandle<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    tokio::spawn(fut)
}

#[cfg(feature = "local")]
#[cfg(feature = "codemode")]
fn spawn_task<F, T>(fut: F) -> tokio::task::JoinHandle<T>
where
    F: std::future::Future<Output = T> + 'static,
    T: 'static,
{
    tokio::task::spawn_local(fut)
}

#[cfg(feature = "local")]
fn spawn_server_task<F>(fut: F) -> tokio::task::JoinHandle<()>
where
    F: std::future::Future<Output = ()> + 'static,
{
    tokio::task::spawn_local(fut)
}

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

    let manifest = McpRouter::<()>::new().nest("github", gh_router).manifest();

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
    let router = McpRouter::<()>::new()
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

    let router = McpRouter::<()>::new().nest("sys", sub).into_tool_router();
    assert!(router.get("sys.ping").is_some());
    assert_eq!(wrapped_count.load(Ordering::SeqCst), 0);
}

#[test]
fn validates_empty_invalid_duplicate_and_overlong_routes() {
    let err = McpRouter::<()>::new().try_route("", tool!(ping)).err().unwrap();
    assert!(matches!(err, RouterError::EmptySegment { .. }));

    let err = McpRouter::<()>::new().try_route("a..b", tool!(ping)).err().unwrap();
    assert!(matches!(err, RouterError::EmptySegment { .. }));

    let err = McpRouter::<()>::new().try_route("a/b", tool!(ping)).err().unwrap();
    assert!(matches!(err, RouterError::InvalidSegment { .. }));

    let err = McpRouter::<()>::new()
        .route("a.b", tool!(ping))
        .try_route("a.b", tool!(ping))
        .err()
        .unwrap();
    assert!(matches!(err, RouterError::DuplicateRoute { ref path } if path == "a.b"));

    let ok = McpRouter::<()>::new()
        .conflict_policy(ConflictPolicy::Overwrite)
        .route("a.b", tool!(ping))
        .try_route("a.b", tool!(ping));
    assert!(ok.is_ok());

    let long_seg = "a".repeat(129);
    let err =
        McpRouter::<()>::new().route(long_seg, tool!(ping)).try_into_tool_router().err().unwrap();
    assert!(matches!(err, RouterError::ToolNameTooLong { len: 129, .. }));
}

#[test]
fn l0_instructions_caps_at_12_and_respects_disable_flag() {
    let mut router = McpRouter::<()>::new();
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

    let server = McpRouter::new()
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
    run_compat(async {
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

        let server = McpRouter::new().nest("github", gh_router).into_server();

        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = spawn_server_task(async move {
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
    })
    .await;
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn builtin_codemode_end_to_end_browse_search_and_execute() {
    run_compat(async {
        use rmcp::{ServiceExt, model::CallToolRequestParams};

        // Non-dot separator works consistently via both `McpRouter::try_into_codemode` and `McpServer::try_into_codemode`
        let non_dot = McpRouter::new()
            .separator(Separator::Underscore)
            .route("sys.ping", tool!(ping))
            .try_into_codemode()
            .expect("non-dot separator should work in CodeMode");
        assert_eq!(non_dot.catalog().entries["sys_ping"].js_path, "tools.sys.ping");

        let calls = Arc::new(AtomicUsize::new(0));
        let pr_router = McpRouter::new()
            .description("Pull request creation and management")
            .exposure(Exposure::CODE_MODE_ONLY)
            .route("create", tool!(create_pr));

        let github_router = McpRouter::new()
            .description("GitHub domain tools")
            .nest("pr", pr_router)
            .with_state(GitHubState { org: "driftcell".to_string(), calls: Arc::clone(&calls) });

        let server = McpRouter::new()
            .nest("github", github_router)
            .route("health.ping", tool!(ping)) // Exposure::DIRECT
            .into_codemode();

        let (server_io, client_io) = tokio::io::duplex(8192);
        let server_task = spawn_server_task(async move {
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
    })
    .await;
}

#[cfg(feature = "codemode")]
#[test]
fn codemode_validates_synchronously_at_build_time() {
    use rmcp_router::codemode::ValidationError;

    let err = McpRouter::new()
        .route("sys.ping", tool!(ping))
        .into_server()
        .codemode()
        .namespace("123-invalid")
        .try_build()
        .err()
        .expect("invalid JS root namespace should fail at build time");

    match err {
        rmcp_router::codemode::CodeModeError::Validation(errors) => {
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

    let code_mode = McpRouter::new()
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

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_coordinates_instructions_two_tier_descriptions_and_fallback() {
    run_compat(async {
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

        let router = McpRouter::new()
            .instructions("HDI base instructions")
            .nest("docs", docs_group)
            .nest("billing", billing_group)
            .fallback(tool_not_available);

        // 1. Default `into_codemode()` must NOT duplicate group summaries
        let cm = router
            .clone()
            .into_server()
            .codemode()
            .browse_inline_limit(0)
            .try_build()
            .expect("codemode");
        let info = cm.get_info();
        let instr = info.instructions.expect("instructions");
        assert!(instr.contains("HDI base instructions"));
        assert!(!instr.contains("Available tool groups:"), "router-side list must be suppressed");
        assert_eq!(instr.matches("Document search and retrieval").count(), 1);
        assert!(
            !instr.contains("Prerequisites: call doc_search"),
            "full description stays out of L0"
        );
        assert_eq!(instr.matches("Billing queries and invoices.").count(), 1);
        assert!(
            !instr.contains("Never mutate closed periods"),
            "only first sentence derived for L0"
        );

        let meta_tools = MetaToolsConfig::builder().append_server_instructions(false).build();
        let cm_without_usage_note =
            router.clone().into_server().codemode().meta_tools(meta_tools).build();
        let instr_without_usage_note =
            cm_without_usage_note.get_info().instructions.expect("instructions");
        assert!(instr_without_usage_note.contains("HDI base instructions"));
        assert!(instr_without_usage_note.contains("Available tool groups:"));
        assert_eq!(instr_without_usage_note.matches("Document search and retrieval").count(), 1);
        assert!(!instr_without_usage_note.contains("Code Mode is enabled"));

        // 2. Respects `router.inject_instructions(false)`
        let cm_no_inject = router.clone().inject_instructions(false).into_codemode();
        let instr_no_inject = cm_no_inject.get_info().instructions.expect("instructions");
        assert!(instr_no_inject.contains("HDI base instructions"));
        assert!(!instr_no_inject.contains("Document search and retrieval"));

        // 3. End-to-end browse: root shows summaries only; entering `docs` shows full description;
        //    unknown tool triggers fallback.
        let (server_io, client_io) = tokio::io::duplex(8192);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        // Root browse
        let root_res = client
            .call_tool(CallToolRequestParams::new("search_tools"))
            .await
            .expect("root browse");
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
        let server_task2 = spawn_server_task(async move {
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
    })
    .await;
}

#[tokio::test]
async fn cohesive_tool_and_batch_tools_macro_registration() {
    run_compat(async {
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

        let server = McpRouter::new().tool(tool!(ping)).nest("demands", demands).into_server();

        let names: Vec<String> = server.manifest().routes.iter().map(|r| r.path.clone()).collect();
        assert_eq!(names, vec!["demands.get", "demands.health", "demands.list_demands", "ping"]);

        let (server_io, client_io) = tokio::io::duplex(4096);
        let server_task = spawn_server_task(async move {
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
    })
    .await;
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

    let server = McpRouter::new()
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
    run_compat(async {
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

    let router = McpRouter::new()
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
    let server_task = spawn_server_task(async move {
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

    }).await;
}

// ===========================================================================
// Edge-case & Code Mode tests
// ===========================================================================

use rmcp::model::Tool;

#[cfg(feature = "codemode")]
use rmcp::ServiceExt;
#[cfg(feature = "codemode")]
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock};
#[cfg(feature = "codemode")]
use rmcp_router::codemode::{
    Catalog, CodeExecutor, CodeMode, CodeModeConfig, ExecutionConfig, ExecutionErrorKind,
    MetaToolsConfig, QuickJsExecutor, ToolBinding, ToolInvokeError, ToolInvoker, ValidationError,
    runtime::preprocess::preprocess_code,
    schema::{TsGenOptions, find_dangling_refs, generate_dts},
};
#[cfg(feature = "codemode")]
use serde_json::{Map, Value, json};
#[cfg(feature = "codemode")]
use std::time::Duration;
#[cfg(feature = "codemode")]
use tokio_util::sync::CancellationToken;

async fn ok_handler() -> String {
    "ok".to_string()
}

fn bare_tool(name: &str, desc: &str) -> Tool {
    Tool::new(
        name.to_string(),
        desc.to_string(),
        rmcp::handler::server::common::schema_for_empty_input(),
    )
}

fn route_exposure(manifest: &rmcp_router::RouterManifest, path: &str) -> Option<Exposure> {
    manifest.routes.iter().find(|route| route.path == path).and_then(|route| route.exposure)
}

fn read_only_annotations() -> ToolAnnotations {
    ToolAnnotations::new().read_only(true).destructive(false)
}

#[test]
fn annotations_applied_after_route_registration_backfills_existing_routes() {
    let mut leaf_ann = ToolAnnotations::new();
    leaf_ann.idempotent_hint = Some(true);

    let router: McpRouter<()> = McpRouter::new()
        .route("plain", (bare_tool("plain", "Plain tool"), ok_handler))
        .route(
            "annotated",
            (bare_tool("annotated", "Annotated tool").annotate(leaf_ann), ok_handler),
        )
        // Applied AFTER routes are registered (order-independent, matching `.exposure()`).
        .annotations(read_only_annotations());

    let manifest = router.manifest();
    let plain = manifest.routes.iter().find(|r| r.tool.name.as_ref() == "plain").unwrap();
    let annotated = manifest.routes.iter().find(|r| r.tool.name.as_ref() == "annotated").unwrap();

    let plain_ann = plain.tool.annotations.as_ref().expect("plain should inherit annotations");
    assert_eq!(plain_ann.read_only_hint, Some(true));
    assert_eq!(plain_ann.destructive_hint, Some(false));

    let ann = annotated.tool.annotations.as_ref().expect("annotated should merge annotations");
    assert_eq!(ann.read_only_hint, Some(true));
    assert_eq!(ann.idempotent_hint, Some(true), "explicit leaf field must be preserved");
}

#[test]
fn try_nest_preserves_existing_group_defaults_when_merging_prefix() {
    let first: McpRouter<()> = McpRouter::new()
        .annotations(read_only_annotations())
        .exposure(Exposure::ALL)
        .summary("GitHub operations")
        .route("list", (bare_tool("list", "List items"), ok_handler));

    let second: McpRouter<()> =
        McpRouter::new().route("get", (bare_tool("get", "Get item"), ok_handler));

    // Nesting a second sub-router under the same prefix without defaults must not wipe the first's.
    let router = McpRouter::new().nest("github", first).nest("github", second);

    let manifest = router.manifest();
    let list_route =
        manifest.routes.iter().find(|r| r.tool.name.as_ref() == "github.list").unwrap();
    assert_eq!(list_route.tool.annotations.as_ref().and_then(|a| a.read_only_hint), Some(true));
    assert_eq!(list_route.exposure, Some(Exposure::ALL));
    assert!(manifest.groups.iter().any(|g| g.path == "github" && g.summary.is_some()));
    let get_route = manifest.routes.iter().find(|r| r.tool.name.as_ref() == "github.get").unwrap();
    assert_eq!(get_route.exposure, Some(Exposure::ALL));
    assert_eq!(get_route.tool.annotations.as_ref().and_then(|a| a.read_only_hint), Some(true));
}

#[test]
fn merge_preserves_child_precedence_and_declared_group_defaults() {
    let source: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::HIDDEN)
        .annotations(ToolAnnotations::new().read_only(true))
        .nest(
            "db",
            McpRouter::new()
                .exposure(Exposure::DIRECT)
                .annotations(ToolAnnotations::new().read_only(false))
                .route("op", (bare_tool("op", "Database operation"), ok_handler)),
        );
    let merged = McpRouter::new().merge(source).manifest();
    let route = merged.routes.iter().find(|route| route.path == "db.op").expect("db.op");
    assert_eq!(route.exposure, Some(Exposure::DIRECT));
    assert_eq!(route.tool.annotations.as_ref().and_then(|ann| ann.read_only_hint), Some(false));

    let destination = McpRouter::new().nest(
        "db",
        McpRouter::new()
            .exposure(Exposure::DIRECT)
            .annotations(read_only_annotations())
            .route("admin.op", (bare_tool("op", "Database operation"), ok_handler)),
    );
    let incoming: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::HIDDEN)
        .annotations(ToolAnnotations::new().read_only(false))
        .nest("db.admin", McpRouter::new().summary("Administrative operations"));
    let merged = destination.merge(incoming).manifest();
    let route =
        merged.routes.iter().find(|route| route.path == "db.admin.op").expect("db.admin.op");
    assert_eq!(route.exposure, Some(Exposure::DIRECT));
    assert_eq!(route.tool.annotations.as_ref().and_then(|ann| ann.read_only_hint), Some(true));
}

#[test]
fn composition_preserves_existing_and_imported_route_policies() {
    let imported: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::DIRECT)
        .route("imported", (bare_tool("imported", "Imported"), ok_handler));
    let merged = McpRouter::new()
        .route("existing", (bare_tool("existing", "Existing"), ok_handler))
        .merge(imported)
        .manifest();
    assert_eq!(route_exposure(&merged, "existing"), None);
    assert_eq!(route_exposure(&merged, "imported"), Some(Exposure::DIRECT));

    let receiver: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::DIRECT)
        .route("receiver", (bare_tool("receiver", "Receiver"), ok_handler));
    let incoming: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::HIDDEN)
        .route("incoming", (bare_tool("incoming", "Incoming"), ok_handler));
    let merged = receiver.merge(incoming).manifest();
    assert_eq!(route_exposure(&merged, "receiver"), Some(Exposure::DIRECT));
    assert_eq!(route_exposure(&merged, "incoming"), Some(Exposure::HIDDEN));

    let receiver: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::HIDDEN)
        .route("db.existing", (bare_tool("existing", "Existing"), ok_handler));
    let incoming = McpRouter::new().nest(
        "db",
        McpRouter::new()
            .exposure(Exposure::DIRECT)
            .route("imported", (bare_tool("imported", "Imported"), ok_handler)),
    );
    let merged = receiver.merge(incoming).manifest();
    assert_eq!(route_exposure(&merged, "db.existing"), Some(Exposure::HIDDEN));
    assert_eq!(route_exposure(&merged, "db.imported"), Some(Exposure::DIRECT));

    let first: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::HIDDEN)
        .annotations(read_only_annotations())
        .route("list", (bare_tool("list", "List"), ok_handler));
    let second: McpRouter<()> = McpRouter::new()
        .exposure(Exposure::DIRECT)
        .annotations(ToolAnnotations::new().read_only(false))
        .route("get", (bare_tool("get", "Get"), ok_handler));
    let nested = McpRouter::new().nest("svc", first).nest("svc", second).manifest();
    let list = nested.routes.iter().find(|route| route.path == "svc.list").expect("svc.list");
    let get = nested.routes.iter().find(|route| route.path == "svc.get").expect("svc.get");
    assert_eq!(list.exposure, Some(Exposure::HIDDEN));
    assert_eq!(list.tool.annotations.as_ref().and_then(|ann| ann.read_only_hint), Some(true));
    assert_eq!(get.exposure, Some(Exposure::DIRECT));
    assert_eq!(get.tool.annotations.as_ref().and_then(|ann| ann.read_only_hint), Some(false));
}

#[test]
fn composition_pinning_allows_later_outer_defaults() {
    let sub: McpRouter<()> = McpRouter::new()
        .route("op", (bare_tool("op", "Operation"), ok_handler))
        .merge(McpRouter::new());
    let outer = McpRouter::new()
        .exposure(Exposure::DIRECT)
        .annotations(read_only_annotations())
        .nest("svc", sub)
        .manifest();
    let route = outer.routes.iter().find(|route| route.path == "svc.op").expect("svc.op");
    assert_eq!(route.exposure, Some(Exposure::DIRECT));
    assert_eq!(route.tool.annotations.as_ref().and_then(|ann| ann.read_only_hint), Some(true));

    let manifest = McpRouter::<()>::new()
        .route("op", (bare_tool("op", "Operation"), ok_handler))
        .merge(McpRouter::new())
        .exposure(Exposure::HIDDEN)
        .annotations(read_only_annotations())
        .manifest();
    assert_eq!(route_exposure(&manifest, "op"), Some(Exposure::HIDDEN));
    assert_eq!(
        manifest.routes[0].tool.annotations.as_ref().and_then(|ann| ann.read_only_hint),
        Some(true)
    );
}

#[test]
fn merge_does_not_grant_destination_policy_to_unconfigured_imports() {
    let destination = McpRouter::new().nest(
        "db",
        McpRouter::new().exposure(Exposure::DIRECT).annotations(read_only_annotations()),
    );
    let incoming: McpRouter<()> =
        McpRouter::new().route("db.imported", (bare_tool("imported", "Imported"), ok_handler));
    let manifest = destination.merge(incoming).manifest();
    let imported =
        manifest.routes.iter().find(|route| route.path == "db.imported").expect("imported");
    assert_eq!(imported.exposure, None);
    assert!(imported.tool.annotations.is_none());
}

#[test]
fn merge_combines_group_annotation_defaults_per_field() {
    let destination: McpRouter<()> = McpRouter::new()
        .nest("db", McpRouter::new().annotations(ToolAnnotations::new().idempotent(true)));
    let incoming = McpRouter::new().nest(
        "db",
        McpRouter::new()
            .annotations(read_only_annotations())
            .route("imported", (bare_tool("imported", "Imported"), ok_handler)),
    );
    let manifest = destination
        .merge(incoming)
        .route("db.future", (bare_tool("future", "Future"), ok_handler))
        .manifest();
    let group = manifest.groups.iter().find(|group| group.path == "db").expect("db group");
    let defaults = group.default_annotations.as_ref().expect("group annotations");
    assert_eq!(defaults.idempotent_hint, Some(true));
    assert_eq!(defaults.read_only_hint, Some(true));
    let imported =
        manifest.routes.iter().find(|route| route.path == "db.imported").expect("imported");
    assert_eq!(imported.tool.annotations.as_ref().and_then(|ann| ann.read_only_hint), Some(true));
    let future = manifest.routes.iter().find(|route| route.path == "db.future").expect("future");
    let annotations = future.tool.annotations.as_ref().expect("future annotations");
    assert_eq!(annotations.idempotent_hint, Some(true));
    assert_eq!(annotations.read_only_hint, Some(true));
}

#[test]
fn separator_custom_empty_or_whitespace_is_rejected() {
    let empty_err = McpRouter::<()>::new()
        .separator(Separator::Custom(""))
        .route("ping", (bare_tool("ping", "Ping"), ok_handler))
        .try_into_tool_router()
        .unwrap_err();
    assert!(matches!(empty_err, RouterError::InvalidSeparator { separator: "" }));

    let ws_err = McpRouter::<()>::new()
        .separator(Separator::Custom(" "))
        .route("ping", (bare_tool("ping", "Ping"), ok_handler))
        .try_into_tool_router()
        .unwrap_err();
    assert!(matches!(ws_err, RouterError::InvalidSeparator { separator: " " }));
}

#[test]
fn summarize_description_preserves_inline_code_and_versions() {
    let router: McpRouter<()> = McpRouter::new()
        .nest(
            "github",
            McpRouter::new()
                .description(
                    "Manage `github.prs` via API v2.0 (e.g. reviews and merges). Second sentence here.",
                )
                .route("list", (bare_tool("list", "List PRs"), ok_handler)),
        )
        .nest(
            "cn",
            McpRouter::new()
                .description("管理 `github.prs` 和版本 v2.0 仓库。第二句话不应出现在摘要中。")
                .route("list", (bare_tool("list", "List"), ok_handler)),
        )
        .nest(
            "unmatched",
            McpRouter::new()
                .description("Use ` alone. More.")
                .route("list", (bare_tool("list", "List"), ok_handler)),
        );

    let manifest = router.manifest();
    let gh = manifest.groups.iter().find(|g| g.path == "github").unwrap();
    assert_eq!(
        gh.effective_summary().as_deref(),
        Some("Manage `github.prs` via API v2.0 (e.g. reviews and merges).")
    );

    let cn = manifest.groups.iter().find(|g| g.path == "cn").unwrap();
    assert_eq!(cn.effective_summary().as_deref(), Some("管理 `github.prs` 和版本 v2.0 仓库。"));

    let unmatched = manifest.groups.iter().find(|g| g.path == "unmatched").unwrap();
    assert_eq!(unmatched.effective_summary().as_deref(), Some("Use ` alone."));
}

#[test]
fn macro_preserves_doc_paragraphs_indentation_and_supports_generics() {
    /// First paragraph describing the tool.
    ///
    /// Second paragraph with an indented list:
    ///   - item one
    ///   - item two
    #[tool_fn]
    async fn doc_paragraphs() -> String {
        "ok".to_string()
    }

    let (spec, _) = tool!(doc_paragraphs);
    assert_eq!(
        spec.tool.description.as_deref(),
        Some(
            "First paragraph describing the tool.\n\nSecond paragraph with an indented list:\n  - item one\n  - item two"
        )
    );

    trait LabelProvider: Send + Sync + 'static {
        fn label(&self) -> &str;
    }

    struct MyState {
        label: String,
    }

    impl LabelProvider for MyState {
        fn label(&self) -> &str {
            &self.label
        }
    }

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct EchoArgs {
        msg: String,
    }

    #[tool_fn]
    async fn generic_echo<S: LabelProvider>(
        state: &S,
        Parameters(args): Parameters<EchoArgs>,
    ) -> String {
        format!("{}: {}", state.label(), args.msg)
    }

    let router: McpRouter<()> = McpRouter::<MyState>::new()
        .tool(tool!(generic_echo::<MyState>))
        .with_state(MyState { label: "srv".to_string() });

    let manifest = router.manifest();
    assert_eq!(manifest.routes.len(), 1);
    assert_eq!(manifest.routes[0].tool.name.as_ref(), "generic_echo");
}

// ===========================================================================
// Code Mode regression tests
// ===========================================================================

#[cfg(feature = "codemode")]
struct AddInvoker;

#[cfg(feature = "codemode")]
impl ToolInvoker for AddInvoker {
    fn invoke<'a>(
        &'a self,
        mcp_tool_name: &'a str,
        arguments: Option<Map<String, Value>>,
    ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
        let name = mcp_tool_name.to_string();
        Box::pin(async move {
            if name == "math.add" {
                let map = arguments.unwrap_or_default();
                let a = map.get("a").and_then(Value::as_i64).unwrap_or(0);
                let b = map.get("b").and_then(Value::as_i64).unwrap_or(0);
                Ok(json!({ "sum": a + b }))
            } else {
                Err(ToolInvokeError {
                    kind: ExecutionErrorKind::ToolError,
                    message: format!("unknown tool {name}"),
                })
            }
        })
    }
}

#[cfg(feature = "codemode")]
fn add_binding() -> ToolBinding {
    ToolBinding {
        mcp_name: "math.add".to_string(),
        path_segments: vec!["tools".to_string(), "math".to_string(), "add".to_string()],
        annotations: Some(read_only_annotations()),
    }
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_dag_shared_references_serialize_without_false_circular() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();

    let dag_out = executor
        .execute(
            "const shared = { x: 1, nested: [2, 3] }; return { a: shared, b: shared, list: [shared, shared] };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(dag_out.ok, "DAG serialization failed: {:?}", dag_out.error);
    assert_eq!(
        dag_out.result,
        json!({
            "a": { "x": 1, "nested": [2, 3] },
            "b": { "x": 1, "nested": [2, 3] },
            "list": [
                { "x": 1, "nested": [2, 3] },
                { "x": 1, "nested": [2, 3] }
            ]
        })
    );

    let cycle_out = executor
        .execute(
            "const c = { name: 'loop' }; c.self = c; return c;",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(cycle_out.ok, "Cycle serialization failed: {:?}", cycle_out.error);
    assert_eq!(cycle_out.result, json!({ "name": "loop", "self": "[Circular]" }));
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_with_namespace_shadowing_global_gets_suffix() {
    let executor = QuickJsExecutor::with_namespace("console");
    assert_eq!(executor.root_namespace(), "console_");
    assert_eq!(QuickJsExecutor::with_namespace("Object").root_namespace(), "Object_");
    assert_eq!(QuickJsExecutor::with_namespace("Uint8Array").root_namespace(), "Uint8Array_");
    assert_eq!(QuickJsExecutor::with_namespace("ArrayBuffer").root_namespace(), "ArrayBuffer_");
    assert_eq!(QuickJsExecutor::with_namespace("my-tools").root_namespace(), "my_tools");

    let cfg = ExecutionConfig::default();
    let out = executor
        .execute(
            "console.log('ready'); return Object.keys(console_);",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(out.ok, "empty-bindings execution failed: {:?}", out.error);
    assert_eq!(out.result, json!([]));
    assert_eq!(out.logs.len(), 1);
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_survives_user_mutating_builtins_and_validates_non_object_tool_args() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();
    let bindings = vec![add_binding()];

    // 1. User clobbers global built-ins before calling tool, console.log, and returning.
    let clobber_out = executor
        .execute(
            r#"
            globalThis.JSON = null;
            globalThis.Error = null;
            globalThis.WeakSet = null;
            globalThis.Object = null;
            globalThis.Array = null;
            const res = await tools.math.add({ a: 10, b: 32 });
            console.log("computed", res);
            return res;
            "#,
            &bindings,
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(clobber_out.ok, "Expected success despite clobbered globals: {:?}", clobber_out.error);
    assert_eq!(clobber_out.result, json!({ "sum": 42 }));
    assert_eq!(clobber_out.logs.len(), 1);

    // 2. Passing function / array / primitive to a tool produces RuntimeError (not Internal).
    for bad_call in [
        "return await tools.math.add(() => {});",
        "return await tools.math.add([1, 2]);",
        "return await tools.math.add(123);",
    ] {
        let out = executor
            .execute(bad_call, &bindings, Arc::new(AddInvoker), &cfg, CancellationToken::new())
            .await;
        assert!(!out.ok);
        let err = out.error.expect("expected error");
        assert_eq!(err.kind, ExecutionErrorKind::RuntimeError, "for call: {bad_call}");
        assert!(
            err.message.contains("expects an object argument"),
            "unexpected message for {bad_call}: {}",
            err.message
        );
    }

    // 3. Empty bindings still define frozen `globalThis.tools`.
    let empty_out = executor
        .execute(
            "return { kind: typeof tools, frozen: Object.isFrozen(tools), keys: Object.keys(tools) };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(empty_out.ok, "Empty bindings failed: {:?}", empty_out.error);
    assert_eq!(empty_out.result, json!({ "kind": "object", "frozen": true, "keys": [] }));
}

#[cfg(feature = "codemode")]
#[test]
fn preprocess_handles_braces_in_template_strings_and_strips_ts_in_interpolations() {
    let src = r#"const obj: Record<string, string> = { "}": "brace" };
const val: unknown = 41;
const msg: string = `${obj["}"]} => ${(val as number) + 1}`;
return msg;"#;

    let processed = preprocess_code(src, true);
    assert_eq!(processed.lines().count(), src.lines().count(), "line numbers must be preserved");
    assert!(
        processed.contains(r#"${obj["}"]}"#),
        "brace inside string in template broke scanning: {processed}"
    );
    assert!(
        !processed.contains("as number"),
        "TS `as number` inside interpolation was not stripped: {processed}"
    );
}

#[cfg(feature = "codemode")]
#[test]
fn ts_gen_cross_tool_defs_self_root_and_json_pointer_escape() {
    // Two tools in the same namespace both define `$defs.Wrapper` pointing to `#/$defs/Inner`,
    // but Tool A's `Inner` is `string` and Tool B's `Inner` is `number`.
    let schema_a: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "wrap": { "$ref": "#/$defs/Wrapper" }
        },
        "required": ["wrap"],
        "$defs": {
            "Wrapper": {
                "type": "object",
                "properties": { "val": { "$ref": "#/$defs/Inner" } },
                "required": ["val"]
            },
            "Inner": { "type": "string" }
        }
    }))
    .unwrap();

    let schema_b: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "wrap": { "$ref": "#/$defs/Wrapper" }
        },
        "required": ["wrap"],
        "$defs": {
            "Wrapper": {
                "type": "object",
                "properties": { "val": { "$ref": "#/$defs/Inner" } },
                "required": ["val"]
            },
            "Inner": { "type": "number" }
        }
    }))
    .unwrap();

    // Schema with self-root `"#"` and JSON Pointer escaped key `"a/b~c"`.
    let schema_c: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "next": { "$ref": "#" },
            "meta": { "$ref": "#/$defs/a~1b~0c" }
        },
        "$defs": {
            "a/b~c": {
                "type": "object",
                "properties": { "flag": { "type": "boolean" } },
                "required": ["flag"]
            }
        }
    }))
    .unwrap();

    assert!(
        find_dangling_refs(&schema_c).is_empty(),
        "self-root and escaped JSON pointer must resolve"
    );

    let tool_a = Tool::new("ns.alpha", "Alpha", Arc::new(schema_a));
    let tool_b = Tool::new("ns.beta", "Beta", Arc::new(schema_b));
    let tool_c = Tool::new("ns.gamma", "Gamma", Arc::new(schema_c));

    let dts = generate_dts(&[&tool_a, &tool_b, &tool_c], &TsGenOptions::default());

    assert!(dts.contains("export interface Wrapper"), "missing first Wrapper:\n{dts}");
    assert!(
        dts.contains("export interface BetaWrapper"),
        "second tool's structurally distinct Wrapper must not be falsely deduplicated:\n{dts}"
    );
    assert!(
        dts.contains("next?: GammaInput;"),
        "self-root `#` should resolve to GammaInput:\n{dts}"
    );
    assert!(
        dts.contains("flag: boolean;"),
        "escaped JSON pointer `$defs/a/b~c` should resolve:\n{dts}"
    );
}

#[cfg(feature = "codemode")]
#[test]
fn ts_gen_handles_aliases_shared_dags_and_reference_siblings() {
    let alias_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "value": { "$ref": "#/$defs/A" } },
        "$defs": {
            "A": { "$ref": "#/$defs/B" },
            "B": { "type": "string" }
        }
    }))
    .unwrap();
    let alias_tool = Tool::new("ns.alias", "Alias", Arc::new(alias_schema));
    let alias_dts = generate_dts(&[&alias_tool], &TsGenOptions::default());
    assert!(alias_dts.contains("export type B = string;"), "missing B alias:\n{alias_dts}");
    assert!(alias_dts.contains("export type A = B;"), "alias should reference B:\n{alias_dts}");
    assert!(!alias_dts.contains("export type A = A;"), "self alias generated:\n{alias_dts}");

    let sibling_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "a": { "$ref": "#/$defs/A" },
            "b": { "$ref": "#/$defs/B" }
        },
        "$defs": {
            "Leaf": { "type": "string" },
            "A": {
                "type": "object",
                "properties": { "v": { "$ref": "#/$defs/Leaf", "nullable": true } },
                "required": ["v"]
            },
            "B": {
                "type": "object",
                "properties": { "v": { "$ref": "#/$defs/Leaf" } },
                "required": ["v"]
            }
        }
    }))
    .unwrap();
    let sibling_tool = Tool::new("ns.siblings", "Siblings", Arc::new(sibling_schema));
    let sibling_dts = generate_dts(&[&sibling_tool], &TsGenOptions::default());
    assert!(sibling_dts.contains("export interface A"), "missing nullable A:\n{sibling_dts}");
    assert!(sibling_dts.contains("export interface B"), "B incorrectly reused A:\n{sibling_dts}");
    assert!(sibling_dts.contains("v: Leaf | null;"), "lost reference nullability:\n{sibling_dts}");
    assert!(
        sibling_dts.contains("v: Leaf;"),
        "incorrectly transferred nullability:\n{sibling_dts}"
    );

    let nested_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "oneOf": [{
            "type": "object",
            "properties": { "x": { "type": ["string", "null", "number"] } }
        }],
        "nullable": true
    }))
    .unwrap();
    let nested_tool = Tool::new("ns.nested", "Nested", Arc::new(nested_schema));
    let nested_dts = generate_dts(&[&nested_tool], &TsGenOptions::default());
    assert!(
        nested_dts.contains("export type NestedInput = { x?: string | null | number } | null;"),
        "nested null suppressed outer nullability:\n{nested_dts}"
    );

    let recursive_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "node": { "$ref": "#/$defs/Node" } },
        "$defs": {
            "Node": {
                "type": "object",
                "properties": { "next": { "$ref": "#/$defs/Node", "nullable": true } }
            }
        }
    }))
    .unwrap();
    let recursive_tool = Tool::new("ns.recursive", "Recursive", Arc::new(recursive_schema));
    let recursive_dts = generate_dts(&[&recursive_tool], &TsGenOptions::default());
    assert!(
        recursive_dts.contains("next?: Node | null;"),
        "recursive object definition regressed:\n{recursive_dts}"
    );

    let mut definitions = serde_json::Map::new();
    definitions.insert("D0".to_string(), json!({ "type": "string" }));
    for depth in 1..=24 {
        definitions.insert(
            format!("D{depth}"),
            json!({
                "type": "object",
                "properties": {
                    "left": { "$ref": format!("#/$defs/D{}", depth - 1) },
                    "right": { "$ref": format!("#/$defs/D{}", depth - 1) }
                }
            }),
        );
    }
    let dag_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "value": { "$ref": "#/$defs/D24" } },
        "$defs": Value::Object(definitions)
    }))
    .unwrap();
    let dag_tool = Tool::new("ns.dag", "DAG", Arc::new(dag_schema));
    let dag_dts = generate_dts(&[&dag_tool], &TsGenOptions::default());
    assert!(dag_dts.contains("export interface D24"), "missing shared DAG root:\n{dag_dts}");
    assert!(dag_dts.contains("export type D0 = string;"), "missing shared DAG leaf:\n{dag_dts}");
}

#[cfg(feature = "codemode")]
#[test]
fn ts_gen_preserves_literal_and_nullable_semantics_and_bounds_cycles() {
    let nullable_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "a": { "$ref": "#/$defs/A" },
            "b": { "$ref": "#/$defs/B" }
        },
        "required": ["a", "b"],
        "$defs": {
            "Leaf": {
                "type": "object",
                "properties": { "value": { "type": "string" } },
                "nullable": true
            },
            "A": {
                "type": "object",
                "properties": { "x": { "$ref": "#/$defs/Leaf" } },
                "required": ["x"]
            },
            "B": {
                "type": "object",
                "properties": {
                    "x": {
                        "type": "object",
                        "properties": { "value": { "type": "string" } },
                        "nullable": true
                    }
                },
                "required": ["x"]
            }
        }
    }))
    .unwrap();
    let nullable_tool =
        Tool::new("ns.nullable_objects", "Nullable objects", Arc::new(nullable_schema));
    let nullable_dts = generate_dts(&[&nullable_tool], &TsGenOptions::default());
    assert!(
        nullable_dts.contains("export type Leaf = { value?: string } | null;"),
        "nullable object was hoisted without nullability:\n{nullable_dts}"
    );

    let literal_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "a": { "$ref": "#/$defs/A" },
            "b": { "$ref": "#/$defs/B" }
        },
        "$defs": {
            "Leaf": { "type": "string" },
            "A": { "const": { "$ref": "#/$defs/Leaf" } },
            "B": { "const": { "type": "string" } }
        }
    }))
    .unwrap();
    let literal_tool = Tool::new("ns.literal_refs", "Literal refs", Arc::new(literal_schema));
    let literal_dts = generate_dts(&[&literal_tool], &TsGenOptions::default());
    assert!(literal_dts.contains("export type A"), "missing literal A:\n{literal_dts}");
    assert!(literal_dts.contains("export type B"), "literal B reused A:\n{literal_dts}");

    let mut definitions = serde_json::Map::new();
    definitions.insert(
        "D0".to_string(),
        json!({
            "type": "object",
            "properties": { "next": { "$ref": "#/$defs/D0", "nullable": true } }
        }),
    );
    for depth in 1..=24 {
        definitions.insert(
            format!("D{depth}"),
            json!({
                "type": "object",
                "properties": {
                    "left": { "$ref": format!("#/$defs/D{}", depth - 1) },
                    "right": { "$ref": format!("#/$defs/D{}", depth - 1) }
                }
            }),
        );
    }
    let cyclic_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "value": { "$ref": "#/$defs/D24" } },
        "$defs": Value::Object(definitions)
    }))
    .unwrap();
    let cyclic_tool = Tool::new("ns.cyclic_dag", "Cyclic DAG", Arc::new(cyclic_schema));
    let cyclic_dts = generate_dts(&[&cyclic_tool], &TsGenOptions::default());
    assert!(cyclic_dts.contains("export interface D24"), "missing cyclic DAG root");
    assert!(cyclic_dts.contains("next?: D0 | null;"), "lost recursive declaration:\n{cyclic_dts}");
}

#[cfg(feature = "codemode")]
#[test]
fn codemode_validates_meta_tool_name_collisions_and_empty_names() {
    // 1. Registered tool named `search_tools` collides with default search meta-tool.
    let err = McpRouter::<()>::new()
        .route("search_tools", (bare_tool("search_tools", "Collides"), ok_handler))
        .try_into_codemode()
        .err()
        .expect("expected validation error");

    match err {
        rmcp_router::codemode::CodeModeError::Validation(errs) => {
            assert!(
                errs.iter().any(|e| matches!(
                    e,
                    ValidationError::InvalidMetaToolName { name, .. } if name == "search_tools"
                )),
                "expected InvalidMetaToolName for search_tools, got: {errs:?}"
            );
        }
        other => panic!("unexpected error: {other}"),
    }

    // 2. Identical search_tool_name and execute_tool_name.
    let cfg = CodeModeConfig::builder()
        .meta_tools({
            let mut meta = MetaToolsConfig::default();
            meta.search_tool_name = "run".to_string();
            meta.execute_tool_name = "run".to_string();
            meta
        })
        .build();
    let err2 = McpRouter::<()>::new()
        .route("ping", (bare_tool("ping", "Ping"), ok_handler))
        .into_server()
        .codemode()
        .config(cfg)
        .try_build()
        .err()
        .expect("expected validation error for duplicate meta-tool names");
    match err2 {
        rmcp_router::codemode::CodeModeError::Validation(errs) => {
            assert!(
                errs.iter().any(|e| matches!(e, ValidationError::InvalidMetaToolName { .. })),
                "expected InvalidMetaToolName, got: {errs:?}"
            );
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_policy_filters_search_browse_and_instructions_and_supports_globs_and_root() {
    run_compat(async {
        let mut destructive = ToolAnnotations::new();
        destructive.destructive_hint = Some(true);

        let router: McpRouter<()> = McpRouter::new()
            .nest(
                "github",
                McpRouter::new().summary("GitHub tools").nest(
                    "pr",
                    McpRouter::new()
                        .route(
                            "list",
                            (
                                bare_tool("list", "List pull requests")
                                    .annotate(read_only_annotations()),
                                ok_handler,
                            ),
                        )
                        .route(
                            "delete",
                            (
                                bare_tool("delete", "Delete pull request permanently")
                                    .annotate(destructive.clone()),
                                ok_handler,
                            ),
                        ),
                ),
            )
            .nest(
                "admin",
                McpRouter::new().summary("Admin destructive tools").route(
                    "wipe",
                    (bare_tool("wipe", "Wipe database").annotate(destructive), ok_handler),
                ),
            );

        let cfg = CodeModeConfig::builder()
            .execution(ExecutionConfig::builder().read_only_only(true).build())
            .build();

        let cm = router
            .clone()
            .into_server()
            .codemode()
            .config(cfg.clone())
            .try_build()
            .expect("valid codemode");

        // 1. L0 instructions must omit `admin` because all its tools are blocked by read_only_only.
        let info = cm.get_info();
        let instr = info.instructions.as_deref().unwrap_or_default();
        assert!(instr.contains("`github`"), "github should appear in instructions: {instr}");
        assert!(
            !instr.contains("`admin`"),
            "blocked group `admin` should be hidden from instructions: {instr}"
        );

        let meta_tools = MetaToolsConfig::builder().append_server_instructions(false).build();
        let cm_plain_instructions =
            router.into_server().codemode().config(cfg).meta_tools(meta_tools).build();
        let plain_instr = cm_plain_instructions.get_info().instructions.unwrap_or_default();
        assert!(plain_instr.contains("Available tool groups:"));
        assert!(plain_instr.contains("`github`"), "available group missing: {plain_instr}");
        assert!(!plain_instr.contains("`admin`"), "blocked group leaked: {plain_instr}");
        assert!(!plain_instr.contains("Code Mode is enabled"));

        // 2. End-to-end search_tools tests via duplex transport.
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        // 2a. Keyword search for "wipe" or "delete" returns 0 hits under read_only_only.
        let search_blocked =
            client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    serde_json::from_value(json!({ "query": "wipe delete" })).unwrap(),
                ))
                .await
                .expect("search_tools");
        let blocked_text = search_blocked.content[0].as_text().unwrap().text.as_str();
        assert!(
            !blocked_text.contains("admin.wipe"),
            "blocked tool leaked into search: {blocked_text}"
        );
        assert!(
            !blocked_text.contains("github.pr.delete"),
            "blocked tool leaked into search: {blocked_text}"
        );

        // 2b. Intermediate glob `*.pr` works in BM25F search mode (with query).
        let glob_search = client
            .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                serde_json::from_value(json!({ "group": "*.pr", "query": "pull" })).unwrap(),
            ))
            .await
            .expect("glob search");
        let glob_text = glob_search.content[0].as_text().unwrap().text.as_str();
        assert!(
            glob_text.contains("github.pr.list"),
            "glob `*.pr` should match github.pr.list: {glob_text}"
        );

        // 2c. Exact root namespace `group: "tools"` works in browse mode.
        let root_browse = client
            .call_tool(
                CallToolRequestParams::new("search_tools")
                    .with_arguments(serde_json::from_value(json!({ "group": "tools" })).unwrap()),
            )
            .await
            .expect("root browse");
        let root_text = root_browse.content[0].as_text().unwrap().text.as_str();
        assert!(
            root_text.contains("export function list()"),
            "exact root `tools` should browse root: {root_text}"
        );

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[cfg(feature = "codemode")]
#[test]
fn codemode_new_wrapping_into_server_does_not_duplicate_l0_instructions() {
    let router: McpRouter<()> = McpRouter::new().nest(
        "billing",
        McpRouter::new()
            .summary("Billing operations")
            .route("list", (bare_tool("list", "List invoices"), ok_handler)),
    );

    let cm = CodeMode::new(router.into_server());
    let instr = cm.get_info().instructions.unwrap_or_default();
    let count = instr.matches("Billing operations").count();
    assert_eq!(count, 1, "L0 group overview should not be duplicated in instructions:\n{instr}");
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_browse_preserves_summary_and_description_across_collapsed_groups() {
    run_compat(async {
        let mut leaf_router: McpRouter<()> = McpRouter::new();
        for i in 0..8 {
            let name = format!("op_{i}");
            leaf_router =
                leaf_router.route(name.clone(), (bare_tool(&name, "Operation tool"), ok_handler));
        }

        let router = McpRouter::new()
            .nest(
                "org",
                McpRouter::new()
                    .summary("Organization root summary")
                    .description("Detailed organization guide for all org tools.")
                    .nest("repo", leaf_router),
            )
            .nest("other", McpRouter::new().route("ping", (bare_tool("ping", "Ping"), ok_handler)));

        let cm = router.try_into_codemode().expect("valid codemode");
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        // Root browse collapses `org` -> `org.repo`, should still display `org`'s summary.
        let root_res = client
            .call_tool(CallToolRequestParams::new("search_tools"))
            .await
            .expect("root browse");
        let root_text = root_res.content[0].as_text().unwrap().text.as_str();
        assert!(
            root_text.contains("Organization root summary"),
            "collapsed child group should fall back to pre-collapse summary:\n{root_text}"
        );

        // Drilling into `org` collapses to `org.repo`, should still display `org`'s description.
        let org_res = client
            .call_tool(
                CallToolRequestParams::new("search_tools")
                    .with_arguments(serde_json::from_value(json!({ "group": "org" })).unwrap()),
            )
            .await
            .expect("org browse");
        let org_text = org_res.content[0].as_text().unwrap().text.as_str();
        assert!(
            org_text.contains("Detailed organization guide"),
            "collapsed level should fall back to pre-collapse description:\n{org_text}"
        );

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_execute_timeout_cancels_inner_tool_context_token() {
    run_compat(async {
    let captured_ct: Arc<std::sync::Mutex<Option<CancellationToken>>> =
        Arc::new(std::sync::Mutex::new(None));
    let captured_clone = Arc::clone(&captured_ct);

    let router: McpRouter<()> = McpRouter::new().nest(
        "slow",
        McpRouter::new().route(
            "hang",
            (
                bare_tool("hang", "Hangs until cancelled"),
                move |ctx: rmcp::service::RequestContext<rmcp::RoleServer>| {
                    let slot = Arc::clone(&captured_clone);
                    async move {
                        *slot.lock().unwrap() = Some(ctx.ct.clone());
                        ctx.ct.cancelled().await;
                        CallToolResult::success(vec![ContentBlock::text("cancelled")])
                    }
                },
            ),
        ),
    );

    let cfg = CodeModeConfig::builder()
        .execution(ExecutionConfig::builder().timeout(Duration::from_millis(80)).build())
        .build();

    let cm = router.into_server().codemode().config(cfg).try_build().expect("valid codemode");
    let (server_io, client_io) = tokio::io::duplex(64 * 1024);
    let server_task = spawn_server_task(async move {
        let running = cm.serve(server_io).await.expect("serve");
        let _ = running.waiting().await;
    });
    let client = ().serve(client_io).await.expect("client");

    let res = client
        .call_tool(CallToolRequestParams::new("execute_code").with_arguments(
            serde_json::from_value(json!({ "code": "return await tools.slow.hang();" })).unwrap(),
        ))
        .await
        .expect("execute_code");
    assert_eq!(res.is_error, Some(true));

    let inner_ct = captured_ct
        .lock()
        .unwrap()
        .clone()
        .expect("inner tool should have started and captured its CancellationToken");
    assert!(
        inner_ct.is_cancelled(),
        "inner tool's RequestContext CancellationToken should be cancelled on execute_code timeout"
    );

    client.cancel().await.expect("cancel");
    server_task.await.expect("join");

    }).await;
}

// ===========================================================================
// Deep-review edge-case tests (Groups A-D)
// ===========================================================================

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_dropping_execute_future_aborts_inflight_tool_task() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    struct DropTrackInvoker {
        started: Arc<Notify>,
        dropped: Arc<AtomicBool>,
        dropped_notify: Arc<Notify>,
    }

    struct DropFlag {
        flag: Arc<AtomicBool>,
        notify: Arc<Notify>,
    }

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.flag.store(true, Ordering::SeqCst);
            self.notify.notify_waiters();
        }
    }

    impl ToolInvoker for DropTrackInvoker {
        fn invoke<'a>(
            &'a self,
            _mcp_tool_name: &'a str,
            _arguments: Option<Map<String, Value>>,
        ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
            let started = Arc::clone(&self.started);
            let dropped = Arc::clone(&self.dropped);
            let dropped_notify = Arc::clone(&self.dropped_notify);
            Box::pin(async move {
                let _guard = DropFlag { flag: dropped, notify: dropped_notify };
                started.notify_one();
                std::future::pending::<()>().await;
                Ok(Value::Null)
            })
        }
    }

    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_notify = Arc::new(Notify::new());
    let invoker = Arc::new(DropTrackInvoker {
        started: Arc::clone(&started),
        dropped: Arc::clone(&dropped),
        dropped_notify: Arc::clone(&dropped_notify),
    });

    let binding = ToolBinding {
        mcp_name: "slow.hang".to_string(),
        path_segments: vec!["tools".to_string(), "slow".to_string(), "hang".to_string()],
        annotations: Some(read_only_annotations()),
    };
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().timeout(Duration::from_secs(10)).build();

    let bindings = [binding];
    let mut exec_fut = executor.execute(
        "return await tools.slow.hang();",
        &bindings,
        invoker,
        &cfg,
        CancellationToken::new(),
    );

    // Poll until the inner tool has started, then drop `exec_fut` without cancelling the token.
    tokio::select! {
        _ = &mut exec_fut => panic!("pending tool unexpectedly completed"),
        () = started.notified() => {}
    }
    drop(exec_fut);

    if !dropped.load(Ordering::SeqCst) {
        tokio::time::timeout(Duration::from_secs(2), dropped_notify.notified())
            .await
            .expect("dropping QuickJsExecutor::execute future must abort in-flight tool task");
    }
    assert!(dropped.load(Ordering::SeqCst));
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_unawaited_tool_call_does_not_stall_until_deadline() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    struct FireAndForgetInvoker {
        started: Arc<AtomicBool>,
        started_notify: Arc<Notify>,
        dropped: Arc<AtomicBool>,
        dropped_notify: Arc<Notify>,
    }

    struct DropFlag {
        flag: Arc<AtomicBool>,
        notify: Arc<Notify>,
    }

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.flag.store(true, Ordering::SeqCst);
            self.notify.notify_waiters();
        }
    }

    impl ToolInvoker for FireAndForgetInvoker {
        fn invoke<'a>(
            &'a self,
            mcp_tool_name: &'a str,
            _arguments: Option<Map<String, Value>>,
        ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
            let started = Arc::clone(&self.started);
            let started_notify = Arc::clone(&self.started_notify);
            let dropped = Arc::clone(&self.dropped);
            let dropped_notify = Arc::clone(&self.dropped_notify);
            let name = mcp_tool_name.to_string();
            Box::pin(async move {
                if name == "slow.wait_started" {
                    let notified = started_notify.notified();
                    if !started.load(Ordering::SeqCst) {
                        notified.await;
                    }
                    return Ok(Value::Null);
                }
                let _guard = DropFlag { flag: dropped, notify: dropped_notify };
                started.store(true, Ordering::SeqCst);
                started_notify.notify_waiters();
                std::future::pending::<()>().await;
                Ok(Value::Null)
            })
        }
    }

    let started = Arc::new(AtomicBool::new(false));
    let started_notify = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_notify = Arc::new(Notify::new());
    let invoker = Arc::new(FireAndForgetInvoker {
        started: Arc::clone(&started),
        started_notify: Arc::clone(&started_notify),
        dropped: Arc::clone(&dropped),
        dropped_notify: Arc::clone(&dropped_notify),
    });

    let bindings = vec![
        ToolBinding {
            mcp_name: "slow.hang".to_string(),
            path_segments: vec!["tools".to_string(), "slow".to_string(), "hang".to_string()],
            annotations: Some(read_only_annotations()),
        },
        ToolBinding {
            mcp_name: "slow.wait_started".to_string(),
            path_segments: vec![
                "tools".to_string(),
                "slow".to_string(),
                "wait_started".to_string(),
            ],
            annotations: Some(read_only_annotations()),
        },
    ];
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().timeout(Duration::from_secs(5)).build();

    let start = std::time::Instant::now();
    let out = executor
        .execute(
            "tools.slow.hang(); await tools.slow.wait_started(); return 'fast';",
            &bindings,
            invoker,
            &cfg,
            CancellationToken::new(),
        )
        .await;
    let elapsed = start.elapsed();

    assert!(out.ok, "unawaited tool call failed: {:?}", out.error);
    assert_eq!(out.result, json!("fast"));
    assert!(
        elapsed < Duration::from_secs(2),
        "unawaited tool call stalled until deadline: {elapsed:?}"
    );

    let notified = dropped_notify.notified();
    if !dropped.load(Ordering::SeqCst) {
        tokio::time::timeout(Duration::from_secs(2), notified)
            .await
            .expect("background tool task should be aborted after script returns");
    }
    assert!(dropped.load(Ordering::SeqCst));
}

#[cfg(all(feature = "codemode", feature = "local"))]
#[tokio::test]
async fn quickjs_local_invocation_panic_returns_structured_internal_error() {
    struct PanicInvoker;

    impl ToolInvoker for PanicInvoker {
        fn invoke<'a>(
            &'a self,
            _mcp_tool_name: &'a str,
            _arguments: Option<Map<String, Value>>,
        ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
            Box::pin(async move { panic!("local invoker panic") })
        }
    }

    let out = QuickJsExecutor::new()
        .execute(
            "return await tools.math.add({ a: 20, b: 22 });",
            &[add_binding()],
            Arc::new(PanicInvoker),
            &ExecutionConfig::default(),
            CancellationToken::new(),
        )
        .await;
    assert!(!out.ok);
    assert_eq!(out.error.expect("panic error").kind, ExecutionErrorKind::Internal);
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_max_concurrent_executions_bounds_concurrency() {
    run_compat(async {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Notify;

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());

        let active_c = Arc::clone(&active);
        let peak_c = Arc::clone(&peak);
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);

        let router: McpRouter<()> = McpRouter::new().nest(
            "gate",
            McpRouter::new().route(
                "wait",
                (bare_tool("wait", "Wait on gate").annotate(read_only_annotations()), move || {
                    let active = Arc::clone(&active_c);
                    let peak = Arc::clone(&peak_c);
                    let entered = Arc::clone(&entered_c);
                    let release = Arc::clone(&release_c);
                    async move {
                        let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(cur, Ordering::SeqCst);
                        entered.notify_one();
                        release.notified().await;
                        active.fetch_sub(1, Ordering::SeqCst);
                        "done".to_string()
                    }
                }),
            ),
        );

        let cfg = CodeModeConfig::builder()
            .execution(ExecutionConfig::builder().max_concurrent_executions(1).build())
            .build();
        let cm = router.into_server().codemode().config(cfg).try_build().expect("valid codemode");

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        struct ObserveSecondCall {
            inner: tokio::io::DuplexStream,
            seen: Arc<AtomicUsize>,
            notify: Arc<Notify>,
        }

        impl tokio::io::AsyncRead for ObserveSecondCall {
            fn poll_read(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &mut tokio::io::ReadBuf<'_>,
            ) -> std::task::Poll<std::io::Result<()>> {
                let result = std::pin::Pin::new(&mut self.inner).poll_read(cx, buf);
                if result.is_ready()
                    && buf.filled().windows(b"second-call".len()).any(|window| window == b"second-call")
                {
                    self.seen.store(1, Ordering::SeqCst);
                    self.notify.notify_one();
                }
                result
            }
        }

        impl tokio::io::AsyncWrite for ObserveSecondCall {
            fn poll_write(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &[u8],
            ) -> std::task::Poll<std::io::Result<usize>> {
                std::pin::Pin::new(&mut self.inner).poll_write(cx, buf)
            }

            fn poll_flush(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<std::io::Result<()>> {
                std::pin::Pin::new(&mut self.inner).poll_flush(cx)
            }

            fn poll_shutdown(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<std::io::Result<()>> {
                std::pin::Pin::new(&mut self.inner).poll_shutdown(cx)
            }
        }

        let second_seen = Arc::new(AtomicUsize::new(0));
        let second_notify = Arc::new(Notify::new());
        let observed_io = ObserveSecondCall {
            inner: server_io,
            seen: Arc::clone(&second_seen),
            notify: Arc::clone(&second_notify),
        };
        let server_task = spawn_server_task(async move {
            let running = cm.serve(observed_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = Arc::new(().serve(client_io).await.expect("client"));

        let call1 = {
            let client = Arc::clone(&client);
            spawn_task(async move {
                client
                    .call_tool(
                        CallToolRequestParams::new("execute_code").with_arguments(
                            serde_json::from_value(
                                json!({ "code": "return await tools.gate.wait();" }),
                            )
                            .unwrap(),
                        ),
                    )
                    .await
                    .expect("call 1")
            })
        };

        let mut call1 = call1;
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                result = &mut call1 => {
                    let result = result.expect("join 1 before gate");
                    panic!("call 1 finished before entering the gate: {result:?}");
                }
                () = entered.notified() => {}
            }
        })
        .await
        .expect("call 1 did not enter the gate before the deadline");

        // Launch execution #2; it must wait for #1 rather than running concurrently.
        let mut call2 = {
            let client = Arc::clone(&client);
            spawn_task(async move {
                client
                    .call_tool(
                        CallToolRequestParams::new("execute_code").with_arguments(
                            serde_json::from_value(
                                json!({ "code": "/* second-call */ return await tools.gate.wait();" }),
                            )
                            .unwrap(),
                        ),
                    )
                    .await
                    .expect("call 2")
            })
        };

        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                result = &mut call2 => {
                    let result = result.expect("join 2 before admission");
                    panic!("call 2 finished before server admission: {result:?}");
                }
                () = second_notify.notified() => {}
            }
        })
        .await
        .expect("call 2 was not read by the server before the deadline");
        assert_eq!(second_seen.load(Ordering::SeqCst), 1);
        assert!(!call2.is_finished(), "call 2 must still be pending on the permit");
        assert_eq!(peak.load(Ordering::SeqCst), 1, "concurrency limit 1 must not be exceeded");

        // Release #1, then wait for #2 to enter and release #2.
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                result = &mut call2 => {
                    let result = result.expect("join 2 before gate");
                    panic!("call 2 finished before entering the gate: {result:?}");
                }
                () = entered.notified() => {}
            }
        })
        .await
        .expect("call 2 did not enter the gate before the deadline");
        assert_eq!(peak.load(Ordering::SeqCst), 1, "peak concurrency must remain 1");
        release.notify_one();

        let res1 = call1.await.expect("join 1");
        let res2 = call2.await.expect("join 2");
        assert_ne!(res1.is_error, Some(true));
        assert_ne!(res2.is_error, Some(true));
        assert_eq!(peak.load(Ordering::SeqCst), 1);

        let client = Arc::try_unwrap(client).expect("single client owner");
        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_serialization_edge_cases_invalid_date_proto_depth_and_clobbered_prototypes() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();

    // 1. Invalid Date -> null, valid Date -> ISO string.
    let date_out = executor
        .execute(
            "return { invalid: new Date(NaN), epoch: new Date(0) };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(date_out.ok, "Date serialization failed: {:?}", date_out.error);
    assert_eq!(date_out.result, json!({ "invalid": null, "epoch": "1970-01-01T00:00:00.000Z" }));

    // 2. Own "__proto__" property is preserved cleanly without mutating prototype chain.
    let proto_out = executor
        .execute(
            r#"return JSON.parse('{"__proto__":{"polluted":1},"ok":true}');"#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(proto_out.ok, "__proto__ serialization failed: {:?}", proto_out.error);
    assert_eq!(proto_out.result, json!({ "__proto__": { "polluted": 1 }, "ok": true }));

    // 3. Clobbered prototype methods on BigInt / Set / Map / Array / Date / Number still serialize.
    let clobber_out = executor
        .execute(
            r#"
            BigInt.prototype.toString = () => { throw new Error("boom"); };
            Set.prototype[Symbol.iterator] = () => { throw new Error("boom"); };
            Map.prototype[Symbol.iterator] = () => { throw new Error("boom"); };
            Array.prototype.push = () => { throw new Error("boom"); };
            Array.prototype.join = () => { throw new Error("boom"); };
            Date.prototype.getTime = () => { throw new Error("boom"); };
            Number.isNaN = () => { throw new Error("boom"); };
            console.log("safe", 123n);
            return {
                big: 42n,
                set: new Set([1, 2]),
                map: new Map([["k", "v"]]),
                badDate: new Date(NaN),
            };
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(clobber_out.ok, "Clobbered prototypes failed: {:?}", clobber_out.error);
    assert_eq!(
        clobber_out.result,
        json!({
            "big": "42n",
            "set": [1, 2],
            "map": { "k": "v" },
            "badDate": null
        })
    );
    assert_eq!(clobber_out.logs.len(), 1);
    assert!(clobber_out.logs[0].message.contains("safe 123"));

    // 4. Deep nesting (> 64 levels) terminates with "[MaxDepth]" instead of overflowing stack.
    let depth_out = executor
        .execute(
            r#"
            let root = {};
            let cur = root;
            for (let i = 0; i < 80; i++) {
                cur.next = {};
                cur = cur.next;
            }
            return root;
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(depth_out.ok, "Deep nesting serialization failed: {:?}", depth_out.error);
    let serialized = depth_out.result.to_string();
    assert!(
        serialized.contains("[MaxDepth]"),
        "expected [MaxDepth] sentinel in deeply nested output: {serialized}"
    );
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_malformed_tool_args_do_not_consume_tool_call_quota() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().max_tool_calls(1).build();
    let bindings = vec![add_binding()];

    let out = executor
        .execute(
            r#"
            let caught = 0;
            try { await tools.math.add(new Date()); } catch (_) { caught++; }
            try { await tools.math.add([1, 2]); } catch (_) { caught++; }
            const res = await tools.math.add({ a: 20, b: 22 });
            return { caught, sum: res.sum };
            "#,
            &bindings,
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(out.ok, "Valid call after malformed calls should succeed: {:?}", out.error);
    assert_eq!(out.result, json!({ "caught": 2, "sum": 42 }));
    assert_eq!(out.tool_calls, 1);
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_preprocesses_interpolation_edges_and_enforces_budget() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();
    let out = executor
        .execute(
            r#"
            const s = `${/'/.test(String.fromCharCode(39))}`;
            const n: number = 1;
            const x: number = 2;
            const a = 1, b = 2, c = 0;
            function f(value) { return value; }
            return {
                regex: s,
                n,
                nonNull: `${x!}`,
                comparison: `${a < b > (c)}`,
                generic: `${f<number>(c)}`,
            };
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(out.ok, "interpolation preprocessing failed: {:?}", out.error);
    assert_eq!(
        out.result,
        json!({ "regex": "true", "n": 1, "nonNull": "2", "comparison": "true", "generic": "0" })
    );

    let mut deeply_nested = "return 1;".to_string();
    for _ in 0..40 {
        deeply_nested = format!("return `outer ${{{deeply_nested}}}`;");
    }
    let limited = executor
        .execute(&deeply_nested, &[], Arc::new(AddInvoker), &cfg, CancellationToken::new())
        .await;
    assert!(!limited.ok);
    assert_eq!(limited.error.expect("budget error").kind, ExecutionErrorKind::StepLimit);

    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let cancelled_out =
        executor.execute(&deeply_nested, &[], Arc::new(AddInvoker), &cfg, cancelled).await;
    assert_eq!(
        cancelled_out.error.expect("cancellation error").kind,
        ExecutionErrorKind::Cancelled,
        "cancelled requests must not spend work in preprocessing"
    );
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_rejects_shadowed_global_root_namespace_and_classifies_oom() {
    for bad_ns in ["console", "Promise", "globalThis", "JSON"] {
        let cfg = CodeModeConfig::builder().namespace(bad_ns).build();
        let err = McpRouter::<()>::new()
            .route("ping", (bare_tool("ping", "Ping"), ok_handler))
            .into_server()
            .codemode()
            .config(cfg)
            .try_build()
            .err()
            .expect("expected validation error for shadowed global namespace");
        match err {
            rmcp_router::codemode::CodeModeError::Validation(errors) => {
                assert!(
                    errors
                        .iter()
                        .any(|e| matches!(e, ValidationError::InvalidRootNamespace { .. })),
                    "expected InvalidRootNamespace for {bad_ns}, got: {errors:?}"
                );
            }
            other => panic!("unexpected error for {bad_ns}: {other}"),
        }
    }

    // Runtime OOM is classified as MemoryLimit, while `throw null` remains RuntimeError.
    let executor = QuickJsExecutor::new();
    let oom_cfg = ExecutionConfig::builder().memory_limit(2 * 1024 * 1024).build();
    let oom_out = executor
        .execute(
            "const a = []; while (true) { a.push(new Array(1024).fill(1)); }",
            &[],
            Arc::new(AddInvoker),
            &oom_cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(!oom_out.ok);
    let oom_err = oom_out.error.expect("expected OOM error");
    assert_eq!(
        oom_err.kind,
        ExecutionErrorKind::MemoryLimit,
        "expected MemoryLimit, got: {oom_err:?}"
    );

    let throw_null = executor
        .execute("throw null;", &[], Arc::new(AddInvoker), &oom_cfg, CancellationToken::new())
        .await;
    assert!(!throw_null.ok);
    assert_eq!(throw_null.error.unwrap().kind, ExecutionErrorKind::RuntimeError);
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_search_and_browse_group_normalization_collapse_and_limit_clamp() {
    run_compat(async {
        let router: McpRouter<()> = McpRouter::new()
            .nest(
                "github",
                McpRouter::new().summary("GitHub tools").nest(
                    "pr",
                    McpRouter::new()
                        .route("list", (bare_tool("list", "List pull requests"), ok_handler))
                        .route("merge", (bare_tool("merge", "Merge pull request"), ok_handler)),
                ),
            )
            .nest(
                "chain",
                McpRouter::new().description("Chain root detailed guide.").nest(
                    "mid",
                    McpRouter::new().nest(
                        "leaf",
                        McpRouter::new()
                            .route("one", (bare_tool("one", "First leaf"), ok_handler))
                            .route("two", (bare_tool("two", "Second leaf"), ok_handler)),
                    ),
                ),
            );

        let cm = router.try_into_codemode().expect("valid codemode");
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        // 1. BM25F group normalization accepts trailing `/`, `.**`, and case-insensitive root prefix.
        for group in ["github/", "github.**", "TOOLS.github", "tools.", "github.*.lis*"] {
            let res = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    serde_json::from_value(json!({ "group": group, "query": "pull" })).unwrap(),
                ))
                .await
                .expect("search_tools");
            let text = res.content[0].as_text().unwrap().text.as_str();
            assert!(
                text.contains("github.pr.list"),
                "group `{group}` should match github.pr.list:\n{text}"
            );
        }

        // 2. 3-level collapsed Inline browse preserves root group's description.
        let chain_res = client
            .call_tool(
                CallToolRequestParams::new("search_tools")
                    .with_arguments(serde_json::from_value(json!({ "group": "chain" })).unwrap()),
            )
            .await
            .expect("chain browse");
        let chain_text = chain_res.content[0].as_text().unwrap().text.as_str();
        assert!(
            chain_text.contains("Chain root detailed guide."),
            "3-level collapsed inline browse should preserve `chain` description:\n{chain_text}"
        );

        // 3. `limit: 0` in browse mode clamps to at least 1 instead of returning 0 entries.
        let zero_limit = client
            .call_tool(
                CallToolRequestParams::new("search_tools")
                    .with_arguments(serde_json::from_value(json!({ "limit": 0 })).unwrap()),
            )
            .await
            .expect("zero limit browse");
        let zero_text = zero_limit.content[0].as_text().unwrap().text.as_str();
        assert!(
            zero_text.contains("github") || zero_text.contains("chain"),
            "limit: 0 should clamp to >= 1 entry:\n{zero_text}"
        );

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[test]
fn macro_doc_concat_has_no_extra_indentation_and_lifetime_bounded_generic_compiles() {
    /// Summary line.
    #[doc = concat!("Details: ", "v2")]
    #[tool_fn]
    async fn concat_doc_tool() -> String {
        "ok".to_string()
    }

    let (spec, _) = tool!(concat_doc_tool);
    assert_eq!(spec.tool.description.as_deref(), Some("Summary line.\nDetails: v2"));

    trait Marker: Send + Sync + 'static {
        fn tag(&self) -> &str;
    }

    trait LifetimeMarker<'a> {
        fn lifetime_tag(&self) -> &str;
    }

    struct Svc;
    impl Marker for Svc {
        fn tag(&self) -> &str {
            "svc"
        }
    }
    impl<'a> LifetimeMarker<'a> for Svc {
        fn lifetime_tag(&self) -> &str {
            "lifetime svc"
        }
    }

    #[tool_fn]
    #[expect(clippy::needless_lifetimes, reason = "exercise borrowed-state generic lifetimes")]
    async fn lifetime_generic<'a, S: Marker + 'static>(state: &'a S) -> String {
        state.tag().to_string()
    }

    #[tool_fn]
    async fn early_bound_spec<'a, S: Marker + 'static>(state: &'a S) -> String
    where
        (): 'a,
    {
        state.tag().to_string()
    }

    #[tool_fn]
    async fn inline_lifetime_bound<'a, S: LifetimeMarker<'a> + Send + Sync + 'static>(
        state: &'a S,
    ) -> String {
        state.lifetime_tag().to_string()
    }

    let spec_early = early_bound_spec_tool_spec::<Svc>();
    assert_eq!(spec_early.tool.name.as_ref(), "early_bound_spec");
    let spec_inline = inline_lifetime_bound_tool_spec::<Svc>();
    assert_eq!(spec_inline.tool.name.as_ref(), "inline_lifetime_bound");

    let router: McpRouter<()> = McpRouter::<Svc>::new()
        .tool(tool!(lifetime_generic::<Svc>))
        .tool(tool!(early_bound_spec::<Svc>))
        .tool(tool!(inline_lifetime_bound::<Svc>))
        .with_state(Svc);
    assert_eq!(router.manifest().routes.len(), 3);
    assert_eq!(router.manifest().routes[0].tool.name.as_ref(), "early_bound_spec");
    assert_eq!(router.manifest().routes[1].tool.name.as_ref(), "inline_lifetime_bound");
    assert_eq!(router.manifest().routes[2].tool.name.as_ref(), "lifetime_generic");
}

#[test]
fn macro_sanitizes_and_merges_higher_ranked_lifetime_binders() {
    trait OutlivesMarker<'a> {}
    impl<'a> OutlivesMarker<'a> for () {}

    trait Pair<'a, 'b> {}
    impl<'a, 'b> Pair<'a, 'b> for () {}

    #[tool_fn]
    async fn outlives_binder<'a: 'b, 'b>(state: &'a ()) -> String
    where
        (): OutlivesMarker<'a>,
    {
        let _ = state;
        "outlives".to_string()
    }

    #[tool_fn]
    async fn existing_binder<'a>(state: &'a ()) -> String
    where
        (): for<'b> Pair<'a, 'b>,
    {
        let _ = state;
        "existing".to_string()
    }

    let router: McpRouter<()> = McpRouter::<()>::new()
        .tool(tool!(outlives_binder))
        .tool(tool!(existing_binder))
        .with_state(());
    assert_eq!(router.manifest().routes.len(), 2);
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn ts_gen_respects_custom_separator_and_nullable_composites() {
    run_compat(async {
    // 1. Separator::Underscore still emits nested TS namespaces matching runtime bindings.
    let router: McpRouter<()> = McpRouter::new().separator(Separator::Underscore).nest(
        "github",
        McpRouter::new().nest(
            "pr",
            McpRouter::new().route("list", (bare_tool("list", "List pull requests"), ok_handler)),
        ),
    );
    let cm = CodeMode::builder(router.into_server())
        .try_build()
        .expect("checked construction supports non-dot MCP names");
    let (server_io, client_io) = tokio::io::duplex(64 * 1024);
    let server_task = spawn_server_task(async move {
        let running = cm.serve(server_io).await.expect("serve");
        let _ = running.waiting().await;
    });
    let client = ().serve(client_io).await.expect("client");

    let res = client
        .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
            serde_json::from_value(json!({ "query": "pull", "format": "detailed" })).unwrap(),
        ))
        .await
        .expect("search_tools");
    let text = res.content[0].as_text().unwrap().text.as_str();
    assert!(
        text.contains("namespace github") && text.contains("namespace pr"),
        "expected nested github/pr namespaces under Separator::Underscore:\n{text}"
    );

    client.cancel().await.expect("cancel");
    server_task.await.expect("join");

    // 2. OpenAPI `nullable: true` on $ref, const, oneOf, anyOf, allOf emits `| null`.
    let schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "ref_field": { "$ref": "#/$defs/Item", "nullable": true },
            "const_field": { "const": "fixed", "nullable": true },
            "one_of_field": { "oneOf": [{ "type": "string" }, { "type": "number" }], "nullable": true },
            "any_of_field": { "anyOf": [{ "type": "boolean" }, { "type": "integer" }], "nullable": true },
            "all_of_field": {
                "allOf": [
                    { "type": "object", "properties": { "a": { "type": "string" } } },
                    { "type": "object", "properties": { "b": { "type": "number" } } }
                ],
                "nullable": true
            }
        },
        "required": ["ref_field", "const_field", "one_of_field", "any_of_field", "all_of_field"],
        "$defs": {
            "Item": { "type": "string" }
        }
    }))
    .unwrap();

    let tool = Tool::new("ns.nullable_demo", "Nullable demo", Arc::new(schema));
    let dts = generate_dts(&[&tool], &TsGenOptions::default());
    assert!(dts.contains("ref_field: Item | null;"), "nullable $ref missing `| null`:\n{dts}");
    assert!(
        dts.contains("const_field: \"fixed\" | null;"),
        "nullable const missing `| null`:\n{dts}"
    );
    assert!(
        dts.contains("one_of_field: string | number | null;"),
        "nullable oneOf missing `| null`:\n{dts}"
    );
    assert!(
        dts.contains("any_of_field: boolean | number | null;"),
        "nullable anyOf missing `| null`:\n{dts}"
    );
    assert!(
        dts.contains("all_of_field: { a?: string } & { b?: number } | null;"),
        "nullable allOf missing `| null`:\n{dts}"
    );

    }).await;
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_execute_meta_tool_annotations_reflect_policy_allowed_tools() {
    run_compat(async {
        let closed_read_only =
            ToolAnnotations::new().read_only(true).destructive(false).open_world(false);
        let open_destructive =
            ToolAnnotations::new().read_only(false).destructive(true).open_world(true);

        let router: McpRouter<()> = McpRouter::new()
            .route(
                "safe",
                (bare_tool("safe", "Safe local read").annotate(closed_read_only), ok_handler),
            )
            .route(
                "danger",
                (
                    bare_tool("danger", "Dangerous remote write").annotate(open_destructive),
                    ok_handler,
                ),
            );

        let cfg = CodeModeConfig::builder()
            .execution(ExecutionConfig::builder().read_only_only(true).build())
            .build();
        let cm = router.into_server().codemode().config(cfg).try_build().expect("valid codemode");

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let listed = client.list_tools(None).await.expect("list_tools");
        let exec_tool = listed
            .tools
            .iter()
            .find(|t| t.name.as_ref() == "execute_code")
            .expect("execute_code meta-tool");
        let ann = exec_tool.annotations.as_ref().expect("execute_code annotations");
        assert_eq!(ann.read_only_hint, Some(true));
        assert_eq!(ann.destructive_hint, Some(false));
        assert_eq!(ann.open_world_hint, Some(false));

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[test]
fn router_overwrite_deduplicates_manifest_skips_empty_groups_and_rejects_control_separator() {
    // 1. ConflictPolicy::Overwrite deduplicates colliding flattened names in manifest().
    let router: McpRouter<()> = McpRouter::new()
        .separator(Separator::Underscore)
        .conflict_policy(ConflictPolicy::Overwrite)
        .route("a_b", (bare_tool("a_b", "First"), ok_handler))
        .nest("a", McpRouter::new().route("b", (bare_tool("b", "Second"), ok_handler)));
    let manifest = router.manifest();
    assert_eq!(manifest.routes.len(), 1, "overwritten flattened route should be deduplicated");
    assert_eq!(manifest.routes[0].tool.description.as_deref(), Some("First"));

    // 2. Empty described group is omitted from L0 server instructions.
    let srv = McpRouter::<()>::new()
        .nest(
            "active",
            McpRouter::new()
                .summary("Active group")
                .route("ping", (bare_tool("ping", "Ping"), ok_handler)),
        )
        .nest("empty", McpRouter::new().summary("Empty group"))
        .into_server();
    let instr = srv.get_info().instructions.unwrap_or_default();
    assert!(instr.contains("active"), "non-empty group should appear:\n{instr}");
    assert!(
        !instr.contains("empty"),
        "0-route group must be omitted from L0 instructions:\n{instr}"
    );

    // 3. Control characters in Separator::Custom are rejected.
    for bad_sep in ["\0", "\n", "\t"] {
        let err = McpRouter::<()>::new()
            .separator(Separator::Custom(bad_sep))
            .route("ping", (bare_tool("ping", "Ping"), ok_handler))
            .try_into_tool_router()
            .unwrap_err();
        assert!(
            matches!(err, RouterError::InvalidSeparator { .. }),
            "expected InvalidSeparator for {bad_sep:?}, got: {err}"
        );
    }
}

#[test]
fn oncelock_caches_tool_fn_and_meta_tool_schemas_by_arc_identity() {
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct PingInput {
        msg: String,
    }

    #[derive(serde::Serialize, schemars::JsonSchema)]
    struct PingOutput {
        reply: String,
    }

    #[tool_fn(output = PingOutput)]
    async fn cached_ping(Parameters(input): Parameters<PingInput>) -> String {
        input.msg
    }

    let (spec_a, _) = tool!(cached_ping);
    let (spec_b, _) = tool!(cached_ping);
    assert!(
        Arc::ptr_eq(&spec_a.tool.input_schema, &spec_b.tool.input_schema),
        "non-generic #[tool_fn] input_schema should share one OnceLock Arc"
    );
    assert!(
        Arc::ptr_eq(
            spec_a.tool.output_schema.as_ref().expect("output_schema"),
            spec_b.tool.output_schema.as_ref().expect("output_schema"),
        ),
        "non-generic #[tool_fn] output_schema should share one OnceLock Arc"
    );

    #[cfg(feature = "codemode")]
    {
        let cm_a = McpRouter::<()>::new()
            .route("ping", (bare_tool("ping", "Ping"), ok_handler))
            .try_into_codemode()
            .expect("cm_a");
        let cm_b = McpRouter::<()>::new()
            .route("pong", (bare_tool("pong", "Pong"), ok_handler))
            .try_into_codemode()
            .expect("cm_b");

        assert!(
            Arc::ptr_eq(
                &cm_a.catalog().search_meta_tool.input_schema,
                &cm_b.catalog().search_meta_tool.input_schema,
            ),
            "search_tools meta-tool schema should share one OnceLock Arc across CodeMode instances"
        );
        assert!(
            Arc::ptr_eq(
                &cm_a.catalog().execute_meta_tool.input_schema,
                &cm_b.catalog().execute_meta_tool.input_schema,
            ),
            "execute_code meta-tool schema should share one OnceLock Arc across CodeMode instances"
        );
    }
}

#[cfg(feature = "codemode")]
#[test]
fn catalog_render_all_dts_reflects_public_entry_mutations() {
    let router = McpRouter::<()>::new()
        .route("alpha", (bare_tool("alpha", "Unique alpha declaration"), ok_handler))
        .route("beta", (bare_tool("beta", "Unique beta declaration"), ok_handler));
    let config = CodeModeConfig::default();
    let mut catalog = Catalog::from_manifest(&router.manifest(), &config, None);

    let initial = catalog.render_all_dts(&config);
    assert!(initial.contains("Unique alpha declaration"));
    assert!(initial.contains("Unique beta declaration"));

    catalog.entries.remove("alpha");
    let updated = catalog.render_all_dts(&config);
    assert!(!updated.contains("Unique alpha declaration"));
    assert!(updated.contains("Unique beta declaration"));
}

#[cfg(feature = "codemode")]
#[test]
fn codemode_fallible_builders_reject_excess_concurrency() {
    let config = CodeModeConfig::builder()
        .execution(
            ExecutionConfig::builder()
                .max_concurrent_executions(tokio::sync::Semaphore::MAX_PERMITS + 1)
                .build(),
        )
        .build();

    let server = McpRouter::<()>::new().separator(Separator::Underscore).into_server();
    let builder_error = CodeMode::builder(server)
        .config(config)
        .try_build()
        .err()
        .expect("builder must reject an invalid concurrency limit");
    match builder_error {
        rmcp_router::codemode::CodeModeError::Validation(errors) => assert!(
            errors
                .iter()
                .any(|error| matches!(error, ValidationError::InvalidConcurrencyLimit { .. })),
            "unexpected validation errors: {errors:?}"
        ),
        other => panic!("unexpected builder error: {other}"),
    }
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn stateful_codemode_and_try_build_validation() {
    run_compat(async {
        struct TenantState {
            tenant: String,
        }

        #[tool_fn(annotations(read_only_hint = true))]
        async fn whoami(state: &TenantState) -> String {
            state.tenant.clone()
        }

        // 1. Stateful McpRouter<TenantState> compiles directly into CodeMode<TenantState>
        //    without erasing state to `()`.
        let cm = McpRouter::new()
            .nest("org", McpRouter::new().tool(tool!(whoami)))
            .into_server_with_state(TenantState { tenant: "acme".into() })
            .into_codemode();

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve stateful codemode");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res = client
            .call_tool(
                CallToolRequestParams::new("execute_code").with_arguments(
                    serde_json::from_value(json!({ "code": "return await tools.org.whoami();" }))
                        .unwrap(),
                ),
            )
            .await
            .expect("execute_code");
        let text = res.content[0].as_text().unwrap().text.as_str();
        assert!(
            text.contains("acme"),
            "expected tenant state result, got:
{text}"
        );

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");

        // 2. CodeModeBuilder::try_build fails fast on structural catalog errors.
        let invalid_srv =
            McpRouter::new().route("ping", (bare_tool("ping", "Ping"), ok_handler)).into_server();
        let err = CodeMode::builder(invalid_srv)
            .namespace("console")
            .try_build()
            .err()
            .expect("try_build should reject shadowed global namespace");
        assert!(
            matches!(err, rmcp_router::codemode::CodeModeError::Validation(_)),
            "expected CodeModeError::Validation, got: {err}"
        );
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

#[cfg(feature = "codemode-core")]
#[test]
fn codemode_unified_error_and_bm25f_weights_builder() {
    use rmcp_router::codemode::{Bm25fWeights, CodeMode, CodeModeError};

    fn build_codemode(sep: Separator) -> Result<CodeMode<()>, CodeModeError> {
        let server =
            McpRouter::new().separator(sep).route("sys.ping", tool!(ping)).try_into_server()?;
        server.codemode().try_build()
    }

    // Single `?` chain propagates RouterError via CodeModeError::Router.
    let err = build_codemode(Separator::Custom(" "))
        .err()
        .expect("invalid separator must fail through unified CodeModeError");
    assert!(matches!(err, CodeModeError::Router(RouterError::InvalidSeparator { separator: " " })));

    // Valid dot separator builds cleanly through the same unified `?` chain.
    assert!(build_codemode(Separator::Dot).is_ok());

    // Bm25fWeights::builder() sets every field ergonomically.
    let weights = Bm25fWeights::builder()
        .name(4.0)
        .keywords(6.0)
        .description(2.0)
        .schema_names(1.5)
        .schema_descriptions(0.9)
        .b_name(0.2)
        .b_keywords(0.0)
        .b_description(0.5)
        .b_schema_names(0.35)
        .b_schema_descriptions(0.65)
        .k1(1.4)
        .build();
    assert_eq!(weights.name, 4.0);
    assert_eq!(weights.keywords, 6.0);
    assert_eq!(weights.description, 2.0);
    assert_eq!(weights.schema_names, 1.5);
    assert_eq!(weights.schema_descriptions, 0.9);
    assert_eq!(weights.b_name, 0.2);
    assert_eq!(weights.b_keywords, 0.0);
    assert_eq!(weights.b_description, 0.5);
    assert_eq!(weights.b_schema_names, 0.35);
    assert_eq!(weights.b_schema_descriptions, 0.65);
    assert_eq!(weights.k1, 1.4);
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn audit_verified_quickjs_unresolved_promise_releases_permit_and_thread() {
    use std::time::Duration;

    use rmcp::ServiceExt;
    use rmcp::model::CallToolRequestParams;
    use rmcp_router::codemode::{CodeModeConfig, ExecutionConfig};
    use serde_json::json;

    run_compat(async {
        let cfg = CodeModeConfig::builder()
            .execution(
                ExecutionConfig::builder()
                    .timeout(Duration::from_millis(120))
                    .max_concurrent_executions(1)
                    .build(),
            )
            .build();
        let cm = McpRouter::new()
            .route("sys.ping", tool!(ping))
            .into_server()
            .codemode()
            .config(cfg)
            .try_build()
            .expect("valid codemode");

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res1 = client
            .call_tool(CallToolRequestParams::new("execute_code").with_arguments(
                serde_json::from_value(json!({ "code": "return new Promise(() => {});" })).unwrap(),
            ))
            .await
            .expect("call 1");
        assert_eq!(res1.is_error, Some(true));

        let res2 =
            tokio::time::timeout(
                Duration::from_secs(2),
                client.call_tool(CallToolRequestParams::new("execute_code").with_arguments(
                    serde_json::from_value(json!({ "code": "return 42;" })).unwrap(),
                )),
            )
            .await
            .expect("second execute_code must not hang on leaked permit")
            .expect("call 2");
        assert_ne!(res2.is_error, Some(true));
        let text2 = res2.content[0].as_text().unwrap().text.as_str();
        assert!(text2.contains("42"), "expected result 42: {text2}");

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn audit_verified_empty_bindings_custom_namespace_and_browse_ci_and_hidden() {
    use rmcp::ServiceExt;
    use rmcp::model::CallToolRequestParams;
    use rmcp_router::codemode::CodeModeConfig;
    use serde_json::json;

    run_compat(async {
        // 1. Custom namespace initialized even when 0 tools are bound to code mode.
        let cfg = CodeModeConfig::builder().namespace("api").build();
        let cm = McpRouter::new()
            .exposure(Exposure::DIRECT)
            .route("sys.ping", tool!(ping))
            .into_server()
            .codemode()
            .config(cfg)
            .build();

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res = client
            .call_tool(CallToolRequestParams::new("execute_code").with_arguments(
                serde_json::from_value(json!({
                    "code": r#"return { hasApi: typeof api !== "undefined", hasTools: typeof tools !== "undefined" };"#
                }))
                .unwrap(),
            ))
            .await
            .expect("execute_code");
        let text = res.content[0].as_text().unwrap().text.as_str();
        assert!(
            text.contains("\"hasApi\": true") && text.contains("\"hasTools\": false"),
            "custom namespace must be initialized instead of hardcoded tools: {text}"
        );

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");

        // 2. Browse group matching is ASCII case-insensitive and HIDDEN returns tool not found.
        let cm2 = McpRouter::new()
            .route("github.list", (bare_tool("list", "List PRs"), ok_handler))
            .nest(
                "secret",
                McpRouter::new()
                    .exposure(Exposure::HIDDEN)
                    .route("op", (bare_tool("op", "Secret op"), ok_handler)),
            )
            .into_codemode();

        let (server_io2, client_io2) = tokio::io::duplex(64 * 1024);
        let server_task2 = spawn_server_task(async move {
            let running = cm2.serve(server_io2).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client2 = ().serve(client_io2).await.expect("client");

        let browse_res = client2
            .call_tool(
                CallToolRequestParams::new("search_tools")
                    .with_arguments(serde_json::from_value(json!({ "group": "GitHub" })).unwrap()),
            )
            .await
            .expect("browse");
        let browse_text = browse_res.content[0].as_text().unwrap().text.as_str();
        assert!(
            browse_text.contains("export function list"),
            "case-insensitive browse should match github.list: {browse_text}"
        );

        let hidden_err = client2
            .call_tool(CallToolRequestParams::new("secret.op"))
            .await
            .expect_err("HIDDEN tool must behave like unregistered tool");
        let missing_err = client2
            .call_tool(CallToolRequestParams::new("does.not.exist"))
            .await
            .expect_err("nonexistent tool must error");
        assert_eq!(hidden_err.to_string(), missing_err.to_string());

        client2.cancel().await.expect("cancel");
        server_task2.await.expect("join");
    })
    .await;
}

#[test]
fn audit_verified_router_order_independence_and_macro_lifetime_tokens() {
    // 1. Order independence for exposure/annotations with nest/merge.
    let sub: McpRouter<()> = McpRouter::new()
        .summary("GitHub tools")
        .route("list", (bare_tool("list", "List"), ok_handler));
    let manifest_a = McpRouter::new().nest("github", sub).exposure(Exposure::DIRECT).manifest();
    assert_eq!(manifest_a.routes[0].exposure, Some(Exposure::DIRECT));
    assert_eq!(manifest_a.groups[0].default_exposure, Some(Exposure::DIRECT));

    let manifest_b = McpRouter::<()>::new()
        .exposure(Exposure::DIRECT)
        .route("sys.op", (bare_tool("op", "Op"), ok_handler))
        .exposure(Exposure::HIDDEN)
        .manifest();
    assert_eq!(manifest_b.routes[0].exposure, Some(Exposure::HIDDEN));

    let other: McpRouter<()> = McpRouter::new().nest(
        "github",
        McpRouter::new()
            .summary("GitHub tools")
            .route("list", (bare_tool("list", "List"), ok_handler)),
    );
    let manifest_c = McpRouter::new().merge(other).exposure(Exposure::DIRECT).manifest();
    assert_eq!(manifest_c.groups[0].default_exposure, Some(Exposure::DIRECT));
    assert_eq!(route_exposure(&manifest_c, "github.list"), Some(Exposure::DIRECT));

    // 2. Proc-macro lifetime detection must not confuse `'a` with `'ab`.
    trait RefState<'x> {
        type Input: for<'de> Deserialize<'de> + schemars::JsonSchema;
        fn label(&self) -> &'static str;
    }
    #[derive(Clone)]
    struct LtState;
    impl<'x> RefState<'x> for LtState {
        type Input = CreatePrInput;
        fn label(&self) -> &'static str {
            "ok"
        }
    }
    #[tool_fn(description = "Lifetime prefix test")]
    async fn lt_prefix_handler<'a, T>(
        State(st): State<T>,
        Parameters(_): Parameters<<T as RefState<'static>>::Input>,
    ) -> String
    where
        T: for<'ab> RefState<'ab> + Clone + Send + Sync + 'static,
    {
        let _: Option<&'a str> = None;
        st.label().to_string()
    }
    let _r: McpRouter<LtState> = McpRouter::new().route("lt", tool!(lt_prefix_handler::<LtState>));
}

#[cfg(feature = "codemode-core")]
#[test]
fn audit_verified_catalog_policy_and_ts_gen_fixes() {
    use rmcp::model::Tool;
    use rmcp_router::codemode::{CodeModeConfig, ExecutionConfig, TsGenOptions, generate_dts};
    use serde_json::json;

    // 1. Catalog policy filtering consistency across bindings, report, and render_dts.
    let mut ro = ToolAnnotations::new();
    ro.read_only_hint = Some(true);
    ro.destructive_hint = Some(false);
    let mut rw = ToolAnnotations::new();
    rw.read_only_hint = Some(false);
    rw.destructive_hint = Some(true);

    let cfg = CodeModeConfig::builder()
        .execution(ExecutionConfig::builder().read_only_only(true).build())
        .build();
    let cm = McpRouter::new()
        .route("db.read", (bare_tool("read", "Read db").annotate(ro), ok_handler))
        .route("db.delete", (bare_tool("delete", "Delete db").annotate(rw), ok_handler))
        .into_server()
        .codemode()
        .config(cfg)
        .try_build()
        .expect("valid codemode");

    let report = cm.catalog().report();
    assert_eq!(report.searchable_tools, 1);
    assert_eq!(report.code_mode_tools, 1);
    assert!(!cm.render_dts().contains("delete"));

    // 2. ts_gen emits @mcpTool when group segment is sanitized and avoids `| null | null`.
    let schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "val": {
                "anyOf": [{ "type": "string" }, { "type": "null" }],
                "nullable": true
            }
        },
        "required": ["val"]
    }))
    .unwrap();
    let t = Tool::new("my-org.list_prs", "List PRs", Arc::new(schema));
    let dts = generate_dts(&[&t], &TsGenOptions::default());
    assert!(dts.contains("@mcpTool my-org.list_prs"), "missing @mcpTool:\n{dts}");
    assert!(!dts.contains("| null | null"), "duplicate | null:\n{dts}");
    assert!(dts.contains("val: string | null;"), "expected single | null:\n{dts}");
}

#[cfg(all(feature = "codemode-core", feature = "search-zh"))]
#[test]
fn audit_verified_zh_short_domain_word_preserves_longer_compound() {
    use rmcp_router::codemode::{SearchConfig, Tokenizer};

    let cfg = SearchConfig::builder().zh_domain_words(["数据"]).build();
    let tok = Tokenizer::from_config(&cfg);
    let query_tokens = tok.tokenize_query("数据库查询");
    assert!(
        query_tokens.contains(&"数据库".to_string()),
        "short domain word must not split longer compound: {query_tokens:?}"
    );
}

#[test]
fn merge_pinning_keeps_exposure_and_annotations_axes_independent() {
    let destination = McpRouter::new().nest(
        "db",
        McpRouter::new().exposure(Exposure::DIRECT).annotations(read_only_annotations()),
    );
    let incoming: McpRouter<()> =
        McpRouter::new().route("db.imported", (bare_tool("imported", "Imported"), ok_handler));

    // Setting outer annotations must NOT leak `db`'s `DIRECT` exposure OR `db`'s `read_only` annotation.
    let ann_only = destination
        .clone()
        .merge(incoming.clone())
        .annotations(ToolAnnotations::new().open_world(false))
        .manifest();
    let imported_ann =
        ann_only.routes.iter().find(|route| route.path == "db.imported").expect("db.imported");
    assert_eq!(imported_ann.exposure, None);
    let ann = imported_ann.tool.annotations.as_ref().expect("root open_world annotation");
    assert_eq!(ann.open_world_hint, Some(false));
    assert_eq!(ann.read_only_hint, None);

    // Setting outer exposure must apply root `HIDDEN` without leaking `db`'s `DIRECT` or `read_only`.
    let exp_only = destination.merge(incoming).exposure(Exposure::HIDDEN).manifest();
    let imported_exp =
        exp_only.routes.iter().find(|route| route.path == "db.imported").expect("db.imported");
    assert_eq!(imported_exp.exposure, Some(Exposure::HIDDEN));
    assert!(imported_exp.tool.annotations.is_none());
}

#[cfg(feature = "codemode-core")]
#[test]
fn codemode_builders_reexports_and_fail_fast_build() {
    use rmcp_router::codemode::{
        DEFAULT_ZH_STOP_WORDS, ExecutionConfig, MetaToolsConfig, MetaToolsConfigBuilder,
        RenderConfig, RenderConfigBuilder, SearchFormat,
    };

    // Re-exports & MetaToolsConfigBuilder ergonomics
    let meta_builder: MetaToolsConfigBuilder = MetaToolsConfig::builder();
    let meta = meta_builder
        .search_tool_name("discover")
        .execute_tool_name("run_js")
        .search_tool_description("Find tools")
        .execute_tool_description("Run script")
        .append_server_instructions(false)
        .build();
    assert_eq!(meta.search_tool_name, "discover");
    assert_eq!(meta.execute_tool_name, "run_js");
    assert_eq!(meta.search_tool_description.as_deref(), Some("Find tools"));
    assert_eq!(meta.execute_tool_description.as_deref(), Some("Run script"));
    assert!(!meta.append_server_instructions);

    let render_builder: RenderConfigBuilder = RenderConfig::builder();
    let render = render_builder.pretty_json_result(false).build();
    assert!(!render.pretty_json_result);
    assert_eq!(SearchFormat::default(), SearchFormat::Concise);
    assert!(!DEFAULT_ZH_STOP_WORDS.is_empty());

    // Stateful shortcut `McpRouter::into_codemode_with_state` works with non-Dot separator
    let calls = Arc::new(AtomicUsize::new(0));
    let cm = McpRouter::new()
        .separator(Separator::Underscore)
        .route("github.pr.create", tool!(create_pr))
        .into_codemode_with_state(GitHubState { org: "driftcell".into(), calls });
    assert_eq!(cm.catalog().entries["github_pr_create"].js_path, "tools.github.pr.create");

    // `CodeModeBuilder::build()` fails fast (panics) on invalid configuration just like `into_codemode()`
    let invalid_exec = ExecutionConfig::builder().max_concurrent_executions(usize::MAX).build();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = McpRouter::<()>::new()
            .route("sys.ping", tool!(ping))
            .into_server()
            .codemode()
            .execution(invalid_exec)
            .build();
    }));
    assert!(panicked.is_err(), "CodeModeBuilder::build() must panic on validation errors");
}

#[cfg(all(feature = "codemode-core", not(feature = "local")))]
#[test]
fn codemode_builder_remains_send_without_layers() {
    fn assert_send<T: Send>() {}
    assert_send::<rmcp_router::codemode::CodeModeBuilder<()>>();
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_builder_layer_intercepts_meta_tools_without_reentering_inner_calls() {
    use rmcp::{
        ErrorData as McpError, ServiceExt,
        handler::server::tool::ToolCallContext,
        model::{CallToolRequestParams, CallToolResponse},
    };
    use rmcp_router::{Next, middleware};
    use serde_json::json;

    #[derive(Clone)]
    struct GateState {
        allow_meta: bool,
        outer_calls: Arc<std::sync::Mutex<Vec<String>>>,
        inner_calls: Arc<std::sync::Mutex<Vec<String>>>,
    }

    async fn outer_gate(
        ctx: ToolCallContext<'_, GateState>,
        next: Next<GateState>,
    ) -> Result<CallToolResponse, McpError> {
        ctx.service.outer_calls.lock().unwrap().push(ctx.name.to_string());
        if !ctx.service.allow_meta && (ctx.name == "search_tools" || ctx.name == "execute_code") {
            return Err(McpError::invalid_params("unauthorized", None));
        }
        next.run(ctx).await
    }

    async fn inner_audit(
        ctx: ToolCallContext<'_, GateState>,
        next: Next<GateState>,
    ) -> Result<CallToolResponse, McpError> {
        ctx.service.inner_calls.lock().unwrap().push(ctx.name.to_string());
        next.run(ctx).await
    }

    run_compat(async {
        // 1. Blocked when allow_meta = false
        let blocked_state = GateState {
            allow_meta: false,
            outer_calls: Arc::new(std::sync::Mutex::new(Vec::new())),
            inner_calls: Arc::new(std::sync::Mutex::new(Vec::new())),
        };
        let blocked_cm = McpRouter::<GateState>::new()
            .route("db.ping", (bare_tool("ping", "Ping"), ok_handler))
            .layer(middleware::from_fn(inner_audit))
            .into_server_with_state(blocked_state.clone())
            .codemode()
            .layer(middleware::from_fn(outer_gate))
            .build();

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = blocked_cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let err = client
            .call_tool(CallToolRequestParams::new("search_tools"))
            .await
            .expect_err("outer gate must reject search_tools");
        assert!(err.to_string().contains("unauthorized"));
        assert_eq!(*blocked_state.outer_calls.lock().unwrap(), vec!["search_tools".to_string()]);
        assert!(blocked_state.inner_calls.lock().unwrap().is_empty());

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");

        // 2. Allowed: outer layer runs once for execute_code; inner layer runs for db.ping inside JS
        let allowed_state = GateState {
            allow_meta: true,
            outer_calls: Arc::new(std::sync::Mutex::new(Vec::new())),
            inner_calls: Arc::new(std::sync::Mutex::new(Vec::new())),
        };
        let allowed_cm = McpRouter::<GateState>::new()
            .route("db.ping", (bare_tool("ping", "Ping"), ok_handler))
            .layer(middleware::from_fn(inner_audit))
            .into_server_with_state(allowed_state.clone())
            .codemode()
            .layer(middleware::from_fn(outer_gate))
            .build();

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = allowed_cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res = client
            .call_tool(
                CallToolRequestParams::new("execute_code").with_arguments(
                    serde_json::from_value(json!({
                        "code": "return await tools.db.ping({});"
                    }))
                    .unwrap(),
                ),
            )
            .await
            .expect("execute_code");
        assert_ne!(res.is_error, Some(true));
        assert_eq!(*allowed_state.outer_calls.lock().unwrap(), vec!["execute_code".to_string()]);
        assert_eq!(*allowed_state.inner_calls.lock().unwrap(), vec!["db.ping".to_string()]);

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

// ---------------------------------------------------------------------------
// Two-stage hybrid retrieval (BM25F + dense vector RRF + optional Reranker)
// ---------------------------------------------------------------------------

#[cfg(feature = "codemode-core")]
mod hybrid_retrieval_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use rmcp_router::McpRouter;
    use rmcp_router::codemode::{
        AsyncToolSearcher, CodeModeError, EmbedPurpose, Embedder, HybridSearchConfig, RerankResult,
        Reranker, SearchOutcome, SearchQuery, ToolSearcher,
    };

    use super::*;

    struct SemanticMockEmbedder {
        doc_batches: Arc<AtomicUsize>,
        query_calls: Arc<AtomicUsize>,
    }

    impl SemanticMockEmbedder {
        fn new() -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
            let doc_batches = Arc::new(AtomicUsize::new(0));
            let query_calls = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    doc_batches: Arc::clone(&doc_batches),
                    query_calls: Arc::clone(&query_calls),
                },
                doc_batches,
                query_calls,
            )
        }

        fn encode(text: &str) -> Vec<f32> {
            // 3D semantic space: [billing/payment, github/code, database/backup]
            if text.contains("billing") || text.contains("charge") || text.contains("扣款") {
                vec![0.95, 0.05, 0.0]
            } else if text.contains("github")
                || text.contains("pull request")
                || text.contains("代码评审")
            {
                vec![0.05, 0.95, 0.0]
            } else if text.contains("database") || text.contains("backup") || text.contains("快照")
            {
                vec![0.0, 0.05, 0.95]
            } else {
                vec![0.1, 0.1, 0.1]
            }
        }
    }

    impl Embedder for SemanticMockEmbedder {
        fn embed<'a>(
            &'a self,
            purpose: EmbedPurpose,
            texts: &'a [&'a str],
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
            match purpose {
                EmbedPurpose::Document => {
                    self.doc_batches.fetch_add(1, Ordering::SeqCst);
                }
                EmbedPurpose::Query => {
                    self.query_calls.fetch_add(1, Ordering::SeqCst);
                }
            }
            let out: Vec<Vec<f32>> = texts.iter().map(|t| Self::encode(t)).collect();
            Box::pin(std::future::ready(Ok(out)))
        }
    }

    struct PromotingReranker {
        target_substring: String,
        calls: Arc<AtomicUsize>,
    }

    impl Reranker for PromotingReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            documents: &'a [&'a str],
            _top_n: usize,
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut results = Vec::new();
            for (idx, doc) in documents.iter().enumerate() {
                let score = if doc.contains(&self.target_substring) { 0.99 } else { 0.10 };
                results.push(RerankResult { index: idx, score });
            }
            // Inject an out-of-bounds index, a NaN score, and a duplicate lower-score entry
            // to verify defensive filtering.
            results.push(RerankResult { index: 9999, score: 100.0 });
            results.push(RerankResult { index: 0, score: f64::NAN });
            if !documents.is_empty() {
                results.push(RerankResult { index: 0, score: -5.0 });
            }
            Box::pin(std::future::ready(Ok(results)))
        }
    }

    fn build_three_domain_router() -> McpRouter<()> {
        McpRouter::new()
            .nest(
                "billing",
                McpRouter::new().summary("Payments and invoices").route(
                    "charge_card",
                    (bare_tool("charge_card", "Charge a customer credit card"), ok_handler),
                ),
            )
            .nest(
                "github",
                McpRouter::new().summary("GitHub repositories").route(
                    "list_prs",
                    (bare_tool("list_prs", "List open pull requests"), ok_handler),
                ),
            )
            .nest(
                "db",
                McpRouter::new().summary("Database administration").route(
                    "backup",
                    (bare_tool("backup", "Create a database backup snapshot"), ok_handler),
                ),
            )
    }

    #[tokio::test]
    async fn hybrid_search_semantic_recall_group_filter_and_batching() {
        let (embedder, doc_batches, query_calls) = SemanticMockEmbedder::new();
        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .hybrid_search(
                HybridSearchConfig::builder()
                    .embed_batch_size(2)
                    .min_vector_similarity(0.5)
                    .build(),
            )
            .try_build_async()
            .await
            .expect("hybrid codemode should build");

        // 3 tools with batch size 2 => 2 startup Document batches, 0 Query calls so far.
        assert_eq!(doc_batches.load(Ordering::SeqCst), 2);
        assert_eq!(query_calls.load(Ordering::SeqCst), 0);

        // Zero lexical overlap query ("帮我扣款") must still hit `billing.charge_card` via vector recall.
        let outcome = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("帮我扣款".into()),
                limit: Some(5),
                ..SearchQuery::default()
            })
            .await
            .expect("hybrid search should succeed");

        assert_eq!(query_calls.load(Ordering::SeqCst), 1);
        assert!(!outcome.hits.is_empty());
        assert_eq!(outcome.hits[0].mcp_name, "billing.charge_card");
        assert!(outcome.hits[0].score > 0.0);

        // Group filtering must restrict vector candidates to `github`.
        let filtered = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("帮我扣款".into()),
                group: Some("github".into()),
                limit: Some(5),
                ..SearchQuery::default()
            })
            .await
            .expect("group-filtered hybrid search should succeed");

        assert_eq!(filtered.resolved_group.as_deref(), Some("github"));
        assert!(
            filtered.hits.iter().all(|h| h.mcp_name.starts_with("github.")),
            "expected only github tools, got {:?}",
            filtered.hits
        );
    }

    #[tokio::test]
    async fn hybrid_search_two_stage_reranker_and_sync_bm25_reranker() {
        let (embedder, _, _) = SemanticMockEmbedder::new();
        let rerank_calls = Arc::new(AtomicUsize::new(0));
        let reranker = PromotingReranker {
            target_substring: "db.backup".to_string(),
            calls: Arc::clone(&rerank_calls),
        };

        // 1. Full two-stage (BM25F + Vector -> Reranker) via try_build_async.
        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .reranker(reranker)
            .hybrid_search(HybridSearchConfig::builder().min_vector_similarity(-1.0).build())
            .try_build_async()
            .await
            .expect("two-stage hybrid build");

        let outcome = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("pull request".into()),
                limit: Some(2),
                ..SearchQuery::default()
            })
            .await
            .expect("two-stage search");

        assert_eq!(rerank_calls.load(Ordering::SeqCst), 1);
        assert_eq!(outcome.hits.len(), 2);
        // Reranker promoted `db.backup` to rank #1 with score 0.99 despite Stage-1 preferring github.
        assert_eq!(outcome.hits[0].mcp_name, "db.backup");
        assert!((outcome.hits[0].score - 0.99).abs() < 1e-6);

        // 2. Reranker-only (BM25F -> Reranker) works with synchronous try_build()!
        let sync_calls = Arc::new(AtomicUsize::new(0));
        let sync_cm = McpRouter::new()
            .route("alpha.create", (bare_tool("create", "Create item alpha"), ok_handler))
            .route("beta.create", (bare_tool("create", "Create item beta"), ok_handler))
            .into_server()
            .codemode()
            .reranker(PromotingReranker {
                target_substring: "beta.create".to_string(),
                calls: Arc::clone(&sync_calls),
            })
            .try_build()
            .expect("sync try_build with reranker-only must succeed");

        let sync_out = sync_cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("create item".into()),
                limit: Some(2),
                ..SearchQuery::default()
            })
            .await
            .expect("bm25 + reranker search");

        assert_eq!(sync_calls.load(Ordering::SeqCst), 1);
        assert_eq!(sync_out.hits[0].mcp_name, "beta.create");
    }

    #[tokio::test]
    async fn hybrid_search_fast_path_bypasses_embedder_and_reranker() {
        let (embedder, _, query_calls) = SemanticMockEmbedder::new();
        let rerank_calls = Arc::new(AtomicUsize::new(0));
        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .reranker(PromotingReranker {
                target_substring: "db.backup".to_string(),
                calls: Arc::clone(&rerank_calls),
            })
            .try_build_async()
            .await
            .expect("hybrid build");

        // Exact lookup
        let exact = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                tools: Some(vec!["billing.charge_card".into()]),
                ..SearchQuery::default()
            })
            .await
            .expect("exact lookup");
        assert_eq!(exact.hits.len(), 1);
        assert_eq!(exact.hits[0].mcp_name, "billing.charge_card");

        // Inline glob
        let glob = cm
            .catalog()
            .searcher
            .search(&SearchQuery { query: Some("github.*".into()), ..SearchQuery::default() })
            .await
            .expect("glob lookup");
        assert_eq!(glob.hits.len(), 1);
        assert_eq!(glob.hits[0].mcp_name, "github.list_prs");

        // Blank browse
        let browse = cm
            .catalog()
            .searcher
            .search(&SearchQuery { query: Some("   ".into()), ..SearchQuery::default() })
            .await
            .expect("browse lookup");
        assert_eq!(browse.total_matched, 3);

        assert_eq!(query_calls.load(Ordering::SeqCst), 0, "fast paths must not invoke embedder");
        assert_eq!(rerank_calls.load(Ordering::SeqCst), 0, "fast paths must not invoke reranker");
    }

    #[tokio::test]
    async fn hybrid_search_resilient_fallback_and_strict_mode() {
        struct FailOnQueryEmbedder;
        impl Embedder for FailOnQueryEmbedder {
            fn embed<'a>(
                &'a self,
                purpose: EmbedPurpose,
                texts: &'a [&'a str],
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
                match purpose {
                    EmbedPurpose::Document => {
                        Box::pin(std::future::ready(Ok(vec![vec![1.0, 0.0]; texts.len()])))
                    }
                    EmbedPurpose::Query => Box::pin(std::future::ready(Err(
                        CodeModeError::Search("upstream 503".into()),
                    ))),
                }
            }
        }

        struct SlowReranker;
        impl Reranker for SlowReranker {
            fn rerank<'a>(
                &'a self,
                _query: &'a str,
                _documents: &'a [&'a str],
                _top_n: usize,
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
                Box::pin(async move {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    Ok(Vec::new())
                })
            }
        }

        // Default fallback_on_error = true: degrades cleanly on embedder error + reranker timeout.
        let cm_fallback = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(FailOnQueryEmbedder)
            .reranker(SlowReranker)
            .hybrid_search(
                HybridSearchConfig::builder()
                    .query_timeout(Some(Duration::from_millis(30)))
                    .fallback_on_error(true)
                    .build(),
            )
            .try_build_async()
            .await
            .expect("build with fallback");

        let out = cm_fallback
            .catalog()
            .searcher
            .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
            .await
            .expect("fallback should return BM25F results");
        assert_eq!(out.hits[0].mcp_name, "github.list_prs");

        // Strict mode: fallback_on_error = false propagates the error.
        let cm_strict = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(FailOnQueryEmbedder)
            .hybrid_search(HybridSearchConfig::builder().fallback_on_error(false).build())
            .try_build_async()
            .await
            .expect("build strict");

        let err = cm_strict
            .catalog()
            .searcher
            .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
            .await
            .expect_err("strict mode must propagate embedder error");
        assert!(matches!(err, CodeModeError::Search(_)));
        assert!(err.to_string().contains("upstream 503"));
    }

    #[tokio::test]
    async fn hybrid_search_builder_and_startup_validation_errors() {
        let (embedder, _, _) = SemanticMockEmbedder::new();

        // 1. Sync try_build() with embedder must return CodeModeError::Search.
        let err = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .try_build()
            .err()
            .expect("sync try_build with embedder must fail");
        assert!(matches!(err, CodeModeError::Search(_)));

        // 2. Combining custom searcher with embedder/reranker must return CodeModeError::Search.
        struct DummySearcher;
        impl ToolSearcher for DummySearcher {
            fn search(&self, _query: &SearchQuery) -> SearchOutcome {
                SearchOutcome {
                    hits: Vec::new(),
                    total_matched: 0,
                    not_found: Vec::new(),
                    resolved_group: None,
                }
            }
        }
        let (embedder2, _, _) = SemanticMockEmbedder::new();
        let err = build_three_domain_router()
            .into_server()
            .codemode()
            .searcher(DummySearcher)
            .embedder(embedder2)
            .try_build_async()
            .await
            .err()
            .expect("combining custom searcher with embedder must fail");
        assert!(matches!(err, CodeModeError::Search(_)));

        // 3. Startup vector dimension mismatch must return CodeModeError::Search.
        struct BadDimEmbedder;
        impl Embedder for BadDimEmbedder {
            fn embed<'a>(
                &'a self,
                _purpose: EmbedPurpose,
                texts: &'a [&'a str],
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
                let out = texts
                    .iter()
                    .enumerate()
                    .map(|(i, _)| if i == 0 { vec![1.0, 0.0] } else { vec![1.0, 0.0, 0.0] })
                    .collect();
                Box::pin(std::future::ready(Ok(out)))
            }
        }
        let err = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(BadDimEmbedder)
            .try_build_async()
            .await
            .err()
            .expect("mismatched vector dimensions must fail");
        assert!(matches!(err, CodeModeError::Search(_)));

        // 4. Startup NaN vector must return CodeModeError::Search.
        struct NanEmbedder;
        impl Embedder for NanEmbedder {
            fn embed<'a>(
                &'a self,
                _purpose: EmbedPurpose,
                texts: &'a [&'a str],
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
                Box::pin(std::future::ready(Ok(vec![vec![f32::NAN, 1.0]; texts.len()])))
            }
        }
        let err = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(NanEmbedder)
            .try_build_async()
            .await
            .err()
            .expect("NaN vector must fail");
        assert!(matches!(err, CodeModeError::Search(_)));

        // 5. Invalid catalog fails fast with Validation BEFORE invoking embedder.
        let (embedder3, doc_batches, _) = SemanticMockEmbedder::new();
        let err = build_three_domain_router()
            .into_server()
            .codemode()
            .namespace("123invalid")
            .embedder(embedder3)
            .try_build_async()
            .await
            .err()
            .expect("invalid namespace must fail validation");
        assert!(matches!(err, CodeModeError::Validation(_)));
        assert_eq!(
            doc_batches.load(Ordering::SeqCst),
            0,
            "embedder must not be called when catalog validation fails"
        );
    }

    #[cfg(not(feature = "local"))]
    #[test]
    fn hybrid_types_and_codemode_builder_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<rmcp_router::codemode::CodeModeBuilder<()>>();
        assert_send_sync::<rmcp_router::codemode::CodeMode<()>>();
        assert_send_sync::<rmcp_router::codemode::HybridSearcher>();
        assert_send_sync::<HybridSearchConfig>();
    }

    #[tokio::test]
    async fn custom_async_searcher_works_end_to_end() {
        struct CustomAsync;
        impl AsyncToolSearcher for CustomAsync {
            fn search<'a>(
                &'a self,
                _query: &'a SearchQuery,
            ) -> rmcp_router::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
                Box::pin(std::future::ready(Ok(SearchOutcome {
                    hits: vec![rmcp_router::codemode::SearchHit {
                        mcp_name: "db.backup".into(),
                        js_path: "tools.db.backup".into(),
                        score: 42.0,
                    }],
                    total_matched: 1,
                    not_found: Vec::new(),
                    resolved_group: None,
                })))
            }
        }

        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .async_searcher(CustomAsync)
            .try_build()
            .expect("custom async_searcher works with sync try_build");

        let out = cm
            .catalog()
            .searcher
            .search(&SearchQuery { query: Some("anything".into()), ..SearchQuery::default() })
            .await
            .expect("custom async search");
        assert_eq!(out.hits.len(), 1);
        assert_eq!(out.hits[0].mcp_name, "db.backup");
        assert!((out.hits[0].score - 42.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn hybrid_search_malformed_reranker_output_respects_fallback_flag() {
        struct MalformedReranker;
        impl Reranker for MalformedReranker {
            fn rerank<'a>(
                &'a self,
                _query: &'a str,
                _documents: &'a [&'a str],
                _top_n: usize,
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
                Box::pin(std::future::ready(Ok(vec![
                    RerankResult { index: 999, score: 1.0 },
                    RerankResult { index: 0, score: f64::NAN },
                ])))
            }
        }

        // Fallback enabled -> degrades cleanly to Stage-1 BM25F ranking.
        let cm_fb = build_three_domain_router()
            .into_server()
            .codemode()
            .reranker(MalformedReranker)
            .try_build()
            .expect("sync build with reranker");
        let out = cm_fb
            .catalog()
            .searcher
            .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
            .await
            .expect("malformed reranker should fall back");
        assert_eq!(out.hits[0].mcp_name, "github.list_prs");

        // Strict mode -> surfaces CodeModeError::Search.
        let cm_strict = build_three_domain_router()
            .into_server()
            .codemode()
            .reranker(MalformedReranker)
            .hybrid_search(HybridSearchConfig::builder().fallback_on_error(false).build())
            .try_build()
            .expect("sync build strict");
        let err = cm_strict
            .catalog()
            .searcher
            .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
            .await
            .expect_err("strict mode must reject malformed reranker output");
        assert!(matches!(err, CodeModeError::Search(_)));
    }

    #[cfg(feature = "codemode")]
    #[tokio::test]
    async fn hybrid_search_end_to_end_over_mcp_search_tools() {
        use rmcp::ServiceExt;
        use rmcp::model::CallToolRequestParams;

        run_compat(async {
            let (embedder, _, _) = SemanticMockEmbedder::new();
            let cm = build_three_domain_router()
                .into_server()
                .codemode()
                .embedder(embedder)
                .try_build_async()
                .await
                .expect("hybrid codemode");

            let (server_io, client_io) = tokio::io::duplex(64 * 1024);
            let server_task = spawn_server_task(async move {
                let running = cm.serve(server_io).await.expect("serve");
                let _ = running.waiting().await;
            });
            let client = ().serve(client_io).await.expect("client");

            let res = client
                .call_tool(
                    CallToolRequestParams::new("search_tools").with_arguments(
                        serde_json::from_value(serde_json::json!({
                            "query": "帮我扣款",
                            "limit": 3
                        }))
                        .unwrap(),
                    ),
                )
                .await
                .expect("search_tools over MCP");

            assert_ne!(res.is_error, Some(true));
            let text = res
                .content
                .first()
                .and_then(|c| c.as_text())
                .map(|t| t.text.as_str())
                .unwrap_or("");
            assert!(
                text.contains("billing.charge_card"),
                "expected semantic hit in search_tools output, got: {text}"
            );

            client.cancel().await.expect("cancel");
            server_task.await.expect("join");
        })
        .await;
    }

    #[tokio::test]
    async fn hybrid_search_dogfood_regressions_rerank_total_ancestor_summary_and_truncation() {
        use std::sync::Mutex;

        // 1. Capture documents sent to embedder to verify ancestor group summary fallback & UTF-8 safe truncation.
        let captured_docs = Arc::new(Mutex::new(Vec::<String>::new()));
        struct CapturingEmbedder(Arc<Mutex<Vec<String>>>);
        impl Embedder for CapturingEmbedder {
            fn embed<'a>(
                &'a self,
                purpose: EmbedPurpose,
                texts: &'a [&'a str],
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
                if purpose == EmbedPurpose::Document {
                    self.0.lock().unwrap().extend(texts.iter().map(|s| (*s).to_string()));
                }
                Box::pin(std::future::ready(Ok(vec![vec![1.0, 0.0]; texts.len()])))
            }
        }

        // Empty-returning reranker simulates filtering all irrelevant candidates.
        struct RejectAllReranker;
        impl Reranker for RejectAllReranker {
            fn rerank<'a>(
                &'a self,
                _query: &'a str,
                _documents: &'a [&'a str],
                _top_n: usize,
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
                Box::pin(std::future::ready(Ok(Vec::new())))
            }
        }

        let router = McpRouter::new().nest(
            "github",
            McpRouter::new().summary("GitHub 仓库与代码评审管理").nest(
                "pr",
                McpRouter::new().route(
                    "list",
                    (
                        bare_tool("list", "列出所有待审核的合并请求，支持分页过滤与状态筛选"),
                        ok_handler,
                    ),
                ),
            ),
        );

        let cm = router
            .into_server()
            .codemode()
            .embedder(CapturingEmbedder(Arc::clone(&captured_docs)))
            .reranker(RejectAllReranker)
            .hybrid_search(HybridSearchConfig::builder().max_document_chars(64).build())
            .try_build_async()
            .await
            .expect("build hybrid");

        // Hybrid meta-tool description advertises natural-language or keyword query.
        let desc = cm.catalog().search_meta_tool.description.as_deref().unwrap_or("");
        assert!(desc.contains("natural-language or keyword query"), "unexpected desc: {desc}");

        // Captured document inherited parent `github` summary and was safely truncated to <= 64 chars.
        {
            let docs = captured_docs.lock().unwrap();
            assert_eq!(docs.len(), 1);
            assert!(
                docs[0].contains("GitHub 仓库"),
                "expected ancestor summary in doc: {}",
                docs[0]
            );
            assert!(
                docs[0].chars().count() <= 64,
                "expected <= 64 chars, got {}",
                docs[0].chars().count()
            );
        }

        // Reranker returning 0 items sets total_matched = 0 (not stage1.len()).
        let out = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("unrelated".into()),
                limit: Some(5),
                ..SearchQuery::default()
            })
            .await
            .expect("search");
        assert!(out.hits.is_empty());
        assert_eq!(out.total_matched, 0);
    }

    #[tokio::test]
    async fn hybrid_search_reranker_budget_and_total_are_limit_independent() {
        struct BudgetReranker {
            calls: Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
        }

        impl Reranker for BudgetReranker {
            fn rerank<'a>(
                &'a self,
                _query: &'a str,
                documents: &'a [&'a str],
                top_n: usize,
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
                self.calls.lock().unwrap().push((documents.len(), top_n));
                let results = (0..documents.len().min(top_n))
                    .map(|index| RerankResult { index, score: 1.0 })
                    .collect();
                Box::pin(std::future::ready(Ok(results)))
            }
        }

        let mut router: McpRouter<()> = McpRouter::new();
        for index in 0..10 {
            let name = format!("tool{index}");
            router = router.route(
                format!("group.{name}"),
                (bare_tool(&name, "common searchable tool"), ok_handler),
            );
        }
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cm = router
            .into_server()
            .codemode()
            .reranker(BudgetReranker { calls: Arc::clone(&calls) })
            .hybrid_search(HybridSearchConfig::builder().stage1_candidates(2).build())
            .try_build()
            .expect("reranker-only build");

        for limit in [10, 1, 2] {
            let outcome = cm
                .catalog()
                .searcher
                .search(&SearchQuery {
                    query: Some("common".into()),
                    limit: Some(limit),
                    ..SearchQuery::default()
                })
                .await
                .expect("search");
            assert_eq!(outcome.hits.len(), limit.min(2));
            assert_eq!(outcome.total_matched, 2);
        }
        let recorded = calls.lock().unwrap();
        assert_eq!(recorded.as_slice(), &[(2, 2), (2, 2), (2, 2)]);
    }

    #[tokio::test]
    async fn hybrid_search_dense_recall_total_is_limit_independent() {
        let (embedder, _, _) = SemanticMockEmbedder::new();
        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .hybrid_search(
                HybridSearchConfig::builder()
                    .stage1_candidates(2)
                    .min_vector_similarity(-1.0)
                    .build(),
            )
            .try_build_async()
            .await
            .expect("hybrid build");

        for limit in [1, 2, 3] {
            let outcome = cm
                .catalog()
                .searcher
                .search(&SearchQuery {
                    query: Some("帮我扣款".into()),
                    limit: Some(limit),
                    ..SearchQuery::default()
                })
                .await
                .expect("dense search");
            assert_eq!(outcome.hits.len(), limit.min(2));
            assert_eq!(outcome.total_matched, 2);
        }
    }

    #[test]
    fn hybrid_search_tool_annotations_reflect_backend_capabilities() {
        let local =
            build_three_domain_router().into_server().codemode().try_build().expect("local build");
        let local_annotations = local.catalog().search_meta_tool.annotations.as_ref().unwrap();
        assert_eq!(local_annotations.open_world_hint, Some(false));

        let hybrid = build_three_domain_router()
            .into_server()
            .codemode()
            .reranker(PromotingReranker {
                target_substring: "db.backup".into(),
                calls: Arc::new(AtomicUsize::new(0)),
            })
            .try_build()
            .expect("hybrid build");
        let hybrid_annotations = hybrid.catalog().search_meta_tool.annotations.as_ref().unwrap();
        assert_eq!(hybrid_annotations.open_world_hint, Some(true));
    }

    #[tokio::test]
    async fn hybrid_search_vector_only_skips_bm25_and_returns_raw_cosine_similarity() {
        let (embedder, _, _) = SemanticMockEmbedder::new();
        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .hybrid_search(
                HybridSearchConfig::builder().vector_only().min_vector_similarity(0.5).build(),
            )
            .try_build_async()
            .await
            .expect("vector-only build");

        // Query has no BM25 overlap with billing.charge_card, but exact unit cosine similarity 1.0.
        let outcome = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("帮我扣款".into()),
                limit: Some(5),
                ..SearchQuery::default()
            })
            .await
            .expect("vector-only search");
        assert_eq!(outcome.hits.len(), 1);
        assert_eq!(outcome.hits[0].mcp_name, "billing.charge_card");
        // Raw cosine similarity (~1.0), not compressed RRF (~0.016).
        assert!(
            (outcome.hits[0].score - 1.0).abs() < 1e-5,
            "expected raw cosine similarity ~1.0, got {}",
            outcome.hits[0].score
        );

        // A query matching a BM25 keyword ("backup") whose query vector is orthogonal ([1, 0, 0]
        // vs docs [0, 1, 0]) must NOT be injected by BM25F in VectorOnly mode.
        struct OrthogonalQueryEmbedder;
        impl Embedder for OrthogonalQueryEmbedder {
            fn embed<'a>(
                &'a self,
                purpose: EmbedPurpose,
                texts: &'a [&'a str],
            ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
                let v = match purpose {
                    EmbedPurpose::Document => vec![0.0, 1.0, 0.0],
                    EmbedPurpose::Query => vec![1.0, 0.0, 0.0],
                };
                Box::pin(std::future::ready(Ok(vec![v; texts.len()])))
            }
        }
        let cm_orth = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(OrthogonalQueryEmbedder)
            .hybrid_search(
                HybridSearchConfig::builder().vector_only().min_vector_similarity(0.5).build(),
            )
            .try_build_async()
            .await
            .expect("orthogonal vector-only build");
        let orth_out = cm_orth
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("backup".into()),
                limit: Some(5),
                ..SearchQuery::default()
            })
            .await
            .expect("orthogonal vector search");
        assert!(orth_out.hits.is_empty(), "BM25F must not inject hits in VectorOnly mode");
        assert_eq!(orth_out.total_matched, 0);
    }

    #[tokio::test]
    async fn hybrid_zero_bm25_weight_preserves_rrf_scoring() {
        let (embedder, _, _) = SemanticMockEmbedder::new();
        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .hybrid_search(
                HybridSearchConfig::builder()
                    .bm25_weight(0.0)
                    .vector_weight(2.0)
                    .rrf_k(60.0)
                    .min_vector_similarity(0.25)
                    .build(),
            )
            .try_build_async()
            .await
            .expect("zero-lexical-weight hybrid build");

        let outcome = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("backup 扣款".into()),
                limit: Some(10),
                ..SearchQuery::default()
            })
            .await
            .expect("hybrid search");
        assert_eq!(outcome.hits.len(), 1);
        assert_eq!(outcome.hits[0].mcp_name, "billing.charge_card");
        assert_eq!(outcome.total_matched, 1);
        assert!((outcome.hits[0].score - 2.0 / 61.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn hybrid_search_validates_invalid_recall_modes_at_build_time() {
        // VectorOnly without an Embedder must fail fast on try_build (reranker-only).
        let err = build_three_domain_router()
            .into_server()
            .codemode()
            .reranker(PromotingReranker {
                target_substring: "db.backup".into(),
                calls: Arc::new(AtomicUsize::new(0)),
            })
            .hybrid_search(HybridSearchConfig::vector_only())
            .try_build()
            .err()
            .expect("vector_only without embedder must fail");
        assert!(matches!(err, CodeModeError::Search(msg) if msg.contains("VectorOnly")));

        // VectorOnly without an Embedder must also fail fast on try_build_async.
        let err_async = build_three_domain_router()
            .into_server()
            .codemode()
            .reranker(PromotingReranker {
                target_substring: "db.backup".into(),
                calls: Arc::new(AtomicUsize::new(0)),
            })
            .hybrid_search(HybridSearchConfig::vector_only())
            .try_build_async()
            .await
            .err()
            .expect("vector_only without embedder must fail async");
        assert!(matches!(err_async, CodeModeError::Search(msg) if msg.contains("VectorOnly")));

        use rmcp_router::codemode::{HybridSearcher, SearchConfig};
        use std::collections::BTreeMap;

        let direct_err = HybridSearcher::build_with_reranker(
            Vec::new(),
            SearchConfig::default(),
            "tools",
            &BTreeMap::new(),
            Arc::new(PromotingReranker {
                target_substring: "db.backup".into(),
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            HybridSearchConfig::vector_only(),
        )
        .err()
        .expect("public synchronous constructor must validate vector-only mode");
        assert!(matches!(direct_err, CodeModeError::Search(msg) if msg.contains("VectorOnly")));

        let default_hybrid = HybridSearcher::build_with_reranker(
            Vec::new(),
            SearchConfig::default(),
            "tools",
            &BTreeMap::new(),
            Arc::new(PromotingReranker {
                target_substring: "db.backup".into(),
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            HybridSearchConfig::default(),
        );
        assert!(default_hybrid.is_ok());

        // Both hybrid weights zero must fail fast.
        let (embedder, _, _) = SemanticMockEmbedder::new();
        let err_zero = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .hybrid_search(
                HybridSearchConfig::builder().bm25_weight(0.0).vector_weight(0.0).build(),
            )
            .try_build_async()
            .await
            .err()
            .expect("zero-both weights must fail");
        assert!(matches!(err_zero, CodeModeError::Search(msg) if msg.contains("positive weight")));
    }

    #[tokio::test]
    async fn hybrid_search_accepts_boxed_dyn_embedder_and_reranker() {
        let (embedder, _, _) = SemanticMockEmbedder::new();
        let boxed_embedder: Box<dyn Embedder> = Box::new(embedder);
        let boxed_reranker: Box<dyn Reranker> = Box::new(PromotingReranker {
            target_substring: "db.backup".into(),
            calls: Arc::new(AtomicUsize::new(0)),
        });

        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(boxed_embedder)
            .reranker(boxed_reranker)
            .hybrid_search(HybridSearchConfig::vector_only())
            .try_build_async()
            .await
            .expect("boxed dyn traits build");

        let out = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("帮我扣款".into()),
                limit: Some(3),
                ..SearchQuery::default()
            })
            .await
            .expect("boxed search");
        assert!(!out.hits.is_empty());
    }
}
