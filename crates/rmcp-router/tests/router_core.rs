#[expect(dead_code)]
mod common;

use common::*;
use rmcp::ServerHandler;
use rmcp::handler::server::{router::tool::ToolRoute, tool::ToolCallContext};
use rmcp::model::{Implementation, ToolAnnotations};
use rmcp::tool_router as rmcp_tool_router;
use rmcp_router::{ConflictPolicy, Exposure, McpRouter, RouterError, Separator, tool};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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
