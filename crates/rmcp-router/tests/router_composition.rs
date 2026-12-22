#[expect(dead_code)]
mod common;

use common::*;
use rmcp::ServerHandler;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::ToolAnnotations;
use rmcp::schemars;
use rmcp_router::{
    ConflictPolicy, Exposure, McpRouter, RouterError, Separator, State, tool, tool_fn,
};
use serde::Deserialize;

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
fn router_overwrite_deduplicates_manifest_skips_empty_groups_and_rejects_control_separator() {
    // 1. ConflictPolicy::Overwrite deduplicates colliding flattened names in manifest().
    // The later nested route ("Second") wins over the earlier direct route ("First").
    let router: McpRouter<()> = McpRouter::new()
        .separator(Separator::Underscore)
        .conflict_policy(ConflictPolicy::Overwrite)
        .route("a_b", (bare_tool("a_b", "First"), ok_handler))
        .nest("a", McpRouter::new().route("b", (bare_tool("b", "Second"), ok_handler)));
    let manifest = router.manifest();
    assert_eq!(manifest.routes.len(), 1, "overwritten flattened route should be deduplicated");
    assert_eq!(manifest.routes[0].tool.description.as_deref(), Some("Second"));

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

async fn serve_and_call(server: rmcp_router::McpServer<()>, names: &[&str]) -> Vec<String> {
    use rmcp::{ServiceExt, model::CallToolRequestParams};

    let (server_io, client_io) = tokio::io::duplex(4096);
    let server_task = spawn_server_task(async move {
        let running = server.serve(server_io).await.expect("server serve");
        let _ = running.waiting().await;
    });
    let client = ().serve(client_io).await.expect("client serve");
    let mut outputs = Vec::new();
    for name in names {
        let res = client
            .call_tool(CallToolRequestParams::new((*name).to_string()))
            .await
            .expect("call_tool");
        outputs.push(format!("{res:?}"));
    }
    let _ = client.cancel().await;
    server_task.abort();
    outputs
}

fn tagged_tool(desc: &str, read_only: bool) -> rmcp::model::Tool {
    bare_tool("ignored", desc).annotate(ToolAnnotations::new().read_only(read_only))
}

#[tokio::test]
async fn overwrite_route_collisions_follow_registration_order() {
    type RouteCase = (McpRouter<()>, &'static str, Vec<String>, bool, &'static str);

    run_compat(async {
        let cases: Vec<RouteCase> = vec![
            (
                McpRouter::new()
                    .separator(Separator::Underscore)
                    .conflict_policy(ConflictPolicy::Overwrite)
                    .route(
                        "a_b",
                        (tagged_tool("first_registered", false), || async {
                            "route_a_b".to_string()
                        }),
                    )
                    .route(
                        "a.b",
                        (tagged_tool("second_registered", true), || async {
                            "route_a.b".to_string()
                        }),
                    ),
                "second_registered",
                vec!["a".to_string(), "b".to_string()],
                true,
                "route_a.b",
            ),
            (
                McpRouter::new()
                    .separator(Separator::Underscore)
                    .conflict_policy(ConflictPolicy::Overwrite)
                    .route(
                        "a.b",
                        (tagged_tool("second_registered", true), || async {
                            "route_a.b".to_string()
                        }),
                    )
                    .route(
                        "a_b",
                        (tagged_tool("first_registered", false), || async {
                            "route_a_b".to_string()
                        }),
                    ),
                "first_registered",
                vec!["a_b".to_string()],
                false,
                "route_a_b",
            ),
            (
                McpRouter::new()
                    .separator(Separator::Underscore)
                    .conflict_policy(ConflictPolicy::Overwrite)
                    .route(
                        "a_b",
                        (tagged_tool("direct_a_b", false), || async { "direct_a_b".to_string() }),
                    )
                    .nest(
                        "a",
                        McpRouter::new().route(
                            "b",
                            (tagged_tool("nested_b", true), || async { "nested_b".to_string() }),
                        ),
                    ),
                "nested_b",
                vec!["a".to_string(), "b".to_string()],
                true,
                "nested_b",
            ),
            (
                McpRouter::new()
                    .separator(Separator::Underscore)
                    .conflict_policy(ConflictPolicy::Overwrite)
                    .nest(
                        "a",
                        McpRouter::new().route(
                            "b",
                            (tagged_tool("nested_b", true), || async { "nested_b".to_string() }),
                        ),
                    )
                    .route(
                        "a_b",
                        (tagged_tool("direct_a_b", false), || async { "direct_a_b".to_string() }),
                    ),
                "direct_a_b",
                vec!["a_b".to_string()],
                false,
                "direct_a_b",
            ),
        ];

        for (router, expected_desc, expected_segments, expected_read_only, expected_marker) in cases
        {
            let manifest = router.manifest();
            assert_eq!(manifest.routes.len(), 1, "flattened collision must be deduplicated");
            let info = &manifest.routes[0];
            assert_eq!(info.path, "a_b");
            assert_eq!(info.segments, expected_segments);
            assert_eq!(info.tool.description.as_deref(), Some(expected_desc));
            assert_eq!(
                info.tool.annotations.as_ref().and_then(|ann| ann.read_only_hint),
                Some(expected_read_only),
            );

            let tool_router = router.clone().into_tool_router();
            let compiled_tool = tool_router.get("a_b").expect("compiled route a_b");
            assert_eq!(compiled_tool.description.as_deref(), Some(expected_desc));
            assert_eq!(
                compiled_tool.annotations.as_ref().and_then(|ann| ann.read_only_hint),
                Some(expected_read_only),
            );

            let server = router.into_server();
            assert_eq!(server.manifest().routes.len(), 1);
            assert_eq!(
                server.manifest().routes[0].tool.description.as_deref(),
                Some(expected_desc)
            );
            assert_eq!(
                server.get_tool("a_b").and_then(|t| t.description.map(|d| d.to_string())),
                Some(expected_desc.to_string()),
            );
            let outputs = serve_and_call(server, &["a_b"]).await;
            assert!(
                outputs[0].contains(expected_marker),
                "expected dispatch marker {expected_marker}, got {}",
                outputs[0],
            );
        }

        for fail_router in [
            McpRouter::new()
                .separator(Separator::Underscore)
                .route("a_b", (bare_tool("a_b", "one"), ok_handler))
                .route("a.b", (bare_tool("b", "two"), ok_handler)),
            McpRouter::new()
                .separator(Separator::Underscore)
                .route("a.b", (bare_tool("b", "two"), ok_handler))
                .route("a_b", (bare_tool("a_b", "one"), ok_handler)),
        ] {
            assert!(matches!(
                fail_router.clone().try_into_tool_router(),
                Err(RouterError::DuplicateRoute { .. })
            ));
            assert!(matches!(
                fail_router.try_into_server(),
                Err(RouterError::DuplicateRoute { .. })
            ));
        }
    })
    .await;
}

async fn fb_alpha() -> String {
    "fallback_alpha_won".to_string()
}

async fn fb_beta() -> String {
    "fallback_beta_won".to_string()
}

#[tokio::test]
async fn overwrite_scoped_fallback_collisions_follow_registration_order() {
    run_compat(async {
        let alpha_first = || {
            McpRouter::new()
                .separator(Separator::Underscore)
                .conflict_policy(ConflictPolicy::Overwrite)
                .nest("a_b", McpRouter::new().fallback(fb_alpha))
                .nest("a.b", McpRouter::new().fallback(fb_beta))
        };
        let beta_first = || {
            McpRouter::new()
                .separator(Separator::Underscore)
                .conflict_policy(ConflictPolicy::Overwrite)
                .nest("a.b", McpRouter::new().fallback(fb_beta))
                .nest("a_b", McpRouter::new().fallback(fb_alpha))
        };

        for (router, winner) in
            [(alpha_first(), "fallback_beta_won"), (beta_first(), "fallback_alpha_won")]
        {
            let server = router
                .try_into_server()
                .expect("Overwrite must allow flattened fallback replacement");
            let outputs = serve_and_call(server, &["a_b_unregistered"]).await;
            assert!(
                outputs[0].contains(winner),
                "expected {winner} to handle a_b_unregistered, got {}",
                outputs[0]
            );
        }

        for fail_router in [
            McpRouter::new()
                .separator(Separator::Underscore)
                .nest("a_b", McpRouter::new().fallback(fb_alpha))
                .nest("a.b", McpRouter::new().fallback(fb_beta)),
            McpRouter::new()
                .separator(Separator::Underscore)
                .nest("a.b", McpRouter::new().fallback(fb_beta))
                .nest("a_b", McpRouter::new().fallback(fb_alpha)),
        ] {
            assert!(matches!(
                fail_router.try_into_server(),
                Err(RouterError::AmbiguousFallback { .. })
            ));
        }

        let fallback_vs_route = McpRouter::new()
            .separator(Separator::Underscore)
            .conflict_policy(ConflictPolicy::Overwrite)
            .nest("a_b", McpRouter::new().fallback(fb_alpha))
            .nest("a.b", McpRouter::new().route("ping", tool!(ping)));
        assert!(matches!(
            fallback_vs_route.try_into_server(),
            Err(RouterError::AmbiguousFallback { .. })
        ));
    })
    .await;
}
