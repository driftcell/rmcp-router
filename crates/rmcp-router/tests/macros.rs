#[expect(dead_code)]
mod common;

use common::*;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::schemars;
use rmcp_router::{Exposure, McpRouter, State, tool, tool_fn};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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
#[tokio::test]
async fn borrowed_state_with_nested_or_named_lifetimes_compiles_and_runs() {
    struct BorrowedCfg<'a> {
        url: &'a str,
    }

    #[tool_fn]
    async fn get_url_elided(state: &BorrowedCfg<'_>) -> String {
        state.url.to_string()
    }

    #[tool_fn]
    async fn get_url_named<'a>(state: &'a BorrowedCfg<'a>) -> String {
        state.url.to_string()
    }

    #[tool_fn]
    async fn get_url_inner_lifetime<'a>(state: &BorrowedCfg<'a>) -> String {
        state.url.to_string()
    }

    let cfg = BorrowedCfg { url: "https://example.com" };
    assert_eq!(get_url_elided_tool_handler(&cfg).await, "https://example.com");
    assert_eq!(get_url_named_tool_handler(&cfg).await, "https://example.com");
    assert_eq!(get_url_inner_lifetime_tool_handler(&cfg).await, "https://example.com");

    struct BorrowedHolder<'a, T> {
        url: &'a str,
        extra: T,
    }

    #[tool_fn]
    async fn get_holder_url<'a, T: ToString + Sync + 'a>(state: &BorrowedHolder<'a, T>) -> String {
        format!("{}{}", state.url, state.extra.to_string())
    }

    let holder = BorrowedHolder { url: "https://example.com", extra: String::from("/path") };
    assert_eq!(get_holder_url_tool_handler(&holder).await, "https://example.com/path");

    let router: McpRouter<()> = McpRouter::<BorrowedCfg<'static>>::new()
        .tool(tool!(get_url_elided))
        .tool(tool!(get_url_named))
        .tool(tool!(get_url_inner_lifetime))
        .with_state(cfg);
    assert_eq!(router.manifest().routes.len(), 3);
    let holder_router: McpRouter<()> = McpRouter::<BorrowedHolder<'static, String>>::new()
        .tool(tool!(get_holder_url::<String>))
        .with_state(holder);
    assert_eq!(holder_router.manifest().routes.len(), 1);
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
