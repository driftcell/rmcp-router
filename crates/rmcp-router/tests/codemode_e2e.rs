#![cfg(feature = "codemode")]

#[expect(dead_code)]
mod common;

use common::*;
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, Tool, ToolAnnotations};
use rmcp::{ServerHandler, ServiceExt};
#[cfg(feature = "codemode")]
use rmcp_router::codemode::{
    CodeMode, CodeModeConfig, ExecutionConfig, MetaToolsConfig, RenderConfig, schema::TsGenOptions,
    schema::generate_dts,
};
use rmcp_router::{Exposure, McpRouter, Separator, tool, tool_fn};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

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

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_regression_search_group_matches_tool_leaf() {
    run_compat(async {
        let router: McpRouter<()> = McpRouter::new().nest(
            "github",
            McpRouter::new().nest(
                "pr",
                McpRouter::new()
                    .route("create", (bare_tool("create", "Create a pull request"), ok_handler))
                    .route("list", (bare_tool("list", "List pull requests"), ok_handler)),
            ),
        );
        let config = CodeModeConfig::builder()
            .render(RenderConfig::builder().include_structured_search_result(true).build())
            .build();
        let cm = router.into_server().codemode().config(config).try_build().expect("valid codemode");
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let browse = client
            .call_tool(
                CallToolRequestParams::new("search_tools")
                    .with_arguments(json!({ "group": "github.pr.create" }).as_object().unwrap().clone()),
            )
            .await
            .expect("browse exact tool path");
        let browse_structured = browse.structured_content.as_ref().expect("browse structured");
        assert_eq!(browse_structured["total_matched"], 1);
        assert_eq!(browse_structured["hits"][0]["js_path"], "tools.github.pr.create");

        for group in ["github.pr.create", "tools.github.pr.create", "GITHUB.PR.CREATE"] {
            let res = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    json!({ "query": "create", "group": group }).as_object().unwrap().clone(),
                ))
                .await
                .expect("keyword search with exact tool group");
            let structured = res.structured_content.as_ref().expect("search structured");
            assert_eq!(
                structured["total_matched"],
                1,
                "group `{group}` should match tools.github.pr.create in keyword search: {structured}"
            );
            assert_eq!(structured["hits"].as_array().unwrap().len(), 1);
            assert_eq!(structured["hits"][0]["js_path"], "tools.github.pr.create");
        }

        for (group, expected_total) in [("github", 2), ("github.pr", 2), ("github.pr.cre", 0)] {
            let res = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    json!({ "query": "pull", "group": group }).as_object().unwrap().clone(),
                ))
                .await
                .expect("keyword search with group prefix");
            let structured = res.structured_content.as_ref().expect("search structured");
            assert_eq!(
                structured["total_matched"], expected_total,
                "unexpected prefix match count for `{group}`: {structured}"
            );
        }

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_regression_inline_browse_respects_limit() {
    run_compat(async {
        let router: McpRouter<()> = McpRouter::new().nest(
            "github",
            McpRouter::new().nest(
                "pr",
                McpRouter::new()
                    .route("create", (bare_tool("create", "Create a pull request"), ok_handler))
                    .route("list", (bare_tool("list", "List pull requests"), ok_handler))
                    .route("merge", (bare_tool("merge", "Merge pull requests"), ok_handler)),
            ),
        );
        let config = CodeModeConfig::builder()
            .render(RenderConfig::builder().include_structured_search_result(true).build())
            .build();
        let cm =
            router.into_server().codemode().config(config).try_build().expect("valid codemode");
        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let unlimited = client
            .call_tool(
                CallToolRequestParams::new("search_tools")
                    .with_arguments(json!({ "group": "github.pr" }).as_object().unwrap().clone()),
            )
            .await
            .expect("default inline browse");
        let unlimited_structured =
            unlimited.structured_content.as_ref().expect("browse structured");
        assert_eq!(unlimited_structured["total_matched"], 3);
        assert_eq!(unlimited_structured["hits"].as_array().unwrap().len(), 3);

        for (limit, expected_hits) in [(1, 1), (0, 1), (2, 2), (10, 3)] {
            let res = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    json!({ "group": "github.pr", "limit": limit }).as_object().unwrap().clone(),
                ))
                .await
                .expect("limited inline browse");
            let structured = res.structured_content.as_ref().expect("browse structured");
            assert_eq!(
                structured["total_matched"], 3,
                "limit {limit} should preserve total matches before truncation: {structured}"
            );
            assert_eq!(
                structured["hits"].as_array().unwrap().len(),
                expected_hits,
                "limit {limit} should bound displayed inline browse hits: {structured}"
            );
        }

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
            text.contains("\"hasApi\":true") && text.contains("\"hasTools\":false"),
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
