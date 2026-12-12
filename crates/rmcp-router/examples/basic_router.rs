//! End-to-end example of hierarchical routing, zero-clone borrowed state,
//! `map_state`, typed middleware, fallback handling, and manifest introspection.
//!
//! Run with:
//! ```bash
//! cargo run --package rmcp-router --example basic_router
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rmcp::handler::server::tool::{ToolCallContext, ToolName};
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ToolAnnotations,
};
use rmcp::{ErrorData as McpError, ServiceExt};
use rmcp_router::{McpRouter, Next, middleware, tool, tool_fn, tools};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Non-Clone state: `#[tool_fn]` borrows `&GithubState` with zero cloning.
struct GithubState {
    org: String,
    created_prs: AtomicUsize,
}

struct AppState {
    env: String,
    github: GithubState,
}

#[derive(Deserialize, JsonSchema)]
struct CreatePrInput {
    repo: String,
    title: String,
}

#[derive(Serialize, JsonSchema)]
struct CreatePrOutput {
    number: usize,
    url: String,
}

/// Create a pull request in a repository.
#[tool_fn(
    name = "create",
    title = "Create Pull Request",
    annotations(destructive_hint = false),
    search_keywords = ["open pr", "submit pull request"]
)]
async fn create_pr(
    state: &GithubState,
    Parameters(input): Parameters<CreatePrInput>,
) -> Json<CreatePrOutput> {
    let number = state.created_prs.fetch_add(1, Ordering::Relaxed) + 1;
    Json(CreatePrOutput {
        number,
        url: format!(
            "https://github.com/{}/{}/pull/{number} ({})",
            state.org, input.repo, input.title
        ),
    })
}

/// Check service health and active environment.
#[tool_fn(annotations(read_only_hint = true), exposure = "direct")]
async fn health(state: &AppState) -> String {
    format!("ok (env={})", state.env)
}

async fn not_found(ToolName(name): ToolName) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(format!("TOOL_NOT_AVAILABLE: {name}"))])
}

async fn count_hits<S>(
    hits: Arc<AtomicUsize>,
    ctx: ToolCallContext<'_, S>,
    next: Next<S>,
) -> Result<CallToolResponse, McpError> {
    hits.fetch_add(1, Ordering::Relaxed);
    next.run(ctx).await
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let middleware_hits = Arc::new(AtomicUsize::new(0));

    let state = AppState {
        env: "production".into(),
        github: GithubState { org: "driftcell".into(), created_prs: AtomicUsize::new(0) },
    };

    // Sub-router borrowing `&GithubState` from `&AppState` via `map_state`.
    let prs = McpRouter::<GithubState>::new()
        .summary("Pull request workflows")
        .description("Full routing rules and prerequisites shown when entering `github.prs`.")
        .annotations(ToolAnnotations::new().open_world(true))
        .tools(tools![create_pr]);

    let router = McpRouter::<AppState>::new()
        .instructions("DevOps MCP server.")
        .tool(tool!(health))
        .nest("github.prs", prs.map_state(|app: &AppState| &app.github))
        .fallback(not_found)
        .with_state(state)
        .layer(middleware::from_fn_with_state(Arc::clone(&middleware_hits), count_hits));

    // 1. Inspect the router manifest before serving.
    let manifest = router.manifest();
    println!("=== Router Manifest ===\n{manifest}");
    assert_eq!(manifest.routes.len(), 2);

    // 2. Serve over an in-memory duplex transport and exercise with an MCP client.
    let server = router.into_server();
    let (server_io, client_io) = tokio::io::duplex(65536);

    let (server_res, client_res) = tokio::join!(
        async {
            let running = server.serve(server_io).await?;
            let _ = running.waiting().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        },
        async {
            let client = ().serve(client_io).await?;

            let listed = client.list_all_tools().await?;
            let names: Vec<&str> = listed.iter().map(|t| t.name.as_ref()).collect();
            println!("Listed tools: {names:?}");
            assert!(names.contains(&"health"));
            assert!(names.contains(&"github.prs.create"));

            // Call direct root tool.
            let health_res = client.call_tool(CallToolRequestParams::new("health")).await?;
            let health_text = health_res.content[0].as_text().unwrap().text.as_str();
            println!("health => {health_text}");
            assert_eq!(health_text, "ok (env=production)");

            // Call nested tool using borrowed `&GithubState`.
            let pr_res = client
                .call_tool(
                    CallToolRequestParams::new("github.prs.create").with_arguments(
                        serde_json::json!({
                            "repo": "rmcp-router",
                            "title": "Add runnable examples"
                        })
                        .as_object()
                        .unwrap()
                        .clone(),
                    ),
                )
                .await?;
            let pr_json = pr_res.structured_content.expect("structured output");
            println!("github.prs.create => {pr_json}");
            assert_eq!(pr_json["number"], 1);
            assert!(pr_json["url"].as_str().unwrap().contains("driftcell/rmcp-router/pull/1"));

            // Call unknown tool -> routed to fallback handler.
            let missing = client.call_tool(CallToolRequestParams::new("does.not.exist")).await?;
            assert_eq!(missing.is_error, Some(true));
            let missing_text = missing.content[0].as_text().unwrap().text.as_str();
            println!("fallback => {missing_text}");
            assert_eq!(missing_text, "TOOL_NOT_AVAILABLE: does.not.exist");

            client.cancel().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        }
    );

    server_res?;
    client_res?;

    assert_eq!(middleware_hits.load(Ordering::Relaxed), 3);
    println!("basic_router verified successfully (middleware hits = 3).");
    Ok(())
}
