//! Dogfooding example: realistic multi-domain MCP server with Two-Stage Hybrid Retrieval.

use std::time::Duration;

use rmcp::ServiceExt;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::CallToolRequestParams;
use rmcp_router::codemode::{
    CodeModeError, EmbedPurpose, Embedder, HybridSearchConfig, RerankResult, Reranker,
};
use rmcp_router::{BoxFuture, McpRouter, State, tool, tool_fn};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Clone)]
struct AppState {
    tenant: String,
}

#[derive(Deserialize, JsonSchema)]
struct InvoiceArgs {
    /// Billing month in YYYY-MM format.
    month: String,
}

/// Fetch monthly credit card billing statements for the current tenant.
#[tool_fn(annotations(read_only_hint = true))]
async fn list_invoices(
    State(app): State<AppState>,
    Parameters(args): Parameters<InvoiceArgs>,
) -> String {
    format!("tenant={} invoices({})=[inv_001, inv_002]", app.tenant, args.month)
}

#[derive(Deserialize, JsonSchema)]
struct PrArgs {
    /// Repository slug (owner/repo).
    repo: String,
}

/// List open pull requests awaiting code review.
#[tool_fn(annotations(read_only_hint = true))]
async fn list_prs(Parameters(args): Parameters<PrArgs>) -> String {
    format!("open PRs for {}: [#42, #57]", args.repo)
}

#[derive(Deserialize, JsonSchema)]
struct RollbackArgs {
    /// Kubernetes deployment name.
    deployment: String,
    /// Target revision number.
    revision: u32,
}

/// Roll back a Kubernetes deployment to a previous stable revision.
#[tool_fn(annotations(destructive_hint = true))]
async fn rollback_deploy(Parameters(args): Parameters<RollbackArgs>) -> String {
    format!("rolled back {} to rev {}", args.deployment, args.revision)
}

#[derive(Deserialize, JsonSchema)]
struct LeaveArgs {
    /// Number of paid time off days requested.
    days: u8,
}

/// Submit an employee annual leave (PTO) request for manager approval.
#[tool_fn]
async fn request_pto(Parameters(args): Parameters<LeaveArgs>) -> String {
    format!("submitted {} day(s) PTO", args.days)
}

/// Simulates a realistic dense embedding model (like text-embedding-3-small / BGE-M3)
/// where even unrelated texts share a small positive baseline cosine similarity (~0.20).
struct RealisticEmbedder;

impl RealisticEmbedder {
    fn embed_text(text: &str) -> Vec<f32> {
        // 5D space: [baseline_bias, billing, github, k8s, hr]
        // Having a positive baseline_bias=0.35 simulates real embedding anisotropy
        // where unrelated texts still have cosine similarity ~0.15-0.25!
        let mut v = vec![0.35_f32, 0.0, 0.0, 0.0, 0.0];
        let lower = text.to_lowercase();
        if lower.contains("billing")
            || lower.contains("invoice")
            || lower.contains("账单")
            || lower.contains("信用卡")
        {
            v[1] = 1.0;
        }
        if lower.contains("github") || lower.contains("pull request") || lower.contains("代码评审")
        {
            v[2] = 1.0;
        }
        if lower.contains("kubernetes") || lower.contains("deploy") || lower.contains("回滚") {
            v[3] = 1.0;
        }
        if lower.contains("leave") || lower.contains("pto") || lower.contains("请假") {
            v[4] = 1.0;
        }
        v
    }
}

impl Embedder for RealisticEmbedder {
    fn embed<'a>(
        &'a self,
        _purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
        let vecs = texts.iter().map(|t| Self::embed_text(t)).collect();
        Box::pin(async move { Ok(vecs) })
    }
}

/// Simulates a realistic Cross-Encoder reranker with a relevance cutoff (0.3).
struct ThresholdReranker;

impl Reranker for ThresholdReranker {
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [&'a str],
        top_n: usize,
    ) -> BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
        let mut out = Vec::new();
        for (i, doc) in documents.iter().enumerate() {
            let score = if (query.contains("账单") || query.contains("invoice"))
                && doc.contains("invoice")
            {
                0.94
            } else if (query.contains("回滚") || query.contains("rollback"))
                && doc.contains("rollback")
            {
                0.91
            } else {
                0.05
            };
            if score >= 0.30 {
                out.push(RerankResult { index: i, score });
            }
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        out.truncate(top_n);
        Box::pin(async move { Ok(out) })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let router: McpRouter<AppState> = McpRouter::new()
        .nest(
            "billing",
            McpRouter::new()
                .summary("Payments, invoices, and credit card statements")
                .route("list_invoices", tool!(list_invoices)),
        )
        .nest(
            "github",
            McpRouter::new()
                .summary("GitHub source control")
                .nest("pr", McpRouter::new().route("list_prs", tool!(list_prs))),
        )
        .nest(
            "k8s",
            McpRouter::new()
                .summary("Kubernetes cluster operations")
                .route("rollback_deploy", tool!(rollback_deploy)),
        )
        .nest(
            "hr",
            McpRouter::new()
                .summary("Human resources and time off")
                .route("request_pto", tool!(request_pto)),
        );

    let state = AppState { tenant: "acme".into() };
    let cm = router
        .try_into_server_with_state(state)?
        .codemode()
        .embedder(RealisticEmbedder)
        .reranker(ThresholdReranker)
        .hybrid_search(
            HybridSearchConfig::builder().query_timeout(Some(Duration::from_secs(3))).build(),
        )
        .try_build_async()
        .await?;

    let local = tokio::task::LocalSet::new();
    local
        .run_until(async move {
            let (server_io, client_io) = tokio::io::duplex(64 * 1024);
            let server_task = tokio::task::spawn_local(async move {
                let running = cm.serve(server_io).await.expect("serve");
                let _ = running.waiting().await;
            });
            let client = ().serve(client_io).await?;

            // 1. Check search_tools description exposed to LLM
            let tools = client.list_all_tools().await?;
            let search_tool = tools.iter().find(|t| t.name == "search_tools").unwrap();
            println!(
                "=== 1. search_tools description ===\n{}\n",
                search_tool.description.as_deref().unwrap_or("")
            );

            // 2. Semantic Chinese query -> should find billing.list_invoices
            let res = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    serde_json::from_value(
                        json!({ "query": "帮我查一下上个月的信用卡账单", "limit": 5 }),
                    )?,
                ))
                .await?;
            println!(
                "=== 2. Semantic query output ===\n{}\n",
                res.content[0].as_text().unwrap().text
            );

            // 3. Completely unrelated gibberish query -> watch what total_matched & output say!
            let res_gib = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    serde_json::from_value(
                        json!({ "query": "xyzzy_quantum_banana_42", "limit": 5 }),
                    )?,
                ))
                .await?;
            println!(
                "=== 3. Gibberish query output ===\n{}\n",
                res_gib.content[0].as_text().unwrap().text
            );

            // 4. Execute discovered tool via execute_code
            let exec_res = client
                .call_tool(CallToolRequestParams::new("execute_code").with_arguments(
                    serde_json::from_value(json!({
                        "code": "return await tools.billing.list_invoices({ month: '2026-11' });"
                    }))?,
                ))
                .await?;
            println!(
                "=== 4. execute_code output ===\n{}\n",
                exec_res.content[0].as_text().unwrap().text
            );

            client.cancel().await?;
            server_task.await?;
            Ok::<(), Box<dyn std::error::Error>>(())
        })
        .await?;
    Ok(())
}
