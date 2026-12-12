//! End-to-end Chinese BM25F + Jieba domain-phrase search example (`codemode-zh`).
//!
//! Run with:
//! ```bash
//! cargo run --package rmcp-router --features codemode-zh --example codemode_zh_search
//! ```

use rmcp::ServiceExt;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::CallToolRequestParams;
use rmcp_router::{McpRouter, tool_fn, tools};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, JsonSchema)]
struct RollbackInput {
    service: String,
    target_version: String,
}

#[derive(Serialize, JsonSchema)]
struct RollbackOutput {
    service: String,
    rolled_back_to: String,
    status: String,
}

#[derive(Deserialize, JsonSchema)]
struct ApprovalInput {
    assignee: String,
}

/// 将线上服务快速回滚到指定历史版本。
#[tool_fn(
    name = "rollback",
    annotations(destructive_hint = false),
    exposure = "code_mode_only",
    search_keywords = ["回滚发布", "版本回退", "灰度撤回"]
)]
async fn rollback_release(Parameters(input): Parameters<RollbackInput>) -> Json<RollbackOutput> {
    Json(RollbackOutput {
        service: input.service,
        rolled_back_to: input.target_version,
        status: "completed".into(),
    })
}

/// 查询当前用户待处理的变更审批单列表。
#[tool_fn(
    name = "pending",
    annotations(read_only_hint = true),
    exposure = "code_mode_only",
    search_keywords = ["审批单", "待办工单", "变更审核"]
)]
async fn list_pending_approvals(Parameters(input): Parameters<ApprovalInput>) -> String {
    format!("assignee={} pending=2 (CHG-1024, CHG-1025)", input.assignee)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let deploy = McpRouter::new().summary("发布与回滚管理").tools(tools![rollback_release]);

    let approval = McpRouter::new().summary("变更审批与工单").tools(tools![list_pending_approvals]);

    let codemode = McpRouter::new()
        .instructions("中文运维平台 MCP 服务。")
        .nest("ops.deploy", deploy)
        .nest("ops.approval", approval)
        .try_into_codemode()?;

    let (server_io, client_io) = tokio::io::duplex(65536);

    let (server_res, client_res) = tokio::join!(
        async {
            let running = codemode.serve(server_io).await?;
            let _ = running.waiting().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        },
        async {
            let client = ().serve(client_io).await?;

            // 1. Natural Chinese query hits `ops.deploy.rollback` via Jieba + domain keywords.
            let rollback_search = client
                .call_tool(
                    CallToolRequestParams::new("search_tools").with_arguments(
                        serde_json::json!({ "query": "怎么回滚发布到上一版本" })
                            .as_object()
                            .unwrap()
                            .clone(),
                    ),
                )
                .await?;
            let rollback_text = rollback_search.content[0].as_text().unwrap().text.as_str();
            println!("=== 中文搜索：回滚发布 ===\n{rollback_text}");
            assert!(rollback_text.contains("ops.deploy.rollback"));

            // 2. Natural Chinese query hits `ops.approval.pending`.
            let approval_search = client
                .call_tool(
                    CallToolRequestParams::new("search_tools").with_arguments(
                        serde_json::json!({ "query": "查一下待我审核的审批单" })
                            .as_object()
                            .unwrap()
                            .clone(),
                    ),
                )
                .await?;
            let approval_text = approval_search.content[0].as_text().unwrap().text.as_str();
            println!("=== 中文搜索：审批单 ===\n{approval_text}");
            assert!(approval_text.contains("ops.approval.pending"));

            // 3. Execute discovered tools in QuickJS.
            let exec_res = client
                .call_tool(
                    CallToolRequestParams::new("execute_code").with_arguments(
                        serde_json::json!({
                            "code": r#"
                            const res = await tools.ops.deploy.rollback({
                                service: "checkout-api",
                                target_version: "v2.4.1"
                            });
                            return res;
                        "#
                        })
                        .as_object()
                        .unwrap()
                        .clone(),
                    ),
                )
                .await?;
            let exec_text = exec_res.content[0].as_text().unwrap().text.as_str();
            println!("=== execute_code ===\n{exec_text}");
            assert!(exec_text.contains("v2.4.1"));
            assert!(exec_text.contains("completed"));

            client.cancel().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        }
    );

    server_res?;
    client_res?;

    println!("codemode_zh_search verified successfully.");
    Ok(())
}
