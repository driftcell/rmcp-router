//! End-to-end example using pure-Rust `codemode-core` (NO `rquickjs` / NO C toolchain)
//! with a custom `CodeExecutor` implementation.
//!
//! Run with:
//! ```bash
//! cargo run --package rmcp-router --no-default-features --features macros,codemode-core --example codemode_core_custom_executor
//! ```

use std::sync::Arc;

use rmcp::ServiceExt;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::CallToolRequestParams;
use rmcp_router::codemode::runtime::ExecuteError;
use rmcp_router::codemode::{
    CodeExecutor, CodeMode, ExecuteOutput, ExecutionConfig, ExecutionErrorKind, ToolBinding,
    ToolInvoker,
};
use rmcp_router::{BoxFuture, McpRouter, tool_fn, tools};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize, JsonSchema)]
struct AddInput {
    a: i64,
    b: i64,
}

#[derive(Serialize, JsonSchema)]
struct AddOutput {
    sum: i64,
}

/// Add two integers.
#[tool_fn(annotations(read_only_hint = true), exposure = "code_mode_only")]
async fn add(Parameters(input): Parameters<AddInput>) -> Json<AddOutput> {
    Json(AddOutput { sum: input.a + input.b })
}

/// A minimal JSON-plan `CodeExecutor` that requires zero embedded JS engine.
///
/// Accepts JSON of the form `{"tool": "math.add", "args": {"a": 2, "b": 40}}` and
/// dispatches it directly through the provided [`ToolInvoker`].
struct JsonPlanExecutor;

impl CodeExecutor for JsonPlanExecutor {
    fn execute<'a>(
        &'a self,
        code: &'a str,
        bindings: &'a [ToolBinding],
        invoker: Arc<dyn ToolInvoker>,
        _config: &'a ExecutionConfig,
        _cancel: CancellationToken,
    ) -> BoxFuture<'a, ExecuteOutput> {
        let code = code.to_string();
        let allowed: Vec<String> = bindings.iter().map(|b| b.mcp_name.clone()).collect();
        Box::pin(async move {
            let parsed: Value = match serde_json::from_str(&code) {
                Ok(v) => v,
                Err(e) => {
                    return ExecuteOutput {
                        ok: false,
                        result: Value::Null,
                        error: Some(ExecuteError {
                            kind: ExecutionErrorKind::SyntaxError,
                            message: format!("expected JSON plan: {e}"),
                            stack: None,
                        }),
                        logs: Vec::new(),
                        logs_truncated: false,
                        duration_ms: 0,
                        tool_calls: 0,
                    };
                }
            };

            let tool = parsed["tool"].as_str().unwrap_or_default();
            if !allowed.iter().any(|name| name == tool) {
                return ExecuteOutput {
                    ok: false,
                    result: Value::Null,
                    error: Some(ExecuteError {
                        kind: ExecutionErrorKind::PolicyDenied,
                        message: format!("tool `{tool}` is not in allowed bindings"),
                        stack: None,
                    }),
                    logs: Vec::new(),
                    logs_truncated: false,
                    duration_ms: 0,
                    tool_calls: 0,
                };
            }

            let args: Option<Map<String, Value>> = parsed["args"].as_object().cloned();
            match invoker.invoke(tool, args).await {
                Ok(result) => ExecuteOutput {
                    ok: true,
                    result,
                    error: None,
                    logs: Vec::new(),
                    logs_truncated: false,
                    duration_ms: 0,
                    tool_calls: 1,
                },
                Err(err) => ExecuteOutput {
                    ok: false,
                    result: Value::Null,
                    error: Some(ExecuteError { kind: err.kind, message: err.message, stack: None }),
                    logs: Vec::new(),
                    logs_truncated: false,
                    duration_ms: 0,
                    tool_calls: 1,
                },
            }
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let math = McpRouter::new().summary("Math utilities").tools(tools![add]);
    let server = McpRouter::new().nest("math", math).into_server();

    let codemode = CodeMode::builder(server).executor(Arc::new(JsonPlanExecutor)).try_build()?;

    let (server_io, client_io) = tokio::io::duplex(65536);

    let (server_res, client_res) = tokio::join!(
        async {
            let running = codemode.serve(server_io).await?;
            let _ = running.waiting().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        },
        async {
            let client = ().serve(client_io).await?;

            // 1. Discovery works with pure-Rust `codemode-core`.
            let search = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    serde_json::json!({ "query": "add integers" }).as_object().unwrap().clone(),
                ))
                .await?;
            let search_text = search.content[0].as_text().unwrap().text.as_str();
            println!("=== search_tools (codemode-core) ===\n{search_text}");
            assert!(search_text.contains("math.add"));

            // 2. Execution uses our custom `JsonPlanExecutor` without QuickJS.
            let exec = client
                .call_tool(
                    CallToolRequestParams::new("execute_code").with_arguments(
                        serde_json::json!({
                            "code": r#"{"tool": "math.add", "args": {"a": 19, "b": 23}}"#
                        })
                        .as_object()
                        .unwrap()
                        .clone(),
                    ),
                )
                .await?;
            let exec_text = exec.content[0].as_text().unwrap().text.as_str();
            println!("=== execute_code (custom executor) ===\n{exec_text}");
            assert!(exec_text.contains("42"));

            client.cancel().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        }
    );

    server_res?;
    client_res?;

    println!("codemode_core_custom_executor verified successfully.");
    Ok(())
}
