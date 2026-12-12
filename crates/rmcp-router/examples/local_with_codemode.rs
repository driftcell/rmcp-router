//! End-to-end example proving `local` (`!Send` tool futures) and `codemode`
//! (QuickJS execution) coexist cleanly with concurrent `Promise.all` tool calls.
//!
//! Run with:
//! ```bash
//! cargo run --package rmcp-router --features local,codemode --example local_with_codemode
//! ```

use std::cell::RefCell;
use std::rc::Rc;

use rmcp::ServiceExt;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::CallToolRequestParams;
use rmcp_router::{McpRouter, tool_fn, tools};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

thread_local! {
    static LOCAL_TOTAL: RefCell<u32> = const { RefCell::new(0) };
}

#[derive(Deserialize, JsonSchema)]
struct IncrementInput {
    delta: u32,
}

#[derive(Serialize, JsonSchema)]
struct CounterOutput {
    total: u32,
}

/// `!Send` async tool: holds an `Rc<RefCell<u32>>` across an `.await` point,
/// which only compiles under the `local` feature.
#[tool_fn(
    name = "increment",
    annotations(read_only_hint = false, destructive_hint = false),
    exposure = "code_mode_only"
)]
async fn increment(Parameters(input): Parameters<IncrementInput>) -> Json<CounterOutput> {
    let pending_delta = Rc::new(RefCell::new(input.delta));
    // Yield while holding `!Send` `Rc<RefCell<_>>` across `.await`.
    tokio::task::yield_now().await;

    let delta = *pending_delta.borrow();
    let total = LOCAL_TOTAL.with(|cell| {
        let mut guard = cell.borrow_mut();
        *guard += delta;
        *guard
    });
    Json(CounterOutput { total })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let metrics = McpRouter::new().summary("Thread-local metrics").tools(tools![increment]);

    let codemode = McpRouter::new().nest("metrics", metrics).try_into_codemode()?;

    let (server_io, client_io) = tokio::io::duplex(65536);

    // `rmcp/local` uses `tokio::task::spawn_local` internally, so run inside a `LocalSet`.
    let local = tokio::task::LocalSet::new();
    let (server_res, client_res) = local
        .run_until(async {
            tokio::join!(
                async {
                    let running = codemode.serve(server_io).await?;
                    let _ = running.waiting().await?;
                    Ok::<_, Box<dyn std::error::Error>>(())
                },
                async {
                    let client = ().serve(client_io).await?;

                    // Invoke the `!Send` tool concurrently via `Promise.all` inside QuickJS.
                    let exec_res = client
                        .call_tool(
                            CallToolRequestParams::new("execute_code").with_arguments(
                                serde_json::json!({
                                    "code": r#"
                            const results = await Promise.all([
                                tools.metrics.increment({ delta: 3 }),
                                tools.metrics.increment({ delta: 7 }),
                                tools.metrics.increment({ delta: 10 }),
                            ]);
                            return results;
                        "#
                                })
                                .as_object()
                                .unwrap()
                                .clone(),
                            ),
                        )
                        .await?;
                    let text = exec_res.content[0].as_text().unwrap().text.as_str();
                    println!("=== execute_code (!Send + Promise.all) ===\n{text}");
                    assert!(text.contains("20"));

                    client.cancel().await?;
                    Ok::<_, Box<dyn std::error::Error>>(())
                }
            )
        })
        .await;

    server_res?;
    client_res?;

    let final_total = LOCAL_TOTAL.with(|cell| *cell.borrow());
    assert_eq!(final_total, 20);
    println!("local_with_codemode verified successfully (thread-local total = {final_total}).");
    Ok(())
}
