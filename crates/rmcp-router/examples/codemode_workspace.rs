//! End-to-end Code Mode example: stateful `CodeMode<AppState>`, progressive disclosure,
//! BM25F search, TypeScript `.d.ts` rendering, `Promise.all` QuickJS orchestration,
//! and destructive-tool policy enforcement.
//!
//! Run with:
//! ```bash
//! cargo run --package rmcp-router --features codemode --example codemode_workspace
//! ```

use std::collections::HashMap;
use std::sync::Mutex;

use rmcp::ServiceExt;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::{CallToolRequestParams, ToolAnnotations};
use rmcp_router::codemode::{CodeModeConfig, ExecutionConfig};
use rmcp_router::{McpRouter, tool, tool_fn, tools};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

struct StoreState {
    stock: Mutex<HashMap<String, u32>>,
    prices_cents: HashMap<String, u32>,
}

#[derive(Deserialize, JsonSchema)]
struct SkuInput {
    sku: String,
}

#[derive(Serialize, JsonSchema)]
struct StockOutput {
    sku: String,
    available: u32,
}

#[derive(Serialize, JsonSchema)]
struct PriceOutput {
    sku: String,
    price_cents: u32,
}

#[derive(Deserialize, JsonSchema)]
struct PurgeInput {
    sku: String,
}

/// Service health check (exposed directly to the model).
#[tool_fn(annotations(read_only_hint = true), exposure = "direct")]
async fn status() -> String {
    "store-online".into()
}

/// Check available warehouse inventory for a SKU.
#[tool_fn(
    name = "stock",
    annotations(read_only_hint = true),
    exposure = "code_mode_only",
    search_keywords = ["warehouse", "quantity", "available"]
)]
async fn get_stock(
    state: &StoreState,
    Parameters(input): Parameters<SkuInput>,
) -> Json<StockOutput> {
    let available = state.stock.lock().unwrap().get(&input.sku).copied().unwrap_or(0);
    Json(StockOutput { sku: input.sku, available })
}

/// Look up unit price in cents for a SKU.
#[tool_fn(
    name = "price",
    annotations(read_only_hint = true),
    exposure = "code_mode_only",
    search_keywords = ["cost", "catalog", "pricing"]
)]
async fn get_price(
    state: &StoreState,
    Parameters(input): Parameters<SkuInput>,
) -> Json<PriceOutput> {
    let price_cents = state.prices_cents.get(&input.sku).copied().unwrap_or(0);
    Json(PriceOutput { sku: input.sku, price_cents })
}

/// Permanently delete a SKU from inventory (blocked when `deny_destructive` is enabled).
#[tool_fn(name = "purge", annotations(destructive_hint = true), exposure = "code_mode_only")]
async fn purge_sku(state: &StoreState, Parameters(input): Parameters<PurgeInput>) -> String {
    state.stock.lock().unwrap().remove(&input.sku);
    format!("purged {}", input.sku)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let state = StoreState {
        stock: Mutex::new(HashMap::from([("WIDGET-A".into(), 12), ("WIDGET-B".into(), 5)])),
        prices_cents: HashMap::from([("WIDGET-A".into(), 1500), ("WIDGET-B".into(), 4200)]),
    };

    let inventory = McpRouter::<StoreState>::new()
        .summary("Inventory & pricing queries")
        .description("Use `inventory.stock` and `inventory.price` to compute SKU valuation.")
        .annotations(ToolAnnotations::new().open_world(false))
        .tools(tools![get_stock, get_price, purge_sku]);

    let config = CodeModeConfig::builder()
        .execution(ExecutionConfig::builder().deny_destructive(true).build())
        .build();

    // Stateful `McpRouter<StoreState>` converts directly into `CodeMode<StoreState>`
    // with synchronous build-time validation.
    let codemode = McpRouter::<StoreState>::new()
        .instructions("Commerce operations server.")
        .tool(tool!(status))
        .nest("inventory", inventory)
        .into_server_with_state(state)
        .codemode()
        .config(config)
        .try_build()?;

    let (server_io, client_io) = tokio::io::duplex(65536);

    let (server_res, client_res) = tokio::join!(
        async {
            let running = codemode.serve(server_io).await?;
            let _ = running.waiting().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        },
        async {
            let client = ().serve(client_io).await?;

            // 1. Only direct tools + Code Mode meta-tools are exposed in `list_tools`.
            let listed = client.list_all_tools().await?;
            let names: Vec<&str> = listed.iter().map(|t| t.name.as_ref()).collect();
            println!("Exposed tools: {names:?}");
            assert!(names.contains(&"status"));
            assert!(names.contains(&"search_tools"));
            assert!(names.contains(&"execute_code"));
            assert!(!names.contains(&"inventory.stock"));

            // 2. Search tools with BM25F and inspect generated TypeScript declarations.
            let search_res = client
                .call_tool(
                    CallToolRequestParams::new("search_tools").with_arguments(
                        serde_json::json!({ "query": "warehouse pricing" })
                            .as_object()
                            .unwrap()
                            .clone(),
                    ),
                )
                .await?;
            let search_text = search_res.content[0].as_text().unwrap().text.as_str();
            println!("=== search_tools ===\n{search_text}");
            assert!(search_text.contains("inventory.stock"));
            assert!(search_text.contains("inventory.price"));

            // 3. Execute TypeScript/JS in QuickJS using `Promise.all` to orchestrate tools.
            let script = r#"
                const skus: string[] = ["WIDGET-A", "WIDGET-B"];
                const rows = await Promise.all(skus.map(async (sku) => {
                    const [s, p] = await Promise.all([
                        tools.inventory.stock({ sku }),
                        tools.inventory.price({ sku }),
                    ]);
                    return { sku, available: s.available, total_cents: s.available * p.price_cents };
                }));
                const grand_total_cents = rows.reduce((acc, r) => acc + r.total_cents, 0);
                console.log("computed valuation for", rows.length, "SKUs");
                return { rows, grand_total_cents };
            "#;

            let exec_res = client
                .call_tool(CallToolRequestParams::new("execute_code").with_arguments(
                    serde_json::json!({ "code": script }).as_object().unwrap().clone(),
                ))
                .await?;
            let exec_text = exec_res.content[0].as_text().unwrap().text.as_str();
            println!("=== execute_code ===\n{exec_text}");
            // 12 * 1500 + 5 * 4200 = 18000 + 21000 = 39000
            assert!(exec_text.contains("39000"));
            assert!(exec_text.contains("computed valuation for 2 SKUs"));

            // 4. Policy enforcement: destructive `inventory.purge` is not callable.
            let blocked_res = client
                .call_tool(
                    CallToolRequestParams::new("execute_code").with_arguments(
                        serde_json::json!({
                            "code": "return await tools.inventory.purge({ sku: 'WIDGET-A' });"
                        })
                        .as_object()
                        .unwrap()
                        .clone(),
                    ),
                )
                .await?;
            assert_eq!(blocked_res.is_error, Some(true));
            let blocked_text = blocked_res.content[0].as_text().unwrap().text.as_str();
            println!("=== blocked destructive call ===\n{blocked_text}");

            client.cancel().await?;
            Ok::<_, Box<dyn std::error::Error>>(())
        }
    );

    server_res?;
    client_res?;

    println!("codemode_workspace verified successfully.");
    Ok(())
}
