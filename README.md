<div align="center">
  <h1><code>rmcp-router</code></h1>
  <a href="https://github.com/driftcell/rmcp-router/actions/workflows/ci.yml"><img src="https://github.com/driftcell/rmcp-router/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://crates.io/crates/rmcp-router"><img src="https://img.shields.io/crates/v/rmcp-router.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/rmcp-router"><img src="https://docs.rs/rmcp-router/badge.svg" alt="docs.rs"></a>
</div>

Axum-style hierarchical tool routing, zero-clone borrowed state, typed middleware, first-class exposure control, manifest introspection, and optional built-in Code Mode for [`rmcp`](https://github.com/modelcontextprotocol/rust-sdk) 3.13+ MCP servers.

![rmcp-router overview: hierarchical MCP tool routing, zero-clone borrowed state, typed middleware, Exposure, and optional Code Mode](https://raw.githubusercontent.com/driftcell/rmcp-router/main/docs/assets/rmcp-router-overview.png)

- **Edition**: Rust 2024
- **MSRV**: Rust 1.88
- **Workspace crates**:
  - `rmcp-router`: Core router, `McpServer`, `middleware`, `Exposure`, `RouterManifest`, and optional built-in `codemode` runtime.
  - `rmcp-router-macros`: `#[tool_fn]` and `tool!` procedural macros (re-exported by `rmcp-router` under the default `macros` feature).

## Features

| Feature | Default | Description |
| --- | :---: | --- |
| `macros` | yes | Re-exports `#[tool_fn]` and `tool!` from `rmcp-router-macros`. |
| `codemode-core` | no | Pure-Rust Code Mode core: BM25F search, grouped progressive-disclosure browsing, TypeScript `.d.ts` generation, Askama templates, and pluggable `CodeExecutor` (no C toolchain / `rquickjs`). |
| `quickjs` | no | Enables `codemode-core` plus the default sandboxed `QuickJsExecutor` (`rquickjs`). |
| `codemode` | no | Convenience bundle enabling `codemode-core` + `quickjs`. |
| `codemode-zh` | no | Enables `codemode` plus Jieba Chinese word segmentation (`jieba-rs`) for Han text in BM25F search (Kana and Hangul continue using overlapping bigrams). |
| `local` | no | Enables `!Send` handlers and state via `rmcp/local` (fully composable with `codemode` and `codemode-zh`). |
| `tracing` | no | Emits structured `tracing` events for tool dispatch, `search_tools`, `browse`, and `execute_code` outcomes (zero overhead when disabled). |

## Quick Start

`#[tool_fn]` supports zero-clone borrowed state (`state: &GithubState`) directly — `GithubState` does not even need `Clone` — while keeping the original function untouched for unit tests.

```rust
use std::sync::Arc;

use rmcp::handler::server::tool::ToolName;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::{CallToolResult, ContentBlock, ToolAnnotations};
use rmcp_router::{McpRouter, Next, middleware, tool, tool_fn, tools};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

struct GithubState {
    token: Arc<str>,
}

#[derive(Deserialize, JsonSchema)]
struct CreatePrInput {
    repo: String,
    title: String,
}

#[derive(Serialize, JsonSchema)]
struct CreatePrOutput {
    url: String,
}

/// Create a pull request in a repository.
#[tool_fn(
    name = "create",
    title = "Create Pull Request",
    annotations(destructive_hint = false),
    exposure = "code_mode_only",
    search_keywords = ["open pr", "submit pull request"]
)]
async fn create_pr(
    state: &GithubState,
    Parameters(input): Parameters<CreatePrInput>,
) -> Json<CreatePrOutput> {
    let _ = &state.token;
    Json(CreatePrOutput {
        url: format!("https://github.com/{}/pull/1 ({})", input.repo, input.title),
    })
}

/// Check service health.
#[tool_fn(annotations(read_only_hint = true), exposure = "direct")]
async fn ping() -> String {
    "pong".into()
}

async fn not_found(ToolName(name): ToolName) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(format!("TOOL_NOT_AVAILABLE: {name}"))])
}

async fn audit<S>(
    ctx: rmcp::handler::server::tool::ToolCallContext<'_, S>,
    next: Next<S>,
) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
    let _tool = ctx.name.clone();
    next.run(ctx).await
}

fn build_router(gh: GithubState) -> McpRouter<()> {
    let prs = McpRouter::new()
        .summary("Pull request workflows")
        .description("Full routing rules and prerequisites shown when entering `github.prs`.")
        .annotations(ToolAnnotations::new().open_world(true))
        .tools(tools![create_pr])
        .with_state(gh);

    McpRouter::new()
        .tool(tool!(ping))
        .nest("github.prs", prs)
        .fallback(not_found)
        .layer(middleware::from_fn(audit))
}
```

> **Tip**: If you write a non-macro handler that requires owned state, store `Arc<MyState>` on the router and extract `State<Arc<MyState>>` so extraction only bumps a reference count.
>
> For handlers returning `CallToolResult` directly, use `#[tool_fn(output = MyOutput)]` to generate `output_schema` without repeating `schema_for_output::<MyOutput>()`. `search_keywords` enters only the Code Mode BM25F index (and auto-registers Chinese domain phrases under `search-zh` / `codemode-zh`) without appearing in MCP wire `Tool::description` or `Tool::_meta`.

### Introspecting the Router

```rust
let router = build_router(gh_state);
let manifest = router.manifest();
println!("{manifest}");
```

### Converting to a Standard `ServerHandler` or Built-in Code Mode

```rust
// Standard rmcp ServerHandler (zero codemode overhead)
let server = router.into_server();

// With `--features codemode` (or `codemode-zh`):
// Automatically forwards group summaries/descriptions and resolved `Exposure` from
// `RouterManifest` without polluting `Tool._meta`, and coordinates `instructions`
// so group overviews are injected once.
#[cfg(feature = "codemode")]
let codemode_server = router.try_into_codemode()?;

// Or chain `.codemode()` on any `McpServer<S>` for custom config or stateful `CodeMode<S>`
// (both `try_into_server*` and `try_build` unify cleanly into `CodeModeError` via `?`):
#[cfg(feature = "codemode")]
let custom_codemode = router
    .try_into_server()?
    .codemode()
    .try_build()?;

// Optional two-stage hybrid or pure-vector retrieval (BM25F + dense vector RRF, or
// `HybridSearchConfig::vector_only()` for pure embedding search + optional Reranker):
// Implement `codemode::Embedder` and/or `codemode::Reranker` around your model client,
// then finalize asynchronously with `.try_build_async().await?`:
#[cfg(feature = "codemode")]
let hybrid_codemode = router
    .try_into_server()?
    .codemode()
    .embedder(my_embedder)
    .reranker(my_reranker)
    .hybrid_search(
        rmcp_router::codemode::HybridSearchConfig::builder()
            .min_vector_similarity(0.25)
            .build(),
    )
    .try_build_async()
    .await?;
```

## Runnable Examples

All examples run an end-to-end in-memory MCP client/server session over `tokio::io::duplex`:

```bash
# Nested routing, zero-clone borrowed state, map_state, middleware, fallback, manifest
cargo run --package rmcp-router --example basic_router

# Stateful CodeMode<S>, progressive disclosure, BM25F search, Promise.all JS orchestration, policy enforcement
cargo run --package rmcp-router --features codemode --example codemode_workspace

# Chinese BM25F + Jieba domain-phrase search
cargo run --package rmcp-router --features codemode-zh --example codemode_zh_search

# Two-stage hybrid retrieval (BM25F + dense vector RRF + Reranker)
cargo run --package rmcp-router --features codemode --example codemode_hybrid_search

# !Send Rc<RefCell<_>> state under `local` coexisting with QuickJS Code Mode
cargo run --package rmcp-router --features local,codemode --example local_with_codemode

# Pure-Rust `codemode-core` with a custom `CodeExecutor` (no `rquickjs` / C toolchain)
cargo run --package rmcp-router --no-default-features --features macros,codemode-core --example codemode_core_custom_executor
```

## Development Checks

```bash
just check
```
