<div align="center">
  <h1><code>rmcp-router</code></h1>
  <a href="https://github.com/driftcell/rmcp-router/actions/workflows/ci.yml"><img src="https://github.com/driftcell/rmcp-router/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://crates.io/crates/rmcp-router"><img src="https://img.shields.io/crates/v/rmcp-router.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/rmcp-router"><img src="https://docs.rs/rmcp-router/badge.svg" alt="docs.rs"></a>
</div>

Axum-style hierarchical tool routing, zero-clone borrowed state, typed middleware, first-class exposure control, manifest introspection, and optional built-in Code Mode for [`rmcp`](https://github.com/modelcontextprotocol/rust-sdk) 3.13+ MCP servers.

- **Edition**: Rust 2024
- **MSRV**: Rust 1.88
- **Workspace crates**:
  - `rmcp-router`: Core router, `McpServer`, `middleware`, `Exposure`, `RouterManifest`, and optional built-in `codemode` runtime.
  - `rmcp-router-macros`: `#[tool_fn]` and `tool!` procedural macros (re-exported by `rmcp-router` under the default `macros` feature).

## Features

| Feature | Default | Description |
| --- | :---: | --- |
| `macros` | yes | Re-exports `#[tool_fn]` and `tool!` from `rmcp-router-macros`. |
| `codemode` | no | Built-in Code Mode runtime: BM25F search, grouped progressive-disclosure browsing, TypeScript `.d.ts` generation, Askama templates, and sandboxed `rquickjs` execution (`execute_code`). |
| `codemode-zh` | no | Enables `codemode` plus Jieba Chinese word segmentation (`jieba-rs`) for Han text in BM25F search (Kana and Hangul continue using overlapping bigrams). |
| `local` | no | Enables `!Send` handlers via `rmcp/local` (mutually exclusive with `codemode`, whose runtime requires `Send + Sync`). |

## Quick Start

`#[tool_fn]` supports zero-clone borrowed state (`state: &GithubState`) directly — `GithubState` does not even need `Clone` — while keeping the original function untouched for unit tests.

```rust
use std::sync::Arc;

use rmcp::handler::server::tool::ToolName;
use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::{CallToolResult, ContentBlock, ToolAnnotations};
use rmcp_router::{Exposure, McpRouter, middleware, tool, tool_fn, tools};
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

fn build_router(gh: GithubState) -> McpRouter<()> {
    let prs = McpRouter::new()
        .summary("Pull request workflows")
        .description("Full routing rules and prerequisites shown when entering `github.prs`.")
        .annotations(ToolAnnotations::new().open_world(true))
        .tools(tools![create_pr])
        .with_state(gh);

    McpRouter::stateless()
        .tool(tool!(ping))
        .nest("github.prs", prs)
        .fallback(not_found)
        .layer(middleware::from_fn(|ctx, next| async move {
            let _tool = ctx.name.clone();
            next.run(ctx).await
        }))
}
```

> **Tip**: If you write a non-macro handler that requires owned state, store `Arc<MyState>` on the router and extract `State<Arc<MyState>>` so extraction only bumps a reference count.
>
> For handlers returning `CallToolResult` directly, use `#[tool_fn(output = MyOutput)]` to generate `output_schema` without repeating `schema_for_output::<MyOutput>()`. `search_keywords` enters only the Code Mode BM25F index (and auto-registers Chinese domain phrases under `codemode-zh`) without appearing in MCP wire `Tool::description` or `Tool::_meta`.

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
let codemode_server = router.into_codemode();
```

## Development Checks

```bash
just check
```
