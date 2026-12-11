<div align="center">
  <h1><code>rmcp-router</code></h1>
  <a href="https://github.com/driftcell/rmcp-router/actions/workflows/ci.yml"><img src="https://github.com/driftcell/rmcp-router/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://crates.io/crates/rmcp-router"><img src="https://img.shields.io/crates/v/rmcp-router.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/rmcp-router"><img src="https://docs.rs/rmcp-router/badge.svg" alt="docs.rs"></a>
</div>

Axum-style hierarchical tool routing, first-class exposure control, manifest introspection, and optional built-in Code Mode for [`rmcp`](https://github.com/modelcontextprotocol/rust-sdk) 3.13+ MCP servers.

- **Edition**: Rust 2024
- **MSRV**: Rust 1.88
- **Workspace crates**:
  - `rmcp-router`: Core router, `McpServer`, `Exposure`, `RouterManifest`, and optional built-in `codemode` runtime.
  - `rmcp-router-macros`: `#[tool_fn]` and `tool!` procedural macros (re-exported by `rmcp-router` under the default `macros` feature).

## Features

| Feature | Default | Description |
| --- | :---: | --- |
| `macros` | yes | Re-exports `#[tool_fn]` and `tool!` from `rmcp-router-macros`. |
| `codemode` | no | Built-in Code Mode runtime: BM25F search, grouped progressive-disclosure browsing (`list_all_tools`), TypeScript `.d.ts` generation, Askama templates, and sandboxed `rquickjs` execution (`execute_code`). |
| `codemode-zh` | no | Enables `codemode` plus Jieba Chinese word segmentation (`jieba-rs`) for Han text in BM25F search (Kana and Hangul continue using overlapping bigrams). |
| `local` | no | Enables `!Send` handlers via `rmcp/local` (mutually exclusive with `codemode`, whose runtime requires `Send + Sync`). |

## Quick Start

```rust
use std::sync::Arc;

use rmcp::handler::server::wrapper::{Json, Parameters};
use rmcp::model::ToolAnnotations;
use rmcp_router::{Exposure, McpRouter, tool, tool_fn};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone)]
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
    title = "Create Pull Request",
    annotations(destructive_hint = false),
    exposure = "code_mode_only"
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

fn build_router(gh: GithubState) -> McpRouter<()> {
    let prs = McpRouter::new()
        .description("Pull request workflows")
        .annotations(ToolAnnotations::new().open_world(true))
        .route("create", tool!(create_pr))
        .with_state(gh);

    McpRouter::stateless()
        .route("ping", tool!(ping))
        .nest("github.prs", prs)
}
```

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
// Automatically forwards group descriptions and resolved `Exposure` from `RouterManifest`
// without writing anything into `Tool._meta`.
#[cfg(feature = "codemode")]
let codemode_server = router.into_codemode();
```

## Development Checks

```bash
just check
```
