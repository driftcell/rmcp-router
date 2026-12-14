//! Shared fixtures for the integration-test crates in this directory.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rmcp::{
    ErrorData as McpError,
    handler::server::wrapper::{Json, Parameters},
    model::{Tool, ToolAnnotations},
    schemars,
};
use rmcp_router::{Exposure, State, tool_fn};
use serde::{Deserialize, Serialize};

#[cfg(feature = "codemode")]
use rmcp_router::codemode::{ExecutionErrorKind, ToolBinding, ToolInvokeError, ToolInvoker};
#[cfg(feature = "codemode")]
use serde_json::{Map, Value, json};

#[cfg(not(feature = "local"))]
pub async fn run_compat<F: std::future::Future<Output = ()>>(fut: F) {
    fut.await;
}

#[cfg(feature = "local")]
pub async fn run_compat<F: std::future::Future<Output = ()>>(fut: F) {
    tokio::task::LocalSet::new().run_until(fut).await;
}

#[cfg(not(feature = "local"))]
pub fn spawn_server_task<F>(fut: F) -> tokio::task::JoinHandle<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    tokio::spawn(fut)
}

#[cfg(feature = "local")]
pub fn spawn_server_task<F>(fut: F) -> tokio::task::JoinHandle<()>
where
    F: std::future::Future<Output = ()> + 'static,
{
    tokio::task::spawn_local(fut)
}

#[cfg(not(feature = "local"))]
#[cfg(feature = "codemode")]
pub fn spawn_task<F, T>(fut: F) -> tokio::task::JoinHandle<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    tokio::spawn(fut)
}

#[cfg(feature = "local")]
#[cfg(feature = "codemode")]
pub fn spawn_task<F, T>(fut: F) -> tokio::task::JoinHandle<T>
where
    F: std::future::Future<Output = T> + 'static,
    T: 'static,
{
    tokio::task::spawn_local(fut)
}

#[derive(Clone)]
pub struct GitHubState {
    pub org: String,
    pub calls: Arc<AtomicUsize>,
}

#[derive(Clone)]
pub struct K8sState {
    pub cluster: String,
}

#[derive(Clone)]
pub struct AppState {
    pub github: GitHubState,
    pub k8s: K8sState,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct CreatePrInput {
    pub title: String,
}

#[derive(Debug, Serialize, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
pub struct PrOutput {
    pub org: String,
    pub title: String,
}

/// Create a new pull request in the configured org.
#[tool_fn(annotations(destructive_hint = false))]
pub async fn create_pr(
    State(gh): State<GitHubState>,
    Parameters(input): Parameters<CreatePrInput>,
) -> Result<Json<PrOutput>, McpError> {
    gh.calls.fetch_add(1, Ordering::SeqCst);
    Ok(Json(PrOutput { org: gh.org, title: input.title }))
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ListPodsInput {
    pub namespace: String,
}

/// List pods in a Kubernetes namespace.
#[tool_fn]
pub async fn list_pods(
    State(k8s): State<K8sState>,
    Parameters(input): Parameters<ListPodsInput>,
) -> String {
    format!("{}:{}", k8s.cluster, input.namespace)
}

/// Health check without parameters.
#[tool_fn(exposure = "direct")]
pub async fn ping() -> String {
    "pong".to_string()
}

pub async fn ok_handler() -> String {
    "ok".to_string()
}

pub fn bare_tool(name: &str, desc: &str) -> Tool {
    Tool::new(
        name.to_string(),
        desc.to_string(),
        rmcp::handler::server::common::schema_for_empty_input(),
    )
}

pub fn route_exposure(manifest: &rmcp_router::RouterManifest, path: &str) -> Option<Exposure> {
    manifest.routes.iter().find(|route| route.path == path).and_then(|route| route.exposure)
}

pub fn read_only_annotations() -> ToolAnnotations {
    ToolAnnotations::new().read_only(true).destructive(false)
}

#[cfg(feature = "codemode")]
pub struct AddInvoker;

#[cfg(feature = "codemode")]
impl ToolInvoker for AddInvoker {
    fn invoke<'a>(
        &'a self,
        mcp_tool_name: &'a str,
        arguments: Option<Map<String, Value>>,
    ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
        let name = mcp_tool_name.to_string();
        Box::pin(async move {
            if name == "math.add" {
                let map = arguments.unwrap_or_default();
                let a = map.get("a").and_then(Value::as_i64).unwrap_or(0);
                let b = map.get("b").and_then(Value::as_i64).unwrap_or(0);
                Ok(json!({ "sum": a + b }))
            } else {
                Err(ToolInvokeError {
                    kind: ExecutionErrorKind::ToolError,
                    message: format!("unknown tool {name}"),
                })
            }
        })
    }
}

#[cfg(feature = "codemode")]
pub fn add_binding() -> ToolBinding {
    ToolBinding {
        mcp_name: "math.add".to_string(),
        path_segments: vec!["tools".to_string(), "math".to_string(), "add".to_string()],
        annotations: Some(read_only_annotations()),
    }
}
