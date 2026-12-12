#![cfg(all(feature = "tracing", feature = "codemode"))]

use std::sync::{Arc, Mutex};

use rmcp::{ServiceExt, model::CallToolRequestParams};
use rmcp_router::{McpRouter, tool, tool_fn};
use tracing::subscriber::Subscriber;
use tracing::{Event, Metadata, span};

struct RecordingSubscriber {
    targets: Arc<Mutex<Vec<String>>>,
}

impl Subscriber for RecordingSubscriber {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }

    fn record(&self, _span: &span::Id, _values: &span::Record<'_>) {}

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, event: &Event<'_>) {
        self.targets.lock().unwrap().push(event.metadata().target().to_string());
    }

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

#[tool_fn(annotations(read_only_hint = true), exposure = "code_mode_only")]
async fn echo() -> String {
    "traced-ok".into()
}

#[tool_fn(exposure = "direct")]
async fn ping() -> String {
    "pong".into()
}

#[tokio::test]
async fn tracing_feature_emits_structured_codemode_and_server_events() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let targets = Arc::new(Mutex::new(Vec::new()));
            let subscriber = RecordingSubscriber { targets: Arc::clone(&targets) };
            let _guard = tracing::subscriber::set_default(subscriber);

            let codemode = McpRouter::new()
                .nest("demo", McpRouter::new().tool(tool!(echo)))
                .try_into_codemode()
                .expect("build codemode");

            let (server_io, client_io) = tokio::io::duplex(65536);
            let server_task = tokio::task::spawn_local(async move {
                let running = codemode.serve(server_io).await.expect("serve");
                let _ = running.waiting().await;
            });
            let client = ().serve(client_io).await.expect("client handshake");

            let _ = client
                .call_tool(CallToolRequestParams::new("search_tools").with_arguments(
                    serde_json::json!({ "query": "echo" }).as_object().cloned().unwrap(),
                ))
                .await
                .expect("search_tools");

            let _ = client
                .call_tool(
                    CallToolRequestParams::new("execute_code").with_arguments(
                        serde_json::json!({ "code": "return await tools.demo.echo({});" })
                            .as_object()
                            .cloned()
                            .unwrap(),
                    ),
                )
                .await
                .expect("execute_code");

            client.cancel().await.expect("cancel");
            server_task.await.expect("join");

            let direct_server = McpRouter::new().tool(tool!(ping)).into_server();
            let (server_io, client_io) = tokio::io::duplex(65536);
            let server_task = tokio::task::spawn_local(async move {
                let running = direct_server.serve(server_io).await.expect("serve direct server");
                let _ = running.waiting().await;
            });
            let client = ().serve(client_io).await.expect("direct client handshake");
            let response = client
                .call_tool(CallToolRequestParams::new("ping"))
                .await
                .expect("direct tool call");
            assert_ne!(response.is_error, Some(true));
            client.cancel().await.expect("cancel direct client");
            server_task.await.expect("join direct server");

            let recorded = targets.lock().unwrap();
            assert!(
                recorded.iter().any(|t| t == "rmcp_router::codemode"),
                "expected rmcp_router::codemode tracing events, got: {recorded:?}"
            );
            assert!(
                recorded.iter().any(|t| t == "rmcp_router::server"),
                "expected rmcp_router::server tracing events, got: {recorded:?}"
            );
        })
        .await;
}
