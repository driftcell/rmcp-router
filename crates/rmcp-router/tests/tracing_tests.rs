#![cfg(all(feature = "tracing", feature = "codemode"))]

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Mutex},
};

use rmcp::{ServiceExt, model::CallToolRequestParams};
use rmcp_router::{McpRouter, tool, tool_fn};
use tracing::field::{Field, Visit};
use tracing::subscriber::Subscriber;
use tracing::{Event, Level, Metadata, span};

#[derive(Debug)]
struct RecordedEvent {
    target: String,
    level: Level,
    fields: BTreeMap<String, String>,
}

impl RecordedEvent {
    fn field(&self, name: &str) -> Option<&str> {
        self.fields.get(name).map(String::as_str)
    }
}

#[derive(Default)]
struct FieldVisitor {
    fields: BTreeMap<String, String>,
}

impl Visit for FieldVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.fields.insert(field.name().to_string(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields.insert(field.name().to_string(), value.to_string());
    }
}

struct RecordingSubscriber {
    events: Arc<Mutex<Vec<RecordedEvent>>>,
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
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        self.events.lock().unwrap().push(RecordedEvent {
            target: event.metadata().target().to_string(),
            level: *event.metadata().level(),
            fields: visitor.fields,
        });
    }

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

fn find_event<'a>(events: &'a [RecordedEvent], target: &str, message: &str) -> &'a RecordedEvent {
    events
        .iter()
        .find(|event| event.target == target && event.field("message") == Some(message))
        .unwrap_or_else(|| panic!("missing {target} event {message:?}: {events:#?}"))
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
            let events = Arc::new(Mutex::new(Vec::new()));
            let subscriber = RecordingSubscriber { events: Arc::clone(&events) };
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
            let _ = client
                .call_tool(CallToolRequestParams::new("unregistered.secret"))
                .await
                .expect_err("unregistered tool must fail");
            client.cancel().await.expect("cancel direct client");
            server_task.await.expect("join direct server");

            let recorded = events.lock().unwrap();

            let search = find_event(&recorded, "rmcp_router::codemode", "search_tools completed");
            assert_eq!(search.level, Level::DEBUG);
            assert_eq!(search.field("matched"), Some("1"));
            assert_eq!(search.field("total_matched"), Some("1"));
            assert_eq!(search.field("format"), Some("Concise"));

            let execute = find_event(&recorded, "rmcp_router::codemode", "execute_code succeeded");
            assert_eq!(execute.level, Level::INFO);
            assert_eq!(execute.field("ok"), Some("true"));
            assert_eq!(execute.field("tool_calls"), Some("1"));
            assert_eq!(execute.field("logs_truncated"), Some("false"));
            assert!(execute.fields.contains_key("duration_ms"));

            let dispatch = recorded
                .iter()
                .find(|event| {
                    event.target == "rmcp_router::server"
                        && event.field("message") == Some("dispatching tool")
                        && event.field("tool") == Some("ping")
                })
                .unwrap_or_else(|| panic!("missing direct ping dispatch event: {recorded:#?}"));
            assert_eq!(dispatch.level, Level::DEBUG);
            assert_eq!(dispatch.field("tool"), Some("ping"));
            assert_eq!(dispatch.field("fallback"), Some("false"));
            assert_eq!(dispatch.field("route_registered"), Some("true"));

            let failure = find_event(&recorded, "rmcp_router::server", "tool call failed");
            assert_eq!(failure.level, Level::WARN);
            assert_eq!(failure.field("tool"), Some("<unregistered>"));
            assert_eq!(failure.field("route_registered"), Some("false"));
            assert!(failure.fields.contains_key("error_code"));
            assert!(!failure.fields.contains_key("error"));
        })
        .await;
}
