#![cfg(feature = "codemode")]

#[expect(dead_code)]
mod common;

use common::*;
use rmcp::ServiceExt;
use rmcp::model::CallToolRequestParams;
#[cfg(feature = "codemode")]
use rmcp_router::codemode::{
    CodeExecutor, CodeModeConfig, ExecutionConfig, ExecutionErrorKind, QuickJsExecutor,
    ToolBinding, ToolInvokeError, ToolInvoker, ValidationError,
    runtime::preprocess::preprocess_code,
};
use rmcp_router::{McpRouter, tool};
use serde_json::Map;
use serde_json::Value;
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_dag_shared_references_serialize_without_false_circular() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();

    let dag_out = executor
        .execute(
            "const shared = { x: 1, nested: [2, 3] }; return { a: shared, b: shared, list: [shared, shared] };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(dag_out.ok, "DAG serialization failed: {:?}", dag_out.error);
    assert_eq!(
        dag_out.result,
        json!({
            "a": { "x": 1, "nested": [2, 3] },
            "b": { "x": 1, "nested": [2, 3] },
            "list": [
                { "x": 1, "nested": [2, 3] },
                { "x": 1, "nested": [2, 3] }
            ]
        })
    );

    let cycle_out = executor
        .execute(
            "const c = { name: 'loop' }; c.self = c; return c;",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(cycle_out.ok, "Cycle serialization failed: {:?}", cycle_out.error);
    assert_eq!(cycle_out.result, json!({ "name": "loop", "self": "[Circular]" }));
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_with_namespace_shadowing_global_gets_suffix() {
    let executor = QuickJsExecutor::with_namespace("console");
    assert_eq!(executor.root_namespace(), "console_");
    assert_eq!(QuickJsExecutor::with_namespace("Object").root_namespace(), "Object_");
    assert_eq!(QuickJsExecutor::with_namespace("Uint8Array").root_namespace(), "Uint8Array_");
    assert_eq!(QuickJsExecutor::with_namespace("ArrayBuffer").root_namespace(), "ArrayBuffer_");
    assert_eq!(QuickJsExecutor::with_namespace("my-tools").root_namespace(), "my_tools");

    let cfg = ExecutionConfig::default();
    let out = executor
        .execute(
            "console.log('ready'); return Object.keys(console_);",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(out.ok, "empty-bindings execution failed: {:?}", out.error);
    assert_eq!(out.result, json!([]));
    assert_eq!(out.logs.len(), 1);
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_console_logs_keep_head_and_rolling_tail() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().max_console_entries(4).max_console_bytes(10_000).build();
    let out = executor
        .execute(
            "for (const word of ['zero', 'one', 'two', 'three', 'four', 'five']) console.log(word); return 'done';",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(out.ok, "console execution failed: {:?}", out.error);
    let messages: Vec<&str> = out.logs.iter().map(|entry| entry.message.as_str()).collect();
    assert_eq!(messages, ["zero", "one", "four", "five"]);
    assert!(out.logs_truncated);
    let omission = out.logs_omission.expect("missing logs omission metadata");
    assert_eq!(omission.omitted_entries, 2);
    assert_eq!(omission.omitted_bytes, "two".len() + "three".len());
    assert_eq!(omission.head_entries, 2);
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_survives_user_mutating_builtins_and_validates_non_object_tool_args() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();
    let bindings = vec![add_binding()];

    // 1. User clobbers global built-ins before calling tool, console.log, and returning.
    let clobber_out = executor
        .execute(
            r#"
            globalThis.JSON = null;
            globalThis.Error = null;
            globalThis.WeakSet = null;
            globalThis.Object = null;
            globalThis.Array = null;
            const res = await tools.math.add({ a: 10, b: 32 });
            console.log("computed", res);
            return res;
            "#,
            &bindings,
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(clobber_out.ok, "Expected success despite clobbered globals: {:?}", clobber_out.error);
    assert_eq!(clobber_out.result, json!({ "sum": 42 }));
    assert_eq!(clobber_out.logs.len(), 1);

    // 2. Passing function / array / primitive to a tool produces RuntimeError (not Internal).
    for bad_call in [
        "return await tools.math.add(() => {});",
        "return await tools.math.add([1, 2]);",
        "return await tools.math.add(123);",
    ] {
        let out = executor
            .execute(bad_call, &bindings, Arc::new(AddInvoker), &cfg, CancellationToken::new())
            .await;
        assert!(!out.ok);
        let err = out.error.expect("expected error");
        assert_eq!(err.kind, ExecutionErrorKind::RuntimeError, "for call: {bad_call}");
        assert!(
            err.message.contains("expects an object argument"),
            "unexpected message for {bad_call}: {}",
            err.message
        );
    }

    // 3. Empty bindings still define frozen `globalThis.tools`.
    let empty_out = executor
        .execute(
            "return { kind: typeof tools, frozen: Object.isFrozen(tools), keys: Object.keys(tools) };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(empty_out.ok, "Empty bindings failed: {:?}", empty_out.error);
    assert_eq!(empty_out.result, json!({ "kind": "object", "frozen": true, "keys": [] }));
}
#[cfg(feature = "codemode")]
#[test]
fn preprocess_handles_braces_in_template_strings_and_strips_ts_in_interpolations() {
    let src = r#"const obj: Record<string, string> = { "}": "brace" };
const val: unknown = 41;
const msg: string = `${obj["}"]} => ${(val as number) + 1}`;
return msg;"#;

    let processed = preprocess_code(src, true);
    assert_eq!(processed.lines().count(), src.lines().count(), "line numbers must be preserved");
    assert!(
        processed.contains(r#"${obj["}"]}"#),
        "brace inside string in template broke scanning: {processed}"
    );
    assert!(
        !processed.contains("as number"),
        "TS `as number` inside interpolation was not stripped: {processed}"
    );
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_dropping_execute_future_aborts_inflight_tool_task() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    struct DropTrackInvoker {
        started: Arc<Notify>,
        dropped: Arc<AtomicBool>,
        dropped_notify: Arc<Notify>,
    }

    struct DropFlag {
        flag: Arc<AtomicBool>,
        notify: Arc<Notify>,
    }

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.flag.store(true, Ordering::SeqCst);
            self.notify.notify_waiters();
        }
    }

    impl ToolInvoker for DropTrackInvoker {
        fn invoke<'a>(
            &'a self,
            _mcp_tool_name: &'a str,
            _arguments: Option<Map<String, Value>>,
        ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
            let started = Arc::clone(&self.started);
            let dropped = Arc::clone(&self.dropped);
            let dropped_notify = Arc::clone(&self.dropped_notify);
            Box::pin(async move {
                let _guard = DropFlag { flag: dropped, notify: dropped_notify };
                started.notify_one();
                std::future::pending::<()>().await;
                Ok(Value::Null)
            })
        }
    }

    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_notify = Arc::new(Notify::new());
    let invoker = Arc::new(DropTrackInvoker {
        started: Arc::clone(&started),
        dropped: Arc::clone(&dropped),
        dropped_notify: Arc::clone(&dropped_notify),
    });

    let binding = ToolBinding {
        mcp_name: "slow.hang".to_string(),
        path_segments: vec!["tools".to_string(), "slow".to_string(), "hang".to_string()],
        annotations: Some(read_only_annotations()),
    };
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().timeout(Duration::from_secs(10)).build();

    let bindings = [binding];
    let mut exec_fut = executor.execute(
        "return await tools.slow.hang();",
        &bindings,
        invoker,
        &cfg,
        CancellationToken::new(),
    );

    // Poll until the inner tool has started, then drop `exec_fut` without cancelling the token.
    tokio::select! {
        _ = &mut exec_fut => panic!("pending tool unexpectedly completed"),
        () = started.notified() => {}
    }
    drop(exec_fut);

    if !dropped.load(Ordering::SeqCst) {
        tokio::time::timeout(Duration::from_secs(2), dropped_notify.notified())
            .await
            .expect("dropping QuickJsExecutor::execute future must abort in-flight tool task");
    }
    assert!(dropped.load(Ordering::SeqCst));
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_unawaited_tool_call_does_not_stall_until_deadline() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    struct FireAndForgetInvoker {
        started: Arc<AtomicBool>,
        started_notify: Arc<Notify>,
        dropped: Arc<AtomicBool>,
        dropped_notify: Arc<Notify>,
    }

    struct DropFlag {
        flag: Arc<AtomicBool>,
        notify: Arc<Notify>,
    }

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.flag.store(true, Ordering::SeqCst);
            self.notify.notify_waiters();
        }
    }

    impl ToolInvoker for FireAndForgetInvoker {
        fn invoke<'a>(
            &'a self,
            mcp_tool_name: &'a str,
            _arguments: Option<Map<String, Value>>,
        ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
            let started = Arc::clone(&self.started);
            let started_notify = Arc::clone(&self.started_notify);
            let dropped = Arc::clone(&self.dropped);
            let dropped_notify = Arc::clone(&self.dropped_notify);
            let name = mcp_tool_name.to_string();
            Box::pin(async move {
                if name == "slow.wait_started" {
                    let notified = started_notify.notified();
                    if !started.load(Ordering::SeqCst) {
                        notified.await;
                    }
                    return Ok(Value::Null);
                }
                let _guard = DropFlag { flag: dropped, notify: dropped_notify };
                started.store(true, Ordering::SeqCst);
                started_notify.notify_waiters();
                std::future::pending::<()>().await;
                Ok(Value::Null)
            })
        }
    }

    let started = Arc::new(AtomicBool::new(false));
    let started_notify = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_notify = Arc::new(Notify::new());
    let invoker = Arc::new(FireAndForgetInvoker {
        started: Arc::clone(&started),
        started_notify: Arc::clone(&started_notify),
        dropped: Arc::clone(&dropped),
        dropped_notify: Arc::clone(&dropped_notify),
    });

    let bindings = vec![
        ToolBinding {
            mcp_name: "slow.hang".to_string(),
            path_segments: vec!["tools".to_string(), "slow".to_string(), "hang".to_string()],
            annotations: Some(read_only_annotations()),
        },
        ToolBinding {
            mcp_name: "slow.wait_started".to_string(),
            path_segments: vec![
                "tools".to_string(),
                "slow".to_string(),
                "wait_started".to_string(),
            ],
            annotations: Some(read_only_annotations()),
        },
    ];
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().timeout(Duration::from_secs(5)).build();

    let start = std::time::Instant::now();
    let out = executor
        .execute(
            "tools.slow.hang(); await tools.slow.wait_started(); return 'fast';",
            &bindings,
            invoker,
            &cfg,
            CancellationToken::new(),
        )
        .await;
    let elapsed = start.elapsed();

    assert!(out.ok, "unawaited tool call failed: {:?}", out.error);
    assert_eq!(out.result, json!("fast"));
    assert!(
        elapsed < Duration::from_secs(2),
        "unawaited tool call stalled until deadline: {elapsed:?}"
    );

    let notified = dropped_notify.notified();
    if !dropped.load(Ordering::SeqCst) {
        tokio::time::timeout(Duration::from_secs(2), notified)
            .await
            .expect("background tool task should be aborted after script returns");
    }
    assert!(dropped.load(Ordering::SeqCst));
}
#[cfg(all(feature = "codemode", feature = "local"))]
#[tokio::test]
async fn quickjs_local_invocation_panic_returns_structured_internal_error() {
    struct PanicInvoker;

    impl ToolInvoker for PanicInvoker {
        fn invoke<'a>(
            &'a self,
            _mcp_tool_name: &'a str,
            _arguments: Option<Map<String, Value>>,
        ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
            Box::pin(async move { panic!("local invoker panic") })
        }
    }

    let out = QuickJsExecutor::new()
        .execute(
            "return await tools.math.add({ a: 20, b: 22 });",
            &[add_binding()],
            Arc::new(PanicInvoker),
            &ExecutionConfig::default(),
            CancellationToken::new(),
        )
        .await;
    assert!(!out.ok);
    assert_eq!(out.error.expect("panic error").kind, ExecutionErrorKind::Internal);
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_max_concurrent_executions_bounds_concurrency() {
    run_compat(async {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Notify;

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());

        let active_c = Arc::clone(&active);
        let peak_c = Arc::clone(&peak);
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);

        let router: McpRouter<()> = McpRouter::new().nest(
            "gate",
            McpRouter::new().route(
                "wait",
                (bare_tool("wait", "Wait on gate").annotate(read_only_annotations()), move || {
                    let active = Arc::clone(&active_c);
                    let peak = Arc::clone(&peak_c);
                    let entered = Arc::clone(&entered_c);
                    let release = Arc::clone(&release_c);
                    async move {
                        let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(cur, Ordering::SeqCst);
                        entered.notify_one();
                        release.notified().await;
                        active.fetch_sub(1, Ordering::SeqCst);
                        "done".to_string()
                    }
                }),
            ),
        );

        let cfg = CodeModeConfig::builder()
            .execution(ExecutionConfig::builder().max_concurrent_executions(1).build())
            .build();
        let cm = router.into_server().codemode().config(cfg).try_build().expect("valid codemode");

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        struct ObserveSecondCall {
            inner: tokio::io::DuplexStream,
            seen: Arc<AtomicUsize>,
            notify: Arc<Notify>,
        }

        impl tokio::io::AsyncRead for ObserveSecondCall {
            fn poll_read(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &mut tokio::io::ReadBuf<'_>,
            ) -> std::task::Poll<std::io::Result<()>> {
                let result = std::pin::Pin::new(&mut self.inner).poll_read(cx, buf);
                if result.is_ready()
                    && buf.filled().windows(b"second-call".len()).any(|window| window == b"second-call")
                {
                    self.seen.store(1, Ordering::SeqCst);
                    self.notify.notify_one();
                }
                result
            }
        }

        impl tokio::io::AsyncWrite for ObserveSecondCall {
            fn poll_write(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
                buf: &[u8],
            ) -> std::task::Poll<std::io::Result<usize>> {
                std::pin::Pin::new(&mut self.inner).poll_write(cx, buf)
            }

            fn poll_flush(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<std::io::Result<()>> {
                std::pin::Pin::new(&mut self.inner).poll_flush(cx)
            }

            fn poll_shutdown(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<std::io::Result<()>> {
                std::pin::Pin::new(&mut self.inner).poll_shutdown(cx)
            }
        }

        let second_seen = Arc::new(AtomicUsize::new(0));
        let second_notify = Arc::new(Notify::new());
        let observed_io = ObserveSecondCall {
            inner: server_io,
            seen: Arc::clone(&second_seen),
            notify: Arc::clone(&second_notify),
        };
        let server_task = spawn_server_task(async move {
            let running = cm.serve(observed_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = Arc::new(().serve(client_io).await.expect("client"));

        let call1 = {
            let client = Arc::clone(&client);
            spawn_task(async move {
                client
                    .call_tool(
                        CallToolRequestParams::new("execute_code").with_arguments(
                            serde_json::from_value(
                                json!({ "code": "return await tools.gate.wait();" }),
                            )
                            .unwrap(),
                        ),
                    )
                    .await
                    .expect("call 1")
            })
        };

        let mut call1 = call1;
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                result = &mut call1 => {
                    let result = result.expect("join 1 before gate");
                    panic!("call 1 finished before entering the gate: {result:?}");
                }
                () = entered.notified() => {}
            }
        })
        .await
        .expect("call 1 did not enter the gate before the deadline");

        // Launch execution #2; it must wait for #1 rather than running concurrently.
        let mut call2 = {
            let client = Arc::clone(&client);
            spawn_task(async move {
                client
                    .call_tool(
                        CallToolRequestParams::new("execute_code").with_arguments(
                            serde_json::from_value(
                                json!({ "code": "/* second-call */ return await tools.gate.wait();" }),
                            )
                            .unwrap(),
                        ),
                    )
                    .await
                    .expect("call 2")
            })
        };

        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                result = &mut call2 => {
                    let result = result.expect("join 2 before admission");
                    panic!("call 2 finished before server admission: {result:?}");
                }
                () = second_notify.notified() => {}
            }
        })
        .await
        .expect("call 2 was not read by the server before the deadline");
        assert_eq!(second_seen.load(Ordering::SeqCst), 1);
        assert!(!call2.is_finished(), "call 2 must still be pending on the permit");
        assert_eq!(peak.load(Ordering::SeqCst), 1, "concurrency limit 1 must not be exceeded");

        // Release #1, then wait for #2 to enter and release #2.
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                result = &mut call2 => {
                    let result = result.expect("join 2 before gate");
                    panic!("call 2 finished before entering the gate: {result:?}");
                }
                () = entered.notified() => {}
            }
        })
        .await
        .expect("call 2 did not enter the gate before the deadline");
        assert_eq!(peak.load(Ordering::SeqCst), 1, "peak concurrency must remain 1");
        release.notify_one();

        let res1 = call1.await.expect("join 1");
        let res2 = call2.await.expect("join 2");
        assert_ne!(res1.is_error, Some(true));
        assert_ne!(res2.is_error, Some(true));
        assert_eq!(peak.load(Ordering::SeqCst), 1);

        let client = Arc::try_unwrap(client).expect("single client owner");
        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_serialization_edge_cases_invalid_date_proto_depth_and_clobbered_prototypes() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();

    // 1. Invalid Date -> null, valid Date -> ISO string.
    let date_out = executor
        .execute(
            "return { invalid: new Date(NaN), epoch: new Date(0) };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(date_out.ok, "Date serialization failed: {:?}", date_out.error);
    assert_eq!(date_out.result, json!({ "invalid": null, "epoch": "1970-01-01T00:00:00.000Z" }));

    // 2. Own "__proto__" property is preserved cleanly without mutating prototype chain.
    let proto_out = executor
        .execute(
            r#"return JSON.parse('{"__proto__":{"polluted":1},"ok":true}');"#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(proto_out.ok, "__proto__ serialization failed: {:?}", proto_out.error);
    assert_eq!(proto_out.result, json!({ "__proto__": { "polluted": 1 }, "ok": true }));

    // 3. Clobbered prototype methods on BigInt / Set / Map / Array / Date / Number still serialize.
    let clobber_out = executor
        .execute(
            r#"
            BigInt.prototype.toString = () => { throw new Error("boom"); };
            Set.prototype[Symbol.iterator] = () => { throw new Error("boom"); };
            Map.prototype[Symbol.iterator] = () => { throw new Error("boom"); };
            Array.prototype.push = () => { throw new Error("boom"); };
            Array.prototype.join = () => { throw new Error("boom"); };
            Date.prototype.getTime = () => { throw new Error("boom"); };
            Number.isNaN = () => { throw new Error("boom"); };
            console.log("safe", 123n);
            return {
                big: 42n,
                set: new Set([1, 2]),
                map: new Map([["k", "v"]]),
                badDate: new Date(NaN),
            };
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(clobber_out.ok, "Clobbered prototypes failed: {:?}", clobber_out.error);
    assert_eq!(
        clobber_out.result,
        json!({
            "big": "42n",
            "set": [1, 2],
            "map": { "k": "v" },
            "badDate": null
        })
    );
    assert_eq!(clobber_out.logs.len(), 1);
    assert!(clobber_out.logs[0].message.contains("safe 123"));

    // 4. Deep nesting (> 64 levels) terminates with "[MaxDepth]" instead of overflowing stack.
    let depth_out = executor
        .execute(
            r#"
            let root = {};
            let cur = root;
            for (let i = 0; i < 80; i++) {
                cur.next = {};
                cur = cur.next;
            }
            return root;
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(depth_out.ok, "Deep nesting serialization failed: {:?}", depth_out.error);
    let serialized = depth_out.result.to_string();
    assert!(
        serialized.contains("[MaxDepth]"),
        "expected [MaxDepth] sentinel in deeply nested output: {serialized}"
    );
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_malformed_tool_args_do_not_consume_tool_call_quota() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().max_tool_calls(1).build();
    let bindings = vec![add_binding()];

    let out = executor
        .execute(
            r#"
            let caught = 0;
            try { await tools.math.add(new Date()); } catch (_) { caught++; }
            try { await tools.math.add([1, 2]); } catch (_) { caught++; }
            const res = await tools.math.add({ a: 20, b: 22 });
            return { caught, sum: res.sum };
            "#,
            &bindings,
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(out.ok, "Valid call after malformed calls should succeed: {:?}", out.error);
    assert_eq!(out.result, json!({ "caught": 2, "sum": 42 }));
    assert_eq!(out.tool_calls, 1);
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_preprocesses_interpolation_edges_and_enforces_budget() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();
    let out = executor
        .execute(
            r#"
            const s = `${/'/.test(String.fromCharCode(39))}`;
            const n: number = 1;
            const x: number = 2;
            const a = 1, b = 2, c = 0;
            function f(value) { return value; }
            return {
                regex: s,
                n,
                nonNull: `${x!}`,
                comparison: `${a < b > (c)}`,
                generic: `${f<number>(c)}`,
            };
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(out.ok, "interpolation preprocessing failed: {:?}", out.error);
    assert_eq!(
        out.result,
        json!({ "regex": "true", "n": 1, "nonNull": "2", "comparison": "true", "generic": "0" })
    );

    let mut deeply_nested = "return 1;".to_string();
    for _ in 0..40 {
        deeply_nested = format!("return `outer ${{{deeply_nested}}}`;");
    }
    let limited = executor
        .execute(&deeply_nested, &[], Arc::new(AddInvoker), &cfg, CancellationToken::new())
        .await;
    assert!(!limited.ok);
    assert_eq!(limited.error.expect("budget error").kind, ExecutionErrorKind::StepLimit);

    let cancelled = CancellationToken::new();
    cancelled.cancel();
    let cancelled_out =
        executor.execute(&deeply_nested, &[], Arc::new(AddInvoker), &cfg, cancelled).await;
    assert_eq!(
        cancelled_out.error.expect("cancellation error").kind,
        ExecutionErrorKind::Cancelled,
        "cancelled requests must not spend work in preprocessing"
    );
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn codemode_rejects_shadowed_global_root_namespace_and_classifies_oom() {
    for bad_ns in ["console", "Promise", "globalThis", "JSON"] {
        let cfg = CodeModeConfig::builder().namespace(bad_ns).build();
        let err = McpRouter::<()>::new()
            .route("ping", (bare_tool("ping", "Ping"), ok_handler))
            .into_server()
            .codemode()
            .config(cfg)
            .try_build()
            .err()
            .expect("expected validation error for shadowed global namespace");
        match err {
            rmcp_router::codemode::CodeModeError::Validation(errors) => {
                assert!(
                    errors
                        .iter()
                        .any(|e| matches!(e, ValidationError::InvalidRootNamespace { .. })),
                    "expected InvalidRootNamespace for {bad_ns}, got: {errors:?}"
                );
            }
            other => panic!("unexpected error for {bad_ns}: {other}"),
        }
    }

    // Runtime OOM is classified as MemoryLimit, while `throw null` remains RuntimeError.
    let executor = QuickJsExecutor::new();
    let oom_cfg = ExecutionConfig::builder().memory_limit(2 * 1024 * 1024).build();
    let oom_out = executor
        .execute(
            "const a = []; while (true) { a.push(new Array(1024).fill(1)); }",
            &[],
            Arc::new(AddInvoker),
            &oom_cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(!oom_out.ok);
    let oom_err = oom_out.error.expect("expected OOM error");
    assert_eq!(
        oom_err.kind,
        ExecutionErrorKind::MemoryLimit,
        "expected MemoryLimit, got: {oom_err:?}"
    );

    let throw_null = executor
        .execute("throw null;", &[], Arc::new(AddInvoker), &oom_cfg, CancellationToken::new())
        .await;
    assert!(!throw_null.ok);
    assert_eq!(throw_null.error.unwrap().kind, ExecutionErrorKind::RuntimeError);
}
#[cfg(feature = "codemode")]
#[tokio::test]
async fn audit_verified_quickjs_unresolved_promise_releases_permit_and_thread() {
    use std::time::Duration;

    use rmcp::ServiceExt;
    use rmcp::model::CallToolRequestParams;
    use rmcp_router::codemode::{CodeModeConfig, ExecutionConfig};
    use serde_json::json;

    run_compat(async {
        let cfg = CodeModeConfig::builder()
            .execution(
                ExecutionConfig::builder()
                    .timeout(Duration::from_millis(120))
                    .max_concurrent_executions(1)
                    .build(),
            )
            .build();
        let cm = McpRouter::new()
            .route("sys.ping", tool!(ping))
            .into_server()
            .codemode()
            .config(cfg)
            .try_build()
            .expect("valid codemode");

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res1 = client
            .call_tool(CallToolRequestParams::new("execute_code").with_arguments(
                serde_json::from_value(json!({ "code": "return new Promise(() => {});" })).unwrap(),
            ))
            .await
            .expect("call 1");
        assert_eq!(res1.is_error, Some(true));

        let res2 =
            tokio::time::timeout(
                Duration::from_secs(2),
                client.call_tool(CallToolRequestParams::new("execute_code").with_arguments(
                    serde_json::from_value(json!({ "code": "return 42;" })).unwrap(),
                )),
            )
            .await
            .expect("second execute_code must not hang on leaked permit")
            .expect("call 2");
        assert_ne!(res2.is_error, Some(true));
        let text2 = res2.content[0].as_text().unwrap().text.as_str();
        assert!(text2.contains("42"), "expected result 42: {text2}");

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

struct SlowToolInvoker;

impl ToolInvoker for SlowToolInvoker {
    fn invoke<'a>(
        &'a self,
        _mcp_tool_name: &'a str,
        _arguments: Option<Map<String, Value>>,
    ) -> rmcp_router::BoxFuture<'a, Result<Value, ToolInvokeError>> {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok(json!({ "ok": true }))
        })
    }
}

fn slow_tool_binding() -> ToolBinding {
    ToolBinding {
        mcp_name: "slow".to_string(),
        path_segments: vec!["tools".to_string(), "slow".to_string()],
        annotations: Some(read_only_annotations()),
    }
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_deeply_nested_parens_execute_without_false_step_limit() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();
    let depth = 500;
    let code = format!("return {}42{};", "(".repeat(depth), ")".repeat(depth));

    let out =
        executor.execute(&code, &[], Arc::new(AddInvoker), &cfg, CancellationToken::new()).await;
    assert!(out.ok, "deeply nested parens failed: {:?}", out.error);
    assert_eq!(out.result, json!(42));
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_typescript_preprocessing_is_bounded_by_timeout() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::builder().timeout(Duration::from_millis(1)).max_steps(0).build();
    let code = format!("/*{}*/ return 42;", "a".repeat(8 * 1024 * 1024));

    let start = std::time::Instant::now();
    let out =
        executor.execute(&code, &[], Arc::new(AddInvoker), &cfg, CancellationToken::new()).await;
    assert!(!out.ok, "8MB source must not complete within 1ms timeout");
    assert_eq!(
        out.error.expect("timeout error").kind,
        ExecutionErrorKind::Timeout,
        "expected Timeout including preprocessing time"
    );
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "execution took {:?}, timeout did not bound preprocessing promptly",
        start.elapsed()
    );
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_microtask_loop_interrupts_map_to_timeout_and_step_limit() {
    let executor = QuickJsExecutor::new();
    let bindings = [slow_tool_binding()];
    let source = "queueMicrotask(() => { while (true) {} }); return await tools.slow({});";

    let timeout_cfg =
        ExecutionConfig::builder().timeout(Duration::from_millis(300)).max_steps(0).build();
    let out = executor
        .execute(
            source,
            &bindings,
            Arc::new(SlowToolInvoker),
            &timeout_cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(!out.ok);
    let err = out.error.expect("timeout error");
    assert_eq!(err.kind, ExecutionErrorKind::Timeout, "unexpected error: {err:?}");

    let steps_cfg =
        ExecutionConfig::builder().timeout(Duration::from_secs(5)).max_steps(2_000).build();
    let out = executor
        .execute(source, &bindings, Arc::new(SlowToolInvoker), &steps_cfg, CancellationToken::new())
        .await;
    assert!(!out.ok);
    let err = out.error.expect("step limit error");
    assert_eq!(err.kind, ExecutionErrorKind::StepLimit, "unexpected error: {err:?}");
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_microtask_thrown_values_and_cancellation_are_classified() {
    let executor = QuickJsExecutor::new();
    let bindings = [slow_tool_binding()];
    let source = "queueMicrotask(() => { while (true) {} }); return await tools.slow({});";

    for (microtask_src, expected_fragment) in [
        (
            "queueMicrotask(() => { throw 'microtask boom'; }); return await tools.slow({});",
            "microtask boom",
        ),
        (
            "queueMicrotask(() => { throw new Error('async job failure'); }); return await tools.slow({});",
            "async job failure",
        ),
    ] {
        let out = executor
            .execute(
                microtask_src,
                &bindings,
                Arc::new(SlowToolInvoker),
                &ExecutionConfig::default(),
                CancellationToken::new(),
            )
            .await;
        assert!(!out.ok);
        let err = out.error.expect("job error");
        assert_eq!(err.kind, ExecutionErrorKind::RuntimeError, "unexpected error: {err:?}");
        assert!(
            err.message.contains(expected_fragment),
            "expected '{expected_fragment}' in message: {}",
            err.message
        );
    }

    let cancel_token = CancellationToken::new();
    let cancel_bg = cancel_token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(60)).await;
        cancel_bg.cancel();
    });
    let cancel_cfg =
        ExecutionConfig::builder().timeout(Duration::from_secs(5)).max_steps(0).build();
    let out = executor
        .execute(source, &bindings, Arc::new(SlowToolInvoker), &cancel_cfg, cancel_token)
        .await;
    assert!(!out.ok);
    let err = out.error.expect("cancellation error");
    assert_eq!(err.kind, ExecutionErrorKind::Cancelled, "unexpected error: {err:?}");
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_non_error_thrown_values_format_cleanly_without_pointers() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();

    let obj_out = executor
        .execute(
            "throw { code: 123, detail: 'bad input' };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(!obj_out.ok);
    let obj_err = obj_out.error.expect("object throw error");
    assert_eq!(obj_err.kind, ExecutionErrorKind::RuntimeError);
    assert!(
        obj_err.message.contains("\"code\":123") || obj_err.message.contains("123"),
        "expected object contents in message: {}",
        obj_err.message
    );
    assert!(!obj_err.message.contains("0x"), "pointer leaked in message: {}", obj_err.message);

    let str_out = executor
        .execute(
            "throw 'plain string failure';",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(!str_out.ok);
    let str_err = str_out.error.expect("string throw error");
    assert_eq!(str_err.kind, ExecutionErrorKind::RuntimeError);
    assert!(
        str_err.message.contains("plain string failure"),
        "unexpected message: {}",
        str_err.message
    );
    assert!(
        !str_err.message.contains("String(Ok(") && !str_err.message.contains("0x"),
        "debug representation leaked: {}",
        str_err.message
    );

    let hostile_out = executor
        .execute(
            r#"
            globalThis.JSON = null;
            throw {
                code: 123,
                toString() { throw new Error('toString trap'); }
            };
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(!hostile_out.ok);
    let hostile_err = hostile_out.error.expect("hostile throw error");
    assert_eq!(hostile_err.kind, ExecutionErrorKind::RuntimeError);
    assert!(
        hostile_err.message.contains("123") && !hostile_err.message.contains("0x"),
        "hostile object not serialized cleanly: {}",
        hostile_err.message
    );
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn quickjs_serialization_throwing_getters_and_proxy_traps_preserve_return() {
    let executor = QuickJsExecutor::new();
    let cfg = ExecutionConfig::default();

    let getter_out = executor
        .execute(
            "return { ok: 1, get bad() { throw new Error('x'); } };",
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(getter_out.ok, "getter case failed: {:?}", getter_out.error);
    assert_eq!(getter_out.result, json!({ "ok": 1 }));

    let proxy_arr_out = executor
        .execute(
            r#"
            return new Proxy([1, 2, 3], {
                get(t, k) {
                    if (k === 'length') throw new Error('len');
                    return Reflect.get(t, k);
                }
            });
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(proxy_arr_out.ok, "proxy array failed: {:?}", proxy_arr_out.error);
    assert!(proxy_arr_out.result.is_array(), "expected array result: {}", proxy_arr_out.result);

    let elem_trap_out = executor
        .execute(
            r#"
            return new Proxy([1, 2, 3], {
                get(t, k) {
                    if (k === '1') throw new Error('idx');
                    return Reflect.get(t, k);
                }
            });
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(elem_trap_out.ok, "element trap proxy array failed: {:?}", elem_trap_out.error);
    assert_eq!(elem_trap_out.result, json!([1, null, 3]));

    let both_throw_out = executor
        .execute(
            r#"
            return new Proxy({}, {
                ownKeys() { throw new Error('ownKeys trap'); },
                get(t, k) {
                    if (k === Symbol.toPrimitive || k === 'toString' || k === 'valueOf') {
                        return () => { throw new Error('string trap'); };
                    }
                    return Reflect.get(t, k);
                }
            });
            "#,
            &[],
            Arc::new(AddInvoker),
            &cfg,
            CancellationToken::new(),
        )
        .await;
    assert!(both_throw_out.ok, "fallback must not throw: {:?}", both_throw_out.error);
    assert_eq!(both_throw_out.result, Value::Null);
}
