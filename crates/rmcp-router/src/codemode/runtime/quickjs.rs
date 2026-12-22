//! QuickJS-backed implementation of [`CodeExecutor`].
//!
//! [`QuickJsExecutor`] evaluates each request in a fresh restricted `rquickjs` runtime on a
//! blocking thread. It installs only the current catalog's tool bindings, freezes the generated
//! namespace and `console` objects, removes shared-memory globals, and converts tool responses
//! and return values to JSON. No JavaScript state is intentionally reused between executions.
//!
//! # Processing pipeline
//!
//! 1. Remove one outer Markdown fence and, when configured, erasable TypeScript syntax.
//! 2. Create a fresh runtime with the configured memory and stack limits.
//! 3. Install interrupt checks for cancellation, wall-clock deadline, and step budget.
//! 4. Install frozen `console.*` functions and null-prototype tool namespaces.
//! 5. Evaluate the source as an async function and bridge tool calls through [`ToolInvoker`].
//! 6. Normalize the return value and return an [`ExecuteOutput`], including logs and errors.
//!
//! # Security model
//!
//! This is resource-constrained **in-process** execution, not an operating-system security
//! boundary. There are no default filesystem or network APIs, but a runtime or host bug still
//! shares the server process. Use external isolation for hostile multi-tenant workloads. Tool
//! policies depend on accurate MCP annotations and are not authorization. See the module and crate documentation for sandbox boundaries and threat model notes.

use std::cell::RefCell;
use std::collections::HashMap;
#[cfg(feature = "local")]
use std::future::Future;
#[cfg(feature = "local")]
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rquickjs::atom::PredefinedAtom;
use rquickjs::context::intrinsic::{
    Date, Eval, Json, MapSet, Promise as PromiseIntrinsic, Proxy, RegExp, RegExpCompiler,
    TypedArrays,
};
use rquickjs::function::Async;
use rquickjs::{
    AsyncContext, AsyncRuntime, CatchResultExt, CaughtError, Coerced, Ctx, Exception, FromJs,
    Function, Promise, Value as JsValue,
};
use serde_json::{Map, Value};
#[cfg(not(feature = "local"))]
use tokio::runtime::Handle;
use tokio_util::sync::CancellationToken;

use crate::codemode::config::ExecutionConfig;
use crate::codemode::error::ExecutionErrorKind;
#[cfg(feature = "local")]
use crate::codemode::runtime::ToolInvokeError;
use crate::codemode::runtime::console::ConsoleCollector;
use crate::codemode::runtime::preprocess::try_preprocess_code;
use crate::codemode::runtime::{
    CodeExecutor, ConsoleLevel, ExecuteError, ExecuteOutput, ToolBinding, ToolInvoker,
    explicitly_non_destructive, read_only_allowed,
};

#[cfg(feature = "local")]
struct LocalInvokeReq {
    mcp_name: String,
    arguments: Option<Map<String, Value>>,
    reply: tokio::sync::oneshot::Sender<Result<Value, ToolInvokeError>>,
}

#[cfg(feature = "local")]
#[derive(Clone)]
struct ToolBridge {
    tx: tokio::sync::mpsc::UnboundedSender<LocalInvokeReq>,
}

#[cfg(not(feature = "local"))]
#[derive(Clone)]
struct ToolBridge {
    invoker: Arc<dyn ToolInvoker>,
    outer_handle: Handle,
}

#[cfg(feature = "local")]
struct LocalInvocation {
    future: Pin<Box<dyn Future<Output = Result<Value, ToolInvokeError>>>>,
    reply: tokio::sync::oneshot::Sender<Result<Value, ToolInvokeError>>,
}

#[cfg(feature = "local")]
async fn drive_local_invocations(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<LocalInvokeReq>,
    invoker: Arc<dyn ToolInvoker>,
    cancel: CancellationToken,
    deadline: Instant,
) {
    let mut in_flight: Vec<LocalInvocation> = Vec::new();
    let mut rx_closed = false;
    std::future::poll_fn(|cx| {
        let stopped = cancel.is_cancelled() || Instant::now() >= deadline;
        if !rx_closed && !stopped {
            loop {
                match rx.poll_recv(cx) {
                    std::task::Poll::Ready(Some(req)) => {
                        if req.reply.is_closed()
                            || cancel.is_cancelled()
                            || Instant::now() >= deadline
                        {
                            continue;
                        }
                        let invoker = Arc::clone(&invoker);
                        let LocalInvokeReq { mcp_name, arguments, reply } = req;
                        in_flight.push(LocalInvocation {
                            future: Box::pin(
                                async move { invoker.invoke(&mcp_name, arguments).await },
                            ),
                            reply,
                        });
                    }
                    std::task::Poll::Ready(None) => {
                        rx_closed = true;
                        break;
                    }
                    std::task::Poll::Pending => break,
                }
            }
        }

        let mut i = 0;
        while i < in_flight.len() {
            if stopped
                || cancel.is_cancelled()
                || Instant::now() >= deadline
                || in_flight[i].reply.poll_closed(cx).is_ready()
            {
                drop(in_flight.swap_remove(i));
                continue;
            }
            let poll = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                in_flight[i].future.as_mut().poll(cx)
            }));
            match poll {
                Ok(std::task::Poll::Ready(result)) => {
                    let invocation = in_flight.swap_remove(i);
                    let _ = invocation.reply.send(result);
                }
                Ok(std::task::Poll::Pending) => i += 1,
                Err(_) => {
                    let invocation = in_flight.swap_remove(i);
                    let _ = invocation.reply.send(Err(ToolInvokeError {
                        kind: ExecutionErrorKind::Internal,
                        message: "tool invocation panicked while being polled".to_string(),
                    }));
                }
            }
        }

        // Stay pending so `tokio::select!` always finishes via `blocking_fut`, timeout, or cancel,
        // dropping all remaining in-flight `!Send` tool futures on exit.
        std::task::Poll::<()>::Pending
    })
    .await;
}

type SafeIntrinsics =
    (Date, Eval, RegExpCompiler, RegExp, Json, Proxy, MapSet, TypedArrays, PromiseIntrinsic);

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaughtPhase {
    Compile,
    Runtime,
}

const TOOL_ERROR_ID_PROP: &str = "__codemode_tool_error_id";

/// Default resource-constrained JavaScript executor backed by `rquickjs` (quickjs-ng).
///
/// This type is available with `quickjs` and is installed automatically by
/// [`CodeModeBuilder::build`](crate::codemode::CodeModeBuilder::build) when no custom executor is supplied.
/// It is a stateless unit struct: each call to [`CodeExecutor::execute`] creates a fresh runtime
/// and blocking task. [`CodeModeBuilder`](crate::codemode::CodeModeBuilder) installs the shared
/// concurrency limiter internally.
///
/// # Tool policies and errors
///
/// Only the supplied [`ToolBinding`] list is callable. `read_only_only` permits tools annotated
/// `read_only_hint = true`; `deny_destructive` fails closed for unannotated tools unless they
/// are explicitly read-only or non-destructive. Timeouts, cancellation, limits, syntax/runtime
/// failures, and tool failures are classified with [`ExecutionErrorKind`]. An invoked tool's
/// error kind is preserved rather than inferred from its message.
///
/// # Return-value conversion
///
/// JSON values pass through directly. `undefined` becomes `null`; `BigInt` becomes a string with
/// a trailing `n`; `Date` becomes an ISO string; `RegExp` becomes its string form (including the
/// pattern and flags); `Map`
/// becomes an object with stringified keys; `Set` becomes an array; `Error` becomes an object;
/// and circular references become `"[Circular]"`. Object properties containing functions,
/// symbols, or `undefined`, and properties whose getters throw, are omitted. Array elements whose
/// reads throw become `null`. These conversions favor predictable agent-facing JSON
/// over preserving JavaScript identity.
///
/// # Cancellation
///
/// Cancel the supplied [`CancellationToken`](https://docs.rs/tokio-util/latest/tokio_util/sync/struct.CancellationToken.html) to interrupt both QuickJS and in-flight tool calls.
/// Dropping the execution future alone does not guarantee that the spawned blocking task stops
/// immediately; use the token and configured limits to bound cleanup.
///
/// ```rust
/// use rmcp_router::codemode::QuickJsExecutor;
///
/// let executor = QuickJsExecutor::new();
/// # let _ = executor;
/// ```
#[derive(Debug, Clone)]
pub struct QuickJsExecutor {
    root_namespace: String,
}

impl Default for QuickJsExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl QuickJsExecutor {
    /// Creates a stateless executor using the default `"tools"` root namespace.
    ///
    /// Runtime state is created per execution, not stored in this value.
    #[must_use]
    pub fn new() -> Self {
        Self { root_namespace: "tools".to_string() }
    }

    /// Creates a stateless executor with a custom root namespace used when initializing
    /// an empty bindings object (sanitized to a valid JavaScript identifier). Names that
    /// would shadow a runtime global (such as `console` or `Object`) gain a trailing `_`
    /// suffix, mirroring reserved-word sanitization; see [`Self::root_namespace`].
    #[must_use]
    pub fn with_namespace(namespace: impl Into<String>) -> Self {
        let mut sanitized = crate::codemode::schema::sanitize_identifier(&namespace.into());
        if crate::codemode::schema::sanitize::is_shadowed_global(&sanitized) {
            sanitized.push('_');
        }
        Self { root_namespace: sanitized }
    }

    /// Returns the configured fallback root namespace.
    #[must_use]
    pub fn root_namespace(&self) -> &str {
        &self.root_namespace
    }
}

#[derive(Debug)]
pub(crate) struct ConcurrencyLimitedQuickJs {
    exec_semaphore: Option<Arc<tokio::sync::Semaphore>>,
    root_namespace: String,
}

impl ConcurrencyLimitedQuickJs {
    pub(crate) fn new(
        semaphore: Option<Arc<tokio::sync::Semaphore>>,
        root_namespace: String,
    ) -> Self {
        Self { exec_semaphore: semaphore, root_namespace }
    }
}

fn execute_quickjs<'a>(
    code: &'a str,
    bindings: &'a [ToolBinding],
    invoker: Arc<dyn ToolInvoker>,
    config: &'a ExecutionConfig,
    cancel: CancellationToken,
    exec_semaphore: Option<Arc<tokio::sync::Semaphore>>,
    root_namespace: String,
) -> crate::BoxFuture<'a, ExecuteOutput> {
    let config = config.clone();

    Box::pin(async move {
        if cancel.is_cancelled() {
            return ExecuteOutput::failure(ExecuteError {
                kind: ExecutionErrorKind::Cancelled,
                message: "execution cancelled before start".to_string(),
                stack: None,
            });
        }

        let worker_permit = if let Some(semaphore) = exec_semaphore {
            let acquired = tokio::select! {
                result = semaphore.acquire_owned() => result.ok(),
                () = cancel.cancelled() => None,
            };
            let Some(permit) = acquired else {
                return ExecuteOutput::failure(ExecuteError {
                    kind: ExecutionErrorKind::Cancelled,
                    message: "execution cancelled while waiting for concurrency slot".to_string(),
                    stack: None,
                });
            };
            Some(permit)
        } else {
            None
        };
        let raw_code = code.to_string();
        let bindings = bindings.to_vec();
        let started = Instant::now();
        let deadline = started + config.timeout;

        #[cfg(not(feature = "local"))]
        let bridge = ToolBridge { invoker, outer_handle: Handle::current() };
        #[cfg(feature = "local")]
        let (bridge, local_rx) = {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            (ToolBridge { tx }, rx)
        };

        let console = ConsoleCollector::new(config.max_console_entries, config.max_console_bytes);
        let tool_calls = Arc::new(AtomicUsize::new(0));
        let interrupt_reason: Arc<Mutex<Option<ExecutionErrorKind>>> = Arc::new(Mutex::new(None));
        let tool_errors: Arc<Mutex<HashMap<u64, ExecutionErrorKind>>> =
            Arc::new(Mutex::new(HashMap::new()));

        // Child token cancelled on either external cancellation OR outer timeout, so any
        // in-flight inner tool call and the QuickJS interrupt handler abort promptly without
        // leaking `spawn_blocking` threads.
        let run_cancel = cancel.child_token();
        // Guarantee cancellation propagates to the blocking QuickJS thread and in-flight tool
        // calls even if the caller drops this future without cancelling `cancel`.
        let _run_cancel_guard = run_cancel.clone().drop_guard();

        let console_clone = console.clone();
        let tool_calls_clone = Arc::clone(&tool_calls);
        let interrupt_clone = Arc::clone(&interrupt_reason);
        let tool_errors_clone = Arc::clone(&tool_errors);
        let config_clone = config.clone();
        let run_cancel_clone = run_cancel.clone();

        let blocking_fut = tokio::task::spawn_blocking(move || -> Result<Value, ExecuteError> {
            let _worker_permit = worker_permit;
            let processed_code = try_preprocess_code(&raw_code, config_clone.strip_typescript)
                .map_err(|message| ExecuteError {
                    kind: ExecutionErrorKind::StepLimit,
                    message,
                    stack: None,
                })?;
            with_local_runtime(|local_rt| {
                local_rt.block_on(run_in_quickjs(
                    processed_code,
                    bindings,
                    root_namespace,
                    bridge,
                    config_clone,
                    deadline,
                    run_cancel_clone,
                    console_clone,
                    tool_calls_clone,
                    interrupt_clone,
                    tool_errors_clone,
                ))
            })
        });

        // Race blocking execution against wall-clock timeout and caller cancellation.
        // Under `local`, concurrently drive `!Send` tool invocations on the caller's task.
        #[cfg(not(feature = "local"))]
        let outcome = tokio::select! {
            res = tokio::time::timeout(config.timeout, blocking_fut) => {
                match res {
                    Ok(Ok(inner)) => inner,
                    Ok(Err(join_err)) => Err(ExecuteError {
                        kind: ExecutionErrorKind::Internal,
                        message: format!("sandbox task panicked or was cancelled: {join_err}"),
                        stack: None,
                    }),
                    Err(_) => {
                        run_cancel.cancel();
                        Err(ExecuteError {
                            kind: ExecutionErrorKind::Timeout,
                            message: format!(
                                "execution timed out after {}ms",
                                config.timeout.as_millis()
                            ),
                            stack: None,
                        })
                    }
                }
            }
            () = cancel.cancelled() => {
                run_cancel.cancel();
                Err(ExecuteError {
                    kind: ExecutionErrorKind::Cancelled,
                    message: "execution cancelled by client".to_string(),
                    stack: None,
                })
            }
        };

        #[cfg(feature = "local")]
        let outcome = tokio::select! {
            () = drive_local_invocations(local_rx, invoker, run_cancel.clone(), deadline) => unreachable!("driver stays pending"),
            res = tokio::time::timeout(config.timeout, blocking_fut) => {
                match res {
                    Ok(Ok(inner)) => inner,
                    Ok(Err(join_err)) => Err(ExecuteError {
                        kind: ExecutionErrorKind::Internal,
                        message: format!("sandbox task panicked or was cancelled: {join_err}"),
                        stack: None,
                    }),
                    Err(_) => {
                        run_cancel.cancel();
                        Err(ExecuteError {
                            kind: ExecutionErrorKind::Timeout,
                            message: format!(
                                "execution timed out after {}ms",
                                config.timeout.as_millis()
                            ),
                            stack: None,
                        })
                    }
                }
            }
            () = cancel.cancelled() => {
                run_cancel.cancel();
                Err(ExecuteError {
                    kind: ExecutionErrorKind::Cancelled,
                    message: "execution cancelled by client".to_string(),
                    stack: None,
                })
            }
        };

        let duration_ms = started.elapsed().as_millis() as u64;
        let snapshot = console.snapshot_with_omission();
        let calls_count = tool_calls.load(Ordering::Relaxed);

        match outcome {
            Ok(result) => ExecuteOutput {
                ok: true,
                result,
                error: None,
                logs: snapshot.entries,
                logs_truncated: snapshot.truncated,
                logs_omission: snapshot.omission,
                duration_ms,
                tool_calls: calls_count,
            },
            Err(error) => ExecuteOutput {
                ok: false,
                result: Value::Null,
                error: Some(error),
                logs: snapshot.entries,
                logs_truncated: snapshot.truncated,
                logs_omission: snapshot.omission,
                duration_ms,
                tool_calls: calls_count,
            },
        }
    })
}

thread_local! {
    static LOCAL_QUICKJS_RT: RefCell<Option<tokio::runtime::Runtime>> = const { RefCell::new(None) };
}

fn with_local_runtime<F>(f: F) -> Result<Value, ExecuteError>
where
    F: FnOnce(&tokio::runtime::Runtime) -> Result<Value, ExecuteError>,
{
    LOCAL_QUICKJS_RT.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            if slot.is_none() {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                    .map_err(|e| ExecuteError {
                        kind: ExecutionErrorKind::Internal,
                        message: format!("failed to create local runtime: {e}"),
                        stack: None,
                    })?;
                *slot = Some(rt);
            }
            return f(slot.as_ref().expect("local runtime initialized above"));
        }
        // Fallback if somehow re-entered on the same OS thread.
        let rt =
            tokio::runtime::Builder::new_current_thread().enable_time().build().map_err(|e| {
                ExecuteError {
                    kind: ExecutionErrorKind::Internal,
                    message: format!("failed to create local runtime: {e}"),
                    stack: None,
                }
            })?;
        f(&rt)
    })
}

impl CodeExecutor for QuickJsExecutor {
    fn execute<'a>(
        &'a self,
        code: &'a str,
        bindings: &'a [ToolBinding],
        invoker: Arc<dyn ToolInvoker>,
        config: &'a ExecutionConfig,
        cancel: CancellationToken,
    ) -> crate::BoxFuture<'a, ExecuteOutput> {
        let root_namespace = bindings
            .first()
            .and_then(|binding| binding.path_segments.first())
            .cloned()
            .unwrap_or_else(|| self.root_namespace.clone());
        execute_quickjs(code, bindings, invoker, config, cancel, None, root_namespace)
    }
}

impl CodeExecutor for ConcurrencyLimitedQuickJs {
    fn execute<'a>(
        &'a self,
        code: &'a str,
        bindings: &'a [ToolBinding],
        invoker: Arc<dyn ToolInvoker>,
        config: &'a ExecutionConfig,
        cancel: CancellationToken,
    ) -> crate::BoxFuture<'a, ExecuteOutput> {
        execute_quickjs(
            code,
            bindings,
            invoker,
            config,
            cancel,
            self.exec_semaphore.clone(),
            self.root_namespace.clone(),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared execution state is required across the QuickJS host boundary"
)]
async fn run_in_quickjs(
    code: String,
    bindings: Vec<ToolBinding>,
    root_namespace: String,
    bridge: ToolBridge,
    config: ExecutionConfig,
    deadline: Instant,
    cancel: CancellationToken,
    console: ConsoleCollector,
    tool_calls: Arc<AtomicUsize>,
    interrupt_reason: Arc<Mutex<Option<ExecutionErrorKind>>>,
    tool_errors: Arc<Mutex<HashMap<u64, ExecutionErrorKind>>>,
) -> Result<Value, ExecuteError> {
    let runtime = AsyncRuntime::new().map_err(|e| ExecuteError {
        kind: ExecutionErrorKind::Internal,
        message: format!("failed to initialize QuickJS runtime: {e}"),
        stack: None,
    })?;

    runtime.set_memory_limit(config.memory_limit).await;
    runtime.set_max_stack_size(config.max_stack_size).await;

    let steps = Arc::new(AtomicU64::new(0));
    let tool_error_seq = Arc::new(AtomicU64::new(1));
    let max_steps = config.max_steps;
    let reason_for_cb = Arc::clone(&interrupt_reason);
    let cancel_for_cb = cancel.clone();

    runtime
        .set_interrupt_handler(Some(Box::new(move || {
            if cancel_for_cb.is_cancelled() {
                if let Ok(mut guard) = reason_for_cb.lock()
                    && guard.is_none()
                {
                    *guard = Some(ExecutionErrorKind::Cancelled);
                }
                return true;
            }
            if Instant::now() >= deadline {
                if let Ok(mut guard) = reason_for_cb.lock()
                    && guard.is_none()
                {
                    *guard = Some(ExecutionErrorKind::Timeout);
                }
                return true;
            }
            if max_steps > 0 && steps.fetch_add(1, Ordering::Relaxed) + 1 >= max_steps {
                if let Ok(mut guard) = reason_for_cb.lock()
                    && guard.is_none()
                {
                    *guard = Some(ExecutionErrorKind::StepLimit);
                }
                return true;
            }
            false
        })))
        .await;

    let context =
        AsyncContext::custom::<SafeIntrinsics>(&runtime).await.map_err(|e| ExecuteError {
            kind: ExecutionErrorKind::Internal,
            message: format!("failed to initialize QuickJS context: {e}"),
            stack: None,
        })?;

    let binding_map: Arc<HashMap<String, ToolBinding>> =
        Arc::new(bindings.iter().map(|b| (b.mcp_name.clone(), b.clone())).collect());

    let binding_specs: Vec<(String, Vec<String>)> =
        bindings.iter().map(|b| (b.mcp_name.clone(), b.path_segments.clone())).collect();
    let specs_json = serde_json::to_string(&binding_specs).unwrap_or_else(|_| "[]".to_string());

    let result = context
        .async_with(async |ctx| -> Result<Value, ExecuteError> {
            // 1. Build hidden console emitter function.
            let console_for_fn = console.clone();
            let log_fn = Function::new(ctx.clone(), move |level_str: String, msg: String| {
                let level = match level_str.as_str() {
                    "info" => ConsoleLevel::Info,
                    "warn" => ConsoleLevel::Warn,
                    "error" => ConsoleLevel::Error,
                    "debug" => ConsoleLevel::Debug,
                    _ => ConsoleLevel::Log,
                };
                console_for_fn.push(level, msg);
            })
            .map_err(|e| internal_err("failed to bind console emitter", e))?;

            // 2. Build hidden async MCP tool invoker function.
            let bridge_for_fn = bridge.clone();
            let map_for_fn = Arc::clone(&binding_map);
            let calls_for_fn = Arc::clone(&tool_calls);
            let tool_errors_for_fn = Arc::clone(&tool_errors);
            let tool_error_seq_for_fn = Arc::clone(&tool_error_seq);
            let cfg_for_fn = config.clone();
            let cancel_for_fn = cancel.clone();

            let invoke_fn = Function::new(
                ctx.clone(),
                Async(move |mcp_name: String, args_json: String| {
                    let bridge = bridge_for_fn.clone();
                    let bindings = Arc::clone(&map_for_fn);
                    let calls = Arc::clone(&calls_for_fn);
                    let tool_errors = Arc::clone(&tool_errors_for_fn);
                    let tool_error_seq = Arc::clone(&tool_error_seq_for_fn);
                    let cfg = cfg_for_fn.clone();
                    let cancel_tok = cancel_for_fn.clone();

                    async move {
                        let resp = invoke_tool_checked(
                            &mcp_name,
                            &args_json,
                            &bindings,
                            &bridge,
                            &calls,
                            &cfg,
                            deadline,
                            &cancel_tok,
                        )
                        .await;

                        match resp {
                            Ok(val) => serde_json::json!({ "ok": true, "value": val }).to_string(),
                            Err((kind, message)) => {
                                let id = tool_error_seq.fetch_add(1, Ordering::Relaxed);
                                if let Ok(mut guard) = tool_errors.lock() {
                                    guard.insert(id, kind);
                                }
                                serde_json::json!({
                                    "ok": false,
                                    "kind": kind.to_string(),
                                    "message": message,
                                    "tool_error_id": id.to_string(),
                                })
                                .to_string()
                            }
                        }
                    }
                }),
            )
            .map_err(|e| internal_err("failed to bind tool invoker", e))?;

            // 3. Bootstrap `globalThis.console` and frozen `globalThis.<namespace>.*` inside a
            //    private closure; returns private serialization helpers without exposing any
            //    host hooks on `globalThis`.
            let bootstrap_fn: Function = ctx.eval(BOOTSTRAP_JS).catch(&ctx).map_err(|e| {
                map_caught_error(
                    e,
                    CaughtPhase::Runtime,
                    &interrupt_reason,
                    &tool_errors,
                    &config,
                    None,
                )
            })?;

            let helpers: rquickjs::Object = bootstrap_fn
                .call((log_fn, invoke_fn, specs_json, root_namespace.as_str()))
                .catch(&ctx)
                .map_err(|e| {
                    map_caught_error(
                        e,
                        CaughtPhase::Runtime,
                        &interrupt_reason,
                        &tool_errors,
                        &config,
                        None,
                    )
                })?;
            let serialize_fn: Function = helpers
                .get("serialize")
                .map_err(|e| internal_err("missing bootstrap serializer", e))?;
            let safe_stringify_fn: Function = helpers
                .get("safeStringify")
                .map_err(|e| internal_err("missing bootstrap stringifier", e))?;

            // 4. Wrap and evaluate user code in an async IIFE on line 1 so stack trace line
            //    numbers align directly with the user's source.
            let wrapped = format!("(async () => {{ {code}\n}})()");

            let promise: Promise = ctx.eval(wrapped.as_bytes()).catch(&ctx).map_err(|e| {
                map_caught_error(
                    e,
                    CaughtPhase::Compile,
                    &interrupt_reason,
                    &tool_errors,
                    &config,
                    Some(&safe_stringify_fn),
                )
            })?;

            let js_val: JsValue = tokio::select! {
                res = promise.into_future() => {
                    res.catch(&ctx).map_err(|e| {
                        map_caught_error(
                            e,
                            CaughtPhase::Runtime,
                            &interrupt_reason,
                            &tool_errors,
                            &config,
                            Some(&safe_stringify_fn),
                        )
                    })?
                }
                () = cancel.cancelled() => {
                    return Err(ExecuteError {
                        kind: ExecutionErrorKind::Cancelled,
                        message: "execution cancelled".to_string(),
                        stack: None,
                    });
                }
                () = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => {
                    return Err(ExecuteError {
                        kind: ExecutionErrorKind::Timeout,
                        message: format!(
                            "execution timed out after {}ms",
                            config.timeout.as_millis()
                        ),
                        stack: None,
                    });
                }
            };

            let json_str: String = serialize_fn.call((js_val,)).catch(&ctx).map_err(|e| {
                map_caught_error(
                    e,
                    CaughtPhase::Runtime,
                    &interrupt_reason,
                    &tool_errors,
                    &config,
                    Some(&safe_stringify_fn),
                )
            })?;

            serde_json::from_str::<Value>(&json_str).map_err(|e| ExecuteError {
                kind: ExecutionErrorKind::RuntimeError,
                message: format!("failed to serialize script return value as JSON: {e}"),
                stack: None,
            })
        })
        .await;

    // Abort any fire-and-forget (unawaited) tool calls spawned by the script so
    // `runtime.idle()` drains promptly instead of blocking until `deadline`.
    cancel.cancel();
    let _ = tokio::time::timeout(std::time::Duration::from_millis(50), runtime.idle()).await;
    match result {
        Ok(inner) => inner,
        Err(job_err) => {
            if let Some(err) = interrupt_execute_error(&interrupt_reason, &config) {
                return Err(err);
            }
            context
                .with(|ctx| {
                    let value = match job_err.into_value(&ctx) {
                        Ok(value) => value,
                        Err(_) => {
                            return Err(ExecuteError {
                                kind: ExecutionErrorKind::RuntimeError,
                                message: format!("QuickJS async job failed: {job_err}"),
                                stack: None,
                            });
                        }
                    };
                    let caught = if let Some(exc) =
                        value.as_object().and_then(|obj| Exception::from_object(obj.clone()))
                    {
                        CaughtError::Exception(exc)
                    } else {
                        CaughtError::Value(value)
                    };
                    Err(map_caught_error(
                        caught,
                        CaughtPhase::Runtime,
                        &interrupt_reason,
                        &tool_errors,
                        &config,
                        None,
                    ))
                })
                .await
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared execution state is required across the QuickJS host boundary"
)]
async fn invoke_tool_checked(
    mcp_name: &str,
    args_json: &str,
    bindings: &HashMap<String, ToolBinding>,
    bridge: &ToolBridge,
    tool_calls: &AtomicUsize,
    config: &ExecutionConfig,
    deadline: Instant,
    cancel: &CancellationToken,
) -> Result<Value, (ExecutionErrorKind, String)> {
    if cancel.is_cancelled() {
        return Err((ExecutionErrorKind::Cancelled, "execution cancelled".to_string()));
    }

    let Some(binding) = bindings.get(mcp_name) else {
        return Err((
            ExecutionErrorKind::PolicyDenied,
            format!("tool '{mcp_name}' is not authorized in code mode"),
        ));
    };

    if config.read_only_only && !read_only_allowed(binding.annotations.as_ref()) {
        return Err((
            ExecutionErrorKind::PolicyDenied,
            format!(
                "tool '{mcp_name}' blocked by read_only_only sandbox policy (read_only_hint != true)"
            ),
        ));
    }

    if config.deny_destructive && !explicitly_non_destructive(binding.annotations.as_ref()) {
        return Err((
            ExecutionErrorKind::PolicyDenied,
            format!(
                "tool '{mcp_name}' blocked by deny_destructive sandbox policy (must declare read_only_hint=true or destructive_hint=false)"
            ),
        ));
    }

    // Normalize empty/null arguments to an empty JSON object `{}` so MCP handlers expecting
    // object parameters for zero-arg tools never reject `None`. Validate before charging the
    // `max_tool_calls` budget so malformed arguments do not consume a call slot.
    let arguments: Option<Map<String, Value>> = if args_json.trim().is_empty() {
        Some(Map::new())
    } else {
        match serde_json::from_str::<Value>(args_json) {
            Ok(Value::Null) => Some(Map::new()),
            Ok(Value::Object(map)) => Some(map),
            Ok(other) => {
                return Err((
                    ExecutionErrorKind::RuntimeError,
                    format!(
                        "tool '{mcp_name}' expects an object argument, got {}",
                        json_type_name(&other)
                    ),
                ));
            }
            Err(e) => {
                return Err((
                    ExecutionErrorKind::RuntimeError,
                    format!("failed to parse arguments for tool '{mcp_name}': {e}"),
                ));
            }
        }
    };

    let prev = tool_calls.fetch_add(1, Ordering::Relaxed);
    if prev >= config.max_tool_calls {
        tool_calls.fetch_sub(1, Ordering::Relaxed);
        return Err((
            ExecutionErrorKind::ToolCallLimit,
            format!(
                "exceeded maximum tool calls limit ({}) in a single execution",
                config.max_tool_calls
            ),
        ));
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err((
            ExecutionErrorKind::Timeout,
            format!("execution timed out after {}ms", config.timeout.as_millis()),
        ));
    }

    #[cfg(not(feature = "local"))]
    let call_result = {
        let invoker_owned = Arc::clone(&bridge.invoker);
        let name_owned = mcp_name.to_string();

        struct AbortOnDrop(tokio::task::AbortHandle);
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                self.0.abort();
            }
        }

        let join_handle = bridge
            .outer_handle
            .spawn(async move { invoker_owned.invoke(&name_owned, arguments).await });
        let _abort_guard = AbortOnDrop(join_handle.abort_handle());

        tokio::select! {
            res = tokio::time::timeout(remaining, join_handle) => {
                match res {
                    Ok(Ok(inner)) => inner,
                    Ok(Err(e)) => {
                        return Err((
                            ExecutionErrorKind::Internal,
                            format!("tool invocation task failed: {e}"),
                        ));
                    }
                    Err(_) => {
                        return Err((
                            ExecutionErrorKind::Timeout,
                            format!("execution timed out after {}ms", config.timeout.as_millis()),
                        ));
                    }
                }
            }
            () = cancel.cancelled() => {
                return Err((ExecutionErrorKind::Cancelled, "execution cancelled".to_string()));
            }
        }
    };

    #[cfg(feature = "local")]
    let call_result = {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        if bridge
            .tx
            .send(LocalInvokeReq { mcp_name: mcp_name.to_string(), arguments, reply: reply_tx })
            .is_err()
        {
            return Err((ExecutionErrorKind::Cancelled, "execution cancelled".to_string()));
        }

        tokio::select! {
            res = tokio::time::timeout(remaining, reply_rx) => {
                match res {
                    Ok(Ok(inner)) => inner,
                    Ok(Err(_)) => {
                        let (kind, message) = if Instant::now() >= deadline {
                            (
                                ExecutionErrorKind::Timeout,
                                format!("execution timed out after {}ms", config.timeout.as_millis()),
                            )
                        } else {
                            (ExecutionErrorKind::Cancelled, "tool invocation cancelled".to_string())
                        };
                        return Err((kind, message));
                    }
                    Err(_) => {
                        return Err((
                            ExecutionErrorKind::Timeout,
                            format!("execution timed out after {}ms", config.timeout.as_millis()),
                        ));
                    }
                }
            }
            () = cancel.cancelled() => {
                return Err((ExecutionErrorKind::Cancelled, "execution cancelled".to_string()));
            }
        }
    };

    call_result.map_err(|e| (e.kind, e.message))
}

fn exception_name(exc: &Exception<'_>) -> Option<String> {
    exc.as_object()
        .get::<_, Option<Coerced<String>>>(PredefinedAtom::Name)
        .ok()
        .flatten()
        .map(|name| name.0)
}

fn matched_tool_error_kind(
    exc: &Exception<'_>,
    tool_errors: &Mutex<HashMap<u64, ExecutionErrorKind>>,
) -> Option<ExecutionErrorKind> {
    let marker = exc.as_object().get::<_, Option<String>>(TOOL_ERROR_ID_PROP).ok().flatten()?;
    let id = marker.parse::<u64>().ok()?;
    tool_errors.lock().ok()?.get(&id).copied()
}

fn is_oom_exception(exc: &Exception<'_>, message: &str) -> bool {
    exception_name(exc).as_deref() == Some("InternalError")
        && message.eq_ignore_ascii_case("out of memory")
}

fn interrupt_execute_error(
    interrupt_reason: &Mutex<Option<ExecutionErrorKind>>,
    config: &ExecutionConfig,
) -> Option<ExecuteError> {
    let kind = (*interrupt_reason.lock().ok()?)?;
    let message = match kind {
        ExecutionErrorKind::Timeout => {
            format!("execution timed out after {}ms", config.timeout.as_millis())
        }
        ExecutionErrorKind::StepLimit => {
            format!("execution exceeded max_steps budget ({})", config.max_steps)
        }
        ExecutionErrorKind::Cancelled => "execution cancelled by client".to_string(),
        other => format!("execution interrupted ({other})"),
    };
    Some(ExecuteError { kind, message, stack: None })
}

fn describe_thrown_value<'js>(
    val: &JsValue<'js>,
    safe_stringify: Option<&Function<'js>>,
) -> String {
    let ctx = val.ctx();
    if let Some(safe_stringify) = safe_stringify
        && let Ok(s) = safe_stringify.call::<_, String>((val.clone(),)).catch(ctx)
        && !s.is_empty()
    {
        return s;
    }

    if val.is_null() {
        return "null".to_string();
    }
    if val.is_undefined() {
        return "undefined".to_string();
    }
    if let Some(s) = val.as_string()
        && let Ok(s) = s.to_string()
        && !s.is_empty()
    {
        return s;
    }
    if let Ok(Coerced(s)) = Coerced::<String>::from_js(ctx, val.clone()).catch(ctx)
        && !s.is_empty()
    {
        return s;
    }
    "uncaught thrown value".to_string()
}

fn map_caught_error<'js>(
    caught: CaughtError<'js>,
    phase: CaughtPhase,
    interrupt_reason: &Mutex<Option<ExecutionErrorKind>>,
    tool_errors: &Mutex<HashMap<u64, ExecutionErrorKind>>,
    config: &ExecutionConfig,
    safe_stringify: Option<&Function<'js>>,
) -> ExecuteError {
    if let Some(err) = interrupt_execute_error(interrupt_reason, config) {
        return err;
    }

    match caught {
        CaughtError::Exception(exc) => {
            let msg = exc.message().unwrap_or_else(|| exc.to_string());
            let stack = exc.stack().filter(|s| !s.trim().is_empty());

            if let Some(kind) = matched_tool_error_kind(&exc, tool_errors) {
                return ExecuteError { kind, message: msg, stack };
            }

            let kind = if is_oom_exception(&exc, &msg) {
                ExecutionErrorKind::MemoryLimit
            } else if phase == CaughtPhase::Compile
                && exception_name(&exc).as_deref() == Some("SyntaxError")
            {
                ExecutionErrorKind::SyntaxError
            } else {
                ExecutionErrorKind::RuntimeError
            };

            ExecuteError { kind, message: msg, stack }
        }
        CaughtError::Value(val) => {
            // Before user code runs, a null exception can only be QuickJS's emergency
            // allocation-failure fallback. At runtime it is indistinguishable from `throw null`.
            if phase == CaughtPhase::Compile && val.is_null() {
                ExecuteError {
                    kind: ExecutionErrorKind::MemoryLimit,
                    message: format!(
                        "execution exceeded memory limit ({} bytes)",
                        config.memory_limit
                    ),
                    stack: None,
                }
            } else {
                ExecuteError {
                    kind: ExecutionErrorKind::RuntimeError,
                    message: describe_thrown_value(&val, safe_stringify),
                    stack: None,
                }
            }
        }
        CaughtError::Error(err) => {
            let kind = if matches!(&err, rquickjs::Error::Allocation) {
                ExecutionErrorKind::MemoryLimit
            } else {
                ExecutionErrorKind::Internal
            };
            ExecuteError { kind, message: err.to_string(), stack: None }
        }
    }
}

fn internal_err(ctx_msg: &str, err: rquickjs::Error) -> ExecuteError {
    ExecuteError {
        kind: ExecutionErrorKind::Internal,
        message: format!("{ctx_msg}: {err}"),
        stack: None,
    }
}

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Private bootstrap closure that:
/// 1. Removes shared-memory globals (`SharedArrayBuffer`, `Atomics`) if present.
/// 2. Installs frozen `globalThis.console`.
/// 3. Installs null-prototype, deeply frozen `globalThis.<namespace>.<group>.<fn>` async proxies.
/// 4. Returns a private `serializeReturnValue` function handling `BigInt`, `Error`, `Map`, `Set`,
///    and circular references cleanly without exposing host hooks on `globalThis`.
const BOOTSTRAP_JS: &str = r#"
(function (__emitLog, __invokeTool, specsJson, defaultRoot) {
  try { delete globalThis.SharedArrayBuffer; } catch (_e) {}
  try { delete globalThis.Atomics; } catch (_e) {}

  // Capture intrinsic references before user code runs so mutating globals
  // (e.g. `globalThis.JSON = null`) cannot break tool calls, console logging,
  // or return-value serialization.
  const _JSON_parse = JSON.parse;
  const _JSON_stringify = JSON.stringify;
  const _Error = Error;
  const _WeakSet = WeakSet;
  const _WeakSet_has = WeakSet.prototype.has;
  const _WeakSet_add = WeakSet.prototype.add;
  const _WeakSet_delete = WeakSet.prototype.delete;
  const _Object_keys = Object.keys;
  const _Object_create = Object.create;
  const _Object_freeze = Object.freeze;
  const _Array_isArray = Array.isArray;
  const _Array_push = Array.prototype.push;
  const _Array_join = Array.prototype.join;
  const _BigInt_toString = BigInt.prototype.toString;
  const _Number_isNaN = Number.isNaN;
  const _Set = Set;
  const _Set_values = Set.prototype.values;
  const _Set_iter_next = Object.getPrototypeOf(new Set().values()).next;
  const _Map = Map;
  const _Map_entries = Map.prototype.entries;
  const _Map_iter_next = Object.getPrototypeOf(new Map().entries()).next;
  const _Date = Date;
  const _Date_getTime = Date.prototype.getTime;
  const _Date_toISOString = Date.prototype.toISOString;
  const _RegExp = RegExp;
  const _RegExp_toString = RegExp.prototype.toString;
  const _String = String;
  const MAX_SERIALIZE_DEPTH = 64;

  function normalizeForJson(val, seen, depth) {
    if (val === undefined) return null;
    if (val === null) return null;
    const t = typeof val;
    if (t === "bigint") return _BigInt_toString.call(val) + "n";
    if (t !== "object") return val;
    if (val instanceof _Error) {
      const errObj = _Object_create(null);
      errObj.name = val.name;
      errObj.message = val.message;
      if (val.stack) errObj.stack = val.stack;
      return errObj;
    }
    if (val instanceof _Date) {
      return _Number_isNaN(_Date_getTime.call(val)) ? null : _Date_toISOString.call(val);
    }
    if (val instanceof _RegExp) return _RegExp_toString.call(val);
    if (_WeakSet_has.call(seen, val)) return "[Circular]";
    if (depth >= MAX_SERIALIZE_DEPTH) return "[MaxDepth]";
    _WeakSet_add.call(seen, val);
    try {
      const nextDepth = depth + 1;
      if (val instanceof _Set) {
        const arr = [];
        const it = _Set_values.call(val);
        for (let step = _Set_iter_next.call(it); !step.done; step = _Set_iter_next.call(it)) {
          _Array_push.call(arr, normalizeForJson(step.value, seen, nextDepth));
        }
        return arr;
      }
      if (val instanceof _Map) {
        const obj = _Object_create(null);
        const it = _Map_entries.call(val);
        for (let step = _Map_iter_next.call(it); !step.done; step = _Map_iter_next.call(it)) {
          const entry = step.value;
          obj[_String(entry[0])] = normalizeForJson(entry[1], seen, nextDepth);
        }
        return obj;
      }
      if (_Array_isArray(val)) {
        const arr = [];
        let len = 0;
        try {
          const rawLen = val.length;
          if (typeof rawLen === "number" && rawLen > 0) len = rawLen >>> 0;
        } catch (_e) {}
        for (let i = 0; i < len; i++) {
          let item;
          try {
            item = val[i];
          } catch (_e) {
            _Array_push.call(arr, null);
            continue;
          }
          _Array_push.call(arr, normalizeForJson(item, seen, nextDepth));
        }
        return arr;
      }
      const out = _Object_create(null);
      for (const k of _Object_keys(val)) {
        let v;
        try {
          v = val[k];
        } catch (_e) {
          continue;
        }
        if (v !== undefined && typeof v !== "function" && typeof v !== "symbol") {
          out[k] = normalizeForJson(v, seen, nextDepth);
        }
      }
      return out;
    } finally {
      _WeakSet_delete.call(seen, val);
    }
  }

  function serializeReturnValue(val) {
    if (val === undefined) return "null";
    try {
      const normalized = normalizeForJson(val, new _WeakSet(), 0);
      const s = _JSON_stringify(normalized);
      return s === undefined ? "null" : s;
    } catch (_e) {
      try {
        const s = _JSON_stringify(_String(val));
        return s === undefined ? "null" : s;
      } catch (_e2) {
        return "null";
      }
    }
  }

  function safeStringify(val) {
    if (typeof val === "string") return val;
    if (val === undefined) return "undefined";
    if (val === null) return "null";
    if (typeof val === "bigint") return _BigInt_toString.call(val) + "n";
    if (val instanceof _Error) return val.stack || (val.name + ": " + val.message);
    try {
      const s = _JSON_stringify(normalizeForJson(val, new _WeakSet(), 0));
      if (s !== undefined) return s;
    } catch (_e) {}
    try {
      return _String(val);
    } catch (_e2) {
      return "unprintable value";
    }
  }

  function formatArgs(args) {
    const parts = [];
    for (let i = 0; i < args.length; i++) {
      _Array_push.call(parts, safeStringify(args[i]));
    }
    return _Array_join.call(parts, " ");
  }

  globalThis.console = _Object_freeze({
    log: (...args) => __emitLog("log", formatArgs(args)),
    info: (...args) => __emitLog("info", formatArgs(args)),
    warn: (...args) => __emitLog("warn", formatArgs(args)),
    error: (...args) => __emitLog("error", formatArgs(args)),
    debug: (...args) => __emitLog("debug", formatArgs(args)),
  });

  function deepFreeze(obj) {
    if (typeof obj !== "object" || obj === null) return obj;
    for (const k of _Object_keys(obj)) {
      deepFreeze(obj[k]);
    }
    return _Object_freeze(obj);
  }

  const rootNames = new _Set();
  const specs = _JSON_parse(specsJson);
  for (const [mcpName, segments] of specs) {
    if (!_Array_isArray(segments) || segments.length === 0) continue;
    rootNames.add(segments[0]);
    let cursor = globalThis;
    for (let i = 0; i < segments.length - 1; i++) {
      const seg = segments[i];
      if (typeof cursor[seg] !== "object" || cursor[seg] === null) {
        cursor[seg] = _Object_create(null);
      }
      cursor = cursor[seg];
    }
    const fnName = segments[segments.length - 1];
    cursor[fnName] = _Object_freeze(async function (input) {
      let payload;
      if (input === undefined || input === null) {
        payload = "{}";
      } else if (typeof input !== "object" || _Array_isArray(input)) {
        const got = _Array_isArray(input) ? "array" : typeof input;
        throw new _Error("tool '" + mcpName + "' expects an object argument, got " + got);
      } else {
        payload = _JSON_stringify(input);
        if (payload === undefined) {
          throw new _Error("tool '" + mcpName + "' expects a JSON-serializable object argument");
        }
      }
      const raw = await __invokeTool(mcpName, payload);
      const parsed = _JSON_parse(raw);
      if (!parsed.ok) {
        const err = new _Error(parsed.message || "Tool call failed");
        err.kind = parsed.kind || "tool_error";
        err.__codemode_tool_error_id = parsed.tool_error_id;
        throw err;
      }
      return parsed.value;
    });
  }

  const fallbackRoot = (typeof defaultRoot === "string" && defaultRoot.length > 0)
    ? defaultRoot
    : "tools";
  if (rootNames.size === 0 && globalThis[fallbackRoot] === undefined) {
    globalThis[fallbackRoot] = _Object_freeze(_Object_create(null));
  }

  for (const root of rootNames) {
    if (typeof globalThis[root] === "object" && globalThis[root] !== null) {
      deepFreeze(globalThis[root]);
    }
  }

  return { serialize: serializeReturnValue, safeStringify: safeStringify };
})
"#;

#[allow(dead_code)]
fn _assert_ctx_send(_: &Ctx<'_>) {}
