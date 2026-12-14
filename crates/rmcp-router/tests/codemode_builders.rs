#![cfg(feature = "codemode-core")]

#[expect(dead_code)]
mod common;

use common::*;
#[cfg(feature = "codemode")]
use rmcp_router::codemode::{
    Catalog, CodeMode, CodeModeConfig, ExecutionConfig, MetaToolsConfig, ValidationError,
};
use rmcp_router::{McpRouter, RouterError, Separator, tool};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

#[cfg(feature = "codemode")]
#[test]
fn codemode_validates_meta_tool_name_collisions_and_empty_names() {
    // 1. Registered tool named `search_tools` collides with default search meta-tool.
    let err = McpRouter::<()>::new()
        .route("search_tools", (bare_tool("search_tools", "Collides"), ok_handler))
        .try_into_codemode()
        .err()
        .expect("expected validation error");

    match err {
        rmcp_router::codemode::CodeModeError::Validation(errs) => {
            assert!(
                errs.iter().any(|e| matches!(
                    e,
                    ValidationError::InvalidMetaToolName { name, .. } if name == "search_tools"
                )),
                "expected InvalidMetaToolName for search_tools, got: {errs:?}"
            );
        }
        other => panic!("unexpected error: {other}"),
    }

    // 2. Identical search_tool_name and execute_tool_name.
    let cfg = CodeModeConfig::builder()
        .meta_tools({
            let mut meta = MetaToolsConfig::default();
            meta.search_tool_name = "run".to_string();
            meta.execute_tool_name = "run".to_string();
            meta
        })
        .build();
    let err2 = McpRouter::<()>::new()
        .route("ping", (bare_tool("ping", "Ping"), ok_handler))
        .into_server()
        .codemode()
        .config(cfg)
        .try_build()
        .err()
        .expect("expected validation error for duplicate meta-tool names");
    match err2 {
        rmcp_router::codemode::CodeModeError::Validation(errs) => {
            assert!(
                errs.iter().any(|e| matches!(e, ValidationError::InvalidMetaToolName { .. })),
                "expected InvalidMetaToolName, got: {errs:?}"
            );
        }
        other => panic!("unexpected error: {other}"),
    }
}
#[cfg(feature = "codemode")]
#[test]
fn catalog_render_all_dts_reflects_public_entry_mutations() {
    let router = McpRouter::<()>::new()
        .route("alpha", (bare_tool("alpha", "Unique alpha declaration"), ok_handler))
        .route("beta", (bare_tool("beta", "Unique beta declaration"), ok_handler));
    let config = CodeModeConfig::default();
    let mut catalog = Catalog::from_manifest(&router.manifest(), &config, None);

    let initial = catalog.render_all_dts(&config);
    assert!(initial.contains("Unique alpha declaration"));
    assert!(initial.contains("Unique beta declaration"));

    catalog.entries.remove("alpha");
    let updated = catalog.render_all_dts(&config);
    assert!(!updated.contains("Unique alpha declaration"));
    assert!(updated.contains("Unique beta declaration"));
}
#[cfg(feature = "codemode")]
#[test]
fn codemode_fallible_builders_reject_excess_concurrency() {
    let config = CodeModeConfig::builder()
        .execution(
            ExecutionConfig::builder()
                .max_concurrent_executions(tokio::sync::Semaphore::MAX_PERMITS + 1)
                .build(),
        )
        .build();

    let server = McpRouter::<()>::new().separator(Separator::Underscore).into_server();
    let builder_error = CodeMode::builder(server)
        .config(config)
        .try_build()
        .err()
        .expect("builder must reject an invalid concurrency limit");
    match builder_error {
        rmcp_router::codemode::CodeModeError::Validation(errors) => assert!(
            errors
                .iter()
                .any(|error| matches!(error, ValidationError::InvalidConcurrencyLimit { .. })),
            "unexpected validation errors: {errors:?}"
        ),
        other => panic!("unexpected builder error: {other}"),
    }
}
#[cfg(feature = "codemode-core")]
#[test]
fn codemode_unified_error_and_bm25f_weights_builder() {
    use rmcp_router::codemode::{Bm25fWeights, CodeMode, CodeModeError};

    fn build_codemode(sep: Separator) -> Result<CodeMode<()>, CodeModeError> {
        let server =
            McpRouter::new().separator(sep).route("sys.ping", tool!(ping)).try_into_server()?;
        server.codemode().try_build()
    }

    // Single `?` chain propagates RouterError via CodeModeError::Router.
    let err = build_codemode(Separator::Custom(" "))
        .err()
        .expect("invalid separator must fail through unified CodeModeError");
    assert!(matches!(err, CodeModeError::Router(RouterError::InvalidSeparator { separator: " " })));

    // Valid dot separator builds cleanly through the same unified `?` chain.
    assert!(build_codemode(Separator::Dot).is_ok());

    // Bm25fWeights::builder() sets every field ergonomically.
    let weights = Bm25fWeights::builder()
        .name(4.0)
        .keywords(6.0)
        .description(2.0)
        .schema_names(1.5)
        .schema_descriptions(0.9)
        .b_name(0.2)
        .b_keywords(0.0)
        .b_description(0.5)
        .b_schema_names(0.35)
        .b_schema_descriptions(0.65)
        .k1(1.4)
        .build();
    assert_eq!(weights.name, 4.0);
    assert_eq!(weights.keywords, 6.0);
    assert_eq!(weights.description, 2.0);
    assert_eq!(weights.schema_names, 1.5);
    assert_eq!(weights.schema_descriptions, 0.9);
    assert_eq!(weights.b_name, 0.2);
    assert_eq!(weights.b_keywords, 0.0);
    assert_eq!(weights.b_description, 0.5);
    assert_eq!(weights.b_schema_names, 0.35);
    assert_eq!(weights.b_schema_descriptions, 0.65);
    assert_eq!(weights.k1, 1.4);
}
#[cfg(feature = "codemode-core")]
#[test]
fn codemode_builders_reexports_and_fail_fast_build() {
    use rmcp_router::codemode::{
        DEFAULT_ZH_STOP_WORDS, ExecutionConfig, MetaToolsConfig, MetaToolsConfigBuilder,
        RenderConfig, RenderConfigBuilder, SearchFormat,
    };

    // Re-exports & MetaToolsConfigBuilder ergonomics
    let meta_builder: MetaToolsConfigBuilder = MetaToolsConfig::builder();
    let meta = meta_builder
        .search_tool_name("discover")
        .execute_tool_name("run_js")
        .search_tool_description("Find tools")
        .execute_tool_description("Run script")
        .append_server_instructions(false)
        .build();
    assert_eq!(meta.search_tool_name, "discover");
    assert_eq!(meta.execute_tool_name, "run_js");
    assert_eq!(meta.search_tool_description.as_deref(), Some("Find tools"));
    assert_eq!(meta.execute_tool_description.as_deref(), Some("Run script"));
    assert!(!meta.append_server_instructions);

    let render_builder: RenderConfigBuilder = RenderConfig::builder();
    let render = render_builder.pretty_json_result(false).build();
    assert!(!render.pretty_json_result);
    assert_eq!(SearchFormat::default(), SearchFormat::Concise);
    assert!(!DEFAULT_ZH_STOP_WORDS.is_empty());

    // Stateful shortcut `McpRouter::into_codemode_with_state` works with non-Dot separator
    let calls = Arc::new(AtomicUsize::new(0));
    let cm = McpRouter::new()
        .separator(Separator::Underscore)
        .route("github.pr.create", tool!(create_pr))
        .into_codemode_with_state(GitHubState { org: "driftcell".into(), calls });
    assert_eq!(cm.catalog().entries["github_pr_create"].js_path, "tools.github.pr.create");

    // `CodeModeBuilder::build()` fails fast (panics) on invalid configuration just like `into_codemode()`
    let invalid_exec = ExecutionConfig::builder().max_concurrent_executions(usize::MAX).build();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = McpRouter::<()>::new()
            .route("sys.ping", tool!(ping))
            .into_server()
            .codemode()
            .execution(invalid_exec)
            .build();
    }));
    assert!(panicked.is_err(), "CodeModeBuilder::build() must panic on validation errors");
}
#[cfg(all(feature = "codemode-core", not(feature = "local")))]
#[test]
fn codemode_builder_remains_send_without_layers() {
    fn assert_send<T: Send>() {}
    assert_send::<rmcp_router::codemode::CodeModeBuilder<()>>();
}
