#![cfg(feature = "codemode-core")]

#[expect(dead_code)]
mod common;

use common::*;

#[cfg(all(feature = "codemode-core", feature = "search-zh"))]
#[test]
fn audit_verified_zh_short_domain_word_preserves_longer_compound() {
    use rmcp_router::codemode::{SearchConfig, Tokenizer};

    let cfg = SearchConfig::builder().zh_domain_words(["数据"]).build();
    let tok = Tokenizer::from_config(&cfg);
    let query_tokens = tok.tokenize_query("数据库查询");
    assert!(
        query_tokens.contains(&"数据库".to_string()),
        "short domain word must not split longer compound: {query_tokens:?}"
    );
}
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use rmcp_router::McpRouter;
use rmcp_router::codemode::{
    AsyncToolSearcher, CodeModeError, EmbedPurpose, Embedder, HybridSearchConfig, RerankResult,
    Reranker, SearchOutcome, SearchQuery, ToolSearcher,
};

struct SemanticMockEmbedder {
    doc_batches: Arc<AtomicUsize>,
    query_calls: Arc<AtomicUsize>,
}

impl SemanticMockEmbedder {
    fn new() -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let doc_batches = Arc::new(AtomicUsize::new(0));
        let query_calls = Arc::new(AtomicUsize::new(0));
        (
            Self { doc_batches: Arc::clone(&doc_batches), query_calls: Arc::clone(&query_calls) },
            doc_batches,
            query_calls,
        )
    }

    fn encode(text: &str) -> Vec<f32> {
        // 3D semantic space: [billing/payment, github/code, database/backup]
        if text.contains("billing") || text.contains("charge") || text.contains("扣款") {
            vec![0.95, 0.05, 0.0]
        } else if text.contains("github")
            || text.contains("pull request")
            || text.contains("代码评审")
        {
            vec![0.05, 0.95, 0.0]
        } else if text.contains("database") || text.contains("backup") || text.contains("快照") {
            vec![0.0, 0.05, 0.95]
        } else {
            vec![0.1, 0.1, 0.1]
        }
    }
}

impl Embedder for SemanticMockEmbedder {
    fn embed<'a>(
        &'a self,
        purpose: EmbedPurpose,
        texts: &'a [&'a str],
    ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
        match purpose {
            EmbedPurpose::Document => {
                self.doc_batches.fetch_add(1, Ordering::SeqCst);
            }
            EmbedPurpose::Query => {
                self.query_calls.fetch_add(1, Ordering::SeqCst);
            }
        }
        let out: Vec<Vec<f32>> = texts.iter().map(|t| Self::encode(t)).collect();
        Box::pin(std::future::ready(Ok(out)))
    }
}

struct PromotingReranker {
    target_substring: String,
    calls: Arc<AtomicUsize>,
}

impl Reranker for PromotingReranker {
    fn rerank<'a>(
        &'a self,
        _query: &'a str,
        documents: &'a [&'a str],
        _top_n: usize,
    ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut results = Vec::new();
        for (idx, doc) in documents.iter().enumerate() {
            let score = if doc.contains(&self.target_substring) { 0.99 } else { 0.10 };
            results.push(RerankResult { index: idx, score });
        }
        // Inject an out-of-bounds index, a NaN score, and a duplicate lower-score entry
        // to verify defensive filtering.
        results.push(RerankResult { index: 9999, score: 100.0 });
        results.push(RerankResult { index: 0, score: f64::NAN });
        if !documents.is_empty() {
            results.push(RerankResult { index: 0, score: -5.0 });
        }
        Box::pin(std::future::ready(Ok(results)))
    }
}

fn build_three_domain_router() -> McpRouter<()> {
    McpRouter::new()
        .nest(
            "billing",
            McpRouter::new().summary("Payments and invoices").route(
                "charge_card",
                (bare_tool("charge_card", "Charge a customer credit card"), ok_handler),
            ),
        )
        .nest(
            "github",
            McpRouter::new()
                .summary("GitHub repositories")
                .route("list_prs", (bare_tool("list_prs", "List open pull requests"), ok_handler)),
        )
        .nest(
            "db",
            McpRouter::new().summary("Database administration").route(
                "backup",
                (bare_tool("backup", "Create a database backup snapshot"), ok_handler),
            ),
        )
}

#[tokio::test]
async fn hybrid_search_semantic_recall_group_filter_and_batching() {
    let (embedder, doc_batches, query_calls) = SemanticMockEmbedder::new();
    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .hybrid_search(
            HybridSearchConfig::builder().embed_batch_size(2).min_vector_similarity(0.5).build(),
        )
        .try_build_async()
        .await
        .expect("hybrid codemode should build");

    // 3 tools with batch size 2 => 2 startup Document batches, 0 Query calls so far.
    assert_eq!(doc_batches.load(Ordering::SeqCst), 2);
    assert_eq!(query_calls.load(Ordering::SeqCst), 0);

    // Zero lexical overlap query ("帮我扣款") must still hit `billing.charge_card` via vector recall.
    let outcome = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("帮我扣款".into()),
            limit: Some(5),
            ..SearchQuery::default()
        })
        .await
        .expect("hybrid search should succeed");

    assert_eq!(query_calls.load(Ordering::SeqCst), 1);
    assert!(!outcome.hits.is_empty());
    assert_eq!(outcome.hits[0].mcp_name, "billing.charge_card");
    assert!(outcome.hits[0].score > 0.0);

    // Group filtering must restrict vector candidates to `github`.
    let filtered = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("帮我扣款".into()),
            group: Some("github".into()),
            limit: Some(5),
            ..SearchQuery::default()
        })
        .await
        .expect("group-filtered hybrid search should succeed");

    assert_eq!(filtered.resolved_group.as_deref(), Some("github"));
    assert!(
        filtered.hits.iter().all(|h| h.mcp_name.starts_with("github.")),
        "expected only github tools, got {:?}",
        filtered.hits
    );
}

#[tokio::test]
async fn hybrid_search_two_stage_reranker_and_sync_bm25_reranker() {
    let (embedder, _, _) = SemanticMockEmbedder::new();
    let rerank_calls = Arc::new(AtomicUsize::new(0));
    let reranker = PromotingReranker {
        target_substring: "db.backup".to_string(),
        calls: Arc::clone(&rerank_calls),
    };

    // 1. Full two-stage (BM25F + Vector -> Reranker) via try_build_async.
    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .reranker(reranker)
        .hybrid_search(HybridSearchConfig::builder().min_vector_similarity(-1.0).build())
        .try_build_async()
        .await
        .expect("two-stage hybrid build");

    let outcome = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("pull request".into()),
            limit: Some(2),
            ..SearchQuery::default()
        })
        .await
        .expect("two-stage search");

    assert_eq!(rerank_calls.load(Ordering::SeqCst), 1);
    assert_eq!(outcome.hits.len(), 2);
    // Reranker promoted `db.backup` to rank #1 with score 0.99 despite Stage-1 preferring github.
    assert_eq!(outcome.hits[0].mcp_name, "db.backup");
    assert!((outcome.hits[0].score - 0.99).abs() < 1e-6);

    // 2. Reranker-only (BM25F -> Reranker) works with synchronous try_build()!
    let sync_calls = Arc::new(AtomicUsize::new(0));
    let sync_cm = McpRouter::new()
        .route("alpha.create", (bare_tool("create", "Create item alpha"), ok_handler))
        .route("beta.create", (bare_tool("create", "Create item beta"), ok_handler))
        .into_server()
        .codemode()
        .reranker(PromotingReranker {
            target_substring: "beta.create".to_string(),
            calls: Arc::clone(&sync_calls),
        })
        .try_build()
        .expect("sync try_build with reranker-only must succeed");

    let sync_out = sync_cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("create item".into()),
            limit: Some(2),
            ..SearchQuery::default()
        })
        .await
        .expect("bm25 + reranker search");

    assert_eq!(sync_calls.load(Ordering::SeqCst), 1);
    assert_eq!(sync_out.hits[0].mcp_name, "beta.create");
}

#[tokio::test]
async fn hybrid_search_fast_path_bypasses_embedder_and_reranker() {
    let (embedder, _, query_calls) = SemanticMockEmbedder::new();
    let rerank_calls = Arc::new(AtomicUsize::new(0));
    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .reranker(PromotingReranker {
            target_substring: "db.backup".to_string(),
            calls: Arc::clone(&rerank_calls),
        })
        .try_build_async()
        .await
        .expect("hybrid build");

    // Exact lookup
    let exact = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            tools: Some(vec!["billing.charge_card".into()]),
            ..SearchQuery::default()
        })
        .await
        .expect("exact lookup");
    assert_eq!(exact.hits.len(), 1);
    assert_eq!(exact.hits[0].mcp_name, "billing.charge_card");

    // Inline glob
    let glob = cm
        .catalog()
        .searcher
        .search(&SearchQuery { query: Some("github.*".into()), ..SearchQuery::default() })
        .await
        .expect("glob lookup");
    assert_eq!(glob.hits.len(), 1);
    assert_eq!(glob.hits[0].mcp_name, "github.list_prs");

    // Blank browse
    let browse = cm
        .catalog()
        .searcher
        .search(&SearchQuery { query: Some("   ".into()), ..SearchQuery::default() })
        .await
        .expect("browse lookup");
    assert_eq!(browse.total_matched, 3);

    assert_eq!(query_calls.load(Ordering::SeqCst), 0, "fast paths must not invoke embedder");
    assert_eq!(rerank_calls.load(Ordering::SeqCst), 0, "fast paths must not invoke reranker");
}

#[tokio::test]
async fn hybrid_search_resilient_fallback_and_strict_mode() {
    struct FailOnQueryEmbedder;
    impl Embedder for FailOnQueryEmbedder {
        fn embed<'a>(
            &'a self,
            purpose: EmbedPurpose,
            texts: &'a [&'a str],
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
            match purpose {
                EmbedPurpose::Document => {
                    Box::pin(std::future::ready(Ok(vec![vec![1.0, 0.0]; texts.len()])))
                }
                EmbedPurpose::Query => {
                    Box::pin(std::future::ready(Err(CodeModeError::Search("upstream 503".into()))))
                }
            }
        }
    }

    struct SlowReranker;
    impl Reranker for SlowReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            _documents: &'a [&'a str],
            _top_n: usize,
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
            Box::pin(async move {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(Vec::new())
            })
        }
    }

    // Default fallback_on_error = true: degrades cleanly on embedder error + reranker timeout.
    let cm_fallback = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(FailOnQueryEmbedder)
        .reranker(SlowReranker)
        .hybrid_search(
            HybridSearchConfig::builder()
                .query_timeout(Some(Duration::from_millis(30)))
                .fallback_on_error(true)
                .build(),
        )
        .try_build_async()
        .await
        .expect("build with fallback");

    let out = cm_fallback
        .catalog()
        .searcher
        .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
        .await
        .expect("fallback should return BM25F results");
    assert_eq!(out.hits[0].mcp_name, "github.list_prs");

    // Strict mode: fallback_on_error = false propagates the error.
    let cm_strict = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(FailOnQueryEmbedder)
        .hybrid_search(HybridSearchConfig::builder().fallback_on_error(false).build())
        .try_build_async()
        .await
        .expect("build strict");

    let err = cm_strict
        .catalog()
        .searcher
        .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
        .await
        .expect_err("strict mode must propagate embedder error");
    assert!(matches!(err, CodeModeError::Search(_)));
    assert!(err.to_string().contains("upstream 503"));
}

#[tokio::test]
async fn hybrid_search_builder_and_startup_validation_errors() {
    let (embedder, _, _) = SemanticMockEmbedder::new();

    // 1. Sync try_build() with embedder must return CodeModeError::Search.
    let err = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .try_build()
        .err()
        .expect("sync try_build with embedder must fail");
    assert!(matches!(err, CodeModeError::Search(_)));

    // 2. Combining custom searcher with embedder/reranker must return CodeModeError::Search.
    struct DummySearcher;
    impl ToolSearcher for DummySearcher {
        fn search(&self, _query: &SearchQuery) -> SearchOutcome {
            SearchOutcome {
                hits: Vec::new(),
                total_matched: 0,
                not_found: Vec::new(),
                resolved_group: None,
            }
        }
    }
    let (embedder2, _, _) = SemanticMockEmbedder::new();
    let err = build_three_domain_router()
        .into_server()
        .codemode()
        .searcher(DummySearcher)
        .embedder(embedder2)
        .try_build_async()
        .await
        .err()
        .expect("combining custom searcher with embedder must fail");
    assert!(matches!(err, CodeModeError::Search(_)));

    // 3. Startup vector dimension mismatch must return CodeModeError::Search.
    struct BadDimEmbedder;
    impl Embedder for BadDimEmbedder {
        fn embed<'a>(
            &'a self,
            _purpose: EmbedPurpose,
            texts: &'a [&'a str],
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
            let out = texts
                .iter()
                .enumerate()
                .map(|(i, _)| if i == 0 { vec![1.0, 0.0] } else { vec![1.0, 0.0, 0.0] })
                .collect();
            Box::pin(std::future::ready(Ok(out)))
        }
    }
    let err = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(BadDimEmbedder)
        .try_build_async()
        .await
        .err()
        .expect("mismatched vector dimensions must fail");
    assert!(matches!(err, CodeModeError::Search(_)));

    // 4. Startup NaN vector must return CodeModeError::Search.
    struct NanEmbedder;
    impl Embedder for NanEmbedder {
        fn embed<'a>(
            &'a self,
            _purpose: EmbedPurpose,
            texts: &'a [&'a str],
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
            Box::pin(std::future::ready(Ok(vec![vec![f32::NAN, 1.0]; texts.len()])))
        }
    }
    let err = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(NanEmbedder)
        .try_build_async()
        .await
        .err()
        .expect("NaN vector must fail");
    assert!(matches!(err, CodeModeError::Search(_)));

    // 5. Invalid catalog fails fast with Validation BEFORE invoking embedder.
    let (embedder3, doc_batches, _) = SemanticMockEmbedder::new();
    let err = build_three_domain_router()
        .into_server()
        .codemode()
        .namespace("123invalid")
        .embedder(embedder3)
        .try_build_async()
        .await
        .err()
        .expect("invalid namespace must fail validation");
    assert!(matches!(err, CodeModeError::Validation(_)));
    assert_eq!(
        doc_batches.load(Ordering::SeqCst),
        0,
        "embedder must not be called when catalog validation fails"
    );
}

#[cfg(not(feature = "local"))]
#[test]
fn hybrid_types_and_codemode_builder_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<rmcp_router::codemode::CodeModeBuilder<()>>();
    assert_send_sync::<rmcp_router::codemode::CodeMode<()>>();
    assert_send_sync::<rmcp_router::codemode::HybridSearcher>();
    assert_send_sync::<HybridSearchConfig>();
}

#[tokio::test]
async fn custom_async_searcher_works_end_to_end() {
    struct CustomAsync;
    impl AsyncToolSearcher for CustomAsync {
        fn search<'a>(
            &'a self,
            _query: &'a SearchQuery,
        ) -> rmcp_router::BoxFuture<'a, Result<SearchOutcome, CodeModeError>> {
            Box::pin(std::future::ready(Ok(SearchOutcome {
                hits: vec![rmcp_router::codemode::SearchHit {
                    mcp_name: "db.backup".into(),
                    js_path: "tools.db.backup".into(),
                    score: 42.0,
                }],
                total_matched: 1,
                not_found: Vec::new(),
                resolved_group: None,
            })))
        }
    }

    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .async_searcher(CustomAsync)
        .try_build()
        .expect("custom async_searcher works with sync try_build");

    let out = cm
        .catalog()
        .searcher
        .search(&SearchQuery { query: Some("anything".into()), ..SearchQuery::default() })
        .await
        .expect("custom async search");
    assert_eq!(out.hits.len(), 1);
    assert_eq!(out.hits[0].mcp_name, "db.backup");
    assert!((out.hits[0].score - 42.0).abs() < 1e-6);
}

#[tokio::test]
async fn hybrid_search_malformed_reranker_output_respects_fallback_flag() {
    struct MalformedReranker;
    impl Reranker for MalformedReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            _documents: &'a [&'a str],
            _top_n: usize,
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
            Box::pin(std::future::ready(Ok(vec![
                RerankResult { index: 999, score: 1.0 },
                RerankResult { index: 0, score: f64::NAN },
            ])))
        }
    }

    // Fallback enabled -> degrades cleanly to Stage-1 BM25F ranking.
    let cm_fb = build_three_domain_router()
        .into_server()
        .codemode()
        .reranker(MalformedReranker)
        .try_build()
        .expect("sync build with reranker");
    let out = cm_fb
        .catalog()
        .searcher
        .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
        .await
        .expect("malformed reranker should fall back");
    assert_eq!(out.hits[0].mcp_name, "github.list_prs");

    // Strict mode -> surfaces CodeModeError::Search.
    let cm_strict = build_three_domain_router()
        .into_server()
        .codemode()
        .reranker(MalformedReranker)
        .hybrid_search(HybridSearchConfig::builder().fallback_on_error(false).build())
        .try_build()
        .expect("sync build strict");
    let err = cm_strict
        .catalog()
        .searcher
        .search(&SearchQuery { query: Some("pull requests".into()), ..SearchQuery::default() })
        .await
        .expect_err("strict mode must reject malformed reranker output");
    assert!(matches!(err, CodeModeError::Search(_)));
}

#[cfg(feature = "codemode")]
#[tokio::test]
async fn hybrid_search_end_to_end_over_mcp_search_tools() {
    use rmcp::ServiceExt;
    use rmcp::model::CallToolRequestParams;

    run_compat(async {
        let (embedder, _, _) = SemanticMockEmbedder::new();
        let cm = build_three_domain_router()
            .into_server()
            .codemode()
            .embedder(embedder)
            .try_build_async()
            .await
            .expect("hybrid codemode");

        let (server_io, client_io) = tokio::io::duplex(64 * 1024);
        let server_task = spawn_server_task(async move {
            let running = cm.serve(server_io).await.expect("serve");
            let _ = running.waiting().await;
        });
        let client = ().serve(client_io).await.expect("client");

        let res = client
            .call_tool(
                CallToolRequestParams::new("search_tools").with_arguments(
                    serde_json::from_value(serde_json::json!({
                        "query": "帮我扣款",
                        "limit": 3
                    }))
                    .unwrap(),
                ),
            )
            .await
            .expect("search_tools over MCP");

        assert_ne!(res.is_error, Some(true));
        let text =
            res.content.first().and_then(|c| c.as_text()).map(|t| t.text.as_str()).unwrap_or("");
        assert!(
            text.contains("billing.charge_card"),
            "expected semantic hit in search_tools output, got: {text}"
        );

        client.cancel().await.expect("cancel");
        server_task.await.expect("join");
    })
    .await;
}

#[tokio::test]
async fn hybrid_search_dogfood_regressions_rerank_total_ancestor_summary_and_truncation() {
    use std::sync::Mutex;

    // 1. Capture documents sent to embedder to verify ancestor group summary fallback & UTF-8 safe truncation.
    let captured_docs = Arc::new(Mutex::new(Vec::<String>::new()));
    struct CapturingEmbedder(Arc<Mutex<Vec<String>>>);
    impl Embedder for CapturingEmbedder {
        fn embed<'a>(
            &'a self,
            purpose: EmbedPurpose,
            texts: &'a [&'a str],
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
            if purpose == EmbedPurpose::Document {
                self.0.lock().unwrap().extend(texts.iter().map(|s| (*s).to_string()));
            }
            Box::pin(std::future::ready(Ok(vec![vec![1.0, 0.0]; texts.len()])))
        }
    }

    // Empty-returning reranker simulates filtering all irrelevant candidates.
    struct RejectAllReranker;
    impl Reranker for RejectAllReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            _documents: &'a [&'a str],
            _top_n: usize,
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
            Box::pin(std::future::ready(Ok(Vec::new())))
        }
    }

    let router = McpRouter::new().nest(
        "github",
        McpRouter::new().summary("GitHub 仓库与代码评审管理").nest(
            "pr",
            McpRouter::new().route(
                "list",
                (bare_tool("list", "列出所有待审核的合并请求，支持分页过滤与状态筛选"), ok_handler),
            ),
        ),
    );

    let cm = router
        .into_server()
        .codemode()
        .embedder(CapturingEmbedder(Arc::clone(&captured_docs)))
        .reranker(RejectAllReranker)
        .hybrid_search(HybridSearchConfig::builder().max_document_chars(64).build())
        .try_build_async()
        .await
        .expect("build hybrid");

    // Hybrid meta-tool description advertises natural-language or keyword query.
    let desc = cm.catalog().search_meta_tool.description.as_deref().unwrap_or("");
    assert!(desc.contains("natural-language or keyword query"), "unexpected desc: {desc}");

    // Captured document inherited parent `github` summary and was safely truncated to <= 64 chars.
    {
        let docs = captured_docs.lock().unwrap();
        assert_eq!(docs.len(), 1);
        assert!(docs[0].contains("GitHub 仓库"), "expected ancestor summary in doc: {}", docs[0]);
        assert!(
            docs[0].chars().count() <= 64,
            "expected <= 64 chars, got {}",
            docs[0].chars().count()
        );
    }

    // Reranker returning 0 items sets total_matched = 0 (not stage1.len()).
    let out = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("unrelated".into()),
            limit: Some(5),
            ..SearchQuery::default()
        })
        .await
        .expect("search");
    assert!(out.hits.is_empty());
    assert_eq!(out.total_matched, 0);
}

#[tokio::test]
async fn hybrid_search_reranker_budget_and_total_are_limit_independent() {
    struct BudgetReranker {
        calls: Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
    }

    impl Reranker for BudgetReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            documents: &'a [&'a str],
            top_n: usize,
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<RerankResult>, CodeModeError>> {
            self.calls.lock().unwrap().push((documents.len(), top_n));
            let results = (0..documents.len().min(top_n))
                .map(|index| RerankResult { index, score: 1.0 })
                .collect();
            Box::pin(std::future::ready(Ok(results)))
        }
    }

    let mut router: McpRouter<()> = McpRouter::new();
    for index in 0..10 {
        let name = format!("tool{index}");
        router = router.route(
            format!("group.{name}"),
            (bare_tool(&name, "common searchable tool"), ok_handler),
        );
    }
    let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cm = router
        .into_server()
        .codemode()
        .reranker(BudgetReranker { calls: Arc::clone(&calls) })
        .hybrid_search(HybridSearchConfig::builder().stage1_candidates(2).build())
        .try_build()
        .expect("reranker-only build");

    for limit in [10, 1, 2] {
        let outcome = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("common".into()),
                limit: Some(limit),
                ..SearchQuery::default()
            })
            .await
            .expect("search");
        assert_eq!(outcome.hits.len(), limit.min(2));
        assert_eq!(outcome.total_matched, 2);
    }
    let recorded = calls.lock().unwrap();
    assert_eq!(recorded.as_slice(), &[(2, 2), (2, 2), (2, 2)]);
}

#[tokio::test]
async fn hybrid_search_dense_recall_total_is_limit_independent() {
    let (embedder, _, _) = SemanticMockEmbedder::new();
    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .hybrid_search(
            HybridSearchConfig::builder().stage1_candidates(2).min_vector_similarity(-1.0).build(),
        )
        .try_build_async()
        .await
        .expect("hybrid build");

    for limit in [1, 2, 3] {
        let outcome = cm
            .catalog()
            .searcher
            .search(&SearchQuery {
                query: Some("帮我扣款".into()),
                limit: Some(limit),
                ..SearchQuery::default()
            })
            .await
            .expect("dense search");
        assert_eq!(outcome.hits.len(), limit.min(2));
        assert_eq!(outcome.total_matched, 2);
    }
}

#[test]
fn hybrid_search_tool_annotations_reflect_backend_capabilities() {
    let local =
        build_three_domain_router().into_server().codemode().try_build().expect("local build");
    let local_annotations = local.catalog().search_meta_tool.annotations.as_ref().unwrap();
    assert_eq!(local_annotations.open_world_hint, Some(false));

    let hybrid = build_three_domain_router()
        .into_server()
        .codemode()
        .reranker(PromotingReranker {
            target_substring: "db.backup".into(),
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .try_build()
        .expect("hybrid build");
    let hybrid_annotations = hybrid.catalog().search_meta_tool.annotations.as_ref().unwrap();
    assert_eq!(hybrid_annotations.open_world_hint, Some(true));
}

#[tokio::test]
async fn hybrid_search_vector_only_skips_bm25_and_returns_raw_cosine_similarity() {
    let (embedder, _, _) = SemanticMockEmbedder::new();
    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .hybrid_search(
            HybridSearchConfig::builder().vector_only().min_vector_similarity(0.5).build(),
        )
        .try_build_async()
        .await
        .expect("vector-only build");

    // Query has no BM25 overlap with billing.charge_card, but exact unit cosine similarity 1.0.
    let outcome = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("帮我扣款".into()),
            limit: Some(5),
            ..SearchQuery::default()
        })
        .await
        .expect("vector-only search");
    assert_eq!(outcome.hits.len(), 1);
    assert_eq!(outcome.hits[0].mcp_name, "billing.charge_card");
    // Raw cosine similarity (~1.0), not compressed RRF (~0.016).
    assert!(
        (outcome.hits[0].score - 1.0).abs() < 1e-5,
        "expected raw cosine similarity ~1.0, got {}",
        outcome.hits[0].score
    );

    // A query matching a BM25 keyword ("backup") whose query vector is orthogonal ([1, 0, 0]
    // vs docs [0, 1, 0]) must NOT be injected by BM25F in VectorOnly mode.
    struct OrthogonalQueryEmbedder;
    impl Embedder for OrthogonalQueryEmbedder {
        fn embed<'a>(
            &'a self,
            purpose: EmbedPurpose,
            texts: &'a [&'a str],
        ) -> rmcp_router::BoxFuture<'a, Result<Vec<Vec<f32>>, CodeModeError>> {
            let v = match purpose {
                EmbedPurpose::Document => vec![0.0, 1.0, 0.0],
                EmbedPurpose::Query => vec![1.0, 0.0, 0.0],
            };
            Box::pin(std::future::ready(Ok(vec![v; texts.len()])))
        }
    }
    let cm_orth = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(OrthogonalQueryEmbedder)
        .hybrid_search(
            HybridSearchConfig::builder().vector_only().min_vector_similarity(0.5).build(),
        )
        .try_build_async()
        .await
        .expect("orthogonal vector-only build");
    let orth_out = cm_orth
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("backup".into()),
            limit: Some(5),
            ..SearchQuery::default()
        })
        .await
        .expect("orthogonal vector search");
    assert!(orth_out.hits.is_empty(), "BM25F must not inject hits in VectorOnly mode");
    assert_eq!(orth_out.total_matched, 0);
}

#[tokio::test]
async fn hybrid_zero_bm25_weight_preserves_rrf_scoring() {
    let (embedder, _, _) = SemanticMockEmbedder::new();
    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .hybrid_search(
            HybridSearchConfig::builder()
                .bm25_weight(0.0)
                .vector_weight(2.0)
                .rrf_k(60.0)
                .min_vector_similarity(0.25)
                .build(),
        )
        .try_build_async()
        .await
        .expect("zero-lexical-weight hybrid build");

    let outcome = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("backup 扣款".into()),
            limit: Some(10),
            ..SearchQuery::default()
        })
        .await
        .expect("hybrid search");
    assert_eq!(outcome.hits.len(), 1);
    assert_eq!(outcome.hits[0].mcp_name, "billing.charge_card");
    assert_eq!(outcome.total_matched, 1);
    assert!((outcome.hits[0].score - 2.0 / 61.0).abs() < 1e-6);
}

#[tokio::test]
async fn hybrid_search_validates_invalid_recall_modes_at_build_time() {
    // VectorOnly without an Embedder must fail fast on try_build (reranker-only).
    let err = build_three_domain_router()
        .into_server()
        .codemode()
        .reranker(PromotingReranker {
            target_substring: "db.backup".into(),
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .hybrid_search(HybridSearchConfig::vector_only())
        .try_build()
        .err()
        .expect("vector_only without embedder must fail");
    assert!(matches!(err, CodeModeError::Search(msg) if msg.contains("VectorOnly")));

    // VectorOnly without an Embedder must also fail fast on try_build_async.
    let err_async = build_three_domain_router()
        .into_server()
        .codemode()
        .reranker(PromotingReranker {
            target_substring: "db.backup".into(),
            calls: Arc::new(AtomicUsize::new(0)),
        })
        .hybrid_search(HybridSearchConfig::vector_only())
        .try_build_async()
        .await
        .err()
        .expect("vector_only without embedder must fail async");
    assert!(matches!(err_async, CodeModeError::Search(msg) if msg.contains("VectorOnly")));

    use rmcp_router::codemode::{HybridSearcher, SearchConfig};
    use std::collections::BTreeMap;

    let direct_err = HybridSearcher::build_with_reranker(
        Vec::new(),
        SearchConfig::default(),
        "tools",
        &BTreeMap::new(),
        Arc::new(PromotingReranker {
            target_substring: "db.backup".into(),
            calls: Arc::new(AtomicUsize::new(0)),
        }),
        HybridSearchConfig::vector_only(),
    )
    .err()
    .expect("public synchronous constructor must validate vector-only mode");
    assert!(matches!(direct_err, CodeModeError::Search(msg) if msg.contains("VectorOnly")));

    let default_hybrid = HybridSearcher::build_with_reranker(
        Vec::new(),
        SearchConfig::default(),
        "tools",
        &BTreeMap::new(),
        Arc::new(PromotingReranker {
            target_substring: "db.backup".into(),
            calls: Arc::new(AtomicUsize::new(0)),
        }),
        HybridSearchConfig::default(),
    );
    assert!(default_hybrid.is_ok());

    // Both hybrid weights zero must fail fast.
    let (embedder, _, _) = SemanticMockEmbedder::new();
    let err_zero = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(embedder)
        .hybrid_search(HybridSearchConfig::builder().bm25_weight(0.0).vector_weight(0.0).build())
        .try_build_async()
        .await
        .err()
        .expect("zero-both weights must fail");
    assert!(matches!(err_zero, CodeModeError::Search(msg) if msg.contains("positive weight")));
}

#[tokio::test]
async fn hybrid_search_accepts_boxed_dyn_embedder_and_reranker() {
    let (embedder, _, _) = SemanticMockEmbedder::new();
    let boxed_embedder: Box<dyn Embedder> = Box::new(embedder);
    let boxed_reranker: Box<dyn Reranker> = Box::new(PromotingReranker {
        target_substring: "db.backup".into(),
        calls: Arc::new(AtomicUsize::new(0)),
    });

    let cm = build_three_domain_router()
        .into_server()
        .codemode()
        .embedder(boxed_embedder)
        .reranker(boxed_reranker)
        .hybrid_search(HybridSearchConfig::vector_only())
        .try_build_async()
        .await
        .expect("boxed dyn traits build");

    let out = cm
        .catalog()
        .searcher
        .search(&SearchQuery {
            query: Some("帮我扣款".into()),
            limit: Some(3),
            ..SearchQuery::default()
        })
        .await
        .expect("boxed search");
    assert!(!out.hits.is_empty());
}
