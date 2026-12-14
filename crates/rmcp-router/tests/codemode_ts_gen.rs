#![cfg(feature = "codemode-core")]

#[expect(dead_code)]
mod common;

use common::*;
use rmcp::model::{Tool, ToolAnnotations};
use rmcp_router::McpRouter;
#[cfg(feature = "codemode")]
use rmcp_router::codemode::{
    schema::TsGenOptions, schema::find_dangling_refs, schema::generate_dts,
};
use serde_json::Value;
use serde_json::json;
use std::sync::Arc;

#[cfg(feature = "codemode")]
#[test]
fn ts_gen_cross_tool_defs_self_root_and_json_pointer_escape() {
    // Two tools in the same namespace both define `$defs.Wrapper` pointing to `#/$defs/Inner`,
    // but Tool A's `Inner` is `string` and Tool B's `Inner` is `number`.
    let schema_a: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "wrap": { "$ref": "#/$defs/Wrapper" }
        },
        "required": ["wrap"],
        "$defs": {
            "Wrapper": {
                "type": "object",
                "properties": { "val": { "$ref": "#/$defs/Inner" } },
                "required": ["val"]
            },
            "Inner": { "type": "string" }
        }
    }))
    .unwrap();

    let schema_b: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "wrap": { "$ref": "#/$defs/Wrapper" }
        },
        "required": ["wrap"],
        "$defs": {
            "Wrapper": {
                "type": "object",
                "properties": { "val": { "$ref": "#/$defs/Inner" } },
                "required": ["val"]
            },
            "Inner": { "type": "number" }
        }
    }))
    .unwrap();

    // Schema with self-root `"#"` and JSON Pointer escaped key `"a/b~c"`.
    let schema_c: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "next": { "$ref": "#" },
            "meta": { "$ref": "#/$defs/a~1b~0c" }
        },
        "$defs": {
            "a/b~c": {
                "type": "object",
                "properties": { "flag": { "type": "boolean" } },
                "required": ["flag"]
            }
        }
    }))
    .unwrap();

    assert!(
        find_dangling_refs(&schema_c).is_empty(),
        "self-root and escaped JSON pointer must resolve"
    );

    let tool_a = Tool::new("ns.alpha", "Alpha", Arc::new(schema_a));
    let tool_b = Tool::new("ns.beta", "Beta", Arc::new(schema_b));
    let tool_c = Tool::new("ns.gamma", "Gamma", Arc::new(schema_c));

    let dts = generate_dts(&[&tool_a, &tool_b, &tool_c], &TsGenOptions::default());

    assert!(dts.contains("export interface Wrapper"), "missing first Wrapper:\n{dts}");
    assert!(
        dts.contains("export interface BetaWrapper"),
        "second tool's structurally distinct Wrapper must not be falsely deduplicated:\n{dts}"
    );
    assert!(
        dts.contains("next?: GammaInput;"),
        "self-root `#` should resolve to GammaInput:\n{dts}"
    );
    assert!(
        dts.contains("flag: boolean;"),
        "escaped JSON pointer `$defs/a/b~c` should resolve:\n{dts}"
    );
}
#[cfg(feature = "codemode")]
#[test]
fn ts_gen_handles_aliases_shared_dags_and_reference_siblings() {
    let alias_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "value": { "$ref": "#/$defs/A" } },
        "$defs": {
            "A": { "$ref": "#/$defs/B" },
            "B": { "type": "string" }
        }
    }))
    .unwrap();
    let alias_tool = Tool::new("ns.alias", "Alias", Arc::new(alias_schema));
    let alias_dts = generate_dts(&[&alias_tool], &TsGenOptions::default());
    assert!(alias_dts.contains("export type B = string;"), "missing B alias:\n{alias_dts}");
    assert!(alias_dts.contains("export type A = B;"), "alias should reference B:\n{alias_dts}");
    assert!(!alias_dts.contains("export type A = A;"), "self alias generated:\n{alias_dts}");

    let sibling_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "a": { "$ref": "#/$defs/A" },
            "b": { "$ref": "#/$defs/B" }
        },
        "$defs": {
            "Leaf": { "type": "string" },
            "A": {
                "type": "object",
                "properties": { "v": { "$ref": "#/$defs/Leaf", "nullable": true } },
                "required": ["v"]
            },
            "B": {
                "type": "object",
                "properties": { "v": { "$ref": "#/$defs/Leaf" } },
                "required": ["v"]
            }
        }
    }))
    .unwrap();
    let sibling_tool = Tool::new("ns.siblings", "Siblings", Arc::new(sibling_schema));
    let sibling_dts = generate_dts(&[&sibling_tool], &TsGenOptions::default());
    assert!(sibling_dts.contains("export interface A"), "missing nullable A:\n{sibling_dts}");
    assert!(sibling_dts.contains("export interface B"), "B incorrectly reused A:\n{sibling_dts}");
    assert!(sibling_dts.contains("v: Leaf | null;"), "lost reference nullability:\n{sibling_dts}");
    assert!(
        sibling_dts.contains("v: Leaf;"),
        "incorrectly transferred nullability:\n{sibling_dts}"
    );

    let nested_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "oneOf": [{
            "type": "object",
            "properties": { "x": { "type": ["string", "null", "number"] } }
        }],
        "nullable": true
    }))
    .unwrap();
    let nested_tool = Tool::new("ns.nested", "Nested", Arc::new(nested_schema));
    let nested_dts = generate_dts(&[&nested_tool], &TsGenOptions::default());
    assert!(
        nested_dts.contains("export type NestedInput = { x?: string | null | number } | null;"),
        "nested null suppressed outer nullability:\n{nested_dts}"
    );

    let recursive_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "node": { "$ref": "#/$defs/Node" } },
        "$defs": {
            "Node": {
                "type": "object",
                "properties": { "next": { "$ref": "#/$defs/Node", "nullable": true } }
            }
        }
    }))
    .unwrap();
    let recursive_tool = Tool::new("ns.recursive", "Recursive", Arc::new(recursive_schema));
    let recursive_dts = generate_dts(&[&recursive_tool], &TsGenOptions::default());
    assert!(
        recursive_dts.contains("next?: Node | null;"),
        "recursive object definition regressed:\n{recursive_dts}"
    );

    let mut definitions = serde_json::Map::new();
    definitions.insert("D0".to_string(), json!({ "type": "string" }));
    for depth in 1..=24 {
        definitions.insert(
            format!("D{depth}"),
            json!({
                "type": "object",
                "properties": {
                    "left": { "$ref": format!("#/$defs/D{}", depth - 1) },
                    "right": { "$ref": format!("#/$defs/D{}", depth - 1) }
                }
            }),
        );
    }
    let dag_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "value": { "$ref": "#/$defs/D24" } },
        "$defs": Value::Object(definitions)
    }))
    .unwrap();
    let dag_tool = Tool::new("ns.dag", "DAG", Arc::new(dag_schema));
    let dag_dts = generate_dts(&[&dag_tool], &TsGenOptions::default());
    assert!(dag_dts.contains("export interface D24"), "missing shared DAG root:\n{dag_dts}");
    assert!(dag_dts.contains("export type D0 = string;"), "missing shared DAG leaf:\n{dag_dts}");
}
#[cfg(feature = "codemode")]
#[test]
fn ts_gen_preserves_literal_and_nullable_semantics_and_bounds_cycles() {
    let nullable_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "a": { "$ref": "#/$defs/A" },
            "b": { "$ref": "#/$defs/B" }
        },
        "required": ["a", "b"],
        "$defs": {
            "Leaf": {
                "type": "object",
                "properties": { "value": { "type": "string" } },
                "nullable": true
            },
            "A": {
                "type": "object",
                "properties": { "x": { "$ref": "#/$defs/Leaf" } },
                "required": ["x"]
            },
            "B": {
                "type": "object",
                "properties": {
                    "x": {
                        "type": "object",
                        "properties": { "value": { "type": "string" } },
                        "nullable": true
                    }
                },
                "required": ["x"]
            }
        }
    }))
    .unwrap();
    let nullable_tool =
        Tool::new("ns.nullable_objects", "Nullable objects", Arc::new(nullable_schema));
    let nullable_dts = generate_dts(&[&nullable_tool], &TsGenOptions::default());
    assert!(
        nullable_dts.contains("export type Leaf = { value?: string } | null;"),
        "nullable object was hoisted without nullability:\n{nullable_dts}"
    );

    let literal_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "a": { "$ref": "#/$defs/A" },
            "b": { "$ref": "#/$defs/B" }
        },
        "$defs": {
            "Leaf": { "type": "string" },
            "A": { "const": { "$ref": "#/$defs/Leaf" } },
            "B": { "const": { "type": "string" } }
        }
    }))
    .unwrap();
    let literal_tool = Tool::new("ns.literal_refs", "Literal refs", Arc::new(literal_schema));
    let literal_dts = generate_dts(&[&literal_tool], &TsGenOptions::default());
    assert!(literal_dts.contains("export type A"), "missing literal A:\n{literal_dts}");
    assert!(literal_dts.contains("export type B"), "literal B reused A:\n{literal_dts}");

    let mut definitions = serde_json::Map::new();
    definitions.insert(
        "D0".to_string(),
        json!({
            "type": "object",
            "properties": { "next": { "$ref": "#/$defs/D0", "nullable": true } }
        }),
    );
    for depth in 1..=24 {
        definitions.insert(
            format!("D{depth}"),
            json!({
                "type": "object",
                "properties": {
                    "left": { "$ref": format!("#/$defs/D{}", depth - 1) },
                    "right": { "$ref": format!("#/$defs/D{}", depth - 1) }
                }
            }),
        );
    }
    let cyclic_schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": { "value": { "$ref": "#/$defs/D24" } },
        "$defs": Value::Object(definitions)
    }))
    .unwrap();
    let cyclic_tool = Tool::new("ns.cyclic_dag", "Cyclic DAG", Arc::new(cyclic_schema));
    let cyclic_dts = generate_dts(&[&cyclic_tool], &TsGenOptions::default());
    assert!(cyclic_dts.contains("export interface D24"), "missing cyclic DAG root");
    assert!(cyclic_dts.contains("next?: D0 | null;"), "lost recursive declaration:\n{cyclic_dts}");
}
#[cfg(feature = "codemode-core")]
#[test]
fn audit_verified_catalog_policy_and_ts_gen_fixes() {
    use rmcp::model::Tool;
    use rmcp_router::codemode::{CodeModeConfig, ExecutionConfig, TsGenOptions, generate_dts};
    use serde_json::json;

    // 1. Catalog policy filtering consistency across bindings, report, and render_dts.
    let mut ro = ToolAnnotations::new();
    ro.read_only_hint = Some(true);
    ro.destructive_hint = Some(false);
    let mut rw = ToolAnnotations::new();
    rw.read_only_hint = Some(false);
    rw.destructive_hint = Some(true);

    let cfg = CodeModeConfig::builder()
        .execution(ExecutionConfig::builder().read_only_only(true).build())
        .build();
    let cm = McpRouter::new()
        .route("db.read", (bare_tool("read", "Read db").annotate(ro), ok_handler))
        .route("db.delete", (bare_tool("delete", "Delete db").annotate(rw), ok_handler))
        .into_server()
        .codemode()
        .config(cfg)
        .try_build()
        .expect("valid codemode");

    let report = cm.catalog().report();
    assert_eq!(report.searchable_tools, 1);
    assert_eq!(report.code_mode_tools, 1);
    assert!(!cm.render_dts().contains("delete"));

    // 2. ts_gen emits @mcpTool when group segment is sanitized and avoids `| null | null`.
    let schema: rmcp::model::JsonObject = serde_json::from_value(json!({
        "type": "object",
        "properties": {
            "val": {
                "anyOf": [{ "type": "string" }, { "type": "null" }],
                "nullable": true
            }
        },
        "required": ["val"]
    }))
    .unwrap();
    let t = Tool::new("my-org.list_prs", "List PRs", Arc::new(schema));
    let dts = generate_dts(&[&t], &TsGenOptions::default());
    assert!(dts.contains("@mcpTool my-org.list_prs"), "missing @mcpTool:\n{dts}");
    assert!(!dts.contains("| null | null"), "duplicate | null:\n{dts}");
    assert!(dts.contains("val: string | null;"), "expected single | null:\n{dts}");
}
