//! JSON Schema to TypeScript `.d.ts` declaration generator with namespace grouping
//! and structural `$defs` deduplication.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::Hasher as _;

use rmcp::model::{JsonObject, Tool, ToolAnnotations};
use serde_json::Value;

use crate::codemode::schema::sanitize::{
    format_ts_property_key, sanitize_identifier, to_pascal_case,
};

/// Options controlling namespace layout in generated declarations.
///
/// The default root is `tools`, and dot-delimited MCP names such as `github.pr.list` become
/// `tools.github.pr.list`. The root and path segments are sanitized; use catalog validation when
/// collisions should be reported rather than merely rendered.
#[derive(Debug, Clone)]
pub struct TsGenOptions {
    /// Root declaration namespace, sanitized with [`sanitize_identifier`]. Defaults to `"tools"`.
    pub root_namespace: String,
}

impl Default for TsGenOptions {
    fn default() -> Self {
        Self { root_namespace: "tools".to_string() }
    }
}

/// Generates a complete `declare namespace <root> { ... }` string for `tools`.
///
/// Tool namespaces, function names, and generated types are deterministically ordered. Functions
/// return `Promise<T>` because the declarations describe asynchronous MCP calls. Empty input
/// objects omit the argument; absent outputs use `unknown`. See the [module guide](crate::codemode::schema)
/// for a runnable example and schema conversion details.
///
/// This function renders declarations but does not reject collisions or dangling references.
/// Use [`find_dangling_refs`] or [`CodeMode::validate`](crate::codemode::CodeMode::validate)
/// when invalid declarations should be diagnosed explicitly.
#[must_use]
pub fn generate_dts(tools: &[&Tool], options: &TsGenOptions) -> String {
    let owned_segments: Vec<Vec<String>> = tools
        .iter()
        .map(|tool| {
            let parts: Vec<&str> =
                tool.name.as_ref().split('.').filter(|s| !s.is_empty()).collect();
            let raw = if parts.is_empty() { vec![tool.name.as_ref()] } else { parts };
            raw.into_iter().map(sanitize_identifier).collect()
        })
        .collect();
    let paired: Vec<(&Tool, &[String])> = tools
        .iter()
        .zip(owned_segments.iter())
        .map(|(tool, segs)| (*tool, segs.as_slice()))
        .collect();
    generate_dts_with_paths(&paired, options)
}

/// Generates declarations using explicit sanitized path segments (excluding the root namespace),
/// ensuring `.d.ts` declarations match runtime JS bindings even when a non-dot [`crate::Separator`]
/// is used.
#[must_use]
pub(crate) fn generate_dts_with_paths(
    tools: &[(&Tool, &[String])],
    options: &TsGenOptions,
) -> String {
    let mut root = NamespaceNode::default();

    for (tool, segments) in tools {
        let fallback_seg;
        let effective: &[String] = if segments.is_empty() {
            fallback_seg = [sanitize_identifier(tool.name.as_ref())];
            &fallback_seg
        } else {
            segments
        };
        let (groups, fn_name) = match effective.split_last() {
            Some((last, prefix)) => (prefix, last.clone()),
            None => continue,
        };

        let mut node = &mut root;
        for g in groups {
            node = node.children.entry(g.clone()).or_default();
        }
        node.tools.push(ToolInNamespace { tool, fn_name, full_path: effective.join(".") });
    }

    let root_ident = sanitize_identifier(&options.root_namespace);
    let mut out = String::new();
    let _ = writeln!(out, "declare namespace {root_ident} {{");
    render_namespace_body(&root, 1, &mut out);
    out.push('}');
    out
}

/// Returns sorted, deduplicated `$ref` strings that do not resolve locally.
///
/// Only `#/$defs/...` and `#/definitions/...` pointers can resolve. External URLs and other
/// reference forms are returned as dangling because this generator does not fetch external
/// schemas. An empty vector means every reference in this schema resolves locally; it does not
/// validate the rest of the JSON Schema.
#[must_use]
pub fn find_dangling_refs(schema: &JsonObject) -> Vec<String> {
    let defs = collect_defs(schema);
    let mut dangling = Vec::new();
    let root_val = Value::Object(schema.clone());
    collect_dangling_refs_inner(&root_val, &defs, &mut dangling);
    dangling.sort();
    dangling.dedup();
    dangling
}

struct ToolInNamespace<'a> {
    tool: &'a Tool,
    fn_name: String,
    full_path: String,
}

#[derive(Default)]
struct NamespaceNode<'a> {
    tools: Vec<ToolInNamespace<'a>>,
    children: BTreeMap<String, NamespaceNode<'a>>,
}

struct HoistedType {
    name: String,
    doc: Option<String>,
    body: TypeDeclBody,
}

enum TypeDeclBody {
    Interface(Vec<InterfaceField>),
    Alias(String),
}

struct InterfaceField {
    key: String,
    optional: bool,
    ts_type: String,
    doc: Option<String>,
}

struct NamespaceScope {
    /// Hoisted type declarations in deterministic insertion order.
    types: Vec<HoistedType>,
    /// Map from structural fingerprint -> allocated TS type name (structural deduplication).
    canonical_to_name: HashMap<u64, String>,
    /// Set of already-allocated type names in this namespace (for collision disambiguation).
    used_names: HashSet<String>,
}

impl NamespaceScope {
    fn new() -> Self {
        Self { types: Vec::new(), canonical_to_name: HashMap::new(), used_names: HashSet::new() }
    }

    fn allocate_name(&mut self, preferred: &str, tool_prefix: &str) -> String {
        let base = to_pascal_case(preferred);
        if !self.used_names.contains(&base) {
            self.used_names.insert(base.clone());
            return base;
        }
        let prefixed = format!("{}{}", to_pascal_case(tool_prefix), base);
        if !self.used_names.contains(&prefixed) {
            self.used_names.insert(prefixed.clone());
            return prefixed;
        }
        let mut i = 2usize;
        loop {
            let candidate = format!("{prefixed}{i}");
            if !self.used_names.contains(&candidate) {
                self.used_names.insert(candidate.clone());
                return candidate;
            }
            i += 1;
        }
    }
}

fn render_namespace_body(node: &NamespaceNode<'_>, indent: usize, out: &mut String) {
    let mut scope = NamespaceScope::new();
    let mut fn_decls: Vec<String> = Vec::new();

    // Sort tools deterministically by sanitized fn_name.
    let mut tools_sorted: Vec<&ToolInNamespace<'_>> = node.tools.iter().collect();
    tools_sorted.sort_by(|a, b| a.fn_name.cmp(&b.fn_name));

    for entry in tools_sorted {
        let tool = entry.tool;
        let fn_name = &entry.fn_name;
        let pascal_fn = to_pascal_case(fn_name);

        // Input type
        let input_param = if is_empty_object_schema(&tool.input_schema) {
            String::new()
        } else {
            let input_defs = collect_defs(&tool.input_schema);
            let input_val = Value::Object((*tool.input_schema).clone());
            let input_type_name = hoist_top_level_type(
                &mut scope,
                &format!("{pascal_fn}Input"),
                fn_name,
                &input_val,
                &input_defs,
            );
            format!("input: {input_type_name}")
        };

        // Output type
        let output_type = match &tool.output_schema {
            Some(schema) => {
                let output_defs = collect_defs(schema);
                let output_val = Value::Object((**schema).clone());
                if is_object_with_properties(&output_val) {
                    hoist_top_level_type(
                        &mut scope,
                        &format!("{pascal_fn}Output"),
                        fn_name,
                        &output_val,
                        &output_defs,
                    )
                } else {
                    let mut ctx = ResolveCtx {
                        scope: &mut scope,
                        defs: &output_defs,
                        tool_prefix: fn_name,
                        root_type_name: None,
                        in_progress: HashMap::new(),
                        boundary_depth: 0,
                    };
                    schema_to_ts_type(&output_val, &mut ctx)
                }
            }
            None => "unknown".to_string(),
        };

        let mut fn_buf = String::new();
        let doc = build_tool_jsdoc(tool, &entry.full_path);
        if !doc.is_empty() {
            write_jsdoc(&doc, indent, &mut fn_buf);
        }
        write_indent(indent, &mut fn_buf);
        let _ =
            writeln!(fn_buf, "export function {fn_name}({input_param}): Promise<{output_type}>;");
        fn_decls.push(fn_buf);
    }

    let mut wrote_section = false;

    // 1. Emit unique hoisted types first.
    for ty in &scope.types {
        if wrote_section {
            out.push('\n');
        }
        render_hoisted_type(ty, indent, out);
        wrote_section = true;
    }

    // 2. Emit functions.
    for decl in &fn_decls {
        if wrote_section {
            out.push('\n');
        }
        out.push_str(decl);
        wrote_section = true;
    }

    // 3. Emit nested child namespaces.
    for (child_name, child_node) in &node.children {
        if wrote_section {
            out.push('\n');
        }
        write_indent(indent, out);
        let _ = writeln!(out, "namespace {child_name} {{");
        render_namespace_body(child_node, indent + 1, out);
        write_indent(indent, out);
        out.push_str("}\n");
        wrote_section = true;
    }
}

fn hoist_top_level_type(
    scope: &mut NamespaceScope,
    preferred_name: &str,
    tool_prefix: &str,
    schema: &Value,
    defs: &BTreeMap<String, Value>,
) -> String {
    let type_name = scope.allocate_name(preferred_name, tool_prefix);
    let doc = extract_schema_doc(schema);
    let mut ctx = ResolveCtx {
        scope,
        defs,
        tool_prefix,
        root_type_name: Some(type_name.clone()),
        in_progress: HashMap::new(),
        boundary_depth: 0,
    };
    let body = build_type_decl_body(schema, &mut ctx);
    ctx.scope.types.push(HoistedType { name: type_name.clone(), doc, body });
    type_name
}

struct ResolveCtx<'a> {
    scope: &'a mut NamespaceScope,
    /// Local definitions keyed by full JSON Pointer (`#/$defs/...` or `#/definitions/...`).
    defs: &'a BTreeMap<String, Value>,
    tool_prefix: &'a str,
    /// Allocated name of the enclosing root schema type (used to resolve self-root `"#"` refs).
    root_type_name: Option<String>,
    /// Tracks local `$ref` pointers currently being expanded to prevent infinite recursion.
    in_progress: HashMap<String, InProgressRef>,
    /// Nesting depth of TypeScript-deferred positions (object properties, index signatures, array
    /// elements). Cycles closed without entering a deferred position would be TS2456 aliases.
    boundary_depth: usize,
}

struct InProgressRef {
    name: String,
    boundary_depth: usize,
}

fn has_additional_properties(schema: &Value) -> bool {
    matches!(schema.get("additionalProperties"), Some(Value::Bool(true) | Value::Object(_)))
}

fn build_type_decl_body(schema: &Value, ctx: &mut ResolveCtx<'_>) -> TypeDeclBody {
    // Emit an `export interface` only for pure object schemas without combinators or
    // `additionalProperties` (mixing typed properties with an index signature inside an
    // interface causes TypeScript error TS2411; use an intersection type alias instead).
    if is_object_with_properties(schema)
        && schema.get("nullable").and_then(Value::as_bool) != Some(true)
        && !has_additional_properties(schema)
        && schema.get("oneOf").is_none()
        && schema.get("anyOf").is_none()
        && schema.get("allOf").is_none()
    {
        let fields = extract_interface_fields(schema, ctx);
        TypeDeclBody::Interface(fields)
    } else {
        let ts_type = schema_to_ts_type(schema, ctx);
        TypeDeclBody::Alias(ts_type)
    }
}

fn extract_interface_fields(schema: &Value, ctx: &mut ResolveCtx<'_>) -> Vec<InterfaceField> {
    let required: BTreeSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let mut fields = Vec::new();
    ctx.boundary_depth += 1;
    if let Some(props) = schema.get("properties").and_then(Value::as_object) {
        let mut keys: Vec<&String> = props.keys().collect();
        keys.sort();
        for key in keys {
            let prop_schema = &props[key];
            let ts_type = schema_to_ts_type(prop_schema, ctx);
            let doc = extract_schema_doc(prop_schema);
            fields.push(InterfaceField {
                key: format_ts_property_key(key),
                optional: !required.contains(key.as_str()),
                ts_type,
                doc,
            });
        }
    }
    ctx.boundary_depth -= 1;
    fields
}

fn schema_to_ts_type(schema: &Value, ctx: &mut ResolveCtx<'_>) -> String {
    if let Some(b) = schema.as_bool() {
        return if b { "unknown" } else { "never" }.to_string();
    }

    let Some(obj) = schema.as_object() else {
        return "unknown".to_string();
    };

    let nullable = obj.get("nullable").and_then(Value::as_bool) == Some(true);

    // $ref
    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        return apply_nullable(resolve_ref(ref_str, ctx), nullable);
    }

    // const
    if let Some(const_val) = obj.get("const") {
        return apply_nullable(json_literal_to_ts(const_val), nullable);
    }

    // enum
    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        let mut parts: Vec<String> = enum_vals.iter().map(json_literal_to_ts).collect();
        if nullable && !parts.iter().any(|p| p == "null") {
            parts.push("null".to_string());
        }
        return if parts.is_empty() { "never".to_string() } else { parts.join(" | ") };
    }

    let has_sibling_obj = is_object_with_properties(schema) || has_additional_properties(schema);

    // oneOf / anyOf (preserving sibling `properties` e.g. from `#[serde(flatten)]`)
    for kw in ["oneOf", "anyOf"] {
        if let Some(variants) = obj.get(kw).and_then(Value::as_array) {
            let mut parts: Vec<String> = Vec::with_capacity(variants.len());
            for v in variants {
                let t = schema_to_ts_type(v, ctx);
                if !parts.contains(&t) {
                    parts.push(t);
                }
            }
            let union_ty = if parts.is_empty() { "never".to_string() } else { parts.join(" | ") };
            let has_null_part = !has_sibling_obj && parts.iter().any(|p| p == "null");
            let base = if has_sibling_obj {
                let obj_ty = inline_object_type(schema, ctx);
                let wrapped =
                    if union_ty.contains(" | ") { format!("({union_ty})") } else { union_ty };
                format!("{obj_ty} & {wrapped}")
            } else {
                union_ty
            };
            return apply_nullable(base, nullable && !has_null_part);
        }
    }

    // allOf (preserving sibling `properties` e.g. from `#[serde(flatten)]`)
    if let Some(members) = obj.get("allOf").and_then(Value::as_array) {
        let mut parts: Vec<String> = Vec::new();
        if has_sibling_obj {
            parts.push(inline_object_type(schema, ctx));
        }
        for m in members {
            let t = schema_to_ts_type(m, ctx);
            parts.push(if t.contains(" | ") { format!("({t})") } else { t });
        }
        let base = if parts.is_empty() { "unknown".to_string() } else { parts.join(" & ") };
        return apply_nullable(base, nullable);
    }

    // type: string | [string, ...]
    if let Some(ty_val) = obj.get("type") {
        let has_null_type = match ty_val {
            Value::String(ty) => ty == "null",
            Value::Array(types) => types.iter().any(|ty| ty.as_str() == Some("null")),
            _ => false,
        };
        let base = match ty_val {
            Value::String(s) => primitive_or_compound_type(s, schema, ctx),
            Value::Array(arr) => {
                let mut parts: Vec<String> = Vec::new();
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let t = primitive_or_compound_type(s, schema, ctx);
                        if !parts.contains(&t) {
                            parts.push(t);
                        }
                    }
                }
                if parts.is_empty() { "unknown".to_string() } else { parts.join(" | ") }
            }
            _ => "unknown".to_string(),
        };
        return apply_nullable(base, nullable && !has_null_type);
    }

    // Implicit object if properties or additionalProperties present without explicit "type"
    if obj.contains_key("properties") || obj.contains_key("additionalProperties") {
        let base = inline_object_type(schema, ctx);
        return if nullable { format!("{base} | null") } else { base };
    }

    "unknown".to_string()
}

fn apply_nullable(base: String, nullable: bool) -> String {
    if nullable { format!("{base} | null") } else { base }
}

fn primitive_or_compound_type(ty: &str, schema: &Value, ctx: &mut ResolveCtx<'_>) -> String {
    match ty {
        "string" => "string".to_string(),
        "integer" | "number" => "number".to_string(),
        "boolean" => "boolean".to_string(),
        "null" => "null".to_string(),
        "array" => {
            ctx.boundary_depth += 1;
            if let Some(prefix_items) = schema.get("prefixItems").and_then(Value::as_array) {
                let elems: Vec<String> =
                    prefix_items.iter().map(|s| schema_to_ts_type(s, ctx)).collect();
                ctx.boundary_depth -= 1;
                return format!("[{}]", elems.join(", "));
            }
            if let Some(items) = schema.get("items") {
                if let Some(tuple_arr) = items.as_array() {
                    let elems: Vec<String> =
                        tuple_arr.iter().map(|s| schema_to_ts_type(s, ctx)).collect();
                    ctx.boundary_depth -= 1;
                    return format!("[{}]", elems.join(", "));
                }
                let inner = schema_to_ts_type(items, ctx);
                ctx.boundary_depth -= 1;
                if inner.contains(" | ") || inner.contains(" & ") {
                    return format!("({inner})[]");
                }
                return format!("{inner}[]");
            }
            ctx.boundary_depth -= 1;
            "unknown[]".to_string()
        }
        "object" => inline_object_type(schema, ctx),
        _ => "unknown".to_string(),
    }
}

fn inline_object_type(schema: &Value, ctx: &mut ResolveCtx<'_>) -> String {
    let has_props = is_object_with_properties(schema);
    let addl_record = match schema.get("additionalProperties") {
        Some(Value::Bool(true)) => Some("Record<string, unknown>".to_string()),
        Some(addl @ Value::Object(_)) => {
            // Index-signature literals defer value resolution (unlike `Record<K, V>` aliases).
            ctx.boundary_depth += 1;
            let val_t = schema_to_ts_type(addl, ctx);
            ctx.boundary_depth -= 1;
            Some(format!("{{ [key: string]: {val_t} }}"))
        }
        Some(Value::Bool(false)) if !has_props => Some("Record<string, never>".to_string()),
        _ => None,
    };

    if !has_props {
        return addl_record.unwrap_or_else(|| "Record<string, unknown>".to_string());
    }

    let fields = extract_interface_fields(schema, ctx);
    let parts: Vec<String> = fields
        .into_iter()
        .map(|f| {
            let opt = if f.optional { "?" } else { "" };
            format!("{}{opt}: {}", f.key, f.ts_type)
        })
        .collect();
    let props_obj = format!("{{ {} }}", parts.join("; "));

    match addl_record {
        Some(rec) => format!("{props_obj} & {rec}"),
        None => props_obj,
    }
}

fn resolve_ref(ref_str: &str, ctx: &mut ResolveCtx<'_>) -> String {
    if ref_str == "#" {
        if ctx.boundary_depth == 0 {
            return "unknown".to_string();
        }
        return ctx.root_type_name.clone().unwrap_or_else(|| "unknown".to_string());
    }

    let Some(def_pointer) = extract_local_def_pointer(ref_str) else {
        return "unknown".to_string();
    };

    if let Some(existing) = ctx.in_progress.get(def_pointer) {
        // TS2456 rejects alias cycles closed through unions, intersections, or bare references.
        return if ctx.boundary_depth > existing.boundary_depth {
            existing.name.clone()
        } else {
            "unknown".to_string()
        };
    }

    let Some(def_schema) = ctx.defs.get(def_pointer).cloned() else {
        return "unknown".to_string();
    };

    let mut visiting = vec![def_pointer.to_string()];
    let canonical = resolved_canonical_fingerprint(
        &def_schema,
        ctx.defs,
        ctx.root_type_name.as_deref(),
        &mut visiting,
    );
    if let Some(existing_name) = ctx.scope.canonical_to_name.get(&canonical)
        && !ctx.in_progress.values().any(|entry| entry.name == *existing_name)
    {
        return existing_name.clone();
    }

    let preferred_name = local_def_display_name(def_pointer);
    let allocated = ctx.scope.allocate_name(&preferred_name, ctx.tool_prefix);
    ctx.scope.canonical_to_name.insert(canonical, allocated.clone());
    ctx.in_progress.insert(
        def_pointer.to_string(),
        InProgressRef { name: allocated.clone(), boundary_depth: ctx.boundary_depth },
    );

    let doc = extract_schema_doc(&def_schema);
    let body = build_type_decl_body(&def_schema, ctx);
    ctx.in_progress.remove(def_pointer);

    ctx.scope.types.push(HoistedType { name: allocated.clone(), doc, body });
    allocated
}

fn render_hoisted_type(ty: &HoistedType, indent: usize, out: &mut String) {
    if let Some(doc) = &ty.doc {
        write_jsdoc(doc, indent, out);
    }
    match &ty.body {
        TypeDeclBody::Interface(fields) => {
            write_indent(indent, out);
            let _ = writeln!(out, "export interface {} {{", ty.name);
            for field in fields {
                if let Some(fdoc) = &field.doc {
                    write_jsdoc(fdoc, indent + 1, out);
                }
                write_indent(indent + 1, out);
                let opt = if field.optional { "?" } else { "" };
                let _ = writeln!(out, "{}{opt}: {};", field.key, field.ts_type);
            }
            write_indent(indent, out);
            out.push_str("}\n");
        }
        TypeDeclBody::Alias(rhs) => {
            write_indent(indent, out);
            let _ = writeln!(out, "export type {} = {rhs};", ty.name);
        }
    }
}

fn build_tool_jsdoc(tool: &Tool, full_path: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    if let Some(desc) = &tool.description {
        let trimmed = desc.trim();
        if !trimmed.is_empty() {
            lines.push(trimmed.to_string());
        }
    }

    if tool.name.as_ref() != full_path {
        lines.push(format!("@mcpTool {}", tool.name));
    }

    if let Some(ann) = &tool.annotations {
        let badges = format_annotation_pairs(ann);
        if !badges.is_empty() {
            lines.push(format!("@annotations {}", badges.join(", ")));
        }
    }

    lines.join("\n")
}

/// Formats annotation hints as `key=value` JSDoc pairs.
///
/// Includes `readOnly`, `destructive`, `idempotent`, and `openWorld` when each is present, keeping
/// explicit `false` values. Other fields, including `title`, are omitted.
#[must_use]
pub fn format_annotation_pairs(ann: &ToolAnnotations) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(v) = ann.read_only_hint {
        out.push(format!("readOnly={v}"));
    }
    if let Some(v) = ann.destructive_hint {
        out.push(format!("destructive={v}"));
    }
    if let Some(v) = ann.idempotent_hint {
        out.push(format!("idempotent={v}"));
    }
    if let Some(v) = ann.open_world_hint {
        out.push(format!("openWorld={v}"));
    }
    out
}

/// Formats concise human/agent annotation badges.
///
/// `read-only`, `destructive`, and `idempotent` are emitted only for explicit `true` hints.
/// `open-world` and `closed-world` are emitted for explicit `true` and `false` respectively.
///
/// ```rust
/// use rmcp::model::ToolAnnotations;
/// use rmcp_router::codemode::schema::format_annotation_badges;
///
/// let mut annotations = ToolAnnotations::new();
/// annotations.read_only_hint = Some(true);
/// annotations.idempotent_hint = Some(true);
/// assert_eq!(format_annotation_badges(&annotations), ["read-only", "idempotent"]);
/// ```
#[must_use]
pub fn format_annotation_badges(ann: &ToolAnnotations) -> Vec<String> {
    let mut out = Vec::new();
    if ann.read_only_hint == Some(true) {
        out.push("read-only".to_string());
    }
    if ann.destructive_hint == Some(true) {
        out.push("destructive".to_string());
    }
    if ann.idempotent_hint == Some(true) {
        out.push("idempotent".to_string());
    }
    if let Some(v) = ann.open_world_hint {
        out.push(if v { "open-world".to_string() } else { "closed-world".to_string() });
    }
    out
}

fn extract_schema_doc(schema: &Value) -> Option<String> {
    let obj = schema.as_object()?;
    let mut lines = Vec::new();
    if let Some(desc) = obj.get("description").and_then(Value::as_str) {
        let trimmed = desc.trim();
        if !trimmed.is_empty() {
            lines.push(trimmed.to_string());
        }
    }
    if let Some(default) = obj.get("default") {
        lines.push(format!("@default {default}"));
    }
    if obj.get("deprecated").and_then(Value::as_bool) == Some(true) {
        lines.push("@deprecated".to_string());
    }
    if lines.is_empty() { None } else { Some(lines.join("\n")) }
}

fn write_jsdoc(doc: &str, indent: usize, out: &mut String) {
    let escaped = doc.replace("*/", "*\\/");
    let lines: Vec<&str> = escaped.lines().collect();
    if lines.len() == 1 {
        write_indent(indent, out);
        let _ = writeln!(out, "/** {} */", lines[0]);
    } else {
        write_indent(indent, out);
        out.push_str("/**\n");
        for line in lines {
            write_indent(indent, out);
            if line.is_empty() {
                out.push_str(" *\n");
            } else {
                let _ = writeln!(out, " * {line}");
            }
        }
        write_indent(indent, out);
        out.push_str(" */\n");
    }
}

fn write_indent(level: usize, out: &mut String) {
    for _ in 0..level {
        out.push_str("  ");
    }
}

fn collect_defs(schema: &JsonObject) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for section in ["$defs", "definitions"] {
        if let Some(Value::Object(map)) = schema.get(section) {
            for (k, v) in map {
                out.insert(format!("#/{section}/{}", escape_json_pointer_token(k)), v.clone());
            }
        }
    }
    out
}

fn escape_json_pointer_token(token: &str) -> String {
    token.replace('~', "~0").replace('/', "~1")
}

fn unescape_json_pointer_token(token: &str) -> String {
    token.replace("~1", "/").replace("~0", "~")
}

fn extract_local_def_pointer(ref_str: &str) -> Option<&str> {
    let raw =
        ref_str.strip_prefix("#/$defs/").or_else(|| ref_str.strip_prefix("#/definitions/"))?;
    if raw.is_empty() || raw.contains('/') {
        return None;
    }
    Some(ref_str)
}

fn local_def_display_name(pointer: &str) -> String {
    let raw = pointer
        .strip_prefix("#/$defs/")
        .or_else(|| pointer.strip_prefix("#/definitions/"))
        .unwrap_or(pointer);
    unescape_json_pointer_token(raw)
}

fn collect_dangling_refs_inner(val: &Value, defs: &BTreeMap<String, Value>, out: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            if let Some(Value::String(r)) = map.get("$ref")
                && r != "#"
            {
                match extract_local_def_pointer(r) {
                    Some(pointer) if defs.contains_key(pointer) => {}
                    _ => out.push(r.clone()),
                }
            }
            for v in map.values() {
                collect_dangling_refs_inner(v, defs, out);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                collect_dangling_refs_inner(v, defs, out);
            }
        }
        _ => {}
    }
}

fn is_empty_object_schema(schema: &JsonObject) -> bool {
    if let Some(ty) = schema.get("type") {
        match ty {
            Value::String(s) if s == "object" => {}
            Value::Array(arr)
                if !arr.is_empty() && arr.iter().all(|v| v.as_str() == Some("object")) => {}
            _ => return false,
        }
    }

    let has_props =
        schema.get("properties").and_then(Value::as_object).is_some_and(|p| !p.is_empty());
    if has_props || schema.get("required").and_then(Value::as_array).is_some_and(|r| !r.is_empty())
    {
        return false;
    }
    const CONSTRAINED_KEYWORDS: &[&str] = &[
        "oneOf",
        "anyOf",
        "allOf",
        "$ref",
        "items",
        "prefixItems",
        "contains",
        "patternProperties",
        "propertyNames",
        "dependentRequired",
        "dependentSchemas",
        "enum",
        "const",
        "not",
        "if",
        "then",
        "else",
    ];
    if CONSTRAINED_KEYWORDS.iter().any(|kw| schema.contains_key(*kw)) {
        return false;
    }
    !matches!(schema.get("additionalProperties"), Some(Value::Bool(true) | Value::Object(_)))
}

fn is_object_with_properties(schema: &Value) -> bool {
    schema.get("properties").and_then(Value::as_object).is_some_and(|p| !p.is_empty())
}

fn json_literal_to_ts(val: &Value) -> String {
    match val {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")),
        other => other.to_string(),
    }
}

/// Produces a bounded structural fingerprint with local `$ref` targets expanded. Shared acyclic
/// definitions are hashed once. Excessive cyclic traversal falls back to the raw definition graph
/// so compact schemas cannot force exponential work or merge with a different graph.
fn resolved_canonical_fingerprint(
    val: &Value,
    defs: &BTreeMap<String, Value>,
    root_type_name: Option<&str>,
    visiting: &mut Vec<String>,
) -> u64 {
    const MAX_FINGERPRINT_VISITS: usize = 1024;

    let mut memo = HashMap::new();
    let mut remaining = MAX_FINGERPRINT_VISITS;
    let context = fingerprint_context(defs, root_type_name);
    fingerprint_value(val, defs, root_type_name, visiting, &mut memo, &mut remaining, context).hash
}

#[derive(Clone, Copy)]
struct StructuralFingerprint {
    hash: u64,
    acyclic: bool,
}

fn write_fingerprint_str(hasher: &mut std::collections::hash_map::DefaultHasher, value: &str) {
    hasher.write_usize(value.len());
    hasher.write(value.as_bytes());
}

fn fingerprint_literal(val: &Value) -> u64 {
    use std::collections::hash_map::DefaultHasher;

    let mut hasher = DefaultHasher::new();
    match val {
        Value::Object(map) => {
            write_fingerprint_str(&mut hasher, "literal-object");
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for key in keys {
                write_fingerprint_str(&mut hasher, key);
                hasher.write_u64(fingerprint_literal(&map[key]));
            }
        }
        Value::Array(items) => {
            write_fingerprint_str(&mut hasher, "literal-array");
            hasher.write_usize(items.len());
            for item in items {
                hasher.write_u64(fingerprint_literal(item));
            }
        }
        other => {
            write_fingerprint_str(&mut hasher, "literal-value");
            write_fingerprint_str(&mut hasher, &other.to_string());
        }
    }
    hasher.finish()
}

fn fingerprint_context(defs: &BTreeMap<String, Value>, root_type_name: Option<&str>) -> u64 {
    use std::collections::hash_map::DefaultHasher;

    let mut hasher = DefaultHasher::new();
    write_fingerprint_str(&mut hasher, "fingerprint-context");
    write_fingerprint_str(&mut hasher, root_type_name.unwrap_or(""));
    for (key, value) in defs {
        write_fingerprint_str(&mut hasher, key);
        hasher.write_u64(fingerprint_literal(value));
    }
    hasher.finish()
}

fn literal_schema_child(key: &str, value: &Value) -> Option<StructuralFingerprint> {
    matches!(key, "const" | "enum" | "default")
        .then(|| StructuralFingerprint { hash: fingerprint_literal(value), acyclic: true })
}

fn fingerprint_value(
    val: &Value,
    defs: &BTreeMap<String, Value>,
    root_type_name: Option<&str>,
    visiting: &mut Vec<String>,
    memo: &mut HashMap<String, StructuralFingerprint>,
    remaining: &mut usize,
    context: u64,
) -> StructuralFingerprint {
    use std::collections::hash_map::DefaultHasher;

    if *remaining == 0 {
        let mut hasher = DefaultHasher::new();
        write_fingerprint_str(&mut hasher, "bounded-fallback");
        hasher.write_u64(context);
        hasher.write_u64(fingerprint_literal(val));
        return StructuralFingerprint { hash: hasher.finish(), acyclic: true };
    }
    *remaining -= 1;

    if let Value::Object(map) = val
        && let Some(Value::String(ref_str)) = map.get("$ref")
    {
        let referenced = if ref_str == "#" {
            let mut hasher = DefaultHasher::new();
            write_fingerprint_str(&mut hasher, "root");
            write_fingerprint_str(&mut hasher, root_type_name.unwrap_or(""));
            Some(StructuralFingerprint { hash: hasher.finish(), acyclic: true })
        } else if let Some(def_pointer) = extract_local_def_pointer(ref_str) {
            if let Some(position) = visiting.iter().rposition(|key| key == def_pointer) {
                let mut hasher = DefaultHasher::new();
                write_fingerprint_str(&mut hasher, "cycle");
                hasher.write_usize(visiting.len() - position);
                Some(StructuralFingerprint { hash: hasher.finish(), acyclic: false })
            } else if let Some(target) = defs.get(def_pointer) {
                let fingerprint = if let Some(cached) = memo.get(def_pointer) {
                    *cached
                } else {
                    visiting.push(def_pointer.to_string());
                    let fingerprint = fingerprint_value(
                        target,
                        defs,
                        root_type_name,
                        visiting,
                        memo,
                        remaining,
                        context,
                    );
                    visiting.pop();
                    // Cycle depth depends on the active traversal, so only acyclic graphs are reusable.
                    if fingerprint.acyclic {
                        memo.insert(def_pointer.to_string(), fingerprint);
                    }
                    fingerprint
                };
                Some(fingerprint)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(referenced) = referenced {
            if map.len() == 1 {
                return referenced;
            }
            let mut hasher = DefaultHasher::new();
            write_fingerprint_str(&mut hasher, "reference-siblings");
            hasher.write_u64(referenced.hash);
            let mut acyclic = referenced.acyclic;
            let mut keys: Vec<&String> = map.keys().filter(|key| *key != "$ref").collect();
            keys.sort();
            for key in keys {
                write_fingerprint_str(&mut hasher, key);
                let child = literal_schema_child(key, &map[key]).unwrap_or_else(|| {
                    fingerprint_value(
                        &map[key],
                        defs,
                        root_type_name,
                        visiting,
                        memo,
                        remaining,
                        context,
                    )
                });
                hasher.write_u64(child.hash);
                acyclic &= child.acyclic;
            }
            return StructuralFingerprint { hash: hasher.finish(), acyclic };
        }
    }

    let mut hasher = DefaultHasher::new();
    let mut acyclic = true;
    match val {
        Value::Object(map) => {
            write_fingerprint_str(&mut hasher, "object");
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for key in keys {
                write_fingerprint_str(&mut hasher, key);
                let child = literal_schema_child(key, &map[key]).unwrap_or_else(|| {
                    fingerprint_value(
                        &map[key],
                        defs,
                        root_type_name,
                        visiting,
                        memo,
                        remaining,
                        context,
                    )
                });
                hasher.write_u64(child.hash);
                acyclic &= child.acyclic;
            }
        }
        Value::Array(items) => {
            write_fingerprint_str(&mut hasher, "array");
            hasher.write_usize(items.len());
            for item in items {
                let child = fingerprint_value(
                    item,
                    defs,
                    root_type_name,
                    visiting,
                    memo,
                    remaining,
                    context,
                );
                hasher.write_u64(child.hash);
                acyclic &= child.acyclic;
            }
        }
        other => {
            write_fingerprint_str(&mut hasher, "value");
            write_fingerprint_str(&mut hasher, &other.to_string());
        }
    }
    StructuralFingerprint { hash: hasher.finish(), acyclic }
}

#[cfg(test)]
mod fuzz_tests {
    use std::sync::Arc;

    use super::*;
    use rmcp::model::Tool;
    use serde_json::{Map, Value, json};

    fn random_schema(seed: &mut u64, depth: usize) -> Value {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };

        if depth == 0 {
            return match next() % 6 {
                0 => json!({ "type": "string" }),
                1 => json!({ "type": "integer" }),
                2 => json!({ "type": ["string", "null"] }),
                3 => json!({ "enum": ["a", 1, true, null] }),
                4 => json!({ "$ref": "#/$defs/Node" }),
                _ => json!({ "$ref": "#/$defs/Weird~1Key~0Name" }),
            };
        }

        match next() % 6 {
            0 => {
                let mut props = Map::new();
                let keys = ["normal", "kebab-key", "class", "123num", "quote\"key", "中文键"];
                for k in keys.iter().take(1 + (next() as usize % keys.len())) {
                    props.insert((*k).to_string(), random_schema(seed, depth - 1));
                }
                json!({
                    "type": "object",
                    "properties": props,
                    "required": ["normal", "kebab-key"]
                })
            }
            1 => json!({ "type": "array", "items": random_schema(seed, depth - 1) }),
            2 => json!({ "anyOf": [random_schema(seed, depth - 1), { "type": "null" }] }),
            3 => {
                json!({ "oneOf": [random_schema(seed, depth - 1), random_schema(seed, depth - 1)] })
            }
            4 => {
                json!({ "allOf": [random_schema(seed, depth - 1), random_schema(seed, depth - 1)] })
            }
            _ => {
                json!({ "type": "object", "additionalProperties": random_schema(seed, depth - 1) })
            }
        }
    }

    #[test]
    fn fuzz_generate_dts_handles_cyclic_and_weird_schemas_without_panicking() {
        let mut seed: u64 = 0xDEAD_BEEF_9001_CAFE;
        let opts = TsGenOptions::default();

        for i in 0..200 {
            let mut schema = random_schema(&mut seed, 3);
            if let Value::Object(ref mut obj) = schema {
                obj.insert(
                    "$defs".to_string(),
                    json!({
                        "Node": {
                            "type": "object",
                            "properties": {
                                "next": { "$ref": "#/$defs/Node" },
                                "value": random_schema(&mut seed, 1)
                            }
                        },
                        "Weird/Key~Name": {
                            "type": "object",
                            "properties": {
                                "selfRef": { "$ref": "#/$defs/Weird~1Key~0Name" }
                            }
                        }
                    }),
                );
            }
            let input_schema = match schema {
                Value::Object(map) => Arc::new(map),
                _ => Arc::new(Map::new()),
            };
            let tool = Tool::new(format!("fuzz.group.op_{i}"), "Fuzz op", input_schema);
            let dts = generate_dts(&[&tool], &opts);
            assert!(dts.contains(&format!("op_{i}")), "missing tool declaration for case {i}");
        }
    }
}
