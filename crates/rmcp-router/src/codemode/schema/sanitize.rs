//! JavaScript/TypeScript identifier sanitization and validation helpers.

/// JavaScript/TypeScript reserved words, strict-mode keywords, and prototype-pollution
/// hazard names that must not be used unescaped as `namespace` or `function` identifiers.
///
/// NOTE: Kept strictly sorted in ASCII lexicographical order for `binary_search`.
const RESERVED_WORDS: &[&str] = &[
    "__proto__",
    "abstract",
    "any",
    "arguments",
    "as",
    "asserts",
    "async",
    "await",
    "bigint",
    "boolean",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "constructor",
    "continue",
    "debugger",
    "declare",
    "default",
    "delete",
    "do",
    "else",
    "enum",
    "eval",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "from",
    "function",
    "get",
    "global",
    "if",
    "implements",
    "import",
    "in",
    "infer",
    "instanceof",
    "interface",
    "is",
    "keyof",
    "let",
    "module",
    "namespace",
    "never",
    "new",
    "null",
    "number",
    "object",
    "of",
    "override",
    "package",
    "private",
    "protected",
    "prototype",
    "public",
    "readonly",
    "require",
    "return",
    "satisfies",
    "set",
    "static",
    "string",
    "super",
    "switch",
    "symbol",
    "this",
    "throw",
    "true",
    "try",
    "type",
    "typeof",
    "undefined",
    "unique",
    "unknown",
    "var",
    "void",
    "while",
    "with",
    "yield",
];

/// Returns whether `ident` is an ASCII, non-reserved JavaScript/TypeScript identifier.
///
/// The first character must be an ASCII letter, `_`, or `$`; remaining characters may also be
/// ASCII digits. Valid Unicode identifiers outside ASCII are intentionally rejected so generated
/// paths have one consistent sanitization rule.
#[must_use]
pub fn is_valid_js_identifier(ident: &str) -> bool {
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_' || first == '$') {
        return false;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$') {
        return false;
    }
    !is_reserved_word(ident)
}

/// Built-in global object names that must not be shadowed by a Code Mode root namespace.
///
/// NOTE: Kept strictly sorted in ASCII lexicographical order for `binary_search`.
const SHADOWED_GLOBALS: &[&str] = &[
    "Array",
    "ArrayBuffer",
    "BigInt",
    "BigInt64Array",
    "BigUint64Array",
    "Boolean",
    "DataView",
    "Date",
    "Error",
    "Float16Array",
    "Float32Array",
    "Float64Array",
    "Function",
    "Infinity",
    "Int16Array",
    "Int32Array",
    "Int8Array",
    "JSON",
    "Map",
    "Math",
    "NaN",
    "Number",
    "Object",
    "Promise",
    "Proxy",
    "Reflect",
    "RegExp",
    "Set",
    "String",
    "Symbol",
    "Uint16Array",
    "Uint32Array",
    "Uint8Array",
    "Uint8ClampedArray",
    "WeakMap",
    "WeakSet",
    "console",
    "globalThis",
];

/// Returns `true` if `word` is a JS/TS reserved keyword or prototype hazard key.
#[must_use]
pub fn is_reserved_word(word: &str) -> bool {
    RESERVED_WORDS.binary_search(&word).is_ok()
}

/// Returns `true` if `ident` would shadow a core JS runtime global (such as `console` or `Object`).
#[must_use]
pub(crate) fn is_shadowed_global(ident: &str) -> bool {
    SHADOWED_GLOBALS.binary_search(&ident).is_ok()
}

/// Sanitizes an arbitrary namespace or function segment into a deterministic JS/TS identifier.
///
/// - Replaces characters outside `[a-zA-Z0-9_$]` with `_` and prefixes a leading ASCII digit.
/// - Maps an empty segment to `_tool`.
/// - Appends `_` to reserved keywords and prototype hazards (`__proto__`, `constructor`,
///   `prototype`).
///
/// ```rust
/// use rmcp_router::codemode::sanitize_identifier;
///
/// assert_eq!(sanitize_identifier("create-pr"), "create_pr");
/// assert_eq!(sanitize_identifier("123list"), "_123list");
/// assert_eq!(sanitize_identifier("class"), "class_");
/// ```
#[must_use]
pub fn sanitize_identifier(raw: &str) -> String {
    if raw.is_empty() {
        return "_tool".to_string();
    }

    let mut out = String::with_capacity(raw.len() + 2);
    for (idx, ch) in raw.chars().enumerate() {
        if idx == 0 && ch.is_ascii_digit() {
            out.push('_');
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '$' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }

    if out.is_empty() {
        out.push_str("_tool");
    }

    if is_reserved_word(&out) {
        out.push('_');
    }

    out
}

/// Converts a raw name into a safe PascalCase TypeScript type identifier.
///
/// Non-ASCII-alphanumeric characters start a new word. Empty input becomes `Anonymous`; a leading
/// digit is prefixed with `_`, and reserved results receive a trailing `_`.
///
/// ```rust
/// use rmcp_router::codemode::schema::to_pascal_case;
///
/// assert_eq!(to_pascal_case("create-pr_request"), "CreatePrRequest");
/// assert_eq!(to_pascal_case(""), "Anonymous");
/// ```
#[must_use]
pub fn to_pascal_case(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 4);
    let mut capitalize_next = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            if capitalize_next {
                out.push(ch.to_ascii_uppercase());
                capitalize_next = false;
            } else {
                out.push(ch);
            }
        } else {
            capitalize_next = true;
        }
    }
    if out.is_empty() {
        return "Anonymous".to_string();
    }
    if out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    if is_reserved_word(&out) {
        out.push('_');
    }
    out
}

/// Formats an object property key for TypeScript interfaces: emits bare identifier when safe,
/// or a JSON-escaped string literal when it contains hyphens, spaces, or leading digits.
#[must_use]
pub fn format_ts_property_key(key: &str) -> String {
    let mut chars = key.chars();
    let valid_bare = chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$');
    if valid_bare {
        key.to_string()
    } else {
        serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""))
    }
}
