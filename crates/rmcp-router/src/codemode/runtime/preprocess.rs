//! Best-effort Markdown fence removal and TypeScript type-syntax erasure.
//!
//! Agents often answer detailed `.d.ts` discovery with TypeScript rather than plain JavaScript.
//! [`preprocess_code`] lets the QuickJS backend accept common erasable annotations without a
//! compiler dependency. It understands strings, template literals, comments, and regular
//! expressions well enough to avoid rewriting their contents, and preserves line numbers while
//! erasing types.
//!
//! This is **not a TypeScript parser or transpiler**. It handles common type annotations,
//! `as`/`satisfies`, interfaces, type aliases, and non-null assertions, but it does not implement
//! enums, namespaces, parameter properties, JSX, or other syntax that requires code generation.
//! Validate and execute the resulting JavaScript in the target runtime.
//!
//! ```rust
//! use rmcp_router::codemode::preprocess_code;
//!
//! let source = "```ts\nconst answer: number = 42;\nreturn answer;\n```";
//! let processed = preprocess_code(source, true);
//! assert!(!processed.contains("```"));
//! assert!(!processed.contains(": number"));
//! assert_eq!(processed.lines().count(), 2);
//! ```

/// Preprocesses agent-supplied code before JavaScript evaluation.
///
/// Always strips a single outer Markdown fenced code block (` ```ts ... ``` `). When `strip_ts`
/// is `true`, also erases common TypeScript type-only syntax while preserving newlines so line
/// numbers stay accurate. Set it to `false` to perform fence removal only.
///
/// See the [module limitations](self) before relying on this as a TypeScript transform.
#[must_use]
pub fn preprocess_code(input: &str, strip_ts: bool) -> String {
    let unfenced = strip_markdown_fence(input);
    if !strip_ts {
        return unfenced.to_string();
    }
    let Ok(work_budget) = preprocessing_work_budget(unfenced.len()) else {
        return unfenced.to_string();
    };
    let mut work_budget = work_budget;
    strip_typescript_syntax(unfenced, 0, &mut work_budget).unwrap_or_else(|_| unfenced.to_string())
}

#[cfg(feature = "quickjs")]
pub(crate) fn try_preprocess_code(input: &str, strip_ts: bool) -> Result<String, String> {
    let unfenced = strip_markdown_fence(input);
    if !strip_ts {
        return Ok(unfenced.to_string());
    }
    let mut work_budget = preprocessing_work_budget(unfenced.len())?;
    strip_typescript_syntax(unfenced, 0, &mut work_budget)
}

const MAX_TEMPLATE_NESTING: usize = 32;

fn preprocessing_work_budget(source_len: usize) -> Result<usize, String> {
    source_len
        .checked_mul(8)
        .map(|budget| budget.max(4096))
        .ok_or_else(|| "TypeScript preprocessing work budget overflowed".to_string())
}

fn consume_work(budget: &mut usize, amount: usize) -> Result<(), String> {
    *budget = budget
        .checked_sub(amount)
        .ok_or_else(|| "TypeScript preprocessing exceeded its work budget".to_string())?;
    Ok(())
}

/// Strips one outer Markdown code fence (for example, `` ```js\n...\n``` ``) if present.
///
/// The language tag may be empty or contain ASCII alphanumerics, `_`, and `-`. An opening fence
/// without a closing fence is returned unchanged. When a valid fence is removed, surrounding
/// whitespace outside the fence is trimmed; otherwise the original slice is returned exactly.
///
/// ```rust
/// use rmcp_router::codemode::strip_markdown_fence;
///
/// assert_eq!(strip_markdown_fence("```js\nreturn 1;\n```"), "return 1;");
/// assert_eq!(strip_markdown_fence("return 1;"), "return 1;");
/// ```
#[must_use]
pub fn strip_markdown_fence(input: &str) -> &str {
    let trimmed = input.trim();
    if !trimmed.starts_with("```") {
        return input;
    }
    let Some(first_nl) = trimmed.find('\n') else {
        return input;
    };
    let header = trimmed[3..first_nl].trim();
    // Only strip if the fence language tag is empty or looks like a language identifier.
    if !header.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return input;
    }
    let body = &trimmed[first_nl + 1..];
    if let Some(without_tail) = body.strip_suffix("```") {
        without_tail.strip_suffix('\n').unwrap_or(without_tail)
    } else {
        input
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident,
    Number,
    String,
    Template,
    Comment,
    Regex,
    Punct,
    Newline,
    Whitespace,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    start: usize,
    end: usize,
}

impl Token {
    fn text<'a>(&self, src: &'a str) -> &'a str {
        &src[self.start..self.end]
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$' || b >= 0x80
}

fn is_ident_cont(b: u8) -> bool {
    is_ident_start(b) || b.is_ascii_digit()
}

/// Tokenizes JS/TS source preserving byte spans for strings, template literals, comments, and regexes.
fn tokenize(
    src: &str,
    template_depth: usize,
    work_budget: &mut usize,
) -> Result<Vec<Token>, String> {
    consume_work(work_budget, src.len())?;
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    let mut prev_sig: Option<(TokKind, &str)> = None;

    while i < len {
        let b = bytes[i];
        let start = i;

        if b == b'\n' {
            i += 1;
            tokens.push(Token { kind: TokKind::Newline, start, end: i });
            continue;
        }
        if b == b'\r' {
            i += 1;
            if i < len && bytes[i] == b'\n' {
                i += 1;
            }
            tokens.push(Token { kind: TokKind::Newline, start, end: i });
            continue;
        }
        if b == b' ' || b == b'\t' || b == 0x0b || b == 0x0c {
            while i < len && matches!(bytes[i], b' ' | b'\t' | 0x0b | 0x0c) {
                i += 1;
            }
            tokens.push(Token { kind: TokKind::Whitespace, start, end: i });
            continue;
        }

        // Line comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            tokens.push(Token { kind: TokKind::Comment, start, end: i });
            continue;
        }

        // Block comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            tokens.push(Token { kind: TokKind::Comment, start, end: i });
            continue;
        }

        // String literal
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            tokens.push(Token { kind: TokKind::String, start, end: i });
            prev_sig = Some((TokKind::String, &src[start..i]));
            continue;
        }

        // Template literal (properly handles strings, comments, and nested templates inside `${ ... }`)
        if b == b'`' {
            i = scan_template_literal(src, i, template_depth)?;
            tokens.push(Token { kind: TokKind::Template, start, end: i });
            prev_sig = Some((TokKind::Template, &src[start..i]));
            continue;
        }

        // Regex literal heuristic: `/` can start a regex when preceded by nothing, an operator,
        // opening delimiter, or keyword like `return`, `throw`, `case`, `in`, `of`, `typeof`.
        if b == b'/' && can_start_regex(&prev_sig) {
            i += 1;
            let mut in_class = false;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if bytes[i] == b'[' {
                    in_class = true;
                } else if bytes[i] == b']' {
                    in_class = false;
                } else if bytes[i] == b'/' && !in_class {
                    i += 1;
                    while i < len && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                } else if bytes[i] == b'\n' || bytes[i] == b'\r' {
                    break;
                }
                i += 1;
            }
            tokens.push(Token { kind: TokKind::Regex, start, end: i });
            prev_sig = Some((TokKind::Regex, &src[start..i]));
            continue;
        }

        // Identifier / keyword
        if is_ident_start(b) {
            i += 1;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            tokens.push(Token { kind: TokKind::Ident, start, end: i });
            prev_sig = Some((TokKind::Ident, &src[start..i]));
            continue;
        }

        // Number
        if b.is_ascii_digit() {
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            tokens.push(Token { kind: TokKind::Number, start, end: i });
            prev_sig = Some((TokKind::Number, &src[start..i]));
            continue;
        }

        // Multi-char punctuation
        let two = if i + 1 < len && src.is_char_boundary(i + 2) { &src[i..i + 2] } else { "" };
        let three = if i + 2 < len && src.is_char_boundary(i + 3) { &src[i..i + 3] } else { "" };
        if matches!(three, "===" | "!==" | "..." | ">>>" | "<<=" | ">>=" | "??=" | "&&=" | "||=") {
            i += 3;
        } else if matches!(
            two,
            "=>" | "=="
                | "!="
                | "<="
                | ">="
                | "&&"
                | "||"
                | "??"
                | "?."
                | "++"
                | "--"
                | "**"
                | "+="
                | "-="
                | "*="
                | "/="
                | "%="
                | "<<"
                | ">>"
        ) {
            i += 2;
        } else {
            i += 1;
        }
        tokens.push(Token { kind: TokKind::Punct, start, end: i });
        prev_sig = Some((TokKind::Punct, &src[start..i]));
    }

    Ok(tokens)
}

/// Scans a template literal starting at `src[start] == b'`'` and returns the byte offset
/// immediately after the closing backtick (or `src.len()` if unterminated).
fn scan_template_literal(src: &str, start: usize, depth: usize) -> Result<usize, String> {
    if depth > MAX_TEMPLATE_NESTING {
        return Err("template literal nesting exceeds the preprocessing limit".to_string());
    }
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = start + 1;
    while i < len {
        if bytes[i] == b'\\' {
            i = (i + 2).min(len);
            continue;
        }
        if bytes[i] == b'`' {
            return Ok(i + 1);
        }
        if bytes[i] == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
            i = scan_template_interpolation(src, i + 2, depth)?;
            continue;
        }
        i += 1;
    }
    Ok(len)
}

/// Scans a `${ ... }` template interpolation starting right after `${` and returns the byte
/// offset immediately after its matching `}` (or `src.len()` if unterminated).
fn scan_template_interpolation(src: &str, start: usize, depth: usize) -> Result<usize, String> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = start;
    let mut brace_depth = 1usize;
    let mut prev_sig: Option<(TokKind, &str)> = None;
    while i < len && brace_depth > 0 {
        let b = bytes[i];
        // Line comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        // Regular-expression literal
        if b == b'/' && can_start_regex(&prev_sig) {
            let token_start = i;
            i += 1;
            let mut in_class = false;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if bytes[i] == b'[' {
                    in_class = true;
                } else if bytes[i] == b']' {
                    in_class = false;
                } else if bytes[i] == b'/' && !in_class {
                    i += 1;
                    while i < len && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                } else if bytes[i] == b'\n' || bytes[i] == b'\r' {
                    break;
                }
                i += 1;
            }
            prev_sig = Some((TokKind::Regex, &src[token_start..i]));
            continue;
        }
        // Quoted string literal
        if b == b'\'' || b == b'"' {
            let token_start = i;
            let quote = b;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            prev_sig = Some((TokKind::String, &src[token_start..i]));
            continue;
        }
        // Nested template literal
        if b == b'`' {
            let token_start = i;
            i = scan_template_literal(src, i, depth + 1)?;
            prev_sig = Some((TokKind::Template, &src[token_start..i]));
            continue;
        }
        if is_ident_start(b) {
            let token_start = i;
            i += 1;
            while i < len && is_ident_cont(bytes[i]) {
                i += 1;
            }
            prev_sig = Some((TokKind::Ident, &src[token_start..i]));
            continue;
        }
        if b.is_ascii_digit() {
            let token_start = i;
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            prev_sig = Some((TokKind::Number, &src[token_start..i]));
            continue;
        }
        if b == b'{' {
            brace_depth += 1;
        } else if b == b'}' {
            brace_depth -= 1;
        }
        let token_start = i;
        i += 1;
        if i < len && matches!((b, bytes[i]), (b'+', b'+') | (b'-', b'-')) {
            i += 1;
        }
        if !b.is_ascii_whitespace() {
            prev_sig = Some((TokKind::Punct, &src[token_start..i]));
        }
    }
    Ok(i)
}

/// Collects the inner byte spans `(expr_start, expr_end)` of every top-level `${ ... }`
/// interpolation inside a template literal token `bytes[tpl_start..tpl_end]`.
fn template_interpolation_spans(
    src: &str,
    tpl_start: usize,
    tpl_end: usize,
    depth: usize,
    work_budget: &mut usize,
) -> Result<Vec<(usize, usize)>, String> {
    consume_work(work_budget, tpl_end.saturating_sub(tpl_start))?;
    let bytes = src.as_bytes();
    let mut spans = Vec::new();
    let mut i = tpl_start + 1;
    while i < tpl_end {
        if bytes[i] == b'\\' {
            i = (i + 2).min(tpl_end);
            continue;
        }
        if bytes[i] == b'`' {
            break;
        }
        if bytes[i] == b'$' && i + 1 < tpl_end && bytes[i + 1] == b'{' {
            let expr_start = i + 2;
            let expression = &src[..tpl_end];
            let after = scan_template_interpolation(expression, expr_start, depth)?;
            let expr_end =
                if after > expr_start && bytes[after - 1] == b'}' { after - 1 } else { after };
            if expr_end > expr_start {
                spans.push((expr_start, expr_end));
            }
            i = after;
            continue;
        }
        i += 1;
    }
    Ok(spans)
}

fn can_start_regex(prev: &Option<(TokKind, &str)>) -> bool {
    match prev {
        None => true,
        Some((TokKind::Ident, kw)) => matches!(
            *kw,
            "return"
                | "throw"
                | "case"
                | "delete"
                | "void"
                | "typeof"
                | "in"
                | "of"
                | "instanceof"
                | "new"
                | "yield"
                | "await"
                | "else"
                | "do"
        ),
        Some((TokKind::Punct, p)) => !matches!(*p, ")" | "]" | "}" | "++" | "--"),
        Some((TokKind::Number | TokKind::String | TokKind::Template | TokKind::Regex, _)) => false,
        Some(_) => true,
    }
}

fn is_trivia(tok: &Token) -> bool {
    matches!(tok.kind, TokKind::Whitespace | TokKind::Newline | TokKind::Comment)
}

fn next_sig(tokens: &[Token], mut idx: usize) -> Option<usize> {
    while idx < tokens.len() {
        if !is_trivia(&tokens[idx]) {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

fn prev_sig(tokens: &[Token], idx: usize) -> Option<usize> {
    let mut i = idx;
    while i > 0 {
        i -= 1;
        if !is_trivia(&tokens[i]) {
            return Some(i);
        }
    }
    None
}

/// Blanks out `src[start..end]` with spaces while keeping `\n` intact to preserve line numbers.
fn blank_range(out: &mut [u8], start: usize, end: usize) {
    for b in &mut out[start..end] {
        if *b != b'\n' && *b != b'\r' {
            *b = b' ';
        }
    }
}

fn strip_typescript_syntax(
    src: &str,
    template_depth: usize,
    work_budget: &mut usize,
) -> Result<String, String> {
    let tokens = tokenize(src, template_depth, work_budget)?;
    let paren_matches = matching_parens(&tokens, src, work_budget)?;
    let mut out = src.as_bytes().to_vec();
    let n = tokens.len();
    let mut i = 0usize;

    while i < n {
        if is_trivia(&tokens[i]) {
            i += 1;
            continue;
        }

        // Recursively strip TypeScript syntax inside template literal `${ ... }` expressions.
        if tokens[i].kind == TokKind::Template {
            for (expr_start, expr_end) in template_interpolation_spans(
                src,
                tokens[i].start,
                tokens[i].end,
                template_depth,
                work_budget,
            )? {
                if template_depth >= MAX_TEMPLATE_NESTING {
                    return Err(
                        "template literal nesting exceeds the preprocessing limit".to_string()
                    );
                }
                let stripped = strip_typescript_syntax(
                    &src[expr_start..expr_end],
                    template_depth + 1,
                    work_budget,
                )?;
                if stripped.len() == expr_end - expr_start {
                    consume_work(work_budget, stripped.len())?;
                    out[expr_start..expr_end].copy_from_slice(stripped.as_bytes());
                }
            }
            i += 1;
            continue;
        }

        let txt = tokens[i].text(src);

        // 1. `interface Name { ... }` / `export interface Name { ... }`
        if is_statement_start(&tokens, src, i)
            && (txt == "interface"
                || (txt == "export"
                    && next_sig(&tokens, i + 1)
                        .is_some_and(|j| tokens[j].text(src) == "interface")))
        {
            let kw_idx = if txt == "export" { next_sig(&tokens, i + 1).unwrap() } else { i };
            if let Some(name_idx) = next_sig(&tokens, kw_idx + 1)
                && tokens[name_idx].kind == TokKind::Ident
                && let Some(end_idx) = skip_interface_decl(&tokens, src, name_idx + 1, work_budget)?
            {
                blank_range(&mut out, tokens[i].start, tokens[end_idx].end);
                i = end_idx + 1;
                continue;
            }
        }

        // 2. `type Name = ...;` / `export type Name = ...;`
        if is_statement_start(&tokens, src, i)
            && (txt == "type"
                || (txt == "export"
                    && next_sig(&tokens, i + 1).is_some_and(|j| tokens[j].text(src) == "type")))
        {
            let kw_idx = if txt == "export" { next_sig(&tokens, i + 1).unwrap() } else { i };
            if let Some(name_idx) = next_sig(&tokens, kw_idx + 1)
                && tokens[name_idx].kind == TokKind::Ident
                && let Some(after_name) =
                    skip_optional_generics(&tokens, src, name_idx + 1, work_budget)?
                && next_sig(&tokens, after_name).is_some_and(|j| tokens[j].text(src) == "=")
            {
                let eq_idx = next_sig(&tokens, after_name).unwrap();
                let end_idx =
                    scan_type_expr(&tokens, src, eq_idx + 1, TypeStop::Statement, work_budget)?;
                let blank_end = if end_idx < n && tokens[end_idx].text(src) == ";" {
                    tokens[end_idx].end
                } else if end_idx > 0 {
                    tokens[end_idx - 1].end
                } else {
                    tokens[eq_idx].end
                };
                blank_range(&mut out, tokens[i].start, blank_end);
                i = if end_idx < n && tokens[end_idx].text(src) == ";" {
                    end_idx + 1
                } else {
                    end_idx
                };
                continue;
            }
        }

        // 3. `const` / `let` / `var` variable declaration type annotations:
        //    `const x: Type = ...` or `const { a, b }: Type = ...`
        if matches!(txt, "const" | "let" | "var")
            && let Some(binding_start) = next_sig(&tokens, i + 1)
            && let Some(after_binding) =
                skip_binding_pattern(&tokens, src, binding_start, work_budget)?
            && let Some(colon_idx) = next_sig(&tokens, after_binding)
            && tokens[colon_idx].text(src) == ":"
        {
            let end_idx =
                scan_type_expr(&tokens, src, colon_idx + 1, TypeStop::VarDecl, work_budget)?;
            if end_idx > colon_idx {
                let end_byte = tokens[end_idx - 1].end;
                blank_range(&mut out, tokens[colon_idx].start, end_byte);
                i = end_idx;
                continue;
            }
        }

        // 4. `function foo<T>(a: string, b?: number): Promise<void> { ... }`
        if txt == "function"
            && let Some(mut cur) = next_sig(&tokens, i + 1)
        {
            // Optional `*` generator
            if tokens[cur].text(src) == "*"
                && let Some(n_idx) = next_sig(&tokens, cur + 1)
            {
                cur = n_idx;
            }
            // Optional function name
            if tokens[cur].kind == TokKind::Ident
                && let Some(n_idx) = next_sig(&tokens, cur + 1)
            {
                cur = n_idx;
            }
            // Optional generic params `<T>`
            if tokens[cur].text(src) == "<"
                && let Some(after_gen) = skip_balanced_angles(&tokens, src, cur, work_budget)?
            {
                blank_range(&mut out, tokens[cur].start, tokens[after_gen - 1].end);
                if let Some(n_idx) = next_sig(&tokens, after_gen) {
                    cur = n_idx;
                }
            }
            if tokens[cur].text(src) == "("
                && let Some(close_paren) =
                    strip_param_list(&tokens, src, cur, &mut out, work_budget)?
            {
                // Optional return type `: ReturnType` before `{`
                if let Some(colon_idx) = next_sig(&tokens, close_paren + 1)
                    && tokens[colon_idx].text(src) == ":"
                {
                    let end_idx = scan_type_expr(
                        &tokens,
                        src,
                        colon_idx + 1,
                        TypeStop::ReturnType,
                        work_budget,
                    )?;
                    if end_idx > colon_idx {
                        blank_range(&mut out, tokens[colon_idx].start, tokens[end_idx - 1].end);
                    }
                }
            }
            i += 1;
            continue;
        }

        // 5. Arrow function parameter & return types: `(a: string, b?: number): number => ...`
        if txt == "("
            && let Some(Some(close_paren)) = paren_matches.get(i).copied()
            && is_arrow_after_paren(&tokens, src, close_paren, work_budget)?
        {
            strip_param_list(&tokens, src, i, &mut out, work_budget)?;
            if let Some(colon_idx) = next_sig(&tokens, close_paren + 1)
                && tokens[colon_idx].text(src) == ":"
            {
                let end_idx = scan_type_expr(
                    &tokens,
                    src,
                    colon_idx + 1,
                    TypeStop::ArrowReturn,
                    work_budget,
                )?;
                if end_idx > colon_idx {
                    blank_range(&mut out, tokens[colon_idx].start, tokens[end_idx - 1].end);
                }
            }
            i += 1;
            continue;
        }

        // 6. `as Type` and `satisfies Type` expressions
        if matches!(txt, "as" | "satisfies")
            && prev_sig(&tokens, i).is_some_and(|p| can_precede_as_expr(&tokens[p], src))
        {
            // Avoid `import { x as y }` — check if we are inside `{ ... } from`
            if !is_import_or_export_alias(&tokens, src, i) {
                let end_idx = scan_type_expr(&tokens, src, i + 1, TypeStop::AsExpr, work_budget)?;
                if end_idx > i + 1 {
                    blank_range(&mut out, tokens[i].start, tokens[end_idx - 1].end);
                    i = end_idx;
                    continue;
                }
            }
        }

        // 7. Non-null assertion `expr!.prop`, `expr![0]`, `expr!()`, `expr!;`
        if txt == "!"
            && prev_sig(&tokens, i).is_some_and(|p| can_precede_non_null(&tokens[p], src))
            && next_sig(&tokens, i + 1).is_none_or(|nx| can_follow_non_null(&tokens[nx], src))
        {
            blank_range(&mut out, tokens[i].start, tokens[i].end);
            i += 1;
            continue;
        }

        // 8. Generic call type arguments: `fn<Type>(...)` / `new Map<string, number>()`
        if txt == "<"
            && let Some(previous) = prev_sig(&tokens, i)
            && tokens[previous].kind == TokKind::Ident
            && let Some(after_gen) = skip_balanced_angles(&tokens, src, i, work_budget)?
            && let Some(after_angle) = next_sig(&tokens, after_gen)
            && tokens[after_angle].text(src) == "("
        {
            // Ensure no `;` inside `<...>` so we never eat comparison expressions.
            let has_semi = tokens[i..after_gen].iter().any(|t| t.text(src) == ";");
            let spaced_operators = tokens[previous].end < tokens[i].start
                && tokens[after_gen - 1].end < tokens[after_angle].start;
            let spaced_comparison = spaced_operators
                && !has_unambiguous_type_arguments(&tokens[i + 1..after_gen - 1], src);
            if !has_semi && !spaced_comparison {
                blank_range(&mut out, tokens[i].start, tokens[after_gen - 1].end);
                i = after_gen;
                continue;
            }
        }

        i += 1;
    }

    Ok(String::from_utf8(out).unwrap_or_else(|_| src.to_string()))
}

fn has_unambiguous_type_arguments(tokens: &[Token], src: &str) -> bool {
    tokens.iter().any(|token| {
        if token.text(src) == "," {
            return true;
        }
        if token.kind != TokKind::Ident {
            return false;
        }
        let text = token.text(src);
        matches!(
            text,
            "any"
                | "bigint"
                | "boolean"
                | "never"
                | "null"
                | "number"
                | "object"
                | "string"
                | "symbol"
                | "undefined"
                | "unknown"
                | "void"
        ) || text.chars().next().is_some_and(char::is_uppercase)
    })
}

fn is_statement_start(tokens: &[Token], src: &str, idx: usize) -> bool {
    let Some(p) = prev_sig(tokens, idx) else {
        return true;
    };
    if matches!(tokens[p].text(src), ";" | "{" | "}") {
        return true;
    }
    // Also treat a newline between `p` and `idx` as a potential statement boundary
    // when `p` is not an operator continuing an expression.
    let has_nl = tokens[p + 1..idx].iter().any(|t| t.kind == TokKind::Newline);
    has_nl && !matches!(tokens[p].text(src), "(" | "[" | "," | "=" | ":" | "?" | "&&" | "||" | "+")
}

fn skip_interface_decl(
    tokens: &[Token],
    src: &str,
    mut idx: usize,
    work_budget: &mut usize,
) -> Result<Option<usize>, String> {
    // Advance until `{` then match balanced `}`
    while idx < tokens.len() {
        consume_work(work_budget, 1)?;
        if tokens[idx].text(src) == "{" {
            return find_matching_delim(tokens, src, idx, "{", "}", work_budget);
        }
        if tokens[idx].text(src) == ";" {
            return Ok(None);
        }
        idx += 1;
    }
    Ok(None)
}

fn skip_optional_generics(
    tokens: &[Token],
    src: &str,
    idx: usize,
    work_budget: &mut usize,
) -> Result<Option<usize>, String> {
    let Some(s) = next_sig(tokens, idx) else {
        return Ok(None);
    };
    if tokens[s].text(src) == "<" {
        skip_balanced_angles(tokens, src, s, work_budget)
    } else {
        Ok(Some(s))
    }
}

fn skip_balanced_angles(
    tokens: &[Token],
    src: &str,
    open_idx: usize,
    work_budget: &mut usize,
) -> Result<Option<usize>, String> {
    let Some(open) = tokens.get(open_idx) else {
        return Ok(None);
    };
    if open.text(src) != "<" {
        return Ok(None);
    }
    let mut depth = 0i32;
    let mut paren = 0i32;
    let mut brace = 0i32;
    let mut bracket = 0i32;
    let mut i = open_idx;
    while i < tokens.len() {
        consume_work(work_budget, 1)?;
        let t = tokens[i].text(src);
        match t {
            "(" => paren += 1,
            ")" => paren -= 1,
            "{" => brace += 1,
            "}" => brace -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "<" if paren == 0 && brace == 0 && bracket == 0 => depth += 1,
            ">" if paren == 0 && brace == 0 && bracket == 0 => {
                depth -= 1;
                if depth == 0 {
                    return Ok(Some(i + 1));
                }
            }
            ">>" if paren == 0 && brace == 0 && bracket == 0 => {
                depth -= 2;
                if depth <= 0 {
                    return Ok(Some(i + 1));
                }
            }
            "&&" | "||" | ";" if paren == 0 && brace == 0 && bracket == 0 => return Ok(None),
            _ => {}
        }
        if paren < 0 || brace < 0 || bracket < 0 {
            return Ok(None);
        }
        i += 1;
    }
    Ok(None)
}

fn matching_parens(
    tokens: &[Token],
    src: &str,
    work_budget: &mut usize,
) -> Result<Vec<Option<usize>>, String> {
    let mut matches = vec![None; tokens.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        consume_work(work_budget, 1)?;
        if is_trivia(token) {
            continue;
        }
        match token.text(src) {
            "(" => stack.push(i),
            ")" => {
                if let Some(open) = stack.pop() {
                    matches[open] = Some(i);
                    matches[i] = Some(open);
                }
            }
            _ => {}
        }
    }
    Ok(matches)
}

fn find_matching_delim(
    tokens: &[Token],
    src: &str,
    open_idx: usize,
    open: &str,
    close: &str,
    work_budget: &mut usize,
) -> Result<Option<usize>, String> {
    let mut depth = 0i32;
    let mut i = open_idx;
    while i < tokens.len() {
        consume_work(work_budget, 1)?;
        let t = tokens[i].text(src);
        if t == open {
            depth += 1;
        } else if t == close {
            depth -= 1;
            if depth == 0 {
                return Ok(Some(i));
            }
        }
        i += 1;
    }
    Ok(None)
}

fn skip_binding_pattern(
    tokens: &[Token],
    src: &str,
    start: usize,
    work_budget: &mut usize,
) -> Result<Option<usize>, String> {
    match tokens[start].text(src) {
        "{" => {
            Ok(find_matching_delim(tokens, src, start, "{", "}", work_budget)?.map(|end| end + 1))
        }
        "[" => {
            Ok(find_matching_delim(tokens, src, start, "[", "]", work_budget)?.map(|end| end + 1))
        }
        _ if tokens[start].kind == TokKind::Ident => Ok(Some(start + 1)),
        _ => Ok(None),
    }
}

fn is_arrow_after_paren(
    tokens: &[Token],
    src: &str,
    close_paren: usize,
    work_budget: &mut usize,
) -> Result<bool, String> {
    let Some(nx) = next_sig(tokens, close_paren + 1) else {
        return Ok(false);
    };
    if tokens[nx].text(src) == "=>" {
        return Ok(true);
    }
    if tokens[nx].text(src) == ":" {
        let after_ret = scan_type_expr(tokens, src, nx + 1, TypeStop::ArrowReturn, work_budget)?;
        return Ok(next_sig(tokens, after_ret).is_some_and(|j| tokens[j].text(src) == "=>"));
    }
    Ok(false)
}

/// Strips `: Type` and optional `?` on parameters inside `( ... )`. Returns index of matching `)`.
fn strip_param_list(
    tokens: &[Token],
    src: &str,
    open_paren: usize,
    out: &mut [u8],
    work_budget: &mut usize,
) -> Result<Option<usize>, String> {
    let Some(close_paren) = find_matching_delim(tokens, src, open_paren, "(", ")", work_budget)?
    else {
        return Ok(None);
    };
    let mut i = open_paren + 1;
    let mut depth = 0i32;

    while i < close_paren {
        consume_work(work_budget, 1)?;
        if is_trivia(&tokens[i]) {
            i += 1;
            continue;
        }
        let t = tokens[i].text(src);
        if matches!(t, "(" | "[" | "{") {
            // Handle destructuring parameter `{ a, b }: Type`
            if depth == 0 && matches!(t, "{" | "[") {
                let close = if t == "{" { "}" } else { "]" };
                if let Some(end_pat) = find_matching_delim(tokens, src, i, t, close, work_budget)? {
                    if let Some(nx) = next_sig(tokens, end_pat + 1)
                        && nx < close_paren
                    {
                        if tokens[nx].text(src) == "?" {
                            blank_range(out, tokens[nx].start, tokens[nx].end);
                            if let Some(c) = next_sig(tokens, nx + 1)
                                && c < close_paren
                                && tokens[c].text(src) == ":"
                            {
                                let end_ty = scan_type_expr(
                                    tokens,
                                    src,
                                    c + 1,
                                    TypeStop::Param,
                                    work_budget,
                                )?;
                                if end_ty > c {
                                    blank_range(out, tokens[c].start, tokens[end_ty - 1].end);
                                    i = end_ty;
                                    continue;
                                }
                            }
                        } else if tokens[nx].text(src) == ":" {
                            let end_ty =
                                scan_type_expr(tokens, src, nx + 1, TypeStop::Param, work_budget)?;
                            if end_ty > nx {
                                blank_range(out, tokens[nx].start, tokens[end_ty - 1].end);
                                i = end_ty;
                                continue;
                            }
                        }
                    }
                    i = end_pat + 1;
                    continue;
                }
            }
            depth += 1;
            i += 1;
            continue;
        }
        if matches!(t, ")" | "]" | "}") {
            depth -= 1;
            i += 1;
            continue;
        }

        if depth == 0
            && tokens[i].kind == TokKind::Ident
            && let Some(nx) = next_sig(tokens, i + 1)
            && nx < close_paren
        {
            if tokens[nx].text(src) == "?"
                && next_sig(tokens, nx + 1).is_some_and(|c| {
                    c <= close_paren && matches!(tokens[c].text(src), ":" | "," | ")" | "=")
                })
            {
                blank_range(out, tokens[nx].start, tokens[nx].end);
                if let Some(c) = next_sig(tokens, nx + 1)
                    && c < close_paren
                    && tokens[c].text(src) == ":"
                {
                    let end_ty = scan_type_expr(tokens, src, c + 1, TypeStop::Param, work_budget)?;
                    if end_ty > c {
                        blank_range(out, tokens[c].start, tokens[end_ty - 1].end);
                        i = end_ty;
                        continue;
                    }
                }
            } else if tokens[nx].text(src) == ":" {
                let end_ty = scan_type_expr(tokens, src, nx + 1, TypeStop::Param, work_budget)?;
                if end_ty > nx {
                    blank_range(out, tokens[nx].start, tokens[end_ty - 1].end);
                    i = end_ty;
                    continue;
                }
            }
        }

        i += 1;
    }

    Ok(Some(close_paren))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TypeStop {
    VarDecl,
    Param,
    ReturnType,
    ArrowReturn,
    AsExpr,
    Statement,
}

/// Scans forward from the start of a TypeScript type expression and returns the index of the
/// first token that terminates the type expression.
fn scan_type_expr(
    tokens: &[Token],
    src: &str,
    start: usize,
    stop: TypeStop,
    work_budget: &mut usize,
) -> Result<usize, String> {
    let n = tokens.len();
    let mut i = start;
    let mut paren = 0i32;
    let mut brace = 0i32;
    let mut bracket = 0i32;
    let mut angle = 0i32;
    let mut saw_any = false;

    while i < n {
        consume_work(work_budget, 1)?;
        let tok = &tokens[i];
        if tok.kind == TokKind::Whitespace || tok.kind == TokKind::Comment {
            i += 1;
            continue;
        }
        if tok.kind == TokKind::Newline {
            if paren == 0 && brace == 0 && bracket == 0 && angle == 0 && saw_any {
                // Check if next significant token continues the type (`|`, `&`)
                let continues = next_sig(tokens, i + 1)
                    .is_some_and(|nx| matches!(tokens[nx].text(src), "|" | "&"));
                if !continues
                    && matches!(stop, TypeStop::AsExpr | TypeStop::Statement | TypeStop::VarDecl)
                {
                    return Ok(i);
                }
            }
            i += 1;
            continue;
        }

        let t = tok.text(src);
        let at_top = paren == 0 && brace == 0 && bracket == 0 && angle == 0;

        if at_top {
            let should_stop = match stop {
                TypeStop::VarDecl => matches!(t, "=" | ";" | "," | ")" | "}" | "in" | "of"),
                TypeStop::Param => matches!(t, "=" | "," | ")"),
                TypeStop::ReturnType => matches!(t, "{" | ";"),
                TypeStop::ArrowReturn => matches!(t, "=>" | "{" | ";"),
                TypeStop::Statement => t == ";",
                TypeStop::AsExpr => matches!(
                    t,
                    ";" | ","
                        | ")"
                        | "]"
                        | "}"
                        | "?"
                        | ":"
                        | "."
                        | "?."
                        | "+"
                        | "-"
                        | "*"
                        | "/"
                        | "%"
                        | "=="
                        | "==="
                        | "!="
                        | "!=="
                        | "<="
                        | ">="
                        | "&&"
                        | "||"
                        | "??"
                        | "="
                        | "+="
                        | "-="
                        | "=>"
                ),
            };
            if should_stop {
                return Ok(i);
            }
            // In `as Type`, a second consecutive identifier (like `as any as Foo` stops at `as`,
            // or `const x = y as Foo\nreturn x`) terminates if not a type combinator.
            if stop == TypeStop::AsExpr && saw_any && matches!(t, "as" | "satisfies") {
                return Ok(i);
            }
        }

        match t {
            "(" => paren += 1,
            ")" => {
                if paren == 0 {
                    return Ok(i);
                }
                paren -= 1;
            }
            "{" => brace += 1,
            "}" => {
                if brace == 0 {
                    return Ok(i);
                }
                brace -= 1;
            }
            "[" => bracket += 1,
            "]" => {
                if bracket == 0 {
                    return Ok(i);
                }
                bracket -= 1;
            }
            "<" => angle += 1,
            ">" => {
                if angle > 0 {
                    angle -= 1;
                } else {
                    return Ok(i);
                }
            }
            ">>" => {
                if angle >= 2 {
                    angle -= 2;
                } else if angle == 1 {
                    angle = 0;
                } else {
                    return Ok(i);
                }
            }
            _ => {}
        }

        saw_any = true;
        i += 1;
    }

    Ok(i)
}

fn is_non_expression_keyword(text: &str) -> bool {
    matches!(
        text,
        "await"
            | "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "export"
            | "extends"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "import"
            | "in"
            | "instanceof"
            | "let"
            | "new"
            | "of"
            | "return"
            | "switch"
            | "throw"
            | "try"
            | "typeof"
            | "var"
            | "void"
            | "while"
            | "with"
            | "yield"
    )
}

fn can_precede_as_expr(tok: &Token, src: &str) -> bool {
    match tok.kind {
        TokKind::Ident => !is_non_expression_keyword(tok.text(src)),
        TokKind::Number | TokKind::String | TokKind::Template => true,
        TokKind::Punct => matches!(tok.text(src), ")" | "]" | "}" | "!"),
        _ => false,
    }
}

fn can_precede_non_null(tok: &Token, src: &str) -> bool {
    match tok.kind {
        TokKind::Ident => !matches!(
            tok.text(src),
            "return"
                | "throw"
                | "case"
                | "if"
                | "while"
                | "typeof"
                | "void"
                | "delete"
                | "await"
                | "in"
                | "of"
        ),
        TokKind::Punct => matches!(tok.text(src), ")" | "]"),
        _ => false,
    }
}

fn can_follow_non_null(tok: &Token, src: &str) -> bool {
    matches!(tok.text(src), "." | "[" | "(" | ";" | "," | ")" | "]" | "}" | "?")
}

fn is_import_or_export_alias(tokens: &[Token], src: &str, as_idx: usize) -> bool {
    // Walk backward up to 8 significant tokens looking for `import` or `export` before `{`
    let mut cur = as_idx;
    for _ in 0..16 {
        let Some(p) = prev_sig(tokens, cur) else {
            return false;
        };
        let t = tokens[p].text(src);
        if matches!(t, "import" | "export") {
            return true;
        }
        if matches!(t, ";" | "=" | "(") {
            return false;
        }
        cur = p;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_markdown_fences() {
        let fenced = "```ts\nconst x = 1;\nreturn { x };\n```";
        assert_eq!(strip_markdown_fence(fenced), "const x = 1;\nreturn { x };");

        let plain = "const x = 1;\nreturn { x };";
        assert_eq!(strip_markdown_fence(plain), plain);
    }

    #[test]
    fn strips_common_typescript_preserving_line_numbers() {
        let ts = r#"interface LocalPr {
  id: number;
  title: string;
}
type PrList = LocalPr[];
const input: tools.github.ListInput = { owner: "acme", url: "https://example.com:8080" };
const res = (await tools.github.list(input)) as PrList;
const checked = res satisfies PrList;
const first = checked[0]!.title;
function fmt(a: string, b?: number): string {
  return `${a}:${b ?? 0}`;
}
const mapper = (x: LocalPr): number => x.id;
return { first: fmt(first), ids: res.map(mapper) };"#;

        let js = preprocess_code(ts, true);
        assert_eq!(ts.lines().count(), js.lines().count(), "line count must be preserved");
        assert!(!js.contains("interface LocalPr"));
        assert!(!js.contains("type PrList"));
        assert!(!js.contains("as PrList"));
        assert!(!js.contains("satisfies PrList"));
        assert!(js.contains("https://example.com:8080"), "string literals must stay intact");
        assert!(js.contains("checked[0] .title") || js.contains("checked[0].title"));
    }

    #[test]
    fn preserves_ternary_and_object_literals() {
        let js_in = "const a = cond ? 1 : 2;\nconst obj = { key: 'val', nested: { n: 3 } };\nreturn { a, obj };";
        let js_out = preprocess_code(js_in, true);
        assert_eq!(js_in, js_out);
    }

    #[test]
    fn preserves_utf8_after_ascii_punctuation() {
        let cases = [
            r#"return await tools.x(["浙江大学"]);"#,
            r#"return { name: "浙江大学", city: "東京" };"#,
            r#"const names = ("浙江大学", "浙江大学");"#,
        ];
        for source in cases {
            assert_eq!(preprocess_code(source, true), source);
        }
    }

    #[test]
    fn handles_regex_non_null_and_comparisons_in_interpolations() {
        let regex =
            "const s = `${/'/.test(String.fromCharCode(39))}`; const n: number = 1; return n;";
        let processed = preprocess_code(regex, true);
        assert!(processed.contains("/'/"), "regex literal was changed: {processed}");
        assert!(!processed.contains(": number"), "type annotation survived: {processed}");

        let non_null = "const x: number = 1; return `${x!}`;";
        let processed = preprocess_code(non_null, true);
        assert!(!processed.contains("x!"), "non-null assertion survived: {processed}");
        assert!(processed.contains("${x }"), "interpolation was not preserved: {processed}");

        let comparison = "const s = `${a < b > (c)}`; const t = `${f<number>(c)}`;";
        let processed = preprocess_code(comparison, true);
        assert!(processed.contains("${a < b > (c)}"), "comparison was rewritten: {processed}");
        assert!(!processed.contains("<number>"), "generic arguments survived: {processed}");

        let spaced = "const map = new Map <string, number> ();";
        let processed = preprocess_code(spaced, true);
        assert!(!processed.contains("<string, number>"), "spaced generics survived: {processed}");

        let postfix = "const s = `${a++ / 2}`; const n: number = 1;";
        let processed = preprocess_code(postfix, true);
        assert!(processed.contains("${a++ / 2}"), "postfix expression changed: {processed}");
        assert!(
            !processed.contains(": number"),
            "postfix broke interpolation scanning: {processed}"
        );
    }

    #[cfg(feature = "quickjs")]
    #[test]
    fn handles_deeply_nested_parens_within_budget() {
        for depth in [62, 500, 2_000] {
            let src = format!("return {}42{};", "(".repeat(depth), ")".repeat(depth));
            let expected = src.clone();
            let public = preprocess_code(&src, true);
            let strict = try_preprocess_code(&src, true).expect("within budget");
            assert_eq!(public, expected);
            assert_eq!(strict, public);
        }
    }

    #[cfg(feature = "quickjs")]
    #[test]
    fn bounds_nested_template_preprocessing() {
        let ordinary = "return `outer ${`inner ${1}`}`;";
        assert!(try_preprocess_code(ordinary, true).is_ok());

        let mut deeply_nested = "return 1;".to_string();
        for _ in 0..=MAX_TEMPLATE_NESTING + 1 {
            deeply_nested = format!("return `outer ${{{deeply_nested}}}`;");
        }
        assert!(try_preprocess_code(&deeply_nested, true).is_err());

        let source = "((((a))))";
        let mut token_budget = 1024;
        let tokens = tokenize(source, 0, &mut token_budget).expect("tokenize");
        let mut scan_budget = 2;
        assert!(find_matching_delim(&tokens, source, 0, "(", ")", &mut scan_budget).is_err());
    }

    #[test]
    fn preserves_contextual_keywords_in_bindings() {
        let cases = [
            "const as = 40; return as;",
            "let satisfies = 2; return satisfies;",
            "var as = 1; return as;",
            "function as() { return 1; } return as();",
            "function satisfies() { return 2; } return satisfies();",
            "const identity = (satisfies) => satisfies; return identity(2);",
            "const { as } = { as: 1 }; return as;",
        ];

        for js_in in cases {
            assert_eq!(preprocess_code(js_in, true), js_in, "input: {js_in}");
        }
    }

    #[test]
    fn fuzz_preprocess_never_panics_and_is_idempotent() {
        const FRAGS: &[&str] = &[
            "const x: number = 1;\n",
            "let s: Array<string | null> = ['a', \"b\"];\n",
            "`hello ${ (a as number) + (b satisfies Record<string, any>) } 世界 🚀`\n",
            "interface Foo { a: number; b?: { c: string } }\n",
            "type Bar<T> = T | undefined;\n",
            "// comment with `backticks` and : type\n",
            "/* block /* nested? */ comment */\n",
            "```ts\n",
            "```\n",
            "return x ? y : z;\n",
            "const { a, b }: { a: number; b: string } = obj!;\n",
            "function f<T extends string>(x: T): Promise<T> { return Promise.resolve(x); }\n",
            "${",
            "}",
            "`",
            "'",
            "\"",
            "\\",
            "中文标识符: string",
            "non-ascii • — …",
        ];

        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        let next = |s: &mut u64| -> usize {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (*s as usize) % FRAGS.len()
        };

        for case in 0..500 {
            let len = 1 + (case % 14);
            let mut input = String::new();
            for _ in 0..len {
                input.push_str(FRAGS[next(&mut seed)]);
            }
            let once = preprocess_code(&input, true);
            let twice = preprocess_code(&once, true);
            assert!(once.is_char_boundary(once.len()));
            assert_eq!(once, twice, "non-idempotent on case {case}");
        }
    }
}
