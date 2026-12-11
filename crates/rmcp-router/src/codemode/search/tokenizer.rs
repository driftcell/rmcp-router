//! Unicode-aware tokenization for tool names, descriptions, and JSON Schema text.
//!
//! [`Tokenizer`] is available with `search`. It normalizes Latin and other alphabetic text
//! separately from Han/Kana/Hangul runs, allowing optional Jieba support without changing the
//! general identifier pipeline.

use std::collections::HashSet;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

use crate::codemode::config::SearchConfig;

/// Technical singular words ending in `s` that must not be plural-stripped.
const SINGULAR_EXCEPTIONS: &[&str] = &[
    "address",
    "alias",
    "aws",
    "dns",
    "gcs",
    "https",
    "k8s",
    "kubernetes",
    "macos",
    "nfs",
    "postgres",
    "prometheus",
    "redis",
    "series",
    "status",
    "tls",
    "windows",
];

/// Tokenizer tailored for MCP tool names, descriptions, and JSON Schema fields.
///
/// Alphabetic/numeric runs receive NFKD normalization, combining-mark removal, lowercasing,
/// camel/Pascal/acronym and letter-number boundary splitting, and conservative English plural
/// normalization. Technical terms such as `status`, `postgres`, `redis`, and `kubernetes` are not
/// blindly singularized.
///
/// Without `search-zh`, Han, Kana, and Hangul runs use overlapping bigrams. With `search-zh`, Han
/// uses Jieba while Kana/Hangul retain bigrams. Indexing uses Jieba search mode and querying uses
/// precise mode, so [`tokenize_index`](Self::tokenize_index) and
/// [`tokenize_query`](Self::tokenize_query) are intentionally different.
///
/// ```rust
/// use rmcp_router::codemode::{DEFAULT_STOP_WORDS, Tokenizer};
///
/// let tokenizer = Tokenizer::new(DEFAULT_STOP_WORDS.iter().copied());
/// assert_eq!(
///     tokenizer.tokenize_query("Café createPullRequests for issues"),
///     ["cafe", "create", "pull", "request", "issue"],
/// );
/// ```
#[derive(Debug, Clone)]
pub struct Tokenizer {
    stop_words: HashSet<String>,
    #[cfg(feature = "codemode-zh")]
    zh: super::zh::Segmenter,
    #[cfg(feature = "codemode-zh")]
    zh_stop_words: HashSet<String>,
}

#[derive(Debug, Clone, Copy)]
enum TokenizeTarget {
    Index,
    Query,
}

impl Tokenizer {
    /// Builds a tokenizer with a replacement general stop-word list.
    ///
    /// Entries receive NFKD and lowercase normalization. Tokens additionally undergo identifier
    /// splitting and plural normalization, so custom stop words should use their normalized,
    /// singular form. Prefer [`Tokenizer::from_config`] when Chinese settings must also apply.
    #[must_use]
    pub fn new<I, S>(stop_words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            stop_words: stop_words
                .into_iter()
                .map(|s| {
                    let word = s.into();
                    normalize_word(&word).to_lowercase()
                })
                .collect(),
            #[cfg(feature = "codemode-zh")]
            zh: super::zh::Segmenter::default(),
            #[cfg(feature = "codemode-zh")]
            zh_stop_words: HashSet::new(),
        }
    }

    /// Builds a tokenizer from the complete search configuration.
    ///
    /// General stop words always apply. Chinese stop words and domain terms are used only with
    /// `search-zh`; without that feature those configuration fields are inert. Custom Jieba
    /// dictionaries are shared through the bounded process-wide cache described in the
    /// [`search` module](crate::codemode::search#chinese-and-unicode-text).
    #[must_use]
    pub fn from_config(config: &SearchConfig) -> Self {
        let tokenizer = Self::new(config.stop_words.iter().cloned());
        #[cfg(feature = "codemode-zh")]
        let tokenizer = {
            let mut tokenizer = tokenizer;
            tokenizer.zh_stop_words = config
                .zh_stop_words
                .iter()
                .map(|word| word.trim().to_string())
                .filter(|word| !word.is_empty())
                .collect();
            tokenizer.zh = super::zh::Segmenter::new(&config.zh_domain_words);
            tokenizer
        };
        tokenizer
    }

    /// Tokenizes query text. This is an alias for [`Tokenizer::tokenize_query`].
    #[must_use]
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        self.tokenize_query(text)
    }

    /// Tokenizes document text, using Jieba search mode with `search-zh`.
    ///
    /// Search mode may emit additional sub-words to improve recall; use query mode for user input.
    #[must_use]
    pub fn tokenize_index(&self, text: &str) -> Vec<String> {
        self.tokenize_for(text, TokenizeTarget::Index)
    }

    /// Tokenizes query text, using precise Jieba segmentation with `search-zh`.
    ///
    /// Unicode input uses lowercase plus NFKD diacritic removal. Without `search-zh`, Han,
    /// Kana, and Hangul text uses the bigram fallback.
    #[must_use]
    pub fn tokenize_query(&self, text: &str) -> Vec<String> {
        self.tokenize_for(text, TokenizeTarget::Query)
    }

    #[cfg(not(feature = "codemode-zh"))]
    fn tokenize_for(&self, text: &str, _target: TokenizeTarget) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut word_buf = String::new();
        let mut cjk_buf: Vec<char> = Vec::new();

        for ch in text.chars() {
            if is_cjk(ch) {
                flush_word(&mut word_buf, &self.stop_words, &mut tokens);
                cjk_buf.push(ch);
            } else if ch.is_alphanumeric() || (is_combining_mark(ch) && !word_buf.is_empty()) {
                flush_cjk(&mut cjk_buf, &mut tokens);
                word_buf.push(ch);
            } else {
                flush_word(&mut word_buf, &self.stop_words, &mut tokens);
                flush_cjk(&mut cjk_buf, &mut tokens);
            }
        }

        flush_word(&mut word_buf, &self.stop_words, &mut tokens);
        flush_cjk(&mut cjk_buf, &mut tokens);
        tokens
    }

    #[cfg(feature = "codemode-zh")]
    fn tokenize_for(&self, text: &str, target: TokenizeTarget) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut word_buf = String::new();
        let mut han_buf = String::new();
        let mut cjk_buf: Vec<char> = Vec::new();

        for ch in text.chars() {
            if super::zh::is_han(ch) {
                flush_word(&mut word_buf, &self.stop_words, &mut tokens);
                flush_cjk(&mut cjk_buf, &mut tokens);
                han_buf.push(ch);
            } else if is_cjk(ch) {
                flush_word(&mut word_buf, &self.stop_words, &mut tokens);
                self.flush_han(&mut han_buf, target, &mut tokens);
                cjk_buf.push(ch);
            } else if ch.is_alphanumeric() || (is_combining_mark(ch) && !word_buf.is_empty()) {
                flush_cjk(&mut cjk_buf, &mut tokens);
                self.flush_han(&mut han_buf, target, &mut tokens);
                word_buf.push(ch);
            } else {
                flush_word(&mut word_buf, &self.stop_words, &mut tokens);
                flush_cjk(&mut cjk_buf, &mut tokens);
                self.flush_han(&mut han_buf, target, &mut tokens);
            }
        }

        flush_word(&mut word_buf, &self.stop_words, &mut tokens);
        flush_cjk(&mut cjk_buf, &mut tokens);
        self.flush_han(&mut han_buf, target, &mut tokens);
        tokens
    }

    #[cfg(feature = "codemode-zh")]
    fn flush_han(&self, buf: &mut String, target: TokenizeTarget, out: &mut Vec<String>) {
        if buf.is_empty() {
            return;
        }
        let words = match target {
            TokenizeTarget::Index => self.zh.index(buf),
            TokenizeTarget::Query => self.zh.query(buf),
        };
        for word in words {
            if !word.is_empty()
                && !self.stop_words.contains(word)
                && !self.zh_stop_words.contains(word)
            {
                out.push(word.to_string());
            }
        }
        buf.clear();
    }
}

fn normalize_word(word: &str) -> String {
    word.nfkd().filter(|ch| !is_combining_mark(*ch)).collect()
}

fn flush_word(buf: &mut String, stop_words: &HashSet<String>, out: &mut Vec<String>) {
    if buf.is_empty() {
        return;
    }
    let normalized = normalize_word(buf);
    for part in split_camel_case(&normalized) {
        let lower = part.to_lowercase();
        let norm = normalize_english_plural(&lower);
        if norm.is_empty() || stop_words.contains(&norm) {
            continue;
        }
        out.push(norm);
    }
    buf.clear();
}

fn flush_cjk(buf: &mut Vec<char>, out: &mut Vec<String>) {
    if buf.is_empty() {
        return;
    }
    if buf.len() == 1 {
        out.push(buf[0].to_string());
    } else {
        for pair in buf.windows(2) {
            let mut s = String::with_capacity(8);
            s.push(pair[0]);
            s.push(pair[1]);
            out.push(s);
        }
    }
    buf.clear();
}

/// Splits `camelCase`, `PascalCase`, and `HTTPRequest` style runs into sub-words.
fn split_camel_case(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut iter = s.char_indices().peekable();
    let Some((_, mut prev)) = iter.next() else {
        return parts;
    };
    let mut start = 0usize;

    while let Some((idx, curr)) = iter.next() {
        let next = iter.peek().map(|(_, ch)| *ch);
        let boundary = (prev.is_lowercase() && curr.is_uppercase())
            || (prev.is_numeric() && curr.is_alphabetic())
            || (prev.is_alphabetic() && curr.is_numeric())
            || (prev.is_uppercase() && curr.is_uppercase() && next.is_some_and(char::is_lowercase));

        if boundary {
            parts.push(&s[start..idx]);
            start = idx;
        }
        prev = curr;
    }
    parts.push(&s[start..]);
    parts
}

/// Conservative English plural normalizer that avoids mangling technical terms (`postgres`, `redis`, `kubernetes`, `status`).
fn normalize_english_plural(word: &str) -> String {
    if word.len() <= 3 || SINGULAR_EXCEPTIONS.binary_search(&word).is_ok() {
        return word.to_string();
    }
    if let Some(stem) = word.strip_suffix("ies")
        && stem.len() >= 2
    {
        return format!("{stem}y");
    }
    if word.ends_with("sses")
        || word.ends_with("xes")
        || word.ends_with("zes")
        || word.ends_with("ches")
        || word.ends_with("shes")
    {
        return word[..word.len() - 2].to_string();
    }
    if word.ends_with('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
    {
        return word[..word.len() - 1].to_string();
    }
    word.to_string()
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0xAC00..=0xD7AF
            | 0x20000..=0x2FA1F
            | 0x30000..=0x323AF
    )
}
