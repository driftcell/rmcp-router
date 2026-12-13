use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, OnceLock};

use jieba_rs::Jieba;

/// Process-wide singleton Jieba dictionary.
///
/// `jieba-rs` embeds a large dictionary (~10–20 MB in memory) and does not share base tables
/// across instances. Keeping a single `OnceLock<Jieba>` and applying `zh_domain_words` via a
/// lightweight longest-match overlay guarantees base dictionary memory stays constant (`O(1)`)
/// regardless of how many distinct routers or keyword sets exist in the process.
static DEFAULT_JIEBA: OnceLock<Jieba> = OnceLock::new();

/// First-character bucketed domain words sorted by descending byte length for longest-first match.
type DomainWordIndex = HashMap<char, Vec<String>>;

#[derive(Clone, Default)]
pub(super) struct Segmenter {
    domain_words: Option<Arc<DomainWordIndex>>,
}

impl Segmenter {
    pub(super) fn new(domain_words: &[String]) -> Self {
        let mut words: Vec<String> = domain_words
            .iter()
            .map(|word| word.trim().to_string())
            .filter(|word| !word.is_empty() && word.chars().all(is_han))
            .collect();
        words.sort();
        words.dedup();
        if words.is_empty() {
            return Self { domain_words: None };
        }

        let mut index: DomainWordIndex = HashMap::new();
        for word in words {
            if let Some(first) = word.chars().next() {
                index.entry(first).or_default().push(word);
            }
        }
        for bucket in index.values_mut() {
            // Longest match first; break ties deterministically.
            bucket.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        }

        Self { domain_words: Some(Arc::new(index)) }
    }

    fn jieba() -> &'static Jieba {
        DEFAULT_JIEBA.get_or_init(Jieba::new)
    }

    pub(super) fn index<'a>(&self, run: &'a str) -> Vec<&'a str> {
        let jieba = Self::jieba();
        match &self.domain_words {
            None => jieba.cut_for_search(run, true).into_iter().map(|token| token.word).collect(),
            Some(domain_index) => segment_with_overlay(run, domain_index, jieba, true),
        }
    }

    pub(super) fn query<'a>(&self, run: &'a str) -> Vec<&'a str> {
        let jieba = Self::jieba();
        match &self.domain_words {
            None => jieba.cut(run, true).into_iter().map(|token| token.word).collect(),
            Some(domain_index) => segment_with_overlay(run, domain_index, jieba, false),
        }
    }
}

fn segment_with_overlay<'a>(
    run: &'a str,
    domain_index: &DomainWordIndex,
    jieba: &Jieba,
    search_mode: bool,
) -> Vec<&'a str> {
    // Baseline spans also protect token interiors, so a shorter keyword such as "库" cannot split
    // the longer dictionary token "数据库" merely because its offset is not a token start.
    let mut baseline_lens: BTreeMap<usize, usize> = BTreeMap::new();
    let mut offset = 0usize;
    for token in jieba.cut(run, true) {
        baseline_lens.insert(offset, token.word.len());
        offset += token.word.len();
    }

    let mut out = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < run.len() {
        let ch = match run[i..].chars().next() {
            Some(ch) => ch,
            None => break,
        };
        let jieba_len = baseline_lens
            .range(..=i)
            .next_back()
            .and_then(|(start, len)| (i < *start + *len).then_some(*len))
            .unwrap_or(0);
        let matched_len = domain_index.get(&ch).and_then(|bucket| {
            bucket
                .iter()
                .find(|word| word.len() >= jieba_len && run[i..].starts_with(word.as_str()))
                .map(String::len)
        });

        if let Some(len) = matched_len {
            if seg_start < i {
                flush_jieba(&run[seg_start..i], jieba, search_mode, &mut out);
            }
            let matched = &run[i..i + len];
            out.push(matched);
            if search_mode {
                // Mirror `cut_for_search` recall: emit any shorter dictionary sub-words inside the
                // matched domain compound so queries for partial terms still match.
                for token in jieba.cut_for_search(matched, true) {
                    if token.word != matched {
                        out.push(token.word);
                    }
                }
            }
            i += len;
            seg_start = i;
        } else {
            i += ch.len_utf8();
        }
    }

    if seg_start < run.len() {
        flush_jieba(&run[seg_start..], jieba, search_mode, &mut out);
    }

    out
}

fn flush_jieba<'a>(slice: &'a str, jieba: &Jieba, search_mode: bool, out: &mut Vec<&'a str>) {
    let tokens =
        if search_mode { jieba.cut_for_search(slice, true) } else { jieba.cut(slice, true) };
    out.extend(tokens.into_iter().map(|token| token.word));
}

impl fmt::Debug for Segmenter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.domain_words {
            None => f.write_str("Default"),
            Some(words) => f.debug_struct("Overlay").field("buckets", &words.len()).finish(),
        }
    }
}

pub(super) fn is_han(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F | 0x30000..=0x323AF
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domain_overlay_prefers_longest_match_and_keeps_search_subwords() {
        let seg = Segmenter::new(&[
            " 高校 ".into(),
            "高校编号".into(),
            "高校编号".into(),
            "non-han-ignored".into(),
        ]);

        // Query mode preserves the longest custom domain word as a single token.
        let q = seg.query("查询高校编号信息");
        assert!(q.contains(&"高校编号"), "expected longest domain word in query tokens: {q:?}");

        // Index mode emits both the domain compound and its searchable sub-words.
        let idx = seg.index("查询高校编号信息");
        assert!(idx.contains(&"高校编号"), "expected domain word in index tokens: {idx:?}");
        assert!(idx.contains(&"高校"), "expected sub-word in index tokens: {idx:?}");
    }

    #[test]
    fn equal_length_domain_word_wins_over_baseline_token() {
        let seg = Segmenter::new(&["数据库".into(), "库".into()]);
        assert_eq!(seg.query("数据库"), vec!["数据库"]);
    }

    #[test]
    fn shorter_domain_word_cannot_split_baseline_token_interior() {
        let seg = Segmenter::new(&["库".into()]);
        assert_eq!(seg.query("数据库"), vec!["数据库"]);
    }

    #[test]
    fn is_han_covers_cjk_extension_planes() {
        assert!(is_han('中'));
        assert!(is_han('\u{20000}')); // CJK Extension B
        assert!(is_han('\u{30000}')); // CJK Extension G
        assert!(!is_han('a'));
    }
}
