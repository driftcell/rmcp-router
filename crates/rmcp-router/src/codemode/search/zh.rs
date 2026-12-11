use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use jieba_rs::Jieba;

const DOMAIN_WORD_FREQ: usize = 100_000;
const MAX_CUSTOM_JIEBAS: usize = 8;
static DEFAULT_JIEBA: OnceLock<Jieba> = OnceLock::new();
static CUSTOM_JIEBAS: OnceLock<Mutex<BTreeMap<Vec<String>, Arc<Jieba>>>> = OnceLock::new();

#[derive(Clone, Default)]
pub(super) enum Segmenter {
    #[default]
    Default,
    Custom(Arc<Jieba>),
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
            return Self::Default;
        }

        let cache = CUSTOM_JIEBAS.get_or_init(|| Mutex::new(BTreeMap::new()));
        let mut cache = cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(jieba) = cache.get(&words) {
            return Self::Custom(Arc::clone(jieba));
        }

        let mut jieba = Jieba::new();
        for word in &words {
            jieba.add_word(word, Some(DOMAIN_WORD_FREQ), None);
        }
        if cache.len() >= MAX_CUSTOM_JIEBAS
            && let Some(oldest) = cache.keys().next().cloned()
        {
            cache.remove(&oldest);
        }
        let jieba = Arc::new(jieba);
        cache.insert(words, Arc::clone(&jieba));
        Self::Custom(jieba)
    }

    fn jieba(&self) -> &Jieba {
        match self {
            Self::Default => DEFAULT_JIEBA.get_or_init(Jieba::new),
            Self::Custom(jieba) => jieba,
        }
    }

    pub(super) fn index<'a>(&self, run: &'a str) -> Vec<&'a str> {
        self.jieba().cut_for_search(run, true).into_iter().map(|token| token.word).collect()
    }

    pub(super) fn query<'a>(&self, run: &'a str) -> Vec<&'a str> {
        self.jieba().cut(run, true).into_iter().map(|token| token.word).collect()
    }
}

impl fmt::Debug for Segmenter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => f.write_str("Default"),
            Self::Custom(_) => f.write_str("Custom"),
        }
    }
}

pub(super) fn is_han(ch: char) -> bool {
    matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_segmenter_cache_reuses_normalized_domain_words() {
        let first = Segmenter::new(&[" 仓库列表 ".into(), "仓库列表".into()]);
        let second = Segmenter::new(&["仓库列表".into()]);

        let (Segmenter::Custom(first), Segmenter::Custom(second)) = (first, second) else {
            panic!("expected custom Jieba instances");
        };
        assert!(Arc::ptr_eq(&first, &second));
    }
}
