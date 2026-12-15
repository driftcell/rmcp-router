//! Head and rolling-tail retention helpers for bounded output.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

const CHUNK_SIZE: usize = 4 * 1024;

/// Counts describing content omitted from bounded output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputOmission {
    /// Number of UTF-8 bytes omitted from the retained content.
    pub omitted_bytes: usize,
    /// Number of discrete items omitted; always `0` for unstructured text.
    pub omitted_items: usize,
}

impl OutputOmission {
    pub(crate) const fn bytes(omitted_bytes: usize) -> Self {
        Self { omitted_bytes, omitted_items: 0 }
    }
}

/// Placement and counts for truncated console log output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogsOmission {
    /// Number of log entries omitted entirely.
    pub omitted_entries: usize,
    /// Total UTF-8 message bytes omitted, including bytes clipped from retained entries.
    pub omitted_bytes: usize,
    /// Number of retained entries that precede the omitted span in
    /// [`ExecuteOutput::logs`](crate::codemode::ExecuteOutput::logs).
    pub head_entries: usize,
}

pub(crate) fn format_logs_omission(omission: &LogsOmission) -> String {
    format!(
        "... [console output truncated: {} entries, {} bytes omitted] ...",
        omission.omitted_entries, omission.omitted_bytes
    )
}

/// Splits `text` into head and tail slices whose combined UTF-8 byte length is at most `budget`.
///
/// The head keeps the first half of the budget and the tail keeps the second half. Cuts move to
/// valid UTF-8 boundaries, so retained bytes can be slightly below `budget`.
pub(crate) fn split_head_tail(text: &str, budget: usize) -> (&str, &str, OutputOmission) {
    if text.len() <= budget {
        return (text, "", OutputOmission::bytes(0));
    }
    if budget == 0 {
        return ("", "", OutputOmission::bytes(text.len()));
    }

    let head_budget = budget / 2;
    let tail_budget = budget - head_budget;
    let head_end = floor_char_boundary(text, head_budget);
    let tail_start = ceil_char_boundary(text, text.len() - tail_budget);
    let head = &text[..head_end];
    let tail = &text[tail_start..];
    let omitted = text.len() - head.len() - tail.len();
    (head, tail, OutputOmission::bytes(omitted))
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

/// Streaming text buffer that keeps a fixed prefix and a rolling tail backed by 4 KiB chunks.
pub(crate) struct HeadTailText {
    head: String,
    head_cap: usize,
    tail: VecDeque<String>,
    tail_bytes: usize,
    tail_cap: usize,
    total_bytes: usize,
    omitted_bytes: usize,
}

pub(crate) struct HeadTailTextParts {
    pub head: String,
    pub tail: String,
    pub omission: OutputOmission,
}

impl HeadTailText {
    pub(crate) fn new(budget: usize) -> Self {
        let head_cap = budget / 2;
        let tail_cap = budget - head_cap;
        Self {
            head: String::with_capacity(head_cap),
            head_cap,
            tail: VecDeque::new(),
            tail_bytes: 0,
            tail_cap,
            total_bytes: 0,
            omitted_bytes: 0,
        }
    }

    pub(crate) fn push_str(&mut self, mut text: &str) {
        self.total_bytes += text.len();

        let head_remaining = self.head_cap.saturating_sub(self.head.len());
        if head_remaining > 0 && !text.is_empty() {
            let prefix_end = floor_char_boundary(text, head_remaining);
            if prefix_end > 0 {
                self.head.push_str(&text[..prefix_end]);
                text = &text[prefix_end..];
            }
        }

        if !text.is_empty() {
            self.push_tail(text);
        }
    }

    fn push_tail(&mut self, text: &str) {
        if text.len() >= self.tail_cap {
            self.omitted_bytes += self.tail_bytes;
            self.tail.clear();
            self.tail_bytes = 0;
            let suffix_start = ceil_char_boundary(text, text.len() - self.tail_cap);
            self.omitted_bytes += suffix_start;
            self.push_tail_chunks(&text[suffix_start..]);
            return;
        }
        self.push_tail_chunks(text);
    }

    fn push_tail_chunks(&mut self, mut text: &str) {
        while !text.is_empty() {
            let chunk_end = floor_char_boundary(text, text.len().min(CHUNK_SIZE));
            let chunk = text[..chunk_end].to_string();
            self.tail_bytes += chunk.len();
            self.tail.push_back(chunk);
            self.trim_tail();
            text = &text[chunk_end..];
        }
    }

    fn trim_tail(&mut self) {
        while self.tail_bytes > self.tail_cap {
            let excess = self.tail_bytes - self.tail_cap;
            let Some(front) = self.tail.front_mut() else {
                break;
            };
            if front.len() <= excess {
                if let Some(removed) = self.tail.pop_front() {
                    self.tail_bytes -= removed.len();
                    self.omitted_bytes += removed.len();
                }
            } else {
                let mut cut = excess;
                while cut < front.len() && !front.is_char_boundary(cut) {
                    cut += 1;
                }
                front.drain(..cut);
                self.tail_bytes -= cut;
                self.omitted_bytes += cut;
            }
        }
    }

    pub(crate) fn finish(self) -> HeadTailTextParts {
        let mut tail = String::with_capacity(self.tail_bytes);
        for chunk in self.tail {
            tail.push_str(&chunk);
        }
        debug_assert_eq!(
            self.head.len() + tail.len() + self.omitted_bytes,
            self.total_bytes,
            "head, tail, and omission byte counts must partition the input"
        );
        HeadTailTextParts {
            head: self.head,
            tail,
            omission: OutputOmission::bytes(self.omitted_bytes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_head_tail_preserves_head_and_tail_within_budget() {
        let text = "abcdefghijklmnopqrstuvwxyz";
        let (head, tail, omission) = split_head_tail(text, 10);
        assert_eq!(head, "abcde");
        assert_eq!(tail, "vwxyz");
        assert_eq!(omission, OutputOmission { omitted_bytes: 16, omitted_items: 0 });
        assert!(head.len() + tail.len() <= 10);
    }

    #[test]
    fn split_head_tail_within_budget_is_unchanged() {
        let (head, tail, omission) = split_head_tail("short", 10);
        assert_eq!(head, "short");
        assert_eq!(tail, "");
        assert_eq!(omission, OutputOmission::bytes(0));
    }

    #[test]
    fn split_head_tail_respects_utf8_boundaries() {
        let text = "aé中😀bé中😀c";
        for budget in 0..text.len() + 2 {
            let (head, tail, omission) = split_head_tail(text, budget);
            assert!(head.len() + tail.len() <= budget);
            assert_eq!(head.len() + tail.len() + omission.omitted_bytes, text.len());
            assert!(text.starts_with(head));
            assert!(text.ends_with(tail));
            assert!(std::str::from_utf8(head.as_bytes()).is_ok());
            assert!(std::str::from_utf8(tail.as_bytes()).is_ok());
        }
    }

    #[test]
    fn streaming_head_tail_matches_bounded_split_semantics() {
        let mut buffer = HeadTailText::new(16);
        for part in ["0123456789", "abcdefghij", "klmnopqrst"] {
            buffer.push_str(part);
        }
        let parts = buffer.finish();
        assert_eq!(parts.head, "01234567");
        assert_eq!(parts.tail, "mnopqrst");
        assert_eq!(parts.omission, OutputOmission::bytes(14));
        assert_eq!(parts.head.len() + parts.tail.len() + parts.omission.omitted_bytes, 30);
    }

    #[test]
    fn streaming_head_tail_rolls_tail_across_chunks() {
        let text = "x".repeat(CHUNK_SIZE * 3 + 17);
        let mut buffer = HeadTailText::new(5000);
        for chunk in text.as_bytes().chunks(777) {
            buffer.push_str(std::str::from_utf8(chunk).unwrap());
        }
        let parts = buffer.finish();
        assert_eq!(parts.omission.omitted_bytes, text.len() - parts.head.len() - parts.tail.len());
        assert!(parts.head.len() + parts.tail.len() <= 5000);
        assert!(parts.head.chars().all(|c| c == 'x'));
        assert!(parts.tail.chars().all(|c| c == 'x'));
    }

    #[test]
    fn streaming_head_tail_skips_discarded_middle_of_large_push() {
        let text = "a".repeat(CHUNK_SIZE * 4 + 13);
        let mut buffer = HeadTailText::new(100);
        buffer.push_str(&text);
        let parts = buffer.finish();
        assert_eq!(parts.head.len(), 50);
        assert_eq!(parts.tail.len(), 50);
        assert_eq!(parts.omission.omitted_bytes, text.len() - 100);
        assert_eq!(parts.head.len() + parts.tail.len() + parts.omission.omitted_bytes, text.len());
    }

    #[test]
    fn streaming_head_tail_preserves_utf8_boundaries() {
        let text = "中😀é".repeat(20);
        for budget in 0..10 {
            let mut buffer = HeadTailText::new(budget);
            buffer.push_str(&text[..3]);
            buffer.push_str(&text[3..]);
            let parts = buffer.finish();
            assert!(parts.head.len() + parts.tail.len() <= budget);
            assert_eq!(
                parts.head.len() + parts.tail.len() + parts.omission.omitted_bytes,
                text.len()
            );
            assert!(text.starts_with(&parts.head));
            assert!(text.ends_with(&parts.tail));
        }
    }
}
