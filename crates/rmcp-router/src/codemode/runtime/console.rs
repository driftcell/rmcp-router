//! Bounded `console.*` log collection for executor implementations.
//!
//! [`ConsoleCollector`] is a low-level helper for custom [`CodeExecutor`](crate::codemode::CodeExecutor)
//! implementations as well as the built-in QuickJS backend. Clones share the same entries, so a
//! collector can be moved into host callbacks and snapshotted after execution.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::codemode::runtime::omission::{HeadTailText, LogsOmission};
use crate::codemode::runtime::{ConsoleEntry, ConsoleLevel};

/// Point-in-time copy of retained console logs and their truncation metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleSnapshot {
    /// Retained entries in chronological order.
    pub entries: Vec<ConsoleEntry>,
    /// Whether any entry or message bytes were omitted.
    pub truncated: bool,
    /// Exact omission counts and the head/tail split in [`ConsoleSnapshot::entries`].
    pub omission: Option<LogsOmission>,
}

/// Thread-safe collector with entry-count and UTF-8 message-byte budgets.
///
/// The collector retains an early prefix and a rolling tail. The prefix uses at most half of each
/// budget; remaining capacity belongs to the tail, which evicts its oldest entries as new ones
/// arrive. A message larger than the available tail capacity is clipped to its own head and tail
/// with an inline marker, and its omitted bytes are reported through [`LogsOmission`]. Markers are
/// additional to the configured budgets. Zero for either budget omits every pushed entry.
///
/// ```rust
/// use rmcp_router::codemode::runtime::console::ConsoleCollector;
/// use rmcp_router::codemode::ConsoleLevel;
///
/// let logs = ConsoleCollector::new(1, 100);
/// logs.push(ConsoleLevel::Info, "ready".into());
/// logs.push(ConsoleLevel::Warn, "still relevant".into());
/// let snapshot = logs.snapshot_with_omission();
/// assert_eq!(snapshot.entries.len(), 1);
/// assert_eq!(snapshot.entries[0].message, "still relevant");
/// assert!(snapshot.truncated);
/// assert_eq!(snapshot.omission.unwrap().omitted_entries, 1);
/// ```
#[derive(Debug, Clone)]
pub struct ConsoleCollector {
    inner: Arc<Mutex<CollectorState>>,
    max_entries: usize,
    max_bytes: usize,
}

#[derive(Debug)]
struct StoredEntry {
    entry: ConsoleEntry,
    retained_bytes: usize,
}

#[derive(Debug)]
struct CollectorState {
    head: Vec<StoredEntry>,
    head_bytes: usize,
    tail: VecDeque<StoredEntry>,
    tail_bytes: usize,
    head_open: bool,
    omitted_entries: usize,
    omitted_bytes: usize,
}

impl CollectorState {
    fn new() -> Self {
        Self {
            head: Vec::new(),
            head_bytes: 0,
            tail: VecDeque::new(),
            tail_bytes: 0,
            head_open: true,
            omitted_entries: 0,
            omitted_bytes: 0,
        }
    }

    fn truncated(&self) -> bool {
        self.omitted_entries > 0 || self.omitted_bytes > 0
    }

    fn entries(&self) -> Vec<ConsoleEntry> {
        self.head.iter().chain(self.tail.iter()).map(|stored| stored.entry.clone()).collect()
    }

    fn omission(&self) -> Option<LogsOmission> {
        self.truncated().then_some(LogsOmission {
            omitted_entries: self.omitted_entries,
            omitted_bytes: self.omitted_bytes,
            head_entries: self.head.len(),
        })
    }
}

impl ConsoleCollector {
    /// Creates a shared collector with explicit entry count and UTF-8 message-byte limits.
    #[must_use]
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self { inner: Arc::new(Mutex::new(CollectorState::new())), max_entries, max_bytes }
    }

    /// Appends a formatted entry to the prefix or rolling tail, evicting old tail entries when
    /// either budget is exceeded.
    ///
    /// This method is synchronous and intended for short host-callback critical sections. Poisoned
    /// locks are recovered so a logging failure does not panic the executor.
    pub fn push(&self, level: ConsoleLevel, message: String) {
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let message_bytes = message.len();

        if self.max_entries == 0 || self.max_bytes == 0 {
            guard.omitted_entries += 1;
            guard.omitted_bytes += message_bytes;
            return;
        }

        let head_entry_limit = self.max_entries / 2;
        let head_byte_limit = self.max_bytes / 2;
        if guard.head_open
            && guard.head.len() < head_entry_limit
            && guard.head_bytes + message_bytes <= head_byte_limit
        {
            guard.head_bytes += message_bytes;
            guard.head.push(StoredEntry {
                entry: ConsoleEntry { level, message },
                retained_bytes: message_bytes,
            });
            return;
        }
        guard.head_open = false;

        let max_tail_entries = self.max_entries.saturating_sub(guard.head.len());
        let max_tail_bytes = self.max_bytes.saturating_sub(guard.head_bytes);
        if max_tail_entries == 0 || max_tail_bytes == 0 {
            guard.omitted_entries += 1;
            guard.omitted_bytes += message_bytes;
            return;
        }

        if message_bytes > max_tail_bytes {
            while let Some(evicted) = guard.tail.pop_front() {
                guard.tail_bytes -= evicted.retained_bytes;
                guard.omitted_entries += 1;
                guard.omitted_bytes += evicted.retained_bytes;
            }

            let mut clipped_text = HeadTailText::new(max_tail_bytes);
            clipped_text.push_str(&message);
            let parts = clipped_text.finish();
            let retained_bytes = parts.head.len() + parts.tail.len();
            let mut clipped = String::with_capacity(retained_bytes + 32);
            clipped.push_str(&parts.head);
            if parts.omission.omitted_bytes > 0 {
                if !clipped.is_empty() {
                    clipped.push('\n');
                }
                clipped.push_str("... [truncated] ...");
                if !parts.tail.is_empty() {
                    clipped.push('\n');
                }
            }
            clipped.push_str(&parts.tail);

            guard.omitted_bytes += parts.omission.omitted_bytes;
            guard.tail_bytes += retained_bytes;
            guard.tail.push_back(StoredEntry {
                entry: ConsoleEntry { level, message: clipped },
                retained_bytes,
            });
            return;
        }

        while guard.tail.len() >= max_tail_entries
            || guard.tail_bytes + message_bytes > max_tail_bytes
        {
            let Some(evicted) = guard.tail.pop_front() else {
                break;
            };
            guard.tail_bytes -= evicted.retained_bytes;
            guard.omitted_entries += 1;
            guard.omitted_bytes += evicted.retained_bytes;
        }

        guard.tail_bytes += message_bytes;
        guard.tail.push_back(StoredEntry {
            entry: ConsoleEntry { level, message },
            retained_bytes: message_bytes,
        });
    }

    /// Returns a point-in-time copy of all retained entries and the truncation flag.
    ///
    /// Prefer [`ConsoleCollector::snapshot_with_omission`] when populating
    /// [`ExecuteOutput`](crate::codemode::ExecuteOutput) so renderers can place the omission notice
    /// between retained head and tail entries.
    #[must_use]
    pub fn snapshot(&self) -> (Vec<ConsoleEntry>, bool) {
        let guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.entries(), guard.truncated())
    }

    /// Returns a point-in-time copy of retained entries, the truncation flag, and exact omission
    /// metadata.
    #[must_use]
    pub fn snapshot_with_omission(&self) -> ConsoleSnapshot {
        let guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        ConsoleSnapshot {
            entries: guard.entries(),
            truncated: guard.truncated(),
            omission: guard.omission(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messages(snapshot: &ConsoleSnapshot) -> Vec<&str> {
        snapshot.entries.iter().map(|entry| entry.message.as_str()).collect()
    }

    #[test]
    fn retains_head_and_rolling_tail_within_entry_budget() {
        let collector = ConsoleCollector::new(4, 10_000);
        for index in 0..6 {
            collector.push(ConsoleLevel::Log, format!("entry-{index}"));
        }
        let snapshot = collector.snapshot_with_omission();
        assert!(snapshot.truncated);
        assert_eq!(messages(&snapshot), ["entry-0", "entry-1", "entry-4", "entry-5"]);
        let omission = snapshot.omission.unwrap();
        assert_eq!(omission.omitted_entries, 2);
        assert_eq!(omission.omitted_bytes, 14);
        assert_eq!(omission.head_entries, 2);
    }

    #[test]
    fn retains_head_and_rolling_tail_within_byte_budget() {
        let collector = ConsoleCollector::new(100, 12);
        collector.push(ConsoleLevel::Info, "aaaa".into());
        collector.push(ConsoleLevel::Info, "bbbb".into());
        collector.push(ConsoleLevel::Info, "cccc".into());
        collector.push(ConsoleLevel::Info, "dddd".into());
        let snapshot = collector.snapshot_with_omission();
        assert_eq!(messages(&snapshot), ["aaaa", "cccc", "dddd"]);
        let omission = snapshot.omission.unwrap();
        assert_eq!(omission.omitted_entries, 1);
        assert_eq!(omission.omitted_bytes, 4);
        assert_eq!(omission.head_entries, 1);
    }

    #[test]
    fn omission_marker_is_outside_budget() {
        let collector = ConsoleCollector::new(100, 20);
        collector.push(ConsoleLevel::Info, "0123456789".into());
        collector.push(ConsoleLevel::Info, "abcdefghij".into());
        let snapshot = collector.snapshot_with_omission();
        assert_eq!(messages(&snapshot), ["0123456789", "abcdefghij"]);
        assert!(!snapshot.truncated);

        collector.push(ConsoleLevel::Info, "ZZZZZZZZZZ".into());
        let snapshot = collector.snapshot_with_omission();
        let omission = snapshot.omission.unwrap();
        assert_eq!(omission.head_entries, 1);
        assert_eq!(messages(&snapshot), ["0123456789", "ZZZZZZZZZZ"]);
        let retained: usize = snapshot.entries.iter().map(|entry| entry.message.len()).sum();
        assert_eq!(retained, 20);
        assert_eq!(retained + omission.omitted_bytes, 30);
        assert_eq!(omission.omitted_entries, 1);
    }

    #[test]
    fn oversized_message_keeps_its_own_head_and_tail() {
        let collector = ConsoleCollector::new(10, 20);
        let message = format!("HEAD-{}-TAIL", "x".repeat(100));
        collector.push(ConsoleLevel::Error, message.clone());
        let snapshot = collector.snapshot_with_omission();
        assert_eq!(snapshot.entries.len(), 1);
        let rendered = &snapshot.entries[0].message;
        assert!(rendered.starts_with("HEAD"));
        assert!(rendered.ends_with("TAIL"));
        assert!(rendered.contains("... [truncated] ..."));
        let omission = snapshot.omission.unwrap();
        assert_eq!(omission.omitted_entries, 0);
        assert_eq!(omission.omitted_bytes, message.len() - 20);
        assert_eq!(omission.head_entries, 0);
    }

    #[test]
    fn zero_budgets_omit_every_entry_and_report_metadata() {
        for (max_entries, max_bytes) in [(0, 100), (100, 0), (0, 0)] {
            let collector = ConsoleCollector::new(max_entries, max_bytes);
            assert!(!collector.snapshot_with_omission().truncated);
            collector.push(ConsoleLevel::Warn, "dropped".into());
            let snapshot = collector.snapshot_with_omission();
            assert!(snapshot.entries.is_empty());
            assert!(snapshot.truncated);
            let omission = snapshot.omission.unwrap();
            assert_eq!(omission.omitted_entries, 1);
            assert_eq!(omission.omitted_bytes, 7);
        }
    }

    #[test]
    fn evicting_a_clipped_entry_counts_its_original_bytes() {
        let collector = ConsoleCollector::new(3, 20);
        let first = "A".repeat(100);
        collector.push(ConsoleLevel::Info, first.clone());
        for message in ["b", "c", "d"] {
            collector.push(ConsoleLevel::Info, message.into());
        }
        let snapshot = collector.snapshot_with_omission();
        let omission = snapshot.omission.unwrap();
        assert_eq!(omission.omitted_entries, 1);
        assert_eq!(omission.omitted_bytes, first.len());
    }
}
