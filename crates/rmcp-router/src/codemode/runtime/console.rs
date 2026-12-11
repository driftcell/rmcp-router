//! Bounded `console.*` log collection for executor implementations.
//!
//! [`ConsoleCollector`] is a low-level helper for custom [`CodeExecutor`](crate::codemode::CodeExecutor)
//! implementations as well as the built-in QuickJS backend. Clones share the same entries, so a
//! collector can be moved into host callbacks and snapshotted after execution.

use std::sync::{Arc, Mutex};

use crate::codemode::runtime::{ConsoleEntry, ConsoleLevel};

/// Thread-safe collector with entry-count and UTF-8 message-byte budgets.
///
/// Once either budget is exhausted, the truncation flag is set and subsequent entries are
/// dropped. A message crossing the byte budget is clipped on a character boundary and receives
/// a `... [truncated]` marker; the marker itself is additional to the message-byte budget.
/// Zero for either budget truncates before the first complete entry.
///
/// ```rust
/// use rmcp_router::codemode::runtime::console::ConsoleCollector;
/// use rmcp_router::codemode::ConsoleLevel;
///
/// let logs = ConsoleCollector::new(1, 100);
/// logs.push(ConsoleLevel::Info, "ready".into());
/// logs.push(ConsoleLevel::Warn, "not retained".into());
/// let (entries, truncated) = logs.snapshot();
/// assert_eq!(entries.len(), 1);
/// assert!(truncated);
/// ```
#[derive(Debug, Clone)]
pub struct ConsoleCollector {
    inner: Arc<Mutex<CollectorState>>,
    max_entries: usize,
    max_bytes: usize,
}

#[derive(Debug, Default)]
struct CollectorState {
    entries: Vec<ConsoleEntry>,
    total_bytes: usize,
    truncated: bool,
}

impl ConsoleCollector {
    /// Creates a shared collector with explicit entry count and UTF-8 message-byte limits.
    #[must_use]
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self { inner: Arc::new(Mutex::new(CollectorState::default())), max_entries, max_bytes }
    }

    /// Appends a formatted entry unless truncation has already begun.
    ///
    /// This method is synchronous and intended for short host-callback critical sections. Poisoned
    /// locks are recovered so a logging failure does not panic the executor.
    pub fn push(&self, level: ConsoleLevel, message: String) {
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

        if guard.truncated {
            return;
        }

        if guard.entries.len() >= self.max_entries {
            guard.truncated = true;
            return;
        }

        let remaining = self.max_bytes.saturating_sub(guard.total_bytes);
        if remaining == 0 {
            guard.truncated = true;
            return;
        }

        if message.len() > remaining {
            let mut end = remaining;
            while end > 0 && !message.is_char_boundary(end) {
                end -= 1;
            }
            let clipped = format!("{}... [truncated]", &message[..end]);
            guard.total_bytes = self.max_bytes;
            guard.entries.push(ConsoleEntry { level, message: clipped });
            guard.truncated = true;
            return;
        }

        guard.total_bytes += message.len();
        guard.entries.push(ConsoleEntry { level, message });
    }

    /// Returns a point-in-time copy of all retained entries and the truncation flag.
    #[must_use]
    pub fn snapshot(&self) -> (Vec<ConsoleEntry>, bool) {
        let guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.entries.clone(), guard.truncated)
    }
}
