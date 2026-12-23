use std::collections::{HashSet, VecDeque};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::sync::mpsc;

use crate::protocol::MAX_CHAT_TEXT_BYTES;

const DEDUP_CAPACITY: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatSender {
    Local,
    Remote,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatDeliveryStatus {
    Sending,
    Delivered,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessageEntry {
    pub id: u32,
    pub sender: ChatSender,
    pub text: String,
    pub timestamp: String,
    pub status: ChatDeliveryStatus,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatEvent {
    Incoming { msg_id: u32, text: String },
    Delivered(u32),
}

pub struct ChatChannels {
    pub outbound_rx: mpsc::Receiver<(u32, String)>,
    pub event_tx: mpsc::Sender<ChatEvent>,
}

struct PendingChat {
    msg_id: u32,
    text: String,
    last_tx: Option<Instant>,
}

/// ARQ retransmission queue for reliable single-datagram chat messages.
pub struct ChatArqSender {
    pending: VecDeque<PendingChat>,
}

impl ChatArqSender {
    pub fn new() -> Self {
        Self {
            pending: VecDeque::new(),
        }
    }

    pub fn push(&mut self, msg_id: u32, text: String) {
        let clamped = truncate_utf8_bytes(&text, MAX_CHAT_TEXT_BYTES).to_owned();
        if clamped.is_empty() {
            return;
        }
        self.pending.push_back(PendingChat {
            msg_id,
            text: clamped,
            last_tx: None,
        });
    }

    pub fn ack(&mut self, msg_id: u32) -> bool {
        if let Some(pos) = self.pending.iter().position(|p| p.msg_id == msg_id) {
            self.pending.remove(pos);
            true
        } else {
            false
        }
    }

    pub fn next_due(&self, retry_after: Duration) -> Option<(u32, &str)> {
        let now = Instant::now();
        for p in &self.pending {
            let due = match p.last_tx {
                None => true,
                Some(t) => now.duration_since(t) >= retry_after,
            };
            if due {
                return Some((p.msg_id, &p.text));
            }
        }
        None
    }

    pub fn has_due(&self, retry_after: Duration) -> bool {
        self.next_due(retry_after).is_some()
    }

    pub fn mark_sent(&mut self, msg_id: u32) {
        if let Some(p) = self.pending.iter_mut().find(|p| p.msg_id == msg_id) {
            p.last_tx = Some(Instant::now());
        }
    }
}

impl Default for ChatArqSender {
    fn default() -> Self {
        Self::new()
    }
}

/// Bounded deduplication set so ARQ retransmissions do not duplicate UI messages.
pub struct ChatDeduplicator {
    seen: HashSet<u32>,
    order: VecDeque<u32>,
}

impl ChatDeduplicator {
    pub fn new() -> Self {
        Self {
            seen: HashSet::new(),
            order: VecDeque::new(),
        }
    }

    /// Returns `true` if `msg_id` has not been seen yet.
    pub fn mark_if_new(&mut self, msg_id: u32) -> bool {
        if !self.seen.insert(msg_id) {
            return false;
        }
        self.order.push_back(msg_id);
        while self.order.len() > DEDUP_CAPACITY {
            if let Some(old) = self.order.pop_front() {
                self.seen.remove(&old);
            }
        }
        true
    }
}

impl Default for ChatDeduplicator {
    fn default() -> Self {
        Self::new()
    }
}

/// Truncates `s` to at most `max_bytes` bytes without splitting a UTF-8 codepoint.
pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn parse_utc_offset_hhmm(raw: &str) -> Option<i64> {
    let s = raw.trim();
    if s.len() != 5 {
        return None;
    }
    let sign = match s.as_bytes()[0] {
        b'+' => 1i64,
        b'-' => -1i64,
        _ => return None,
    };
    let hours: i64 = s[1..3].parse().ok()?;
    let mins: i64 = s[3..5].parse().ok()?;
    if hours > 23 || mins > 59 {
        return None;
    }
    Some(sign * (hours * 3600 + mins * 60))
}

fn local_utc_offset_secs() -> i64 {
    static OFFSET: OnceLock<i64> = OnceLock::new();
    *OFFSET.get_or_init(|| {
        Command::new("date")
            .arg("+%z")
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .and_then(|s| parse_utc_offset_hhmm(&s))
            .unwrap_or(0)
    })
}

/// Formats the current local wall-clock time as `HH:MM`.
pub fn format_local_hhmm() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let local_secs = (secs + local_utc_offset_secs()).rem_euclid(86_400);
    let hours = local_secs / 3600;
    let mins = (local_secs % 3600) / 60;
    format!("{hours:02}:{mins:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_arq_sender_queue_retry_and_ack() {
        let mut sender = ChatArqSender::new();
        let retry = Duration::from_millis(40);
        assert!(!sender.has_due(retry));
        assert_eq!(sender.next_due(retry), None);

        sender.push(1, "first".into());
        sender.push(2, "second".into());
        assert!(sender.has_due(retry));
        assert_eq!(sender.next_due(retry), Some((1, "first")));

        sender.mark_sent(1);
        assert_eq!(sender.next_due(retry), Some((2, "second")));
        sender.mark_sent(2);
        assert_eq!(sender.next_due(retry), None);

        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(sender.next_due(retry), Some((1, "first")));

        assert!(sender.ack(1));
        assert!(!sender.ack(1));
        assert_eq!(sender.next_due(retry), Some((2, "second")));
        assert!(sender.ack(2));
        assert!(!sender.has_due(retry));
    }

    #[test]
    fn chat_deduplicator_suppresses_duplicates() {
        let mut dedup = ChatDeduplicator::new();
        assert!(dedup.mark_if_new(10));
        assert!(!dedup.mark_if_new(10));
        assert!(dedup.mark_if_new(11));
        assert!(!dedup.mark_if_new(10));
    }

    #[test]
    fn truncate_utf8_respects_char_boundaries() {
        let s = "abc通信";
        assert_eq!(truncate_utf8_bytes(s, 3), "abc");
        assert_eq!(truncate_utf8_bytes(s, 4), "abc");
        assert_eq!(truncate_utf8_bytes(s, 5), "abc");
        assert_eq!(truncate_utf8_bytes(s, 6), "abc通");
        assert_eq!(truncate_utf8_bytes(s, 100), s);
    }

    #[test]
    fn parse_utc_offset_handles_valid_and_invalid() {
        assert_eq!(parse_utc_offset_hhmm("+1000\n"), Some(36_000));
        assert_eq!(parse_utc_offset_hhmm("-0530"), Some(-19_800));
        assert_eq!(parse_utc_offset_hhmm("+0000"), Some(0));
        assert_eq!(parse_utc_offset_hhmm("UTC"), None);
        assert_eq!(parse_utc_offset_hhmm("+2500"), None);
    }
}
