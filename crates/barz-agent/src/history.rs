//! What of a conversation the model is shown when not all of it fits.
//!
//! An agent keeps two things. The **transcript** is every message there was, only ever added
//! to. The **window** is what the model is shown of it, and it is the window that a
//! [`History`] changes, before each round. The system prompt and the tools are in neither:
//! they are always shown, and no strategy sees them. What a strategy leaves is checked
//! ([`check`]) before the model is given it, so an application's own can forget what it
//! chooses and cannot hand the model a conversation that makes no sense.
//!
//! A change to the window costs reading again everything after it, and on a model whose
//! cache cannot be cut back, everything. So a strategy changes it seldom and by much.

use crate::{Error, Media};
use barz_gen::chat::{Content, Message, Part, Role};
use std::collections::HashSet;

/// A message and what it shows, in the order of its image and video parts.
#[derive(Debug, Clone)]
pub struct Entry {
    pub message: Message,
    pub media: Vec<Media>,
}

/// What a [`History`] may ask while it decides.
pub struct Room<'a> {
    pub(crate) transcript: &'a [Message],
    pub(crate) positions: usize,
    pub(crate) rewindable: bool,
    pub(crate) needed: &'a mut dyn FnMut(&[Entry]) -> Result<usize, Error>,
}

impl std::fmt::Debug for Room<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Room")
            .field("transcript", &self.transcript.len())
            .field("positions", &self.positions)
            .field("rewindable", &self.rewindable)
            .finish_non_exhaustive()
    }
}

impl Room<'_> {
    /// Every message there was, the system prompt apart, ending as the window does. The
    /// pixels of one the window has dropped are gone, so it can be shown again only without
    /// its images.
    pub fn transcript(&self) -> &[Message] {
        self.transcript
    }

    /// The positions the model has.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// Whether the model's cache can be cut back. If not, any change to the window has the
    /// model read all of it again.
    pub fn rewindable(&self) -> bool {
        self.rewindable
    }

    /// The positions the next round needs with `window`: the system prompt and the tools,
    /// the window, and the longest answer a round may write. It renders and tokenizes the
    /// whole.
    pub fn needed(&mut self, window: &[Entry]) -> Result<usize, Error> {
        (self.needed)(window)
    }
}

/// How a conversation is fitted to the context. An application gives an agent its own with
/// [`Agent::history`](crate::Agent::history); without one the oldest turns go
/// ([`DropOldest`]).
pub trait History {
    /// Changes `window` as the next round should see it, and says whether it did. Called
    /// before every round, in the middle of a turn too: a tool's result may be what no
    /// longer fits.
    ///
    /// What it leaves must fit, keep the turn in progress (the last user message and all
    /// after it; there, only the text of a tool's result may differ), and have each tool
    /// call followed by its results. If not, or on an error, the turn fails and the window
    /// is put back as it was.
    fn fit(&mut self, window: &mut Vec<Entry>, room: &mut Room<'_>) -> Result<bool, Error>;
}

/// Drops the oldest turns once the next round does not fit, until it takes no more than
/// `percent` of the context, so that the turns after are only added to it again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DropOldest {
    pub percent: usize,
}

impl Default for DropOldest {
    fn default() -> Self {
        DropOldest { percent: 65 }
    }
}

impl History for DropOldest {
    fn fit(&mut self, window: &mut Vec<Entry>, room: &mut Room<'_>) -> Result<bool, Error> {
        if room.needed(window)? <= room.positions() {
            return Ok(false);
        }
        let target = room.positions() * self.percent / 100;
        let mut dropped = false;
        // A turn is a user message and everything up to the next one; the last is in
        // progress and stays.
        while let Some(next) = window.iter().skip(1).position(|e| e.message.role == Role::User) {
            window.drain(..=next);
            dropped = true;
            if room.needed(window)? <= target {
                break;
            }
        }
        Ok(dropped)
    }
}

/// Whether `window` is one the model can be shown, `transcript` being all there was.
pub(crate) fn check(window: &[Entry], transcript: &[Message]) -> Result<(), Error> {
    let refuse = |what: &str| Err(Error::History(what.to_string()));
    // The turn in progress: the last user message and all after it.
    let user = |message: &Message| message.role == Role::User;
    let shown = &window[window.iter().rposition(|e| user(&e.message)).unwrap_or(0)..];
    let was = &transcript[transcript.iter().rposition(user).unwrap_or(0)..];
    let kept = |(a, b): (&Entry, &Message)| {
        let mut message = a.message.clone();
        if message.role == Role::Tool && b.role == Role::Tool {
            message.content = b.content.clone();
        }
        message == *b
    };
    if shown.len() != was.len() || !shown.iter().zip(was).all(kept) {
        return refuse("the turn in progress was changed by more than the text of a tool's result");
    }
    let parts = |message: &Message| match &message.content {
        Content::Parts(parts) => parts.iter().filter(|p| matches!(p, Part::Image | Part::Video)).count(),
        _ => 0,
    };
    if window.iter().any(|e| parts(&e.message) != e.media.len()) {
        return refuse("a message is shown without its images, or with more than it has");
    }
    let mut open = HashSet::new();
    for entry in window {
        let message = &entry.message;
        if message.role == Role::Tool {
            if !message.tool_call_id.as_ref().is_some_and(|id| open.remove(id)) {
                return refuse("a tool's result is shown without the call it answers");
            }
        } else if !open.is_empty() {
            return refuse("a tool call is shown without its result");
        }
        open.extend(message.tool_calls.iter().filter_map(|call| call.id.clone()));
    }
    match open.is_empty() {
        true => Ok(()),
        false => refuse("a tool call is shown without its result"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barz_gen::chat::ToolCall;

    fn said(role: Role, text: &str) -> Entry {
        Entry {
            message: Message::text(role, text),
            media: Vec::new(),
        }
    }

    fn call(id: &str) -> Entry {
        let mut entry = said(Role::Assistant, "");
        entry.message.tool_calls = vec![ToolCall {
            id: Some(id.into()),
            name: "look".into(),
            arguments: Some(serde_json::Map::new()),
        }];
        entry
    }

    fn result(id: &str, text: &str) -> Entry {
        let mut entry = said(Role::Tool, text);
        entry.message.tool_call_id = Some(id.into());
        entry
    }

    fn conversation() -> Vec<Entry> {
        vec![
            said(Role::User, "first"),
            call("a"),
            result("a", "found"),
            said(Role::Assistant, "done"),
            said(Role::User, "second"),
            call("b"),
            result("b", "a very long result"),
        ]
    }

    fn messages(entries: &[Entry]) -> Vec<Message> {
        entries.iter().map(|e| e.message.clone()).collect()
    }

    /// A room where every byte of text needs a position.
    fn fit(history: &mut dyn History, window: &mut Vec<Entry>, positions: usize) -> bool {
        let transcript = messages(window);
        let mut needed = |window: &[Entry]| {
            Ok(window
                .iter()
                .map(|e| match &e.message.content {
                    Content::Text(text) => text.len(),
                    _ => 0,
                })
                .sum())
        };
        let mut room = Room {
            transcript: &transcript,
            positions,
            rewindable: true,
            needed: &mut needed,
        };
        history.fit(window, &mut room).unwrap()
    }

    #[test]
    fn the_oldest_turns_go_only_when_the_next_round_does_not_fit() {
        let mut window = conversation();
        assert!(!fit(&mut DropOldest::default(), &mut window, 100));
        assert_eq!(window.len(), 7);
        assert!(fit(&mut DropOldest::default(), &mut window, 30));
        assert_eq!(window.len(), 3, "the first turn went whole");
        check(&window, &messages(&conversation())).unwrap();
        // Nothing older is left to drop: the turn in progress stays, and does not fit.
        assert!(!fit(&mut DropOldest::default(), &mut window, 10));
        assert_eq!(window.len(), 3);
    }

    #[test]
    fn a_window_that_makes_no_sense_is_refused() {
        let all = conversation();
        let transcript = messages(&all);
        let refused = |change: &dyn Fn(&mut Vec<Entry>)| {
            let mut window = all.clone();
            change(&mut window);
            check(&window, &transcript).is_err()
        };
        check(&all, &transcript).unwrap();
        // The text of a result may be changed, in the turn in progress too, and past
        // messages may be left out or written anew.
        assert!(!refused(&|w| w[6] = result("b", "short")));
        assert!(!refused(&|w| {
            w.splice(0..4, [said(Role::User, "a summary"), said(Role::Assistant, "ok")]);
        }));
        assert!(refused(&|w| w.clear()));
        assert!(refused(&|w| w[0].message.content = Content::Parts(vec![Part::Image])));
        assert!(refused(&|w| w.truncate(4)), "the turn in progress left out");
        assert!(refused(&|w| w[4] = said(Role::User, "another question")));
        assert!(refused(&|w| drop(w.pop())), "a call without its result");
        assert!(refused(&|w| drop(w.remove(2))), "a past call without its result");
        assert!(refused(&|w| drop(w.remove(1))), "a past result without its call");
        assert!(refused(&|w| w[6] = result("a", "of another call")));
    }
}
