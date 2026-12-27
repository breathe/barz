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

use crate::retrieval::Expiry;
use crate::{Error, Media};
use barz_gen::chat::{Content, Message, Part, Role};
use std::collections::HashSet;

/// A message and what it shows, in the order of its image and video parts.
#[derive(Debug, Clone)]
pub struct Entry {
    pub message: Message,
    pub media: Vec<Media>,
    /// When [`Part::Ephemeral`] parts on this entry expire from the window (bound to the
    /// turn that supplied them).
    pub expiry: Expiry,
}

impl Entry {
    /// An entry for `message` and `media` with default [`Expiry::WhenFull`].
    pub fn new(message: Message, media: Vec<Media>) -> Self {
        Entry {
            message,
            media,
            expiry: Expiry::default(),
        }
    }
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
/// [`Agent::history`](crate::Agent::history); without one the model family's is taken
/// ([`Format::history`](crate::Format::history)): [`ShortenResults`] for Qwen4 while it thinks,
/// [`DropOldest`] otherwise.
///
/// When a retriever uses [`Expiry::WhenFull`](crate::retrieval::Expiry::WhenFull), past
/// turns' [`Part::Ephemeral`] passages stay in `window` while the conversation fits;
/// dropping them first with [`drop_ephemeral`] is the cheapest way to free space when it
/// overflows. If a custom strategy leaves an overflowing window with past ephemeral passages
/// still present, the agent drops them as a fallback (without a 65% hysteresis target, so
/// near the limit such a strategy may rebuild on every turn).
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

/// Removes every [`Part::Ephemeral`] part from messages before the turn in progress (the
/// last user message and all after it). Returns whether any part was removed.
///
/// When a retriever uses [`Expiry::WhenFull`](crate::retrieval::Expiry::WhenFull), past
/// turns' ephemeral passages stay in the window while the conversation fits; dropping them
/// first is the cheapest way for a [`History`] to free space when it overflows.
pub fn drop_ephemeral(window: &mut [Entry]) -> bool {
    drop_ephemeral_where(window, |_| true)
}

/// Removes [`Part::Ephemeral`] parts from past turns whose supplying turn chose
/// [`Expiry::NextTurn`].
pub(crate) fn drop_next_turn_ephemeral(window: &mut [Entry]) -> bool {
    drop_ephemeral_where(window, |entry| entry.expiry == Expiry::NextTurn)
}

fn drop_ephemeral_where(window: &mut [Entry], mut predicate: impl FnMut(&Entry) -> bool) -> bool {
    let in_progress = window.iter().rposition(|e| e.message.role == Role::User).unwrap_or(0);
    let mut dropped = false;
    for entry in &mut window[..in_progress] {
        if !predicate(entry) {
            continue;
        }
        if let Content::Parts(parts) = &mut entry.message.content {
            let before = parts.len();
            parts.retain(|p| !matches!(p, Part::Ephemeral(_)));
            dropped |= parts.len() < before;
        }
    }
    dropped
}

/// Drops the oldest turns once the next round does not fit, until it takes no more than
/// `percent` of the context, so that the turns after are only added to it again. Past
/// turns' ephemeral passages that were kept ([`Expiry::WhenFull`]) are dropped first.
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
        let dropped = drop_ephemeral(window);
        if dropped && room.needed(window)? <= target {
            return Ok(true);
        }
        Ok(drop_turns(window, room, target)? || dropped)
    }
}

/// Drops the oldest turns until the next round needs no more than `target`; whether any was.
fn drop_turns(window: &mut Vec<Entry>, room: &mut Room<'_>, target: usize) -> Result<bool, Error> {
    let mut dropped = false;
    // A turn is a user message and everything up to the next one; the last is in progress and
    // stays.
    while let Some(next) = window.iter().skip(1).position(|e| e.message.role == Role::User) {
        window.drain(..=next);
        dropped = true;
        if room.needed(window)? <= target {
            break;
        }
    }
    Ok(dropped)
}

/// What [`ShortenResults`] leaves of a tool's result.
pub const REMOVED: &str = "[The rest of this result was removed to save space. Call the tool again if it is needed.]";

/// Once the next round does not fit, puts [`REMOVED`] for the long tool results of turns that
/// are over, the oldest first, and only then drops turns as [`DropOldest`] does, until the
/// round takes no more than `percent` of the context. What was said early is kept for longer.
///
/// For tools that can be called again, and a model that does so when it should: Qwen4 while it
/// thinks, whose default this is. Without thinking it at times makes up what it no longer sees, and Gemma 4 E2B
/// answers from another result (docs/decisions.md, 2026-12-21 and 2026-12-22).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortenResults {
    pub percent: usize,
}

impl ShortenResults {
    /// A result of no more bytes than this stays: it would give back little.
    const LONG: usize = 400;
}

impl Default for ShortenResults {
    fn default() -> Self {
        ShortenResults { percent: 65 }
    }
}

impl History for ShortenResults {
    fn fit(&mut self, window: &mut Vec<Entry>, room: &mut Room<'_>) -> Result<bool, Error> {
        if room.needed(window)? <= room.positions() {
            return Ok(false);
        }
        let target = room.positions() * self.percent / 100;
        let dropped = drop_ephemeral(window);
        if dropped && room.needed(window)? <= target {
            return Ok(true);
        }
        let in_progress = window.iter().rposition(|e| e.message.role == Role::User).unwrap_or(0);
        let mut shortened = dropped;
        for i in 0..in_progress {
            let message = &mut window[i].message;
            match &mut message.content {
                Content::Text(text) if message.role == Role::Tool && text.len() > Self::LONG => *text = REMOVED.into(),
                _ => continue,
            }
            shortened = true;
            if room.needed(window)? <= target {
                return Ok(true);
            }
        }
        Ok(drop_turns(window, room, target)? || shortened)
    }
}

/// Whether `window` is one the model can be shown, `transcript` being all there was and
/// `before` the window the strategy was given.
pub(crate) fn check(window: &[Entry], before: &[Entry], transcript: &[Message]) -> Result<(), Error> {
    let refuse = |what: &str| Err(Error::History(what.to_string()));
    // The turn in progress: the last user message and all after it.
    let user = |message: &Message| message.role == Role::User;
    let in_progress = |window: &[Entry]| window.iter().rposition(|e| user(&e.message)).unwrap_or(0);
    let shown = &window[in_progress(window)..];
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
    // The transcript holds no pixels: which they were, the window before says.
    let media = |turn: &[Entry]| turn.iter().flat_map(|e| e.media.clone()).collect::<Vec<_>>();
    let (shows, given) = (media(shown), media(&before[in_progress(before)..]));
    if shows.len() != given.len() || !shows.iter().zip(&given).all(|(a, b)| a.is(b)) {
        return refuse("the turn in progress shows other images than it was given");
    }
    let matches = |entry: &Entry| {
        let parts: &[Part] = match &entry.message.content {
            Content::Parts(parts) => parts,
            _ => &[],
        };
        let shows = parts
            .iter()
            .filter(|p| matches!(p, Part::Image | Part::Video | Part::Audio));
        shows.eq(entry.media.iter().map(Media::part).collect::<Vec<_>>().iter())
    };
    if !window.iter().all(matches) {
        return refuse("a message's media are not those its parts name, in their order");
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
        for call in &message.tool_calls {
            if !call.id.clone().is_some_and(|id| open.insert(id)) {
                return refuse("a tool call is shown without an id, or with another's");
            }
        }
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
        Entry::new(Message::text(role, text), Vec::new())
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
        check(&window, &conversation(), &messages(&conversation())).unwrap();
        // Nothing older is left to drop: the turn in progress stays, and does not fit.
        assert!(!fit(&mut DropOldest::default(), &mut window, 10));
        assert_eq!(window.len(), 3);
    }

    #[test]
    fn long_results_are_shortened_before_any_turn_goes() {
        let long = |c: &str| c.repeat(1000);
        let all = vec![
            said(Role::User, "my name is Ada"),
            call("a"),
            result("a", &long("a")),
            said(Role::User, "second"),
            call("b"),
            result("b", "a short one"),
            call("c"),
            result("c", &long("c")),
            said(Role::User, "third"),
            call("d"),
            result("d", &long("d")),
        ];
        let text = |window: &[Entry], i: usize| match &window[i].message.content {
            Content::Text(text) => text.clone(),
            other => panic!("{other:?}"),
        };
        let fitted = |percent, positions| {
            let mut window = all.clone();
            let changed = fit(&mut ShortenResults { percent }, &mut window, positions);
            check(&window, &all, &messages(&all)).unwrap();
            (changed, window)
        };
        // 3,036 bytes in all.
        let (changed, window) = fitted(65, 3036);
        assert!(!changed && window.len() == 11);
        // The oldest is enough for 90% of the context, and the rest is as it was.
        let (changed, window) = fitted(90, 3035);
        assert!(changed && window.len() == 11);
        assert_eq!((text(&window, 2), text(&window, 7)), (REMOVED.into(), long("c")));
        // Both older ones for 65%, the short one and the turn in progress as they were.
        let (_, window) = fitted(65, 3035);
        assert_eq!(window.len(), 11);
        assert_eq!((text(&window, 2), text(&window, 7)), (REMOVED.into(), REMOVED.into()));
        assert_eq!((text(&window, 5), text(&window, 10)), ("a short one".into(), long("d")));
        // With nothing left to shorten the turns go, as they do by default.
        let (_, window) = fitted(65, 1500);
        assert_eq!((window.len(), text(&window, 2)), (3, long("d")));
    }

    #[test]
    fn a_window_that_makes_no_sense_is_refused() {
        let all = conversation();
        let transcript = messages(&all);
        let refused = |change: &dyn Fn(&mut Vec<Entry>)| {
            let mut window = all.clone();
            change(&mut window);
            check(&window, &all, &transcript).is_err()
        };
        check(&all, &all, &transcript).unwrap();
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
        // Of past calls too: one without an id nothing can answer, nor two of one id each.
        assert!(refused(&|w| {
            w[1].message.tool_calls[0].id = None;
            w.remove(2);
        }));
        assert!(refused(&|w| {
            let again = w[1].message.tool_calls[0].clone();
            w[1].message.tool_calls.push(again);
        }));
    }

    #[test]
    fn the_photos_of_the_turn_in_progress_are_the_ones_it_was_given() {
        let photo = |shade: u8| Media::Image(crate::Image::from_rgb(&[shade; 3], 1, 1).unwrap());
        let video = || {
            Media::Video(crate::Video {
                frames: Vec::new(),
                seconds: Vec::new(),
            })
        };
        let turn = |parts: Vec<Part>, media: Vec<Media>| {
            let mut entry = said(Role::User, "");
            entry.message.content = Content::Parts(parts);
            entry.media = media;
            entry
        };
        let two = || vec![Part::Image, Part::Image];
        let all = vec![
            turn(two(), vec![photo(1), photo(2)]),
            turn(two(), vec![photo(3), photo(4)]),
        ];
        let transcript = messages(&all);
        let refused = |change: &dyn Fn(&mut Vec<Entry>)| {
            let mut window = all.clone();
            change(&mut window);
            check(&window, &all, &transcript).is_err()
        };
        assert!(!refused(&|_| ()));
        assert!(
            !refused(&|w| w[0].media[0] = photo(9)),
            "a past turn may be written anew"
        );
        assert!(
            refused(&|w| w[0].media[0] = video()),
            "but not a photo shown as a video"
        );
        assert!(refused(&|w| w[1].media[0] = photo(3)), "one like it is not the one");
        assert!(refused(&|w| w[1].media.swap(0, 1)));
        assert!(refused(&|w| w[1].media[0] = video()));
    }

    #[test]
    fn shorten_results_drops_past_ephemeral_passages_before_shortening_tool_results() {
        let mut u1 = said(Role::User, "");
        u1.message.content = Content::Parts(vec![Part::Text("first".into()), Part::Ephemeral("e".repeat(800))]);
        let mut window = vec![
            u1,
            call("1"),
            result("1", &"r".repeat(500)),
            said(Role::Assistant, "ok"),
            said(Role::User, "second"),
        ];
        let transcript = messages(&window);
        let before = window.clone();
        let mut needed = |w: &[Entry]| {
            Ok(w.iter()
                .map(|e| match &e.message.content {
                    Content::Text(t) => t.len(),
                    Content::Parts(parts) => parts
                        .iter()
                        .map(|p| match p {
                            Part::Text(t) | Part::Ephemeral(t) => t.len(),
                            _ => 0,
                        })
                        .sum(),
                    Content::None => 0,
                })
                .sum::<usize>())
        };
        let mut room = Room {
            transcript: &transcript,
            positions: 1000,
            rewindable: false,
            needed: &mut needed,
        };
        assert!(ShortenResults::default().fit(&mut window, &mut room).unwrap());
        check(&window, &before, &transcript).unwrap();
        // Dropping the 800-byte ephemeral passage alone reached <= 650 (65%), so the
        // 500-byte tool result stayed intact.
        assert_eq!(
            window[0].message.content,
            Content::Parts(vec![Part::Text("first".into())])
        );
        assert_eq!(window[2].message.content, Content::Text("r".repeat(500)));
    }
}
