//! Retrieval (RAG) through ephemeral transcript parts.
//!
//! An application gives an agent a [`Retriever`] ([`Agent::retriever`](crate::Agent::retriever)).
//! Before each user turn, the retriever returns passages for the user's message; they are
//! attached to that message as [`Part::Ephemeral`](barz_gen::chat::Part::Ephemeral) parts,
//! rendered last so the cache prefix before them stays intact, kept verbatim in the
//! transcript, and dropped from the window according to [`Retriever::expiry`].
//!
//! Dropping a passage from the window removes that passage from later prompts; it is **not**
//! access revocation, because earlier model replies may already have repeated information
//! from the passage (and remain in the window), and [`Agent::transcript`](crate::Agent::transcript)
//! keeps every message verbatim.

use barz_gen::chat::Message;

/// When past turns' retrieved passages are dropped from the model's window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Expiry {
    /// Drop past turns' passages before the next user turn, on every cache (the default).
    ///
    /// Gives the same semantics on every model family. On a cache that can be cut back
    /// (Gemma 4), dropping them rebuilds only the tail of the cache; on one that cannot
    /// (Qwen4), it reads the conversation again (about 5 s at ~3.8k tokens on Qwen4-35B-A3B
    /// on MLX, against ~0.08 s without a rebuild).
    #[default]
    NextTurn,
    /// Keep past turns' passages in the window while the conversation fits, and drop them
    /// first when it overflows (against the history strategy's target).
    ///
    /// Avoids rebuilding a non-rewindable cache on every retrieval turn (~0.08 s against
    /// ~5 s on Qwen4 MLX at ~3.8k tokens), at the cost that a passage the retriever no
    /// longer returns remains visible to the model until the context overflows. Choose this
    /// only for passages that stay valid across turns.
    WhenFull,
}

/// Supplies retrieved context passages for each user turn.
///
/// `transcript` holds every message so far verbatim, including any
/// [`Part::Ephemeral`](barz_gen::chat::Part::Ephemeral) parts attached to earlier turns; a
/// retriever that reads past messages should ignore those parts if it does not want old
/// passages reintroduced.
///
/// Passages containing any control or media token piece that the model family's tokenizer
/// recognises directly (such as `<|turn>`, `<|im_end|>`, `<|image|>`, or `<|video_pad|>`)
/// are refused before entering the conversation so retrieved documents cannot alter turn
/// structure or inject media placeholders.
pub trait Retriever {
    /// Returns passages relevant to `query`, or an empty list for none. Non-empty passages
    /// are attached to the user's message as ephemeral parts.
    fn retrieve(&mut self, query: &str, transcript: &[Message]) -> Result<Vec<String>, String>;

    /// When past turns' passages are dropped from the window. Defaults to
    /// [`Expiry::NextTurn`] so the same application behaves the same on every model family;
    /// override with [`Expiry::WhenFull`] for passages that stay valid across turns when you
    /// want to avoid the full-conversation rebuild (~5 s vs ~0.08 s at ~3.8k tokens on Qwen4
    /// MLX) on a non-rewindable cache.
    fn expiry(&self) -> Expiry {
        Expiry::NextTurn
    }
}
