//! The seam generation drives: a causal language model on some runtime, with one sequence's
//! KV cache.
//!
//! Causal: the output at each position depends only on the tokens at and before it. That is
//! what lets a cache be appended to (earlier entries never change), cut back to any position
//! (nothing earlier depended on what goes), and asked for the next token's logits given all
//! before it. Models that are not causal (bidirectional encoders, embedding models) cannot
//! reuse a cache this way and get a trait of their own.
//!
//! A `CausalLm` is a model loaded on a runtime, with the state of one sequence: the tokens
//! its cache holds, at positions `0..position()`. What it takes to run the model (embedders,
//! masks, chunked prefill, cache buffers) stays inside it. What the model means (its chat
//! format, stop tokens, image placement) does not belong here: that is the model family's.
//!
//! The contract, shaped by what LiteRT-LM bundles and transformers both offer:
//!
//! - `prefill` appends tokens to the cache and yields no logits (a bundle's prefill
//!   signatures have none);
//! - `decode` appends one token and yields the logits for the token after it;
//! - `truncate` forgets every position from some point on. Positions are absolute (RoPE),
//!   so a cache can be cut back but never shifted.
//!
//! So getting the logits after a run of tokens is: prefill all but the last, decode the last.
//! [`crate::session::Session`] does that bookkeeping.

use crate::constraint::Allowed;
use crate::sampler::{self, Sampler};
use crate::tokenizer::TokenId;
use std::fmt;
use std::sync::Arc;

/// One position's input: a token, a vision soft-token embedding (which attends
/// bidirectionally inside its image span on models with `use_bidirectional_attention ==
/// "vision"`, with its optional 2D place in the image for Qwen4), or a causal soft-token
/// embedding (such as Gemma 4 audio, which attends strictly causally). Embeddings compare by
/// value, so a session's cache planning sees the same media as the same rows.
#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    Token(TokenId),
    Embedding(Arc<[f32]>, Option<Place>),
    CausalEmbedding(Arc<[f32]>),
}

/// Where an embedding is in the image it is of: its row and column among the image's
/// embeddings, which are given in reading order, (0, 0) beginning an image; and the token
/// that stands for one such in a text (Qwen4's `<|image_pad|>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub token: TokenId,
    pub row: u32,
    pub column: u32,
}

impl Input {
    /// Each of `tokens` as an input.
    pub fn tokens(tokens: &[TokenId]) -> Vec<Input> {
        tokens.iter().map(|&t| Input::Token(t)).collect()
    }

    /// The token, if this is one.
    pub fn token(&self) -> Option<TokenId> {
        match self {
            Input::Token(t) => Some(*t),
            Input::Embedding(..) | Input::CausalEmbedding(..) => None,
        }
    }
}

impl From<TokenId> for Input {
    fn from(token: TokenId) -> Self {
        Input::Token(token)
    }
}

/// What went wrong running a causal LM.
#[derive(Debug)]
pub enum Error {
    /// The runtime failed.
    Runtime(Box<dyn std::error::Error + Send + Sync>),
    /// More positions than the cache has.
    ContextFull { needed: usize, max: usize },
    /// A request that does not fit: truncating past the position, an id past the vocabulary.
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Runtime(e) => write!(f, "causal LM: {e}"),
            Error::ContextFull { needed, max } => {
                write!(f, "the context holds {max} positions; {needed} are needed")
            }
            Error::Invalid(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// A cache saved by [`CausalLm::save`]: what the causal LM that made it reads back.
pub struct Saved(pub Box<dyn std::any::Any>);

impl std::fmt::Debug for Saved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Saved")
    }
}

/// How a token is to be chosen from logits: by `sampler`, with `draw` (a number uniform in
/// [0, 1), `SamplerState::draw`), from among the tokens `allowed`.
#[derive(Debug, Clone, Copy)]
pub struct Choice<'a> {
    pub sampler: &'a Sampler,
    pub draw: f64,
    pub allowed: Allowed<'a>,
}

impl Choice<'_> {
    /// The token chosen from `logits`, here, on the CPU: what every runtime's choice is
    /// measured against.
    pub fn of(&self, logits: &[f32]) -> TokenId {
        match self.allowed {
            Allowed::Any => sampler::choose(self.sampler, logits, self.draw),
            Allowed::Only([only]) => *only,
            Allowed::Only(allowed) => sampler::choose_among(self.sampler, logits, self.draw, allowed),
            Allowed::AllBut(banned) => sampler::choose_without(self.sampler, logits, self.draw, banned),
        }
    }
}

/// One sequence's KV cache on a runtime.
pub trait CausalLm {
    /// The positions the cache holds at most.
    fn max_positions(&self) -> usize;

    /// The size of the logits `decode` returns.
    fn vocab_size(&self) -> usize;

    /// The number of positions the cache holds now, which is the position of the next token.
    fn position(&self) -> usize;

    /// Forgets every position from `position` on. Fails past [`CausalLm::position`]. On a
    /// cache that cannot be cut back, `0` clears both the live cache and any checkpoint,
    /// `self.position()` preserves any checkpoint, and the position reported by
    /// [`CausalLm::checkpoint_position`] restores and consumes that checkpoint.
    fn truncate(&mut self, position: usize) -> Result<()>;

    /// Whether the cache can be cut back to any earlier position. One that cannot (a model
    /// with a state of fixed size, which each position overwrites) can only be emptied,
    /// `truncate(0)`, cut back to its saved checkpoint, or left as it is: a sequence that
    /// parts from what it holds is then run again from its start or from its checkpoint.
    fn rewindable(&self) -> bool {
        true
    }

    /// Shortens a planned reusable prefix length `keep` (`<= self.position()`) when keeping
    /// `keep` inputs would split an atomic multi-token block (such as a bidirectional vision
    /// embedding run) in either the cached sequence or `wanted`. Runs before any cache
    /// mutation. Default: `keep` unchanged.
    fn safe_prefix(&self, wanted: &[Input], keep: usize) -> usize {
        let _ = wanted;
        keep
    }

    /// Whether remembering one cache checkpoint via [`CausalLm::checkpoint`] is cheap and
    /// supported. Non-rewindable runtimes whose save is a cheap reference clone (Qwen4 on
    /// MLX) return `true`; rewindable caches and copy-based drivers stay `false`.
    fn can_checkpoint(&self) -> bool {
        false
    }

    /// Remembers the current cache as the lone checkpoint, replacing any earlier one (dropped
    /// first), if [`CausalLm::can_checkpoint`] is true and the cache is non-empty. Returns
    /// whether a checkpoint was stored.
    fn checkpoint(&mut self) -> Result<bool> {
        Ok(false)
    }

    /// The position of the currently held checkpoint, if any.
    fn checkpoint_position(&self) -> Option<usize> {
        None
    }

    /// The cache as it is, saved whole, to be put back later ([`CausalLm::restore`]) after
    /// something else has used it: how a cache that cannot be cut back gives way to a
    /// question on the side and takes its sequence up again, and how one that can spares
    /// itself running its sequence again after. None for a cache that keeps no such thing
    /// (the default): one that can be cut back is then run on from what it shares.
    fn save(&mut self) -> Result<Option<Saved>> {
        Ok(None)
    }

    /// Puts back a cache this causal LM saved: it then holds exactly what it held, to the
    /// bit. Fails for one that is not its own.
    fn restore(&mut self, _saved: &Saved) -> Result<()> {
        Err(Error::Invalid("this causal LM saves no cache".into()))
    }

    /// Appends `tokens` to the cache. No logits.
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()>;

    /// Appends `token` and returns the logits for the token after it, valid until the next
    /// call on this causal LM.
    fn decode(&mut self, token: TokenId) -> Result<&[f32]>;

    /// Appends `token` and returns the token after it, chosen as `choice` says. What
    /// [`CausalLm::decode`] and [`Choice::of`] its logits give (the default), which a
    /// runtime may do where the logits are, sparing their way back: then the same token but
    /// where two are as likely to the last bit, its arithmetic not being this one's.
    fn decode_choosing(&mut self, token: TokenId, choice: &Choice<'_>) -> Result<TokenId> {
        Ok(choice.of(self.decode(token)?))
    }

    /// Appends `inputs` to the cache, as [`CausalLm::prefill`] does tokens. A model that takes
    /// only tokens refuses embeddings (the default).
    fn prefill_inputs(&mut self, inputs: &[Input]) -> Result<()> {
        let tokens = only_tokens(inputs)?;
        self.prefill(&tokens)
    }

    /// Appends `input` and returns the logits for the token after it, as
    /// [`CausalLm::decode`] does a token. A model that takes only tokens refuses an embedding
    /// (the default).
    fn decode_input(&mut self, input: &Input) -> Result<&[f32]> {
        let token = only_tokens(std::slice::from_ref(input))?[0];
        self.decode(token)
    }
}

/// A causal LM owned through a pointer, whichever runtime's it is. Every method is passed on,
/// those with a default too: one left out would act as its default, in silence.
impl<M: CausalLm + ?Sized> CausalLm for Box<M> {
    fn max_positions(&self) -> usize {
        (**self).max_positions()
    }

    fn vocab_size(&self) -> usize {
        (**self).vocab_size()
    }

    fn position(&self) -> usize {
        (**self).position()
    }

    fn truncate(&mut self, position: usize) -> Result<()> {
        (**self).truncate(position)
    }

    fn rewindable(&self) -> bool {
        (**self).rewindable()
    }

    fn safe_prefix(&self, wanted: &[Input], keep: usize) -> usize {
        (**self).safe_prefix(wanted, keep)
    }

    fn can_checkpoint(&self) -> bool {
        (**self).can_checkpoint()
    }

    fn checkpoint(&mut self) -> Result<bool> {
        (**self).checkpoint()
    }

    fn checkpoint_position(&self) -> Option<usize> {
        (**self).checkpoint_position()
    }

    fn save(&mut self) -> Result<Option<Saved>> {
        (**self).save()
    }

    fn restore(&mut self, saved: &Saved) -> Result<()> {
        (**self).restore(saved)
    }

    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        (**self).prefill(tokens)
    }

    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        (**self).decode(token)
    }

    fn decode_choosing(&mut self, token: TokenId, choice: &Choice<'_>) -> Result<TokenId> {
        (**self).decode_choosing(token, choice)
    }

    fn prefill_inputs(&mut self, inputs: &[Input]) -> Result<()> {
        (**self).prefill_inputs(inputs)
    }

    fn decode_input(&mut self, input: &Input) -> Result<&[f32]> {
        (**self).decode_input(input)
    }
}

impl fmt::Debug for dyn CausalLm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CausalLm")
            .field("position", &self.position())
            .field("max_positions", &self.max_positions())
            .finish()
    }
}

/// A causal LM that shows what it computed on the way to the logits: named stages, each the
/// values it holds for the token last decoded. Two implementations of one model name the
/// stages they share alike, so where their logits differ the stages say from where
/// ([`crate::lockstep::lockstep_stages`]).
///
/// The names a model family's implementations use, in the order the model computes them:
/// `embedding` (the token's), `per_layer_embedding` (Gemma 4's per-layer inputs), then
/// `key.L` and `value.L` for each layer `L` that keeps a cache, which are that layer's
/// reading of everything computed below it.
pub trait Stages: CausalLm {
    /// The stages this can show, in the order the model computes them.
    fn stages(&self) -> Vec<String>;

    /// `stage`'s values for the token last decoded. Fails for a stage it does not name, or
    /// when the last input was not given by [`CausalLm::decode`].
    fn stage(&mut self, stage: &str) -> Result<Vec<f32>>;
}

/// `inputs` as tokens, or an error for a model that takes only tokens.
fn only_tokens(inputs: &[Input]) -> Result<Vec<TokenId>> {
    inputs
        .iter()
        .map(|i| {
            i.token()
                .ok_or_else(|| Error::Invalid("this model takes token ids only, not embeddings".into()))
        })
        .collect()
}
