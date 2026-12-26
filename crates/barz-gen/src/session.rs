//! A causal LM with the record of what its cache holds, kept in step: give it the whole
//! sequence of inputs (tokens, and embeddings such as an image's) you want the model to have seen, and it keeps what the cache already shares with
//! that sequence, rewinds the rest, and runs only what is new ([`crate::context::plan`]).
//! Generation is then the same loop for every runtime and every model.

use crate::causal_lm::{CausalLm, Choice, Error, Input, Result};
use crate::constraint::{Allowed, Constraint, Unconstrained};
use crate::context::{Plan, plan};
use crate::sampler::SamplerState;
use crate::tokenizer::TokenId;

/// A causal LM and the inputs its cache holds, `inputs()[i]` at position `i`.
#[derive(Debug)]
pub struct Session<M> {
    lm: M,
    inputs: Vec<Input>,
    /// The logits after `inputs`, when the last call produced them.
    logits: Option<Vec<f32>>,
    /// What the last feed did: the inputs it kept, rewound and ran.
    last_plan: Option<Plan>,
    /// Set when a cache reset after an error failed; no feed or aside proceeds until a
    /// subsequent `truncate(0)` succeeds.
    poisoned: bool,
}

/// Why generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// It produced one of the stop tokens (included in the output).
    Token(TokenId),
    /// It produced the most tokens it was allowed.
    Length,
    /// The callback asked to stop.
    Callback,
}

impl<M: CausalLm> Session<M> {
    /// A session on a causal LM, its cache emptied.
    pub fn new(mut lm: M) -> Result<Self> {
        lm.truncate(0)?;
        Ok(Session {
            lm,
            inputs: Vec::new(),
            logits: None,
            last_plan: None,
            poisoned: false,
        })
    }

    /// Ensures the cache is healthy before any fast path or save: if an earlier reset failed,
    /// clears all session metadata and retries `truncate(0)` until it succeeds.
    fn ensure_healthy(&mut self) -> Result<()> {
        if self.poisoned {
            self.inputs.clear();
            self.logits = None;
            self.last_plan = None;
            self.lm.truncate(0)?;
            self.poisoned = false;
        }
        Ok(())
    }

    /// Clears session metadata and empties the cache after an error past the first mutation.
    /// If `truncate(0)` fails too, marks the session poisoned so the next call retries it
    /// before reusing the model.
    fn reset_after_error(&mut self) {
        self.inputs.clear();
        self.logits = None;
        self.last_plan = None;
        self.poisoned = self.lm.truncate(0).is_err();
    }

    /// The inputs the cache holds.
    pub fn inputs(&self) -> &[Input] {
        &self.inputs
    }

    pub fn lm(&self) -> &M {
        &self.lm
    }

    /// The causal LM back, its cache as the session left it.
    pub fn into_lm(self) -> M {
        self.lm
    }

    /// What the last [`Session::feed`] (or the feed of [`Session::generate`]) did with the
    /// cache: how many inputs it kept, rewound and ran.
    pub fn last_plan(&self) -> Option<&Plan> {
        self.last_plan.as_ref()
    }

    /// Brings the cache to hold exactly `wanted`, running only what it does not already share
    /// with it, and returns the logits for the token after `wanted`. `wanted` must not be
    /// empty.
    pub fn feed(&mut self, wanted: &[Input]) -> Result<&[f32]> {
        self.feed_saving(wanted, None)
    }

    /// [`Session::feed`], and on a non-rewindable model with [`CausalLm::can_checkpoint`],
    /// asks the model to remember a single checkpoint at `checkpoint_at` (`0 < at <
    /// wanted.len()`) before continuing through the rest of `wanted`. A later feed that parts
    /// from the cache after that point restores the checkpoint instead of rebuilding from 0.
    pub fn feed_saving(&mut self, wanted: &[Input], checkpoint_at: Option<usize>) -> Result<&[f32]> {
        self.ensure_healthy()?;
        if wanted.is_empty() {
            return Err(Error::Invalid("nothing to feed".into()));
        }
        if wanted.len() > self.lm.max_positions() {
            return Err(Error::ContextFull {
                needed: wanted.len(),
                max: self.lm.max_positions(),
            });
        }
        if self.logits.is_some() && self.inputs == wanted {
            return Ok(self.logits.as_deref().expect("checked"));
        }
        let raw = plan(&self.inputs, wanted);
        let mut p = raw;
        // Rewinding a rewindable cache down to a single shared token (typically `<bos>`) saves
        // only one position while exposing quantized models (e.g. Gemma 4 12B 8-bit) to
        // batch-size KV drift at position 0 (docs/decisions.md); replay from 0 instead.
        if p.rewind > 0 && p.keep == 1 && self.lm.rewindable() {
            p = Plan {
                keep: 0,
                rewind: self.inputs.len(),
                prefill: wanted.len(),
            };
        }
        // A cache that cannot be cut back either restores its checkpoint (if it lies within
        // the common prefix and leaves at least one input to decode) or empties to 0.
        if p.rewind > 0 && !self.lm.rewindable() {
            let keep = self
                .lm
                .checkpoint_position()
                .filter(|&k| k > 0 && k <= raw.keep && k < wanted.len())
                .unwrap_or(0);
            p = Plan {
                keep,
                rewind: self.inputs.len() - keep,
                prefill: wanted.len() - keep,
            };
        }
        self.last_plan = None;
        self.logits = None;
        let run = (|| -> Result<Vec<f32>> {
            self.lm.truncate(p.keep)?;
            self.inputs.truncate(p.keep);
            if let Some(at) = checkpoint_at
                && !self.lm.rewindable()
                && self.lm.can_checkpoint()
                && at > 0
                && at < wanted.len()
                && at >= self.inputs.len()
            {
                if at > self.inputs.len() {
                    self.lm.prefill_inputs(&wanted[self.inputs.len()..at])?;
                    self.inputs.extend_from_slice(&wanted[self.inputs.len()..at]);
                }
                self.lm.checkpoint()?;
            }
            // Prefill all remaining inputs but the last; decode the last for its logits.
            let last_index = wanted.len() - 1;
            if last_index > self.inputs.len() {
                self.lm.prefill_inputs(&wanted[self.inputs.len()..last_index])?;
                self.inputs.extend_from_slice(&wanted[self.inputs.len()..last_index]);
            }
            let logits = self.lm.decode_input(&wanted[last_index])?.to_vec();
            self.inputs.push(wanted[last_index].clone());
            Ok(logits)
        })();
        match run {
            Ok(logits) => {
                self.last_plan = Some(p);
                Ok(self.logits.insert(logits))
            }
            Err(e) => {
                self.reset_after_error();
                Err(e)
            }
        }
    }

    /// Runs `aside` with the session, for a sequence apart from the one it holds (a question
    /// on the side), and has the session hold its own again after. A cache that can be saved
    /// is saved before and put back, to the bit, so the sequence goes on as if nothing had
    /// come between; one that cannot is left holding what `aside` ran, and the next feed
    /// runs what the two do not share.
    pub fn aside<T>(&mut self, aside: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.ensure_healthy()?;
        let Some(saved) = self.lm.save()? else {
            return aside(self);
        };
        let held = (self.inputs.clone(), self.logits.clone(), self.last_plan);
        let result = aside(self);
        // Put back whether or not it failed: the sequence is not the side question's to lose.
        if let Err(e) = self.lm.restore(&saved) {
            self.reset_after_error();
            return Err(e);
        }
        (self.inputs, self.logits, self.last_plan) = held;
        self.poisoned = false;
        result
    }

    /// Feeds `prompt`, then generates up to `max_tokens`, stopping at any of `stop`. Each
    /// token is passed to `on_token`, which returns false to stop. Returns the generated
    /// tokens and why it stopped; the cache then holds the prompt and all of them.
    pub fn generate(
        &mut self,
        prompt: &[Input],
        max_tokens: usize,
        stop: &[TokenId],
        sampler: &mut SamplerState,
        on_token: impl FnMut(TokenId) -> bool,
    ) -> Result<(Vec<TokenId>, Stop)> {
        self.generate_with(prompt, max_tokens, stop, sampler, &mut Unconstrained, on_token)
    }

    /// [`Session::generate`], each token sampled from among those `constraint` allows (a
    /// lone allowed token taken as it is), and `constraint` told each token chosen.
    pub fn generate_with(
        &mut self,
        prompt: &[Input],
        max_tokens: usize,
        stop: &[TokenId],
        sampler: &mut SamplerState,
        constraint: &mut dyn Constraint,
        on_token: impl FnMut(TokenId) -> bool,
    ) -> Result<(Vec<TokenId>, Stop)> {
        self.generate_with_checkpoint(prompt, None, max_tokens, stop, sampler, constraint, on_token)
    }

    /// [`Session::generate_with`], feeding `prompt` through [`Session::feed_saving`] with
    /// `checkpoint_at` in a single pass.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_checkpoint(
        &mut self,
        prompt: &[Input],
        checkpoint_at: Option<usize>,
        max_tokens: usize,
        stop: &[TokenId],
        sampler: &mut SamplerState,
        constraint: &mut dyn Constraint,
        mut on_token: impl FnMut(TokenId) -> bool,
    ) -> Result<(Vec<TokenId>, Stop)> {
        // The first token is chosen from the logits the prompt's last input gave; each one
        // after it by the model as it decodes the one before (`decode_choosing`), which may
        // be where the logits are. The last token generated is decoded for its logits, as
        // a feed would have it: the cache holds every token generated, and a later turn
        // continues from here.
        let settings = sampler.sampler().clone();
        let logits = self.feed_saving(prompt, checkpoint_at)?;
        let mut out = Vec::new();
        if max_tokens == 0 {
            return Ok((out, Stop::Length));
        }
        let allowed = constraint.allowed();
        let mut token = Choice {
            sampler: &settings,
            draw: drawn(sampler, allowed),
            allowed,
        }
        .of(logits);
        loop {
            constraint.advance(token);
            out.push(token);
            let keep_going = on_token(token);
            if self.inputs.len() + 1 > self.lm.max_positions() {
                return Err(Error::ContextFull {
                    needed: self.inputs.len() + 1,
                    max: self.lm.max_positions(),
                });
            }
            let stop = if stop.contains(&token) {
                Some(Stop::Token(token))
            } else if !keep_going {
                Some(Stop::Callback)
            } else if out.len() == max_tokens {
                Some(Stop::Length)
            } else {
                None
            };
            if let Some(stop) = stop {
                let logits = match self.lm.decode(token) {
                    Ok(logits) => logits.to_vec(),
                    Err(e) => {
                        self.reset_after_error();
                        return Err(e);
                    }
                };
                self.inputs.push(Input::Token(token));
                self.logits = Some(logits);
                return Ok((out, stop));
            }
            let allowed = constraint.allowed();
            let choice = Choice {
                sampler: &settings,
                draw: drawn(sampler, allowed),
                allowed,
            };
            self.logits = None;
            let next = match self.lm.decode_choosing(token, &choice) {
                Ok(next) => next,
                Err(e) => {
                    self.reset_after_error();
                    return Err(e);
                }
            };
            self.inputs.push(Input::Token(token));
            token = next;
        }
    }
}

/// The draw for a choice among `allowed`: none is taken for a lone allowed token, which is
/// not sampled.
fn drawn(sampler: &mut SamplerState, allowed: Allowed<'_>) -> f64 {
    match allowed {
        Allowed::Only([_]) => 0.0,
        _ => sampler.draw(),
    }
}
