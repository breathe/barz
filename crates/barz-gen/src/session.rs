//! A causal LM with the record of what its cache holds, kept in step: give it the whole token
//! sequence you want the model to have seen, and it keeps what the cache already shares with
//! that sequence, rewinds the rest, and runs only what is new ([`crate::context::plan`]).
//! Generation is then the same loop for every runtime and every model.

use crate::causal_lm::{CausalLm, Error, Result};
use crate::context::plan;
use crate::sampler::SamplerState;
use crate::tokenizer::TokenId;

/// A causal LM and the tokens its cache holds, `tokens()[i]` at position `i`.
#[derive(Debug)]
pub struct Session<M> {
    lm: M,
    tokens: Vec<TokenId>,
    /// The logits after `tokens`, when the last call produced them.
    logits: Option<Vec<f32>>,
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
            tokens: Vec::new(),
            logits: None,
        })
    }

    /// The tokens the cache holds.
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    pub fn lm(&self) -> &M {
        &self.lm
    }

    /// Brings the cache to hold exactly `wanted`, running only what it does not already share
    /// with it, and returns the logits for the token after `wanted`. `wanted` must not be
    /// empty.
    pub fn feed(&mut self, wanted: &[TokenId]) -> Result<&[f32]> {
        if wanted.is_empty() {
            return Err(Error::Invalid("nothing to feed".into()));
        }
        if wanted.len() > self.lm.max_positions() {
            return Err(Error::ContextFull {
                needed: wanted.len(),
                max: self.lm.max_positions(),
            });
        }
        if self.logits.is_some() && self.tokens == wanted {
            return Ok(self.logits.as_deref().expect("checked"));
        }
        let p = plan(&self.tokens, wanted);
        self.logits = None;
        self.lm.truncate(p.keep)?;
        self.tokens.truncate(p.keep);
        // Prefill all but the last new token; decode the last for its logits.
        let new = &wanted[p.keep..];
        let (body, last) = new.split_at(new.len() - 1);
        if !body.is_empty() {
            self.lm.prefill(body)?;
            self.tokens.extend_from_slice(body);
        }
        let logits = self.lm.decode(last[0])?.to_vec();
        self.tokens.push(last[0]);
        Ok(self.logits.insert(logits))
    }

    /// Feeds `prompt`, then generates up to `max_tokens`, stopping at any of `stop`. Each
    /// token is passed to `on_token`, which returns false to stop. Returns the generated
    /// tokens and why it stopped; the cache then holds the prompt and all of them.
    pub fn generate(
        &mut self,
        prompt: &[TokenId],
        max_tokens: usize,
        stop: &[TokenId],
        sampler: &mut SamplerState,
        mut on_token: impl FnMut(TokenId) -> bool,
    ) -> Result<(Vec<TokenId>, Stop)> {
        let mut logits = self.feed(prompt)?.to_vec();
        let mut out = Vec::new();
        loop {
            if out.len() == max_tokens {
                return Ok((out, Stop::Length));
            }
            let token = sampler.sample(&logits);
            out.push(token);
            let keep_going = on_token(token);
            // The cache holds every token generated, so a later turn continues from here.
            if self.tokens.len() + 1 > self.lm.max_positions() {
                return Err(Error::ContextFull {
                    needed: self.tokens.len() + 1,
                    max: self.lm.max_positions(),
                });
            }
            logits = self.lm.decode(token)?.to_vec();
            self.tokens.push(token);
            self.logits = Some(logits.clone());
            if stop.contains(&token) {
                return Ok((out, Stop::Token(token)));
            }
            if !keep_going {
                return Ok((out, Stop::Callback));
            }
        }
    }
}
