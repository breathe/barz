//! Constrained decoding: before each token is sampled, a [`Constraint`] says which tokens are
//! allowed, and the rest are masked out (`Session::generate_with`). A grammar is a constraint
//! that follows the tokens chosen, as a model family's tool-call syntax does
//! (`models::gemma4::ToolGrammar`).

use crate::tokenizer::TokenId;

/// The tokens allowed next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Allowed<'a> {
    /// Any token.
    Any,
    /// Only these. One alone is taken without sampling.
    Only(&'a [TokenId]),
}

/// What tokens may come next, following those chosen.
pub trait Constraint {
    fn allowed(&self) -> Allowed<'_>;
    /// `token` was chosen (one [`Constraint::allowed`] allowed).
    fn advance(&mut self, token: TokenId);
}

/// No constraint: any token, always.
#[derive(Debug, Clone, Copy, Default)]
pub struct Unconstrained;

impl Constraint for Unconstrained {
    fn allowed(&self) -> Allowed<'_> {
        Allowed::Any
    }

    fn advance(&mut self, _token: TokenId) {}
}

/// `logits` with every token `allowed` does not allow set to negative infinity.
pub fn mask(logits: &[f32], allowed: &[TokenId]) -> Vec<f32> {
    let mut masked = vec![f32::NEG_INFINITY; logits.len()];
    for &t in allowed {
        if let Some(&l) = logits.get(t as usize) {
            masked[t as usize] = l;
        }
    }
    masked
}
