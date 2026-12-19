//! Constrained decoding: before each token is sampled, a [`Constraint`] says which tokens are
//! allowed, and the rest are masked out (`Session::generate_with`). A grammar is a constraint
//! that follows the tokens chosen, as a model family's tool-call syntax does
//! (`grammar::CallGrammar`, which `models::gemma4::ToolGrammar` and
//! `models::qwen4::ToolGrammar` are built on).

use crate::tokenizer::TokenId;

/// The tokens allowed next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Allowed<'a> {
    /// Any token.
    Any,
    /// Only these. One alone is taken without sampling.
    Only(&'a [TokenId]),
    /// Any but these: what a grammar says inside free text, where nearly every token goes
    /// on and a few would close it wrongly.
    AllBut(&'a [TokenId]),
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

/// Another constraint, and a bound on a span: between an `open` token and its `close`, at
/// most `budget` tokens, after which only `close` is allowed. It is how a model's thinking
/// is kept short whatever the model would have written: the span ends, and it must go on
/// to its answer. Outside the span, and inside it within the bound, the other constraint
/// decides.
///
/// A span cut where the model had more to write may go on after its close, the thought
/// written as the answer. So the close can be given last words ([`Bounded::last_words`]):
/// tokens written for the model before the close when the budget is spent, saying the
/// thought is over. A span the model closes itself has none.
pub struct Bounded {
    inner: Box<dyn Constraint>,
    open: TokenId,
    /// What ends a span whose budget is spent: any last words, then the close.
    ending: Vec<TokenId>,
    budget: usize,
    inside: bool,
    used: usize,
    /// How much of `ending` has been written.
    ended: usize,
}

impl std::fmt::Debug for Bounded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bounded")
            .field("budget", &self.budget)
            .field("inside", &self.inside)
            .field("used", &self.used)
            .finish()
    }
}

impl Bounded {
    /// `inner`, with spans from `open` to `close` held to `budget` tokens. `inside` says
    /// the span is already open when generation starts (the prompt opened it).
    pub fn new(inner: Box<dyn Constraint>, open: TokenId, close: TokenId, budget: usize, inside: bool) -> Bounded {
        Bounded {
            inner,
            open,
            ending: vec![close],
            budget,
            inside,
            used: 0,
            ended: 0,
        }
    }

    /// Has `words` written before the close of a span whose budget is spent.
    pub fn last_words(mut self, words: &[TokenId]) -> Bounded {
        self.ending.splice(0..self.ending.len() - 1, words.iter().copied());
        self
    }

    fn close(&self) -> TokenId {
        self.ending[self.ending.len() - 1]
    }
}

impl Constraint for Bounded {
    fn allowed(&self) -> Allowed<'_> {
        if self.inside && self.used >= self.budget {
            Allowed::Only(&self.ending[self.ended..self.ended + 1])
        } else {
            self.inner.allowed()
        }
    }

    fn advance(&mut self, token: TokenId) {
        if token == self.open {
            (self.inside, self.used, self.ended) = (true, 0, 0);
        } else if token == self.close() {
            self.inside = false;
        } else if self.inside && self.used >= self.budget {
            self.ended += 1;
        } else if self.inside {
            self.used += 1;
        }
        self.inner.advance(token);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: TokenId = 7;
    const CLOSE: TokenId = 8;

    #[test]
    fn a_span_is_closed_when_its_budget_is_spent_and_not_before() {
        let mut bounded = Bounded::new(Box::new(Unconstrained), OPEN, CLOSE, 2, false);
        // Outside a span nothing is bound, however long it runs.
        for token in [1, 2, 3] {
            assert_eq!(bounded.allowed(), Allowed::Any);
            bounded.advance(token);
        }
        bounded.advance(OPEN);
        assert_eq!(bounded.allowed(), Allowed::Any);
        bounded.advance(1);
        assert_eq!(bounded.allowed(), Allowed::Any);
        bounded.advance(2);
        assert_eq!(
            bounded.allowed(),
            Allowed::Only(&[CLOSE]),
            "two tokens in, only the close"
        );
        bounded.advance(CLOSE);
        assert_eq!(bounded.allowed(), Allowed::Any);
        // A second span has the whole budget again; one closed early is never forced.
        bounded.advance(OPEN);
        bounded.advance(1);
        bounded.advance(CLOSE);
        assert_eq!(bounded.allowed(), Allowed::Any);
    }

    #[test]
    fn a_span_cut_at_its_budget_is_given_its_last_words_and_one_closed_early_is_not() {
        let mut bounded = Bounded::new(Box::new(Unconstrained), OPEN, CLOSE, 1, false).last_words(&[20, 21]);
        for _ in 0..2 {
            bounded.advance(OPEN);
            bounded.advance(1);
            for forced in [20, 21, CLOSE] {
                assert_eq!(bounded.allowed(), Allowed::Only(&[forced]));
                bounded.advance(forced);
            }
            assert_eq!(bounded.allowed(), Allowed::Any);
        }
        bounded.advance(OPEN);
        bounded.advance(CLOSE);
        assert_eq!(bounded.allowed(), Allowed::Any);
    }

    #[test]
    fn a_span_the_prompt_opened_is_bound_from_the_first_token() {
        let mut bounded = Bounded::new(Box::new(Unconstrained), OPEN, CLOSE, 1, true);
        assert_eq!(bounded.allowed(), Allowed::Any);
        bounded.advance(1);
        assert_eq!(bounded.allowed(), Allowed::Only(&[CLOSE]));
    }
}
