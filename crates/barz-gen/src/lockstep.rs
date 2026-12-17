//! Two causal LMs given the same tokens, compared at every step.
//!
//! Teacher-forced: both are fed the tokens of one text, whatever either would have chosen
//! next, so each step's difference is that step's alone. Generations left to run free part
//! at the first token they choose differently and hide where that came from.
//!
//! The comparison is of the whole next-token distribution: every logit of both is at hand,
//! so the KL divergence is exact, with no tail left out.

use crate::causal_lm::{CausalLm, Error, Result};
use crate::tokenizer::TokenId;

/// One position, as two causal LMs saw it: `a` is the one measured from (the reference).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// The position of the token just fed; the distributions are of the token after it.
    pub position: usize,
    /// Each one's most likely next token, `a`'s first.
    pub top: [TokenId; 2],
    /// KL(a || b) over the whole vocabulary, in nats.
    pub kl: f64,
    /// Each one's negative log-likelihood of the text's actual next token, in nats; `None`
    /// at the last token, which has none after it.
    pub nll: Option<[f64; 2]>,
}

impl Step {
    /// Whether the two would choose the same token greedily.
    pub fn agree(&self) -> bool {
        self.top[0] == self.top[1]
    }
}

/// Empties both caches, then decodes each of `tokens` on `a` and on `b`, giving `each` the
/// step. `each` returns false to stop there.
pub fn lockstep<A: CausalLm + ?Sized, B: CausalLm + ?Sized>(
    a: &mut A,
    b: &mut B,
    tokens: &[TokenId],
    mut each: impl FnMut(&Step) -> bool,
) -> Result<()> {
    if a.vocab_size() != b.vocab_size() {
        return Err(Error::Invalid(format!(
            "vocabularies of {} and {} tokens cannot be compared",
            a.vocab_size(),
            b.vocab_size()
        )));
    }
    a.truncate(0)?;
    b.truncate(0)?;
    for (position, &token) in tokens.iter().enumerate() {
        let step = compare(
            position,
            a.decode(token)?,
            b.decode(token)?,
            tokens.get(position + 1).copied(),
        );
        if !each(&step) {
            break;
        }
    }
    Ok(())
}

/// The step at `position`, from each one's logits for the token after it.
pub fn compare(position: usize, a: &[f32], b: &[f32], next: Option<TokenId>) -> Step {
    let (lse_a, lse_b) = (logsumexp(a), logsumexp(b));
    let kl = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let (lp, lq) = (x as f64 - lse_a, y as f64 - lse_b);
            // A token `a` gives no probability adds nothing, whatever `b` gives it.
            if lp == f64::NEG_INFINITY {
                0.0
            } else {
                lp.exp() * (lp - lq)
            }
        })
        .sum();
    Step {
        position,
        top: [argmax(a), argmax(b)],
        kl,
        nll: next.map(|t| [lse_a - a[t as usize] as f64, lse_b - b[t as usize] as f64]),
    }
}

/// The most likely token; the lowest id among equals.
fn argmax(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    best as TokenId
}

fn logsumexp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model of four tokens whose logits depend on the last token and its position only:
    /// token `(last + position + shift) % 4` is `sure` more likely than the others.
    struct Fixed {
        shift: usize,
        sure: f32,
        position: usize,
        logits: [f32; 4],
    }

    impl Fixed {
        fn new(shift: usize, sure: f32) -> Self {
            Fixed {
                shift,
                sure,
                position: 0,
                logits: [0.0; 4],
            }
        }
    }

    impl CausalLm for Fixed {
        fn max_positions(&self) -> usize {
            64
        }
        fn vocab_size(&self) -> usize {
            4
        }
        fn position(&self) -> usize {
            self.position
        }
        fn truncate(&mut self, position: usize) -> Result<()> {
            self.position = position;
            Ok(())
        }
        fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
            self.position += tokens.len();
            Ok(())
        }
        fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
            self.logits = [0.0; 4];
            self.logits[(token as usize + self.position + self.shift) % 4] = self.sure;
            self.position += 1;
            Ok(&self.logits)
        }
    }

    #[test]
    fn the_same_model_twice_agrees_at_every_step() {
        let (mut a, mut b) = (Fixed::new(0, 2.0), Fixed::new(0, 2.0));
        let mut steps = Vec::new();
        lockstep(&mut a, &mut b, &[1, 2, 3, 0], |s| {
            steps.push(*s);
            true
        })
        .unwrap();
        assert_eq!(steps.len(), 4);
        for (p, step) in steps.iter().enumerate() {
            assert_eq!(step.position, p);
            assert!(step.agree() && step.kl == 0.0, "{step:?}");
            assert_eq!(step.nll.is_some(), p < 3);
        }
        // After token 1 at position 0 the likely token is 1; the text's next is 2.
        let [nll, _] = steps[0].nll.unwrap();
        assert!((nll - (3.0 + 2f64.exp()).ln()).abs() < 1e-12, "{nll}");
    }

    #[test]
    fn a_differing_model_is_measured_and_the_walk_can_stop() {
        // Both put their weight on one token of four, but on different ones.
        let (mut a, mut b) = (Fixed::new(0, 2.0), Fixed::new(1, 2.0));
        let mut steps = Vec::new();
        lockstep(&mut a, &mut b, &[1, 2, 3, 0], |s| {
            steps.push(*s);
            steps.len() < 2
        })
        .unwrap();
        assert_eq!(steps.len(), 2, "stopped when asked to");
        // p = softmax(2,0,0,0), q the same moved by one: KL = (p_hi - p_lo) * 2.
        let z = 2f64.exp() + 3.0;
        let expected = (2f64.exp() / z - 1.0 / z) * 2.0;
        for step in &steps {
            assert!(!step.agree());
            assert!((step.kl - expected).abs() < 1e-12, "{} vs {expected}", step.kl);
        }
        assert_eq!(steps[0].top, [1, 2]);
    }

    #[test]
    fn a_token_the_reference_rules_out_adds_nothing() {
        let a = [0.0, f32::NEG_INFINITY];
        let b = [0.0, 0.0];
        let step = compare(0, &a, &b, None);
        assert!((step.kl - 2f64.ln()).abs() < 1e-12, "{}", step.kl);
    }
}
