//! Two causal LMs given the same tokens, compared at every step.
//!
//! Teacher-forced: both are fed the tokens of one text, whatever either would have chosen
//! next, so each step's difference is that step's alone. Generations left to run free part
//! at the first token they choose differently and hide where that came from.
//!
//! The comparison is of the whole next-token distribution: every logit of both is at hand,
//! so the KL divergence is exact, with no tail left out.

use crate::causal_lm::{CausalLm, Error, Result, Stages};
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

/// How far apart one stage is in two causal LMs, for one token.
#[derive(Debug, Clone, PartialEq)]
pub struct StageDiff {
    pub stage: String,
    /// The distance between the two as a share of `a`'s size: |a - b| / |a|, both Euclidean.
    pub relative: f64,
    /// The largest difference of any one value.
    pub max: f32,
}

/// [`lockstep`], and at every step how far apart each stage both name is, in `a`'s order
/// ([`Stages`]). So a difference in the logits is followed down to the first stage that
/// shows it.
pub fn lockstep_stages<A: Stages + ?Sized, B: Stages + ?Sized>(
    a: &mut A,
    b: &mut B,
    tokens: &[TokenId],
    mut each: impl FnMut(&Step, &[StageDiff]) -> bool,
) -> Result<()> {
    if a.vocab_size() != b.vocab_size() {
        return Err(Error::Invalid(format!(
            "vocabularies of {} and {} tokens cannot be compared",
            a.vocab_size(),
            b.vocab_size()
        )));
    }
    let theirs = b.stages();
    let shared: Vec<String> = a.stages().into_iter().filter(|s| theirs.contains(s)).collect();
    a.truncate(0)?;
    b.truncate(0)?;
    for (position, &token) in tokens.iter().enumerate() {
        let step = compare(
            position,
            a.decode(token)?,
            b.decode(token)?,
            tokens.get(position + 1).copied(),
        );
        let mut diffs = Vec::with_capacity(shared.len());
        for stage in &shared {
            diffs.push(stage_diff(stage, &a.stage(stage)?, &b.stage(stage)?)?);
        }
        if !each(&step, &diffs) {
            break;
        }
    }
    Ok(())
}

/// How far apart `a` and `b` are, as values of `stage`.
pub fn stage_diff(stage: &str, a: &[f32], b: &[f32]) -> Result<StageDiff> {
    if a.len() != b.len() {
        return Err(Error::Invalid(format!(
            "stage {stage}: {} values against {}",
            a.len(),
            b.len()
        )));
    }
    let (mut distance, mut size, mut max) = (0f64, 0f64, 0f32);
    for (&x, &y) in a.iter().zip(b) {
        distance += ((x - y) as f64).powi(2);
        size += (x as f64).powi(2);
        max = max.max((x - y).abs());
    }
    Ok(StageDiff {
        stage: stage.to_string(),
        // Against a stage that is all zeros, any difference is the whole of it.
        relative: if distance == 0.0 {
            0.0
        } else {
            (distance / size.max(f64::MIN_POSITIVE)).sqrt()
        },
        max,
    })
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

    /// `Fixed` shows two stages: `token`, the same in every `Fixed`, and `likely`, which its
    /// shift moves. One with a shift of 0 names a third that no other does.
    impl Stages for Fixed {
        fn stages(&self) -> Vec<String> {
            let mut stages = vec!["token".to_string(), "likely".to_string()];
            if self.shift == 0 {
                stages.push("mine".to_string());
            }
            stages
        }
        fn stage(&mut self, stage: &str) -> Result<Vec<f32>> {
            let likely = self.logits.iter().position(|&x| x != 0.0).unwrap() as f32;
            match stage {
                "token" => Ok(vec![3.0, 4.0]),
                "likely" => Ok(vec![likely, 0.0]),
                "mine" => Ok(vec![1.0]),
                _ => Err(Error::Invalid(format!("no stage {stage}"))),
            }
        }
    }

    #[test]
    fn stages_both_name_are_measured_at_every_step() {
        let (mut a, mut b) = (Fixed::new(0, 2.0), Fixed::new(1, 2.0));
        let mut seen = Vec::new();
        lockstep_stages(&mut a, &mut b, &[1, 2], |step, diffs| {
            seen.push((*step, diffs.to_vec()));
            true
        })
        .unwrap();
        assert_eq!(seen.len(), 2);
        let (step, diffs) = &seen[0];
        assert!(!step.agree());
        // `mine` is a's alone, so it is not compared; the others come in a's order.
        let names: Vec<_> = diffs.iter().map(|d| d.stage.as_str()).collect();
        assert_eq!(names, ["token", "likely"]);
        assert_eq!((diffs[0].relative, diffs[0].max), (0.0, 0.0));
        // After token 1 at position 0, a's likely token is 1 and b's is 2: |1 - 2| / |1|.
        assert_eq!((diffs[1].relative, diffs[1].max), (1.0, 1.0));
    }

    #[test]
    fn a_stage_of_two_sizes_is_refused_and_zeros_compare() {
        assert!(stage_diff("s", &[1.0], &[1.0, 2.0]).is_err());
        assert_eq!(stage_diff("s", &[0.0, 0.0], &[0.0, 0.0]).unwrap().relative, 0.0);
        let d = stage_diff("s", &[3.0, 4.0], &[3.0, 4.5]).unwrap();
        assert!((d.relative - 0.1).abs() < 1e-12 && d.max == 0.5, "{d:?}");
    }

    #[test]
    fn a_token_the_reference_rules_out_adds_nothing() {
        let a = [0.0, f32::NEG_INFINITY];
        let b = [0.0, 0.0];
        let step = compare(0, &a, &b, None);
        assert!((step.kl - 2f64.ln()).abs() < 1e-12, "{}", step.kl);
    }
}
