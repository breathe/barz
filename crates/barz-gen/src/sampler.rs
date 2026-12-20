//! Choosing the next token from logits: greedily, or by sampling with temperature, top-k and
//! top-p from a seeded generator, so a run is reproducible from its seed.

use crate::tokenizer::TokenId;

/// How to choose a token.
#[derive(Debug, Clone, PartialEq)]
pub enum Sampler {
    /// The highest logit (the lowest id among equals).
    Greedy,
    /// Sample from the softmax of logits / `temperature`, restricted to the `top_k` most likely
    /// tokens (0: no limit) and then to the fewest whose probability reaches `top_p`.
    Random {
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    },
}

/// A sampler's state: the generator a `Random` sampler draws from.
#[derive(Debug, Clone)]
pub struct SamplerState {
    sampler: Sampler,
    rng: SplitMix64,
}

impl SamplerState {
    pub fn new(sampler: Sampler) -> Self {
        let seed = match sampler {
            Sampler::Random { seed, .. } => seed,
            Sampler::Greedy => 0,
        };
        SamplerState {
            sampler,
            rng: SplitMix64(seed),
        }
    }

    /// The number the next choice is drawn with, uniform in [0, 1): one for each token a
    /// `Random` sampler with a temperature chooses, none (0) for a choice that is the
    /// highest logit. Whoever chooses the token, here or where the logits are
    /// ([`crate::causal_lm::CausalLm::decode_choosing`]), a seed's draws are the same.
    pub fn draw(&mut self) -> f64 {
        match self.sampler {
            Sampler::Random { temperature, .. } if temperature > 0.0 => self.rng.next_f64(),
            _ => 0.0,
        }
    }

    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }

    /// The next token among `allowed` (not empty): what [`SamplerState::sample`] chooses from
    /// `logits` with every other token masked out, the same draw for the same state, without
    /// masking the whole vocabulary (a grammar allows a few tokens of 262,144).
    pub fn sample_among(&mut self, logits: &[f32], allowed: &[TokenId]) -> TokenId {
        let draw = self.draw();
        choose_among(&self.sampler, logits, draw, allowed)
    }

    /// The next token not among `banned`: what [`SamplerState::sample`] chooses from
    /// `logits` with those masked out.
    pub fn sample_without(&mut self, logits: &[f32], banned: &[TokenId]) -> TokenId {
        let draw = self.draw();
        choose_without(&self.sampler, logits, draw, banned)
    }

    /// The next token. `logits` must not be empty.
    pub fn sample(&mut self, logits: &[f32]) -> TokenId {
        let draw = self.draw();
        choose(&self.sampler, logits, draw)
    }
}

/// [`choose`] among `allowed` (not empty) only.
pub fn choose_among(sampler: &Sampler, logits: &[f32], draw: f64, allowed: &[TokenId]) -> TokenId {
    // In id order, so equals still resolve to the lowest id.
    let mut allowed = allowed.to_vec();
    allowed.sort_unstable();
    let subset: Vec<f32> = allowed
        .iter()
        .map(|&t| logits.get(t as usize).copied().unwrap_or(f32::NEG_INFINITY))
        .collect();
    allowed[choose(sampler, &subset, draw) as usize]
}

/// [`choose`] with `banned` masked out.
pub fn choose_without(sampler: &Sampler, logits: &[f32], draw: f64, banned: &[TokenId]) -> TokenId {
    if banned.is_empty() {
        return choose(sampler, logits, draw);
    }
    let mut masked = logits.to_vec();
    for &token in banned {
        if let Some(logit) = masked.get_mut(token as usize) {
            *logit = f32::NEG_INFINITY;
        }
    }
    choose(sampler, &masked, draw)
}

/// The token `sampler` chooses from `logits` (not empty) with `draw`, a number uniform in
/// [0, 1) ([`SamplerState::draw`]).
pub fn choose(sampler: &Sampler, logits: &[f32], draw: f64) -> TokenId {
    match *sampler {
        Sampler::Greedy => argmax(logits),
        Sampler::Random {
            temperature,
            top_k,
            top_p,
            ..
        } => {
            if temperature <= 0.0 {
                return argmax(logits);
            }
            // Candidates by logit, highest first (lowest id among equals): the `top_k` of
            // them picked out before they are sorted, which sorting a whole vocabulary for
            // every token would take longer than the model does.
            let highest_first = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
            let mut order: Vec<usize> = (0..logits.len()).collect();
            if top_k > 0 && top_k < order.len() {
                order.select_nth_unstable_by(top_k - 1, highest_first);
                order.truncate(top_k);
            }
            order.sort_unstable_by(highest_first);
            let top = logits[order[0]];
            let mut probs: Vec<f64> = order
                .iter()
                .map(|&i| (((logits[i] - top) / temperature) as f64).exp())
                .collect();
            let total: f64 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= total);
            let mut kept = 0;
            let mut mass = 0.0;
            for p in &probs {
                kept += 1;
                mass += p;
                if mass >= f64::from(top_p) {
                    break;
                }
            }
            let draw = draw * mass;
            let mut acc = 0.0;
            for (i, p) in probs[..kept].iter().enumerate() {
                acc += p;
                if draw < acc {
                    return order[i] as TokenId;
                }
            }
            order[kept - 1] as TokenId
        }
    }
}

fn argmax(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as TokenId
}

/// SplitMix64: small, fast, and the same sequence on every platform for a seed.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_among_allowed_tokens_is_sampling_the_masked_logits() {
        let logits: Vec<f32> = (0..1000u32).map(|i| ((i * 7919) % 211) as f32 / 17.0).collect();
        // Out of order, with ties among them.
        let allowed: Vec<TokenId> = vec![900, 3, 211, 422, 17, 633, 5];
        let samplers = [
            Sampler::Greedy,
            Sampler::Random {
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                seed: 1,
            },
            Sampler::Random {
                temperature: 1.3,
                top_k: 3,
                top_p: 0.9,
                seed: 2,
            },
            Sampler::Random {
                temperature: 0.5,
                top_k: 20,
                top_p: 0.5,
                seed: 3,
            },
        ];
        for sampler in samplers {
            let (mut whole, mut among) = (SamplerState::new(sampler.clone()), SamplerState::new(sampler.clone()));
            for _ in 0..200 {
                let masked = crate::constraint::mask(&logits, &allowed);
                assert_eq!(
                    whole.sample(&masked),
                    among.sample_among(&logits, &allowed),
                    "{sampler:?}"
                );
            }
        }
    }

    #[test]
    fn greedy_takes_the_highest_and_the_lowest_id_among_equals() {
        let mut s = SamplerState::new(Sampler::Greedy);
        assert_eq!(s.sample(&[0.1, 3.0, -1.0, 3.0]), 1);
    }

    #[test]
    fn top_k_one_is_greedy_whatever_the_temperature() {
        let mut s = SamplerState::new(Sampler::Random {
            temperature: 5.0,
            top_k: 1,
            top_p: 1.0,
            seed: 7,
        });
        for _ in 0..100 {
            assert_eq!(s.sample(&[0.0, 1.0, 0.5]), 1);
        }
    }

    #[test]
    fn top_p_keeps_only_the_tokens_reaching_it() {
        // Probabilities ~0.84, ~0.11, ~0.04: top_p 0.8 keeps only the first.
        let mut s = SamplerState::new(Sampler::Random {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.8,
            seed: 1,
        });
        for _ in 0..200 {
            assert_eq!(s.sample(&[3.0, 1.0, 0.0]), 0);
        }
    }

    #[test]
    fn a_seed_reproduces_its_draws_and_samples_the_distribution() {
        let draw = |seed| {
            let mut s = SamplerState::new(Sampler::Random {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed,
            });
            (0..1000).map(|_| s.sample(&[0.0, 0.0])).collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
        let ones = draw(42).iter().filter(|&&t| t == 1).count();
        assert!((400..600).contains(&ones), "{ones} of 1000 for two equal logits");
    }
}
