//! Gemma 4 E2B on MLX, the decoder barz writes out (`models::gemma4::mlx`) over the weights
//! Google publishes, measured against transformers on the same weights in float32
//! (nix/testdata/gemma4-reference.nix), as `gemma4_reference.rs` measures the LiteRT bundle.
//! The same computation in the same precision, so here the distributions should all but
//! coincide: what is left is the order of the arithmetic.
//!
//! macOS only, on the GPU (MLX's CPU would take minutes). The data is the checks' shell's
//! only; a plain `cargo test` skips this. `--nocapture` prints the tables.
#![cfg(all(feature = "mlx", target_os = "macos"))]

mod reference;

use barz_gen::models::gemma4::mlx::{Gemma4Mlx, Options, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_mlx::Device;
use reference::{Measures, absent, measure, reference};

/// The model in the folder `model` names, measured against the reference. Over the
/// reference's tokens, as the published model's tokenizer makes them: the quantization-aware
/// trained model's has a few merges more.
fn measured(model: &str, weights: Weights) -> Option<Vec<(String, usize, Measures)>> {
    if absent(model) || absent("BARZ_GEMMA4_HF") || absent("BARZ_GEMMA4_REFERENCE_TESTDATA") {
        return None;
    }
    let texts = reference(&barz_testing::data_path("BARZ_GEMMA4_REFERENCE_TESTDATA"));
    let dir = barz_testing::data_path(model);
    let published = barz_testing::data_path("BARZ_GEMMA4_HF");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(published.join("tokenizer.json")).unwrap()).unwrap();
    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights,
            max_positions: 1024,
        },
    )
    .unwrap();
    Some(measure(&mut lm, &texts, &tokenizer))
}

#[test]
fn next_token_distributions_in_float32_on_the_gpu_are_the_references() {
    let Some(rows) = measured("BARZ_GEMMA4_HF", Weights::Float32) else {
        return;
    };
    for (name, _, m) in &rows {
        assert!(m.top1() >= 0.98, "{name}: top-1 agreement {:.3}", m.top1());
        assert!(m.mean_kl() <= 0.01, "{name}: mean KL {:.4}", m.mean_kl());
    }
}

// Measured on the Mac (Apple M5), MLX 0.32.4, the model `mlx-lm` converts
// (models/conversions/gemma-4-e2b-it-mlx.nix: the matrices rounded by MLX to 4 bits in
// groups of 64 from the published 16-bit floats), over all 3,090 decoded positions: top-1
// 0.746, mean KL 0.599, perplexity ratio 1.155; per text, top-1 from 0.63 (prose) to 0.90
// (rust).
//
// As far from the reference as barz's own 4-bit bundle on LiteRT is in top-1 and KL
// (0.755 and 0.595 there), and further in perplexity (1.015 there): rounding after
// training, where the bundle's weights were trained to be rounded.
#[test]
fn next_token_distributions_at_4_bits_on_the_gpu_are_near_the_references() {
    let Some(rows) = measured("BARZ_GEMMA4_MLX", Weights::Stored) else {
        return;
    };
    let (_, _, all) = rows.last().unwrap();
    assert!(all.top1() >= 0.72, "top-1 agreement {:.3}", all.top1());
    assert!(all.mean_kl() <= 0.67, "mean KL {:.4}", all.mean_kl());
    assert!(all.ppl_ratio() <= 1.3, "perplexity ratio {:.4}", all.ppl_ratio());
}

// The same from Google's quantization-aware trained weights
// (models/sources/gemma-4-e2b-it-qat.nix), rounded by `mlx-lm` to 4 bits in the groups of 32
// they were trained for, against the same reference (the published model's): top-1 0.824,
// mean KL 0.280, perplexity ratio 0.346. The trained weights themselves, in float32, are
// 0.854 and 0.224 from it: most of what is left is that they are another model, not the
// rounding. (And a better one at these texts, as the perplexity says: the reference, tuned
// for chat, finds plain prose hard, at 57 to 82.)
#[test]
fn next_token_distributions_at_4_bits_trained_for_them_on_the_gpu_are_near_the_references() {
    let Some(rows) = measured("BARZ_GEMMA4_MLX_QAT", Weights::Stored) else {
        return;
    };
    let (_, _, all) = rows.last().unwrap();
    assert!(all.top1() >= 0.80, "top-1 agreement {:.3}", all.top1());
    assert!(all.mean_kl() <= 0.32, "mean KL {:.4}", all.mean_kl());
    assert!(all.ppl_ratio() <= 0.40, "perplexity ratio {:.4}", all.ppl_ratio());
}

/// A model whose tokens are chosen here, on the CPU, from its logits: every `CausalLm`'s
/// default, which `Gemma4Mlx` replaces with a choice on the GPU.
struct ChosenHere(Gemma4Mlx);

impl barz_gen::causal_lm::CausalLm for ChosenHere {
    fn max_positions(&self) -> usize {
        self.0.max_positions()
    }
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }
    fn position(&self) -> usize {
        self.0.position()
    }
    fn truncate(&mut self, position: usize) -> barz_gen::causal_lm::Result<()> {
        self.0.truncate(position)
    }
    fn prefill(&mut self, tokens: &[u32]) -> barz_gen::causal_lm::Result<()> {
        self.0.prefill(tokens)
    }
    fn decode(&mut self, token: u32) -> barz_gen::causal_lm::Result<&[f32]> {
        self.0.decode(token)
    }
}

/// Allows any token, then all but a few, then only a few, then one alone, in turn: every
/// kind of choice a grammar asks for.
struct EachKind {
    step: usize,
    few: Vec<u32>,
}

impl barz_gen::constraint::Constraint for EachKind {
    fn allowed(&self) -> barz_gen::constraint::Allowed<'_> {
        use barz_gen::constraint::Allowed;
        match self.step % 4 {
            0 => Allowed::Any,
            1 => Allowed::AllBut(&self.few),
            2 => Allowed::Only(&self.few),
            _ => Allowed::Only(&self.few[..1]),
        }
    }
    fn advance(&mut self, _token: u32) {
        self.step += 1;
    }
}

/// A generation whose tokens the model chooses on the GPU is the one whose tokens are
/// chosen here from its logits: greedily, and sampled with a seed, free and under a grammar's
/// every kind of mask. And the session goes on from it alike.
#[test]
fn a_generation_chosen_on_the_gpu_is_the_one_chosen_from_its_logits() {
    use barz_gen::causal_lm::Input;
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    if absent("BARZ_GEMMA4_MLX") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_MLX");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let load = || {
        Gemma4Mlx::load(
            &dir,
            Options {
                device: Device::Gpu,
                weights: Weights::Stored,
                max_positions: 256,
            },
        )
        .unwrap()
    };
    let mut on_gpu = Session::new(load()).unwrap();
    let mut here = Session::new(ChosenHere(load())).unwrap();
    let prompt = Input::tokens(&tokenizer.encode("The three primary colours are"));
    let few: Vec<u32> = tokenizer.encode(" red green blue yellow and the");
    let samplers = [
        Sampler::Greedy,
        Sampler::Random {
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
            seed: 7,
        },
        Sampler::Random {
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            seed: 11,
        },
    ];
    for sampler in samplers {
        for constrained in [false, true] {
            let run = |session: &mut dyn FnMut(&mut SamplerState, &mut EachKind) -> Vec<u32>| {
                let mut constraint = EachKind {
                    // A step that is always "any" when unconstrained.
                    step: 0,
                    few: if constrained { few.clone() } else { Vec::new() },
                };
                session(&mut SamplerState::new(sampler.clone()), &mut constraint)
            };
            let mut generate_gpu = |s: &mut SamplerState, c: &mut EachKind| {
                if constrained {
                    on_gpu.generate_with(&prompt, 32, &[], s, c, |_| true).unwrap().0
                } else {
                    on_gpu.generate(&prompt, 32, &[], s, |_| true).unwrap().0
                }
            };
            let chosen_on_gpu = run(&mut generate_gpu);
            let mut generate_here = |s: &mut SamplerState, c: &mut EachKind| {
                if constrained {
                    here.generate_with(&prompt, 32, &[], s, c, |_| true).unwrap().0
                } else {
                    here.generate(&prompt, 32, &[], s, |_| true).unwrap().0
                }
            };
            let chosen_here = run(&mut generate_here);
            assert_eq!(
                chosen_on_gpu,
                chosen_here,
                "{sampler:?}, constrained {constrained}: {:?} against {:?}",
                tokenizer.decode(&chosen_on_gpu),
                tokenizer.decode(&chosen_here)
            );
        }
    }
}
