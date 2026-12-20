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

fn measured(weights: Weights) -> Option<Vec<(String, usize, Measures)>> {
    if absent("BARZ_GEMMA4_HF") || absent("BARZ_GEMMA4_REFERENCE_TESTDATA") {
        return None;
    }
    let texts = reference(&barz_testing::data_path("BARZ_GEMMA4_REFERENCE_TESTDATA"));
    let dir = barz_testing::data_path("BARZ_GEMMA4_HF");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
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
    let Some(rows) = measured(Weights::Float32) else { return };
    for (name, _, m) in &rows {
        assert!(m.top1() >= 0.98, "{name}: top-1 agreement {:.3}", m.top1());
        assert!(m.mean_kl() <= 0.01, "{name}: mean KL {:.4}", m.mean_kl());
    }
}

// Measured on the Mac (Apple M5), MLX 0.32.4, the matrices rounded by MLX to 4 bits in
// groups of 64 from the published 16-bit floats, as `mlx-lm` quantizes:
//
//   text                         tokens  top-1  KL mean   KL max  ppl ratio
//   chat                            347  0.760   0.5423    6.092     0.8274
//   prose                           333  0.630   0.7466    7.251     1.1290
//   rust                            434  0.896   0.3164   11.933     0.8757
//   french                          328  0.758   0.7571   14.904     1.5548
//   japanese                        225  0.723   0.6286    8.544     1.1720
//   arithmetic                      441  0.873   0.2786    8.993     1.0685
//   long                            982  0.661   0.8004   10.838     1.4185
//   long (prefilled, last 64)       982  0.609   0.9026    9.397     1.8327
//   all decoded                    3090  0.747   0.6061   14.904     1.1644
//
// As far from the reference as barz's own 4-bit bundle on LiteRT is in top-1 and KL
// (0.755 and 0.595 there), and further in perplexity (1.015 there): rounding after
// training, where the bundle's weights were trained to be rounded.
#[test]
fn next_token_distributions_at_4_bits_on_the_gpu_are_near_the_references() {
    let Some(rows) = measured(Weights::Quantized {
        bits: 4,
        group_size: 64,
    }) else {
        return;
    };
    let (_, _, all) = rows.last().unwrap();
    assert!(all.top1() >= 0.72, "top-1 agreement {:.3}", all.top1());
    assert!(all.mean_kl() <= 0.67, "mean KL {:.4}", all.mean_kl());
    assert!(all.ppl_ratio() <= 1.3, "perplexity ratio {:.4}", all.ppl_ratio());
}

/// Choosing each token on the GPU, the next one started before it is read, gives the tokens
/// that decoding one at a time and taking the largest logit does, and leaves the cache where
/// that does.
#[test]
fn tokens_chosen_on_the_gpu_are_those_of_the_largest_logits() {
    use barz_gen::causal_lm::CausalLm;
    if absent("BARZ_GEMMA4_HF") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_HF");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 256,
        },
    )
    .unwrap();
    let prompt = tokenizer.encode("The three primary colours are");
    let (last, before) = prompt.split_last().unwrap();
    let argmax = |logits: &[f32]| {
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32
    };

    lm.prefill(before).unwrap();
    let mut one_at_a_time = Vec::new();
    let mut token = *last;
    for _ in 0..24 {
        token = argmax(lm.decode(token).unwrap());
        one_at_a_time.push(token);
    }
    lm.truncate(before.len()).unwrap();
    let chosen = lm.greedy(*last, 24).unwrap();
    assert_eq!(chosen, one_at_a_time, "{:?}", tokenizer.decode(&chosen));
    assert_eq!(lm.position(), before.len() + 24);
    // And the cache goes on from there as the other did.
    let after = argmax(lm.decode(*chosen.last().unwrap()).unwrap());
    lm.truncate(before.len() + 23).unwrap();
    assert_eq!(argmax(lm.decode(chosen[22]).unwrap()), chosen[23]);
    assert_eq!(argmax(lm.decode(chosen[23]).unwrap()), after);
}
