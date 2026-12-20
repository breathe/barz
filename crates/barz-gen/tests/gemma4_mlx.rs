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

/// The model in the folder `model` names, measured against the reference.
fn measured(model: &str, weights: Weights) -> Option<Vec<(String, usize, Measures)>> {
    if absent(model) || absent("BARZ_GEMMA4_REFERENCE_TESTDATA") {
        return None;
    }
    let texts = reference(&barz_testing::data_path("BARZ_GEMMA4_REFERENCE_TESTDATA"));
    let dir = barz_testing::data_path(model);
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

/// Choosing each token on the GPU, the next one started before it is read, gives the tokens
/// that decoding one at a time and taking the largest logit does, and leaves the cache where
/// that does.
#[test]
fn tokens_chosen_on_the_gpu_are_those_of_the_largest_logits() {
    use barz_gen::causal_lm::CausalLm;
    if absent("BARZ_GEMMA4_MLX") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_MLX");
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
