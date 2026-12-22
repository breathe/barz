//! Qwen4 on MLX, the decoder barz writes out (`models::qwen4::mlx`), measured against
//! transformers in float32 (nix/testdata/qwen4-reference.nix), on the weights Alibaba
//! publishes. In float32 the residual streams after every layer, and the distributions,
//! should all but coincide with the reference's: what is left is the order of the
//! arithmetic.
//!
//! macOS only, on the GPU: its recurrence is a Metal kernel. Each test puts the whole model
//! on the GPU, 70 GB in 16-bit floats. The data is the checks' only; a plain `cargo test`
//! skips this. `--nocapture` prints the tables.
#![cfg(all(feature = "mlx", target_os = "macos"))]

mod reference;

use barz_gen::models::qwen4::mlx::{Options, Qwen4Mlx, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_mlx::Device;
use reference::{Measured, absent, assert_paths, measure, reference};
use std::path::Path;

fn load(weights: Weights) -> Option<(Qwen4Mlx, Tokenizer, std::path::PathBuf)> {
    if absent("BARZ_QWEN4_HF") || absent("BARZ_QWEN4_REFERENCE_TESTDATA") {
        return None;
    }
    // MLX multiplies float32 matrices of more than one row in TF32 on the M5 by default
    // (about 1e-4 of the terms' sum, against 2e-8 for one row): a prefill then departs from
    // decoding, and the delta-rule layers carry it on. Float32 here means float32. Each test
    // is its own process (nextest), and this precedes any use of MLX.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    let source = barz_testing::data_path("BARZ_QWEN4_HF");
    let tokenizer =
        Tokenizer::from_hf_json(&std::fs::read(source.join("tokenizer-compat/tokenizer.json")).unwrap()).unwrap();
    let start = std::time::Instant::now();
    let lm = Qwen4Mlx::load(
        &source,
        Options {
            device: Device::Gpu,
            weights,
            max_positions: 2048,
        },
    )
    .unwrap();
    eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f64());
    Some((lm, tokenizer, barz_testing::data_path("BARZ_QWEN4_REFERENCE_TESTDATA")))
}

/// The reference's residual streams after each layer, for its first text's first tokens:
/// the text's name, the tokens and, per layer, the streams.
fn reference_layers(dir: &Path) -> (String, usize, Vec<Vec<f32>>) {
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("index.json")).unwrap()).unwrap();
    let layers = &index["layers"];
    let (tokens, count, width) = (
        layers["tokens"].as_u64().unwrap() as usize,
        layers["layers"].as_u64().unwrap() as usize,
        layers["width"].as_u64().unwrap() as usize,
    );
    let bytes = std::fs::read(dir.join(layers["file"].as_str().unwrap())).unwrap();
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(floats.len(), tokens * count * width);
    let per_layer = floats.chunks_exact(tokens * width).map(<[f32]>::to_vec).collect();
    (layers["text"].as_str().unwrap().to_string(), tokens, per_layer)
}

/// How far `ours` is from `theirs`: the norm of the difference over theirs, and the worst
/// position's cosine, for positions of `width`.
fn apart(ours: &[f32], theirs: &[f32], width: usize) -> (f64, f64) {
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
    let relative =
        norm(&mut ours.iter().zip(theirs).map(|(a, b)| (a - b) as f64)) / norm(&mut theirs.iter().map(|&b| b as f64));
    let worst = ours
        .chunks_exact(width)
        .zip(theirs.chunks_exact(width))
        .map(|(a, b)| {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
            dot / (norm(&mut a.iter().map(|&x| x as f64)) * norm(&mut b.iter().map(|&y| y as f64)))
        })
        .fold(1.0, f64::min);
    (relative, worst)
}

#[test]
fn residual_streams_in_float32_on_the_gpu_are_the_references() {
    let Some((lm, tokenizer, dir)) = load(Weights::Float32) else {
        return;
    };
    let texts = reference(&dir);
    let (name, tokens, theirs) = reference_layers(&dir);
    let text = texts.iter().find(|t| t.name == name).unwrap();
    assert_eq!(tokenizer.encode(&text.text)[..tokens], text.ids[..tokens]);
    let ours = lm.layer_streams(&text.ids[..tokens]).unwrap();
    assert_eq!(ours.len(), theirs.len());
    let width = theirs[0].len() / tokens;
    eprintln!("{:>5} {:>12} {:>12}", "layer", "relative", "worst cos");
    let mut worst = (0.0f64, 1.0f64);
    for (layer, (ours, theirs)) in ours.iter().zip(&theirs).enumerate() {
        let (relative, cosine) = apart(ours, theirs, width);
        eprintln!("{layer:>5} {relative:>12.2e} {cosine:>12.8}");
        worst = (worst.0.max(relative), worst.1.min(cosine));
    }
    assert!(worst.0 < 1e-3, "a layer's streams {:.2e} from the reference's", worst.0);
    assert!(worst.1 > 0.99999, "a position's streams at cosine {:.8}", worst.1);
}

/// The model measured against the reference over its texts.
fn measured(weights: Weights) -> Option<Measured> {
    let (mut lm, tokenizer, dir) = load(weights)?;
    let texts = reference(&dir);
    Some(measure(&mut lm, &texts, &tokenizer))
}

#[test]
fn next_token_distributions_in_float32_on_the_gpu_are_the_references() {
    let Some(measured) = measured(Weights::Float32) else {
        return;
    };
    for (name, _, m) in &measured.rows {
        assert!(m.top1() >= 0.98, "{name}: top-1 agreement {:.3}", m.top1());
        assert!(m.mean_kl() <= 0.01, "{name}: mean KL {:.4}", m.mean_kl());
    }
    assert_paths(&measured.paths, 1.0, 1e-4, 1e-3);
}

/// Asserts that the model with `weights` is as close to the float reference as `top1` and
/// `mean_kl` say over every text decoded, and that its prefills and decodes agree as 16-bit
/// arithmetic lets them.
fn assert_follows(weights: Weights, top1: f64, mean_kl: f64) {
    let Some(measured) = measured(weights) else {
        return;
    };
    let (_, _, m) = measured.rows.iter().find(|(name, ..)| name == "all decoded").unwrap();
    assert!(m.top1() >= top1, "top-1 agreement {:.3} < {top1}", m.top1());
    assert!(m.mean_kl() <= mean_kl, "mean KL {:.4} > {mean_kl}", m.mean_kl());
    assert_paths(&measured.paths, 0.89, 0.04, 0.3);
}

#[test]
fn next_token_distributions_in_the_published_floats_on_the_gpu_follow_the_references() {
    assert_follows(Weights::Stored, 0.92, 0.04);
}

#[test]
fn next_token_distributions_at_8_bits_on_the_gpu_follow_the_references() {
    let weights = Weights::Quantized {
        bits: 8,
        group_size: 64,
    };
    assert_follows(weights, 0.92, 0.04);
}

#[test]
fn next_token_distributions_at_4_bits_on_the_gpu_follow_the_references() {
    let weights = Weights::Quantized {
        bits: 4,
        group_size: 32,
    };
    assert_follows(weights, 0.85, 0.14);
}
