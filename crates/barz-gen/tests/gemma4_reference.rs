//! Gemma 4 E2B on LiteRT's CPU, from the bundle barz converts (int4 weights), measured
//! against transformers on the original weights in float32 (nix/testdata/gemma4-reference.nix):
//! how far barz's next-token distributions are from the reference's, over a fixed set of
//! texts (crates/barz-gen/testdata/gemma4-reference-texts.json).
//!
//! Teacher-forced, as the reference is: every token of a text is decoded in turn, giving the
//! next token's logits at every position. Per text:
//!
//! - top-1: how often barz's most likely next token is the reference's;
//! - KL(ref || barz), mean and largest over positions, over the reference's top 64 tokens plus
//!   one bucket for all the rest (each side's own mass outside those 64). Bucketing keeps the
//!   mass barz puts elsewhere in view, and makes it a lower bound of the full KL;
//! - the perplexity ratio: exp(barz's mean NLL of the actual next tokens - the reference's).
//!
//! Then the long text again, prefilled but for its last tokens, which are decoded: the same
//! measures over those positions, through the 1024-row prefill. And each text prefilled to
//! four cuts through it, the token at each decoded: measured against the reference, and
//! against barz's own decoded distribution there, which it must be (`reference::Paths`).
//!
//! The data is the checks' shell's only (flake.nix, `testEnv`); a plain `cargo test` skips
//! this. Not on aarch64-linux, which has no converter. `--nocapture` prints the table.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

mod reference;

use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use reference::{Measured, Text, absent, assert_paths, measure, reference};

// Measured on the Mac (Apple M5, LiteRT's CPU through XNNPACK), the bundle of
// models/conversions/gemma-4-e2b-it.nix against transformers 5.22.1, torch 2.15.0:
//
//   text                         tokens  top-1  KL mean   KL max  ppl ratio
//   chat                            347  0.749   0.5666   10.081     1.0538
//   prose                           333  0.648   0.7944    8.520     0.9596
//   rust                            434  0.898   0.3153   12.003     0.7714
//   french                          328  0.749   0.7549   10.424     1.0187
//   japanese                        225  0.732   0.8016   20.520     1.2281
//   arithmetic                      441  0.898   0.2240    5.631     1.0543
//   long                            982  0.673   0.7272   12.189     1.0834
//   long (prefilled, last 64)       982  0.672   0.7887    8.840     1.0987
//   all decoded                    3090  0.755   0.5951   20.520     1.0150
//
// That distance is the bundle's int4 weights: transformers itself, its linear layers'
// weights rounded to int4 in blocks of 32, is as far from the float32 reference (mean KL:
// chat 0.58, prose 0.75, rust 0.35, japanese 0.78). That is the same on every CPU, so the
// bounds over all decoded positions are close to what was measured: x86's kernels round
// differently, which moves these little. The bounds per text are looser, for the noise of a
// few hundred positions. Under faults, on the M5: positions off by one (`input_pos` + 1)
// took all decoded to 0.722 top-1 and 0.727 mean KL; zero per-layer embeddings, every text
// below 0.65 top-1 and past 1.9 mean KL; a mask one slot too long (a prefill row sees the
// next token), the prefilled tail's perplexity ratio to 1.58. The largest KL at one position
// is printed, not bounded: it is where an overconfident reference meets quantization noise,
// and it moves the most.
//
// On x86 (max-framework, Zen 5) the CPU measured: all decoded 0.751 top-1, 0.599 mean KL, as
// on the M5, but the short Japanese text moved most (perplexity ratio 1.47, mean KL 0.96).
// So the per-text bounds allow for that, and the prefilled tail, the one row the mask fault
// moves, has a tight bound of its own (measured 1.10 on the M5, 1.09 on Zen 5). The GPU
// (fp32), on the M5: all decoded 0.764 top-1, 0.545 mean KL.
/// The least top-1 agreement over all decoded positions.
const MIN_TOP1_ALL: f64 = 0.73;
/// The largest mean KL(ref || barz) over all decoded positions, in nats.
const MAX_MEAN_KL_ALL: f64 = 0.64;
/// The least top-1 agreement of any one text.
const MIN_TOP1: f64 = 0.55;
/// The largest mean KL(ref || barz) of any one text, in nats.
const MAX_MEAN_KL: f64 = 1.1;
/// The largest perplexity ratio of any one text.
const MAX_PPL_RATIO: f64 = 1.6;
/// The largest perplexity ratio of the long text's prefilled tail.
const MAX_PPL_RATIO_PREFILLED: f64 = 1.3;

/// The texts, the bundle and its tokenizer, or `None` (saying why) where the data is absent.
fn inputs() -> Option<(Vec<Text>, Bundle, Tokenizer)> {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_REFERENCE_TESTDATA") {
        return None;
    }
    let texts = reference(&barz_testing::data_path("BARZ_GEMMA4_REFERENCE_TESTDATA"));
    let dir = barz_testing::data_path("BARZ_GEMMA4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    Some((texts, bundle, tokenizer))
}

fn options(device: Device) -> Options {
    Options {
        max_positions: 1024,
        device,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    }
}

/// Asserts the bounds: each text's, then those of all decoded positions (the last row), then
/// that a prefilled cache is the decoded one: the float32 cache, and on the CPU XNNPACK's
/// consistent arithmetic, make them the same computation, and a session's reuse of a cache
/// rests on it. Measured on the M5, CPU and GPU: no difference at all.
fn assert_within(measured: &Measured) {
    assert_paths(&measured.paths, 1.0, 1e-6, 1e-5);
    let (all, texts) = measured.rows.split_last().unwrap();
    for (name, _, m) in texts {
        assert!(
            m.top1() >= MIN_TOP1,
            "{name}: top-1 agreement {:.3} < {MIN_TOP1}",
            m.top1()
        );
        assert!(
            m.mean_kl() <= MAX_MEAN_KL,
            "{name}: mean KL {:.4} > {MAX_MEAN_KL}",
            m.mean_kl()
        );
        let max_ppl = if name.contains("prefilled") {
            MAX_PPL_RATIO_PREFILLED
        } else {
            MAX_PPL_RATIO
        };
        assert!(
            m.ppl_ratio() <= max_ppl,
            "{name}: perplexity ratio {:.4} > {max_ppl}",
            m.ppl_ratio()
        );
    }
    let all = &all.2;
    assert!(
        all.top1() >= MIN_TOP1_ALL,
        "all decoded: top-1 agreement {:.3} < {MIN_TOP1_ALL}",
        all.top1()
    );
    assert!(
        all.mean_kl() <= MAX_MEAN_KL_ALL,
        "all decoded: mean KL {:.4} > {MAX_MEAN_KL_ALL}",
        all.mean_kl()
    );
}

#[test]
fn next_token_distributions_match_the_reference() {
    let Some((texts, bundle, tokenizer)) = inputs() else {
        return;
    };
    let mut lm = BundleLm::load(&bundle, options(Device::Cpu)).unwrap();
    assert_within(&measure(&mut lm, &texts, &tokenizer));
}

/// The GPU (fp32), against the same reference and within the same bounds.
#[test]
fn next_token_distributions_on_the_gpu_match_the_reference() {
    let Some((texts, bundle, tokenizer)) = inputs() else {
        return;
    };
    if !barz_testing::gpu_present() {
        return;
    }
    let mut lm = barz_testing::on_gpu_hardware(|| BundleLm::load(&bundle, options(Device::Gpu)).unwrap());
    assert_within(&measure(&mut lm, &texts, &tokenizer));
}
