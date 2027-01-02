//! Qwen4-35B-A3B on LiteRT, from Google's published LiteRT-LM bundle
//! (models/sources/qwen4-35b-a3b-litertlm-google.nix), over the long agent conversation
//! (25,543 tokens, past 2,051 where Qwen4's attention indexer selects positions), measured
//! against transformers in float32 on Alibaba's published weights
//! (nix/testdata/qwen4-long-reference.nix).
//!
//! Kept in its own test binary apart from `qwen4_long.rs` so `provable` does not couple
//! `BARZ_QWEN4_BUNDLE` with `BARZ_QWEN4_HF`. macOS only (where the reference test data is
//! built), on the GPU (`tests-gpu`). `--nocapture` prints the tables.
#![cfg(all(
    feature = "litert",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

mod reference;

use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use reference::{Conversed, Text, absent, measure_conversation, reference};

const MAX_POSITIONS: usize = 32768;

fn inputs() -> Option<(Text, Bundle, Tokenizer)> {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_QWEN4_LONG_REFERENCE_TESTDATA") {
        return None;
    }
    let dir = barz_testing::data_path("BARZ_QWEN4_LONG_REFERENCE_TESTDATA");
    let [text] = <[Text; 1]>::try_from(reference(&dir)).ok().expect("one conversation");
    let bundle = Bundle::open(barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    Some((text, bundle, tokenizer))
}

fn assert_within(c: &Conversed, min_top1: f64, max_kl: f64, max_ppl_ratio: f64, min_opened: usize, min_same: usize) {
    // Every depth band (including all three past the 2,051-token indexer threshold) must be
    // populated and within bounds.
    for ((from, to), m) in &c.bands {
        assert!(m.positions > 0, "{from}-{to}: expected measured positions");
        assert!(m.top1() >= min_top1, "{from}-{to}: top-1 {:.3} < {min_top1}", m.top1());
        assert!(
            m.mean_kl() <= max_kl,
            "{from}-{to}: mean KL {:.4} > {max_kl}",
            m.mean_kl()
        );
        assert!(
            m.ppl_ratio() <= max_ppl_ratio,
            "{from}-{to}: perplexity ratio {:.4} > {max_ppl_ratio}",
            m.ppl_ratio()
        );
    }
    let opened = c.calls.iter().filter(|call| call.starts).count();
    let same = c.calls.iter().filter(|call| call.same).count();
    let of = c.calls.len();
    assert!(opened >= min_opened, "{opened} of {of} calls opened as the reference's");
    assert!(same >= min_same, "{same} of {of} calls the same as the reference's");
}

// Measured on the M5 GPU twice (identical to every printed digit; 84–95 s, 18.4–18.5 GiB
// peak) over 25,543 tokens (1,549 written), Google's bundle against transformers float32:
//   0-1024 (27):      top-1 0.926, mean KL 0.0692 (max 1.381 @453), ppl ratio 1.0223
//   1024-4096 (116):  top-1 0.914, mean KL 0.1008 (max 0.812 @3444), ppl ratio 0.9656
//   4096-16384 (800): top-1 0.910, mean KL 0.0924 (max 2.379 @16302), ppl ratio 1.0421
//   16384-32768 (606):top-1 0.927, mean KL 0.0937 (max 2.201 @18507), ppl ratio 1.0022
//   all (1,549):      top-1 0.917, mean KL 0.0931, ppl ratio 1.0201
//   tool calls: 13 of 14 opened, 10 of 14 token-for-token identical (compare MLX 4-bit g32:
//   0.926/0.922/0.914/0.936, mean KL 0.1059/0.0550/0.0725/0.0553, 13 opened, 9 identical).
// No degradation past the 2,051-token indexer threshold. Identical repeats bound variance
// on this Mac alone; bounds leave headroom for another macOS, Metal or LiteRT version.
#[test]
fn a_long_conversation_on_the_bundle_on_the_gpu_holds_to_its_end() {
    let Some((text, bundle, tokenizer)) = inputs() else {
        return;
    };
    if !barz_testing::gpu_present() {
        return;
    }
    assert!(text.ids.len() < MAX_POSITIONS, "{} tokens", text.ids.len());
    let options = Options {
        max_positions: MAX_POSITIONS,
        device: Device::Gpu,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    let start = std::time::Instant::now();
    let mut lm = barz_testing::on_gpu_hardware(|| BundleLm::load(&bundle, options).unwrap());
    let conversed = measure_conversation(&mut lm, &text, &tokenizer, ["<tool_call>", "<|im_end|>"]);
    let mem = barz_testing::memory();
    eprintln!(
        "{} tokens in {:.0} s, {:.1} GiB peak",
        text.ids.len(),
        start.elapsed().as_secs_f64(),
        mem.peak as f64 / (1u64 << 30) as f64
    );
    assert_within(&conversed, 0.87, 0.16, 1.15, 12, 8);
}
