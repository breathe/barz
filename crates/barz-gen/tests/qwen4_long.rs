//! Qwen4 on MLX over the long agent conversation Gemma 4 is measured on (`gemma4_long.rs`),
//! against transformers in float32 on the published weights
//! (nix/testdata/qwen4-long-reference.nix). Past 2,051 tokens each full layer's indexer
//! chooses which positions a token attends to: a wrong choice shows here and in no shorter
//! text. Run as an agent runs it: what the user and the tools supply prefilled, what the
//! model writes decoded, against a reference that ran it all at once.
//!
//! macOS only, on the GPU. The data is the checks' only; a plain `cargo test` skips this.
//! `--nocapture` prints the tables.
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

mod chat_cases;
mod reference;

use barz_gen::models::qwen4;
use barz_gen::models::qwen4::mlx::{Options, Qwen4Mlx, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_mlx::Device;
use reference::{Conversed, Text, absent, measure_conversation, reference};

fn inputs() -> Option<(Text, serde_json::Value)> {
    if absent("BARZ_QWEN4_LONG_REFERENCE_TESTDATA") {
        return None;
    }
    let dir = barz_testing::data_path("BARZ_QWEN4_LONG_REFERENCE_TESTDATA");
    let [text] = <[Text; 1]>::try_from(reference(&dir)).ok().expect("one conversation");
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("conversation.json")).unwrap()).unwrap();
    Some((text, cases[0].clone()))
}

const MAX_POSITIONS: usize = 32768;

#[test]
fn the_conversation_renders_as_qwen4s_template_does() {
    let Some((text, case)) = inputs() else {
        return;
    };
    let rendered = qwen4::render(&chat_cases::conversation(&case)).unwrap();
    assert!(rendered == text.text, "barz renders the long conversation otherwise");
    assert!(text.ids.len() < MAX_POSITIONS, "{} tokens", text.ids.len());
}

fn measured(weights: Weights) -> Option<Conversed> {
    let (text, _) = inputs()?;
    if absent("BARZ_QWEN4_HF") {
        return None;
    }
    if weights == Weights::Float32 {
        // Float32 true, not the M5's faster TF32 (qwen4_mlx.rs says why).
        // SAFETY: nextest gives each test its own process, whose only other thread is the
        // harness's, waiting; MLX, which reads this once, has not been used yet.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }
    let source = barz_testing::data_path("BARZ_QWEN4_HF");
    let tokenizer =
        Tokenizer::from_hf_json(&std::fs::read(source.join("tokenizer-compat/tokenizer.json")).unwrap()).unwrap();
    let mut lm = Qwen4Mlx::load(
        &source,
        Options {
            device: Device::Gpu,
            weights,
            max_positions: MAX_POSITIONS,
        },
    )
    .unwrap();
    let start = std::time::Instant::now();
    let conversed = measure_conversation(&mut lm, &text, &tokenizer, ["<tool_call>", "<|im_end|>"]);
    eprintln!(
        "{} tokens in {:.0} s, {:.1} GiB at the peak",
        text.ids.len(),
        start.elapsed().as_secs_f64(),
        barz_mlx::peak_memory() as f64 / (1u64 << 30) as f64
    );
    Some(conversed)
}

/// Every depth's measures against bounds, and how many tool calls are opened as the
/// reference opens them and made, token for token, as it makes them.
fn assert_within(c: &Conversed, min_top1: f64, max_kl: f64, min_opened: usize, min_same: usize) {
    for ((from, to), m) in c.bands.iter().filter(|(_, m)| m.positions > 0) {
        assert!(m.top1() >= min_top1, "{from}-{to}: top-1 {:.3} < {min_top1}", m.top1());
        assert!(
            m.mean_kl() <= max_kl,
            "{from}-{to}: mean KL {:.4} > {max_kl}",
            m.mean_kl()
        );
    }
    let opened = c.calls.iter().filter(|call| call.starts).count();
    let same = c.calls.iter().filter(|call| call.same).count();
    let of = c.calls.len();
    assert!(opened >= min_opened, "{opened} of {of} calls opened as the reference's");
    assert!(same >= min_same, "{same} of {of} calls the same as the reference's");
}

// Not the reference's to the last bit past 2,051 tokens, nor is transformers its own there:
// its input moved by three parts in ten million, a few tokens go to other experts and other
// groups are selected at the edge, and the distributions where the model writes move by a
// mean KL of 0.0029 past 4,096 tokens (top-1 0.979; to 7,000). Measured on the M5: top-1 by
// depth 1.000, 1.000, 0.980, 0.992, mean KL at most 0.0033; 14 calls opened, 13 the same.
// With no indexer, every position attended to: top-1 0.956 and 0.955 in the last two, mean
// KL 0.014 and 0.022, which these bounds refuse.
// Whole-model float32 (~140 GB) exceeds Linux gfx1151's 62.5 GiB GPU pool.
#[cfg(target_os = "macos")]
#[test]
fn a_long_conversation_in_float32_on_the_gpu_follows_the_reference() {
    if let Some(c) = measured(Weights::Float32) {
        assert_within(&c, 0.97, 0.008, 14, 12);
    }
}

// On the M5: top-1 by depth 0.963, 0.948, 0.964, 0.983, mean KL at most 0.030 (the first
// 27 positions; 0.014 after); 14 calls opened, 11 the same.
#[test]
fn a_long_conversation_at_8_bits_on_the_gpu_holds_to_its_end() {
    let weights = Weights::Quantized {
        bits: 8,
        group_size: 64,
    };
    if let Some(c) = measured(weights) {
        assert_within(&c, 0.92, 0.05, 13, 9);
    }
}

// On the M5 (90 s, 27.0 GiB peak): top-1 by depth 0.926, 0.922, 0.914, 0.936, mean KL
// 0.1059, 0.0550, 0.0725, 0.0553 (all: 0.923, 0.0650); 13 calls opened, 9 the same.
#[test]
fn a_long_conversation_at_4_bits_on_the_gpu_holds_to_its_end() {
    let weights = Weights::Quantized {
        bits: 4,
        group_size: 32,
    };
    if let Some(c) = measured(weights) {
        assert_within(&c, 0.88, 0.15, 12, 7);
    }
}
