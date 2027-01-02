//! Gemma 4 E2B over a long agent conversation, against transformers in float32 on the
//! published weights (nix/testdata/gemma4-long-reference.nix): 25,852 tokens, fifteen
//! turns with tool calls whose results are barz's own documents and sources. Run as an agent
//! runs it: what the user and the tools supply prefilled, what the model writes decoded, the
//! cache growing through it all. Measured by depth (`reference::BANDS`), over the positions
//! where the model writes, and at each tool call, whether barz opens it and writes the same
//! call as the reference: so a model that holds up at a thousand tokens and falls apart at
//! twenty thousand, or whose calls fail after the fifth turn, is seen.
//!
//! The data is the checks' only; a plain `cargo test` skips this. Not on
//! aarch64-linux, which has no converter to make the reference. `--nocapture` prints the
//! tables.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

mod chat_cases;
mod reference;

use barz_gen::models::gemma4;
use reference::{Conversed, Text, absent, measure_conversation, reference};

/// The reference's conversation, and the conversation it was rendered from.
fn inputs() -> Option<(Text, serde_json::Value)> {
    if absent("BARZ_GEMMA4_LONG_REFERENCE_TESTDATA") {
        return None;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_LONG_REFERENCE_TESTDATA");
    let [text] = <[Text; 1]>::try_from(reference(&dir)).ok().expect("one conversation");
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("conversation.json")).unwrap()).unwrap();
    Some((text, cases[0].clone()))
}

/// The tokens that open a tool call and hand over to the tools.
const CALL: [&str; 2] = ["<|tool_call>", "<|tool_response>"];

/// The positions a model is measured to, the most its cache is given.
const MAX_POSITIONS: usize = 32768;

#[test]
fn the_conversation_renders_as_gemma4s_template_does() {
    let Some((text, case)) = inputs() else {
        return;
    };
    let rendered = gemma4::render(&chat_cases::conversation(&case)).unwrap();
    assert!(rendered == text.text, "barz renders the long conversation otherwise");
    assert!(text.ids.len() < MAX_POSITIONS, "{} tokens", text.ids.len());
}

/// Every band's and every call's measures, against bounds: the least top-1 and the largest
/// mean KL of any band, and the least of the 14 tool calls opened as the reference opens them
/// and made, token for token, as it makes them. Bounding every band, and not only the whole,
/// is what catches a model that holds up early and falls apart deep.
fn assert_within(c: &Conversed, min_top1: f64, max_kl: f64, min_opened: usize, min_same: usize) {
    for ((from, to), m) in &c.bands {
        if m.positions == 0 {
            continue;
        }
        assert!(m.top1() >= min_top1, "{from}-{to}: top-1 {:.3} < {min_top1}", m.top1());
        assert!(
            m.mean_kl() <= max_kl,
            "{from}-{to}: mean KL {:.4} > {max_kl}",
            m.mean_kl()
        );
    }
    let opened = c.calls.iter().filter(|call| call.starts).count();
    let same = c.calls.iter().filter(|call| call.same).count();
    assert!(
        opened >= min_opened,
        "{opened} of {} calls opened as the reference opens them",
        c.calls.len()
    );
    assert!(
        same >= min_same,
        "{same} of {} calls the same as the reference's",
        c.calls.len()
    );
}

#[cfg(feature = "litert")]
mod litert {
    use super::*;
    use barz_gen::bundle::{BundleLm, Device, Options};
    use barz_gen::tokenizer::Tokenizer;
    use barz_litert::{EnvironmentOptions, LogSeverity};
    use barz_litertlm::Bundle;

    fn measured(device: Device) -> Option<Conversed> {
        let (text, _) = inputs()?;
        if absent("BARZ_GEMMA4_BUNDLE") {
            return None;
        }
        let bundle = Bundle::open(barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm")).unwrap();
        let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
        let options = Options {
            max_positions: MAX_POSITIONS,
            device,
            environment: EnvironmentOptions {
                min_log_severity: Some(LogSeverity::Warning),
                ..EnvironmentOptions::default()
            },
            ..Options::default()
        };
        let load = || BundleLm::load(&bundle, options).unwrap();
        let mut lm = match device {
            Device::Gpu => barz_testing::on_gpu_hardware(load),
            Device::Cpu => load(),
        };
        Some(measure_conversation(&mut lm, &text, &tokenizer, CALL))
    }

    // Measured on the M5 (25,852 tokens, 1,413 positions the model writes), top-1 by depth
    // 0.842, 0.802, 0.821, 0.843 and mean KL at most 0.496 (1-4k): no worse at 16-26k than at
    // 4k. Of 14 tool calls, 12 opened as the reference opens them and 6 made token for token
    // as it makes them, the misses at every depth, from the first turn on. On x86_64-linux
    // (Zen 5, whose kernels multiply otherwise) 0.842, 0.792, 0.812, 0.834, 0.490; 11 opened
    // and 4 the same: as near, and one other token in a call is enough for it not to be the
    // same, so that count is bounded low. The bands and the calls opened tell a collapse.
    #[test]
    fn a_long_conversation_on_the_bundle_holds_to_its_end() {
        if let Some(c) = measured(Device::Cpu) {
            assert_within(&c, 0.75, 0.65, 11, 3);
        }
    }

    // On the GPU (fp32), the M5: top-1 by depth 0.895, 0.802, 0.826, 0.836, mean KL at most
    // 0.513; 12 calls opened, 5 the same.
    #[test]
    fn a_long_conversation_on_the_bundle_on_the_gpu_holds_to_its_end() {
        if !barz_testing::gpu_present() {
            return;
        }
        if let Some(c) = measured(Device::Gpu) {
            assert_within(&c, 0.74, 0.68, 11, 3);
        }
    }
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mlx {
    use super::*;
    use barz_gen::models::gemma4::mlx::{Gemma4Mlx, Options, Weights};
    use barz_gen::tokenizer::Tokenizer;
    use barz_mlx::Device;

    fn measured(model: &str, weights: Weights) -> Option<Conversed> {
        let (text, _) = inputs()?;
        if absent(model) || absent("BARZ_GEMMA4_HF") {
            return None;
        }
        let published = barz_testing::data_path("BARZ_GEMMA4_HF");
        let tokenizer = Tokenizer::from_hf_json(&std::fs::read(published.join("tokenizer.json")).unwrap()).unwrap();
        let mut lm = Gemma4Mlx::load(
            &barz_testing::data_path(model),
            Options {
                device: Device::Gpu,
                weights,
                max_positions: MAX_POSITIONS,
            },
        )
        .unwrap();
        Some(measure_conversation(&mut lm, &text, &tokenizer, CALL))
    }

    // Measured on the M5: top-1 by depth 1.000, 1.000, 0.998, 1.000, mean KL at most 0.0001;
    // every call opened and made as the reference's. The same computation to the end.
    #[test]
    fn a_long_conversation_in_float32_on_the_gpu_is_the_references() {
        if let Some(c) = measured("BARZ_GEMMA4_HF", Weights::Float32) {
            assert_within(&c, 0.99, 0.002, 14, 14);
        }
    }

    // The published weights rounded to 4 bits, on the M5: top-1 by depth 0.895, 0.821, 0.824,
    // 0.845, mean KL at most 0.476; 11 calls opened, 6 the same.
    #[test]
    fn a_long_conversation_at_4_bits_on_the_gpu_holds_to_its_end() {
        if let Some(c) = measured("BARZ_GEMMA4_MLX", Weights::Stored) {
            assert_within(&c, 0.77, 0.65, 10, 5);
        }
    }

    // The trained weights as MLX's 4 bits exactly, against the published model's reference,
    // on the M5: top-1 by depth 0.895, 0.925, 0.882, 0.899, mean KL at most 0.155; 13 calls
    // opened, 8 the same: the closest of the 4-bit models, at every depth.
    #[test]
    fn a_long_conversation_at_4_bits_trained_for_them_on_the_gpu_holds_to_its_end() {
        if let Some(c) = measured("BARZ_GEMMA4_MLX_QAT", Weights::Stored) {
            assert_within(&c, 0.84, 0.22, 12, 7);
        }
    }
}
