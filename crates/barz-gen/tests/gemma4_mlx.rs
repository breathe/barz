//! Gemma 4 E2B on MLX, the decoder barz writes out (`models::gemma4::mlx`), measured against
//! transformers in float32 (nix/testdata/gemma4-reference.nix), as `gemma4_reference.rs`
//! measures the LiteRT bundle. Two references: on the weights Google publishes, and on its
//! quantization-aware trained ones; a model is measured against the weights it was made
//! from, and the trained ones also against the published ones, as every other conversion
//! is. On the same weights in float32 the distributions should all but coincide: what is
//! left is the order of the arithmetic.
//!
//! macOS only, on the GPU (MLX's CPU would take minutes). The data is the checks'
//! only; a plain `cargo test` skips this. `--nocapture` prints the tables.
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

mod cut_back;
mod reference;

use barz_gen::models::gemma4::mlx::{Gemma4Mlx, Options, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_mlx::Device;
use reference::{Measured, absent, assert_paths, measure, reference};

/// A reference, and the weights it was computed on, whose tokenizer made its tokens.
struct Against {
    reference: &'static str,
    weights: &'static str,
}

/// On the weights as Google publishes them.
const PUBLISHED: Against = Against {
    reference: "BARZ_GEMMA4_REFERENCE_TESTDATA",
    weights: "BARZ_GEMMA4_HF",
};

/// On the quantization-aware trained weights.
const TRAINED: Against = Against {
    reference: "BARZ_GEMMA4_QAT_REFERENCE_TESTDATA",
    weights: "BARZ_GEMMA4_QAT_HF",
};

/// The model in the folder `model` names, measured against a reference, over its tokens.
fn measured(model: &str, weights: Weights, against: Against) -> Option<Measured> {
    if absent(model) || absent(against.weights) || absent(against.reference) {
        return None;
    }
    let texts = reference(&barz_testing::data_path(against.reference));
    let source = barz_testing::data_path(against.weights);
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(source.join("tokenizer.json")).unwrap()).unwrap();
    let model_dir = barz_testing::data_path(model);
    let render_options = barz_gen::models::gemma4::RenderOptions::from_dir(&model_dir)
        .unwrap_or_else(|e| panic!("{model}: RenderOptions::from_dir failed: {e}"));
    assert!(
        !render_options.close_empty_thought,
        "{model}: E2B chat_template.jinja must keep close_empty_thought = false"
    );
    let mut lm = Gemma4Mlx::load(
        &model_dir,
        Options {
            device: Device::Gpu,
            weights,
            max_positions: 1024,
        },
    )
    .unwrap();
    Some(measure(&mut lm, &texts, &tokenizer))
}

/// Every text's measures those of the same computation.
fn coincide(measured: &Measured) {
    for (name, _, m) in &measured.rows {
        assert!(m.top1() >= 0.98, "{name}: top-1 agreement {:.3}", m.top1());
        assert!(m.mean_kl() <= 0.01, "{name}: mean KL {:.4}", m.mean_kl());
    }
    // Measured on the M5: mean KL 0.000003, largest 0.00003, every top token the same.
    assert_paths(&measured.paths, 1.0, 1e-4, 1e-3);
}

/// A prefilled cache as near the decoded one as MLX's kernels in 16-bit floats make it:
/// a batch of rows and one row are not the same kernels (quantized matrices, attention).
/// Measured on the M5, at the cuts: every top token the same; mean KL 0.0032, largest 0.031
/// with the published weights rounded, 0.0005 and 0.0022 with the trained ones.
fn near_in_16_bits(measured: &Measured) {
    assert_paths(&measured.paths, 0.96, 0.01, 0.1);
}

#[test]
fn next_token_distributions_in_float32_on_the_gpu_are_the_references() {
    if let Some(measured) = measured("BARZ_GEMMA4_HF", Weights::Float32, PUBLISHED) {
        coincide(&measured);
    }
}

#[test]
fn next_token_distributions_of_the_trained_weights_in_float32_on_the_gpu_are_their_references() {
    if let Some(measured) = measured("BARZ_GEMMA4_QAT_HF", Weights::Float32, TRAINED) {
        coincide(&measured);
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
    let Some(measured) = measured("BARZ_GEMMA4_MLX", Weights::Stored, PUBLISHED) else {
        return;
    };
    near_in_16_bits(&measured);
    let (_, _, all) = measured.rows.last().unwrap();
    assert!(all.top1() >= 0.72, "top-1 agreement {:.3}", all.top1());
    assert!(all.mean_kl() <= 0.67, "mean KL {:.4}", all.mean_kl());
    assert!(all.ppl_ratio() <= 1.3, "perplexity ratio {:.4}", all.ppl_ratio());
}

// Google's quantization-aware trained weights as MLX's 4 bits, exactly
// (models/conversions/gemma-4-e2b-it-qat-mlx.nix), against their own reference: top-1 0.986,
// mean KL 0.0007, perplexity ratio 1.0007. What is left is the arithmetic in 16-bit floats,
// not the rounding: in float32 the trained weights are their reference.
#[test]
fn next_token_distributions_at_4_bits_trained_for_them_on_the_gpu_are_their_references() {
    let Some(measured) = measured("BARZ_GEMMA4_MLX_QAT", Weights::Stored, TRAINED) else {
        return;
    };
    near_in_16_bits(&measured);
    let (_, _, all) = measured.rows.last().unwrap();
    assert!(all.top1() >= 0.97, "top-1 agreement {:.3}", all.top1());
    assert!(all.mean_kl() <= 0.005, "mean KL {:.4}", all.mean_kl());
    assert!(
        (all.ppl_ratio() - 1.0).abs() <= 0.02,
        "perplexity ratio {:.4}",
        all.ppl_ratio()
    );
}

// The same against the published model's reference, as every other conversion is measured:
// top-1 0.853, mean KL 0.225, perplexity ratio 0.335, where the trained weights in float32
// are 0.854, 0.224 and 0.335, and `mlx-lm`'s rounding of them was 0.824, 0.280 and 0.346.
// What is left is that they are another model, not the rounding. (And a better one at these
// texts, as the perplexity says: the reference, tuned for chat, finds plain prose hard, at
// 57 to 82.)
#[test]
fn next_token_distributions_at_4_bits_trained_for_them_on_the_gpu_are_near_the_published_references() {
    let Some(measured) = measured("BARZ_GEMMA4_MLX_QAT", Weights::Stored, PUBLISHED) else {
        return;
    };
    near_in_16_bits(&measured);
    let (_, _, all) = measured.rows.last().unwrap();
    assert!(all.top1() >= 0.83, "top-1 agreement {:.3}", all.top1());
    assert!(all.mean_kl() <= 0.25, "mean KL {:.4}", all.mean_kl());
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

/// A question on the side leaves the conversation's cache as it was, to the bit: what is
/// decoded after it is what would have been without it.
#[test]
fn a_question_on_the_side_leaves_the_cache_as_it_was_on_the_gpu() {
    use barz_gen::causal_lm::{CausalLm, Input};
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    if absent("BARZ_GEMMA4_MLX") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_MLX");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let options = Options {
        device: Device::Gpu,
        weights: Weights::Stored,
        max_positions: 1024,
    };
    let mut session = Session::new(Gemma4Mlx::load(&dir, options).unwrap()).unwrap();
    let text = |text: &str| Input::tokens(&tokenizer.encode(text));
    let generate = |session: &mut Session<Gemma4Mlx>, prompt: &[Input], tokens| {
        let mut greedy = SamplerState::new(Sampler::Greedy);
        session.generate(prompt, tokens, &[], &mut greedy, |_| true).unwrap().0
    };
    // Generated, not only fed: the decoder has then run ahead into the cache.
    let mut conversation = text("The three primary colours are");
    let written = generate(&mut session, &conversation, 24);
    conversation.extend(Input::tokens(&written));
    // Enough of a question to grow the cache's buffers, and to write over all it holds.
    let question = text(&"The capital of France is a city on a river. ".repeat(30));
    assert!(question.len() > 256);

    let mut runs = Vec::new();
    for aside in [false, true] {
        session.feed(&conversation).unwrap();
        if aside {
            let answer = session.aside(|session| Ok(generate(session, &question, 8))).unwrap();
            assert_eq!(answer.len(), 8);
        }
        let mut on = conversation.clone();
        on.extend(text(", and mixing"));
        let logits = session.feed(&on).unwrap().to_vec();
        assert_eq!(
            session.last_plan().unwrap().keep,
            conversation.len(),
            "nothing run again"
        );
        runs.push((logits, generate(&mut session, &on, 24)));
    }
    assert!(
        runs[0] == runs[1],
        "the conversation went on otherwise after the question"
    );

    // Another model's cache is refused.
    let mut lm = Gemma4Mlx::load(&dir, options).unwrap();
    assert!(lm.restore(&barz_gen::causal_lm::Saved(Box::new(1))).is_err());
}

#[test]
fn a_cache_cut_back_keeps_no_trace_of_what_went_on_the_gpu() {
    if absent("BARZ_GEMMA4_MLX") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_MLX");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let options = Options {
        device: Device::Gpu,
        weights: Weights::Stored,
        max_positions: 1024,
    };
    let mut lm = Gemma4Mlx::load(&dir, options).unwrap();
    // In 16-bit floats the kept part, run in a piece of another size, is rounded otherwise.
    cut_back::assert_cut_back_leaves_no_trace(&mut lm, &tokenizer, 0.03);
}
