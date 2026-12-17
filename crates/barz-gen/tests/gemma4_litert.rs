//! Gemma 4 E2B on LiteRT's CPU, from the bundle barz converts (models/conversions/): it
//! answers a question through barz's own chat renderer, tokenizer and session, and its
//! chunked prefill agrees with decoding one token at a time.
//!
//! The bundle is test data of the checks' shell only (flake.nix, `testEnv`); a plain
//! `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::causal_lm::CausalLm;
use barz_gen::chat::{Conversation, Message, Role};
use barz_gen::models::gemma4::{
    self,
    litert::{Device, Gemma4LiteRt, Options},
};
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use std::path::PathBuf;

/// Whether this test's data is absent: the checks' shell sets it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips the test, saying
/// so; `provable check` always runs it.
fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

/// Gemma 4's stop tokens: `<eos>`, `<turn|>`, and `<|tool_response>` (a call awaiting its result).
const STOP: [u32; 3] = [1, 106, 50];

fn load(device: Device) -> (Gemma4LiteRt, Tokenizer) {
    let dir = PathBuf::from(std::env::var("BARZ_GEMMA4_BUNDLE").expect("the checks' shell sets BARZ_GEMMA4_BUNDLE"));
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_hf_json(&bundle.hf_tokenizer_json().unwrap().unwrap()).unwrap();
    let options = Options {
        max_positions: 1024,
        device,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    (Gemma4LiteRt::load(&bundle, options).unwrap(), tokenizer)
}

fn prompt(tokenizer: &Tokenizer, question: &str) -> Vec<u32> {
    let text = gemma4::render(&Conversation {
        messages: vec![Message::text(Role::User, question)],
        add_generation_prompt: true,
        ..Conversation::default()
    })
    .unwrap();
    tokenizer.encode(&text)
}

#[test]
fn answers_a_question() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let (lm, tokenizer) = load(Device::Cpu);
    let prompt = prompt(&tokenizer, "What is the capital of France? Answer in one word.");
    let mut session = Session::new(lm).unwrap();
    let mut sampler = SamplerState::new(Sampler::Greedy);
    let (out, stop) = session.generate(&prompt, 32, &STOP, &mut sampler, |_| true).unwrap();
    let text = tokenizer.decode(&out).unwrap();
    assert!(text.contains("Paris"), "answered {text:?} ({stop:?})");
    assert_eq!(stop, Stop::Token(106), "answered {text:?}");
}

#[test]
fn prefill_agrees_with_decoding_each_token() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let (mut lm, tokenizer) = load(Device::Cpu);
    let prompt = prompt(&tokenizer, "Name three primary colors.");
    let (body, last) = prompt.split_at(prompt.len() - 1);

    lm.prefill(body).unwrap();
    let chunked = lm.decode(last[0]).unwrap().to_vec();
    assert_eq!(lm.position(), prompt.len());

    lm.truncate(0).unwrap();
    for &t in body {
        lm.decode(t).unwrap();
    }
    let stepped = lm.decode(last[0]).unwrap().to_vec();

    let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    assert_eq!(argmax(&chunked), argmax(&stepped));
    let worst = chunked
        .iter()
        .zip(&stepped)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = stepped.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    assert!(
        worst <= 1e-2 * scale,
        "prefill and decode differ by {worst} (largest logit {scale})"
    );
}

/// Whether this machine can run the GPU tests: Metal on macOS; on Linux a GPU device, since
/// without one Vulkan offers only llvmpipe, which cannot hold Gemma 4's tensors.
fn no_gpu() -> bool {
    let absent = cfg!(target_os = "linux") && !std::path::Path::new("/dev/dri").exists();
    if absent {
        eprintln!("skipped: no GPU device (/dev/dri)");
    }
    absent
}

/// The logits after each of `tokens`, decoded one at a time from an empty cache.
fn stepped_logits(lm: &mut Gemma4LiteRt, tokens: &[u32]) -> Vec<Vec<f32>> {
    lm.truncate(0).unwrap();
    tokens.iter().map(|&t| lm.decode(t).unwrap().to_vec()).collect()
}

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
}

/// The largest difference between two logit vectors, relative to the largest logit: for
/// two runs that should be the same up to rounding (prefill and decode on one device).
fn relative_difference(a: &[f32], b: &[f32]) -> f32 {
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    worst / b.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
}

#[test]
fn answers_a_question_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || no_gpu() {
        return;
    }
    let (lm, tokenizer) = load(Device::Gpu);
    let prompt = prompt(&tokenizer, "What is the capital of France? Answer in one word.");
    let mut session = Session::new(lm).unwrap();
    let mut sampler = SamplerState::new(Sampler::Greedy);
    let (out, stop) = session.generate(&prompt, 32, &STOP, &mut sampler, |_| true).unwrap();
    let text = tokenizer.decode(&out).unwrap();
    assert!(text.contains("Paris"), "answered {text:?} ({stop:?})");
}

/// The GPU (fp32) runs the same model as the CPU (int8 activations): along a text of 50
/// positions, wherever the CPU is sure of the next token (at least 95%) the GPU picks the
/// same one, and the two distributions stay close on average. A wrong cache slot, mask or
/// position on either would show as drift along the text.
///
/// Where the model is unsure the two may pick differently, and at the start of a chat reply
/// they do (measured on the M5: the CPU is 99% sure of `**`, the GPU picks `Blue`). Which
/// is nearer the true model is the reference test's to measure, not this one's.
#[test]
fn the_gpu_agrees_with_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || no_gpu() {
        return;
    }
    let (mut cpu, tokenizer) = load(Device::Cpu);
    let text = "<bos>The quick brown fox jumps over the lazy dog. The quick brown fox jumps over \
                the lazy dog. The quick brown fox jumps over the lazy dog. One two three four five \
                six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen \
                eighteen nineteen twenty.";
    let tokens = tokenizer.encode(text);
    let on_cpu = stepped_logits(&mut cpu, &tokens);
    drop(cpu);
    let (mut gpu, _) = load(Device::Gpu);
    let on_gpu = stepped_logits(&mut gpu, &tokens);
    let mut total = 0.0;
    for (p, (c, g)) in on_cpu.iter().zip(&on_gpu).enumerate() {
        let (c, g) = (log_softmax(c), log_softmax(g));
        let kl: f64 = c.iter().zip(&g).map(|(a, b)| a.exp() * (a - b)).sum();
        let top = argmax_f64(&c);
        eprintln!(
            "position {p}: KL {kl:.4}, top {top} (p={:.2}) / {}",
            c[top].exp(),
            argmax_f64(&g)
        );
        if c[top].exp() >= 0.95 {
            assert_eq!(
                argmax_f64(&g),
                top,
                "the GPU's top token differs at {p}, where the CPU is sure of it"
            );
        }
        total += kl;
    }
    // Measured on the M5: 0.03.
    let mean = total / tokens.len() as f64;
    eprintln!("mean KL(CPU || GPU) {mean:.4}");
    assert!(mean <= 0.1, "mean KL(CPU || GPU) {mean:.4}");
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    logits.iter().map(|&x| x as f64 - max - sum.ln()).collect()
}

fn argmax_f64(l: &[f64]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
}

/// On the GPU too, a cache filled by prefill gives decode's logits.
#[test]
fn gpu_prefill_agrees_with_decoding_each_token() {
    if absent("BARZ_GEMMA4_BUNDLE") || no_gpu() {
        return;
    }
    let (mut lm, tokenizer) = load(Device::Gpu);
    let prompt = prompt(&tokenizer, "Name three primary colors.");
    let (body, last) = prompt.split_at(prompt.len() - 1);
    lm.prefill(body).unwrap();
    let chunked = lm.decode(last[0]).unwrap().to_vec();
    let stepped = stepped_logits(&mut lm, &prompt).pop().unwrap();
    let d = relative_difference(&chunked, &stepped);
    eprintln!("GPU prefill vs decode: relative difference {d}");
    assert_eq!(argmax(&chunked), argmax(&stepped));
    assert!(d <= 1e-2, "prefill and decode differ by {d} of the largest logit");
}
