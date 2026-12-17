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
    litert::{Gemma4LiteRt, Options},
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

fn load() -> (Gemma4LiteRt, Tokenizer) {
    let dir = PathBuf::from(std::env::var("BARZ_GEMMA4_BUNDLE").expect("the checks' shell sets BARZ_GEMMA4_BUNDLE"));
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_hf_json(&bundle.hf_tokenizer_json().unwrap().unwrap()).unwrap();
    let options = Options {
        max_positions: 1024,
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
    let (lm, tokenizer) = load();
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
    let (mut lm, tokenizer) = load();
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
