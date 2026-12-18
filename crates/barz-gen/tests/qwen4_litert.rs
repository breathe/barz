//! Qwen4-35B-A3B on LiteRT's CPU, from the bundle published for LiteRT-LM
//! (models/sources/qwen4-35b-a3b-litertlm-google.nix): a model whose cache barz's driver
//! had not met. Thirty of its layers keep a state of fixed size, its per-layer embedder
//! reads a token with the two before it, and its cache can be emptied but not cut back. It
//! answers through barz's tokenizer and session, its batched prefill agrees with running
//! one position at a time, and a session that would have cut its cache back runs it again
//! from the start, to the same logits.
//!
//! The prompts are written out in the model's chat format (ChatML, with its reasoning
//! effort): barz has no renderer for this family yet. The bundle is test data of the
//! checks' shell only (flake.nix, `testEnv`); a plain `cargo test` skips these. Not on
//! aarch64-linux, which has no converter environment for the tokenizer's reference.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::bundle::{BundleLm, Options};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;

fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

fn load() -> (BundleLm, Tokenizer) {
    let dir = barz_testing::data_path("BARZ_QWEN4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let mut options = Options {
        max_positions: 1024,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Error),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    // Eight threads: on one, the default, a model this size writes a token in seconds.
    // What is compared below is compared within one run, at one thread count.
    options.cpu.num_threads = Some(8);
    (BundleLm::load(&bundle, options).unwrap(), tokenizer)
}

/// A user's turn in Qwen4's chat format, the model's turn opened, without thinking.
fn prompt(tokenizer: &Tokenizer, question: &str) -> Vec<Input> {
    Input::tokens(&tokenizer.encode(&format!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    )))
}

fn greatest(logits: &[f32]) -> usize {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap()
}

#[test]
fn the_bundles_tokenizer_is_the_references() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let bundle = Bundle::open(barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm")).unwrap();
    let ours = Tokenizer::from_bundle(&bundle).unwrap();
    let reference = barz_testing::data_path("BARZ_QWEN4_TOKENIZER_TESTDATA");
    let read = |name: &str| std::fs::read_to_string(reference.join(name)).unwrap();
    let (inputs, ids) = (read("inputs.txt"), read("ids"));
    let mut checked = 0;
    for (input, want) in inputs.split('\n').zip(ids.split('\n')) {
        let want: Vec<u32> = want.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(ours.encode(input), want, "{input:?}");
        checked += 1;
    }
    assert!(checked > 50, "only {checked} inputs");
}

#[test]
fn answers_and_runs_again_from_the_start_what_it_cannot_cut_back() {
    if absent("BARZ_QWEN4_BUNDLE") {
        return;
    }
    let (lm, tokenizer) = load();
    assert!(!lm.rewindable(), "its layers' states cannot be cut back");
    assert_eq!(lm.vocab_size(), 248320);
    let stop = [tokenizer.piece_to_id("<|im_end|>").unwrap()];
    let mut session = Session::new(lm).unwrap();
    let mut sampler = SamplerState::new(Sampler::Greedy);

    // A short prompt, too few positions for any batched prefill: one at a time.
    let france = prompt(&tokenizer, "What is the capital of France? Answer in one word.");
    let (out, stopped) = session.generate(&france, 16, &stop, &mut sampler, |_| true).unwrap();
    let answer = tokenizer.decode(&out).unwrap();
    assert!(answer.contains("Paris"), "{answer:?}");
    assert_eq!(stopped, Stop::Token(stop[0]), "{answer:?}");

    // A prompt of several batched prefills, answerable only from its start.
    let filler = "The harbour was quiet that morning and the gulls circled over the fishing boats. ".repeat(30);
    let recall = prompt(
        &tokenizer,
        &format!(
            "Remember this code word: zanzibar-417. {filler}\nWhat was the code word I gave you at the start? \
             Answer with the code word only."
        ),
    );
    assert!(recall.len() > 500, "{} inputs", recall.len());
    // It parts from what the cache holds after a few inputs: the cache is emptied, not cut.
    let logits = session.feed(&recall).unwrap().to_vec();
    let plan = *session.last_plan().unwrap();
    assert_eq!((plan.keep, plan.prefill), (0, recall.len()), "{plan:?}");
    assert!(plan.rewind > 0, "{plan:?}");
    let (out, _) = session.generate(&recall, 16, &stop, &mut sampler, |_| true).unwrap();
    let answer = tokenizer.decode(&out).unwrap();
    assert!(answer.contains("zanzibar-417"), "{answer:?}");

    // The same prompt one position at a time, on a cache emptied: the same next token. The
    // logits are not close: each way gives the same bits every time, but the two part by
    // 3 to 5 of a largest logit of 26 (examples/bundle_agree.rs, at 1 thread and at 8), as
    // one thread and eight part by 1.4 one position at a time. A batched run computes the
    // layers' states by another method (the operation's chunked mode) over weights of four
    // bits. Whether LiteRT-LM's own runs part as far is not measured yet (docs/design.md,
    // TODO); the bound here is that it gets no worse.
    let mut lm = session.into_lm();
    lm.truncate(0).unwrap();
    let mut one_by_one = Vec::new();
    for input in &recall {
        one_by_one = lm.decode_input(input).unwrap().to_vec();
    }
    assert_eq!(greatest(&one_by_one), greatest(&logits));
    let apart = one_by_one
        .iter()
        .zip(&logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let scale = logits.iter().fold(0f32, |m, l| m.max(l.abs()));
    eprintln!("batched prefill and single positions part by {apart} of {scale}");
    assert!(apart < 0.25 * scale, "{apart} of {scale}");

    // What it cannot do is refused, not done wrongly.
    assert!(lm.truncate(lm.position() - 1).is_err());
}
