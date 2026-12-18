//! Gemma 4 E2B on transformers as a live `CausalLm` (`barz_gen::transformers`): the original
//! weights in float32 on the CPU, in a worker process.
//!
//! One test, because a worker holds 20 GB and takes seconds to load, in four parts:
//!
//! - decoding a text token by token gives the stored reference's numbers
//!   (nix/testdata/gemma4-reference.nix, one forward pass over the whole text): the cache
//!   as barz drives it is transformers' own model;
//! - so does prefilling the long text, past the sliding window, and decoding its tail;
//! - cutting the cache back and feeding another continuation, through `Session`, gives the
//!   logits a fresh cache gives;
//! - in lockstep with the converted bundle on LiteRT's CPU, the distance is measured over
//!   the whole vocabulary, and the first step the two choose differently is named.
//!
//! The data is the checks' shell's only (flake.nix, `testEnv`); a plain `cargo test` skips
//! this. Not on aarch64-linux, which has no converter, nor on a phone, which runs no Python.
#![cfg(all(
    feature = "litert",
    not(all(target_os = "linux", target_arch = "aarch64")),
    not(any(target_os = "ios", target_os = "android"))
))]

use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::lockstep::lockstep_stages;
use barz_gen::models::gemma4::litert::{Device, Gemma4LiteRt, Options};
use barz_gen::session::Session;
use barz_gen::tokenizer::Tokenizer;
use barz_gen::transformers::{self, Transformers};
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use std::path::{Path, PathBuf};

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

/// The positions of the long text decoded after prefilling the rest.
const TAIL: usize = 64;

// Measured on the Mac (Apple M5), transformers 5.22.1, torch 2.15.0, against the stored
// reference those same versions wrote:
//
//   chat, decoded token by token (61 ms a token): logsumexp within 1.3e-4 of the stored
//   reference's, the next token's log-probability within 1.6e-4
//   long, 917 prefilled and 64 decoded: within 5.2e-4 and 3.7e-4
//   cut back from 200 to 150 and continued: a logit within 1.7e-5 of a fresh cache's
//   in lockstep with the bundle on LiteRT's CPU, chat: top-1 0.746, mean KL 0.5730 over the
//   whole vocabulary, perplexity ratio 1.0538; first parting after position 1
//
// The live model keeps a cache and the reference ran each text in one pass, so they sum the
// same float32 products in another order; the bounds are ten times what was measured.
/// The most the live model's logsumexp, or its log-probability of the text's next token, may
/// be from the stored reference's, in nats.
const MAX_FROM_STORED: f64 = 5e-3;
/// The most a logit may move when a cache is cut back and continued, against a fresh one.
const MAX_FROM_FRESH: f32 = 2e-4;
/// In lockstep with the bundle on LiteRT's CPU, over the chat text: the least top-1
/// agreement and the largest mean KL(transformers || barz), in nats.
const MIN_TOP1: f64 = 0.70;
const MAX_MEAN_KL: f64 = 0.75;

// The same lockstep, stage by stage: how far each of the bundle's is from transformers', as
// a share of transformers' size, on average over the chat text's 347 tokens (M5):
//
//   embedding 0.122, per_layer_embedding 0.117 (the int4 tables themselves)
//   key.0 0.076, value.0 0.103; key.4 0.158, value.4 0.187; key.9 0.272, value.9 0.300;
//   key.14 0.278, value.14 0.345: growing with depth, no stage past 0.35
//
// Two unrelated vectors are 1.4 apart, so every stage is the same quantity in both, laid out
// the same. With the bundle's positions off by one (`input_pos` + 1) the embeddings stayed
// where they were and every key and value moved: key.0 to 0.74, value.0 to 1.31, key.1 to
// 0.59. So a fault shows at the first stage it reaches.
/// The most a stage of the bundle may be from transformers', on average: the embeddings
/// and the first layer's keys near what was measured, the rest under what a fault gives.
fn max_stage(stage: &str) -> f64 {
    match stage {
        "embedding" | "per_layer_embedding" | "key.0" => 0.16,
        _ => 0.45,
    }
}

/// One text of the stored reference.
struct Text {
    name: String,
    ids: Vec<u32>,
    target_logprob: Vec<f64>,
    logsumexp: Vec<f64>,
}

fn reference(dir: &Path) -> Vec<Text> {
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("index.json")).unwrap()).unwrap();
    let floats = |v: &serde_json::Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    index["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| Text {
            name: t["name"].as_str().unwrap().to_string(),
            ids: t["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect(),
            target_logprob: floats(&t["target_logprob"]),
            logsumexp: floats(&t["logsumexp"]),
        })
        .collect()
}

fn logsumexp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
}

/// How far the live model's numbers at position `p` of `text` are from the stored ones:
/// (logsumexp, the next token's log-probability).
fn from_stored(text: &Text, p: usize, logits: &[f32]) -> (f64, f64) {
    let lse = logsumexp(logits);
    let logprob = logits[text.ids[p + 1] as usize] as f64 - lse;
    (
        (lse - text.logsumexp[p]).abs(),
        (logprob - text.target_logprob[p]).abs(),
    )
}

#[test]
fn the_live_model_is_the_reference_and_measures_the_bundle() {
    if absent("BARZ_TRANSFORMERS_PYTHON")
        || absent("BARZ_GEMMA4_HF")
        || absent("BARZ_GEMMA4_REFERENCE_TESTDATA")
        || absent("BARZ_GEMMA4_BUNDLE")
    {
        return;
    }
    let path = |var: &str| PathBuf::from(std::env::var(var).unwrap());
    let texts = reference(&path("BARZ_GEMMA4_REFERENCE_TESTDATA"));
    let text = |name: &str| texts.iter().find(|t| t.name == name).unwrap();
    let (chat, long) = (text("chat"), text("long"));

    let start = std::time::Instant::now();
    let mut live = Transformers::start(&transformers::Options {
        python: path("BARZ_TRANSFORMERS_PYTHON"),
        model: path("BARZ_GEMMA4_HF"),
        model_class: "Gemma4ForConditionalGeneration".into(),
        max_positions: 1024,
        threads: None,
    })
    .unwrap();
    eprintln!("{:?}, loaded in {:.1} s", live.info(), start.elapsed().as_secs_f64());
    assert_eq!(live.info().model_class, "Gemma4ForConditionalGeneration");
    assert_eq!(live.vocab_size(), 262144);

    // 1. Decoded token by token, the stored reference's numbers.
    let start = std::time::Instant::now();
    let (mut lse_max, mut logprob_max) = (0f64, 0f64);
    for p in 0..chat.ids.len() - 1 {
        let (lse, logprob) = from_stored(chat, p, live.decode(chat.ids[p]).unwrap());
        (lse_max, logprob_max) = (lse_max.max(lse), logprob_max.max(logprob));
    }
    eprintln!(
        "chat, decoded: {} positions, {:.0} ms a token; from the stored reference at most {lse_max:.2e} \
         (logsumexp), {logprob_max:.2e} (next token's log-probability)",
        chat.ids.len() - 1,
        start.elapsed().as_secs_f64() * 1e3 / (chat.ids.len() - 1) as f64
    );
    assert!(lse_max <= MAX_FROM_STORED && logprob_max <= MAX_FROM_STORED);

    // 2. The long text prefilled at once, past the sliding window, and its tail decoded.
    let tail = long.ids.len() - 1 - TAIL;
    live.truncate(0).unwrap();
    live.prefill(&long.ids[..tail]).unwrap();
    assert_eq!(live.position(), tail);
    let (mut lse_max, mut logprob_max) = (0f64, 0f64);
    for p in tail..long.ids.len() - 1 {
        let (lse, logprob) = from_stored(long, p, live.decode(long.ids[p]).unwrap());
        (lse_max, logprob_max) = (lse_max.max(lse), logprob_max.max(logprob));
    }
    eprintln!(
        "long, {tail} prefilled and {TAIL} decoded: from the stored reference at most {lse_max:.2e}, {logprob_max:.2e}"
    );
    assert!(lse_max <= MAX_FROM_STORED && logprob_max <= MAX_FROM_STORED);

    // What it refuses, and that it goes on working after.
    assert!(
        live.truncate(long.ids.len() + 1).is_err(),
        "truncating past the position"
    );
    assert!(live.decode(262144).is_err(), "a token past the vocabulary");
    assert!(
        live.prefill(&vec![2; 1024]).is_err(),
        "more positions than the cache was given"
    );
    assert_eq!(live.position(), long.ids.len() - 1);

    // 3. In lockstep with the bundle on LiteRT's CPU.
    let bundle = Bundle::open(path("BARZ_GEMMA4_BUNDLE").join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let mut barz = Gemma4LiteRt::load(
        &bundle,
        Options {
            max_positions: 1024,
            device: Device::Cpu,
            environment: EnvironmentOptions {
                min_log_severity: Some(LogSeverity::Warning),
                ..EnvironmentOptions::default()
            },
            ..Options::default()
        },
    )
    .unwrap();
    let (mut steps, mut agreed, mut kl_sum, mut first_parting) = (0usize, 0usize, 0f64, None);
    let (mut nll_live, mut nll_barz) = (0f64, 0f64);
    // Per stage both show, in order: its name, the sum and the largest of its relative
    // distances over the steps.
    let mut stages: Vec<(String, f64, f64)> = Vec::new();
    lockstep_stages(&mut live, &mut barz, &chat.ids, |step, diffs| {
        if stages.is_empty() {
            stages = diffs.iter().map(|d| (d.stage.clone(), 0.0, 0.0)).collect();
        }
        for (stage, diff) in stages.iter_mut().zip(diffs) {
            stage.1 += diff.relative;
            stage.2 = stage.2.max(diff.relative);
        }
        steps += 1;
        agreed += step.agree() as usize;
        kl_sum += step.kl;
        if !step.agree() && first_parting.is_none() {
            first_parting = Some(*step);
        }
        if let Some([a, b]) = step.nll {
            nll_live += a;
            nll_barz += b;
        }
        true
    })
    .unwrap();
    let (top1, mean_kl) = (agreed as f64 / steps as f64, kl_sum / steps as f64);
    eprintln!(
        "chat, transformers and the bundle on LiteRT's CPU in lockstep: {steps} steps, top-1 {top1:.3}, mean KL \
         {mean_kl:.4} over the whole vocabulary, perplexity ratio {:.4}",
        ((nll_barz - nll_live) / (steps - 1) as f64).exp()
    );
    let parting = first_parting.expect("int4 weights part from float32 somewhere in 347 tokens");
    let piece = |id| tokenizer.id_to_piece(id).unwrap().to_string();
    eprintln!(
        "they first choose differently after position {}: transformers {:?}, the bundle {:?} (KL {:.3} there)",
        parting.position,
        piece(parting.top[0]),
        piece(parting.top[1]),
        parting.kl
    );
    eprintln!("{:<22} {:>10} {:>10}", "stage", "mean", "largest");
    for (stage, sum, largest) in &stages {
        eprintln!("{stage:<22} {:>10.4} {largest:>10.4}", sum / steps as f64);
    }
    // Both embeddings, and a key and a value for each of the 15 layers that keep a cache.
    assert_eq!(stages.len(), 32, "the stages both show");
    for (stage, sum, _) in &stages {
        let (mean, max) = (sum / steps as f64, max_stage(stage));
        assert!(
            mean <= max,
            "stage {stage}: {mean:.4} from transformers' on average, over {max}"
        );
    }
    assert_eq!(steps, chat.ids.len());
    assert!(top1 >= MIN_TOP1, "top-1 agreement {top1:.3} < {MIN_TOP1}");
    assert!(mean_kl <= MAX_MEAN_KL, "mean KL {mean_kl:.4} > {MAX_MEAN_KL}");
    drop(barz);

    // 4. A cache cut back and continued, through Session, against a fresh one.
    let wanted: Vec<u32> = chat.ids[..150].iter().chain(&long.ids[1..40]).copied().collect();
    live.truncate(0).unwrap();
    live.prefill(&wanted[..wanted.len() - 1]).unwrap();
    let fresh = live.decode(wanted[wanted.len() - 1]).unwrap().to_vec();
    let mut session = Session::new(live).unwrap();
    session.feed(&Input::tokens(&chat.ids[..200])).unwrap();
    let continued = session.feed(&Input::tokens(&wanted)).unwrap();
    let moved = fresh
        .iter()
        .zip(continued)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let plan = session.last_plan().unwrap();
    eprintln!(
        "cut back to {} of 200 and continued: a logit moves at most {moved:.2e} from a fresh cache's",
        plan.keep
    );
    assert_eq!(plan.keep, 150);
    assert!(moved <= MAX_FROM_FRESH, "{moved} > {MAX_FROM_FRESH}");
}
