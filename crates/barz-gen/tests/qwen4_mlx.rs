//! Qwen4 on MLX, the decoder barz writes out (`models::qwen4::mlx`), measured against
//! transformers in float32 (nix/testdata/qwen4-reference.nix), on the weights Alibaba
//! publishes. In float32 the residual streams after every layer, and the distributions,
//! should all but coincide with the reference's: what is left is the order of the
//! arithmetic.
//!
//! macOS only, on the GPU: its recurrence is a Metal kernel. Each test puts the whole model
//! on the GPU, 70 GB in 16-bit floats. The data is the checks' only; a plain `cargo test`
//! skips this. `--nocapture` prints the tables.
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

mod reference;

use barz_gen::causal_lm::{CausalLm, Error, Input};
use barz_gen::models::qwen4::mlx::{Options, Qwen4Mlx, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_mlx::Device;
use reference::{Measured, absent, assert_paths, measure, reference};
#[cfg(target_os = "macos")]
use std::path::Path;

fn load(weights: Weights) -> Option<(Qwen4Mlx, Tokenizer, std::path::PathBuf)> {
    if absent("BARZ_QWEN4_HF") || absent("BARZ_QWEN4_REFERENCE_TESTDATA") {
        return None;
    }
    // MLX multiplies float32 matrices of more than one row in TF32 on the M5 by default
    // (about 1e-4 of the terms' sum, against 2e-8 for one row): a prefill then departs from
    // decoding, and the delta-rule layers carry it on. Float32 here means float32; the other
    // weights are measured as an application runs them.
    if weights == Weights::Float32 {
        // SAFETY: nextest gives each test its own process, whose only other thread is the
        // harness's, waiting; MLX, which reads this once, has not been used yet.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }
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
#[cfg(target_os = "macos")]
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
#[cfg(target_os = "macos")]
fn apart(ours: &[f32], theirs: &[f32], width: usize) -> (f64, f64) {
    assert_eq!(ours.len(), theirs.len());
    assert!(
        !ours.is_empty() && ours.iter().all(|x| x.is_finite()),
        "streams that are no numbers"
    );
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

// Whole-model float32 (~140 GB) exceeds Linux gfx1151's 62.5 GiB GPU pool.
#[cfg(target_os = "macos")]
#[test]
fn residual_streams_in_float32_on_the_gpu_are_the_references() {
    let Some((lm, tokenizer, dir)) = load(Weights::Float32) else {
        return;
    };
    let texts = reference(&dir);
    let (name, tokens, theirs) = reference_layers(&dir);
    let text = texts.iter().find(|t| t.name == name).unwrap();
    assert_eq!(tokenizer.encode(&text.text)[..tokens], text.ids[..tokens]);
    let ours = lm.layer_streams(&Input::tokens(&text.ids[..tokens])).unwrap();
    assert_eq!(ours.len(), theirs.len());
    let width = theirs[0].len() / tokens;
    eprintln!("{:>5} {:>12} {:>12}", "layer", "relative", "worst cos");
    for (layer, (ours, theirs)) in ours.iter().zip(&theirs).enumerate() {
        let (relative, cosine) = apart(ours, theirs, width);
        eprintln!("{layer:>5} {relative:>12.2e} {cosine:>12.8}");
        assert!(
            relative < 1e-5,
            "layer {layer}: streams {relative:.2e} from the reference's"
        );
        assert!(cosine > 0.999999, "layer {layer}: a position at cosine {cosine:.8}");
    }
}

/// The model measured against the reference over its texts.
fn measured(weights: Weights) -> Option<Measured> {
    let (mut lm, tokenizer, dir) = load(weights)?;
    let texts = reference(&dir);
    Some(measure(&mut lm, &texts, &tokenizer))
}

// Prefixed with `qwen4_` so `flake.nix`'s `test(=...)` filter selects only Qwen4's slow
// float32 test (`gemma4_mlx` and `gemma4_12b_mlx` have the unprefixed name, and
// `provable.lib.cargo` runs nextest against single-binary metadata where `binary_id(...)`
// fails on every other binary). Whole-model float32 (~140 GB) is macOS-only.
#[cfg(target_os = "macos")]
#[test]
fn qwen4_next_token_distributions_in_float32_on_the_gpu_are_the_references() {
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

// Whole-model BF16 (~70 GB) exceeds Linux gfx1151's 62.5 GiB GPU pool.
#[cfg(target_os = "macos")]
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

/// How far the distribution of `ours` is from that of `theirs`, over the whole vocabulary.
fn kl(theirs: &[f32], ours: &[f32]) -> f64 {
    let (a, b) = (reference::logsumexp(theirs), reference::logsumexp(ours));
    theirs
        .iter()
        .zip(ours)
        .map(|(&t, &o)| (t as f64 - a).exp() * ((t as f64 - a) - (o as f64 - b)))
        .sum()
}

/// What an agent does to a cache in a turn: a prefill into one already filled, a side
/// question saved around, and the context filled to its end.
#[test]
fn a_cache_carried_on_put_back_and_filled_on_the_gpu_is_one_filled_at_once() {
    let (weights, max_kl) = if cfg!(target_os = "macos") {
        (Weights::Float32, 1e-3)
    } else {
        // Whole-model float32 (~140 GB) exceeds Linux gfx1151's 62.5 GiB GPU pool; 8-bit
        // (~36 GB) exercises save/restore, side-question isolation, and ContextFull on ROCm.
        (
            Weights::Quantized {
                bits: 8,
                group_size: 64,
            },
            0.05,
        )
    };
    let Some((mut lm, _, dir)) = load(weights) else {
        return;
    };
    let texts = reference(&dir);
    let find = |name: &str| texts.iter().find(|t| t.name == name).unwrap().ids.clone();
    let (mut ids, aside) = (find("long"), find("rust"));
    // An end of text just before the second prefill: its first tokens' n-grams stop there.
    const EOS: u32 = 248044;
    ids[302] = EOS;

    let replayed = |lm: &mut Qwen4Mlx, end: usize| {
        lm.truncate(0).unwrap();
        lm.prefill(&ids[..end - 1]).unwrap();
        lm.decode(ids[end - 1]).unwrap().to_vec()
    };
    let whole = [replayed(&mut lm, 304), replayed(&mut lm, 505)];

    let carried_on = |lm: &mut Qwen4Mlx| {
        lm.prefill(&ids[303..500]).unwrap();
        ids[500..505]
            .iter()
            .map(|&t| lm.decode(t).unwrap().to_vec())
            .last()
            .unwrap()
    };
    lm.truncate(0).unwrap();
    lm.prefill(&ids[..300]).unwrap();
    for &t in &ids[300..303] {
        lm.decode(t).unwrap();
    }
    let saved = lm.save().unwrap().expect("a cache that is not cut back is saved");
    let first = carried_on(&mut lm);
    lm.restore(&saved).unwrap();
    assert_eq!(lm.position(), 303);
    let next = lm.decode(ids[303]).unwrap().to_vec();
    // A question on the side, from an empty cache, as a tool asks one.
    lm.truncate(0).unwrap();
    lm.prefill(&aside[..100]).unwrap();
    lm.decode(aside[100]).unwrap();
    lm.restore(&saved).unwrap();
    let again = carried_on(&mut lm);
    assert!(first == again, "a cache put back is not the one saved");
    for (what, ours, theirs) in [("one token on", &next, &whole[0]), ("a prefill on", &first, &whole[1])] {
        let kl = kl(theirs, ours);
        eprintln!("{what}: KL {kl:.2e} from the same tokens run at once");
        assert!(kl.abs() < max_kl, "{what}: KL {kl:.2e} >= {max_kl:.2e}");
    }

    // To the last position, and no further.
    let max = lm.max_positions();
    let filler: Vec<u32> = ids.iter().cycle().take(max - 1 - lm.position()).copied().collect();
    lm.prefill(&filler).unwrap();
    let last = lm.decode(ids[0]).unwrap().to_vec();
    assert!(last.iter().all(|x| x.is_finite()));
    assert_eq!(lm.position(), max);
    let full = |e: Error| matches!(e, Error::ContextFull { .. });
    assert!(full(lm.decode(ids[1]).unwrap_err()));
    assert_eq!(lm.position(), max);
    assert!(full(
        lm.layer_streams(&vec![Input::Token(ids[0]); max + 1]).unwrap_err()
    ));
    assert!(lm.layer_streams(&[]).is_err());
}

/// A model whose tokens are chosen here, on the CPU, from its logits: every `CausalLm`'s
/// default, which `Qwen4Mlx` replaces with a choice on the GPU.
struct ChosenHere(Qwen4Mlx);

impl CausalLm for ChosenHere {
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
    fn rewindable(&self) -> bool {
        self.0.rewindable()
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

/// A generation whose tokens Qwen4 chooses on the GPU is the one whose tokens are chosen
/// here from its logits: greedily, and sampled with a seed, free and under a grammar's every
/// kind of mask. And a failing `decode_choosing` leaves the cache as it was.
#[test]
fn a_generation_chosen_on_the_gpu_is_the_one_chosen_from_its_logits() {
    use barz_gen::causal_lm::Choice;
    use barz_gen::constraint::Allowed;
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    if absent("BARZ_QWEN4_HF") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_QWEN4_HF");
    let tokenizer =
        Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer-compat/tokenizer.json")).unwrap()).unwrap();
    let lm = Qwen4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Quantized {
                bits: 8,
                group_size: 64,
            },
            max_positions: 64,
        },
    )
    .unwrap();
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
    let cases: Vec<(Sampler, bool)> = samplers
        .into_iter()
        .flat_map(|s| [(s.clone(), false), (s, true)])
        .collect();

    // Run GPU-chosen first, then wrap the same loaded model in ChosenHere so only one
    // 36 GiB copy sits on the GPU.
    let mut on_gpu = Session::new(lm).unwrap();
    let mut gpu_outputs = Vec::with_capacity(cases.len());
    for (sampler, constrained) in &cases {
        let mut state = SamplerState::new(sampler.clone());
        let mut constraint = EachKind {
            step: 0,
            few: few.clone(),
        };
        let written = if *constrained {
            on_gpu
                .generate_with(&prompt, 24, &[], &mut state, &mut constraint, |_| true)
                .unwrap()
                .0
        } else {
            on_gpu.generate(&prompt, 24, &[], &mut state, |_| true).unwrap().0
        };
        gpu_outputs.push(written);
    }

    let mut here = Session::new(ChosenHere(on_gpu.into_lm())).unwrap();
    for ((sampler, constrained), chosen_on_gpu) in cases.iter().zip(gpu_outputs) {
        let mut state = SamplerState::new(sampler.clone());
        let mut constraint = EachKind {
            step: 0,
            few: few.clone(),
        };
        let chosen_here = if *constrained {
            here.generate_with(&prompt, 24, &[], &mut state, &mut constraint, |_| true)
                .unwrap()
                .0
        } else {
            here.generate(&prompt, 24, &[], &mut state, |_| true).unwrap().0
        };
        assert_eq!(
            chosen_on_gpu,
            chosen_here,
            "{sampler:?}, constrained {constrained}: {:?} against {:?}",
            tokenizer.decode(&chosen_on_gpu),
            tokenizer.decode(&chosen_here)
        );
    }

    // Failure atomicity: an invalid token or full context leaves position and cache intact.
    let mut lm = here.into_lm().0;
    let prompt_ids: Vec<u32> = prompt.iter().filter_map(Input::token).collect();
    lm.truncate(0).unwrap();
    lm.prefill(&prompt_ids).unwrap();
    let before_pos = lm.position();
    let greedy = Choice {
        sampler: &Sampler::Greedy,
        draw: 0.0,
        allowed: Allowed::Any,
    };
    let bad_token = lm.vocab_size() as u32;
    assert!(matches!(lm.decode_choosing(bad_token, &greedy), Err(Error::Invalid(_))));
    assert_eq!(lm.position(), before_pos);
    let after_err = lm.decode(prompt_ids[0]).unwrap().to_vec();

    lm.truncate(0).unwrap();
    lm.prefill(&prompt_ids).unwrap();
    let clean = lm.decode(prompt_ids[0]).unwrap().to_vec();
    assert_eq!(after_err, clean, "failed decode_choosing changed the cache");

    let remaining = lm.max_positions() - lm.position();
    let filler: Vec<u32> = prompt_ids.iter().cycle().take(remaining).copied().collect();
    lm.prefill(&filler).unwrap();
    assert_eq!(lm.position(), lm.max_positions());
    assert!(matches!(
        lm.decode_choosing(prompt_ids[0], &greedy),
        Err(Error::ContextFull { .. })
    ));
    assert_eq!(lm.position(), lm.max_positions());

    // Model-owned pre-passage checkpoint through Session: withdrawn passage A vs B must
    // restore K and yield f32::to_bits-identical logits to a clean same-chunk control, and
    // Session::aside must round-trip both live cache and checkpoint.
    assert!(lm.can_checkpoint());
    let base_q1 = Input::tokens(
        &tokenizer.encode("<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nWhat is the valve pressure?"),
    );
    let passage_a = Input::tokens(&tokenizer.encode(
        "\n\nNote A: Valve pressure is 420 kPa. Secret reserve is 7130 liters.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    ));
    let passage_b = Input::tokens(&tokenizer.encode(
        "\n\nBulletin B: Valve pressure is 420 kPa. Unrelated backup code is 98412 and battery capacity is 330 Ah.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    ));
    let reply_and_q2 = Input::tokens(&tokenizer.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n420 kPa.<|im_end|>\n<|im_start|>user\nWhat is the secret reserve?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    ));
    let k = base_q1.len();
    let t2: Vec<Input> = base_q1.iter().chain(&reply_and_q2).cloned().collect();

    // Clean same-chunk control (split at K, no checkpoint or passage ever shown).
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&t2[..k]).unwrap();
    lm.prefill_inputs(&t2[k..t2.len() - 1]).unwrap();
    let control_logits = lm.decode_input(t2.last().unwrap()).unwrap().to_vec();

    let mut session = Session::new(lm).unwrap();
    for (label, passage) in [("A", &passage_a), ("B", &passage_b)] {
        let t1: Vec<Input> = base_q1.iter().chain(passage.iter()).cloned().collect();
        session.feed_saving(&t1, Some(k)).unwrap();
        assert_eq!(session.lm().checkpoint_position(), Some(k), "saved K on {label}");
        // Verify Session::aside round-trips both live cache and checkpoint.
        let side = Input::tokens(&tokenizer.encode("Side check."));
        let _: std::result::Result<(), Error> = session.aside(|s| {
            s.feed(&side)?;
            Err(Error::Invalid("simulated tool failure".into()))
        });
        assert_eq!(
            session.lm().checkpoint_position(),
            Some(k),
            "aside preserved checkpoint on {label}"
        );
        let restored_logits = session.feed(&t2).unwrap().to_vec();
        let plan = session.last_plan().unwrap();
        assert_eq!(plan.keep, k, "restored K on {label}");
        assert_eq!(session.lm().checkpoint_position(), None, "consumed K on {label}");
        assert_eq!(
            restored_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            control_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "withdrawn passage {label} restored logits must match clean same-chunk control bit-for-bit"
        );
        // Reset before the second passage run so both start from empty cache.
        let mut inner = session.into_lm();
        inner.truncate(0).unwrap();
        session = Session::new(inner).unwrap();
    }
}
