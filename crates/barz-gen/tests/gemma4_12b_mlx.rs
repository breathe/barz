//! Gemma 4 12B (`gemma4_unified`) text decoder on MLX (`models::gemma4::mlx`), measured
//! against transformers in float32 (`nix/testdata/gemma4-12b-reference.nix`).
//!
//! Gate tests run the 8-bit converted model (`BARZ_GEMMA4_12B_MLX_8BIT`, ~15.2 GiB peak) so
//! the gate stays fast and bounded in memory; the whole-model float32 verification (~48 GiB)
//! is `#[ignore]` and run by hand (`--ignored`). macOS only, on the GPU.
#![cfg(all(feature = "mlx", target_os = "macos"))]

mod cut_back;
mod reference;

use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::models::gemma4::mlx::{Gemma4Mlx, Options, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_mlx::Device;
use reference::{Measured, absent, assert_paths, measure, reference};

const REFERENCE: &str = "BARZ_GEMMA4_12B_REFERENCE_TESTDATA";
const SLIDING_REFERENCE: &str = "BARZ_GEMMA4_12B_SLIDING_REFERENCE_TESTDATA";
const MODEL_8BIT: &str = "BARZ_GEMMA4_12B_MLX_8BIT";
const MODEL_HF: &str = "BARZ_GEMMA4_12B_HF";

fn kl_full(p: &[f32], q: &[f32]) -> f64 {
    assert!(
        p.iter().all(|v| v.is_finite()) && q.iter().all(|v| v.is_finite()),
        "non-finite logits"
    );
    let lp = reference::logsumexp(p);
    let lq = reference::logsumexp(q);
    let k: f64 = p
        .iter()
        .zip(q)
        .map(|(&a, &b)| {
            let pa = a as f64 - lp;
            let qb = b as f64 - lq;
            pa.exp() * (pa - qb)
        })
        .sum();
    assert!(k.is_finite(), "non-finite KL {k}");
    k
}

fn top1_of(logits: &[f32]) -> usize {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap()
}

/// Checks barz's sliding-window eviction past 1,024 positions against `transformers` float32
/// (`BARZ_GEMMA4_12B_SLIDING_REFERENCE_TESTDATA`), exercising both single-token decode across
/// 1,024 (`first = total - window`) and batched prefill past 1,024 (`windowed` mask).
fn check_sliding_past_1024(
    lm: &mut Gemma4Mlx,
    tokenizer: &Tokenizer,
    single_bounds: (f64, f64),
    batched_bounds: (f64, f64),
) {
    if absent(SLIDING_REFERENCE) {
        return;
    }
    let (single_top1, single_kl) = single_bounds;
    let (batched_top1, batched_kl) = batched_bounds;
    let texts = reference(&barz_testing::data_path(SLIDING_REFERENCE));
    let text = &texts[0];
    assert_eq!(text.name, "sliding");
    assert_eq!(tokenizer.encode(&text.text), text.ids);
    assert!(
        text.ids.len() > 1250 && text.ids.len() <= lm.max_positions(),
        "sliding text len {} vs max_positions {}",
        text.ids.len(),
        lm.max_positions()
    );

    // 1. Single-token decode crossing sliding_window = 1,024 (positions 1016..1088, 64 pos past 1,024).
    lm.truncate(0).unwrap();
    lm.prefill(&text.ids[..1016]).unwrap();
    let mut single = reference::Measures::default();
    for p in 1016..1088 {
        let logits = lm.decode(text.ids[p]).unwrap();
        if p >= 1024 {
            single.add(text, p, logits);
        }
    }
    eprintln!(
        "sliding single-token (1024..1088): {} pos, top-1 {:.3}, KL mean {:.4}, KL max {:.4} at {}",
        single.positions,
        single.top1(),
        single.mean_kl(),
        single.kl_max,
        single.kl_max_at
    );
    assert!(
        single.top1() >= single_top1,
        "sliding single-token top-1 {:.3} < {single_top1}",
        single.top1()
    );
    assert!(
        single.mean_kl() <= single_kl,
        "sliding single-token mean KL {:.4} > {single_kl}",
        single.mean_kl()
    );

    // 2. Batched prefill past sliding_window = 1,024 (prefill 0..1250, decode 1250..len-1).
    lm.truncate(0).unwrap();
    lm.prefill(&text.ids[..1250]).unwrap();
    let mut batched = reference::Measures::default();
    for p in 1250..text.ids.len() - 1 {
        let logits = lm.decode(text.ids[p]).unwrap();
        batched.add(text, p, logits);
    }
    eprintln!(
        "sliding batched-prefill (1250..{}): {} pos, top-1 {:.3}, KL mean {:.4}, KL max {:.4} at {}",
        text.ids.len() - 1,
        batched.positions,
        batched.top1(),
        batched.mean_kl(),
        batched.kl_max,
        batched.kl_max_at
    );
    assert!(
        batched.top1() >= batched_top1,
        "sliding batched-prefill top-1 {:.3} < {batched_top1}",
        batched.top1()
    );
    assert!(
        batched.mean_kl() <= batched_kl,
        "sliding batched-prefill mean KL {:.4} > {batched_kl}",
        batched.mean_kl()
    );
}

fn measured(model_var: &str, weights: Weights) -> Option<Measured> {
    if absent(model_var) || absent(REFERENCE) {
        return None;
    }
    // MLX multiplies float32 matrices of more than one row in TF32 on the M5 by default,
    // which makes batched prefills depart slightly from single-row decodes across 48 layers
    // (mean KL 0.0011 without this, matching qwen4_mlx.rs).
    if weights == Weights::Float32 {
        // SAFETY: nextest gives each test its own process, whose only other thread is the
        // harness's, waiting; MLX, which reads this once, has not been used yet.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }
    let dir = barz_testing::data_path(model_var);
    let texts = reference(&barz_testing::data_path(REFERENCE));
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights,
            max_positions: 1024,
        },
    )
    .unwrap();
    Some(measure(&mut lm, &texts, &tokenizer))
}

/// Whole-model float32 verification (~48 GiB): run by hand with `--ignored --nocapture` to
/// prove barz's 12B text forward pass coincides with transformers in float32.
#[test]
#[ignore = "whole-model float32 (~48 GiB); run by hand with --ignored"]
fn next_token_distributions_in_float32_on_the_gpu_are_the_references() {
    let Some(measured) = measured(MODEL_HF, Weights::Float32) else {
        return;
    };
    for (name, _, m) in &measured.rows {
        assert!(m.top1() >= 0.98, "{name}: top-1 agreement {:.3}", m.top1());
        assert!(m.mean_kl() <= 0.01, "{name}: mean KL {:.4}", m.mean_kl());
    }
    assert_paths(&measured.paths, 1.0, 1e-4, 1e-3);
}

/// Float32 cut-back + past-1,024 sliding-window verification (~48 GiB): run by hand with
/// `--ignored --nocapture`.
#[test]
#[ignore = "whole-model float32 (~48 GiB); run by hand with --ignored"]
fn a_cache_cut_back_and_sliding_window_in_float32_on_the_gpu_match_the_references() {
    if absent(MODEL_HF) {
        return;
    }
    // SAFETY: single test process before MLX starts.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    let dir = barz_testing::data_path(MODEL_HF);
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Float32,
            max_positions: 1400,
        },
    )
    .unwrap();
    cut_back::assert_cut_back_leaves_no_trace(&mut lm, &tokenizer, 1e-3);
    check_sliding_past_1024(&mut lm, &tokenizer, (0.99, 1e-3), (0.99, 1e-3));
}

/// Whole-model unquantized BF16 reference measurement (`Weights::Stored` on `BARZ_GEMMA4_12B_HF`):
/// run by hand with `--ignored --nocapture` to separate 16-bit bfloat16 arithmetic from 8-bit
/// weight quantization across all 7 texts.
#[test]
#[ignore = "whole-model BF16 (~24 GiB); run by hand with --ignored"]
fn next_token_distributions_in_bfloat16_on_the_gpu_follow_the_references() {
    let Some(measured) = measured(MODEL_HF, Weights::Stored) else {
        return;
    };
    let (_, _, all) = measured.rows.last().unwrap();
    eprintln!(
        "BF16 all decoded: top-1 {:.3}, KL mean {:.4}, ppl ratio {:.4}",
        all.top1(),
        all.mean_kl(),
        all.ppl_ratio()
    );
}

/// Diagnoses `cut_back` at cuts 1, 40, 265, 511, 513 against float32 truth for both stored BF16
/// and 8-bit weights: prints KL(f32 || fresh), KL(f32 || cut_back), KL(fresh || cut_back), and
/// top-1 agreement against float32. Run by hand with `--ignored --nocapture`.
#[test]
#[ignore = "diagnostic comparing float32, BF16, and 8-bit cut-back; run by hand"]
fn diagnose_cut_back_against_float32_on_the_gpu() {
    use barz_gen::causal_lm::Choice;
    use barz_gen::constraint::Allowed;
    use barz_gen::sampler::Sampler;
    if absent(MODEL_HF) || absent(MODEL_8BIT) {
        return;
    }
    // SAFETY: single test process before MLX starts.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    let hf_dir = barz_testing::data_path(MODEL_HF);
    let q8_dir = barz_testing::data_path(MODEL_8BIT);
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(hf_dir.join("tokenizer.json")).unwrap()).unwrap();
    const LONG: usize = 900;
    let text: String = (0..80)
        .map(|n| {
            format!(
                "Crate {} holds {} brass valves for pump {}. ",
                n * 7 + 3,
                n * n + 11,
                90 - n
            )
        })
        .collect();
    let crates: Vec<u32> = std::iter::once(2).chain(tokenizer.encode(&text)).take(LONG).collect();
    let on =
        tokenizer.encode("Meanwhile the harbour master wrote to her sister that the ferry had come in late again, and");
    let (given, decoded) = on.split_at(on.len() / 2);
    let cuts = [1usize, 40, 265, 511, 513];

    let go_on = |lm: &mut Gemma4Mlx, first: u32| -> Vec<Vec<f32>> {
        let mut told = vec![lm.decode(first).unwrap().to_vec()];
        lm.prefill(given).unwrap();
        told.extend(decoded.iter().map(|&t| lm.decode(t).unwrap().to_vec()));
        told
    };

    let mut f32_truth: Vec<(usize, u32, Vec<Vec<f32>>)> = Vec::new();
    {
        let mut lm = Gemma4Mlx::load(
            &hf_dir,
            Options {
                device: Device::Gpu,
                weights: Weights::Float32,
                max_positions: 1024,
            },
        )
        .unwrap();
        let greedy = Choice {
            sampler: &Sampler::Greedy,
            draw: 0.0,
            allowed: Allowed::Any,
        };
        let (&last, body) = crates.split_last().unwrap();
        lm.truncate(0).unwrap();
        lm.prefill(body).unwrap();
        let chosen = lm.decode_choosing(last, &greedy).unwrap();
        eprintln!(
            "float32 chosen token at 900: {chosen} ({:?})",
            tokenizer.decode(&[chosen])
        );
        for &cut in &cuts {
            lm.truncate(0).unwrap();
            lm.prefill(&crates[..cut]).unwrap();
            f32_truth.push((cut, chosen, go_on(&mut lm, chosen)));
        }
    }
    barz_mlx::clear_cache();

    for (label, dir, weights) in [
        ("BF16-stored", &hf_dir, Weights::Stored),
        ("8bit-stored", &q8_dir, Weights::Stored),
    ] {
        let mut lm = Gemma4Mlx::load(
            dir,
            Options {
                device: Device::Gpu,
                weights,
                max_positions: 1024,
            },
        )
        .unwrap();
        let (&last, body) = crates.split_last().unwrap();
        let greedy = Choice {
            sampler: &Sampler::Greedy,
            draw: 0.0,
            allowed: Allowed::Any,
        };
        eprintln!("=== {label} vs float32 truth ===");
        eprintln!(
            "{:>4}  {:>10} {:>10} {:>8}  {:>10} {:>10} {:>8}  {:>10}",
            "cut", "f32||fresh", "max", "top1", "f32||cut", "max", "top1", "fresh||cut"
        );
        for (cut, chosen, truth) in &f32_truth {
            let cut = *cut;
            let chosen = *chosen;
            lm.truncate(0).unwrap();
            lm.prefill(body).unwrap();
            let _ = lm.decode_choosing(last, &greedy).unwrap();
            lm.truncate(cut).unwrap();
            let cut_logits = go_on(&mut lm, chosen);

            lm.truncate(0).unwrap();
            lm.prefill(&crates[..cut]).unwrap();
            let fresh_logits = go_on(&mut lm, chosen);

            let stats = |cand: &[Vec<f32>]| -> (f64, f64, f64, usize) {
                let mut sum = 0.0;
                let mut max = 0.0;
                let mut max_at = 0;
                let mut t1 = 0usize;
                for (i, (p, q)) in truth.iter().zip(cand).enumerate() {
                    let k = kl_full(p, q);
                    sum += k;
                    if k > max {
                        max = k;
                        max_at = i;
                    }
                    if top1_of(p) == top1_of(q) {
                        t1 += 1;
                    }
                }
                (sum / truth.len() as f64, max, t1 as f64 / truth.len() as f64, max_at)
            };
            let (fm, fmax, ft1, f_at) = stats(&fresh_logits);
            let (cm, cmax, ct1, c_at) = stats(&cut_logits);
            let fc_max = fresh_logits
                .iter()
                .zip(&cut_logits)
                .map(|(p, q)| kl_full(p, q))
                .fold(0.0f64, f64::max);
            eprintln!(
                "{cut:>4}  {fm:>10.4} {fmax:>10.4} {ft1:>8.3}  {cm:>10.4} {cmax:>10.4} {ct1:>8.3}  {fc_max:>10.4}  (worst fresh@{f_at} cut@{c_at})"
            );
        }
        drop(lm);
        barz_mlx::clear_cache();
    }
}

// Measured on the Mac (Apple M5), 8-bit groups of 64 (`models/conversions/gemma-4-12b-it-mlx.nix`),
// over all 3,090 decoded positions against transformers in float32: top-1 0.924, mean KL 0.0540,
// perplexity ratio 0.9941 (82.23 vs 82.72); prefill against decode at the 28 cuts: top-1 0.929
// (26/28), mean KL 0.0312, max KL 0.3306. For comparison, barz on unquantized BF16 (`Weights::Stored`
// on `BARZ_GEMMA4_12B_HF`) scores top-1 0.956, mean KL 0.0207, ppl ratio 0.9904, and prefill vs
// decode top-1 0.929, mean KL 0.0270, max KL 0.2821.
#[test]
fn next_token_distributions_at_8_bits_on_the_gpu_are_near_the_references() {
    let Some(measured) = measured(MODEL_8BIT, Weights::Stored) else {
        return;
    };
    assert_paths(&measured.paths, 0.89, 0.05, 0.45);
    let (_, _, all) = measured.rows.last().unwrap();
    assert!(all.top1() >= 0.90, "top-1 agreement {:.3}", all.top1());
    assert!(all.mean_kl() <= 0.08, "mean KL {:.4}", all.mean_kl());
    assert!(
        (all.ppl_ratio() - 1.0).abs() <= 0.05,
        "perplexity ratio {:.4}",
        all.ppl_ratio()
    );
}

struct ChosenHere(Gemma4Mlx);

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
    fn prefill(&mut self, tokens: &[u32]) -> barz_gen::causal_lm::Result<()> {
        self.0.prefill(tokens)
    }
    fn decode(&mut self, token: u32) -> barz_gen::causal_lm::Result<&[f32]> {
        self.0.decode(token)
    }
}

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

#[test]
fn a_generation_chosen_on_the_gpu_is_the_one_chosen_from_its_logits() {
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    if absent(MODEL_8BIT) {
        return;
    }
    let dir = barz_testing::data_path(MODEL_8BIT);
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
    let prompt = Input::tokens(&tokenizer.encode("The three primary colours are"));
    let few: Vec<u32> = tokenizer.encode(" red green blue yellow and the");
    let cases = [
        (Sampler::Greedy, false),
        (Sampler::Greedy, true),
        (
            Sampler::Random {
                temperature: 1.0,
                top_k: 64,
                top_p: 0.95,
                seed: 7,
            },
            false,
        ),
        (
            Sampler::Random {
                temperature: 1.0,
                top_k: 64,
                top_p: 0.95,
                seed: 7,
            },
            true,
        ),
    ];

    // Run GPU-chosen first, then drop the 12B model before loading the CPU-chosen wrapper
    // so peak memory stays around one model (~12.5 GiB) rather than two.
    let mut on_gpu_runs = Vec::with_capacity(cases.len());
    {
        let mut on_gpu = Session::new(load()).unwrap();
        for (sampler, constrained) in &cases {
            let mut c = EachKind {
                step: 0,
                few: if *constrained { few.clone() } else { Vec::new() },
            };
            let mut s = SamplerState::new(sampler.clone());
            let tokens = if *constrained {
                on_gpu
                    .generate_with(&prompt, 16, &[], &mut s, &mut c, |_| true)
                    .unwrap()
                    .0
            } else {
                on_gpu.generate(&prompt, 16, &[], &mut s, |_| true).unwrap().0
            };
            on_gpu_runs.push(tokens);
        }
    }
    barz_mlx::clear_cache();

    let mut here = Session::new(ChosenHere(load())).unwrap();
    for ((sampler, constrained), chosen_on_gpu) in cases.iter().zip(on_gpu_runs) {
        let mut c = EachKind {
            step: 0,
            few: if *constrained { few.clone() } else { Vec::new() },
        };
        let mut s = SamplerState::new(sampler.clone());
        let chosen_here = if *constrained {
            here.generate_with(&prompt, 16, &[], &mut s, &mut c, |_| true)
                .unwrap()
                .0
        } else {
            here.generate(&prompt, 16, &[], &mut s, |_| true).unwrap().0
        };
        assert_eq!(chosen_on_gpu, chosen_here, "{sampler:?}, constrained {constrained}");
    }
}

#[test]
fn a_question_on_the_side_and_cut_back_and_embedding_refusal_on_the_gpu() {
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    if absent(MODEL_8BIT) {
        return;
    }
    let dir = barz_testing::data_path(MODEL_8BIT);
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let options = Options {
        device: Device::Gpu,
        weights: Weights::Stored,
        max_positions: 1400,
    };

    // 1. Cut back leaves no trace: `one == other` is bit-exact at all 7 cuts (1..899).
    // Per-cut bounds against a fresh cache: cuts >= 513 match to 0.0 KL; shorter cuts reflect
    // bfloat16/8-bit batch-size kernel differences, and `cut = 1` on `<bos> " " Meanwhile...`
    // diverges from a fresh `<bos>` cache (`KL 4.84`, tracked in docs/status.md and
    // docs/decisions.md), so we also assert a tight `cut = 1` bound (<= 0.05) on a second
    // continuation right below.
    let mut lm = Gemma4Mlx::load(&dir, options).unwrap();
    cut_back::assert_cut_back_leaves_no_trace_per_cut(
        &mut lm,
        &tokenizer,
        &[
            (1, 6.0),
            (40, 0.75),
            (265, 0.05),
            (511, 0.1),
            (513, 1e-6),
            (700, 1e-6),
            (899, 1e-6),
        ],
    );

    // 1a. Tight `cut = 1` check against a fresh `<bos>` cache on a second continuation
    // (measured 0.0182 KL at cut 1 of 899 vs fresh), so a broader `<bos>` cut-back
    // regression cannot hide behind the `cut = 1` bound on `" " Meanwhile...`.
    {
        let prefix: Vec<u32> = std::iter::once(2u32)
            .chain(tokenizer.encode(&"Crate 3 holds 11 brass valves for pump 90. ".repeat(80)))
            .take(899)
            .collect();
        let cont =
            tokenizer.encode("The capital of France is Paris, which sits on the Seine river in northern Europe.");
        let (g, d) = cont.split_at(cont.len() / 2);
        let run_cont = |lm: &mut Gemma4Mlx, len: usize| -> Vec<Vec<f32>> {
            lm.truncate(0).unwrap();
            lm.prefill(&prefix[..len]).unwrap();
            lm.truncate(1).unwrap();
            lm.prefill(g).unwrap();
            d.iter().map(|&t| lm.decode(t).unwrap().to_vec()).collect()
        };
        let fresh = run_cont(&mut lm, 1);
        let cut899 = run_cont(&mut lm, 899);
        let max_kl = fresh
            .iter()
            .zip(&cut899)
            .map(|(p, q)| kl_full(p, q))
            .fold(0.0f64, f64::max);
        eprintln!("cut back to 1 of 899 (second continuation): KL at most {max_kl:.4} vs fresh");
        assert!(
            max_kl <= 0.05,
            "cut back to 1 (second continuation): KL {max_kl:.4} > 0.05"
        );
    }

    // 1b. Cut back from past 12B's 1,024 sliding window (1,150 tokens) to 700 and 1,030 leaves
    // no trace of what stood past the cut (bit-exact across two diverging tails) and matches a
    // fresh prefix (0.00 KL at 1,030 where both use the windowed mask; 0.12 KL at 700 between
    // causal and windowed masks in 16-bit bfloat16).
    let make_long = |sentence: &dyn Fn(usize) -> String| -> Vec<u32> {
        let text: String = (0..110).map(sentence).collect();
        std::iter::once(2u32)
            .chain(tokenizer.encode(&text))
            .take(1150)
            .collect()
    };
    let tail_a = make_long(&|n| {
        format!(
            "Crate {} holds {} brass valves for pump {}. ",
            n * 7 + 3,
            n * n + 11,
            120 - n
        )
    });
    let tail_b = make_long(&|n| {
        format!(
            "On day {n} we counted {} grey herons by the {} lakes. ",
            500 - n,
            n * 3 + 2
        )
    });
    let follow = tokenizer.encode("Meanwhile the harbour master wrote to her sister.");
    for (cut, bound) in [(700usize, 0.25f64), (1030usize, 1e-6f64)] {
        let mut run_tail = |rest: &[u32]| {
            lm.truncate(0).unwrap();
            lm.prefill(&[&tail_a[..cut], rest].concat()).unwrap();
            lm.truncate(cut).unwrap();
            lm.prefill(&follow[..follow.len() - 1]).unwrap();
            lm.decode(*follow.last().unwrap()).unwrap().to_vec()
        };
        let a = run_tail(&tail_a[cut..]);
        let b = run_tail(&tail_b[cut..]);
        assert_eq!(a, b, "sliding-window (>1024) cut back to {cut} leaked tail state");
        lm.truncate(0).unwrap();
        lm.prefill(&tail_a[..cut]).unwrap();
        lm.prefill(&follow[..follow.len() - 1]).unwrap();
        let fresh = lm.decode(*follow.last().unwrap()).unwrap().to_vec();
        let k = kl_full(&fresh, &a);
        eprintln!("sliding cut back to {cut} of 1150: bit-exact tails, KL {k:.2e} vs fresh (bound {bound:.1e})");
        assert!(
            k <= bound,
            "sliding cut back to {cut}: KL {k:.4} > {bound:.1e} vs fresh"
        );
    }

    // 1c. Past-1,024 sliding-window eviction checked against transformers float32 (reusing `lm`).
    // Measured at 8 bits: single-token (1024..1088) top-1 0.750, mean KL 0.2491;
    // batched-prefill (1250..1313) top-1 0.825, mean KL 0.0939.
    check_sliding_past_1024(&mut lm, &tokenizer, (0.70, 0.35), (0.78, 0.15));

    // 2. Vision is reported absent and embeddings are refused explicitly in Commit 1
    // (before unified vision and bidirectional attention are added), on both prefill_inputs
    // and decode_input.
    assert!(
        !barz_gen::models::gemma4::mlx::vision::present(&dir).unwrap(),
        "12B text commit must report unified vision absent so Assistant opens text-only"
    );
    lm.truncate(0).unwrap();
    let dummy = Input::Embedding(vec![0.0f32; 3840].into(), Default::default());
    assert!(
        lm.prefill_inputs(std::slice::from_ref(&dummy)).is_err(),
        "12B text commit must refuse image embeddings in prefill_inputs"
    );
    assert!(
        lm.decode_input(&dummy).is_err(),
        "12B text commit must refuse image embeddings in decode_input"
    );

    // 3. Session::aside leaves the conversation cache bit-exact.
    let mut session = Session::new(lm).unwrap();
    let text = |t: &str| Input::tokens(&tokenizer.encode(t));
    let generate = |session: &mut Session<Gemma4Mlx>, prompt: &[Input], tokens| {
        let mut greedy = SamplerState::new(Sampler::Greedy);
        session.generate(prompt, tokens, &[], &mut greedy, |_| true).unwrap().0
    };
    let mut conversation = text("The three primary colours are");
    let written = generate(&mut session, &conversation, 16);
    conversation.extend(Input::tokens(&written));
    let question = text(&"The capital of France is a city on a river. ".repeat(25));

    let mut runs = Vec::new();
    for aside in [false, true] {
        session.feed(&conversation).unwrap();
        if aside {
            let answer = session.aside(|s| Ok(generate(s, &question, 8))).unwrap();
            assert_eq!(answer.len(), 8);
        }
        let mut on = conversation.clone();
        on.extend(text(", and mixing"));
        let logits = session.feed(&on).unwrap().to_vec();
        assert_eq!(session.last_plan().unwrap().keep, conversation.len());
        runs.push((logits, generate(&mut session, &on, 16)));
    }
    assert_eq!(runs[0], runs[1], "aside altered subsequent generation");
}
