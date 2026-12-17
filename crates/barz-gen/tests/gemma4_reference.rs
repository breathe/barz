//! Gemma 4 E2B on LiteRT's CPU, from the bundle barz converts (int4 weights), measured
//! against transformers on the original weights in float32 (nix/testdata/gemma4-reference.nix):
//! how far barz's next-token distributions are from the reference's, over a fixed set of
//! texts (crates/barz-gen/testdata/gemma4-reference-texts.json).
//!
//! Teacher-forced, as the reference is: every token of a text is decoded in turn, giving the
//! next token's logits at every position. Per text:
//!
//! - top-1: how often barz's most likely next token is the reference's;
//! - KL(ref || barz), mean and largest over positions, over the reference's top 64 tokens plus
//!   one bucket for all the rest (each side's own mass outside those 64). Bucketing keeps the
//!   mass barz puts elsewhere in view, and makes it a lower bound of the full KL;
//! - the perplexity ratio: exp(barz's mean NLL of the actual next tokens - the reference's).
//!
//! Then the long text again, prefilled but for its last tokens, which are decoded: the same
//! measures over those positions, through the 1024-row prefill.
//!
//! The data is the checks' shell's only (flake.nix, `testEnv`); a plain `cargo test` skips
//! this. Not on aarch64-linux, which has no converter. `--nocapture` prints the table.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::causal_lm::CausalLm;
use barz_gen::models::gemma4::litert::{Device, Gemma4LiteRt, Options};
use barz_gen::tokenizer::Tokenizer;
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

// Measured on the Mac (Apple M5, LiteRT's CPU through XNNPACK), the bundle of
// models/conversions/gemma-4-e2b-it.nix against transformers 5.22.1, torch 2.15.0:
//
//   text                         tokens  top-1  KL mean   KL max  ppl ratio
//   chat                            347  0.749   0.5666   10.081     1.0538
//   prose                           333  0.648   0.7944    8.520     0.9596
//   rust                            434  0.898   0.3153   12.003     0.7714
//   french                          328  0.749   0.7549   10.424     1.0187
//   japanese                        225  0.732   0.8016   20.520     1.2281
//   arithmetic                      441  0.898   0.2240    5.631     1.0543
//   long                            982  0.673   0.7272   12.189     1.0834
//   long (prefilled, last 64)       982  0.672   0.7887    8.840     1.0987
//   all decoded                    3090  0.755   0.5951   20.520     1.0150
//
// That distance is the bundle's int4 weights: transformers itself, its linear layers'
// weights rounded to int4 in blocks of 32, is as far from the float32 reference (mean KL:
// chat 0.58, prose 0.75, rust 0.35, japanese 0.78). That is the same on every CPU, so the
// bounds over all decoded positions are close to what was measured: x86's kernels round
// differently, which moves these little. The bounds per text are looser, for the noise of a
// few hundred positions. Under faults, on the M5: positions off by one (`input_pos` + 1)
// took all decoded to 0.722 top-1 and 0.727 mean KL; zero per-layer embeddings, every text
// below 0.65 top-1 and past 1.9 mean KL; a mask one slot too long (a prefill row sees the
// next token), the prefilled tail's perplexity ratio to 1.58. The largest KL at one position
// is printed, not bounded: it is where an overconfident reference meets quantization noise,
// and it moves the most.
//
// On x86 (max-framework, Zen 5) the CPU measured: all decoded 0.751 top-1, 0.599 mean KL, as
// on the M5, but the short Japanese text moved most (perplexity ratio 1.47, mean KL 0.96).
// So the per-text bounds allow for that, and the prefilled tail, the one row the mask fault
// moves, has a tight bound of its own (measured 1.10 on the M5, 1.09 on Zen 5). The GPU
// (fp32), on the M5: all decoded 0.764 top-1, 0.545 mean KL.
/// The least top-1 agreement over all decoded positions.
const MIN_TOP1_ALL: f64 = 0.73;
/// The largest mean KL(ref || barz) over all decoded positions, in nats.
const MAX_MEAN_KL_ALL: f64 = 0.64;
/// The least top-1 agreement of any one text.
const MIN_TOP1: f64 = 0.55;
/// The largest mean KL(ref || barz) of any one text, in nats.
const MAX_MEAN_KL: f64 = 1.1;
/// The largest perplexity ratio of any one text.
const MAX_PPL_RATIO: f64 = 1.6;
/// The largest perplexity ratio of the long text's prefilled tail.
const MAX_PPL_RATIO_PREFILLED: f64 = 1.3;

/// One text of the reference: its tokens, and per position (predicting the token after it)
/// the reference's top tokens.
struct Text {
    name: String,
    text: String,
    ids: Vec<u32>,
    target_logprob: Vec<f64>,
    /// Per position, `top_k` (id, log-probability), most likely first.
    top: Vec<Vec<(u32, f32)>>,
}

fn reference(dir: &Path) -> Vec<Text> {
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let index: serde_json::Value = serde_json::from_slice(&read("index.json")).unwrap();
    let texts: serde_json::Value = serde_json::from_slice(&read("texts.json")).unwrap();
    let top_k = index["top_k"].as_u64().unwrap() as usize;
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
        .zip(texts.as_array().unwrap())
        .map(|(t, source)| {
            let name = t["name"].as_str().unwrap().to_string();
            assert_eq!(source["name"].as_str(), Some(name.as_str()));
            let ids: Vec<u32> = t["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let bytes = read(t["top"].as_str().unwrap());
            let top: Vec<Vec<(u32, f32)>> = bytes
                .chunks_exact(8 * top_k)
                .map(|position| {
                    let (records, _) = position.as_chunks::<8>();
                    records
                        .iter()
                        .map(|r| {
                            let id = u32::from_le_bytes(r[..4].try_into().unwrap());
                            (id, f32::from_le_bytes(r[4..].try_into().unwrap()))
                        })
                        .collect()
                })
                .collect();
            assert_eq!(top.len(), ids.len() - 1, "{name}: positions in the top file");
            Text {
                text: source["text"].as_str().unwrap().to_string(),
                target_logprob: floats(&t["target_logprob"]),
                name,
                ids,
                top,
            }
        })
        .collect()
}

/// The measures of one run of positions.
#[derive(Default)]
struct Measures {
    positions: usize,
    top1: usize,
    kl_sum: f64,
    kl_max: f64,
    kl_max_at: usize,
    nll_barz: f64,
    nll_ref: f64,
}

impl std::ops::AddAssign<&Measures> for Measures {
    fn add_assign(&mut self, other: &Measures) {
        self.positions += other.positions;
        self.top1 += other.top1;
        self.kl_sum += other.kl_sum;
        if other.kl_max > self.kl_max {
            (self.kl_max, self.kl_max_at) = (other.kl_max, other.kl_max_at);
        }
        self.nll_barz += other.nll_barz;
        self.nll_ref += other.nll_ref;
    }
}

impl Measures {
    /// Adds position `p` of `text`, whose next-token logits barz gave as `logits`.
    fn add(&mut self, text: &Text, p: usize, logits: &[f32]) {
        let lse = logsumexp(logits);
        let logprob = |id: u32| logits[id as usize] as f64 - lse;
        let top = &text.top[p];
        let argmax = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap();
        self.top1 += (argmax as u32 == top[0].0) as usize;
        // KL over the reference's top tokens and one bucket for the rest.
        let (mut kl, mut p_in, mut q_in) = (0.0, 0.0, 0.0);
        for &(id, ref_lp) in top {
            let (lp, lq) = (ref_lp as f64, logprob(id));
            kl += lp.exp() * (lp - lq);
            p_in += lp.exp();
            q_in += lq.exp();
        }
        let (p_rest, q_rest) = ((1.0 - p_in).max(0.0), (1.0 - q_in).max(f64::MIN_POSITIVE));
        if p_rest > 0.0 {
            kl += p_rest * (p_rest.ln() - q_rest.ln());
        }
        self.kl_sum += kl;
        if kl > self.kl_max {
            (self.kl_max, self.kl_max_at) = (kl, p);
        }
        self.nll_barz -= logprob(text.ids[p + 1]);
        self.nll_ref -= text.target_logprob[p];
        self.positions += 1;
    }

    fn top1(&self) -> f64 {
        self.top1 as f64 / self.positions as f64
    }

    fn mean_kl(&self) -> f64 {
        self.kl_sum / self.positions as f64
    }

    fn ppl_ratio(&self) -> f64 {
        ((self.nll_barz - self.nll_ref) / self.positions as f64).exp()
    }
}

fn logsumexp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
}

/// The texts, the bundle and its tokenizer, or `None` (saying why) where the data is absent.
fn inputs() -> Option<(Vec<Text>, Bundle, Tokenizer)> {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_REFERENCE_TESTDATA") {
        return None;
    }
    let texts = reference(&PathBuf::from(std::env::var("BARZ_GEMMA4_REFERENCE_TESTDATA").unwrap()));
    let dir = PathBuf::from(std::env::var("BARZ_GEMMA4_BUNDLE").unwrap());
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_hf_json(&bundle.hf_tokenizer_json().unwrap().unwrap()).unwrap();
    Some((texts, bundle, tokenizer))
}

fn options(device: Device) -> Options {
    Options {
        max_positions: 1024,
        device,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    }
}

/// Measures `lm` against the reference: a row per text, the long text's prefilled tail, and
/// last the row of all decoded positions. Prints the table.
fn measure(lm: &mut Gemma4LiteRt, texts: &[Text], tokenizer: &Tokenizer) -> Vec<(String, usize, Measures)> {
    let mut rows = Vec::new();
    let mut all = Measures::default();
    for text in texts {
        let ids = tokenizer.encode(&text.text);
        assert!(
            ids == text.ids,
            "{}: barz's tokenizer and transformers' disagree on the text, so nothing after is comparable \
             (first difference at token {:?})",
            text.name,
            ids.iter().zip(&text.ids).position(|(a, b)| a != b)
        );
        lm.truncate(0).unwrap();
        let mut m = Measures::default();
        for p in 0..text.ids.len() - 1 {
            let logits = lm.decode(text.ids[p]).unwrap();
            m.add(text, p, logits);
        }
        all += &m;
        rows.push((text.name.clone(), text.ids.len(), m));
    }

    // The long text through prefill: all but its last TAIL tokens at once, then decoded.
    let long = texts.iter().max_by_key(|t| t.ids.len()).unwrap();
    let start = long.ids.len() - 1 - TAIL;
    lm.truncate(0).unwrap();
    lm.prefill(&long.ids[..start]).unwrap();
    let mut m = Measures::default();
    for p in start..long.ids.len() - 1 {
        let logits = lm.decode(long.ids[p]).unwrap();
        m.add(long, p, logits);
    }
    rows.push((format!("{} (prefilled, last {TAIL})", long.name), long.ids.len(), m));
    let total = texts.iter().map(|t| t.ids.len()).sum();
    rows.push(("all decoded".to_string(), total, all));

    eprintln!(
        "{:<28} {:>6} {:>6} {:>8} {:>8} {:>6} {:>9}",
        "text", "tokens", "top-1", "KL mean", "KL max", "at", "ppl ratio"
    );
    for (name, tokens, m) in &rows {
        eprintln!(
            "{:<28} {:>6} {:>6.3} {:>8.4} {:>8.3} {:>6} {:>9.4}",
            name,
            tokens,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.kl_max_at,
            m.ppl_ratio()
        );
    }
    rows
}

/// Asserts the bounds: each text's, then those of all decoded positions (the last row).
fn assert_within(rows: &[(String, usize, Measures)]) {
    let (all, texts) = rows.split_last().unwrap();
    for (name, _, m) in texts {
        assert!(
            m.top1() >= MIN_TOP1,
            "{name}: top-1 agreement {:.3} < {MIN_TOP1}",
            m.top1()
        );
        assert!(
            m.mean_kl() <= MAX_MEAN_KL,
            "{name}: mean KL {:.4} > {MAX_MEAN_KL}",
            m.mean_kl()
        );
        let max_ppl = if name.contains("prefilled") {
            MAX_PPL_RATIO_PREFILLED
        } else {
            MAX_PPL_RATIO
        };
        assert!(
            m.ppl_ratio() <= max_ppl,
            "{name}: perplexity ratio {:.4} > {max_ppl}",
            m.ppl_ratio()
        );
    }
    let all = &all.2;
    assert!(
        all.top1() >= MIN_TOP1_ALL,
        "all decoded: top-1 agreement {:.3} < {MIN_TOP1_ALL}",
        all.top1()
    );
    assert!(
        all.mean_kl() <= MAX_MEAN_KL_ALL,
        "all decoded: mean KL {:.4} > {MAX_MEAN_KL_ALL}",
        all.mean_kl()
    );
}

#[test]
fn next_token_distributions_match_the_reference() {
    let Some((texts, bundle, tokenizer)) = inputs() else {
        return;
    };
    let mut lm = Gemma4LiteRt::load(&bundle, options(Device::Cpu)).unwrap();
    assert_within(&measure(&mut lm, &texts, &tokenizer));
}

/// The GPU (fp32), against the same reference and within the same bounds.
#[test]
fn next_token_distributions_on_the_gpu_match_the_reference() {
    let Some((texts, bundle, tokenizer)) = inputs() else {
        return;
    };
    if !barz_testing::gpu_present() {
        return;
    }
    let mut lm = barz_testing::on_gpu_hardware(|| Gemma4LiteRt::load(&bundle, options(Device::Gpu)).unwrap());
    assert_within(&measure(&mut lm, &texts, &tokenizer));
}
