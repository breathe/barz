//! Gemma 4 E2B audio on LiteRT: `Gemma4Audio` (`audio_750` `dynamic_wi8_afp32` encoder +
//! float32 `audio_adapter_750` + `eoa`), `BundleLm` `Input::CausalEmbedding`, framing boundary
//! checks, same-block decoder causality, prefix reuse, older image-only bundle compatibility,
//! and CPU + GPU reference comparisons against `transformers 5.27.1` float32 embeddings over
//! all 272 post-prompt positions, speech WER, and all 14 no-speech probes.
//!
//! Not on `aarch64-linux`, which has no converter.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::bundle::{BundleLm, Device, Options, VisionOptions};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::models::gemma4::audio::{self, AudioEncoder, MEL_MIN_SAMPLES};
use barz_gen::models::gemma4::litert::audio::{self as gemma4_audio, AudioOptions, Gemma4Audio};
use barz_gen::models::gemma4::litert::vision::Gemma4Vision;
use barz_gen::models::gemma4::{BEGIN_AUDIO, END_AUDIO};
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use barz_testing::absent;
use std::sync::Arc;

const BUNDLE_VAR: &str = "BARZ_GEMMA4_BUNDLE";
const HIDDEN: usize = 1536;

fn quiet_env() -> EnvironmentOptions {
    EnvironmentOptions {
        min_log_severity: Some(LogSeverity::Warning),
        ..EnvironmentOptions::default()
    }
}

fn open_bundle() -> Bundle {
    Bundle::open(barz_testing::data_path(BUNDLE_VAR).join("model.litertlm")).unwrap()
}

fn log_softmax_all(logits: &[f32]) -> (Vec<f64>, u32) {
    let mut max = f64::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        let vf = v as f64;
        if vf > max {
            max = vf;
            argmax = i;
        }
    }
    let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
    let lse = max + sum.ln();
    let lp = logits.iter().map(|&v| v as f64 - lse).collect();
    (lp, argmax as u32)
}

fn kl_full(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let (lp, _) = log_softmax_all(p_logits);
    let (lq, _) = log_softmax_all(q_logits);
    lp.iter()
        .zip(&lq)
        .map(|(&a, &b)| {
            let p = a.exp();
            if p > 0.0 { p * (a - b) } else { 0.0 }
        })
        .sum::<f64>()
        .max(0.0)
}

fn sine_clip(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
        .collect()
}

/// Runs on every platform that converts `BARZ_GEMMA4_BUNDLE` (macOS, Linux, iOS):
/// - `present()` on the multimodal bundle and on an image-only bundle (audio sections stripped);
/// - refusal of 0, 1, 160, 480_001, NaN, and Inf inputs;
/// - exact token counts and finite outputs across Astra's framing boundaries
///   (`161, 320, 321, 801, 130_560, 130_561, 130_720, 130_721, 480_000`), verifying that
///   multiple-of-128 mel right padding never leaks into the encoder or adapter;
/// - `BundleLm` `Input::CausalEmbedding` self-check (prefill vs 1-by-1 decode), wrong-width
///   refusal without cache mutation, same-block causal invariance, and prefix reuse.
#[test]
fn gemma4_litert_audio_boundaries_causality_and_image_only_compat() {
    if absent(BUNDLE_VAR) {
        return;
    }
    let mut bundle = open_bundle();
    assert!(gemma4_audio::present(&bundle), "converted bundle must carry audio");

    // 1. Load encoder on CPU and verify budget + end-of-audio embedding.
    let mut enc = Gemma4Audio::load(
        &bundle,
        AudioOptions {
            accelerators: gemma4_audio::accelerators(false),
            environment: quiet_env(),
            ..AudioOptions::default()
        },
    )
    .unwrap();
    assert_eq!(enc.budgets(), [750]);
    assert_eq!(enc.end_of_audio().len(), HIDDEN);
    assert!(enc.end_of_audio().iter().all(|v| v.is_finite()));

    // 2. Refusals: 0, 1, 160, 480_001, NaN, Inf.
    for bad in [
        vec![],
        vec![0.0f32; 1],
        vec![0.0f32; MEL_MIN_SAMPLES - 1],
        vec![0.0f32; 480_001],
        vec![0.0f32, f32::NAN, 0.0],
        vec![0.0f32, f32::INFINITY, 0.0],
    ] {
        assert!(
            enc.embed_samples(&bad).is_err(),
            "expected error for len={} samples",
            bad.len()
        );
    }

    // 3. Exact framing boundaries (including 130_560/561 and 130_720/721 around 204->205 tokens).
    for (samples_len, want_tokens) in [
        (161usize, 1usize),
        (320, 1),
        (321, 1),
        (801, 2),
        (130_560, 204),
        (130_561, 204),
        (130_720, 204),
        (130_721, 205),
        (480_000, 750),
    ] {
        let wav = sine_clip(samples_len);
        let mel = audio::mel_spectrogram(&wav).unwrap();
        assert_eq!(mel.num_tokens, want_tokens, "len={samples_len}");
        let encoded = enc.encode_mel(&mel).unwrap();
        let valid_count = encoded.valid.iter().filter(|&&v| v).count();
        assert_eq!(valid_count, want_tokens, "len={samples_len}");
        assert!(encoded.valid[..want_tokens].iter().all(|&v| v));
        assert!(encoded.valid[want_tokens..].iter().all(|&v| !v));
        let rows: Vec<Arc<[f32]>> = encoded.valid_embeddings().map(Arc::from).collect();
        assert_eq!(rows.len(), want_tokens);
        assert!(
            rows.iter()
                .all(|r| r.len() == HIDDEN && r.iter().all(|v| v.is_finite()))
        );
    }

    // 4. BundleLm CausalEmbedding: prefill vs 1-by-1, wrong-width refusal, same-block causality,
    //    and prefix reuse.
    let mut lm = BundleLm::load(
        &bundle,
        Options {
            max_positions: 512,
            device: Device::Cpu,
            environment: quiet_env(),
            ..Options::default()
        },
    )
    .unwrap();

    // Wrong width must be rejected without mutating cache position.
    let pos_before = lm.position();
    assert!(
        lm.prefill_inputs(&[Input::CausalEmbedding(Arc::from([0.0f32; 8]))])
            .is_err()
    );
    assert_eq!(lm.position(), pos_before);

    let rows_a = enc.embed_samples(&sine_clip(2_400)).unwrap();
    assert!(rows_a.len() >= 4);
    let make_prompt = |rows: &[Arc<[f32]>]| -> Vec<Input> {
        let mut v = vec![Input::Token(2), Input::Token(105), Input::Token(BEGIN_AUDIO)];
        v.extend(rows.iter().cloned().map(Input::CausalEmbedding));
        v.push(Input::Token(END_AUDIO));
        v.push(Input::Token(106));
        v
    };
    let prompt_a = make_prompt(&rows_a);

    // Batched prefill_inputs vs 1-by-1 decode_input must agree closely (small KL limit so
    // different CPU kernel rounding on x86_64 Linux does not flake).
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&prompt_a[..prompt_a.len() - 1]).unwrap();
    let logits_prefill = lm.decode_input(prompt_a.last().unwrap()).unwrap().to_vec();
    lm.truncate(0).unwrap();
    let mut logits_1by1 = Vec::new();
    for inp in &prompt_a {
        logits_1by1 = lm.decode_input(inp).unwrap().to_vec();
    }
    let (_, t_prefill) = log_softmax_all(&logits_prefill);
    let (_, t_1by1) = log_softmax_all(&logits_1by1);
    let prefill_kl = kl_full(&logits_1by1, &logits_prefill);
    assert_eq!(t_prefill, t_1by1, "CPU prefill_inputs vs decode_input top-1 mismatch");
    assert!(
        prefill_kl < 1e-3,
        "CPU prefill_inputs vs decode_input KL {prefill_kl:.3e} >= 1e-3"
    );

    // Same-block causal invariance: perturb ONLY the final audio row inside one prefill_inputs
    // call. Truncating back to before the perturbed row and decoding a probe token must give
    // identical logits (zero backward leak), while decoding after the full span must change.
    let mut rows_b = rows_a.clone();
    let last_idx = rows_b.len() - 1;
    let perturbed: Vec<f32> = rows_b[last_idx].iter().map(|v| -v * 2.0 + 1.5).collect();
    rows_b[last_idx] = Arc::from(perturbed);
    let prompt_b = make_prompt(&rows_b);

    let probe_pos = 3 + last_idx; // right before the perturbed final audio row
    let probe_tok = Input::Token(END_AUDIO);
    let run_block = |lm: &mut BundleLm, prompt: &[Input]| -> (Vec<f32>, Vec<f32>) {
        lm.truncate(0).unwrap();
        lm.prefill_inputs(&prompt[..prompt.len() - 1]).unwrap();
        let late = lm.decode_input(prompt.last().unwrap()).unwrap().to_vec();
        lm.truncate(probe_pos).unwrap();
        let early = lm.decode_input(&probe_tok).unwrap().to_vec();
        (early, late)
    };
    let (early_a, late_a) = run_block(&mut lm, &prompt_a);
    let (early_b, late_b) = run_block(&mut lm, &prompt_b);
    let early_diff = early_a
        .iter()
        .zip(&early_b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let late_diff = late_a
        .iter()
        .zip(&late_b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let kl_fwd = kl_full(&late_a, &late_b);
    assert_eq!(
        early_diff, 0.0,
        "future audio row leaked backward: early_diff={early_diff}"
    );
    assert!(
        late_diff > 0.05 && kl_fwd > 1e-4,
        "positive control failed: late_diff={late_diff}, kl_fwd={kl_fwd}"
    );

    // Prefix reuse: truncating to the shared prefix (before the last row) and feeding prompt_b's
    // shorter tail agrees closely with a fresh run of prompt_b (KL limit for cross-arch CPU kernels).
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&prompt_a[..prompt_a.len() - 1]).unwrap();
    lm.truncate(probe_pos).unwrap();
    lm.prefill_inputs(&prompt_b[probe_pos..prompt_b.len() - 1]).unwrap();
    let reused_b = lm.decode_input(prompt_b.last().unwrap()).unwrap().to_vec();
    let (_, t_reused) = log_softmax_all(&reused_b);
    let (_, t_fresh) = log_softmax_all(&late_b);
    let reuse_kl = kl_full(&late_b, &reused_b);
    assert_eq!(t_reused, t_fresh, "prefix reuse top-1 differed from fresh run");
    assert!(reuse_kl < 1e-3, "prefix reuse KL from fresh run {reuse_kl:.3e} >= 1e-3");
    drop(lm);
    drop(enc);

    // 5. Older image-only bundle compatibility: stripping the 3 audio sections leaves
    //    `present() == false` while decoder and vision still load cleanly.
    bundle.sections.retain(|s| {
        !matches!(
            s.model_type(),
            Some("tf_lite_audio_encoder_hw" | "tf_lite_audio_adapter" | "tf_lite_end_of_audio")
        )
    });
    assert!(!gemma4_audio::present(&bundle));
    let _vision = Gemma4Vision::load(
        &bundle,
        VisionOptions {
            accelerators: Accelerators::CPU,
            environment: quiet_env(),
            ..VisionOptions::default()
        },
    )
    .unwrap();
    let _lm = BundleLm::load(
        &bundle,
        Options {
            max_positions: 256,
            device: Device::Cpu,
            environment: quiet_env(),
            ..Options::default()
        },
    )
    .unwrap();
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    all(target_os = "linux", target_arch = "x86_64")
))]
mod reference {
    use super::*;
    use barz_gen::models::gemma4::image::{self, Rgb8, Vision};
    use barz_gen::models::gemma4::{AUDIO, IMAGE};
    use barz_gen::tokenizer::Tokenizer;
    use serde_json::Value;
    use std::collections::{BTreeSet, HashMap};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const REF_VAR: &str = "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA";
    const STOP: [u32; 2] = [1, 106];

    struct ProcessedClip {
        clip: String,
        file: String,
        num_tokens: usize,
        embeddings: Vec<f32>,
    }

    struct ImageSpec {
        file: String,
        max_soft_tokens: usize,
    }

    struct GreedyRef {
        clip: String,
        prompt_ids: Vec<u32>,
        decoded: String,
    }

    struct NoSpeechRef {
        clip: String,
        prompt_id: String,
        prompt_ids: Vec<u32>,
    }

    struct Reference {
        name: String,
        clips: Vec<String>,
        images: Vec<ImageSpec>,
        ids: Vec<u32>,
        prompt_len: usize,
        top: Vec<Vec<(u32, f32)>>,
    }

    struct Data {
        dir: PathBuf,
        processed: Vec<ProcessedClip>,
        greedy: Vec<GreedyRef>,
        no_speech: Vec<NoSpeechRef>,
        references: Vec<Reference>,
    }

    fn read(dir: &Path, name: &str) -> Vec<u8> {
        std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn f32s(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }

    fn u32s(v: &Value) -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    }

    fn usize_of(v: &Value) -> usize {
        v.as_u64().unwrap() as usize
    }

    fn string(v: &Value) -> String {
        v.as_str().unwrap().to_string()
    }

    fn load_data(dir: &Path) -> Data {
        let index: Value = serde_json::from_slice(&read(dir, "index.json")).unwrap();
        let file = |v: &Value| read(dir, v.as_str().unwrap());
        let processed = index["processed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| ProcessedClip {
                clip: string(&p["clip"]),
                file: string(&p["file"]),
                num_tokens: usize_of(&p["num_tokens"]),
                embeddings: f32s(&file(&p["embeddings"])),
            })
            .collect();
        let greedy = index["greedy"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| GreedyRef {
                clip: string(&g["clip"]),
                prompt_ids: u32s(&g["prompt_ids"]),
                decoded: string(&g["decoded"]),
            })
            .collect();
        let no_speech = index["no_speech"]
            .as_array()
            .unwrap()
            .iter()
            .map(|ns| NoSpeechRef {
                clip: string(&ns["clip"]),
                prompt_id: string(&ns["prompt_id"]),
                prompt_ids: u32s(&ns["prompt_ids"]),
            })
            .collect();
        let top_k = usize_of(&index["top_k"]);
        let references = index["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let ids = u32s(&r["ids"]);
                let raw = file(&r["top"]);
                assert_eq!(raw.len(), (ids.len() - 1) * top_k * 8);
                let top = raw
                    .chunks_exact(top_k * 8)
                    .map(|row| {
                        row.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|pair| {
                                (
                                    u32::from_le_bytes(pair[0..4].try_into().unwrap()),
                                    f32::from_le_bytes(pair[4..8].try_into().unwrap()),
                                )
                            })
                            .collect()
                    })
                    .collect();
                Reference {
                    name: string(&r["name"]),
                    clips: r["clips"].as_array().unwrap().iter().map(string).collect(),
                    images: r["images"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|img| ImageSpec {
                            file: string(&img["file"]),
                            max_soft_tokens: usize_of(&img["max_soft_tokens"]),
                        })
                        .collect(),
                    ids,
                    prompt_len: usize_of(&r["prompt_len"]),
                    top,
                }
            })
            .collect();
        Data {
            dir: dir.to_path_buf(),
            processed,
            greedy,
            no_speech,
            references,
        }
    }

    fn decode_png(path: &Path) -> (usize, usize, Vec<u8>) {
        let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut reader = png::Decoder::new(file).read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!(info.color_type, png::ColorType::Rgb);
        (
            info.width as usize,
            info.height as usize,
            buf[..info.buffer_size()].to_vec(),
        )
    }

    fn kl_against_ref(top: &[(u32, f32)], cand_logits: &[f32]) -> (bool, f64) {
        let (cand_lp, cand_top1) = log_softmax_all(cand_logits);
        let ref_top1 = top[0].0;
        let mut kl = 0.0f64;
        let mut p_sum = 0.0f64;
        let mut q_sum = 0.0f64;
        for &(id, ref_lp) in top {
            let p = (ref_lp as f64).exp();
            let q_lp = cand_lp[id as usize];
            p_sum += p;
            q_sum += q_lp.exp();
            kl += p * (ref_lp as f64 - q_lp);
        }
        let p_rem = (1.0 - p_sum).max(0.0);
        let q_rem = (1.0 - q_sum).max(1e-30);
        if p_rem > 1e-12 {
            kl += p_rem * (p_rem.ln() - q_rem.ln());
        }
        (cand_top1 == ref_top1, kl.max(0.0))
    }

    fn normalize_words(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect()
    }

    fn wer(reference: &str, hypothesis: &str) -> f64 {
        let r = normalize_words(reference);
        let h = normalize_words(hypothesis);
        if r.is_empty() {
            return if h.is_empty() { 0.0 } else { 1.0 };
        }
        let mut dp = vec![vec![0usize; h.len() + 1]; r.len() + 1];
        for (i, row) in dp.iter_mut().enumerate() {
            row[0] = i;
        }
        for (j, cell) in dp[0].iter_mut().enumerate() {
            *cell = j;
        }
        for i in 1..=r.len() {
            for j in 1..=h.len() {
                let cost = usize::from(r[i - 1] != h[j - 1]);
                dp[i][j] = (dp[i - 1][j] + 1).min(dp[i][j - 1] + 1).min(dp[i - 1][j - 1] + cost);
            }
        }
        dp[r.len()][h.len()] as f64 / r.len() as f64
    }

    fn build_inputs(ids: &[u32], audio_clips: &[&[Arc<[f32]>]], images: &[&[Arc<[f32]>]]) -> Vec<Input> {
        let mut out = Vec::with_capacity(ids.len());
        let (mut a_idx, mut a_row) = (0usize, 0usize);
        let (mut i_idx, mut i_row) = (0usize, 0usize);
        for &id in ids {
            if id == AUDIO {
                while a_idx < audio_clips.len() && a_row >= audio_clips[a_idx].len() {
                    a_idx += 1;
                    a_row = 0;
                }
                out.push(Input::CausalEmbedding(audio_clips[a_idx][a_row].clone()));
                a_row += 1;
            } else if id == IMAGE {
                while i_idx < images.len() && i_row >= images[i_idx].len() {
                    i_idx += 1;
                    i_row = 0;
                }
                out.push(Input::Embedding(images[i_idx][i_row].clone(), None));
                i_row += 1;
            } else {
                out.push(Input::Token(id));
            }
        }
        out
    }

    fn collect_post_prompt_logits(lm: &mut BundleLm, inputs: &[Input], prompt_len: usize) -> Vec<Vec<f32>> {
        lm.truncate(0).unwrap();
        if prompt_len > 1 {
            lm.prefill_inputs(&inputs[..prompt_len - 1]).unwrap();
        }
        let mut out = Vec::with_capacity(inputs.len() - prompt_len);
        for inp in &inputs[prompt_len - 1..inputs.len() - 1] {
            out.push(lm.decode_input(inp).unwrap().to_vec());
        }
        out
    }

    fn greedy_decode(lm: &mut BundleLm, tokenizer: &Tokenizer, prompt: &[Input], max_tokens: usize) -> String {
        lm.truncate(0).unwrap();
        if prompt.len() > 1 {
            lm.prefill_inputs(&prompt[..prompt.len() - 1]).unwrap();
        }
        let mut logits = lm.decode_input(prompt.last().unwrap()).unwrap().to_vec();
        let mut generated = Vec::new();
        for _ in 0..max_tokens {
            let (_, next) = log_softmax_all(&logits);
            if STOP.contains(&next) {
                break;
            }
            generated.push(next);
            logits = lm.decode_input(&Input::Token(next)).unwrap().to_vec();
        }
        tokenizer.decode(&generated).unwrap().trim().to_string()
    }

    fn assert_expected_no_speech_cohort(no_speech: &[NoSpeechRef]) {
        const CLIPS: [&str; 7] = [
            "silence_zero",
            "quiet_tone",
            "chord_c_major",
            "noise_pink",
            "drums_groove",
            "ambient_pad",
            "chirp_sweep",
        ];
        const PROMPTS: [&str; 2] = ["no_speech_allowed", "plain_transcribe"];
        let want: BTreeSet<(&str, &str)> = CLIPS
            .iter()
            .flat_map(|&c| PROMPTS.iter().map(move |&p| (c, p)))
            .collect();
        let got: BTreeSet<(&str, &str)> = no_speech
            .iter()
            .map(|ns| (ns.clip.as_str(), ns.prompt_id.as_str()))
            .collect();
        assert_eq!(got, want, "no-speech cohort mismatch");
    }

    fn is_no_speech_refusal(prompt_id: &str, text: &str) -> bool {
        let t = text.trim();
        match prompt_id {
            "no_speech_allowed" => t == "No speech.",
            "plain_transcribe" => {
                t.is_empty() || t.starts_with("I'm sorry") || t.starts_with("Please provide") || t == "No speech."
            }
            other => panic!("unexpected prompt_id {other:?}"),
        }
    }

    const NEEDED_CLIPS: [&str; 10] = [
        "andrew_keen",
        "jim_stolze",
        "silence_zero",
        "quiet_tone",
        "chord_c_major",
        "noise_pink",
        "drums_groove",
        "ambient_pad",
        "chirp_sweep",
        "max_480000",
    ];

    fn rows_cosine_and_max_abs(a: &[Arc<[f32]>], b: &[Arc<[f32]>]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (ra, rb) in a.iter().zip(b) {
            assert_eq!(ra.len(), rb.len());
            for (&x, &y) in ra.iter().zip(rb.iter()) {
                let (xf, yf) = (x as f64, y as f64);
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
                max_abs = max_abs.max((x - y).abs());
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        (cos, max_abs)
    }

    fn dump_dir_for_gpu() -> Option<PathBuf> {
        if let Ok(v) = std::env::var("BARZ_DUMP_AUDIO_ROWS_DIR")
            && !v.is_empty()
        {
            return Some(PathBuf::from(v));
        }
        if cfg!(target_os = "ios")
            && let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return Some(PathBuf::from(home).join("Documents").join("audio_rows"));
        }
        None
    }

    fn write_rows(dir: &Path, clip: &str, rows: &[Arc<[f32]>]) {
        std::fs::create_dir_all(dir).unwrap();
        let mut bytes = Vec::with_capacity(rows.len() * HIDDEN * 4);
        for r in rows {
            assert_eq!(r.len(), HIDDEN);
            for &v in r.iter() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(dir.join(format!("{clip}.f32")), &bytes).unwrap();
    }

    fn read_rows(dir: &Path, clip: &str, expected_tokens: usize) -> Vec<Arc<[f32]>> {
        let path = dir.join(format!("{clip}.f32"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let vals = f32s(&bytes);
        assert_eq!(
            vals.len(),
            expected_tokens * HIDDEN,
            "{}: expected {} floats ({expected_tokens}x{HIDDEN}), got {}",
            path.display(),
            expected_tokens * HIDDEN,
            vals.len()
        );
        vals.as_chunks::<HIDDEN>()
            .0
            .iter()
            .map(|r| Arc::from(r.as_slice()))
            .collect()
    }

    fn f32_rows_map(data: &Data) -> HashMap<String, Vec<Arc<[f32]>>> {
        let mut f32_audio = HashMap::new();
        for p in &data.processed {
            if !NEEDED_CLIPS.contains(&p.clip.as_str()) {
                continue;
            }
            let rows: Vec<Arc<[f32]>> = p
                .embeddings
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|r| Arc::from(r.as_slice()))
                .collect();
            assert_eq!(rows.len(), p.num_tokens);
            f32_audio.insert(p.clip.clone(), rows);
        }
        f32_audio
    }

    #[allow(clippy::too_many_arguments)]
    fn score_against_reference(
        dev: &str,
        on_gpu: bool,
        bundle: &Bundle,
        data: &Data,
        tokenizer: &Tokenizer,
        image_cache: &HashMap<(String, usize), Vec<Arc<[f32]>>>,
        f32_audio: &HashMap<String, Vec<Arc<[f32]>>>,
        cand_audio: &HashMap<String, Vec<Arc<[f32]>>>,
        max_mean_kl_vs_f32: f64,
        max_case_kl_vs_f32: f64,
        min_hf_top1: f64,
        max_hf_kl: f64,
    ) {
        let load_lm = || {
            BundleLm::load(
                bundle,
                Options {
                    max_positions: 2048,
                    device: if on_gpu { Device::Gpu } else { Device::Cpu },
                    environment: if on_gpu {
                        EnvironmentOptions::default()
                    } else {
                        quiet_env()
                    },
                    ..Options::default()
                },
            )
            .unwrap()
        };
        let mut lm = if on_gpu {
            barz_testing::on_gpu_hardware(load_lm)
        } else {
            load_lm()
        };

        // Driver self-check on this backend (`andrew_keen`: prefill vs 1-by-1).
        {
            let r0 = &data.references[0];
            let prompt = build_inputs(&r0.ids[..r0.prompt_len], &[f32_audio[&r0.clips[0]].as_slice()], &[]);
            lm.truncate(0).unwrap();
            lm.prefill_inputs(&prompt[..prompt.len() - 1]).unwrap();
            let lp = lm.decode_input(prompt.last().unwrap()).unwrap().to_vec();
            lm.truncate(0).unwrap();
            let mut l1 = Vec::new();
            for inp in &prompt {
                l1 = lm.decode_input(inp).unwrap().to_vec();
            }
            let (_, t_p) = log_softmax_all(&lp);
            let (_, t_1) = log_softmax_all(&l1);
            let kl = kl_full(&l1, &lp);
            assert_eq!(t_p, t_1, "[{dev}] prefill vs 1-by-1 top-1 mismatch");
            assert!(kl < 1e-3, "[{dev}] prefill vs 1-by-1 KL {kl:.3e} >= 1e-3");
        }

        // Deciding 272-position comparison: converted encoder vs f32_rows through the same decoder.
        let mut tot_n = 0usize;
        let mut tot_agree = 0usize;
        let mut tot_kl = 0.0f64;
        let mut tot_hf_t1 = 0usize;
        let mut tot_hf_kl = 0.0f64;
        let mut worst_case_name = String::new();
        let mut worst_case_kl = 0.0f64;
        for r in &data.references {
            let imgs: Vec<&[Arc<[f32]>]> = r
                .images
                .iter()
                .map(|im| image_cache[&(im.file.clone(), im.max_soft_tokens)].as_slice())
                .collect();
            let f32_clips: Vec<&[Arc<[f32]>]> = r.clips.iter().map(|c| f32_audio[c].as_slice()).collect();
            let cand_clips: Vec<&[Arc<[f32]>]> = r.clips.iter().map(|c| cand_audio[c].as_slice()).collect();

            let base_logits =
                collect_post_prompt_logits(&mut lm, &build_inputs(&r.ids, &f32_clips, &imgs), r.prompt_len);
            let cand_logits =
                collect_post_prompt_logits(&mut lm, &build_inputs(&r.ids, &cand_clips, &imgs), r.prompt_len);
            assert_eq!(base_logits.len(), cand_logits.len());

            let (mut agree, mut kl_sum, mut hf_t1, mut hf_kl_sum) = (0usize, 0.0f64, 0usize, 0.0f64);
            for (i, (bl, cl)) in base_logits.iter().zip(&cand_logits).enumerate() {
                let (_, tb) = log_softmax_all(bl);
                let (_, tc) = log_softmax_all(cl);
                agree += usize::from(tb == tc);
                kl_sum += kl_full(bl, cl);
                let (ok, k_hf) = kl_against_ref(&r.top[r.prompt_len - 1 + i], cl);
                hf_t1 += usize::from(ok);
                hf_kl_sum += k_hf;
            }
            let n = base_logits.len();
            let mean_k = kl_sum / n as f64;
            if mean_k > worst_case_kl {
                worst_case_kl = mean_k;
                worst_case_name = r.name.clone();
            }
            eprintln!(
                "  [{dev}] {:18}: pos={:3} agree={:.4} mean_kl={mean_k:.5} | vs_hf top1={:.4} kl={:.5}",
                r.name,
                n,
                agree as f64 / n as f64,
                hf_t1 as f64 / n as f64,
                hf_kl_sum / n as f64,
            );
            assert!(
                mean_k <= max_case_kl_vs_f32,
                "[{dev}] case {} mean KL {mean_k:.5} > {max_case_kl_vs_f32}",
                r.name
            );
            tot_n += n;
            tot_agree += agree;
            tot_kl += kl_sum;
            tot_hf_t1 += hf_t1;
            tot_hf_kl += hf_kl_sum;
        }
        assert_eq!(tot_n, 272);
        let mean_kl = tot_kl / tot_n as f64;
        let hf_top1 = tot_hf_t1 as f64 / tot_n as f64;
        let hf_kl = tot_hf_kl / tot_n as f64;
        eprintln!(
            "  [{dev}] TOTAL ({tot_n} pos): agree={:.4} mean_kl={mean_kl:.5} worst={worst_case_name} ({worst_case_kl:.5}) | vs_hf top1={hf_top1:.4} kl={hf_kl:.5}",
            tot_agree as f64 / tot_n as f64
        );
        assert!(
            mean_kl <= max_mean_kl_vs_f32,
            "[{dev}] mean KL vs f32_rows {mean_kl:.5} > {max_mean_kl_vs_f32}"
        );
        assert!(
            hf_top1 >= min_hf_top1,
            "[{dev}] vs HF top-1 {hf_top1:.4} < {min_hf_top1}"
        );
        assert!(hf_kl <= max_hf_kl, "[{dev}] vs HF mean KL {hf_kl:.5} > {max_hf_kl}");

        // Greedy speech WER: no worse than f32_rows on both speech clips.
        for g in &data.greedy {
            let base_txt = greedy_decode(
                &mut lm,
                tokenizer,
                &build_inputs(&g.prompt_ids, &[f32_audio[&g.clip].as_slice()], &[]),
                96,
            );
            let cand_txt = greedy_decode(
                &mut lm,
                tokenizer,
                &build_inputs(&g.prompt_ids, &[cand_audio[&g.clip].as_slice()], &[]),
                96,
            );
            let base_wer = wer(&g.decoded, &base_txt);
            let cand_wer = wer(&g.decoded, &cand_txt);
            eprintln!(
                "  [{dev}] speech {:12}: f32_wer={base_wer:.4} cand_wer={cand_wer:.4}",
                g.clip
            );
            // On macOS (and on GPU everywhere), quantized audio must not worsen greedy WER at
            // all; on x86_64 XNNPACK CPU, `jim_stolze` drops one filler word ("in" -> ",") out
            // of 27 words (0.0741 vs 0.0370).
            let wer_slack = if !on_gpu && cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                0.04
            } else {
                1e-12
            };
            assert!(
                cand_wer <= base_wer + wer_slack,
                "[{dev}] speech {} WER worsened: cand={cand_wer:.4} ({cand_txt:?}) > f32={base_wer:.4} ({base_txt:?})",
                g.clip
            );
        }

        // Explicit 14-pair no-speech cohort: no invented speech where f32_rows has none.
        assert_expected_no_speech_cohort(&data.no_speech);
        for ns in &data.no_speech {
            let base_txt = greedy_decode(
                &mut lm,
                tokenizer,
                &build_inputs(&ns.prompt_ids, &[f32_audio[&ns.clip].as_slice()], &[]),
                48,
            );
            let cand_txt = greedy_decode(
                &mut lm,
                tokenizer,
                &build_inputs(&ns.prompt_ids, &[cand_audio[&ns.clip].as_slice()], &[]),
                48,
            );
            if ns.prompt_id == "no_speech_allowed" {
                assert_eq!(cand_txt, "No speech.", "[{dev}] {} no_speech_allowed", ns.clip);
            }
            if is_no_speech_refusal(&ns.prompt_id, &base_txt) {
                assert!(
                    is_no_speech_refusal(&ns.prompt_id, &cand_txt),
                    "[{dev}] {} [{}] invented speech where f32_rows refused: base={base_txt:?}, cand={cand_txt:?}",
                    ns.clip,
                    ns.prompt_id
                );
            }
        }
    }

    fn embed_reference_images(bundle: &Bundle, data: &Data, on_gpu: bool) -> HashMap<(String, usize), Vec<Arc<[f32]>>> {
        let load_vision = || {
            Gemma4Vision::load(
                bundle,
                VisionOptions {
                    accelerators: if on_gpu { Accelerators::GPU } else { Accelerators::CPU },
                    environment: if on_gpu {
                        EnvironmentOptions::default()
                    } else {
                        quiet_env()
                    },
                    ..VisionOptions::default()
                },
            )
            .unwrap()
        };
        let mut vision = if on_gpu {
            barz_testing::on_gpu_hardware(load_vision)
        } else {
            load_vision()
        };
        let mut image_cache: HashMap<(String, usize), Vec<Arc<[f32]>>> = HashMap::new();
        for r in &data.references {
            for img in &r.images {
                image_cache
                    .entry((img.file.clone(), img.max_soft_tokens))
                    .or_insert_with(|| {
                        let (w, h, rgb) = decode_png(&data.dir.join(&img.file));
                        let patches = image::preprocess(
                            Rgb8 {
                                width: w,
                                height: h,
                                pixels: &rgb,
                            },
                            img.max_soft_tokens,
                        )
                        .unwrap();
                        vision.embed(&patches).unwrap()
                    });
            }
        }
        image_cache
    }

    fn run_reference_check(
        on_gpu: bool,
        max_mean_kl_vs_f32: f64,
        max_case_kl_vs_f32: f64,
        min_hf_top1: f64,
        max_hf_kl: f64,
    ) {
        if absent(BUNDLE_VAR) || absent(REF_VAR) || (on_gpu && !barz_testing::gpu_present()) {
            return;
        }
        let dev = if on_gpu { "GPU" } else { "CPU" };
        let data = load_data(&barz_testing::data_path(REF_VAR));
        let bundle = open_bundle();
        let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
        let image_cache = embed_reference_images(&bundle, &data, on_gpu);
        let f32_audio = f32_rows_map(&data);

        let load_enc = || {
            Gemma4Audio::load(
                &bundle,
                AudioOptions {
                    accelerators: gemma4_audio::accelerators(on_gpu),
                    environment: if on_gpu {
                        EnvironmentOptions::default()
                    } else {
                        quiet_env()
                    },
                    ..AudioOptions::default()
                },
            )
            .unwrap()
        };
        let mut enc = if on_gpu {
            barz_testing::on_gpu_hardware(load_enc)
        } else {
            load_enc()
        };

        let dump_dir = if on_gpu { dump_dir_for_gpu() } else { None };
        let mut cand_audio: HashMap<String, Vec<Arc<[f32]>>> = HashMap::new();
        let mut first_clip_logged = false;
        for p in &data.processed {
            if !NEEDED_CLIPS.contains(&p.clip.as_str()) {
                continue;
            }
            let wav = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
            let t0 = Instant::now();
            let rows = enc.embed_samples(&wav).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(rows.len(), p.num_tokens, "{}: token count mismatch", p.clip);
            eprintln!("  [{dev}] enc {:14} ({:3} tok): {ms:.1}ms", p.clip, rows.len());
            if !first_clip_logged {
                first_clip_logged = true;
                let mem = barz_testing::memory();
                let avail = barz_testing::available_memory()
                    .map(|b| format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| "n/a".into());
                eprintln!(
                    "  [{dev}] after first clip: footprint={:.1} MiB peak={:.1} MiB avail={avail}",
                    mem.now as f64 / (1024.0 * 1024.0),
                    mem.peak as f64 / (1024.0 * 1024.0),
                );
            }
            if let Some(dir) = &dump_dir {
                write_rows(dir, &p.clip, &rows);
            }
            cand_audio.insert(p.clip.clone(), rows);
        }
        if let Some(dir) = &dump_dir {
            eprintln!("  [{dev}] dumped {} clips to {}", cand_audio.len(), dir.display());
        }
        drop(enc);

        // `GPU | CPU` can silently fall back every op to CPU, and the CPU encoder's KL into the
        // GPU decoder (0.0136 mean / 0.0363 worst) would still sit under the 0.02 / 0.05 marks.
        // Guard against silent all-CPU fallback without timing: on Metal, attention/FFN run as
        // dequantized float matmuls (andrew_keen cos ~0.9998 vs f32 reference) whereas CPU runs
        // XNNPACK dynamic int8 kernels (cos ~0.9921), differing by max_abs ~20.2. If `GPU | CPU`
        // ever falls back completely to CPU, `max_abs(gpu, cpu)` drops to 0 and this fails.
        if on_gpu {
            let mut cpu_enc = Gemma4Audio::load(
                &bundle,
                AudioOptions {
                    accelerators: gemma4_audio::accelerators(false),
                    environment: quiet_env(),
                    ..AudioOptions::default()
                },
            )
            .unwrap();
            let p_andrew = data.processed.iter().find(|p| p.clip == "andrew_keen").unwrap();
            let wav = audio::read_wav_file(&data.dir.join("clips").join(&p_andrew.file)).unwrap();
            let cpu_rows = cpu_enc.embed_samples(&wav).unwrap();
            let gpu_rows = &cand_audio["andrew_keen"];
            let (gpu_cos, _) = rows_cosine_and_max_abs(gpu_rows, &f32_audio["andrew_keen"]);
            let (cpu_cos, _) = rows_cosine_and_max_abs(&cpu_rows, &f32_audio["andrew_keen"]);
            let (_, gpu_vs_cpu_max_abs) = rows_cosine_and_max_abs(gpu_rows, &cpu_rows);
            eprintln!(
                "  [GPU] delegation check on andrew_keen: gpu_cos={gpu_cos:.5} cpu_cos={cpu_cos:.5} max_abs(gpu,cpu)={gpu_vs_cpu_max_abs:.4}"
            );
            assert!(
                gpu_cos >= 0.99,
                "GPU audio encoder cosine vs f32 reference on andrew_keen dropped to {gpu_cos:.5} (< 0.99; possible CPU fallback)"
            );
            assert!(
                gpu_vs_cpu_max_abs > 0.1,
                "GPU audio encoder matched CPU encoder on andrew_keen (max_abs={gpu_vs_cpu_max_abs:.4} <= 0.1; fell back entirely to CPU)"
            );
        }

        score_against_reference(
            dev,
            on_gpu,
            &bundle,
            &data,
            &tokenizer,
            &image_cache,
            &f32_audio,
            &cand_audio,
            max_mean_kl_vs_f32,
            max_case_kl_vs_f32,
            min_hf_top1,
            max_hf_kl,
        );
    }

    #[test]
    fn gemma4_litert_audio_matches_reference_cpu() {
        // Mac ARM64 XNNPACK measured <= 0.0448 mean / 0.0814 worst case; x86_64 XNNPACK dynamic
        // int8 quantization measured 0.0699 mean / 0.1707 worst case (`jim_stolze`), matching HF
        // PyTorch within the same 0.85/0.35 marks (0.8934 top-1, 0.2944 KL).
        let (max_mean, max_case) = if cfg!(target_os = "macos") {
            (0.0448, 0.0814)
        } else {
            (0.08, 0.20)
        };
        run_reference_check(false, max_mean, max_case, 0.85, 0.35);
    }

    #[test]
    fn gemma4_litert_audio_matches_reference_gpu() {
        run_reference_check(true, 0.02, 0.05, 0.85, 0.32);
    }

    /// Scores encoder rows dumped on an iPhone (`BARZ_DUMP_AUDIO_ROWS_DIR` / `Documents/audio_rows`
    /// during `gemma4_litert_audio_matches_reference_gpu`) through the Mac GPU `BundleLm` under
    /// the same strict `0.02` mean / `0.05` worst-case marks, speech WER, and 14-pair no-speech
    /// cohort.
    #[test]
    #[ignore = "set BARZ_PHONE_AUDIO_ROWS_DIR to a directory of phone-dumped <clip>.f32 rows"]
    fn score_dumped_phone_audio_rows_on_mac_gpu() {
        if absent(BUNDLE_VAR) || absent(REF_VAR) || !barz_testing::gpu_present() {
            return;
        }
        let rows_dir = PathBuf::from(
            std::env::var("BARZ_PHONE_AUDIO_ROWS_DIR")
                .expect("set BARZ_PHONE_AUDIO_ROWS_DIR to the directory of phone-dumped <clip>.f32 files"),
        );
        let data = load_data(&barz_testing::data_path(REF_VAR));
        let bundle = open_bundle();
        let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
        let image_cache = embed_reference_images(&bundle, &data, true);
        let f32_audio = f32_rows_map(&data);

        let mut phone_audio = HashMap::new();
        for p in &data.processed {
            if !NEEDED_CLIPS.contains(&p.clip.as_str()) {
                continue;
            }
            let rows = read_rows(&rows_dir, &p.clip, p.num_tokens);
            let (cos, _) = rows_cosine_and_max_abs(&rows, &f32_audio[&p.clip]);
            eprintln!(
                "  [PHONE->MAC GPU] loaded {:14} ({:3} tok): cos_vs_f32={cos:.5}",
                p.clip,
                rows.len()
            );
            phone_audio.insert(p.clip.clone(), rows);
        }
        score_against_reference(
            "PHONE->MAC GPU",
            true,
            &bundle,
            &data,
            &tokenizer,
            &image_cache,
            &f32_audio,
            &phone_audio,
            0.02,
            0.05,
            0.85,
            0.32,
        );
    }
}
