//! Gemma 4 E2B USM Conformer audio encoder and causal-audio decoder on MLX
//! (`models::gemma4::{audio, mlx::audio}`), measured against transformers 5.27.1 in float32
//! (`nix/testdata/gemma4-e2b-audio-reference.nix`).
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::chat::{Content, Conversation, Message, Part, Role};
use barz_gen::models::gemma4::audio::{self, AudioEncoder};
use barz_gen::models::gemma4::image::{self, Rgb8, Vision};
use barz_gen::models::gemma4::mlx::audio::{self as mlx_audio, Gemma4MlxAudio};
use barz_gen::models::gemma4::mlx::vision::Gemma4MlxVision;
use barz_gen::models::gemma4::mlx::{Device, Gemma4Mlx, Options, Weights};
use barz_gen::models::gemma4::{self, AUDIO, BEGIN_AUDIO, END_AUDIO, IMAGE, RenderOptions};
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::Session;
use barz_gen::tokenizer::Tokenizer;
use barz_testing::absent;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const VAR: &str = "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA";
const MODEL_HF: &str = "BARZ_GEMMA4_HF";
const MODEL_QAT: &str = "BARZ_GEMMA4_MLX_QAT";
const MODEL_PLAIN: &str = "BARZ_GEMMA4_MLX";
const MODEL_12B: &str = "BARZ_GEMMA4_12B_MLX_8BIT";

const HIDDEN: usize = 1536;
const CONFORMER_HIDDEN: usize = 1024;
const STOP: [u32; 2] = [1, 106];

/// Isolated per-stage float32 tolerances against transformers 5.27.1 (each stage fed the
/// reference's own input). `sscp` allows 3e-5 for GPU conv2d reduction order (`2.009e-5`
/// measured on `andrew_keen`); on macOS all 12 Conformer layers, `output_proj`, and
/// `embed_audio` stay at 2e-5, while on Linux (ROCm `gfx1151` FMA and OpenBLAS CPU) measured
/// worst isolated `rel_rms` is `2.11e-5` GPU / `3.5e-5` CPU at `cos = 1.0000000`.
const F32_ISOLATED_SSCP_REL_RMS_TOL: f64 = 3e-5;
#[cfg(target_os = "macos")]
const F32_ISOLATED_REL_RMS_TOL: f64 = 2e-5;
#[cfg(not(target_os = "macos"))]
const F32_ISOLATED_REL_RMS_TOL: f64 = 5e-5;
/// End-to-end float32 tolerance for all 14 non-sine clips (and layers 0..=9 of every clip);
/// on Linux ROCm `silence_zero` measured `1.062e-4` at `cos = 1.0000000`.
#[cfg(target_os = "macos")]
const F32_REL_RMS_TOL: f64 = 1e-4;
#[cfg(not(target_os = "macos"))]
const F32_REL_RMS_TOL: f64 = 1.5e-4;
/// End-to-end float32 tolerance at layer 10 for the 3 pure-sine clips (PyTorch float32 itself
/// is 9.8e-5 from float64 at `chord_c_major:layer_10`).
const F32_SINE_L10_REL_RMS_TOL: f64 = 2e-4;
/// End-to-end float32 tolerance from layer 11 onward for the 3 pure-sine clips whose own
/// PyTorch float32 reference diverges from true float64 by 1.8e-4..9.2e-4 (decisions.md);
/// on Linux ROCm `quiet_tone` measured `1.899e-3` at `cos = 0.9999999`.
#[cfg(target_os = "macos")]
const F32_SINE_L11_REL_RMS_TOL: f64 = 1e-3;
#[cfg(not(target_os = "macos"))]
const F32_SINE_L11_REL_RMS_TOL: f64 = 2.5e-3;
/// End-to-end float32 tolerance for `chirp_sweep` (220->1760 Hz sine sweep, where PyTorch
/// float32 itself is 1.226e-4 from true float64).
const F32_CHIRP_L11_REL_RMS_TOL: f64 = 3e-4;
const F32_ROW_COS_MIN: f64 = 0.999_999;
const SINE_CONDITIONING_CLIPS: [&str; 3] = ["quiet_tone", "chord_c_major", "max_480000"];

struct LayerDumps {
    enc_frames: usize,
    enc_valid: usize,
    enc_mask: Vec<bool>,
    sscp: Vec<f32>,
    layers: Vec<Vec<f32>>,
    output_proj: Vec<f32>,
}

struct ProcessedClip {
    clip: String,
    file: String,
    num_samples: usize,
    num_mel_frames: usize,
    valid_mel_frames: usize,
    num_tokens: usize,
    ref_mel: Vec<f32>,
    ref_mel_mask: Vec<bool>,
    embeddings: Vec<f32>,
    layer_dumps: Option<LayerDumps>,
}

struct ImageSpec {
    file: String,
    max_soft_tokens: usize,
}

struct GreedyRef {
    clip: String,
    prompt_ids: Vec<u32>,
    decoded: String,
    unverified_transcript: String,
}

struct NoSpeechRef {
    clip: String,
    prompt_id: String,
    prompt: String,
    prompt_ids: Vec<u32>,
    decoded: String,
}

struct Reference {
    name: String,
    clips: Vec<String>,
    images: Vec<ImageSpec>,
    ids: Vec<u32>,
    prompt_len: usize,
    post_prompt_positions: usize,
    target_logprob: Vec<f64>,
    top: Vec<Vec<(u32, f32)>>,
}

struct Data {
    dir: PathBuf,
    processed: Vec<ProcessedClip>,
    greedy: Vec<GreedyRef>,
    no_speech: Vec<NoSpeechRef>,
    references: Vec<Reference>,
    total_post_prompt_positions: usize,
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

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn usize_of(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

fn string(v: &Value) -> String {
    v.as_str().unwrap().to_string()
}

fn load(dir: &Path) -> Data {
    let index: Value = serde_json::from_slice(&read(dir, "index.json")).unwrap();
    let file = |v: &Value| read(dir, v.as_str().unwrap());
    let processed = index["processed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let layer_dumps = p.get("layer_dumps").map(|ld| LayerDumps {
                enc_frames: usize_of(&ld["enc_frames"]),
                enc_valid: usize_of(&ld["enc_valid"]),
                enc_mask: file(&ld["enc_mask"]).into_iter().map(|b| b != 0).collect(),
                sscp: f32s(&file(&ld["sscp"])),
                layers: ld["layers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|f| f32s(&file(f)))
                    .collect(),
                output_proj: f32s(&file(&ld["output_proj"])),
            });
            ProcessedClip {
                clip: string(&p["clip"]),
                file: string(&p["file"]),
                num_samples: usize_of(&p["num_samples"]),
                num_mel_frames: usize_of(&p["num_mel_frames"]),
                valid_mel_frames: usize_of(&p["valid_mel_frames"]),
                num_tokens: usize_of(&p["num_tokens"]),
                ref_mel: f32s(&file(&p["mel"])),
                ref_mel_mask: file(&p["mel_mask"]).into_iter().map(|b| b != 0).collect(),
                embeddings: f32s(&file(&p["embeddings"])),
                layer_dumps,
            }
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
            unverified_transcript: string(&g["unverified_transcript"]),
        })
        .collect();
    let no_speech = index["no_speech"]
        .as_array()
        .unwrap()
        .iter()
        .map(|ns| NoSpeechRef {
            clip: string(&ns["clip"]),
            prompt_id: string(&ns["prompt_id"]),
            prompt: string(&ns["prompt"]),
            prompt_ids: u32s(&ns["prompt_ids"]),
            decoded: string(&ns["decoded"]),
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
                post_prompt_positions: usize_of(&r["post_prompt_positions"]),
                target_logprob: f64s(&r["target_logprob"]),
                top,
            }
        })
        .collect();
    let total_post_prompt_positions = usize_of(&index["total_post_prompt_positions"]);
    Data {
        dir: dir.to_path_buf(),
        processed,
        greedy,
        no_speech,
        references,
        total_post_prompt_positions,
    }
}

fn decode_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    assert_eq!(frame.bit_depth, png::BitDepth::Eight, "{}", path.display());
    let bytes = &buffer[..frame.buffer_size()];
    let rgb = match frame.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
        other => panic!("{}: a {other:?} PNG", path.display()),
    };
    (frame.width as usize, frame.height as usize, rgb)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}

/// Compares row-major `[rows, width]` matrices: returns `(max_rel_rms, worst_row_cos, max_abs)`.
fn compare_matrix(got: &[f32], want: &[f32], width: usize, label: &str) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    assert_eq!(got.len() % width, 0, "{label}: not divisible by width {width}");
    let mut max_rel = 0.0f64;
    let mut worst_cos = 1.0f64;
    let mut max_abs = 0.0f64;
    for (r, (gr, wr)) in got.chunks_exact(width).zip(want.chunks_exact(width)).enumerate() {
        assert!(
            gr.iter().all(|v| v.is_finite()) && wr.iter().all(|v| v.is_finite()),
            "{label} row {r}: non-finite values"
        );
        let row_max = gr
            .iter()
            .zip(wr)
            .map(|(a, b)| (*a as f64 - *b as f64).abs())
            .fold(0.0f64, f64::max);
        max_abs = max_abs.max(row_max);
        let w_rms = rms(wr);
        if w_rms == 0.0 {
            assert_eq!(row_max, 0.0, "{label} row {r}: expected exact zero, got max {row_max}");
        } else {
            max_rel = max_rel.max(row_max / w_rms);
            worst_cos = worst_cos.min(cosine(gr, wr));
        }
    }
    (max_rel, worst_cos, max_abs)
}

fn kl_full(p: &[f32], q: &[f32]) -> f64 {
    let lse = |v: &[f32]| -> f64 {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    p.iter()
        .zip(q)
        .map(|(&a, &b)| {
            let pa = a as f64 - lp;
            let qb = b as f64 - lq;
            pa.exp() * (pa - qb)
        })
        .sum()
}

fn normalize_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '\'' || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let ref_w = normalize_words(reference);
    let hyp_w = normalize_words(hypothesis);
    if ref_w.is_empty() {
        return if hyp_w.is_empty() { 0.0 } else { 1.0 };
    }
    let mut dp: Vec<usize> = (0..=hyp_w.len()).collect();
    for (i, r) in ref_w.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        for (j, h) in hyp_w.iter().enumerate() {
            let cur = dp[j + 1];
            let cost = usize::from(r != h);
            dp[j + 1] = (dp[j + 1] + 1).min(dp[j] + 1).min(prev + cost);
            prev = cur;
        }
    }
    dp[hyp_w.len()] as f64 / ref_w.len() as f64
}

#[derive(Default, Clone)]
struct Measures {
    positions: usize,
    top1: usize,
    kl: f64,
    kl_max: f64,
    nll_barz: f64,
    nll_ref: f64,
}

impl Measures {
    fn add(&mut self, r: &Reference, p: usize, logits: &[f32]) {
        assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits at pos {p}");
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
        let logprob = |id: u32| logits[id as usize] as f64 - lse;
        let argmax = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap();
        let top = &r.top[p];
        self.top1 += (argmax as u32 == top[0].0) as usize;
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
        assert!(kl.is_finite());
        self.kl_max = self.kl_max.max(kl);
        self.kl += kl;
        self.nll_barz -= logprob(r.ids[p + 1]);
        self.nll_ref -= r.target_logprob[p];
        self.positions += 1;
    }

    fn extend(&mut self, other: &Measures) {
        self.positions += other.positions;
        self.top1 += other.top1;
        self.kl += other.kl;
        self.kl_max = self.kl_max.max(other.kl_max);
        self.nll_barz += other.nll_barz;
        self.nll_ref += other.nll_ref;
    }

    fn top1(&self) -> f64 {
        self.top1 as f64 / self.positions as f64
    }

    fn mean_kl(&self) -> f64 {
        self.kl / self.positions as f64
    }

    fn ppl_ratio(&self) -> f64 {
        ((self.nll_barz - self.nll_ref) / self.positions as f64).exp()
    }
}

fn processed_by_name<'a>(data: &'a Data, name: &str) -> &'a ProcessedClip {
    data.processed
        .iter()
        .find(|p| p.clip == name)
        .unwrap_or_else(|| panic!("unknown clip {name}"))
}

fn build_inputs(
    data: &Data,
    r: &Reference,
    audio_enc: &mut Gemma4MlxAudio,
    vision: Option<&mut Gemma4MlxVision>,
) -> Vec<Input> {
    let mut audio_rows: Vec<Vec<Arc<[f32]>>> = Vec::new();
    for clip_name in &r.clips {
        let p = processed_by_name(data, clip_name);
        let samples = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        let rows = audio_enc.embed_samples(&samples).unwrap();
        assert_eq!(rows.len(), p.num_tokens);
        audio_rows.push(rows);
    }
    let mut image_rows: Vec<Vec<Arc<[f32]>>> = Vec::new();
    if !r.images.is_empty() {
        let v = vision.expect("mixed image+audio case needs vision encoder");
        for img in &r.images {
            let (w, h, rgb) = decode_rgb(&data.dir.join(&img.file));
            let patches = image::preprocess(
                Rgb8 {
                    pixels: &rgb,
                    width: w,
                    height: h,
                },
                img.max_soft_tokens,
            )
            .unwrap();
            let rows = v.embed(&patches).unwrap();
            image_rows.push(rows);
        }
    }

    let mut inputs = Vec::with_capacity(r.ids.len());
    let mut a_idx = 0usize;
    let mut i_idx = 0usize;
    let mut pos = 0usize;
    while pos < r.ids.len() {
        if r.ids[pos] == AUDIO {
            let start = pos;
            while pos < r.ids.len() && r.ids[pos] == AUDIO {
                pos += 1;
            }
            let rows = &audio_rows[a_idx];
            assert_eq!(rows.len(), pos - start, "{}: audio span len mismatch", r.name);
            inputs.extend(rows.iter().cloned().map(Input::CausalEmbedding));
            a_idx += 1;
        } else if r.ids[pos] == IMAGE {
            let start = pos;
            while pos < r.ids.len() && r.ids[pos] == IMAGE {
                pos += 1;
            }
            let rows = &image_rows[i_idx];
            assert_eq!(rows.len(), pos - start, "{}: image span len mismatch", r.name);
            inputs.extend(rows.iter().cloned().map(|row| Input::Embedding(row, None)));
            i_idx += 1;
        } else {
            inputs.push(Input::Token(r.ids[pos]));
            pos += 1;
        }
    }
    assert_eq!(a_idx, audio_rows.len());
    assert_eq!(i_idx, image_rows.len());
    inputs
}

fn greedy_decode(lm: &mut Gemma4Mlx, tokenizer: &Tokenizer, prompt: &[Input], max_new: usize) -> String {
    lm.truncate(0).unwrap();
    let (prefix, last) = prompt.split_at(prompt.len() - 1);
    lm.prefill_inputs(prefix).unwrap();
    let mut logits = lm.decode_input(&last[0]).unwrap().to_vec();
    let mut state = SamplerState::new(Sampler::Greedy);
    let mut generated = Vec::new();
    for _ in 0..max_new {
        let next = state.sample(&logits);
        if STOP.contains(&next) {
            break;
        }
        generated.push(next);
        logits = lm.decode(next).unwrap().to_vec();
    }
    tokenizer.decode(&generated).unwrap().trim().to_string()
}

const EXPECTED_NO_SPEECH_CLIPS: [&str; 7] = [
    "ambient_pad",
    "chirp_sweep",
    "chord_c_major",
    "drums_groove",
    "noise_pink",
    "quiet_tone",
    "silence_zero",
];
const EXPECTED_NO_SPEECH_PROMPTS: [&str; 2] = ["no_speech_allowed", "plain_transcribe"];

fn assert_expected_no_speech_cohort(no_speech: &[NoSpeechRef]) {
    let mut got: Vec<(&str, &str)> = no_speech
        .iter()
        .map(|ns| (ns.clip.as_str(), ns.prompt_id.as_str()))
        .collect();
    got.sort_unstable();
    let mut want: Vec<(&str, &str)> = EXPECTED_NO_SPEECH_CLIPS
        .iter()
        .flat_map(|&c| EXPECTED_NO_SPEECH_PROMPTS.iter().map(move |&p| (c, p)))
        .collect();
    want.sort_unstable();
    assert_eq!(
        got, want,
        "no-speech cohort mismatch (missing or duplicate clip/prompt pairs)"
    );
}

/// Explicit list of accepted no-speech answers for each fixed prompt (anything outside this
/// list fails the E2B no-speech gate).
fn is_accepted_no_speech(prompt_id: &str, decoded: &str) -> bool {
    let trimmed = decoded.trim();
    match prompt_id {
        "no_speech_allowed" => matches!(trimmed, "No speech."),
        "plain_transcribe" => matches!(
            trimmed,
            "" | "No speech."
                | "I'm sorry, I cannot transcribe the audio."
                | "I'm sorry, I'm unable to transcribe that audio."
        ),
        _ => false,
    }
}

fn expand_prompt_audio(prompt_ids: &[u32], rows: &[Arc<[f32]>]) -> Vec<Input> {
    let mut inputs = Vec::with_capacity(prompt_ids.len());
    let mut idx = 0usize;
    for &tid in prompt_ids {
        if tid == AUDIO {
            inputs.push(Input::CausalEmbedding(rows[idx].clone()));
            idx += 1;
        } else {
            inputs.push(Input::Token(tid));
        }
    }
    assert_eq!(idx, rows.len());
    inputs
}

#[test]
fn present_dispatches_and_refuses_unknown_audio_model_type() {
    let tmp = std::env::temp_dir().join(format!("barz-audio-present-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Missing/null audio_config -> Ok(false).
    std::fs::write(tmp.join("config.json"), r#"{"audio_config": null}"#).unwrap();
    assert!(!mlx_audio::present(&tmp).unwrap());

    // 2. Unknown audio_config.model_type -> Err (must NOT silently report Ok(false)).
    std::fs::write(
        tmp.join("config.json"),
        r#"{"audio_config": {"model_type": "gemma4_future_audio"}, "text_config": {"hidden_size": 1536}}"#,
    )
    .unwrap();
    // Write a minimal valid empty safetensors file so load_safetensors succeeds before match.
    let mut st = Vec::new();
    st.extend_from_slice(&2u64.to_le_bytes());
    st.extend_from_slice(b"{}");
    std::fs::write(tmp.join("model.safetensors"), &st).unwrap();

    let err_p = mlx_audio::present(&tmp).unwrap_err().to_string();
    assert!(err_p.contains("gemma4_future_audio"), "unexpected error: {err_p}");
    let err_l = Gemma4MlxAudio::load(&tmp).unwrap_err().to_string();
    assert!(
        err_l.contains("gemma4_future_audio") || err_l.contains("boa_token_id"),
        "unexpected load error: {err_l}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

fn verify_conformer_float32(device: Device) {
    let data = load(Path::new(&std::env::var(VAR).unwrap()));
    let model_dir = PathBuf::from(std::env::var(MODEL_PLAIN).unwrap());
    assert!(mlx_audio::present(&model_dir).unwrap());

    let mut enc = Gemma4MlxAudio::load_with(&model_dir, device, Weights::Float32).unwrap();
    let tag_dev = if device == Device::Gpu { "gpu" } else { "cpu" };

    let mut worst_iso = (String::new(), 0.0f64, 1.0f64);
    let mut worst_e2e_regular = (String::new(), 0.0f64, 1.0f64);
    let mut worst_e2e_sine = (String::new(), 0.0f64, 1.0f64);
    let mut isolated_clips = Vec::new();
    let mut failures = Vec::new();

    for p in &data.processed {
        let wav = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        assert_eq!(wav.len(), p.num_samples, "{}", p.clip);
        let mel = audio::mel_spectrogram(&wav).unwrap();
        assert_eq!(mel.num_tokens, p.num_tokens, "{}", p.clip);
        let is_sine = SINE_CONDITIONING_CLIPS.contains(&p.clip.as_str());
        let is_chirp = p.clip == "chirp_sweep";
        let l11_tol = if is_sine {
            F32_SINE_L11_REL_RMS_TOL
        } else if is_chirp {
            F32_CHIRP_L11_REL_RMS_TOL
        } else {
            F32_REL_RMS_TOL
        };

        if let Some(ld) = &p.layer_dumps {
            isolated_clips.push(p.clip.as_str());
            // 1. Isolated stages: every stage fed the reference's own input (`sscp <= 3e-5`,
            //    all 12 layers / `output_proj` / `embed_audio` `<= 2e-5`).
            let ref_mel = audio::MelSpectrogram {
                features: p.ref_mel.clone(),
                mask: p.ref_mel_mask.clone(),
                num_samples: p.num_samples,
                num_frames: p.num_mel_frames,
                valid_frames: p.valid_mel_frames,
                num_bins: audio::MEL_BINS,
                num_tokens: p.num_tokens,
            };
            let ref_layer_slices: Vec<&[f32]> = ld.layers.iter().map(|v| v.as_slice()).collect();
            let iso = enc
                .run_conformer_isolated(&ref_mel, &ld.sscp, &ref_layer_slices, &ld.output_proj)
                .unwrap();
            assert_eq!(iso.enc_frames, ld.enc_frames, "{}: iso enc_frames", p.clip);
            assert_eq!(iso.enc_valid, ld.enc_valid, "{}: iso enc_valid", p.clip);
            assert_eq!(iso.enc_mask, ld.enc_mask, "{}: iso enc_mask", p.clip);

            let mut check_iso = |stage: &str, got: &[f32], want: &[f32], width: usize, tol: f64| {
                let label = format!("{tag_dev}:iso:{}:{stage}", p.clip);
                let (r, c, a) = compare_matrix(got, want, width, &label);
                if r > worst_iso.1 {
                    worst_iso = (label.clone(), r, c);
                }
                if r > tol || c < F32_ROW_COS_MIN {
                    failures.push(format!("{label}: rel={r:.3e} (tol {tol:.1e}) cos={c:.7} max={a:.3e}"));
                }
            };
            check_iso(
                "sscp",
                &iso.sscp,
                &ld.sscp,
                CONFORMER_HIDDEN,
                F32_ISOLATED_SSCP_REL_RMS_TOL,
            );
            for (idx, (gl, wl)) in iso.layers.iter().zip(&ld.layers).enumerate() {
                check_iso(
                    &format!("layer_{idx:02}"),
                    gl,
                    wl,
                    CONFORMER_HIDDEN,
                    F32_ISOLATED_REL_RMS_TOL,
                );
            }
            check_iso(
                "output_proj",
                &iso.output_proj,
                &ld.output_proj,
                HIDDEN,
                F32_ISOLATED_REL_RMS_TOL,
            );
            let iso_emb: Vec<f32> = iso.embeddings.iter().flat_map(|row| row.iter().copied()).collect();
            check_iso("embed_audio", &iso_emb, &p.embeddings, HIDDEN, F32_ISOLATED_REL_RMS_TOL);

            // 2. End-to-end trace through all 12 layers from our own Rust mel.
            let trace = enc.embed_mel_with_layers(&mel).unwrap();
            assert_eq!(trace.enc_frames, ld.enc_frames, "{}: enc_frames", p.clip);
            assert_eq!(trace.enc_valid, ld.enc_valid, "{}: enc_valid", p.clip);
            assert_eq!(trace.enc_mask, ld.enc_mask, "{}: enc_mask", p.clip);

            let (r, c, a) = compare_matrix(&trace.sscp, &ld.sscp, CONFORMER_HIDDEN, &format!("{}:sscp", p.clip));
            eprintln!(
                "  f32({tag_dev}) {} sscp: rel_rms={r:.3e} cos={c:.7} max_abs={a:.3e}",
                p.clip
            );
            if r > F32_REL_RMS_TOL || c < F32_ROW_COS_MIN {
                failures.push(format!("{tag_dev}:{} sscp: rel={r:.3e} cos={c:.7}", p.clip));
            }

            assert_eq!(trace.layers.len(), ld.layers.len());
            for (idx, (gl, wl)) in trace.layers.iter().zip(&ld.layers).enumerate() {
                let tag = format!("{}:layer_{idx:02}", p.clip);
                let tol = if idx >= 11 {
                    l11_tol
                } else if idx == 10 && is_sine {
                    F32_SINE_L10_REL_RMS_TOL
                } else {
                    F32_REL_RMS_TOL
                };
                let (r, c, a) = compare_matrix(gl, wl, CONFORMER_HIDDEN, &tag);
                if idx == 0 || idx == 10 || idx == 11 || r > tol || c < F32_ROW_COS_MIN {
                    eprintln!("  f32({tag_dev}) {tag}: rel_rms={r:.3e} cos={c:.7} max_abs={a:.3e}");
                }
                if r > tol || c < F32_ROW_COS_MIN {
                    failures.push(format!("{tag_dev}:{tag}: rel={r:.3e} (tol {tol:.1e}) cos={c:.7}"));
                }
            }

            let (r, c, a) = compare_matrix(
                &trace.output_proj,
                &ld.output_proj,
                HIDDEN,
                &format!("{}:output_proj", p.clip),
            );
            eprintln!(
                "  f32({tag_dev}) {} output_proj: rel_rms={r:.3e} cos={c:.7} max_abs={a:.3e}",
                p.clip
            );
            if r > l11_tol || c < F32_ROW_COS_MIN {
                failures.push(format!("{tag_dev}:{} output_proj: rel={r:.3e} cos={c:.7}", p.clip));
            }

            let flat: Vec<f32> = trace.embeddings.iter().flat_map(|row| row.iter().copied()).collect();
            let (r, c, a) = compare_matrix(&flat, &p.embeddings, HIDDEN, &format!("{}:embed_audio", p.clip));
            eprintln!(
                "  f32({tag_dev}) {} embed_audio: rel_rms={r:.3e} cos={c:.7} max_abs={a:.3e}",
                p.clip
            );
            let slot = if is_sine || is_chirp {
                &mut worst_e2e_sine
            } else {
                &mut worst_e2e_regular
            };
            if r > slot.1 {
                *slot = (p.clip.clone(), r, c);
            }
            if r > l11_tol || c < F32_ROW_COS_MIN {
                failures.push(format!(
                    "{tag_dev}:{} embed_audio: rel={r:.3e} (tol {l11_tol:.1e}) cos={c:.7}",
                    p.clip
                ));
            }
        } else {
            let rows = enc.embed_mel(&mel).unwrap();
            let flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();
            let (r, c, a) = compare_matrix(&flat, &p.embeddings, HIDDEN, &format!("{}:embed_audio", p.clip));
            eprintln!(
                "  f32({tag_dev}) {:14} embed_audio: rel_rms={r:.3e} cos={c:.7} max_abs={a:.3e}",
                p.clip
            );
            let slot = if is_sine || is_chirp {
                &mut worst_e2e_sine
            } else {
                &mut worst_e2e_regular
            };
            if r > slot.1 {
                *slot = (p.clip.clone(), r, c);
            }
            if r > l11_tol || c < F32_ROW_COS_MIN {
                failures.push(format!(
                    "{tag_dev}:{} embed_audio: rel={r:.3e} (tol {l11_tol:.1e}) cos={c:.7}",
                    p.clip
                ));
            }
        }
    }
    for req in ["andrew_keen", "quiet_tone", "chord_c_major", "max_480000"] {
        assert!(
            isolated_clips.contains(&req),
            "reference must carry per-layer dumps for {req} (found {isolated_clips:?})"
        );
    }
    eprintln!(
        "SUMMARY f32({tag_dev}): {} isolated clips checked; worst isolated={} ({:.3e}, cos={:.7}); worst 15-clip e2e={} ({:.3e}, cos={:.7}); worst 3-sine e2e={} ({:.3e}, cos={:.7})",
        isolated_clips.len(),
        worst_iso.0,
        worst_iso.1,
        worst_iso.2,
        worst_e2e_regular.0,
        worst_e2e_regular.1,
        worst_e2e_regular.2,
        worst_e2e_sine.0,
        worst_e2e_sine.1,
        worst_e2e_sine.2
    );
    assert!(
        failures.is_empty(),
        "f32({tag_dev}) exceeded tolerances:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn gemma4_e2b_conformer_float32_matches_transformers_per_layer_cpu() {
    if absent(VAR) || absent(MODEL_PLAIN) {
        return;
    }
    verify_conformer_float32(Device::Cpu);
}

#[test]
fn gemma4_e2b_conformer_float32_matches_transformers_per_layer_gpu() {
    if absent(VAR) || absent(MODEL_PLAIN) || !barz_testing::gpu_present() {
        return;
    }
    // Isolated float32 test process: disable TF32 so MLX runs true IEEE float32.
    // SAFETY: single-threaded before MLX is initialized.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    verify_conformer_float32(Device::Gpu);
}

#[test]
fn gemma4_e2b_audio_float32_decoder_matches_transformers_gpu() {
    if absent(VAR) || absent(MODEL_HF) || !barz_testing::gpu_present() {
        return;
    }
    // Isolated float32 test process: disable TF32 so both Conformer and decoder run IEEE float32.
    // SAFETY: single-threaded before MLX is initialized.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };

    let data = load(Path::new(&std::env::var(VAR).unwrap()));
    let model_dir = PathBuf::from(std::env::var(MODEL_HF).unwrap());
    let mut audio_enc = Gemma4MlxAudio::load_with(&model_dir, Device::Gpu, Weights::Float32).unwrap();
    let mut vision = Gemma4MlxVision::load(&model_dir, Device::Gpu, Weights::Float32).unwrap();
    let mut lm = Gemma4Mlx::load(
        &model_dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Float32,
            max_positions: 2048,
        },
    )
    .unwrap();

    let mut total = Measures::default();
    for r in &data.references {
        let inputs = build_inputs(&data, r, &mut audio_enc, Some(&mut vision));
        lm.truncate(0).unwrap();
        let mut m = Measures::default();
        lm.prefill_inputs(&inputs[..r.prompt_len - 1]).unwrap();
        for (p, input) in inputs.iter().enumerate().take(inputs.len() - 1).skip(r.prompt_len - 1) {
            let logits = lm.decode_input(input).unwrap();
            m.add(r, p, logits);
        }
        assert_eq!(m.positions, r.post_prompt_positions, "{}", r.name);
        eprintln!(
            "  e2b_f32 ref {:18}: pos={:3} top1={:.4} mean_kl={:.7} max_kl={:.7} ppl_ratio={:.5}",
            r.name,
            m.positions,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.ppl_ratio()
        );
        total.extend(&m);
    }
    assert_eq!(total.positions, data.total_post_prompt_positions);
    eprintln!(
        "  e2b_f32 TOTAL ({} pos): top1={:.4} mean_kl={:.7} max_kl={:.7} ppl_ratio={:.5}",
        total.positions,
        total.top1(),
        total.mean_kl(),
        total.kl_max,
        total.ppl_ratio()
    );
    assert!(total.top1() >= 0.999, "E2B f32 top-1 {:.4} < 0.999", total.top1());
    assert!(total.mean_kl() <= 1e-4, "E2B f32 mean KL {:.7} > 1e-4", total.mean_kl());
}

#[test]
fn gemma4_e2b_conformer_production_candidates_gpu() {
    if absent(VAR) || absent(MODEL_PLAIN) || absent(MODEL_QAT) || !barz_testing::gpu_present() {
        return;
    }
    // Default MLX environment (NO MLX_ENABLE_TF32=0): isolate BF16 vs float32 encoder impact
    // directly through the exact same 4-bit QAT decoder, plus timing/memory/encoder parity.
    let data = load(Path::new(&std::env::var(VAR).unwrap()));
    let model_dir = PathBuf::from(std::env::var(MODEL_PLAIN).unwrap());

    for (label, weights) in [("bf16_stored", Weights::Stored), ("f32_default_tf32", Weights::Float32)] {
        barz_mlx::reset_peak_memory();
        let t_load = Instant::now();
        let mut enc = Gemma4MlxAudio::load_with(&model_dir, Device::Gpu, weights).unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let mut worst_rel = 0.0f64;
        let mut worst_cos = 1.0f64;
        let mut worst_clip = String::new();
        let mut max_30s_ms = 0.0f64;
        for p in &data.processed {
            let wav = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
            let mel = audio::mel_spectrogram(&wav).unwrap();
            let t0 = Instant::now();
            let rows = enc.embed_mel(&mel).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if p.clip == "max_480000" {
                max_30s_ms = ms;
            }
            let flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();
            let (r, c, _) = compare_matrix(&flat, &p.embeddings, HIDDEN, &format!("{label}:{}", p.clip));
            if c < worst_cos {
                worst_cos = c;
                worst_clip = p.clip.clone();
            }
            worst_rel = worst_rel.max(r);
            if matches!(p.clip.as_str(), "andrew_keen" | "jim_stolze") {
                assert!(c >= 0.995, "{label} speech {}: cos {c:.7} < 0.995", p.clip);
            }
        }
        let peak_mib = barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0);
        eprintln!(
            "candidate {label:16}: load={load_ms:.1}ms, 30s={max_30s_ms:.1}ms, peak={peak_mib:.1} MiB, \
             18-clip worst rel_rms={worst_rel:.3e}, worst_cos={worst_cos:.7} (on {worst_clip})"
        );
    }

    // Direct comparison (3a): BF16 encoder vs float32 encoder through the SAME 4-bit QAT decoder.
    let qat_dir = PathBuf::from(std::env::var(MODEL_QAT).unwrap());
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(qat_dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut vision = Gemma4MlxVision::load(&qat_dir, Device::Gpu, Weights::Stored).unwrap();
    let mut lm = Gemma4Mlx::load(
        &qat_dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();
    let mut enc_bf16 = Gemma4MlxAudio::load_with(&qat_dir, Device::Gpu, Weights::Stored).unwrap();
    let mut enc_f32 = Gemma4MlxAudio::load_with(&qat_dir, Device::Gpu, Weights::Float32).unwrap();

    let mut total_pos = 0usize;
    let mut total_top1_agree = 0usize;
    let mut total_kl_sum = 0.0f64;
    let mut total_kl_max = 0.0f64;
    let mut case_kls = Vec::new();
    for r in &data.references {
        let inputs_f32 = build_inputs(&data, r, &mut enc_f32, Some(&mut vision));
        let inputs_bf16 = build_inputs(&data, r, &mut enc_bf16, Some(&mut vision));

        let mut collect_logits = |inputs: &[Input]| -> Vec<Vec<f32>> {
            lm.truncate(0).unwrap();
            lm.prefill_inputs(&inputs[..r.prompt_len - 1]).unwrap();
            let mut out = Vec::with_capacity(r.post_prompt_positions);
            for input in inputs.iter().take(inputs.len() - 1).skip(r.prompt_len - 1) {
                out.push(lm.decode_input(input).unwrap().to_vec());
            }
            out
        };
        let logits_f32 = collect_logits(&inputs_f32);
        let logits_bf16 = collect_logits(&inputs_bf16);
        assert_eq!(logits_f32.len(), r.post_prompt_positions);

        let mut agree = 0usize;
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        for (lf, lb) in logits_f32.iter().zip(&logits_bf16) {
            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap()
            };
            if argmax(lf) == argmax(lb) {
                agree += 1;
            }
            let k = kl_full(lf, lb);
            kl_sum += k;
            kl_max = kl_max.max(k);
        }
        let mean_k = kl_sum / logits_f32.len() as f64;
        eprintln!(
            "  bf16_vs_f32_enc {:18}: pos={:3} top1_agree={:.4} mean_kl={:.6} max_kl={:.6}",
            r.name,
            logits_f32.len(),
            agree as f64 / logits_f32.len() as f64,
            mean_k,
            kl_max
        );
        case_kls.push((r.name.clone(), mean_k));
        total_pos += logits_f32.len();
        total_top1_agree += agree;
        total_kl_sum += kl_sum;
        total_kl_max = total_kl_max.max(kl_max);
    }
    let overall_mean_kl = total_kl_sum / total_pos as f64;
    let overall_top1 = total_top1_agree as f64 / total_pos as f64;
    eprintln!(
        "  bf16_vs_f32_enc TOTAL ({total_pos} pos): top1_agree={overall_top1:.4} mean_kl={overall_mean_kl:.6} max_kl={total_kl_max:.6}"
    );

    // Direct comparison (3b): greedy speech & all 7x2 no-speech transcripts with f32 vs bf16 encoder.
    let mut speech_wer_pairs = Vec::new();
    for g in &data.greedy {
        let p = processed_by_name(&data, &g.clip);
        let samples = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        let rows_f32 = enc_f32.embed_samples(&samples).unwrap();
        let rows_bf16 = enc_bf16.embed_samples(&samples).unwrap();
        let dec_f32 = greedy_decode(&mut lm, &tokenizer, &expand_prompt_audio(&g.prompt_ids, &rows_f32), 96);
        let dec_bf16 = greedy_decode(&mut lm, &tokenizer, &expand_prompt_audio(&g.prompt_ids, &rows_bf16), 96);
        let wer_f32 = word_error_rate(&g.decoded, &dec_f32);
        let wer_bf16 = word_error_rate(&g.decoded, &dec_bf16);
        eprintln!(
            "  greedy_compare {:12}: f32_enc(wer={wer_f32:.4})={dec_f32:?} | bf16_enc(wer={wer_bf16:.4})={dec_bf16:?}",
            g.clip
        );
        speech_wer_pairs.push((g.clip.clone(), wer_f32, wer_bf16));
    }

    assert_expected_no_speech_cohort(&data.no_speech);
    let (mut bad_f32, mut bad_bf16) = (0usize, 0usize);
    for ns in &data.no_speech {
        let p = processed_by_name(&data, &ns.clip);
        let samples = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        let rows_f32 = enc_f32.embed_samples(&samples).unwrap();
        let rows_bf16 = enc_bf16.embed_samples(&samples).unwrap();
        let dec_f32 = greedy_decode(&mut lm, &tokenizer, &expand_prompt_audio(&ns.prompt_ids, &rows_f32), 64);
        let dec_bf16 = greedy_decode(
            &mut lm,
            &tokenizer,
            &expand_prompt_audio(&ns.prompt_ids, &rows_bf16),
            64,
        );
        let ok_f32 = is_accepted_no_speech(&ns.prompt_id, &dec_f32);
        let ok_bf16 = is_accepted_no_speech(&ns.prompt_id, &dec_bf16);
        if !ok_f32 {
            bad_f32 += 1;
        }
        if !ok_bf16 {
            bad_bf16 += 1;
        }
        eprintln!(
            "  no_speech_compare {:14} [{:17}]: f32_enc(ok={ok_f32})={dec_f32:?} | bf16_enc(ok={ok_bf16})={dec_bf16:?}",
            ns.clip, ns.prompt_id
        );
    }

    // Fixed pass marks for BF16 as production default:
    assert!(
        overall_mean_kl <= 0.01,
        "BF16 vs f32 encoder mean KL {overall_mean_kl:.6} > 0.01"
    );
    for (name, mk) in &case_kls {
        assert!(*mk <= 0.03, "BF16 vs f32 encoder case {name} mean KL {mk:.6} > 0.03");
    }
    for (clip, wf, wb) in &speech_wer_pairs {
        assert!(
            *wb <= *wf + 1e-9,
            "BF16 encoder worse WER on {clip}: bf16={wb:.4} > f32={wf:.4}"
        );
    }
    assert_eq!(bad_f32, 0, "f32 encoder had {bad_f32} unaccepted no-speech outputs");
    assert_eq!(bad_bf16, 0, "bf16 encoder had {bad_bf16} unaccepted no-speech outputs");
}

#[test]
fn gemma4_e2b_audio_decoder_session_and_causality_gpu() {
    if absent(VAR) || absent(MODEL_QAT) || !barz_testing::gpu_present() {
        return;
    }
    let data = load(Path::new(&std::env::var(VAR).unwrap()));
    let model_dir = PathBuf::from(std::env::var(MODEL_QAT).unwrap());
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(model_dir.join("tokenizer.json")).unwrap()).unwrap();
    let render_options = RenderOptions::from_dir(&model_dir).unwrap();
    let mut audio_enc = Gemma4MlxAudio::load(&model_dir).unwrap();
    let mut vision = Gemma4MlxVision::load(&model_dir, Device::Gpu, Weights::Stored).unwrap();
    let mut lm = Gemma4Mlx::load(
        &model_dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();

    // 1. Teacher-forced top-64 KL + top-1 on all 6 references (272 post-prompt positions).
    let mut total = Measures::default();
    for r in &data.references {
        let inputs = build_inputs(&data, r, &mut audio_enc, Some(&mut vision));
        lm.truncate(0).unwrap();
        let mut m = Measures::default();
        lm.prefill_inputs(&inputs[..r.prompt_len - 1]).unwrap();
        for (p, input) in inputs.iter().enumerate().take(inputs.len() - 1).skip(r.prompt_len - 1) {
            let logits = lm.decode_input(input).unwrap();
            m.add(r, p, logits);
        }
        assert_eq!(m.positions, r.post_prompt_positions, "{}", r.name);
        eprintln!(
            "  e2b_qat ref {:18}: pos={:3} top1={:.4} mean_kl={:.5} max_kl={:.5} ppl_ratio={:.4}",
            r.name,
            m.positions,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.ppl_ratio()
        );
        assert!(
            m.mean_kl() <= 0.22,
            "E2B QAT case {} mean KL {:.5} > 0.22",
            r.name,
            m.mean_kl()
        );
        total.extend(&m);
    }
    assert_eq!(total.positions, data.total_post_prompt_positions);
    eprintln!(
        "  e2b_qat TOTAL ({} pos): top1={:.4} mean_kl={:.5} max_kl={:.5} ppl_ratio={:.4}",
        total.positions,
        total.top1(),
        total.mean_kl(),
        total.kl_max,
        total.ppl_ratio()
    );
    // Regression limits for the 4-bit QAT decoder's distance from float32 (not encoder accuracy).
    assert!(total.top1() >= 0.90, "E2B QAT top-1 {:.4} < 0.90", total.top1());
    assert!(total.mean_kl() <= 0.14, "E2B QAT mean KL {:.5} > 0.14", total.mean_kl());

    // 2. Same-block causality check: submit the entire audio span `[rows]` (including the
    //    mutated final row) in ONE single `prefill_inputs` forward block, read the late
    //    positive-control logits at `<audio|>`, then `truncate` to earlier positions computed
    //    inside that same forward block and probe their KV states via `<audio|>`. Covers both
    //    a short 2-token clip (`len_801`) and a 750-token clip straddling E2B's 512 sliding
    //    window (`max_480000`, probing both pre-512 position 400 and same-window position 740).
    for (clip_name, probe_indices) in [("len_801", &[0usize][..]), ("max_480000", &[400usize, 740usize][..])] {
        let p = processed_by_name(&data, clip_name);
        let samples = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        let rows_a = audio_enc.embed_samples(&samples).unwrap();
        assert!(rows_a.len() >= 2);
        let mut rows_b = rows_a.clone();
        let last_perturbed: Vec<f32> = rows_a.last().unwrap().iter().map(|&v| -v).collect();
        *rows_b.last_mut().unwrap() = Arc::from(last_perturbed);

        let run_same_block = |lm: &mut Gemma4Mlx, rows: &[Arc<[f32]>]| -> (Vec<Vec<f32>>, Vec<f32>) {
            lm.truncate(0).unwrap();
            let mut seq = vec![Input::Token(2), Input::Token(BEGIN_AUDIO)];
            seq.extend(rows.iter().cloned().map(Input::CausalEmbedding));
            seq.push(Input::Token(END_AUDIO));
            // Single forward prefill containing ALL audio rows (both earlier probe positions and the final row).
            lm.prefill_inputs(&seq[..seq.len() - 1]).unwrap();
            let late_logits = lm.decode_input(seq.last().unwrap()).unwrap().to_vec();
            // Truncate back to each earlier position (in descending order so each reads the KV
            // states written during the single full prefill block) and probe with `<audio|>`.
            let mut probe_logits = Vec::with_capacity(probe_indices.len());
            for &idx in probe_indices.iter().rev() {
                let probe_pos = 2 + idx;
                lm.truncate(probe_pos + 1).unwrap();
                probe_logits.push(lm.decode_input(&Input::Token(END_AUDIO)).unwrap().to_vec());
            }
            probe_logits.reverse();
            (probe_logits, late_logits)
        };
        let (early_a_list, late_a) = run_same_block(&mut lm, &rows_a);
        let (early_b_list, late_b) = run_same_block(&mut lm, &rows_b);

        assert_eq!(late_a.len(), late_b.len(), "{clip_name}: late logits len mismatch");
        assert!(!late_a.is_empty());
        assert!(
            late_a.iter().chain(&late_b).all(|v| v.is_finite()),
            "{clip_name}: non-finite late logits"
        );
        let late_diff = late_a
            .iter()
            .zip(&late_b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let kl_forward = kl_full(&late_a, &late_b);
        assert!(
            late_diff > 1e-3 && kl_forward > 1e-3,
            "{clip_name}: mutating final audio row had no forward effect (diff={late_diff}, kl={kl_forward})"
        );

        for (&idx, (early_a, early_b)) in probe_indices.iter().zip(early_a_list.iter().zip(&early_b_list)) {
            assert_eq!(
                early_a.len(),
                early_b.len(),
                "{clip_name}@{idx}: early logits len mismatch"
            );
            assert_eq!(early_a.len(), late_a.len());
            assert!(
                early_a.iter().chain(early_b).all(|v| v.is_finite()),
                "{clip_name}@{idx}: non-finite early logits"
            );
            let early_diff = early_a
                .iter()
                .zip(early_b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let kl_backward = kl_full(early_a, early_b);
            eprintln!(
                "  causality(same-block) {clip_name} (n={}, probe={idx}): early_diff={early_diff:.3e}, kl_back={kl_backward:.3e}, late_diff={late_diff:.4}, kl_fwd={kl_forward:.5}",
                rows_a.len()
            );
            assert!(
                early_diff <= 1e-4 && kl_backward <= 1e-5,
                "{clip_name}@{idx}: mutating final audio row leaked backward in same prefill block (diff={early_diff}, kl={kl_backward})"
            );
        }
    }

    // 3. Two-turn session prefix reuse, same-length different clip (no reuse), and A->B late edit.
    let build_audio_prompt = |rows: &[Arc<[f32]>], question: &str| -> Vec<Input> {
        let conv = Conversation {
            messages: vec![Message {
                content: Content::Parts(vec![Part::Audio, Part::Text(question.into())]),
                ..Message::text(Role::User, "")
            }],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let rendered = gemma4::render_with_options(&conv, render_options).unwrap();
        let ids = tokenizer.encode(&rendered);
        gemma4::expand_audio(&ids, &[rows.to_vec()]).unwrap()
    };

    let p_andrew = processed_by_name(&data, "andrew_keen");
    let wav_a = audio::read_wav_file(&data.dir.join("clips").join(&p_andrew.file)).unwrap();
    let rows_a = audio_enc.embed_samples(&wav_a).unwrap();

    let p_q1 = build_audio_prompt(&rows_a, "Who is speaking?");
    let p_q2 = build_audio_prompt(&rows_a, "Where is the speaker based?");
    let boa_pos = p_q1.iter().position(|i| *i == Input::Token(BEGIN_AUDIO)).unwrap();
    let eoa_pos = p_q1.iter().position(|i| *i == Input::Token(END_AUDIO)).unwrap();
    let aud_start = boa_pos + 1;
    assert_eq!(eoa_pos - aud_start, rows_a.len());

    lm.truncate(0).unwrap();
    let mut session = Session::new(lm).unwrap();
    session.feed(&p_q1).unwrap();
    let logits_q2_reused = session.feed(&p_q2).unwrap().to_vec();
    let plan_same = *session.last_plan().unwrap();
    eprintln!("  two-turn same clip: plan={plan_same:?}, eoa_pos={eoa_pos}");
    assert!(
        plan_same.keep > eoa_pos,
        "second question on same clip must reuse past END_AUDIO ({eoa_pos}): {plan_same:?}"
    );

    // Different clip of the exact same sample length must NOT reuse any audio rows.
    let p_jim = processed_by_name(&data, "jim_stolze");
    let jim_wav = audio::read_wav_file(&data.dir.join("clips").join(&p_jim.file)).unwrap();
    let diff_rows = audio_enc.embed_samples(&jim_wav[..wav_a.len()]).unwrap();
    assert_eq!(diff_rows.len(), rows_a.len());
    let p_diff = build_audio_prompt(&diff_rows, "Where is the speaker based?");
    let logits_diff_reused = session.feed(&p_diff).unwrap().to_vec();
    let plan_diff = *session.last_plan().unwrap();
    eprintln!("  different same-length clip: plan={plan_diff:?}, aud_start={aud_start}");
    assert_eq!(
        plan_diff.keep, aud_start,
        "different clip of same length must not reuse audio rows: {plan_diff:?}"
    );

    // Late-differing same-length audio A -> B (modifying only the final 320 samples):
    // earlier invariant Conformer chunks stay bit-identical and are reused; changed tail is not.
    let mut wav_b = wav_a.clone();
    let tail_start = wav_b.len() - 320;
    for s in &mut wav_b[tail_start..] {
        *s = (*s + 0.15).clamp(-1.0, 1.0);
    }
    let rows_b = audio_enc.embed_samples(&wav_b).unwrap();
    assert_eq!(rows_a.len(), rows_b.len());
    let common_rows = rows_a.iter().zip(&rows_b).take_while(|(a, b)| a == b).count();
    assert!(
        common_rows > 0 && common_rows < rows_a.len(),
        "expected partial invariant causal prefix, got {common_rows}/{}",
        rows_a.len()
    );
    let p_a = build_audio_prompt(&rows_a, "Where is the speaker based?");
    let p_b = build_audio_prompt(&rows_b, "Where is the speaker based?");
    session.feed(&p_a).unwrap();
    let logits_b_reused = session.feed(&p_b).unwrap().to_vec();
    let plan_late = *session.last_plan().unwrap();
    let want_keep = aud_start + common_rows;
    eprintln!(
        "  A->B late edit: common_rows={common_rows}/{}, plan={plan_late:?}",
        rows_a.len()
    );
    assert_eq!(
        plan_late.keep, want_keep,
        "A->B late edit must reuse invariant prefix ({want_keep}) and not changed tail"
    );

    // Compare reused logits against fresh sessions for Q2, diff, and B.
    let mut lm = session.into_lm();
    for (label, prompt, reused) in [
        ("two-turn Q2", &p_q2, &logits_q2_reused),
        ("same-length diff", &p_diff, &logits_diff_reused),
        ("A->B late edit", &p_b, &logits_b_reused),
    ] {
        lm.truncate(0).unwrap();
        let mut fresh = Session::new(lm).unwrap();
        let fresh_logits = fresh.feed(prompt).unwrap().to_vec();
        let kl = kl_full(&fresh_logits, reused);
        eprintln!("  session {label} KL(fresh || reused) = {kl:.6}");
        assert!(kl <= 5e-3, "session {label} fresh vs reused KL {kl:.6} > 5e-3");
        lm = fresh.into_lm();
    }

    // 4. Greedy speech transcription WER delta vs float32 reference.
    for g in &data.greedy {
        let p = processed_by_name(&data, &g.clip);
        let samples = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        let rows = audio_enc.embed_samples(&samples).unwrap();
        let mut inputs = Vec::with_capacity(g.prompt_ids.len());
        let mut idx = 0usize;
        for &tid in &g.prompt_ids {
            if tid == AUDIO {
                inputs.push(Input::CausalEmbedding(rows[idx].clone()));
                idx += 1;
            } else {
                inputs.push(Input::Token(tid));
            }
        }
        assert_eq!(idx, rows.len());
        let got = greedy_decode(&mut lm, &tokenizer, &inputs, 96);
        let wer_vs_ref = word_error_rate(&g.decoded, &got);
        let wer_unverified = word_error_rate(&g.unverified_transcript, &got);
        eprintln!(
            "  greedy speech {} (e2b_qat): wer_vs_f32={wer_vs_ref:.4} wer_unverified={wer_unverified:.4} decoded={got:?}",
            g.clip
        );
        assert!(
            wer_vs_ref <= 0.10,
            "{}: E2B QAT diverged from float32 reference (WER {wer_vs_ref:.4}): got={got:?} ref={:?}",
            g.clip,
            g.decoded
        );
    }

    // 5. Two-prompt no-speech probes on all 7 no-speech clips, checked against an explicit
    //    accepted-answer list (`0/7` unaccepted on both prompts).
    assert_expected_no_speech_cohort(&data.no_speech);
    let (mut bad_allowed, mut bad_plain) = (0usize, 0usize);
    for ns in &data.no_speech {
        let p = processed_by_name(&data, &ns.clip);
        let samples = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        let rows = audio_enc.embed_samples(&samples).unwrap();
        let inputs = expand_prompt_audio(&ns.prompt_ids, &rows);
        let got = greedy_decode(&mut lm, &tokenizer, &inputs, 64);
        let accepted = is_accepted_no_speech(&ns.prompt_id, &got);
        if ns.prompt_id == "no_speech_allowed" && !accepted {
            bad_allowed += 1;
        }
        if ns.prompt_id == "plain_transcribe" && !accepted {
            bad_plain += 1;
        }
        eprintln!(
            "  no_speech e2b_qat {:14} [{:17}] accepted={accepted}: {got:?} (f32={:?})",
            ns.clip, ns.prompt_id, ns.decoded
        );
    }
    eprintln!("  no_speech e2b_qat unaccepted: no_speech_allowed={bad_allowed}/7, plain_transcribe={bad_plain}/7");
    assert_eq!(
        bad_allowed, 0,
        "E2B QAT failed no_speech_allowed on {bad_allowed}/7 clips"
    );
    assert_eq!(bad_plain, 0, "E2B QAT failed plain_transcribe on {bad_plain}/7 clips");
}

#[test]
#[ignore = "measures 12B 8-bit on the 7 E2B no-speech clips x 2 prompts for decisions.md"]
fn gemma4_12b_no_speech_probe_gpu() {
    if absent(VAR) || absent(MODEL_12B) || !barz_testing::gpu_present() {
        return;
    }
    let data = load(Path::new(&std::env::var(VAR).unwrap()));
    let model_dir = PathBuf::from(std::env::var(MODEL_12B).unwrap());
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(model_dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut audio_enc = Gemma4MlxAudio::load(&model_dir).unwrap();
    let mut lm = Gemma4Mlx::load(
        &model_dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();

    let render_options = RenderOptions::from_dir(&model_dir).unwrap();
    let (mut bad_allowed, mut bad_plain) = (0usize, 0usize);
    for ns in &data.no_speech {
        let p = processed_by_name(&data, &ns.clip);
        let samples = audio::read_wav_file(&data.dir.join("clips").join(&p.file)).unwrap();
        let rows = audio_enc.embed_samples(&samples).unwrap();
        let conv = Conversation {
            messages: vec![Message {
                content: Content::Parts(vec![Part::Audio, Part::Text(ns.prompt.clone())]),
                ..Message::text(Role::User, "")
            }],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let rendered = gemma4::render_with_options(&conv, render_options).unwrap();
        let prompt_ids = tokenizer.encode(&rendered);
        let inputs = gemma4::expand_audio(&prompt_ids, &[rows]).unwrap();
        let got = greedy_decode(&mut lm, &tokenizer, &inputs, 64);
        let accepted = is_accepted_no_speech(&ns.prompt_id, &got);
        if ns.prompt_id == "no_speech_allowed" && !accepted {
            bad_allowed += 1;
        }
        if ns.prompt_id == "plain_transcribe" && !accepted {
            bad_plain += 1;
        }
        eprintln!(
            "  no_speech 12b_8bit {:14} [{:17}] accepted={accepted}: {got:?}",
            ns.clip, ns.prompt_id
        );
    }
    eprintln!("  no_speech 12b_8bit unaccepted: no_speech_allowed={bad_allowed}/7, plain_transcribe={bad_plain}/7");
}
