//! Gemma 4 12B (`gemma4_unified`) audio input, float32 audio projection, and causal-audio
//! decoder on MLX (`models::gemma4::{audio, mlx::audio}`), measured against transformers
//! 5.27.1 in float32 (`nix/testdata/gemma4-12b-audio-reference.nix`).
//!
//! Gate tests run the 8-bit converted model (`BARZ_GEMMA4_12B_MLX_8BIT`, ~12-15 GiB peak);
//! the whole-model float32 check (`BARZ_GEMMA4_12B_HF`, ~48 GiB peak) is `#[ignore]` and run
//! by hand with `MLX_ENABLE_TF32=0`.
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::chat::{Content, Conversation, Message, Part, Role};
use barz_gen::models::gemma4::audio::{self, AudioEncoder, MAX_SAMPLES, SAMPLES_PER_TOKEN};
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

const VAR: &str = "BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA";
const MODEL_8BIT: &str = "BARZ_GEMMA4_12B_MLX_8BIT";
const MODEL_HF: &str = "BARZ_GEMMA4_12B_HF";

const HIDDEN: usize = 3840;
const STOP: [u32; 2] = [1, 106];

struct TestClip {
    name: String,
    path: PathBuf,
    num_samples: usize,
    num_tokens: usize,
}

struct ProcessedClip {
    clip: String,
    num_samples: usize,
    num_tokens: usize,
    text: String,
    ids: Vec<u32>,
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
    unverified_transcript: Option<String>,
    wer_against_unverified: Option<f64>,
}

struct Reference {
    name: String,
    clips: Vec<String>,
    images: Vec<ImageSpec>,
    ids: Vec<u32>,
    audio_spans: Vec<(usize, usize)>,
    image_spans: Vec<(usize, usize)>,
    prompt_len: usize,
    post_prompt_positions: usize,
    target_logprob: Vec<f64>,
    top: Vec<Vec<(u32, f32)>>,
}

struct Data {
    dir: PathBuf,
    clips: Vec<TestClip>,
    processed: Vec<ProcessedClip>,
    greedy: Vec<GreedyRef>,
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
    let top_k = usize_of(&index["top_k"]);
    let clips = index["clips"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| TestClip {
            name: string(&c["name"]),
            path: dir.join("clips").join(c["file"].as_str().unwrap()),
            num_samples: usize_of(&c["num_samples"]),
            num_tokens: usize_of(&c["num_tokens"]),
        })
        .collect();
    let processed = index["processed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| ProcessedClip {
            clip: string(&p["clip"]),
            num_samples: usize_of(&p["num_samples"]),
            num_tokens: usize_of(&p["num_tokens"]),
            text: string(&p["text"]),
            ids: u32s(&p["ids"]),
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
            unverified_transcript: g["unverified_transcript"].as_str().map(str::to_string),
            wer_against_unverified: g["wer_against_unverified_transcript"].as_f64(),
        })
        .collect();
    let references = index["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Reference {
            name: string(&r["name"]),
            clips: r["clips"].as_array().unwrap().iter().map(string).collect(),
            images: r["images"]
                .as_array()
                .unwrap()
                .iter()
                .map(|im| ImageSpec {
                    file: string(&im["file"]),
                    max_soft_tokens: usize_of(&im["max_soft_tokens"]),
                })
                .collect(),
            ids: u32s(&r["ids"]),
            audio_spans: r["audio_spans"]
                .as_array()
                .unwrap()
                .iter()
                .map(|sp| (usize_of(&sp[0]), usize_of(&sp[1])))
                .collect(),
            image_spans: r["image_spans"]
                .as_array()
                .unwrap()
                .iter()
                .map(|sp| (usize_of(&sp[0]), usize_of(&sp[1])))
                .collect(),
            prompt_len: usize_of(&r["prompt_len"]),
            post_prompt_positions: usize_of(&r["post_prompt_positions"]),
            target_logprob: f64s(&r["target_logprob"]),
            top: file(&r["top"])
                .chunks_exact(8 * top_k)
                .map(|position| {
                    position
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|r| {
                            let id = u32::from_le_bytes(r[..4].try_into().unwrap());
                            (id, f32::from_le_bytes(r[4..].try_into().unwrap()))
                        })
                        .collect()
                })
                .collect(),
        })
        .collect();
    let total_post_prompt_positions = usize_of(&index["total_post_prompt_positions"]);
    Data {
        dir: dir.to_path_buf(),
        clips,
        processed,
        greedy,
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

fn kl_full(p: &[f32], q: &[f32]) -> f64 {
    assert!(
        p.iter().all(|v| v.is_finite()) && q.iter().all(|v| v.is_finite()),
        "non-finite logits"
    );
    let lse = |v: &[f32]| -> f64 {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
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
    kl_max_at: usize,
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
        assert!(kl.is_finite(), "non-finite KL at pos {p}");
        if kl > self.kl_max {
            self.kl_max = kl;
            self.kl_max_at = p;
        }
        self.kl += kl;
        self.nll_barz -= logprob(r.ids[p + 1]);
        self.nll_ref -= r.target_logprob[p];
        self.positions += 1;
    }

    fn extend(&mut self, other: &Measures) {
        self.positions += other.positions;
        self.top1 += other.top1;
        self.kl += other.kl;
        if other.kl_max > self.kl_max {
            self.kl_max = other.kl_max;
            self.kl_max_at = other.kl_max_at;
        }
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

fn clip_by_name<'a>(data: &'a Data, name: &str) -> &'a TestClip {
    data.clips
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("unknown clip {name}"))
}

fn embed_clip(audio_enc: &mut dyn AudioEncoder, clip: &TestClip) -> Vec<Arc<[f32]>> {
    let samples = audio::read_wav_file(&clip.path).unwrap();
    assert_eq!(samples.len(), clip.num_samples, "{}", clip.name);
    let frames = audio::frame(&samples).unwrap();
    assert_eq!(frames.num_tokens, clip.num_tokens, "{}", clip.name);
    audio_enc.embed(&frames).unwrap()
}

fn build_reference_inputs(
    data: &Data,
    r: &Reference,
    audio_enc: &mut dyn AudioEncoder,
    vision: &mut dyn Vision,
) -> Vec<Input> {
    assert_eq!(r.audio_spans.len(), r.clips.len(), "{}: audio span count", r.name);
    assert_eq!(r.image_spans.len(), r.images.len(), "{}: image span count", r.name);

    let embedded_audios: Vec<Vec<Arc<[f32]>>> = r
        .clips
        .iter()
        .zip(&r.audio_spans)
        .map(|(clip_name, &(s, e))| {
            let rows = embed_clip(audio_enc, clip_by_name(data, clip_name));
            assert_eq!(rows.len(), e - s, "{}: audio {clip_name} row count", r.name);
            rows
        })
        .collect();

    let embedded_images: Vec<Vec<Arc<[f32]>>> = r
        .images
        .iter()
        .zip(&r.image_spans)
        .map(|(spec, &(s, e))| {
            let (width, height, rgb) = decode_rgb(&data.dir.join(&spec.file));
            let patches = image::preprocess(
                Rgb8 {
                    width,
                    height,
                    pixels: &rgb,
                },
                spec.max_soft_tokens,
            )
            .unwrap();
            let rows = vision.embed(&patches).unwrap();
            assert_eq!(rows.len(), e - s, "{}: image {} row count", r.name, spec.file);
            rows
        })
        .collect();

    let mut out = Vec::with_capacity(r.ids.len());
    let mut pos = 0usize;
    let mut img_idx = 0usize;
    let mut aud_idx = 0usize;
    while pos < r.ids.len() {
        if let Some(&(s, e)) = r.image_spans.get(img_idx)
            && pos == s
        {
            for row in &embedded_images[img_idx] {
                out.push(Input::Embedding(row.clone(), None));
            }
            pos = e;
            img_idx += 1;
        } else if let Some(&(s, e)) = r.audio_spans.get(aud_idx)
            && pos == s
        {
            for row in &embedded_audios[aud_idx] {
                out.push(Input::CausalEmbedding(row.clone()));
            }
            pos = e;
            aud_idx += 1;
        } else {
            assert_ne!(r.ids[pos], IMAGE, "{}: unexpected IMAGE at {pos}", r.name);
            assert_ne!(r.ids[pos], AUDIO, "{}: unexpected AUDIO at {pos}", r.name);
            out.push(Input::Token(r.ids[pos]));
            pos += 1;
        }
    }
    assert_eq!(img_idx, embedded_images.len());
    assert_eq!(aud_idx, embedded_audios.len());
    assert_eq!(out.len(), r.ids.len());
    out
}

fn check_audio_embedder_and_prompts(
    audio_enc: &mut dyn AudioEncoder,
    tokenizer: &Tokenizer,
    render_options: RenderOptions,
    data: &Data,
) {
    // 480,001 samples must be refused; 480,000 (max_480000) is checked in the loop below.
    assert!(audio::frame(&vec![0.0f32; MAX_SAMPLES + 1]).is_err());

    let mut worst_rel_err = 0.0f64;
    let mut worst_cos = 1.0f64;
    let mut zero_rows_checked = 0usize;
    let mut nonzero_rows_checked = 0usize;

    for p in &data.processed {
        let clip = clip_by_name(data, &p.clip);
        assert_eq!(clip.num_samples, p.num_samples);
        assert_eq!(clip.num_tokens, p.num_tokens);

        // Verify prompt rendering + tokenization matches transformers' prompt ids exactly.
        let conv = Conversation {
            messages: vec![Message {
                content: Content::Parts(vec![
                    Part::Audio,
                    Part::Text("Describe what you hear in this audio clip.".into()),
                ]),
                ..Message::text(Role::User, "")
            }],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let rendered = gemma4::render_with_options(&conv, render_options).unwrap();
        assert_eq!(rendered, p.text, "{}: rendered prompt mismatch", p.clip);
        let base_ids = tokenizer.encode(&rendered);
        let t0 = std::time::Instant::now();
        let embedded = embed_clip(audio_enc, clip);
        let embed_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(embedded.len(), p.num_tokens);
        let expanded = gemma4::expand_audio(&base_ids, std::slice::from_ref(&embedded)).unwrap();
        assert_eq!(expanded.len(), p.ids.len(), "{}: expanded length", p.clip);
        for (idx, (inp, &want_id)) in expanded.iter().zip(&p.ids).enumerate() {
            match inp {
                Input::Token(t) => assert_eq!(*t, want_id, "{}: token mismatch at {idx}", p.clip),
                Input::CausalEmbedding(_) => assert_eq!(want_id, AUDIO, "{}: expected AUDIO at {idx}", p.clip),
                Input::Embedding(..) => panic!("{}: audio must not produce Input::Embedding", p.clip),
            }
        }

        // Compare float32 projection outputs against float32 transformers reference:
        // - exact zero on zero-RMS reference rows (`silence_zero` and silent gap of `max_480000`);
        // - relative max error (max_err / ref_row_rms) <= 1e-4 and cosine >= 0.999999 on non-zero rows.
        let ref_rows = p.embeddings.as_chunks::<HIDDEN>().0;
        assert_eq!(ref_rows.len(), embedded.len());
        let mut clip_worst_rel = 0.0f64;
        let mut clip_worst_cos = 1.0f64;
        for (row_idx, (got, want)) in embedded.iter().zip(ref_rows).enumerate() {
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{} row {row_idx}: non-finite output",
                p.clip
            );
            let ref_rms = rms(want);
            if ref_rms == 0.0 {
                assert!(
                    got.iter().all(|&v| v == 0.0),
                    "{} row {row_idx}: expected exact 0.0 on zero-RMS row, max_abs={}",
                    p.clip,
                    got.iter().map(|v| v.abs()).fold(0.0f32, f32::max)
                );
                zero_rows_checked += 1;
            } else {
                let max_abs = got
                    .iter()
                    .zip(want)
                    .map(|(&a, &b)| (a - b).abs() as f64)
                    .fold(0.0f64, f64::max);
                let rel = max_abs / ref_rms;
                let c = cosine(got, want);
                clip_worst_rel = clip_worst_rel.max(rel);
                clip_worst_cos = clip_worst_cos.min(c);
                nonzero_rows_checked += 1;
                assert!(
                    rel <= 1e-4,
                    "{} row {row_idx}: rel err {rel:.3e} > 1e-4 (max_abs={max_abs:.3e}, ref_rms={ref_rms:.4})",
                    p.clip
                );
                assert!(c >= 0.999999, "{} row {row_idx}: cosine {c:.8} < 0.999999", p.clip);
            }
        }
        worst_rel_err = worst_rel_err.max(clip_worst_rel);
        worst_cos = worst_cos.min(clip_worst_cos);
        eprintln!(
            "audio embedder {:>13}: {:>3} tokens ({embed_ms:.2} ms), worst rel err {clip_worst_rel:.3e}, worst cos {clip_worst_cos:.8}",
            p.clip,
            embedded.len()
        );
    }
    assert!(zero_rows_checked >= 25, "expected silence_zero rows checked");
    assert!(nonzero_rows_checked > 0);
    eprintln!(
        "audio embedder overall: {nonzero_rows_checked} nonzero rows (worst rel err {worst_rel_err:.3e}, worst cos {worst_cos:.8}), \
         {zero_rows_checked} exact-zero rows"
    );
}

fn run_decoder_suite(
    data: &Data,
    audio_enc: &mut dyn AudioEncoder,
    vision: &mut dyn Vision,
    lm: &mut Gemma4Mlx,
) -> (Measures, Vec<(String, Measures)>) {
    let mut post_all = Measures::default();
    let mut per_case = Vec::new();
    for r in &data.references {
        let inputs = build_reference_inputs(data, r, audio_enc, vision);
        lm.truncate(0).unwrap();
        lm.prefill_inputs(&inputs[..r.prompt_len - 1]).unwrap();
        let mut m = Measures::default();
        for (pos, input) in inputs.iter().enumerate().take(r.ids.len() - 1).skip(r.prompt_len - 1) {
            let logits = lm.decode_input(input).unwrap();
            m.add(r, pos, logits);
        }
        assert_eq!(m.positions, r.post_prompt_positions);
        eprintln!(
            "audio ref {:>17}: {:>3} post-prompt pos, top-1 {:.4}, mean KL {:.5}, max KL {:.5} (@{}), ppl_ratio {:.4}",
            r.name,
            m.positions,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.kl_max_at,
            m.ppl_ratio()
        );
        post_all.extend(&m);
        per_case.push((r.name.clone(), m));
    }
    assert_eq!(post_all.positions, data.total_post_prompt_positions);
    assert!(
        post_all.positions >= 200,
        "expected >= 200 scored post-prompt positions, got {}",
        post_all.positions
    );
    (post_all, per_case)
}

#[test]
fn gemma4_12b_audio_8bit_on_the_gpu_matches_reference_and_causal_prefix_invariants() {
    if absent(MODEL_8BIT) || absent(VAR) || !barz_testing::gpu_present() {
        return;
    }
    let model_dir = barz_testing::data_path(MODEL_8BIT);
    let data_dir = barz_testing::data_path(VAR);
    let data = load(&data_dir);
    assert!(mlx_audio::present(&model_dir).unwrap());

    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(model_dir.join("tokenizer.json")).unwrap()).unwrap();
    let render_options = RenderOptions::from_dir(&model_dir).unwrap();
    let mut audio_enc = Gemma4MlxAudio::load(&model_dir).unwrap();
    let mut vision = Gemma4MlxVision::load(&model_dir, Device::Gpu, Weights::Stored).unwrap();

    // 1. Float32 projection & prompt expansion on all 10 clips (incl. silence_zero, quiet_tone,
    //    1/639/640/641, max_480000, and 480,001 refusal).
    check_audio_embedder_and_prompts(&mut audio_enc, &tokenizer, render_options, &data);

    // 2. Teacher-forced decoder fidelity across all 6 cases (272 post-prompt positions).
    let mut lm = Gemma4Mlx::load(
        &model_dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();
    let (post_all, per_case) = run_decoder_suite(&data, &mut audio_enc, &mut vision, &mut lm);
    eprintln!(
        "8-bit audio post-prompt ({} pos): top-1 {:.4}, mean KL {:.5}, max KL {:.5}, ppl_ratio {:.4}",
        post_all.positions,
        post_all.top1(),
        post_all.mean_kl(),
        post_all.kl_max,
        post_all.ppl_ratio()
    );
    assert!(
        post_all.top1() >= 0.97,
        "post-prompt top-1 {:.4} < 0.97",
        post_all.top1()
    );
    assert!(
        post_all.mean_kl() <= 0.01,
        "post-prompt mean KL {:.5} > 0.01",
        post_all.mean_kl()
    );
    for (name, m) in &per_case {
        assert!(
            m.mean_kl() <= 0.02,
            "case {name}: post-prompt mean KL {:.5} > 0.02",
            m.mean_kl()
        );
    }
    assert!(
        (0.95..=1.05).contains(&post_all.ppl_ratio()),
        "post-prompt ppl_ratio {:.4} outside [0.95, 1.05]",
        post_all.ppl_ratio()
    );

    // 3. Causal invariance on `mixed_image_audio`:
    //    - Run the ENTIRE image + audio prefix in ONE prefill call (`[..aud_e]`) with the last
    //      audio row (`aud_e - 1`) untouched vs mutated, then truncate back to `probe_pos + 1`
    //      and decode a token. Because audio is strictly causal, `aud_e - 1` in the SAME
    //      prefill call cannot contaminate the KV cache at `0..=probe_pos` (whereas truncating
    //      inside the image span is refused because vision is bidirectional and atomic).
    //    - Meanwhile, decoding `<audio|>` at `aud_e` (after `aud_e - 1`) DOES change sharply,
    //      proving `aud_e - 1` affects positions after it.
    let mixed_ref = data.references.iter().find(|r| r.name == "mixed_image_audio").unwrap();
    let mixed_inputs = build_reference_inputs(&data, mixed_ref, &mut audio_enc, &mut vision);
    let (img_s, img_e) = mixed_ref.image_spans[0];
    let (aud_s, aud_e) = mixed_ref.audio_spans[0];
    let probe_pos = aud_s + 10;
    assert!(probe_pos + 1 < aud_e);

    let mut mixed_mut = mixed_inputs.clone();
    mixed_mut[aud_e - 1] = Input::CausalEmbedding(Arc::from(vec![5.0f32; HIDDEN]));

    // Pass A: original `[..aud_e]` in one call -> logits at `aud_e`, then truncate to `probe_pos + 1`.
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&mixed_inputs[..aud_e]).unwrap();
    // Image span remains atomic: truncating inside `[img_s, img_e)` must be refused.
    assert!(
        lm.truncate(img_s + 5).is_err(),
        "truncating inside bidirectional image span ({img_s}..{img_e}) must be refused"
    );
    let logits_after_aud_orig = lm.decode_input(&mixed_inputs[aud_e]).unwrap().to_vec();
    lm.truncate(probe_pos + 1).unwrap();
    let logits_probe_orig = lm.decode_input(&Input::Token(END_AUDIO)).unwrap().to_vec();

    // Pass B: mutated last audio row `[..aud_e]` in one call -> logits at `aud_e`, then truncate to `probe_pos + 1`.
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&mixed_mut[..aud_e]).unwrap();
    let logits_after_aud_mut = lm.decode_input(&mixed_mut[aud_e]).unwrap().to_vec();
    lm.truncate(probe_pos + 1).unwrap();
    let logits_probe_mut = lm.decode_input(&Input::Token(END_AUDIO)).unwrap().to_vec();

    let kl_backward = kl_full(&logits_probe_orig, &logits_probe_mut);
    let kl_forward = kl_full(&logits_after_aud_orig, &logits_after_aud_mut);
    eprintln!(
        "mixed_image_audio causal check: backward KL(at probe_pos+1 after mutating aud_e-1) = {kl_backward:.8}, \
         forward KL(at aud_e) = {kl_forward:.5}"
    );
    assert!(
        kl_backward <= 1e-5,
        "mutating last audio row leaked backward into earlier audio positions (KL={kl_backward:.8})"
    );
    assert!(
        kl_forward > 1e-3,
        "mutating last audio row had no forward effect at <audio|> (KL={kl_forward:.6})"
    );

    // Whole audio span in one prefill vs split right inside the audio span:
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&mixed_inputs[..mixed_ref.prompt_len - 1]).unwrap();
    let logits_whole = lm
        .decode_input(&mixed_inputs[mixed_ref.prompt_len - 1])
        .unwrap()
        .to_vec();

    lm.truncate(0).unwrap();
    lm.prefill_inputs(&mixed_inputs[..probe_pos + 1]).unwrap();
    lm.prefill_inputs(&mixed_inputs[probe_pos + 1..mixed_ref.prompt_len - 1])
        .unwrap();
    let logits_split = lm
        .decode_input(&mixed_inputs[mixed_ref.prompt_len - 1])
        .unwrap()
        .to_vec();
    let kl_split = kl_full(&logits_whole, &logits_split);
    eprintln!("mixed_image_audio split-inside-audio KL(whole || split) = {kl_split:.6}");
    assert!(
        kl_split <= 5e-3,
        "splitting inside causal audio diverged (KL={kl_split:.6}), suggesting non-causal mask!"
    );

    // 4. Two-turn prefix reuse, same-length different clip (no reuse), and late-differing
    //    same-length audio `A -> B` (reuses invariant causal prefix, matches fresh `B`).
    let andrew_clip = clip_by_name(&data, "andrew_keen");
    let andrew_samples = audio::read_wav_file(&andrew_clip.path).unwrap();
    let andrew_rows = audio_enc.embed(&audio::frame(&andrew_samples).unwrap()).unwrap();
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

    let p_q1 = build_audio_prompt(&andrew_rows, "Who is speaking?");
    let p_q2 = build_audio_prompt(&andrew_rows, "Where is the speaker based?");
    let boa_pos = p_q1.iter().position(|i| *i == Input::Token(BEGIN_AUDIO)).unwrap();
    let eoa_pos = p_q1.iter().position(|i| *i == Input::Token(END_AUDIO)).unwrap();
    let aud_start = boa_pos + 1;
    assert_eq!(eoa_pos - aud_start, andrew_rows.len());

    let mut session = Session::new(lm).unwrap();
    session.feed(&p_q1).unwrap();
    // Second question about the SAME clip reuses the entire audio prefix (past END_AUDIO).
    let logits_q2_reused = session.feed(&p_q2).unwrap().to_vec();
    let plan_same = *session.last_plan().unwrap();
    eprintln!("two-turn same clip: plan={plan_same:?}, eoa_pos={eoa_pos}");
    assert!(
        plan_same.keep > eoa_pos,
        "second question on same clip must reuse past END_AUDIO ({eoa_pos}): {plan_same:?}"
    );

    // Different clip of the EXACT SAME sample length (97,059 samples -> 152 tokens) must NOT
    // reuse any audio rows (`plan.keep == aud_start`).
    let jim_samples = audio::read_wav_file(&clip_by_name(&data, "jim_stolze").path).unwrap();
    let diff_same_len = &jim_samples[..andrew_samples.len()];
    let diff_rows = audio_enc.embed(&audio::frame(diff_same_len).unwrap()).unwrap();
    assert_eq!(diff_rows.len(), andrew_rows.len());
    let p_diff = build_audio_prompt(&diff_rows, "Where is the speaker based?");
    let logits_diff_reused = session.feed(&p_diff).unwrap().to_vec();
    let plan_diff = *session.last_plan().unwrap();
    eprintln!("different same-length clip: plan={plan_diff:?}, aud_start={aud_start}");
    assert_eq!(
        plan_diff.keep, aud_start,
        "different clip of same length must not reuse audio rows: {plan_diff:?}"
    );

    // Late-differing same-length audio A -> B (modifying only the final partial frame's samples):
    // must reuse all 151 earlier invariant causal audio frames, must NOT reuse frame 151, and
    // must match a fresh Session on B!
    let mut late_samples = andrew_samples.clone();
    let last_frame_start = (andrew_rows.len() - 1) * SAMPLES_PER_TOKEN;
    assert!(last_frame_start < late_samples.len());
    for s in &mut late_samples[last_frame_start..] {
        *s = (*s + 0.15).clamp(-1.0, 1.0);
    }
    let late_rows = audio_enc.embed(&audio::frame(&late_samples).unwrap()).unwrap();
    assert_eq!(late_rows.len(), andrew_rows.len());
    assert_eq!(
        late_rows[..andrew_rows.len() - 1],
        andrew_rows[..andrew_rows.len() - 1],
        "earlier frames must be bit-identical"
    );
    assert_ne!(
        late_rows[andrew_rows.len() - 1],
        andrew_rows[andrew_rows.len() - 1],
        "final partial frame must differ"
    );

    let p_a = build_audio_prompt(&andrew_rows, "Where is the speaker based?");
    let p_b = build_audio_prompt(&late_rows, "Where is the speaker based?");
    session.feed(&p_a).unwrap();
    let logits_b_reused = session.feed(&p_b).unwrap().to_vec();
    let plan_late = *session.last_plan().unwrap();
    let want_keep = aud_start + andrew_rows.len() - 1;
    eprintln!("A->B late partial-frame edit: plan={plan_late:?}, want_keep={want_keep}");
    assert_eq!(
        plan_late.keep, want_keep,
        "A->B late edit must reuse invariant earlier frames and not the changed partial frame"
    );

    // Compare reused logits against fresh Session on Q2, diff, and B.
    let mut lm = session.into_lm();
    lm.truncate(0).unwrap();
    let mut fresh = Session::new(lm).unwrap();
    let logits_q2_fresh = fresh.feed(&p_q2).unwrap().to_vec();
    let kl_q2 = kl_full(&logits_q2_fresh, &logits_q2_reused);
    eprintln!("two-turn Q2 KL(fresh || reused) = {kl_q2:.6}");
    assert!(kl_q2 <= 5e-3, "two-turn Q2 fresh vs reused KL too large: {kl_q2:.6}");
    let mut lm = fresh.into_lm();
    lm.truncate(0).unwrap();
    let mut fresh = Session::new(lm).unwrap();
    let logits_diff_fresh = fresh.feed(&p_diff).unwrap().to_vec();
    let kl_diff = kl_full(&logits_diff_fresh, &logits_diff_reused);
    eprintln!("same-length diff KL(fresh || reused) = {kl_diff:.6}");
    assert!(
        kl_diff <= 5e-3,
        "same-length diff fresh vs reused KL too large: {kl_diff:.6}"
    );
    let mut lm = fresh.into_lm();
    lm.truncate(0).unwrap();
    let mut fresh = Session::new(lm).unwrap();
    let logits_b_fresh = fresh.feed(&p_b).unwrap().to_vec();
    let kl_b = kl_full(&logits_b_fresh, &logits_b_reused);
    eprintln!("A->B late edit KL(fresh || reused) = {kl_b:.6}");
    assert!(kl_b <= 5e-3, "A->B reused vs fresh diverged: KL={kl_b:.6}");

    // 5. Greedy transcriptions on `andrew_keen` and `jim_stolze`, plus honest `chord_c_major` probe.
    let mut lm = fresh.into_lm();
    for g in &data.greedy {
        let clip = clip_by_name(&data, &g.clip);
        let rows = embed_clip(&mut audio_enc, clip);
        let mut prompt_inputs = Vec::with_capacity(g.prompt_ids.len());
        let mut row_idx = 0usize;
        for &tid in &g.prompt_ids {
            if tid == AUDIO {
                prompt_inputs.push(Input::CausalEmbedding(rows[row_idx].clone()));
                row_idx += 1;
            } else {
                prompt_inputs.push(Input::Token(tid));
            }
        }
        assert_eq!(row_idx, rows.len());

        lm.truncate(0).unwrap();
        let mut s = Session::new(lm).unwrap();
        let mut sampler = SamplerState::new(Sampler::Greedy);
        let (out_ids, _) = s.generate(&prompt_inputs, 96, &STOP, &mut sampler, |_| true).unwrap();
        lm = s.into_lm();
        let content_ids: Vec<u32> = out_ids.into_iter().filter(|t| !STOP.contains(t)).collect();
        let decoded = tokenizer.decode(&content_ids).unwrap().trim().to_string();
        let wer_vs_f32 = word_error_rate(&g.decoded, &decoded);
        let wer_vs_unverified = g.unverified_transcript.as_deref().map(|u| word_error_rate(u, &decoded));
        eprintln!(
            "8-bit greedy {:>13}: wer_vs_f32={wer_vs_f32:.4}, wer_vs_unverified={wer_vs_unverified:?} \
             (ref_unverified={:?})\n  f32: {:?}\n  q8 : {:?}",
            g.clip, g.wer_against_unverified, g.decoded, decoded
        );
        if g.unverified_transcript.is_some() {
            // Gate 8-bit on closeness to the float32 reference's own transcript rather than
            // absolute WER against an unverified transcript.
            assert!(
                wer_vs_f32 <= 0.15,
                "{}: 8-bit greedy transcript diverged from float32 reference (WER {wer_vs_f32:.4}): \
                 f32={:?}, q8={:?}",
                g.clip,
                g.decoded,
                decoded
            );
        }
    }
}

/// Whole-model float32 GPU check (~48 GiB peak), run by hand with `MLX_ENABLE_TF32=0` and
/// `BARZ_GEMMA4_12B_HF` set.
#[test]
#[ignore]
fn gemma4_12b_audio_float32_on_the_gpu_matches_reference() {
    if absent(MODEL_HF) || absent(VAR) || !barz_testing::gpu_present() {
        return;
    }
    let model_dir = barz_testing::data_path(MODEL_HF);
    let data_dir = barz_testing::data_path(VAR);
    let data = load(&data_dir);

    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(model_dir.join("tokenizer.json")).unwrap()).unwrap();
    let render_options = RenderOptions::from_dir(&model_dir).unwrap();
    let mut audio_enc = Gemma4MlxAudio::load(&model_dir).unwrap();
    let mut vision = Gemma4MlxVision::load(&model_dir, Device::Gpu, Weights::Float32).unwrap();

    check_audio_embedder_and_prompts(&mut audio_enc, &tokenizer, render_options, &data);

    let mut lm = Gemma4Mlx::load(
        &model_dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Float32,
            max_positions: 2048,
        },
    )
    .unwrap();
    let (post_all, _) = run_decoder_suite(&data, &mut audio_enc, &mut vision, &mut lm);
    eprintln!(
        "float32 audio post-prompt ({} pos): top-1 {:.4}, mean KL {:.6}, max KL {:.6}, ppl_ratio {:.4}",
        post_all.positions,
        post_all.top1(),
        post_all.mean_kl(),
        post_all.kl_max,
        post_all.ppl_ratio()
    );
    assert!(post_all.top1() >= 0.99, "float32 top-1 {:.4} < 0.99", post_all.top1());
    assert!(
        post_all.mean_kl() <= 1e-4,
        "float32 mean KL {:.6} > 1e-4",
        post_all.mean_kl()
    );

    // Greedy transcription and chord probe on our own float32 MLX path: expected identical
    // to transformers' float32 greedy output.
    let mut f32_chord_ids: Vec<u32> = Vec::new();
    let mut f32_chord_steps: Vec<Vec<(u32, f64)>> = Vec::new();
    for g in &data.greedy {
        let clip = clip_by_name(&data, &g.clip);
        let rows = embed_clip(&mut audio_enc, clip);
        let mut prompt_inputs = Vec::with_capacity(g.prompt_ids.len());
        let mut row_idx = 0usize;
        for &tid in &g.prompt_ids {
            if tid == AUDIO {
                prompt_inputs.push(Input::CausalEmbedding(rows[row_idx].clone()));
                row_idx += 1;
            } else {
                prompt_inputs.push(Input::Token(tid));
            }
        }
        assert_eq!(row_idx, rows.len());
        lm.truncate(0).unwrap();
        lm.prefill_inputs(&prompt_inputs[..prompt_inputs.len() - 1]).unwrap();
        let mut cur_input = prompt_inputs[prompt_inputs.len() - 1].clone();
        let mut out_ids = Vec::new();
        for _ in 0..96 {
            let logits = lm.decode_input(&cur_input).unwrap();
            let top3 = top_k_probs(logits, 3);
            let next_id = top3[0].0;
            if g.clip == "chord_c_major" {
                f32_chord_steps.push(top3);
            }
            out_ids.push(next_id);
            if STOP.contains(&next_id) {
                break;
            }
            cur_input = Input::Token(next_id);
        }
        let content_ids: Vec<u32> = out_ids.iter().copied().filter(|t| !STOP.contains(t)).collect();
        let decoded = tokenizer.decode(&content_ids).unwrap().trim().to_string();
        eprintln!(
            "float32 MLX greedy {:>13}: exact_match_hf={}\n  hf : {:?}\n  mlx: {:?}",
            g.clip,
            decoded == g.decoded,
            g.decoded,
            decoded
        );
        assert_eq!(
            decoded, g.decoded,
            "float32 MLX greedy output on {} differed from transformers float32",
            g.clip
        );
        if g.clip == "chord_c_major" {
            f32_chord_ids = out_ids;
        }
    }

    // If BARZ_GEMMA4_12B_MLX_8BIT is also present, compare 8-bit MLX step-by-step on
    // `chord_c_major` and report top-3 token probabilities at the first divergence.
    if let Ok(q8_dir) = std::env::var(MODEL_8BIT) {
        drop(lm);
        let q8_dir = PathBuf::from(q8_dir);
        let mut q8_lm = Gemma4Mlx::load(
            &q8_dir,
            Options {
                device: Device::Gpu,
                weights: Weights::Stored,
                max_positions: 2048,
            },
        )
        .unwrap();
        let g = data.greedy.iter().find(|g| g.clip == "chord_c_major").unwrap();
        let clip = clip_by_name(&data, "chord_c_major");
        let rows = embed_clip(&mut audio_enc, clip);
        let mut prompt_inputs = Vec::with_capacity(g.prompt_ids.len());
        let mut row_idx = 0usize;
        for &tid in &g.prompt_ids {
            if tid == AUDIO {
                prompt_inputs.push(Input::CausalEmbedding(rows[row_idx].clone()));
                row_idx += 1;
            } else {
                prompt_inputs.push(Input::Token(tid));
            }
        }
        q8_lm.prefill_inputs(&prompt_inputs[..prompt_inputs.len() - 1]).unwrap();
        let mut cur_input = prompt_inputs[prompt_inputs.len() - 1].clone();
        for (step, (&f32_tok, f32_top3)) in f32_chord_ids.iter().zip(&f32_chord_steps).enumerate() {
            let logits = q8_lm.decode_input(&cur_input).unwrap();
            let q8_top3 = top_k_probs(logits, 3);
            let q8_tok = q8_top3[0].0;
            if q8_tok != f32_tok {
                let fmt = |v: &[(u32, f64)]| -> String {
                    v.iter()
                        .map(|&(id, p)| {
                            let piece = tokenizer.decode(&[id]).unwrap_or_else(|_| format!("#{id}"));
                            format!("{piece:?} ({id}, p={p:.4})")
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let prefix = tokenizer.decode(&f32_chord_ids[..step]).unwrap_or_default();
                eprintln!(
                    "chord_c_major first divergence at gen step {step} after prefix {prefix:?}:\n  f32 top-3: {}\n  q8  top-3: {}",
                    fmt(f32_top3),
                    fmt(&q8_top3)
                );
                break;
            }
            cur_input = Input::Token(q8_tok);
        }
    }
}

fn top_k_probs(logits: &[f32], k: usize) -> Vec<(u32, f64)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (id, &val) in logits.iter().enumerate() {
        if best.len() < k || val > best.last().unwrap().1 {
            best.push((id as u32, val));
            best.sort_by(|a, b| b.1.total_cmp(&a.1));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best.into_iter()
        .map(|(id, val)| (id, (val as f64 - lse).exp()))
        .collect()
}
