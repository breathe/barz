//! Gemma 4 12B (`gemma4_unified`) image input, unified vision embedder, and bidirectional
//! vision decoder on MLX (`models::gemma4::mlx`), measured against transformers in float32
//! (`nix/testdata/gemma4-12b-vision-reference.nix`).
//!
//! Gate tests run the 8-bit converted model (`BARZ_GEMMA4_12B_MLX_8BIT`, ~12-15 GiB peak) so
//! the gate stays fast and bounded in memory; the whole-model float32 (~48 GiB) and stored
//! BF16 (~24 GiB) checks are `#[ignore]` and run by hand (`--ignored --nocapture`).
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

use barz_gen::causal_lm::{CausalLm, Error as LmError, Input};
use barz_gen::chat::{Content, Conversation, Message, Part, Role};
use barz_gen::models::gemma4::image::{self, MERGED_PATCH, MERGED_PATCH_FLOATS, Rgb8, Vision};
use barz_gen::models::gemma4::mlx::vision::{self, Gemma4MlxVision};
use barz_gen::models::gemma4::mlx::{Device, Gemma4Mlx, Options, Weights};
use barz_gen::models::gemma4::{self, IMAGE};
use barz_gen::session::Session;
use barz_gen::tokenizer::Tokenizer;
use barz_testing::absent;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const VAR: &str = "BARZ_GEMMA4_12B_VISION_REFERENCE_TESTDATA";
const MODEL_8BIT: &str = "BARZ_GEMMA4_12B_MLX_8BIT";
const MODEL_HF: &str = "BARZ_GEMMA4_12B_HF";

const HIDDEN: usize = 3840;
const BOI: u32 = 255_999;
const EOI: u32 = 258_882;

struct TestImage {
    name: String,
    path: PathBuf,
    width: usize,
    height: usize,
}

struct Processed {
    image: String,
    max_soft_tokens: usize,
    text: String,
    expanded: String,
    ids: Vec<u32>,
    height: usize,
    width: usize,
    merged_h: usize,
    merged_w: usize,
    num_soft_tokens: usize,
    pixels: Vec<u8>,
    positions: Vec<[i32; 2]>,
    vision: Vec<f32>,
    embeddings: Vec<f32>,
}

struct ImageSpec {
    image: String,
    max_soft_tokens: usize,
}

struct Reference {
    name: String,
    images: Vec<ImageSpec>,
    ids: Vec<u32>,
    mm_token_type_ids: Vec<u8>,
    image_spans: Vec<(usize, usize)>,
    prompt_len: usize,
    target_logprob: Vec<f64>,
    logsumexp: Vec<f64>,
    top: Vec<Vec<(u32, f32)>>,
}

struct Data {
    images: Vec<TestImage>,
    processed: Vec<Processed>,
    references: Vec<Reference>,
    boi_embedding: Vec<f32>,
    eoi_embedding: Vec<f32>,
    sliding_window: usize,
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
    let sliding_window = usize_of(&index["sliding_window"]);
    let images = index["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| TestImage {
            name: string(&i["name"]),
            path: dir.join("images").join(i["file"].as_str().unwrap()),
            width: usize_of(&i["width"]),
            height: usize_of(&i["height"]),
        })
        .collect();
    let processed = index["processed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| Processed {
            image: string(&p["image"]),
            max_soft_tokens: usize_of(&p["max_soft_tokens"]),
            text: string(&p["text"]),
            expanded: string(&p["expanded"]),
            ids: u32s(&p["ids"]),
            height: usize_of(&p["resized"][0]),
            width: usize_of(&p["resized"][1]),
            merged_h: usize_of(&p["merged_grid"][0]),
            merged_w: usize_of(&p["merged_grid"][1]),
            num_soft_tokens: usize_of(&p["num_soft_tokens"]),
            pixels: file(&p["pixels"]),
            positions: file(&p["positions"])
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| {
                    [
                        i32::from_le_bytes(b[..4].try_into().unwrap()),
                        i32::from_le_bytes(b[4..].try_into().unwrap()),
                    ]
                })
                .collect(),
            vision: f32s(&file(&p["vision"])),
            embeddings: f32s(&file(&p["embeddings"])),
        })
        .collect();
    let references = index["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Reference {
            name: string(&r["name"]),
            images: r["images"]
                .as_array()
                .unwrap()
                .iter()
                .map(|im| ImageSpec {
                    image: string(&im["image"]),
                    max_soft_tokens: usize_of(&im["max_soft_tokens"]),
                })
                .collect(),
            ids: u32s(&r["ids"]),
            mm_token_type_ids: r["mm_token_type_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u8)
                .collect(),
            image_spans: r["image_spans"]
                .as_array()
                .unwrap()
                .iter()
                .map(|sp| (usize_of(&sp[0]), usize_of(&sp[1])))
                .collect(),
            prompt_len: usize_of(&r["prompt_len"]),
            target_logprob: f64s(&r["target_logprob"]),
            logsumexp: f64s(&r["logsumexp"]),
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
    let special = &index["special_embeddings"];
    assert_eq!(u32s(&special["tokens"]), [BOI, EOI]);
    let special = f32s(&file(&special["file"]));
    assert_eq!(special.len(), 2 * HIDDEN);
    let (boi, eoi) = special.split_at(HIDDEN);
    Data {
        images,
        processed,
        references,
        boi_embedding: boi.to_vec(),
        eoi_embedding: eoi.to_vec(),
        sliding_window,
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

/// Builds the exact `Vec<Input>` for a reference sequence by replacing every contiguous run of
/// `IMAGE` tokens with the embeddings computed by `vision` for the corresponding `ImageSpec`.
fn build_reference_inputs(data: &Data, r: &Reference, vision: &mut dyn Vision) -> Vec<Input> {
    assert_eq!(r.image_spans.len(), r.images.len(), "{}: span count", r.name);
    let mut embedded_images: Vec<Vec<Arc<[f32]>>> = Vec::with_capacity(r.images.len());
    for (spec, &(s, e)) in r.images.iter().zip(&r.image_spans) {
        let img = data.images.iter().find(|i| i.name == spec.image).unwrap();
        let (width, height, rgb) = decode_rgb(&img.path);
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
        assert_eq!(
            rows.len(),
            e - s,
            "{}: image {} at {} produced {} rows, ref span is {}..{}",
            r.name,
            spec.image,
            spec.max_soft_tokens,
            rows.len(),
            s,
            e
        );
        embedded_images.push(rows);
    }
    let mut out = Vec::with_capacity(r.ids.len());
    let mut img_idx = 0usize;
    let mut pos = 0usize;
    while pos < r.ids.len() {
        if let Some(&(s, e)) = r.image_spans.get(img_idx)
            && pos == s
        {
            for row in &embedded_images[img_idx] {
                out.push(Input::Embedding(row.clone(), None));
            }
            pos = e;
            img_idx += 1;
        } else {
            assert_ne!(r.ids[pos], IMAGE, "{}: unexpected IMAGE token at {pos}", r.name);
            out.push(Input::Token(r.ids[pos]));
            pos += 1;
        }
    }
    assert_eq!(img_idx, embedded_images.len());
    assert_eq!(out.len(), r.ids.len());
    out
}

fn check_embedder(vision: &mut dyn Vision, data: &Data) -> (f64, f64, f32) {
    let mut worst_mean = 1.0f64;
    let mut worst_row = 1.0f64;
    let mut worst_abs = 0.0f32;
    for p in &data.processed {
        let img = data.images.iter().find(|i| i.name == p.image).unwrap();
        let (width, height, rgb) = decode_rgb(&img.path);
        let patches = image::preprocess(
            Rgb8 {
                width,
                height,
                pixels: &rgb,
            },
            p.max_soft_tokens,
        )
        .unwrap();
        let embedded = vision.embed(&patches).unwrap();
        assert_eq!(embedded.len(), p.num_soft_tokens);
        let ref_rows = p.embeddings.as_chunks::<HIDDEN>().0;
        assert_eq!(ref_rows.len(), embedded.len());
        let mut cos_sum = 0.0;
        let mut case_worst_cos = 1.0f64;
        let mut case_worst_abs = 0.0f32;
        for (a, b) in embedded.iter().zip(ref_rows) {
            let c = cosine(a, b);
            cos_sum += c;
            case_worst_cos = case_worst_cos.min(c);
            for (&x, &y) in a.iter().zip(b) {
                case_worst_abs = case_worst_abs.max((x - y).abs());
            }
        }
        let mean_cos = cos_sum / embedded.len() as f64;
        worst_mean = worst_mean.min(mean_cos);
        worst_row = worst_row.min(case_worst_cos);
        worst_abs = worst_abs.max(case_worst_abs);
        eprintln!(
            "embedder {:>6}@{:<3}: {:>3} tokens, mean cos {mean_cos:.7}, worst cos {case_worst_cos:.7}, max abs {case_worst_abs:.5}",
            p.image,
            p.max_soft_tokens,
            embedded.len()
        );
    }
    (worst_mean, worst_row, worst_abs)
}

struct SuiteResults {
    post_image_all: Measures,
    plain_text_straddle: Measures,
    per_case: Vec<(String, Measures)>,
    /// `(case_name, measures_vs_ref, max_kl_vs_whole)` for incremental decode from image end.
    incremental: Vec<(String, Measures, f64)>,
    /// `(case_name, measures_vs_ref, max_kl_vs_whole)` for post-rewind decode past image end.
    post_rewind: Vec<(String, Measures, f64)>,
}

fn run_vision_suite(data: &Data, vision: &mut dyn Vision, lm: &mut Gemma4Mlx) -> SuiteResults {
    let mut post_image_all = Measures::default();
    let mut plain_text_straddle = Measures::default();
    let mut per_case = Vec::new();
    let mut incremental = Vec::new();
    let mut post_rewind = Vec::new();

    for r in &data.references {
        let inputs = build_reference_inputs(data, r, vision);
        // 1. Whole-prompt prefill through prompt_len - 1, then decode all answer positions.
        lm.truncate(0).unwrap();
        lm.prefill_inputs(&inputs[..r.prompt_len - 1]).unwrap();
        let mut m = Measures::default();
        let mut whole_logits: Vec<Vec<f32>> = Vec::new();
        for (pos, input) in inputs.iter().enumerate().take(r.ids.len() - 1).skip(r.prompt_len - 1) {
            let logits = lm.decode_input(input).unwrap();
            m.add(r, pos, logits);
            if r.name == "two_images_70" || r.name == "straddle_1024" {
                whole_logits.push(logits.to_vec());
            }
        }
        eprintln!(
            "whole {:>14}: {:>3} post-img pos, top-1 {:.4}, mean KL {:.5}, max KL {:.5}@{}, ppl {:.4}",
            r.name,
            m.positions,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.kl_max_at,
            m.ppl_ratio()
        );
        post_image_all.extend(&m);
        per_case.push((r.name.clone(), m));

        // Plain-text slice in straddle_1024: middle prose positions strictly between Image 1
        // and Image 2 (far after Image 1, before Image 2 begins), scored separately from
        // post-image answers.
        if r.name == "straddle_1024" {
            let mid_start = r.image_spans[0].1 + 600;
            let mid_end = (mid_start + 64).min(r.image_spans[1].0 - 2);
            lm.truncate(0).unwrap();
            lm.prefill_inputs(&inputs[..mid_start]).unwrap();
            for (pos, input) in inputs.iter().enumerate().take(mid_end).skip(mid_start) {
                let logits = lm.decode_input(input).unwrap();
                plain_text_straddle.add(r, pos, logits);
            }
            eprintln!(
                "plain {:>14}: {:>3} mid-prose pos ({mid_start}..{mid_end}), top-1 {:.4}, mean KL {:.5}, ppl {:.4}",
                r.name,
                plain_text_straddle.positions,
                plain_text_straddle.top1(),
                plain_text_straddle.mean_kl(),
                plain_text_straddle.ppl_ratio()
            );
        }

        // 2. Incremental token-by-token after the last image + post-rewind past the last image
        //    (covers both two_images_70 and straddle_1024, where straddle crosses 1,024!).
        if r.name == "two_images_70" || r.name == "straddle_1024" {
            let last_img_end = r.image_spans.last().unwrap().1;
            assert!(last_img_end < r.prompt_len);

            // Incremental: prefill up to exact end of last image span, then decode EVERY token
            // one at a time through <image|>, the question, and the answer.
            lm.truncate(0).unwrap();
            lm.prefill_inputs(&inputs[..last_img_end]).unwrap();
            let mut inc = Measures::default();
            let mut inc_max_vs_whole = 0.0f64;
            for (pos, input) in inputs.iter().enumerate().take(r.ids.len() - 1).skip(last_img_end) {
                let logits = lm.decode_input(input).unwrap();
                if pos >= r.prompt_len - 1 {
                    inc.add(r, pos, logits);
                    let w = &whole_logits[pos - (r.prompt_len - 1)];
                    inc_max_vs_whole = inc_max_vs_whole.max(kl_full(w, logits));
                }
            }
            eprintln!(
                "incr  {:>14}: {:>3} post-img pos (from {last_img_end}), top-1 {:.4}, mean KL {:.5}, max KL {:.5}@{}, max KL vs whole {:.6}",
                r.name,
                inc.positions,
                inc.top1(),
                inc.mean_kl(),
                inc.kl_max,
                inc.kl_max_at,
                inc_max_vs_whole
            );
            incremental.push((r.name.clone(), inc, inc_max_vs_whole));

            // Post-rewind: cache currently holds 0..ids.len()-1; rewind to a point strictly past
            // the last image (last_img_end + 3, after <image|> and first question tokens), then
            // replay to the end and check against BOTH reference and whole-prompt logits.
            let rewind_at = (last_img_end + 3).min(r.prompt_len - 1);
            lm.truncate(rewind_at).unwrap();
            let mut rew = Measures::default();
            let mut max_vs_whole = 0.0f64;
            for pos in rewind_at..r.ids.len() - 1 {
                let logits = lm.decode_input(&inputs[pos]).unwrap();
                if pos >= r.prompt_len - 1 {
                    rew.add(r, pos, logits);
                    let w = &whole_logits[pos - (r.prompt_len - 1)];
                    max_vs_whole = max_vs_whole.max(kl_full(w, logits));
                }
            }
            eprintln!(
                "rewnd {:>14}: {:>3} post-img pos (rewind@{rewind_at}), top-1 {:.4}, mean KL {:.5}, max KL vs whole {:.6}",
                r.name,
                rew.positions,
                rew.top1(),
                rew.mean_kl(),
                max_vs_whole
            );
            post_rewind.push((r.name.clone(), rew, max_vs_whole));
        }
    }

    eprintln!(
        "ALL post-image: {} pos, top-1 {:.4}, mean KL {:.5}, max KL {:.5}, ppl {:.4}",
        post_image_all.positions,
        post_image_all.top1(),
        post_image_all.mean_kl(),
        post_image_all.kl_max,
        post_image_all.ppl_ratio()
    );
    SuiteResults {
        post_image_all,
        plain_text_straddle,
        per_case,
        incremental,
        post_rewind,
    }
}

#[test]
fn reference_is_well_formed() {
    if absent(VAR) {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    assert_eq!(data.sliding_window, 1024);
    assert!(data.images.len() >= 6);
    assert!(
        data.boi_embedding
            .iter()
            .chain(&data.eoi_embedding)
            .all(|x| x.is_finite())
    );
    assert_eq!(data.processed.len(), data.images.len() * 3);
    for p in &data.processed {
        assert_eq!(p.height % MERGED_PATCH, 0);
        assert_eq!(p.width % MERGED_PATCH, 0);
        assert_eq!(p.merged_h, p.height / MERGED_PATCH);
        assert_eq!(p.merged_w, p.width / MERGED_PATCH);
        assert_eq!(p.num_soft_tokens, p.merged_h * p.merged_w);
        assert_eq!(p.positions.len(), p.num_soft_tokens);
        assert_eq!(p.vision.len(), p.num_soft_tokens * HIDDEN);
        assert_eq!(p.embeddings.len(), p.num_soft_tokens * HIDDEN);
        assert!(p.vision.iter().chain(&p.embeddings).all(|x| x.is_finite()));
        assert!(p.text.contains("<|image|>") && p.text.starts_with("<bos>"));
        assert_eq!(p.expanded.matches("<|image|>").count(), p.num_soft_tokens);
        assert_eq!(
            p.ids.iter().filter(|&&t| t == IMAGE).count(),
            p.num_soft_tokens,
            "{}@{}: image tokens in processed ids",
            p.image,
            p.max_soft_tokens
        );
    }

    // Verify all 6 reference cases and that mm_token_type_ids matches exact image spans.
    let names: Vec<&str> = data.references.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "coffee_140",
            "coffee_280",
            "text_280",
            "tall_280",
            "two_images_70",
            "straddle_1024"
        ]
    );
    for r in &data.references {
        assert_eq!(r.mm_token_type_ids.len(), r.ids.len());
        assert_eq!(r.top.len(), r.ids.len() - 1);
        assert_eq!(r.target_logprob.len(), r.ids.len() - 1);
        assert_eq!(r.logsumexp.len(), r.ids.len() - 1);
        // Verify block membership directly against transformers' mm_token_type_ids.
        let mut derived_spans = Vec::new();
        let mut i = 0;
        while i < r.ids.len() {
            let want_mm = u8::from(r.ids[i] == IMAGE);
            assert_eq!(r.mm_token_type_ids[i], want_mm, "{}: mm_token_type_ids[{i}]", r.name);
            if want_mm == 1 {
                let s = i;
                while i < r.ids.len() && r.mm_token_type_ids[i] == 1 {
                    i += 1;
                }
                derived_spans.push((s, i));
            } else {
                i += 1;
            }
        }
        assert_eq!(derived_spans, r.image_spans, "{}: spans vs mm_token_type_ids", r.name);
        if r.name == "straddle_1024" {
            assert_eq!(r.image_spans.len(), 2);
            let (s0, e0) = r.image_spans[0];
            let (s1, e1) = r.image_spans[1];
            assert!(s0 < 32 && e0 < 200, "image 1 span: {s0}..{e0}");
            assert!(s1 < 1024 && e1 > 1024, "image 2 must straddle 1024: {s1}..{e1}");
            assert!(
                r.ids.len() > e0 + 1024 - 40,
                "tail must cross image 1 sliding boundary: len={} e0={e0}",
                r.ids.len()
            );
        }
    }
}

#[test]
fn preprocessing_and_48px_patches_match_transformers() {
    if absent(VAR) {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    let scale = 1.0f32 / 255.0;
    for p in &data.processed {
        let img = data.images.iter().find(|i| i.name == p.image).unwrap();
        let (width, height, rgb) = decode_rgb(&img.path);
        assert_eq!((width, height), (img.width, img.height));
        let rgb = Rgb8 {
            width,
            height,
            pixels: &rgb,
        };
        assert_eq!(
            image::target_size(height, width, p.max_soft_tokens).unwrap(),
            (p.height, p.width)
        );
        let resized = image::resize(rgb, p.height, p.width);
        assert_eq!(resized, p.pixels, "{}@{}: resized pixels", p.image, p.max_soft_tokens);

        let patches = image::preprocess(rgb, p.max_soft_tokens).unwrap();
        assert_eq!(patches.soft_tokens, p.num_soft_tokens);
        let (merged, pos) = patches.merged_48();
        assert_eq!(
            pos, p.positions,
            "{}@{}: merged 48x48 positions",
            p.image, p.max_soft_tokens
        );
        assert_eq!(merged.len(), p.num_soft_tokens * MERGED_PATCH_FLOATS);

        // Verify bit-exact row-major 48x48x3 [0, 1] pixel values.
        for by in 0..p.merged_h {
            for bx in 0..p.merged_w {
                let block = &merged[(by * p.merged_w + bx) * MERGED_PATCH_FLOATS..][..MERGED_PATCH_FLOATS];
                for y in 0..MERGED_PATCH {
                    for x in 0..MERGED_PATCH {
                        let src = ((by * MERGED_PATCH + y) * p.width + bx * MERGED_PATCH + x) * 3;
                        for c in 0..3 {
                            let want = p.pixels[src + c] as f32 * scale;
                            let got = block[(y * MERGED_PATCH + x) * 3 + c];
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "{}@{}: pixel ({bx},{by}) ({x},{y}) c={c}",
                                p.image,
                                p.max_soft_tokens
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Gate GPU test on 8-bit Gemma 4 12B (~12-15 GiB peak): checks unified vision embedder parity
/// across all 18 cases, whole-prompt teacher-forced distributions across all 6 reference cases
/// (with post-image vs plain-text reported separately), plus incremental token-by-token and
/// post-rewind parity on `two_images_70` and `straddle_1024`.
#[test]
fn eight_bit_vision_matches_reference_whole_incremental_and_post_rewind_on_the_gpu() {
    if absent(VAR) || absent(MODEL_8BIT) || !barz_testing::gpu_present() {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    let dir = barz_testing::data_path(MODEL_8BIT);
    assert!(vision::present(&dir).unwrap(), "12B 8-bit must report vision present");

    let mut vis = Gemma4MlxVision::load(&dir, Device::Gpu, Weights::Stored).unwrap();
    let (worst_mean, worst_row, worst_abs) = check_embedder(&mut vis, &data);
    eprintln!(
        "8-bit (BF16 embedder) worst mean cos {worst_mean:.7}, worst row cos {worst_row:.7}, worst abs {worst_abs:.5}"
    );
    assert!(worst_mean >= 0.9999, "embedder worst mean cos {worst_mean:.7}");
    assert!(worst_row >= 0.999, "embedder worst row cos {worst_row:.7}");

    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();
    let res = run_vision_suite(&data, &mut vis, &mut lm);

    // Measured on Apple M5 Max (8-bit groups of 64, unquantized BF16 embedder):
    // - embedder (18 cases): worst mean cos 0.9999843, worst row cos 0.9998811, max abs 0.421.
    // - post-image (198 pos across 6 cases): top-1 0.9798, mean KL 0.00208, max KL 0.03108, ppl 0.9888.
    // - mid-prose plain-text (64 pos in straddle_1024): top-1 0.9062, mean KL 0.03835, ppl 1.0594.
    // - incremental / post-rewind on two_images_70 & straddle_1024: mean KL <= 0.00185, max KL vs whole <= 0.00413.
    assert_eq!(res.per_case.len(), 6, "expected 6 reference cases");
    assert_eq!(res.post_image_all.positions, 198, "expected 198 post-image positions");
    assert_eq!(
        res.plain_text_straddle.positions, 64,
        "expected 64 mid-prose plain-text positions in straddle_1024"
    );
    assert!(
        res.post_image_all.top1() >= 0.94,
        "8-bit post-image top-1 {:.4}",
        res.post_image_all.top1()
    );
    assert!(
        res.post_image_all.mean_kl() <= 0.02,
        "8-bit post-image mean KL {:.5}",
        res.post_image_all.mean_kl()
    );
    assert!(
        (res.post_image_all.ppl_ratio() - 1.0).abs() <= 0.05,
        "8-bit post-image ppl ratio {:.4}",
        res.post_image_all.ppl_ratio()
    );
    assert!(
        res.plain_text_straddle.top1() >= 0.85,
        "8-bit plain-text top-1 {:.4}",
        res.plain_text_straddle.top1()
    );
    assert!(
        res.plain_text_straddle.mean_kl() <= 0.08,
        "8-bit plain-text mean KL {:.5}",
        res.plain_text_straddle.mean_kl()
    );
    assert!(
        (res.plain_text_straddle.ppl_ratio() - 1.0).abs() <= 0.12,
        "8-bit plain-text ppl ratio {:.4}",
        res.plain_text_straddle.ppl_ratio()
    );
    for (name, m) in &res.per_case {
        assert!(m.mean_kl() <= 0.03, "8-bit {name}: mean KL {:.5}", m.mean_kl());
    }
    for (name, m, max_vs_whole) in &res.incremental {
        assert!(
            m.mean_kl() <= 0.03,
            "8-bit incremental {name}: mean KL {:.5}",
            m.mean_kl()
        );
        assert!(
            *max_vs_whole <= 0.03,
            "8-bit incremental vs whole {name}: max KL {max_vs_whole:.5}"
        );
    }
    for (name, m, max_vs_whole) in &res.post_rewind {
        assert!(
            m.mean_kl() <= 0.03,
            "8-bit post-rewind {name}: mean KL {:.5}",
            m.mean_kl()
        );
        assert!(
            *max_vs_whole <= 0.03,
            "8-bit post-rewind vs whole {name}: max KL {max_vs_whole:.5}"
        );
    }
}

/// Gate GPU test on 8-bit Gemma 4 12B: verifies model-layer refusals of mid-image `truncate`,
/// split-image `prefill_inputs`, `decode_input(Embedding)`, and `save`/`restore` span retention
/// (asserting refused cuts leave the cache intact and usable), PLUS every `Session` boundary
/// case against fresh runs: prompt ending at `END_IMAGE`, complete-image reuse on text edits,
/// first-patch change, last-patch change, shared top strip, unequal image lengths (both
/// directions), adjacent images, and image swap inside `Session::aside` (`save`/`restore`).
#[test]
fn bidirectional_vision_cut_refusals_and_session_boundaries_on_the_gpu() {
    if absent(VAR) || absent(MODEL_8BIT) || !barz_testing::gpu_present() {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    let dir = barz_testing::data_path(MODEL_8BIT);
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let mut vis = Gemma4MlxVision::load(&dir, Device::Gpu, Weights::Stored).unwrap();

    let encode_img = |vis: &mut Gemma4MlxVision, name: &str, budget: usize| -> Vec<Arc<[f32]>> {
        let img = data.images.iter().find(|i| i.name == name).unwrap();
        let (width, height, rgb) = decode_rgb(&img.path);
        let patches = image::preprocess(
            Rgb8 {
                width,
                height,
                pixels: &rgb,
            },
            budget,
        )
        .unwrap();
        vis.embed(&patches).unwrap()
    };

    let coffee_70 = encode_img(&mut vis, "coffee", 70);
    let tall_70 = encode_img(&mut vis, "tall", 70);
    let text_70 = encode_img(&mut vis, "text", 70);
    let coffee_140 = encode_img(&mut vis, "coffee", 140);
    assert_eq!(coffee_70.len(), tall_70.len());
    assert!(coffee_140.len() > coffee_70.len());

    let render_one = |rows: &[Arc<[f32]>], q: &str| -> Vec<Input> {
        let mut msg = Message::text(Role::User, "");
        msg.content = Content::Parts(vec![Part::Image, Part::Text(q.into())]);
        let rendered = gemma4::render(&Conversation {
            messages: vec![msg],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        gemma4::expand_images(&tokenizer.encode(&rendered), &[rows.to_vec()]).unwrap()
    };

    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();

    // == Part 1: Direct CausalLm refusal tests (cache stays intact & usable after refusal) ==
    let p_coffee = render_one(&coffee_70, "What is this?");
    let s = p_coffee.iter().position(|i| i.token().is_none()).unwrap();
    let e = p_coffee.iter().rposition(|i| i.token().is_none()).unwrap() + 1;
    assert_eq!(p_coffee[s - 1], Input::Token(BOI));
    assert_eq!(p_coffee[e], Input::Token(EOI));

    // Reference clean logits for p_coffee without any refused call in between.
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&p_coffee[..p_coffee.len() - 1]).unwrap();
    let clean_logits = lm.decode_input(p_coffee.last().unwrap()).unwrap().to_vec();

    // 1a. Refused mid-image truncate leaves cache position and subsequent decode intact.
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&p_coffee[..p_coffee.len() - 1]).unwrap();
    let pos_before = lm.position();
    let mid = s + (e - s) / 2;
    let err = lm.truncate(mid).unwrap_err();
    assert!(matches!(err, LmError::Invalid(_)), "expected Invalid, got {err:?}");
    assert_eq!(lm.position(), pos_before, "refused truncate must not mutate position");
    let after_refused_logits = lm.decode_input(p_coffee.last().unwrap()).unwrap().to_vec();
    assert_eq!(
        kl_full(&clean_logits, &after_refused_logits),
        0.0,
        "cache must remain intact and bit-identical after refused mid-image truncate"
    );

    // 1b. Save/restore preserves image_spans: restored cache still refuses mid-image truncate.
    let saved = lm.save().unwrap().expect("MLX supports save");
    lm.truncate(0).unwrap();
    lm.restore(&saved).unwrap();
    assert_eq!(lm.position(), p_coffee.len());
    assert!(
        matches!(lm.truncate(mid), Err(LmError::Invalid(_))),
        "restored cache must still refuse mid-image truncate"
    );
    assert_eq!(lm.position(), p_coffee.len());

    // 1c. Split-image prefill (second chunk starting with Embedding while cache ends on Embedding)
    //     is refused before mutating cache.
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&p_coffee[..mid]).unwrap();
    assert_eq!(lm.position(), mid);
    let err = lm.prefill_inputs(&p_coffee[mid..e + 1]).unwrap_err();
    assert!(
        matches!(err, LmError::Invalid(_)),
        "expected Invalid on split chunk, got {err:?}"
    );
    assert_eq!(lm.position(), mid, "refused split prefill must not advance position");

    // 1d. decode_input ending on an Embedding is refused before mutating cache.
    let err = lm.decode_input(&p_coffee[mid]).unwrap_err();
    assert!(
        matches!(err, LmError::Invalid(_)),
        "expected Invalid on decode(Embedding), got {err:?}"
    );
    assert_eq!(lm.position(), mid);
    // And truncating cleanly to 0 leaves the model usable.
    lm.truncate(0).unwrap();
    assert_eq!(lm.position(), 0);

    // == Part 2: Session boundary tests compared against fresh runs ==
    let mut session = Session::new(lm).unwrap();

    // Helper: compute fresh logits using a temporary clean rewind to 0 (via `aside` or fresh run).
    // We compute all fresh baselines first into a map so Session reuse tests run continuously.
    let prompt_end_eoi = p_coffee[..=e].to_vec(); // ends at <image|> (EOI)!
    let prompt_q1 = p_coffee.clone();
    let prompt_q2 = render_one(&coffee_70, "Name the color of the cup.");

    let mut first_patch_changed = coffee_70.clone();
    first_patch_changed[0] = tall_70[0].clone();
    let prompt_first_changed = render_one(&first_patch_changed, "What is this?");

    let mut last_patch_changed = coffee_70.clone();
    *last_patch_changed.last_mut().unwrap() = tall_70.last().unwrap().clone();
    let prompt_last_changed = render_one(&last_patch_changed, "What is this?");

    let mut shared_strip = coffee_70.clone();
    let half = shared_strip.len() / 2;
    shared_strip[half..].clone_from_slice(&tall_70[half..]);
    let prompt_shared_strip = render_one(&shared_strip, "What is this?");

    // Unequal lengths with common leading rows: long_sharing_short starts with all rows of coffee_70.
    let mut long_sharing_short = coffee_140.clone();
    long_sharing_short[..coffee_70.len()].clone_from_slice(&coffee_70);
    let prompt_short = render_one(&coffee_70, "Describe briefly.");
    let prompt_long = render_one(&long_sharing_short, "Describe briefly.");

    // Adjacent images: [coffee_70, text_70] vs [coffee_70, last-patch-changed text_70].
    let render_two = |a: &[Arc<[f32]>], b: &[Arc<[f32]>], q: &str| -> Vec<Input> {
        let mut msg = Message::text(Role::User, "");
        msg.content = Content::Parts(vec![Part::Image, Part::Image, Part::Text(q.into())]);
        let rendered = gemma4::render(&Conversation {
            messages: vec![msg],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        gemma4::expand_images(&tokenizer.encode(&rendered), &[a.to_vec(), b.to_vec()]).unwrap()
    };
    let mut text_70_last_changed = text_70.clone();
    *text_70_last_changed.last_mut().unwrap() = coffee_70.last().unwrap().clone();
    let prompt_two_a = render_two(&coffee_70, &text_70, "Compare both.");
    let prompt_two_b = render_two(&coffee_70, &text_70_last_changed, "Compare both.");
    let s2 = prompt_two_a[e + 1..].iter().position(|i| i.token().is_none()).unwrap() + (e + 1);

    // Precompute exact fresh logits for every boundary prompt (from empty cache).
    let mut fresh_baselines: Vec<(&str, Vec<f32>)> = Vec::new();
    {
        let mut lm = session.into_lm();
        for (label, prompt) in [
            ("end_eoi", &prompt_end_eoi),
            ("q2", &prompt_q2),
            ("first_changed", &prompt_first_changed),
            ("last_changed", &prompt_last_changed),
            ("shared_strip", &prompt_shared_strip),
            ("short", &prompt_short),
            ("long", &prompt_long),
            ("two_b", &prompt_two_b),
        ] {
            lm.truncate(0).unwrap();
            lm.prefill_inputs(&prompt[..prompt.len() - 1]).unwrap();
            let lg = lm.decode_input(prompt.last().unwrap()).unwrap().to_vec();
            fresh_baselines.push((label, lg));
        }
        session = Session::new(lm).unwrap();
    }
    let baseline = |label: &str| -> &[f32] { &fresh_baselines.iter().find(|(l, _)| *l == label).unwrap().1 };

    let assert_near_fresh = |label: &str, got: &[f32]| {
        let want = baseline(label);
        let kl = kl_full(want, got);
        eprintln!("boundary {label:>15}: KL(fresh || reused) = {kl:.6}");
        assert!(kl <= 1e-4, "boundary {label}: KL {kl:.6} too high vs fresh");
    };

    // 2a. Prompt ending at END_IMAGE (<image|>) works cleanly.
    let got = session.feed(&prompt_end_eoi).unwrap().to_vec();
    assert_near_fresh("end_eoi", &got);

    // 2b. Continuing past END_IMAGE into q1, then text-only edit to q2: zero image rerun!
    session.feed(&prompt_q1).unwrap();
    let got = session.feed(&prompt_q2).unwrap().to_vec();
    let plan_q2 = *session.last_plan().unwrap();
    assert!(
        plan_q2.keep > e,
        "text-only edit must reuse complete image (keep {} <= {})",
        plan_q2.keep,
        e
    );
    assert_near_fresh("q2", &got);

    // 2c. Rewinding back to prompt ending at END_IMAGE: keep == e, zero image rerun!
    let got = session.feed(&prompt_end_eoi).unwrap().to_vec();
    assert_eq!(session.last_plan().unwrap().keep, e);
    assert_near_fresh("end_eoi", &got);

    // 2d. First patch changed (`keep == s`): reuses [BOS, BOI], matches fresh.
    session.feed(&prompt_q1).unwrap();
    let got = session.feed(&prompt_first_changed).unwrap().to_vec();
    assert_eq!(session.last_plan().unwrap().keep, s);
    assert_near_fresh("first_changed", &got);

    // 2e. Last patch changed (`s < keep < e`): safe_prefix pulls back to `s`, matches fresh.
    session.feed(&prompt_q1).unwrap();
    let got = session.feed(&prompt_last_changed).unwrap().to_vec();
    assert_eq!(session.last_plan().unwrap().keep, s);
    assert_near_fresh("last_changed", &got);

    // 2f. Shared top strip (`s < keep < e`): safe_prefix pulls back to `s`, matches fresh.
    session.feed(&prompt_q1).unwrap();
    let got = session.feed(&prompt_shared_strip).unwrap().to_vec();
    assert_eq!(session.last_plan().unwrap().keep, s);
    assert_near_fresh("shared_strip", &got);

    // 2g. Unequal lengths with common leading rows: shorter -> longer AND longer -> shorter.
    session.feed(&prompt_short).unwrap();
    let got = session.feed(&prompt_long).unwrap().to_vec();
    assert_eq!(session.last_plan().unwrap().keep, s, "shorter->longer must rewind to s");
    assert_near_fresh("long", &got);

    let got = session.feed(&prompt_short).unwrap().to_vec();
    assert_eq!(session.last_plan().unwrap().keep, s, "longer->shorter must rewind to s");
    assert_near_fresh("short", &got);

    // 2h. Adjacent images: editing last patch of Image 2 reuses Image 1 completely (`keep == s2`).
    session.feed(&prompt_two_a).unwrap();
    let got = session.feed(&prompt_two_b).unwrap().to_vec();
    assert_eq!(session.last_plan().unwrap().keep, s2, "image 2 edit must keep image 1");
    assert_near_fresh("two_b", &got);

    // 2i. Swapping an image inside `Session::aside` (`save`/`restore`) matches fresh inside
    //     `aside` AND preserves outer image reuse after `aside` returns.
    session.feed(&prompt_q1).unwrap();
    let aside_got = session
        .aside(|sub| Ok(sub.feed(&prompt_shared_strip)?.to_vec()))
        .unwrap();
    assert_near_fresh("shared_strip", &aside_got);
    let after_aside = session.feed(&prompt_q2).unwrap().to_vec();
    assert!(
        session.last_plan().unwrap().keep > e,
        "after aside restore, outer image must still be reused"
    );
    assert_near_fresh("q2", &after_aside);
}

/// Whole-model float32 verification (~48 GiB): run by hand with `--ignored --nocapture`.
/// Proves barz's 12B unified vision embedder and bidirectional vision decoder coincide with
/// transformers in float32 across all 6 cases (whole-prompt, incremental, and post-rewind).
#[test]
#[ignore = "whole-model float32 (~48 GiB); run by hand with --ignored"]
fn float32_vision_matches_reference_whole_incremental_and_post_rewind_on_the_gpu() {
    if absent(VAR) || absent(MODEL_HF) || !barz_testing::gpu_present() {
        return;
    }
    // SAFETY: nextest gives each test its own process before MLX starts.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    let data = load(&barz_testing::data_path(VAR));
    let dir = barz_testing::data_path(MODEL_HF);
    let mut vis = Gemma4MlxVision::load(&dir, Device::Gpu, Weights::Float32).unwrap();
    let (worst_mean, worst_row, worst_abs) = check_embedder(&mut vis, &data);
    eprintln!(
        "float32 embedder: worst mean cos {worst_mean:.7}, worst row cos {worst_row:.7}, worst abs {worst_abs:.6}"
    );
    assert!(
        worst_mean >= 0.999999,
        "float32 embedder worst mean cos {worst_mean:.7}"
    );
    assert!(worst_row >= 0.999999, "float32 embedder worst row cos {worst_row:.7}");

    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Float32,
            max_positions: 2048,
        },
    )
    .unwrap();
    let res = run_vision_suite(&data, &mut vis, &mut lm);

    // Pre-stated float32 target: top-1 1.000, mean KL 0.0000 (to 4 decimal places).
    assert_eq!(
        res.post_image_all.top1, res.post_image_all.positions,
        "float32 post-image top-1"
    );
    assert!(
        res.post_image_all.mean_kl() < 5e-5,
        "float32 post-image mean KL {:.6}",
        res.post_image_all.mean_kl()
    );
    assert_eq!(
        res.plain_text_straddle.top1, res.plain_text_straddle.positions,
        "float32 plain-text top-1"
    );
    assert!(
        res.plain_text_straddle.mean_kl() < 5e-5,
        "float32 plain-text mean KL {:.6}",
        res.plain_text_straddle.mean_kl()
    );
    for (name, m, max_vs_whole) in &res.incremental {
        assert_eq!(m.top1, m.positions, "float32 incremental {name} top-1");
        assert!(
            m.mean_kl() < 5e-5,
            "float32 incremental {name} mean KL {:.6}",
            m.mean_kl()
        );
        assert!(
            *max_vs_whole < 5e-5,
            "float32 incremental vs whole {name} max KL {max_vs_whole:.6}"
        );
    }
    for (name, m, max_vs_whole) in &res.post_rewind {
        assert_eq!(m.top1, m.positions, "float32 post-rewind {name} top-1");
        assert!(
            m.mean_kl() < 5e-5,
            "float32 post-rewind {name} mean KL {:.6}",
            m.mean_kl()
        );
        assert!(
            *max_vs_whole < 5e-5,
            "float32 post-rewind vs whole {name} max KL {max_vs_whole:.6}"
        );
    }
}

/// Whole-model unquantized BF16 measurement (`Weights::Stored` on `BARZ_GEMMA4_12B_HF`, ~24 GiB):
/// run by hand with `--ignored --nocapture` to separate 16-bit arithmetic from 8-bit quantization.
#[test]
#[ignore = "whole-model BF16 (~24 GiB); run by hand with --ignored"]
fn bfloat16_vision_matches_reference_on_the_gpu() {
    if absent(VAR) || absent(MODEL_HF) || !barz_testing::gpu_present() {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    let dir = barz_testing::data_path(MODEL_HF);
    let mut vis = Gemma4MlxVision::load(&dir, Device::Gpu, Weights::Stored).unwrap();
    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();
    let res = run_vision_suite(&data, &mut vis, &mut lm);
    eprintln!(
        "BF16 summary: post-image top-1 {:.4}, mean KL {:.5}, ppl {:.4}; plain-text top-1 {:.4}, mean KL {:.5}, ppl {:.4}",
        res.post_image_all.top1(),
        res.post_image_all.mean_kl(),
        res.post_image_all.ppl_ratio(),
        res.plain_text_straddle.top1(),
        res.plain_text_straddle.mean_kl(),
        res.plain_text_straddle.ppl_ratio(),
    );
}
