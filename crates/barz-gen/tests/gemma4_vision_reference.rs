//! Gemma 4's image input as transformers handles it (nix/testdata/gemma4-vision-reference.nix):
//! for each test image at 70, 140 and 280 soft tokens, the processor's resized pixels, patch
//! positions and expanded prompt, the vision tower's and the projection's outputs; and
//! teacher-forced next-token distributions over image prompts and the reference's answers.
//!
//! For now this reads the data and checks it is well-formed; barz's preprocessing, prompts and
//! vision models are to be compared against it.
//!
//! The data is the checks' only (flake.nix, `testEnv`); a plain `cargo test` skips
//! this. Not on aarch64-linux, which has no converter.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_gen::causal_lm::CausalLm;
use barz_gen::models::gemma4::image::{Patches, Vision};
use barz_testing::absent;
use serde_json::Value;
use std::path::{Path, PathBuf};

const VAR: &str = "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA";
const PATCH: usize = 16;
const POOL: usize = 3;
/// A patch's values: 16 x 16 pixels, RGB.
const PATCH_LEN: usize = PATCH * PATCH * 3;
const VISION_WIDTH: usize = 768;
const EMBEDDING_WIDTH: usize = 1536;
const BOI: u32 = 255_999;
const IMAGE: u32 = 258_880;
const EOI: u32 = 258_882;

/// One test image.
#[allow(dead_code)]
struct TestImage {
    name: String,
    /// A PNG file.
    path: PathBuf,
    width: usize,
    height: usize,
    /// PIL's mode: `RGB`, or `L` for grayscale.
    mode: String,
}

/// One image at one budget, as transformers' processor and vision tower handle it.
#[allow(dead_code)]
struct Processed {
    image: String,
    max_soft_tokens: usize,
    /// The chat template's prompt, the image a single `<|image|>`.
    text: String,
    /// The prompt the processor feeds the model: `<|image|>` expanded to
    /// `<|image>` + `<|image|>` x `num_soft_tokens` + `<image|>`.
    expanded: String,
    ids: Vec<u32>,
    /// The resized image's height and width, multiples of 48.
    height: usize,
    width: usize,
    /// The resized image, height x width x RGB.
    pixels: Vec<u8>,
    /// The patches' (x, y), `max_soft_tokens * 9` of them, (-1, -1) past the image's.
    positions: Vec<[i32; 2]>,
    num_patches: usize,
    num_soft_tokens: usize,
    /// The vision tower's output, `num_soft_tokens` x 768.
    vision: Vec<f32>,
    /// Those projected to the language model, `num_soft_tokens` x 1536.
    embeddings: Vec<f32>,
}

impl Processed {
    /// The processor's `pixel_values`, `max_soft_tokens * 9` x 768: each byte as
    /// f32(byte) * f32(1/255), each patch's pixels row-major with RGB interleaved, patches
    /// row-major, then zero rows.
    #[allow(dead_code)]
    fn pixel_values(&self) -> Vec<f32> {
        let scale = 1.0f32 / 255.0;
        let (pw, ph) = (self.width / PATCH, self.height / PATCH);
        let mut out = vec![0.0; self.max_soft_tokens * POOL * POOL * PATCH_LEN];
        for py in 0..ph {
            for px in 0..pw {
                let patch = &mut out[(py * pw + px) * PATCH_LEN..][..PATCH_LEN];
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let src = ((py * PATCH + y) * self.width + px * PATCH + x) * 3;
                        for c in 0..3 {
                            patch[(y * PATCH + x) * 3 + c] = self.pixels[src + c] as f32 * scale;
                        }
                    }
                }
            }
        }
        out
    }
}

/// Teacher-forced next-token distributions over one image prompt and its answer, in the text
/// reference's format (gemma4_reference.rs).
#[allow(dead_code)]
struct Reference {
    image: String,
    max_soft_tokens: usize,
    ids: Vec<u32>,
    /// The prompt's length; the answer follows.
    prompt_len: usize,
    target_logprob: Vec<f64>,
    logsumexp: Vec<f64>,
    /// Per position, the top tokens (id, log-probability), most likely first.
    top: Vec<Vec<(u32, f32)>>,
}

struct Data {
    images: Vec<TestImage>,
    processed: Vec<Processed>,
    references: Vec<Reference>,
    /// The scaled token embeddings of `<|image>` and `<image|>`.
    boi_embedding: Vec<f32>,
    eoi_embedding: Vec<f32>,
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
    let images = index["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| TestImage {
            name: string(&i["name"]),
            path: dir.join(i["file"].as_str().unwrap()),
            width: usize_of(&i["width"]),
            height: usize_of(&i["height"]),
            mode: string(&i["mode"]),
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
            num_patches: usize_of(&p["num_patches"]),
            num_soft_tokens: usize_of(&p["num_soft_tokens"]),
            vision: f32s(&file(&p["vision"])),
            embeddings: f32s(&file(&p["embeddings"])),
        })
        .collect();
    let references = index["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Reference {
            image: string(&r["image"]),
            max_soft_tokens: usize_of(&r["max_soft_tokens"]),
            ids: u32s(&r["ids"]),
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
    assert_eq!(special.len(), 2 * EMBEDDING_WIDTH, "special embeddings");
    let (boi_embedding, eoi_embedding) = special.split_at(EMBEDDING_WIDTH);
    Data {
        images,
        processed,
        references,
        boi_embedding: boi_embedding.to_vec(),
        eoi_embedding: eoi_embedding.to_vec(),
    }
}

#[test]
fn reference_is_well_formed() {
    if absent(VAR) {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    assert!(data.images.len() >= 5, "images");
    for image in &data.images {
        assert!(image.path.is_file(), "{}: {}", image.name, image.path.display());
        assert!(image.width > 0 && image.height > 0);
    }
    assert!(
        data.boi_embedding
            .iter()
            .chain(&data.eoi_embedding)
            .all(|x| x.is_finite())
    );

    assert_eq!(
        data.processed.len(),
        data.images.len() * 3,
        "every image at every budget"
    );
    for p in &data.processed {
        let what = format!("{} at {}", p.image, p.max_soft_tokens);
        assert!([70, 140, 280].contains(&p.max_soft_tokens), "{what}: budget");
        let max_patches = p.max_soft_tokens * POOL * POOL;
        // The resize: multiples of 48 on both sides, within the budget.
        assert_eq!(p.height % (PATCH * POOL), 0, "{what}: height");
        assert_eq!(p.width % (PATCH * POOL), 0, "{what}: width");
        assert_eq!(p.pixels.len(), p.height * p.width * 3, "{what}: pixels");
        let (pw, ph) = (p.width / PATCH, p.height / PATCH);
        assert_eq!(p.num_patches, pw * ph, "{what}: patches");
        assert!(p.num_patches <= max_patches, "{what}: patches within the budget");
        assert_eq!(p.num_soft_tokens, p.num_patches / (POOL * POOL), "{what}: soft tokens");
        // Positions: (x, y), row-major, then (-1, -1).
        assert_eq!(p.positions.len(), max_patches, "{what}: positions");
        for (i, &pos) in p.positions.iter().enumerate() {
            let want = if i < p.num_patches {
                [(i % pw) as i32, (i / pw) as i32]
            } else {
                [-1, -1]
            };
            assert_eq!(pos, want, "{what}: position {i}");
        }
        assert_eq!(p.pixel_values().len(), max_patches * PATCH_LEN);
        // The prompt: one image, expanded, in the template's text.
        assert!(
            p.text.contains("<|image|>") && p.text.starts_with("<bos>"),
            "{what}: text"
        );
        let first = p.ids.iter().position(|&t| t == IMAGE).expect("image tokens");
        assert_eq!(p.ids[first - 1], BOI, "{what}: <|image> before");
        assert!(
            p.ids[first..first + p.num_soft_tokens].iter().all(|&t| t == IMAGE),
            "{what}: image run"
        );
        assert_eq!(p.ids[first + p.num_soft_tokens], EOI, "{what}: <image|> after");
        assert_eq!(
            p.ids.iter().filter(|&&t| t == IMAGE).count(),
            p.num_soft_tokens,
            "{what}: one run"
        );
        assert_eq!(
            p.expanded.matches("<|image|>").count(),
            p.num_soft_tokens,
            "{what}: expanded"
        );
        // The vision tower's and the projection's outputs, for the valid soft tokens only.
        assert_eq!(p.vision.len(), p.num_soft_tokens * VISION_WIDTH, "{what}: vision");
        assert_eq!(
            p.embeddings.len(),
            p.num_soft_tokens * EMBEDDING_WIDTH,
            "{what}: embeddings"
        );
        assert!(
            p.vision.iter().chain(&p.embeddings).all(|x| x.is_finite()),
            "{what}: finite"
        );
    }

    assert!(!data.references.is_empty());
    for r in &data.references {
        let what = format!("{} at {}", r.image, r.max_soft_tokens);
        let p = data
            .processed
            .iter()
            .find(|p| p.image == r.image && p.max_soft_tokens == r.max_soft_tokens)
            .unwrap_or_else(|| panic!("{what}: no processed prompt"));
        assert_eq!(r.ids[..r.prompt_len], p.ids[..], "{what}: the prompt");
        assert!(r.ids.len() > r.prompt_len, "{what}: an answer");
        let positions = r.ids.len() - 1;
        assert_eq!(r.top.len(), positions, "{what}: positions in the top file");
        assert_eq!(r.target_logprob.len(), positions, "{what}: target log-probabilities");
        assert_eq!(r.logsumexp.len(), positions, "{what}: logsumexps");
        for (i, top) in r.top.iter().enumerate() {
            assert!(top.windows(2).all(|w| w[0].1 >= w[1].1), "{what}: position {i} sorted");
            assert!(
                top.iter().all(|&(id, lp)| id < 262_144 && lp <= 0.0),
                "{what}: position {i}"
            );
        }
    }
}

/// How close barz's image embeddings came to transformers' over every case: per case the mean
/// of its rows' cosine similarities, each row's, and how many rows are below 0.9.
struct Closeness {
    worst_mean: f64,
    worst_row: f64,
    most_rows_below_0_9: usize,
}

/// Between 1, the same direction, and -1.
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// The bundle's vision models (`Gemma4Vision`) on `accelerators` compared ([`compare`]), and
/// its end-of-image embedding asserted (cosine ≥ 0.9999).
#[cfg(feature = "litert")]
fn compare_vision_models(accelerators: barz_litert::Accelerators) -> Closeness {
    use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
    let data = load(&barz_testing::data_path(VAR));
    let bundle =
        barz_litertlm::Bundle::open(barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm")).unwrap();
    let options = VisionOptions {
        accelerators,
        ..VisionOptions::default()
    };
    let mut vision = if accelerators == barz_litert::Accelerators::CPU {
        Gemma4Vision::load(&bundle, options).unwrap()
    } else {
        barz_testing::on_gpu_hardware(|| Gemma4Vision::load(&bundle, options).unwrap())
    };
    let closeness = compare(&mut vision, &data);
    let eoi = cosine(vision.end_of_image(), &data.eoi_embedding);
    eprintln!("end of image: cosine {eoi:.6}");
    assert!(eoi >= 0.9999, "the end-of-image embedding: cosine {eoi}");
    closeness
}

/// Vision models against transformers' vision tower and projection: each image at each budget,
/// from the processor's own pixels and positions, so only the models are compared. Asserts
/// the soft tokens' count of each case; prints each.
fn compare(vision: &mut dyn Vision, data: &Data) -> Closeness {
    let mut closeness = Closeness {
        worst_mean: 1.0,
        worst_row: 1.0,
        most_rows_below_0_9: 0,
    };
    for p in &data.processed {
        if !vision.budgets().contains(&p.max_soft_tokens) {
            continue;
        }
        let embedded = vision
            .embed(&Patches {
                budget: p.max_soft_tokens,
                width: p.width,
                height: p.height,
                patches: p.pixel_values(),
                positions: p.positions.iter().flatten().copied().collect(),
                soft_tokens: p.num_soft_tokens,
            })
            .unwrap();
        let valid = embedded.len();
        assert_eq!(
            valid, p.num_soft_tokens,
            "{} at {}: valid soft tokens",
            p.image, p.max_soft_tokens
        );
        let rows: Vec<f64> = embedded
            .iter()
            .zip(p.embeddings.as_chunks::<EMBEDDING_WIDTH>().0)
            .map(|(a, b)| cosine(a, b))
            .collect();
        let mean = rows.iter().sum::<f64>() / rows.len() as f64;
        let worst = rows.iter().copied().fold(1.0f64, f64::min);
        let below = rows.iter().filter(|c| **c < 0.9).count();
        eprintln!(
            "{:>6} at {:>3}: {valid:>3} soft tokens, row cosine mean {mean:.6}, worst {worst:.6}, below 0.9 {below}",
            p.image, p.max_soft_tokens
        );
        closeness.worst_mean = closeness.worst_mean.min(mean);
        closeness.worst_row = closeness.worst_row.min(worst);
        closeness.most_rows_below_0_9 = closeness.most_rows_below_0_9.max(below);
    }
    closeness
}

/// On the CPU: measured on the M5, every case's mean row cosine 0.991 to 0.997, but each image
/// has a few outlier rows (worst 0.71; at most 2 rows of a case below 0.9). Float activations
/// (`XnnpackFlags::DISABLE_DYNAMICALLY_QUANTIZED_OPS`) do not remove them (worst 0.67) and
/// take 2.3 times as long. What they cost downstream is the image prompts' teacher-forced
/// measure's to say.
#[cfg(feature = "litert")]
#[test]
fn vision_models_match_the_reference() {
    if absent(VAR) || absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let c = compare_vision_models(barz_litert::Accelerators::CPU);
    assert!(c.worst_mean >= 0.985, "a case's mean row cosine {:.4}", c.worst_mean);
    assert!(
        c.most_rows_below_0_9 <= 3,
        "{} of a case's rows below 0.9",
        c.most_rows_below_0_9
    );
}

/// On the GPU (fp32): measured on the M5, every case's mean row cosine at least 0.998, every
/// row at least 0.966.
#[cfg(feature = "litert")]
#[test]
fn vision_models_on_the_gpu_match_the_reference() {
    if absent(VAR) || absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    let c = compare_vision_models(barz_litert::Accelerators::GPU);
    assert!(c.worst_mean >= 0.995, "a case's mean row cosine {:.4}", c.worst_mean);
    assert!(c.worst_row >= 0.95, "a row's cosine {:.4}", c.worst_row);
}

/// A test image, decoded to RGB: PNG's grayscale replicated to three channels, as PIL's
/// `convert("RGB")` does.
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

/// barz's preprocessing (`models::gemma4::image`) against transformers' processor: for every
/// image and budget, the resized size, every resized byte, every patch value and position,
/// and the soft tokens, exactly.
#[test]
fn preprocessing_matches_the_processor_exactly() {
    use barz_gen::models::gemma4::image::{Rgb8, preprocess, resize, target_size};
    if absent(VAR) {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    for p in &data.processed {
        let image = data.images.iter().find(|i| i.name == p.image).unwrap();
        let (width, height, rgb) = decode_rgb(&image.path);
        assert_eq!((width, height), (image.width, image.height), "{}", image.name);
        let rgb = Rgb8 {
            width,
            height,
            pixels: &rgb,
        };
        let case = format!("{} at {}", p.image, p.max_soft_tokens);
        assert_eq!(
            target_size(height, width, p.max_soft_tokens).unwrap(),
            (p.height, p.width),
            "{case}: size"
        );
        let pixels = resize(rgb, p.height, p.width);
        if pixels != p.pixels {
            let differ = pixels.iter().zip(&p.pixels).filter(|(a, b)| a != b).count();
            let worst = pixels.iter().zip(&p.pixels).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            panic!(
                "{case}: {differ} of {} resized bytes differ, by up to {worst}",
                pixels.len()
            );
        }
        let ours = preprocess(rgb, p.max_soft_tokens).unwrap();
        assert_eq!(ours.soft_tokens, p.num_soft_tokens, "{case}: soft tokens");
        let theirs: Vec<i32> = p.positions.iter().flatten().copied().collect();
        assert_eq!(ours.positions, theirs, "{case}: positions");
        let values = p.pixel_values();
        assert!(
            ours.patches
                .iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{case}: patch values"
        );
        eprintln!(
            "{case}: {}×{} → {}×{}, {} soft tokens, exact",
            width, height, p.width, p.height, p.num_soft_tokens
        );
    }
}

/// barz's image prompts against transformers' processor: each image's question rendered with
/// an image part by `gemma4::render`, string-exact with the chat template; tokenized by the
/// bundle's tokenizer and expanded by `gemma4::expand_images` (stand-in embeddings, one per
/// soft token), token-exact with the processor's ids.
#[cfg(feature = "litert")]
#[test]
fn image_prompts_match_the_processor() {
    use barz_gen::causal_lm::Input;
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::models::gemma4::{self, IMAGE};
    use std::sync::Arc;
    if absent(VAR) || absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    let cases: Value =
        serde_json::from_slice(&std::fs::read(barz_testing::data_path(VAR).join("cases.json")).unwrap()).unwrap();
    let bundle =
        barz_litertlm::Bundle::open(barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm")).unwrap();
    let tokenizer = barz_gen::tokenizer::Tokenizer::from_bundle(&bundle).unwrap();
    for p in &data.processed {
        let case = format!("{} at {}", p.image, p.max_soft_tokens);
        let question = cases["questions"][&p.image].as_str().unwrap();
        let mut message = Message::text(Role::User, "");
        message.content = Content::Parts(vec![Part::Image, Part::Text(question.into())]);
        let text = gemma4::render(&Conversation {
            messages: vec![message],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        assert_eq!(text, p.text, "{case}: the rendered prompt");
        let rows: Vec<Arc<[f32]>> = (0..p.num_soft_tokens)
            .map(|_| Arc::from(vec![0.0f32; EMBEDDING_WIDTH]))
            .collect();
        let inputs = gemma4::expand_images(&tokenizer.encode(&text), &[rows]).unwrap();
        let ids: Vec<u32> = inputs
            .iter()
            .map(|i| match i {
                Input::Token(t) => *t,
                Input::Embedding(..) => IMAGE,
                Input::CausalEmbedding(_) => panic!("{case}: image prompt must not produce causal audio embeddings"),
            })
            .collect();
        assert_eq!(ids, p.ids, "{case}: the expanded prompt's ids");
        assert_eq!(ids.iter().filter(|&&t| t == BOI).count(), 1, "{case}");
        assert_eq!(ids.iter().filter(|&&t| t == EOI).count(), 1, "{case}");
    }
    eprintln!("{} image prompts match the processor's", data.processed.len());
}

/// Teacher-forced measures over a run of positions, as the text reference's (gemma4_reference.rs):
/// top-1 agreement, KL(reference || barz) over the reference's top tokens plus one bucket for
/// the rest, and barz's mean NLL of the actual next tokens against the reference's.
#[derive(Default)]
struct Measures {
    positions: usize,
    top1: usize,
    kl: f64,
    nll_barz: f64,
    nll_ref: f64,
}

impl Measures {
    fn add(&mut self, r: &Reference, p: usize, logits: &[f32]) {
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
        self.kl += kl;
        self.nll_barz -= logprob(r.ids[p + 1]);
        self.nll_ref -= r.target_logprob[p];
        self.positions += 1;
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

/// The bundle's models over the image prompts ([`measure_image_prompts`]).
#[cfg(feature = "litert")]
fn measure_bundle(device: barz_gen::bundle::Device) -> Measures {
    use barz_gen::bundle::{BundleLm, Device, Options};
    use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
    let bundle =
        barz_litertlm::Bundle::open(barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm")).unwrap();
    let tokenizer = barz_gen::tokenizer::Tokenizer::from_bundle(&bundle).unwrap();
    let accelerators = match device {
        Device::Cpu => barz_litert::Accelerators::CPU,
        Device::Gpu => barz_litert::Accelerators::GPU,
    };
    let vision_options = VisionOptions {
        accelerators,
        ..VisionOptions::default()
    };
    let lm_options = Options {
        max_positions: 1024,
        device,
        ..Options::default()
    };
    let (mut vision, mut lm) = if device == Device::Cpu {
        (
            Gemma4Vision::load(&bundle, vision_options).unwrap(),
            BundleLm::load(&bundle, lm_options).unwrap(),
        )
    } else {
        barz_testing::on_gpu_hardware(|| {
            (
                Gemma4Vision::load(&bundle, vision_options).unwrap(),
                BundleLm::load(&bundle, lm_options).unwrap(),
            )
        })
    };
    measure_image_prompts(&mut vision, &mut lm, &tokenizer, MAX_IMAGE_PROMPT_KL)
}

/// barz's whole image path against transformers: each reference image prompt from its PNG,
/// preprocessed, encoded by `vision`, expanded and prefilled, then the reference's answer
/// decoded token by token, measured at every answer position; no prompt's mean KL over
/// `most_kl`. Returns the measures over every answer position.
fn measure_image_prompts(
    vision: &mut dyn Vision,
    lm: &mut dyn CausalLm,
    tokenizer: &barz_gen::tokenizer::Tokenizer,
    most_kl: f64,
) -> Measures {
    use barz_gen::causal_lm::Input;
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::models::gemma4::{self, image};
    let data = load(&barz_testing::data_path(VAR));
    let cases: Value =
        serde_json::from_slice(&std::fs::read(barz_testing::data_path(VAR).join("cases.json")).unwrap()).unwrap();
    let mut all = Measures::default();
    for r in &data.references {
        let test_image = data.images.iter().find(|i| i.name == r.image).unwrap();
        let (width, height, rgb) = decode_rgb(&test_image.path);
        let patches = image::preprocess(
            image::Rgb8 {
                width,
                height,
                pixels: &rgb,
            },
            r.max_soft_tokens,
        )
        .unwrap();
        let rows = vision.embed(&patches).unwrap();
        let mut message = Message::text(Role::User, "");
        let question = cases["questions"][&r.image].as_str().unwrap();
        message.content = Content::Parts(vec![Part::Image, Part::Text(question.into())]);
        let text = gemma4::render(&Conversation {
            messages: vec![message],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        let prompt = gemma4::expand_images(&tokenizer.encode(&text), &[rows]).unwrap();
        assert_eq!(
            prompt.len(),
            r.prompt_len,
            "{} at {}: the prompt",
            r.image,
            r.max_soft_tokens
        );
        let answer: Vec<Input> = Input::tokens(&r.ids[r.prompt_len..]);
        // The prompt but its last input prefilled; from there, each input decoded, giving the
        // logits for the answer's every token.
        lm.truncate(0).unwrap();
        lm.prefill_inputs(&prompt[..prompt.len() - 1]).unwrap();
        let mut m = Measures::default();
        let feed: Vec<&Input> = prompt[prompt.len() - 1..]
            .iter()
            .chain(&answer[..answer.len() - 1])
            .collect();
        for (k, input) in feed.into_iter().enumerate() {
            let logits = lm.decode_input(input).unwrap();
            m.add(r, r.prompt_len - 1 + k, logits);
        }
        eprintln!(
            "{:>6} at {:>3}: {:>3} answer positions, top-1 {:.3}, mean KL {:.4}, ppl ratio {:.4}",
            r.image,
            r.max_soft_tokens,
            m.positions,
            m.top1(),
            m.mean_kl(),
            m.ppl_ratio()
        );
        assert!(
            m.mean_kl() <= most_kl,
            "{} at {}: mean KL {:.4}",
            r.image,
            r.max_soft_tokens,
            m.mean_kl()
        );
        all.positions += m.positions;
        all.top1 += m.top1;
        all.kl += m.kl;
        all.nll_barz += m.nll_barz;
        all.nll_ref += m.nll_ref;
    }
    eprintln!(
        "all answers: {} positions, top-1 {:.3}, mean KL {:.4}, ppl ratio {:.4}",
        all.positions,
        all.top1(),
        all.mean_kl(),
        all.ppl_ratio()
    );
    all
}

#[cfg(feature = "litert")]
#[test]
fn image_prompts_on_the_cpu_match_the_reference() {
    if absent(VAR) || absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    assert_image_measures(&measure_bundle(barz_gen::bundle::Device::Cpu));
}

#[cfg(feature = "litert")]
#[test]
fn image_prompts_on_the_gpu_match_the_reference() {
    if absent(VAR) || absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    assert_image_measures(&measure_bundle(barz_gen::bundle::Device::Gpu));
}

// Measured on the M5 over the reference's 206 answer positions (its own greedy answers, so
// the perplexity ratio is inflated and not bounded): CPU top-1 0.825, mean KL 0.389; GPU
// 0.816, 0.371; each prompt's mean KL at most 0.52. Under faults, on the CPU: image rows
// zeroed, top-1 0.636 and mean KL 1.72; scaled by sqrt(1536) as text embeddings are, 0.612
// and 1.63; no prompt's mean KL then below 0.92.
/// The least top-1 agreement over every answer position.
const MIN_IMAGE_TOP1: f64 = 0.75;
/// The largest mean KL(reference || barz) over every answer position, in nats.
const MAX_IMAGE_KL: f64 = 0.55;
/// The largest mean KL of any one image prompt.
const MAX_IMAGE_PROMPT_KL: f64 = 0.8;

fn assert_image_measures(m: &Measures) {
    assert!(m.top1() >= MIN_IMAGE_TOP1, "top-1 agreement {:.3}", m.top1());
    assert!(m.mean_kl() <= MAX_IMAGE_KL, "mean KL {:.4}", m.mean_kl());
}

/// What a user sees: the coffee photo and "What is in this image?" through a `Session`,
/// greedily, on the CPU. The answer names coffee or a cup.
#[cfg(feature = "litert")]
#[test]
fn describes_an_image_through_a_session() {
    use barz_gen::bundle::{BundleLm, Options};
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
    use barz_gen::models::gemma4::{self, image};
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    use std::sync::Arc;
    if absent(VAR) || absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let data = load(&barz_testing::data_path(VAR));
    let bundle =
        barz_litertlm::Bundle::open(barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm")).unwrap();
    let tokenizer = barz_gen::tokenizer::Tokenizer::from_bundle(&bundle).unwrap();
    let coffee = data.images.iter().find(|i| i.name == "coffee").unwrap();
    let (width, height, rgb) = decode_rgb(&coffee.path);
    let patches = image::preprocess(
        image::Rgb8 {
            width,
            height,
            pixels: &rgb,
        },
        280,
    )
    .unwrap();
    let mut vision = Gemma4Vision::load(&bundle, VisionOptions::default()).unwrap();
    let encoded = vision.encode(280, &patches.patches, &patches.positions).unwrap();
    let rows: Vec<Arc<[f32]>> = encoded.valid_embeddings().map(Arc::from).collect();
    let mut message = Message::text(Role::User, "");
    message.content = Content::Parts(vec![Part::Image, Part::Text("What is in this image?".into())]);
    let text = gemma4::render(&Conversation {
        messages: vec![message],
        add_generation_prompt: true,
        ..Conversation::default()
    })
    .unwrap();
    let prompt = gemma4::expand_images(&tokenizer.encode(&text), &[rows]).unwrap();
    let lm = BundleLm::load(
        &bundle,
        Options {
            max_positions: 1024,
            ..Options::default()
        },
    )
    .unwrap();
    let mut session = Session::new(lm).unwrap();
    let mut sampler = SamplerState::new(Sampler::Greedy);
    let (out, _) = session
        .generate(&prompt, 24, &[1, 106], &mut sampler, |_| true)
        .unwrap();
    let answer = tokenizer.decode(&out).unwrap();
    eprintln!("answer: {answer:?}");
    let lower = answer.to_lowercase();
    assert!(lower.contains("coffee") || lower.contains("cup"), "answered {answer:?}");
}

/// Gemma 4 on MLX over the same images and image prompts, its vision models and its decoder.
#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mlx {
    use super::*;
    use barz_gen::models::gemma4::mlx::vision::{self, Gemma4MlxVision};
    use barz_gen::models::gemma4::mlx::{Device, Gemma4Mlx, Options, Weights};
    use barz_gen::tokenizer::Tokenizer;

    /// The model in the folder `var` names: its vision models' closeness to the reference,
    /// and the measures of its answers.
    fn measured(var: &str, weights: Weights, most_kl: f64) -> Option<(Closeness, Measures)> {
        if absent(VAR) || absent(var) {
            return None;
        }
        let dir = barz_testing::data_path(var);
        assert!(vision::present(&dir).unwrap(), "{var} has no vision models");
        let mut vision = Gemma4MlxVision::load(&dir, Device::Gpu, weights).unwrap();
        let closeness = compare(&mut vision, &load(&barz_testing::data_path(VAR)));
        let options = Options {
            device: Device::Gpu,
            weights,
            max_positions: 1024,
        };
        let mut lm = Gemma4Mlx::load(&dir, options).unwrap();
        let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
        let measures = measure_image_prompts(&mut vision, &mut lm, &tokenizer, most_kl);
        Some((closeness, measures))
    }

    // Measured on the M5: every case's mean row cosine at least 0.99996, a row's at least
    // 0.997; every answer's top token the reference's, no prompt's mean KL over 0.0002.
    #[test]
    fn images_in_float32_on_the_gpu_are_the_references() {
        let Some((c, m)) = measured("BARZ_GEMMA4_HF", Weights::Float32, 0.01) else {
            return;
        };
        assert!(c.worst_mean >= 0.9999, "a case's mean row cosine {:.6}", c.worst_mean);
        assert!(c.worst_row >= 0.99, "a row's cosine {:.6}", c.worst_row);
        assert!(m.top1() >= 0.98, "top-1 agreement {:.3}", m.top1());
    }

    /// The architecture as written is the reference's: what the GPU's rows are off by is its
    /// kernels'. Measured on the M5: every row's cosine 1.0000000.
    #[test]
    fn vision_models_in_float32_on_the_cpu_are_the_references() {
        if absent(VAR) || absent("BARZ_GEMMA4_HF") {
            return;
        }
        let dir = barz_testing::data_path("BARZ_GEMMA4_HF");
        let mut vision = Gemma4MlxVision::load(&dir, Device::Cpu, Weights::Float32).unwrap();
        let c = compare(&mut vision, &load(&barz_testing::data_path(VAR)));
        assert!(c.worst_row >= 0.999999, "a row's cosine {:.7}", c.worst_row);
    }

    #[test]
    fn images_at_4_bits_on_the_gpu_are_near_the_references() {
        let Some((c, m)) = measured("BARZ_GEMMA4_MLX", Weights::Stored, MAX_IMAGE_PROMPT_KL) else {
            return;
        };
        assert!(c.worst_row >= 0.95, "a row's cosine {:.4}", c.worst_row);
        assert_image_measures(&m);
    }

    #[test]
    fn images_at_4_bits_trained_for_them_on_the_gpu_are_near_the_references() {
        let Some((c, m)) = measured("BARZ_GEMMA4_MLX_QAT", Weights::Stored, MAX_IMAGE_PROMPT_KL) else {
            return;
        };
        assert!(c.worst_row >= 0.95, "a row's cosine {:.4}", c.worst_row);
        assert_image_measures(&m);
    }
}
