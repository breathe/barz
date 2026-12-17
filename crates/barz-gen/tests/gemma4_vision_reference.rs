//! Gemma 4's image input as transformers handles it (nix/testdata/gemma4-vision-reference.nix):
//! for each test image at 70, 140 and 280 soft tokens, the processor's resized pixels, patch
//! positions and expanded prompt, the vision tower's and the projection's outputs; and
//! teacher-forced next-token distributions over image prompts and the reference's answers.
//!
//! For now this reads the data and checks it is well-formed; barz's preprocessing, prompts and
//! vision models are to be compared against it.
//!
//! The data is the checks' shell's only (flake.nix, `testEnv`); a plain `cargo test` skips
//! this. Not on aarch64-linux, which has no converter.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use serde_json::Value;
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
    let data = load(Path::new(&std::env::var_os(VAR).unwrap()));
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
#[cfg(feature = "litert")]
struct Closeness {
    worst_mean: f64,
    worst_row: f64,
    most_rows_below_0_9: usize,
}

/// barz's vision models from the bundle (`Gemma4Vision`) on `accelerators`, against
/// transformers' vision tower and projection: each image at each budget, from the processor's
/// own pixels and positions, so only the models are compared. Asserts the valid soft tokens'
/// count of each case and the end-of-image embedding (cosine ≥ 0.9999); prints each case.
#[cfg(feature = "litert")]
fn compare_vision_models(accelerators: barz_litert::Accelerators) -> Closeness {
    use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
    let data = load(&PathBuf::from(std::env::var(VAR).unwrap()));
    let bundle =
        barz_litertlm::Bundle::open(PathBuf::from(std::env::var("BARZ_GEMMA4_BUNDLE").unwrap()).join("model.litertlm"))
            .unwrap();
    let options = VisionOptions {
        accelerators,
        ..VisionOptions::default()
    };
    let mut vision = if accelerators == barz_litert::Accelerators::CPU {
        Gemma4Vision::load(&bundle, options).unwrap()
    } else {
        barz_testing::on_gpu_hardware(|| Gemma4Vision::load(&bundle, options).unwrap())
    };
    let cosine = |a: &[f32], b: &[f32]| {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        dot / (norm(a) * norm(b))
    };
    let mut closeness = Closeness {
        worst_mean: 1.0,
        worst_row: 1.0,
        most_rows_below_0_9: 0,
    };
    for p in &data.processed {
        if !vision.budgets().contains(&p.max_soft_tokens) {
            continue;
        }
        let positions: Vec<i32> = p.positions.iter().flatten().copied().collect();
        let image = vision.encode(p.max_soft_tokens, &p.pixel_values(), &positions).unwrap();
        let valid = image.valid.iter().filter(|v| **v).count();
        assert_eq!(
            valid, p.num_soft_tokens,
            "{} at {}: valid soft tokens",
            p.image, p.max_soft_tokens
        );
        let rows: Vec<f64> = image
            .valid_embeddings()
            .zip(p.embeddings.as_chunks::<EMBEDDING_WIDTH>().0)
            .map(|(a, b)| cosine(a, b))
            .collect();
        let mean = rows.iter().sum::<f64>() / rows.len() as f64;
        let worst = rows.iter().copied().fold(1.0f64, f64::min);
        let below = rows.iter().filter(|c| **c < 0.9).count();
        eprintln!(
            "{:>6} at {:>3}: {valid:>3} soft tokens, row cosine mean {mean:.4}, worst {worst:.4}, below 0.9 {below}",
            p.image, p.max_soft_tokens
        );
        closeness.worst_mean = closeness.worst_mean.min(mean);
        closeness.worst_row = closeness.worst_row.min(worst);
        closeness.most_rows_below_0_9 = closeness.most_rows_below_0_9.max(below);
    }
    let eoi = cosine(vision.end_of_image(), &data.eoi_embedding);
    eprintln!("end of image: cosine {eoi:.6}");
    assert!(eoi >= 0.9999, "the end-of-image embedding: cosine {eoi}");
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
    let data = load(&PathBuf::from(std::env::var(VAR).unwrap()));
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
