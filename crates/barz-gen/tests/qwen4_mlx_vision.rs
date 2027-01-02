//! Qwen4's images on MLX: its vision encoder (`models::qwen4::mlx::vision`) and the places
//! its decoder gives an image's embeddings, measured against transformers in float32
//! (nix/testdata/qwen4-vision-reference.nix), on the weights Alibaba publishes.
//!
//! macOS only, on the GPU. The data is the checks' only; a plain `cargo test` skips this.
//! `--nocapture` prints the tables.
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

mod reference;

use barz_gen::causal_lm::{CausalLm, Input, Place};
use barz_gen::image::Rgb8;
use barz_gen::models::qwen4::image::{SIDE, SQUARE_FLOATS, Squares, Vision, cut, preprocess};
use barz_gen::models::qwen4::mlx::vision::{Qwen4MlxVision, present};
use barz_gen::models::qwen4::mlx::{Options, Qwen4Mlx, Weights};
use barz_mlx::Device;
use reference::{Measures, Text, absent, reference};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const IMAGE_PAD: u32 = 248056;
const VIDEO_PAD: u32 = 248057;

/// The model's folder and the reference's.
fn data() -> Option<(PathBuf, PathBuf)> {
    if absent("BARZ_QWEN4_HF") || absent("BARZ_QWEN4_VISION_REFERENCE_TESTDATA") {
        return None;
    }
    let at = barz_testing::data_path;
    Some((at("BARZ_QWEN4_HF"), at("BARZ_QWEN4_VISION_REFERENCE_TESTDATA")))
}

/// Has MLX multiply matrices of 32-bit floats in as many bits, which on the M5 it does not
/// unless told (tests/qwen4_mlx.rs has why).
fn in_float32() {
    // SAFETY: nextest gives each test its own process, whose only other thread is the
    // harness's, waiting; MLX, which reads this once, has not been used yet.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
}

fn floats(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    let floats = bytes.as_chunks::<4>().0.iter();
    floats.map(|b| f32::from_le_bytes(*b)).collect()
}

/// An image of the reference, or two frames of a video.
struct Shown {
    name: String,
    /// The image's file, and the most tokens it was given.
    image: String,
    tokens: usize,
    frames: Vec<Squares>,
    /// The reference's embeddings, one a token.
    embeddings: Vec<Arc<[f32]>>,
}

impl Shown {
    fn is_video(&self) -> bool {
        self.frames.len() > 1
    }

    fn encoded(&self, vision: &mut Qwen4MlxVision) -> Vec<Arc<[f32]>> {
        let (first, last) = (&self.frames[0], self.frames.last().unwrap());
        vision
            .encode([&first.squares, &last.squares], &first.positions)
            .unwrap()
    }

    /// The decoder's inputs for `embeddings`, this image's.
    fn inputs(&self, embeddings: &[Arc<[f32]>]) -> Vec<Input> {
        let across = self.frames[0].width / SIDE;
        let token = if self.is_video() { VIDEO_PAD } else { IMAGE_PAD };
        let place = |i: usize| Place {
            token,
            row: (i / across) as u32,
            column: (i % across) as u32,
        };
        let rows = embeddings.iter().enumerate();
        rows.map(|(i, row)| Input::Embedding(row.clone(), Some(place(i))))
            .collect()
    }
}

fn index(dir: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("index.json")).unwrap()).unwrap()
}

fn shown(dir: &Path) -> Vec<Shown> {
    let index = index(dir);
    let images = index["images"].as_array().unwrap().iter();
    images
        .map(|record| {
            let text = |key: &str| record[key].as_str().unwrap().to_owned();
            let number = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
            let [height, width] = [0, 1].map(|i| number(&record["size"][i]));
            let pixels = std::fs::read(dir.join(text("pixels"))).unwrap();
            let frames: Vec<Squares> = pixels
                .chunks_exact(height * width * 3)
                .map(|pixels| cut(Rgb8 { width, height, pixels }, height, width).unwrap())
                .collect();
            let all = floats(&dir.join(text("embeddings")));
            let count = number(&record["rows"]);
            assert_eq!(count, frames[0].tokens());
            Shown {
                name: text("name"),
                image: text("image"),
                tokens: number(&record["tokens"]),
                frames,
                embeddings: all.chunks_exact(all.len() / count).map(Arc::from).collect(),
            }
        })
        .collect()
}

/// `path`'s image, a grayscale one's level in each colour.
fn decoded(path: &Path) -> (usize, usize, Vec<u8>) {
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    let bytes = &buffer[..frame.buffer_size()];
    let pixels = match frame.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Grayscale => bytes.iter().flat_map(|&b| [b; 3]).collect(),
        other => panic!("{}: {other:?}", path.display()),
    };
    (frame.width as usize, frame.height as usize, pixels)
}

/// How far `ours` are from `theirs`: the norm of the difference over theirs, and the least
/// cosine of a row.
fn apart(ours: &[Arc<[f32]>], theirs: &[Arc<[f32]>]) -> (f64, f64) {
    assert_eq!(ours.len(), theirs.len());
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    let (mut off, mut all, mut worst) = (0.0, 0.0, 1.0f64);
    for (a, b) in ours.iter().zip(theirs) {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().all(|x| x.is_finite()));
        off += a.iter().zip(&**b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>();
        all += dot(b, b);
        worst = worst.min(dot(a, b) / (dot(a, a) * dot(b, b)).sqrt());
    }
    ((off / all).sqrt(), worst)
}

/// Asserts that every image's embeddings are within `most` of the reference's,
/// and each row at a cosine of `least`.
fn assert_encodes(most: f64, least: f64) {
    let Some((model, dir)) = data() else {
        return;
    };
    assert!(present(&model).unwrap());
    let start = std::time::Instant::now();
    let mut vision = Qwen4MlxVision::load(&model).unwrap();
    eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f64());
    eprintln!(
        "{:<18} {:>6} {:>8} {:>10} {:>10}",
        "image", "tokens", "ms", "relative", "worst cos"
    );
    for shown in shown(&dir) {
        let start = std::time::Instant::now();
        let ours = shown.encoded(&mut vision);
        let took = start.elapsed().as_secs_f64() * 1e3;
        let (relative, cosine) = apart(&ours, &shown.embeddings);
        eprintln!(
            "{:<18} {:>6} {took:>8.0} {relative:>10.2e} {cosine:>10.7}",
            shown.name,
            ours.len()
        );
        assert!(relative <= most, "{}: {relative:.2e} from the reference's", shown.name);
        assert!(cosine >= least, "{}: a row at cosine {cosine:.7}", shown.name);
    }
}

#[test]
fn embeddings_in_float32_on_the_gpu_are_the_references() {
    in_float32();
    assert_encodes(1e-4, 0.999999);
}

/// With MLX as an application has it.
#[test]
fn embeddings_on_the_gpu_follow_the_references() {
    assert_encodes(4e-2, 0.98);
}

/// The largest image it takes, and what it refuses.
#[test]
fn an_image_of_the_most_tokens_is_encoded_on_the_gpu_and_no_more() {
    let Some((model, _)) = data() else {
        return;
    };
    let mut vision = Qwen4MlxVision::load(&model).unwrap();
    let most = vision.capacity();
    let side = most.isqrt() * SIDE;
    let pixels: Vec<u8> = (0..side * side * 3).map(|i| (i / 7 % 256) as u8).collect();
    let image = Rgb8 {
        width: side,
        height: side,
        pixels: &pixels,
    };
    let squares = preprocess(image, most).unwrap();
    assert_eq!(squares.tokens(), most);
    let start = std::time::Instant::now();
    let rows = vision
        .encode([&squares.squares, &squares.squares], &squares.positions)
        .unwrap();
    eprintln!("{most} tokens in {:.1} s", start.elapsed().as_secs_f64());
    assert_eq!(rows.len(), most);
    assert!(rows.iter().all(|row| row.iter().all(|x| x.is_finite())));

    let more = vec![0.0; (most + 1) * SQUARE_FLOATS];
    assert!(vision.encode([&more, &more], &vec![0; (most + 1) * 2]).is_err());
    assert!(vision.encode([&[], &[]], &[]).is_err());
    let one = [0.0; SQUARE_FLOATS];
    assert!(vision.encode([&one, &one[1..]], &[0, 0]).is_err());
    assert!(vision.encode([&one, &one], &[-1, -1]).is_err());
}

/// barz's own resize of each image comes to the pixels the reference encoded, which are what
/// the model's image processor would make of it at that size.
#[test]
fn images_are_resized_to_the_references_pixels() {
    let Some((_, dir)) = data() else {
        return;
    };
    for shown in shown(&dir) {
        let (width, height, pixels) = decoded(&dir.join(format!("images/{}.png", shown.image)));
        let image = Rgb8 {
            width,
            height,
            pixels: &pixels,
        };
        let ours = preprocess(image, shown.tokens).unwrap();
        assert!(ours == shown.frames[0], "{}: other pixels", shown.name);
    }
}

fn decoder(model: &Path, weights: Weights) -> Qwen4Mlx {
    let options = Options {
        device: Device::Gpu,
        weights,
        max_positions: 8192,
    };
    Qwen4Mlx::load(model, options).unwrap()
}

/// `text` as the decoder takes it, `embeddings` giving each image's.
fn inputs(text: &Text, names: &[String], all: &[Shown], embeddings: &[Vec<Arc<[f32]>>]) -> Vec<Input> {
    let mut names = names.iter();
    let mut out: Vec<Input> = Vec::new();
    while out.len() < text.ids.len() {
        let token = text.ids[out.len()];
        if ![IMAGE_PAD, VIDEO_PAD].contains(&token) {
            out.push(Input::Token(token));
            continue;
        }
        let name = names.next().unwrap();
        let at = all.iter().position(|s| s.name == *name).unwrap();
        let rows = all[at].inputs(&embeddings[at]);
        assert!(text.ids[out.len()..][..rows.len()].iter().all(|&t| t == token));
        out.extend(rows);
    }
    assert!(names.next().is_none(), "{}: an image not shown", text.name);
    out
}

/// The reference's texts, each with the names of its images.
fn texts(dir: &Path) -> Vec<(Text, Vec<String>)> {
    let index = index(dir);
    let names = index["texts"].as_array().unwrap().iter().map(|t| {
        let names = t["images"].as_array().unwrap().iter();
        names.map(|n| n.as_str().unwrap().to_owned()).collect()
    });
    reference(dir).into_iter().zip(names).collect()
}

/// The decoder measured over each text: what is before the end of its last image prefilled,
/// the rest decoded; and the shortest with images between its turns decoded from its start,
/// each of its images' embeddings too.
fn measured(lm: &mut Qwen4Mlx, dir: &Path, all: &[Shown], embeddings: &[Vec<Arc<[f32]>>]) -> Vec<(String, Measures)> {
    let mut rows = Vec::new();
    for (text, names) in texts(dir) {
        let inputs = inputs(&text, &names, all, embeddings);
        let last = inputs.iter().rposition(|i| i.token().is_none()).unwrap();
        let mut runs = vec![(text.name.clone(), last)];
        if text.name == "several" {
            runs.push((format!("{} (all decoded)", text.name), 0));
        }
        for (name, from) in runs {
            lm.truncate(0).unwrap();
            lm.prefill_inputs(&inputs[..from]).unwrap();
            let mut m = Measures::default();
            for (p, input) in inputs.iter().enumerate().take(inputs.len() - 1).skip(from) {
                m.add(&text, p, lm.decode_input(input).unwrap());
            }
            rows.push((name, m));
        }
    }
    eprintln!(
        "{:<24} {:>9} {:>6} {:>8} {:>8} {:>6} {:>9}",
        "text", "positions", "top-1", "KL mean", "KL max", "at", "ppl ratio"
    );
    for (name, m) in &rows {
        eprintln!(
            "{name:<24} {:>9} {:>6.3} {:>8.5} {:>8.4} {:>6} {:>9.4}",
            m.positions,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.kl_max_at,
            m.ppl_ratio()
        );
    }
    rows
}

// Whole-model float32 (~140 GB) exceeds Linux gfx1151's 62.5 GiB GPU pool.
#[cfg(target_os = "macos")]
#[test]
fn distributions_with_images_in_float32_on_the_gpu_are_the_references() {
    let Some((model, dir)) = data() else {
        return;
    };
    in_float32();
    let all = shown(&dir);
    // The reference's own embeddings: the decoder alone is measured.
    let embeddings: Vec<_> = all.iter().map(|s| s.embeddings.clone()).collect();
    let mut lm = decoder(&model, Weights::Float32);

    // First where the decoder would part from the reference, in a text an image begins.
    let layers = &index(&dir)["layers"];
    let tokens = layers["tokens"].as_u64().unwrap() as usize;
    let theirs = floats(&dir.join(layers["file"].as_str().unwrap()));
    let (text, names) = texts(&dir).swap_remove(0);
    assert_eq!(layers["text"].as_str().unwrap(), text.name);
    let begun = inputs(&text, &names, &all, &embeddings);
    assert!(begun[..tokens].iter().any(|i| i.token().is_none()));
    let ours = lm.layer_streams(&begun[..tokens]).unwrap();
    let per_layer = theirs.chunks_exact(theirs.len() / ours.len());
    for (layer, (ours, theirs)) in ours.iter().zip(per_layer).enumerate() {
        let (relative, cosine) = apart(&[ours.as_slice().into()], &[theirs.into()]);
        eprintln!("layer {layer:>2}: {relative:.2e} {cosine:.8}");
        assert!(
            relative < 1e-4,
            "layer {layer}: streams {relative:.2e} from the reference's"
        );
    }

    // Then past where the indexer selects, by groups rotated as an image's rows are: rotated
    // as text is, half these positions are 6e-4 away or more, and right, 2e-5.
    let (long, names) = texts(&dir).pop().unwrap();
    let index = index(&dir);
    let full = &index["texts"].as_array().unwrap().last().unwrap()["full"];
    let number = |key: &str| full[key].as_u64().unwrap() as usize;
    let (layer, tokens) = (number("layer"), number("tokens"));
    let theirs = floats(&dir.join(full["file"].as_str().unwrap()));
    let width = theirs.len() / tokens;
    let whole = inputs(&long, &names, &all, &embeddings);
    assert!(whole.len() > 2051 + tokens);
    let ours = lm.layer_streams(&whole).unwrap().swap_remove(layer);
    let ours = &ours[ours.len() - theirs.len()..];
    let positions = ours.chunks_exact(width).zip(theirs.chunks_exact(width));
    let mut off: Vec<f64> = positions.map(|(a, b)| apart(&[a.into()], &[b.into()]).0).collect();
    off.sort_by(f64::total_cmp);
    let median = off[off.len() / 2];
    eprintln!("the last {tokens} positions after layer {layer}: {median:.2e} at the median");
    assert!(median < 5e-5, "layer {layer}, past the indexer: {median:.2e}");

    // Over an image of 550 rows the model is not its own reference: moved by a millionth, a
    // row goes to another expert, and the rows after follow (docs/decisions.md). The long text
    // is held to near what transformers then measures against itself (0.949 and 0.025).
    for (name, m) in measured(&mut lm, &dir, &all, &embeddings) {
        let (top1, kl) = if name == "long" { (0.92, 0.06) } else { (0.98, 0.01) };
        assert!(m.top1() >= top1, "{name}: top-1 agreement {:.3}", m.top1());
        assert!(m.mean_kl() <= kl, "{name}: mean KL {:.4}", m.mean_kl());
    }
}

/// As an application runs it: the decoder at 8 bits.
#[test]
fn distributions_with_images_at_8_bits_on_the_gpu_follow_the_references() {
    let Some((model, dir)) = data() else {
        return;
    };
    let all = shown(&dir);
    let mut vision = Qwen4MlxVision::load(&model).unwrap();
    let embeddings: Vec<_> = all.iter().map(|s| s.encoded(&mut vision)).collect();
    let weights = Weights::Quantized {
        bits: 8,
        group_size: 64,
    };
    let mut lm = decoder(&model, weights);
    let mut whole = Measures::default();
    for (_, m) in measured(&mut lm, &dir, &all, &embeddings) {
        whole += &m;
    }
    assert!(whole.top1() >= 0.82, "top-1 agreement {:.3}", whole.top1());
    assert!(whole.mean_kl() <= 0.2, "mean KL {:.4}", whole.mean_kl());

    // An embedding that does not say its place is refused.
    let row = all[0].embeddings[0].clone();
    assert!(lm.prefill_inputs(&[Input::Embedding(row, None)]).is_err());
}
