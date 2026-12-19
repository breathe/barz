//! Qwen4's vision models from its published bundle: a test image becomes a row of the
//! decoder's width for each of its squares, nearly the same on the GPU as on the CPU, and
//! a smaller allowance of tokens gives fewer.
//!
//! barz has no float reference for Qwen4, so this does not say the rows are right: that the
//! model sees the image is shown where it answers about one (barz-agent's
//! `tests/qwen4_agent.rs`).
//!
//! The bundle and the images are test data of the checks' shell only (flake.nix, `testEnv`);
//! a plain `cargo test` skips these.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::bundle::VisionOptions;
use barz_gen::image::Rgb8;
use barz_gen::models::qwen4::image::{SIDE, preprocess};
use barz_gen::models::qwen4::vision::{Qwen4Vision, present};
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use std::path::Path;
use std::sync::Arc;

fn absent() -> bool {
    let absent = ["BARZ_QWEN4_BUNDLE", "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"]
        .iter()
        .any(|var| std::env::var_os(var).is_none());
    if absent {
        eprintln!("skipped: the bundle and the images are only in the checks' shell (`provable run <check>`)");
    }
    absent
}

fn load(accelerators: Accelerators) -> Qwen4Vision {
    let dir = barz_testing::data_path("BARZ_QWEN4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    assert!(present(&bundle));
    let mut options = VisionOptions {
        accelerators,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Error),
            ..EnvironmentOptions::default()
        },
        ..VisionOptions::default()
    };
    options.cpu.num_threads = Some(8);
    Qwen4Vision::load(&bundle, options).unwrap()
}

fn decode_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    assert_eq!(frame.color_type, png::ColorType::Rgb);
    let bytes = buffer[..frame.buffer_size()].to_vec();
    (frame.width as usize, frame.height as usize, bytes)
}

fn coffee(vision: &mut Qwen4Vision, tokens: usize) -> Vec<Arc<[f32]>> {
    let dir = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA");
    let (width, height, pixels) = decode_rgb(&dir.join("images/coffee.png"));
    let image = Rgb8 {
        width,
        height,
        pixels: &pixels,
    };
    let squares = preprocess(image, tokens).unwrap();
    eprintln!(
        "{width}×{height} at {tokens} tokens: {}×{}, {} squares",
        squares.width,
        squares.height,
        squares.tokens()
    );
    assert_eq!(squares.tokens(), (squares.width / SIDE) * (squares.height / SIDE));
    assert!(squares.tokens() <= tokens);
    let start = std::time::Instant::now();
    let rows = vision
        .encode([&squares.squares, &squares.squares], &squares.positions)
        .unwrap();
    eprintln!("encoded in {:?}", start.elapsed());
    assert_eq!(rows.len(), squares.tokens());
    rows
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>();
    dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
}

#[test]
fn an_image_is_a_row_for_each_square_and_the_same_again() {
    if absent() {
        return;
    }
    let mut vision = load(Accelerators::CPU);
    assert_eq!(vision.capacity(), 576);
    let rows = coffee(&mut vision, 576);
    assert!(rows.len() > 400, "{} rows", rows.len());
    for row in &rows {
        assert_eq!(row.len(), 2048);
        assert!(row.iter().all(|v| v.is_finite()));
    }
    // Rows are the image's, not one row over: its squares differ.
    let apart = rows.windows(2).filter(|w| cosine(&w[0], &w[1]) < 0.999).count();
    assert!(apart > rows.len() / 2, "{apart} of {} neighbours differ", rows.len());
    // A smaller image is run in the same encoder, the rest of its squares padding: after a
    // larger one too, it is what it is alone.
    let small = coffee(&mut vision, 64);
    assert!(small.len() <= 64 && small.len() > 32, "{} rows", small.len());
    let mut fresh = load(Accelerators::CPU);
    assert_eq!(coffee(&mut fresh, 64), small);
    // And an image encoded twice is the same rows.
    assert_eq!(coffee(&mut vision, 576), rows);
}

#[test]
fn the_gpu_gives_the_rows_the_cpu_does() {
    if absent() || !barz_testing::gpu_present() {
        return;
    }
    let cpu = coffee(&mut load(Accelerators::CPU), 280);
    let gpu = barz_testing::on_gpu_hardware(|| coffee(&mut load(Accelerators::GPU), 280));
    assert_eq!(cpu.len(), gpu.len());
    let mut cosines: Vec<f64> = cpu.iter().zip(&gpu).map(|(c, g)| cosine(c, g)).collect();
    cosines.sort_by(f64::total_cmp);
    let mean = cosines.iter().sum::<f64>() / cosines.len() as f64;
    eprintln!(
        "cosines of a row between the CPU and the GPU: least {}, a tenth below {}, median {}, mean {mean}",
        cosines[0],
        cosines[cosines.len() / 10],
        cosines[cosines.len() / 2]
    );
    let norm = |rows: &[Arc<[f32]>]| {
        rows.iter()
            .map(|r| r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt())
            .sum::<f64>()
            / rows.len() as f64
    };
    eprintln!("a row's length: {} on the CPU, {} on the GPU", norm(&cpu), norm(&gpu));
    // Not the same: the encoder's weights are int8, which the CPU's kernels multiply as
    // integers, quantizing what they multiply by, and the GPU as the floats they stand
    // for. On the M5 the median row's cosine is 0.996, the mean 0.989, the least 0.83, and
    // the model says the same of the image from either (barz-agent's tests). The bound
    // here is that it gets no worse.
    assert!(
        cosines[cosines.len() / 2] > 0.99 && mean > 0.98 && cosines[0] > 0.75,
        "{cosines:?}"
    );
}
