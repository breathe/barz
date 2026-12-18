//! LiftFeat converted to LiteRT (models/converters/liftfeat), run by barz-infer on two real
//! photographs, and its outputs followed through barz-track: the network against PyTorch's
//! outputs for the same images, and the boxes against where the reference put them from
//! PyTorch's outputs.
//!
//! Not on aarch64-linux: Google publishes no converter wheels for it, so the flake has no
//! converted model there.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_infer::litert::LiteRt;
use barz_infer::{Device, Runtime, Tensor};
use barz_litert::{Accelerators, CompileOptions, GpuOptions, GpuPrecision};
use barz_track::{By, Features, Rect, Settings, Tracker};
use std::path::PathBuf;

const HEIGHT: usize = 480;
const WIDTH: usize = 640;
const CHANNELS: usize = 64;

/// Whether this test's data is absent: the checks' shell sets it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips the test, saying
/// so; `provable prove` always runs it.
fn absent() -> bool {
    let absent = std::env::var_os("BARZ_LIFTFEAT_TESTDATA").is_none();
    if absent {
        eprintln!(
            "skipped: BARZ_LIFTFEAT_TESTDATA is set only in the checks' shell (`provable run <check>` runs this there)"
        );
    }
    absent
}

fn testdata() -> PathBuf {
    // A leading `~/` is the app's own container on an iOS device.
    barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA")
}

fn read_f32s(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(testdata().join(name)).unwrap();
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "{name} is not a whole number of float32s");
    words.iter().map(|w| f32::from_le_bytes(*w)).collect()
}

/// What was measured of one run: how far the network was from PyTorch, and how far each box
/// landed from the reference's.
#[derive(Debug)]
struct Measured {
    descriptors: f32,
    heatmap: f32,
    boxes: Vec<(f64, By, usize)>,
}

/// Runs the converted network on both photographs on `device`, and follows the reference's
/// boxes from the first to the second.
fn measure(device: Device) -> Measured {
    let path = testdata().join("liftfeat_480x640.tflite");
    let runtime = LiteRt::new().unwrap();
    let mut model = match device {
        Device::Cpu => runtime.load(&path, device).unwrap(),
        // In full precision: a keypoint is a probability over a threshold, and in LiteRT's
        // default on Metal, half precision, the heatmap is 0.13 from PyTorch's at its worst
        // and a box lands 7 pixels off (measured on an M5).
        Device::Gpu => runtime
            .load_with(
                &path,
                &CompileOptions {
                    accelerators: Accelerators::GPU | Accelerators::CPU,
                    gpu: GpuOptions {
                        precision: Some(GpuPrecision::Fp32),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap(),
    };
    let signature = model.info().signatures[0].clone();
    assert_eq!(signature.inputs.len(), 1, "{signature:?}");
    assert_eq!(
        signature.inputs[0].shape,
        [Some(1), Some(3), Some(HEIGHT), Some(WIDTH)],
        "{signature:?}"
    );
    // The two outputs, told apart by their shapes: a descriptor a cell, a probability a pixel.
    let output = |shape: [usize; 4]| {
        let wanted: Vec<Option<usize>> = shape.iter().map(|d| Some(*d)).collect();
        signature
            .outputs
            .iter()
            .position(|spec| spec.shape == wanted)
            .unwrap_or_else(|| panic!("no output of shape {shape:?}: {signature:?}"))
    };
    let descriptors_at = output([1, CHANNELS, HEIGHT / 8, WIDTH / 8]);
    let heatmap_at = output([1, 1, HEIGHT, WIDTH]);

    let settings = Settings::default();
    let (mut worst_descriptors, mut worst_heatmap) = (0.0f32, 0.0f32);
    let mut features = |name: &str| {
        let input = Tensor::new(vec![1, 3, HEIGHT, WIDTH], read_f32s(&format!("{name}_input.f32"))).unwrap();
        let out = model.run(0, &[input]).unwrap();
        let grid = out[descriptors_at].as_slice::<f32>().unwrap();
        let heat = out[heatmap_at].as_slice::<f32>().unwrap();
        let far = |got: &[f32], expected: &[f32]| {
            assert_eq!(got.len(), expected.len());
            got.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
        };
        worst_descriptors = worst_descriptors.max(far(grid, &read_f32s(&format!("{name}_torch_descriptors.f32"))));
        worst_heatmap = worst_heatmap.max(far(heat, &read_f32s(&format!("{name}_torch_heatmap.f32"))));
        Features::of(heat, grid, CHANNELS, HEIGHT, WIDTH, &settings)
    };
    let (reference, live) = (features("ref"), features("live"));

    // Each line: the box given, the box the reference found, how many matches agreed, and
    // by whose ("its" own or "the" whole image's).
    let listed = std::fs::read_to_string(testdata().join("boxes.txt")).unwrap();
    let rows: Vec<Vec<f64>> = listed
        .lines()
        .map(|line| {
            line.split_whitespace()
                .take(8)
                .map(|word| word.parse().unwrap())
                .collect()
        })
        .collect();
    let given: Vec<Rect> = rows
        .iter()
        .map(|row| Rect {
            x0: row[0],
            y0: row[1],
            x1: row[2],
            y1: row[3],
        })
        .collect();
    let followed = Tracker::new(reference, settings).follow(&live, &given);
    let boxes = rows
        .iter()
        .zip(followed)
        .map(|(row, found)| {
            let found = found.unwrap_or_else(|| panic!("lost on {device:?}: {row:?}"));
            let got = [found.rect.x0, found.rect.y0, found.rect.x1, found.rect.y1];
            let far = got
                .iter()
                .zip(&row[4..8])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            (far, found.by, found.agreed)
        })
        .collect();
    let measured = Measured {
        descriptors: worst_descriptors,
        heatmap: worst_heatmap,
        boxes,
    };
    eprintln!("{device:?}: {measured:?}");
    measured
}

/// On the CPU the converted network is PyTorch's to within rounding, and every box lands
/// where the reference put it, by the same matches.
#[test]
fn liftfeat_follows_boxes_as_pytorch_does_on_the_cpu() {
    if absent() {
        return;
    }
    let measured = measure(Device::Cpu);
    assert!(measured.descriptors <= 1e-3, "{measured:?}");
    assert!(measured.heatmap <= 1e-3, "{measured:?}");
    let by: Vec<By> = measured.boxes.iter().map(|found| found.1).collect();
    assert_eq!(by, [By::Own, By::Own, By::Whole], "{measured:?}");
    for (far, _, agreed) in &measured.boxes {
        assert!(*far <= 1.0 && *agreed >= 20, "{measured:?}");
    }
}

/// On the GPU in full precision it is the same: PyTorch's to within rounding, and every box
/// where the reference put it.
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux"))]
#[test]
fn liftfeat_follows_boxes_as_pytorch_does_on_the_gpu() {
    if absent() {
        return;
    }
    if !barz_testing::gpu_present() {
        return;
    }
    let measured = barz_testing::on_gpu_hardware(|| measure(Device::Gpu));
    assert!(measured.descriptors <= 1e-3, "{measured:?}");
    assert!(measured.heatmap <= 1e-3, "{measured:?}");
    let by: Vec<By> = measured.boxes.iter().map(|found| found.1).collect();
    assert_eq!(by, [By::Own, By::Own, By::Whole], "{measured:?}");
    for (far, _, agreed) in &measured.boxes {
        assert!(*far <= 1.0 && *agreed >= 20, "{measured:?}");
    }
}
