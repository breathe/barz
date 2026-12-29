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
use barz_testing::absent;
use barz_track::dense::{DenseTemplate, prepare_centered_grid};
use barz_track::liftfeat::{ImageTracker, Lie, LiftFeat};
use barz_track::{By, Features, Rect, Settings, Tracker};
use std::path::PathBuf;

const HEIGHT: usize = 480;
const WIDTH: usize = 640;
const CHANNELS: usize = 64;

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
    if absent("BARZ_LIFTFEAT_TESTDATA") {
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
    if absent("BARZ_LIFTFEAT_TESTDATA") {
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

fn chw_to_rgb(chw: &[f32]) -> Vec<u8> {
    let plane = HEIGHT * WIDTH;
    let mut rgb = vec![0u8; plane * 3];
    for i in 0..plane {
        rgb[i * 3] = (chw[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb[i * 3 + 1] = (chw[plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb[i * 3 + 2] = (chw[2 * plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    rgb
}

fn shift_rgb(rgb: &[u8], w: usize, h: usize, dx: isize, dy: isize) -> Vec<u8> {
    let mut out = vec![0u8; rgb.len()];
    for y in 0..h {
        let sy = (y as isize - dy).clamp(0, h as isize - 1) as usize;
        for x in 0..w {
            let sx = (x as isize - dx).clamp(0, w as isize - 1) as usize;
            out[(y * w + x) * 3..][..3].copy_from_slice(&rgb[(sy * w + sx) * 3..][..3]);
        }
    }
    out
}

fn check_image_tracker_dense(on_gpu: bool) {
    let path = testdata().join("liftfeat_480x640.tflite");
    let ref_rgb = chw_to_rgb(&read_f32s("ref_input.f32"));
    let live_rgb = chw_to_rgb(&read_f32s("live_input.f32"));
    let listed = std::fs::read_to_string(testdata().join("boxes.txt")).unwrap();
    let rows: Vec<Vec<f64>> = listed
        .lines()
        .map(|l| l.split_whitespace().take(8).map(|w| w.parse().unwrap()).collect())
        .collect();
    let lie = Lie::of(WIDTH, HEIGHT);
    let to_norm = |r: &[f64]| {
        let (x0, y0) = lie.out_of_net(r[0], r[1]);
        let (x1, y1) = lie.out_of_net(r[2], r[3]);
        Rect { x0, y0, x1, y1 }
    };
    let given_norm: Vec<Rect> = rows.iter().map(|r| to_norm(&r[0..4])).collect();
    let exp_norm: Vec<Rect> = rows.iter().map(|r| to_norm(&r[4..8])).collect();

    let mut tracker = ImageTracker::load(&path, on_gpu).unwrap();
    tracker.reference(&ref_rgb, WIDTH, HEIGHT).unwrap();
    let frame = tracker.follow(&live_rgb, WIDTH, HEIGHT, &given_norm).unwrap();

    // Boxes 0 & 1 (Basilica facade) stay By::Own within <= 1 px; box 2 (absent day-2 tourist) is dropped.
    for i in 0..2 {
        let found = frame.boxes[i].as_ref().unwrap_or_else(|| panic!("box {i} lost"));
        assert_eq!(found.by, By::Own, "box {i}: {found:?}");
        assert!(found.agreed >= 20, "box {i}: {found:?}");
        let err_px = ((found.rect.x0 - exp_norm[i].x0).abs() * (WIDTH - 1) as f64)
            .max((found.rect.x1 - exp_norm[i].x1).abs() * (WIDTH - 1) as f64)
            .max((found.rect.y0 - exp_norm[i].y0).abs() * (HEIGHT - 1) as f64)
            .max((found.rect.y1 - exp_norm[i].y1).abs() * (HEIGHT - 1) as f64);
        assert!(err_px <= 1.0, "box {i} Own err={err_px:.3}px");
    }
    assert!(
        frame.boxes[2].is_none(),
        "absent day-2 box 2 must be dropped, got {:?}",
        frame.boxes[2]
    );

    // Dense localization center error <= 2.0 px on boxes 0 and 1.
    let mut lf = LiftFeat::load(&path, on_gpu).unwrap();
    let (ref_f, ref_g, _) = lf.features_with_grid(&ref_rgb, WIDTH, HEIGHT, lie).unwrap();
    let (live_f, live_g, _) = lf.features_with_grid(&live_rgb, WIDTH, HEIGHT, lie).unwrap();
    let ref_c = prepare_centered_grid(&ref_g);
    let live_c = prepare_centered_grid(&live_g);
    let (_, whole) = Tracker::new(ref_f, Settings::default()).follow_own_and_whole(&live_f, &[]);
    for (i, row) in rows.iter().take(2).enumerate() {
        let r = Rect {
            x0: row[0],
            y0: row[1],
            x1: row[2],
            y1: row[3],
        };
        let hit = DenseTemplate::build(&ref_c, r).search(&live_c, r, whole);
        let hx = 0.5 * (hit.rect.x0 + hit.rect.x1);
        let hy = 0.5 * (hit.rect.y0 + hit.rect.y1);
        let ex = 0.5 * (row[4] + row[6]);
        let ey = 0.5 * (row[5] + row[7]);
        let cerr = (hx - ex).hypot(hy - ey);
        assert!(cerr <= 2.0, "box {i} dense center err={cerr:.3}px > 2.0px");
    }

    // A shifted + softly defocused copy of `ref` drops keypoint matches inside the small
    // `box 2` below 6 so it falls back to `By::Dense` (`agreed == 0`) near the shifted center;
    // a blank frame drops it.
    let shifted_sharp = shift_rgb(&ref_rgb, WIDTH, HEIGHT, 24, 16);
    let mut shifted = vec![0u8; shifted_sharp.len()];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let mut acc = [0u32; 3];
            let mut cnt = 0u32;
            for dy in -3isize..=3 {
                let yy = (y as isize + dy).clamp(0, HEIGHT as isize - 1) as usize;
                for dx in -3isize..=3 {
                    let xx = (x as isize + dx).clamp(0, WIDTH as isize - 1) as usize;
                    let off = (yy * WIDTH + xx) * 3;
                    for c in 0..3 {
                        acc[c] += shifted_sharp[off + c] as u32;
                    }
                    cnt += 1;
                }
            }
            let dst = (y * WIDTH + x) * 3;
            for c in 0..3 {
                shifted[dst + c] = (acc[c] / cnt) as u8;
            }
        }
    }
    let low_kp_box = given_norm[2];
    let shifted_frame = tracker.follow(&shifted, WIDTH, HEIGHT, &[low_kp_box]).unwrap();
    let dense = shifted_frame.boxes[0]
        .as_ref()
        .expect("low-keypoint box on shifted same scene should match via dense");
    assert_eq!(dense.by, By::Dense, "{dense:?}");
    assert_eq!(dense.agreed, 0, "{dense:?}");
    let dx = 24.0 / (WIDTH - 1) as f64;
    let dy = 16.0 / (HEIGHT - 1) as f64;
    let cx = 0.5 * (dense.rect.x0 + dense.rect.x1);
    let cy = 0.5 * (dense.rect.y0 + dense.rect.y1);
    let want_cx = 0.5 * (low_kp_box.x0 + low_kp_box.x1) + dx;
    let want_cy = 0.5 * (low_kp_box.y0 + low_kp_box.y1) + dy;
    assert!(
        (cx - want_cx).abs() * (WIDTH - 1) as f64 <= 6.0 && (cy - want_cy).abs() * (HEIGHT - 1) as f64 <= 6.0,
        "dense shifted box landed far from expected: got=({cx:.3},{cy:.3}) want=({want_cx:.3},{want_cy:.3})"
    );
    let blank = vec![128u8; WIDTH * HEIGHT * 3];
    let blank_frame = tracker.follow(&blank, WIDTH, HEIGHT, &[low_kp_box]).unwrap();
    assert!(blank_frame.boxes[0].is_none(), "blank frame must drop box");

    // Degenerate edge, zero-size, and sub-cell boxes must not panic.
    let edge_boxes = [
        Rect {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
        },
        Rect {
            x0: 1.0,
            y0: 1.0,
            x1: 1.0,
            y1: 1.0,
        },
        Rect {
            x0: 0.0,
            y0: 0.5,
            x1: 2.0 / 639.0,
            y1: 0.5 + 2.0 / 479.0,
        },
    ];
    let edge_frame = tracker.follow(&shifted, WIDTH, HEIGHT, &edge_boxes).unwrap();
    assert_eq!(edge_frame.boxes.len(), edge_boxes.len());

    // Taking a new reference photo clears cached templates.
    tracker.reference(&live_rgb, WIDTH, HEIGHT).unwrap();
    let live_shifted = shift_rgb(&live_rgb, WIDTH, HEIGHT, 24, 16);
    let after_ref = tracker.follow(&live_shifted, WIDTH, HEIGHT, &[given_norm[0]]).unwrap();
    assert!(after_ref.boxes[0].is_some());
}

#[test]
fn image_tracker_replaces_whole_with_dense_and_drops_absent_box_on_the_cpu() {
    if absent("BARZ_LIFTFEAT_TESTDATA") {
        return;
    }
    check_image_tracker_dense(false);
}

#[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux"))]
#[test]
fn image_tracker_replaces_whole_with_dense_and_drops_absent_box_on_the_gpu() {
    if absent("BARZ_LIFTFEAT_TESTDATA") {
        return;
    }
    if !barz_testing::gpu_present() {
        return;
    }
    barz_testing::on_gpu_hardware(|| check_image_tracker_dense(true));
}
