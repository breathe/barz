//! Whether LiftFeat on the CPU gives the same outputs with more threads, and from one run
//! to the next: for each thread count, the network run several times on the reference's two
//! photographs, compared with its own first run, with one thread's outputs and with
//! PyTorch's, and the boxes followed from each run.
//!
//!   cargo run --release -p barz-track --example liftfeat_threads -- [THREADS ...]
//!
//! Needs BARZ_LIFTFEAT_TESTDATA (`tests.barz-track.liftfeat` is given it).

use barz_infer::litert::LiteRt;
use barz_infer::{LoadedModel, Tensor};
use barz_litert::{CompileOptions, CpuOptions};
use barz_track::{Features, Rect, Settings, Tracker};
use std::path::Path;

const HEIGHT: usize = 480;
const WIDTH: usize = 640;
const CHANNELS: usize = 64;
const RUNS: usize = 8;

fn read_f32s(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

fn far(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// The heatmap and the descriptor grid for one image.
type Outputs = (Vec<f32>, Vec<f32>);
/// Each box followed: its corners, or None where it was not found.
type Boxes = Vec<Option<[f64; 4]>>;

fn main() {
    let dir = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA");
    let threads: Vec<u32> = match std::env::args()
        .skip(1)
        .map(|arg| arg.parse().unwrap())
        .collect::<Vec<_>>()
    {
        given if given.is_empty() => vec![1, 2, 4, 8],
        given => given,
    };
    let runtime = LiteRt::new().unwrap();
    let images: Vec<Vec<f32>> = ["ref", "live"]
        .iter()
        .map(|name| read_f32s(&dir.join(format!("{name}_input.f32"))))
        .collect();
    let torch: Vec<Outputs> = ["ref", "live"]
        .iter()
        .map(|name| {
            (
                read_f32s(&dir.join(format!("{name}_torch_heatmap.f32"))),
                read_f32s(&dir.join(format!("{name}_torch_descriptors.f32"))),
            )
        })
        .collect();
    let settings = Settings::default();
    let boxes = [
        Rect {
            x0: 100.0,
            y0: 100.0,
            x1: 300.0,
            y1: 300.0,
        },
        Rect {
            x0: 350.0,
            y0: 150.0,
            x1: 560.0,
            y1: 400.0,
        },
        Rect {
            x0: 0.0,
            y0: 400.0,
            x1: 60.0,
            y1: 470.0,
        },
    ];
    // The boxes a pair of outputs gives, as numbers that are equal only when the boxes are.
    let followed = |outputs: &[Outputs]| -> Vec<Option<[f64; 4]>> {
        let features: Vec<Features> = outputs
            .iter()
            .map(|(heat, grid)| Features::of(heat, grid, CHANNELS, HEIGHT, WIDTH, &settings))
            .collect();
        Tracker::new(features[0].clone(), settings)
            .follow(&features[1], &boxes)
            .into_iter()
            .map(|found| found.map(|found| [found.rect.x0, found.rect.y0, found.rect.x1, found.rect.y1]))
            .collect()
    };

    let mut one: Option<(Vec<Outputs>, Boxes)> = None;
    for count in threads {
        let mut model: Box<dyn LoadedModel> = runtime
            .load_with(
                &dir.join("liftfeat_480x640.tflite"),
                &CompileOptions {
                    cpu: CpuOptions {
                        num_threads: Some(count),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap();
        let signature = model.info().signatures[0].clone();
        let at = |shape: [usize; 4]| {
            let wanted: Vec<Option<usize>> = shape.iter().map(|d| Some(*d)).collect();
            signature.outputs.iter().position(|spec| spec.shape == wanted).unwrap()
        };
        let (grid_at, heat_at) = (at([1, CHANNELS, HEIGHT / 8, WIDTH / 8]), at([1, 1, HEIGHT, WIDTH]));
        let mut run = |image: &[f32]| -> Outputs {
            let out = model
                .run(0, &[Tensor::new(vec![1, 3, HEIGHT, WIDTH], image.to_vec()).unwrap()])
                .unwrap();
            (
                out[heat_at].as_slice::<f32>().unwrap().to_vec(),
                out[grid_at].as_slice::<f32>().unwrap().to_vec(),
            )
        };
        let first: Vec<Outputs> = images.iter().map(|image| run(image)).collect();
        let first_boxes = followed(&first);
        // Across runs: the largest difference from this count's own first run, how many of
        // the later runs were not bit for bit the same, and how many gave other boxes.
        let (mut across, mut differing, mut other_boxes) = (0.0f32, 0, 0);
        for _ in 1..RUNS {
            let again: Vec<Outputs> = images.iter().map(|image| run(image)).collect();
            let apart = first
                .iter()
                .zip(&again)
                .map(|(a, b)| far(&a.0, &b.0).max(far(&a.1, &b.1)))
                .fold(0.0, f32::max);
            across = across.max(apart);
            differing += usize::from(first != again);
            other_boxes += usize::from(followed(&again) != first_boxes);
        }
        let from_torch = first
            .iter()
            .zip(&torch)
            .map(|(a, b)| far(&a.0, &b.0).max(far(&a.1, &b.1)))
            .fold(0.0, f32::max);
        let (from_one, boxes_as_one) = match &one {
            None => (0.0, true),
            Some((outputs, boxes)) => (
                first
                    .iter()
                    .zip(outputs)
                    .map(|(a, b)| far(&a.0, &b.0).max(far(&a.1, &b.1)))
                    .fold(0.0, f32::max),
                *boxes == first_boxes,
            ),
        };
        println!(
            "{count} threads: {differing} of {} later runs differ from the first (by at most {across:e}), {other_boxes} give other boxes; \
             from one thread's {from_one:e}, boxes {}; from PyTorch's {from_torch:e}",
            RUNS - 1,
            if boxes_as_one { "the same" } else { "OTHER" },
        );
        if one.is_none() {
            one = Some((first, first_boxes));
        }
    }
}
