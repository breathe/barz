//! How long each step of following boxes takes, on one device, in one process: the
//! converted LiftFeat network run by barz-infer on the reference's two photographs, then
//! barz-track's steps over its outputs.
//!
//!   cargo run --release -p barz-track --example liftfeat_bench -- cpu|cpuN|gpu|gpu16
//!
//! `gpu` asks for full precision, as the tests do; `gpu16` is LiteRT's default on Metal,
//! half. Needs BARZ_LIFTFEAT_TESTDATA (`tests.barz-track.liftfeat` is given it). Each time is the median
//! of the runs after the first, which pays for compiling and for buffers made once.

use barz_infer::litert::LiteRt;
use barz_infer::{Device, LoadedModel, Runtime, Tensor};
use barz_litert::{Accelerators, CompileOptions, CpuOptions, GpuOptions, GpuPrecision};
use barz_track::{Features, Rect, Settings, Tracker};
use std::path::{Path, PathBuf};
use std::time::Instant;

const HEIGHT: usize = 480;
const WIDTH: usize = 640;
const CHANNELS: usize = 64;
const RUNS: usize = 30;

fn read_f32s(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

/// The median of `times`, in milliseconds.
fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[times.len() / 2] * 1000.0
}

/// `step` run RUNS times after once: the median, and what the last run gave.
fn timed<T>(mut step: impl FnMut() -> T) -> (f64, T) {
    let mut last = step();
    let mut times = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let began = Instant::now();
        last = step();
        times.push(began.elapsed().as_secs_f64());
    }
    (median(times), last)
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    // That check is given it; a leading `~/` is the app's own container on an iOS device.
    let dir: PathBuf = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA");
    let path = dir.join("liftfeat_480x640.tflite");
    let runtime = LiteRt::new().unwrap();
    let gpu = |precision| CompileOptions {
        accelerators: Accelerators::GPU | Accelerators::CPU,
        gpu: GpuOptions {
            precision,
            ..Default::default()
        },
        ..Default::default()
    };
    let began = Instant::now();
    let mut model: Box<dyn LoadedModel> = match which.as_str() {
        "cpu" => runtime.load(&path, Device::Cpu).unwrap(),
        "gpu" => runtime.load_with(&path, &gpu(Some(GpuPrecision::Fp32))).unwrap(),
        "gpu16" => runtime.load_with(&path, &gpu(None)).unwrap(),
        // The CPU with a number of threads: `cpu4`, `cpu8`. Plain `cpu` is LiteRT's default.
        threads if threads.starts_with("cpu") => runtime
            .load_with(
                &path,
                &CompileOptions {
                    cpu: CpuOptions {
                        num_threads: Some(threads[3..].parse().expect("cpuN: a number of threads")),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap(),
        other => panic!("{other:?}: cpu, cpuN, gpu or gpu16"),
    };
    let loaded = began.elapsed().as_secs_f64() * 1000.0;

    let signature = model.info().signatures[0].clone();
    let output = |shape: [usize; 4]| {
        let wanted: Vec<Option<usize>> = shape.iter().map(|d| Some(*d)).collect();
        signature.outputs.iter().position(|spec| spec.shape == wanted).unwrap()
    };
    let (descriptors_at, heatmap_at) = (
        output([1, CHANNELS, HEIGHT / 8, WIDTH / 8]),
        output([1, 1, HEIGHT, WIDTH]),
    );
    let input = |name: &str| read_f32s(&dir.join(format!("{name}_input.f32")));
    let (reference_image, live_image) = (input("ref"), input("live"));
    let settings = Settings::default();

    let mut run = |image: &[f32]| {
        let tensor = Tensor::new(vec![1, 3, HEIGHT, WIDTH], image.to_vec()).unwrap();
        let out = model.run(0, &[tensor]).unwrap();
        (
            out[heatmap_at].as_slice::<f32>().unwrap().to_vec(),
            out[descriptors_at].as_slice::<f32>().unwrap().to_vec(),
        )
    };
    // The reference image is run once, when it is captured; every frame after is the rest.
    let (heat, grid) = run(&reference_image);
    let reference = Features::of(&heat, &grid, CHANNELS, HEIGHT, WIDTH, &settings);
    let tracker = Tracker::new(reference, settings);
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

    let (network, (heat, grid)) = timed(|| run(&live_image));
    let (features, live) = timed(|| Features::of(&heat, &grid, CHANNELS, HEIGHT, WIDTH, &settings));
    let (follow, followed) = timed(|| tracker.follow(&live, &boxes));
    let frame = network + features + follow;
    let found = followed.iter().filter(|found| found.is_some()).count();
    println!(
        "{which}: load and compile {loaded:.0} ms; a frame {frame:.1} ms ({:.0} a second): the network {network:.1}, \
         keypoints and descriptors {features:.1}, matching and {} boxes {follow:.1} ({found} found, {} keypoints)",
        1000.0 / frame,
        boxes.len(),
        live.points.len(),
    );
}
