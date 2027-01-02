//! Measure the complete synchronous DA2 path at two source resolutions with a 630×350 grid.
#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_mlx::{Device, dtype, peak_memory, reset_peak_memory};
    use barz_track::{Rgb8, da2::Da2};
    use std::{path::PathBuf, time::Instant};
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().expect("path to da2-small"));
    let fixtures = PathBuf::from(args.next().expect("path to da2-reference"));
    let precision = args.next().expect("mixed or float32");
    let dt = match precision.as_str() {
        "mixed" => dtype::MLX_FLOAT16,
        "float32" => dtype::MLX_FLOAT32,
        _ => panic!("use mixed or float32"),
    };
    let pixels = std::fs::read(fixtures.join("large/rgb")).unwrap();
    // Take the upper left 640×360 crop of the tiled public photograph.
    let crop: Vec<_> = pixels
        .as_chunks::<5760>()
        .0
        .iter()
        .take(360)
        .flat_map(|row| row[..640 * 3].iter().copied())
        .collect();
    let full = Rgb8 {
        width: 1920,
        height: 1080,
        pixels: &pixels,
    };
    let small = Rgb8 {
        width: 640,
        height: 360,
        pixels: &crop,
    };
    // Compare the two PyTorch profiles after identical output resizing. This isolates
    // the profile choice from both MLX precision and output resolution.
    let read = |name: &str| {
        let bytes = std::fs::read(fixtures.join("large").join(name)).unwrap();
        assert_eq!(bytes.len(), 1920 * 1080 * 4);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v) as f64)
            .collect::<Vec<_>>()
    };
    let official = read("official");
    let fitted = read("predict");
    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (a, b) = (avg(&official), avg(&fitted));
    let (mut xy, mut xx, mut yy, mut mae) = (0., 0., 0., 0.);
    for (&x, &y) in official.iter().zip(&fitted) {
        xy += (x - a) * (y - b);
        xx += (x - a).powi(2);
        yy += (y - b).powi(2);
        mae += (x - y).abs();
    }
    let range = official.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - official.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "profile comparison: correlation {:.6}, raw MAE {:.4}% of official range",
        xy / (xx * yy).sqrt(),
        100. * mae / (range * official.len() as f64)
    );
    for rgb in [small, full] {
        reset_peak_memory();
        let start = Instant::now();
        let m = Da2::load(&model, Device::Gpu, dt).unwrap();
        let load = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        let first = m.predict(rgb).unwrap();
        let cold = start.elapsed().as_secs_f64() * 1000.;
        let mut times = Vec::new();
        let mut drift = 0f32;
        for i in 0..44 {
            let start = Instant::now();
            let output = m.predict(rgb).unwrap();
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            if i >= 4 {
                times.push(elapsed);
            }
            for (a, b) in first.inverse_depth.iter().zip(output.inverse_depth) {
                drift = drift.max((a - b).abs());
            }
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{}x{} {precision} load {load:.2} ms first {cold:.2} ms p50 {:.2} ms p95 {:.2} ms MLX peak {:.1} MiB max repeat delta {drift:e}",
            rgb.width,
            rgb.height,
            (times[19] + times[20]) / 2.,
            times[37],
            peak_memory() as f64 / 1048576.
        );
    }
}
#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("requires macOS and --features mlx")
}
