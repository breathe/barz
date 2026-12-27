//! Measure the complete synchronous DA2 path on the public reference's 630×350 frame.
#[cfg(all(feature = "mlx", target_os = "macos"))]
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
    // A 640×360 crop of the tiled public photograph matches the live worker packet.
    let crop: Vec<_> = pixels
        .as_chunks::<5760>()
        .0
        .iter()
        .take(360)
        .flat_map(|row| row[..640 * 3].iter().copied())
        .collect();
    let rgb = Rgb8 {
        width: 640,
        height: 360,
        pixels: &crop,
    };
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
        "{precision} load {load:.2} ms first {cold:.2} ms p50 {:.2} ms p95 {:.2} ms MLX peak {:.1} MiB max repeat delta {drift:e}",
        (times[19] + times[20]) / 2.,
        times[37],
        peak_memory() as f64 / 1048576.
    );
}
#[cfg(not(all(feature = "mlx", target_os = "macos")))]
fn main() {
    eprintln!("requires macOS and --features mlx")
}
