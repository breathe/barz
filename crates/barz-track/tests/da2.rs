#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
use barz_mlx::{Device, Stream, dtype};
use barz_track::da2::{Da2, fit_size};
use std::path::Path;

fn floats(p: &Path) -> Vec<f32> {
    let bytes = std::fs::read(p).unwrap();
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn compare(name: &str, got: &[f32], want: &[f32], half: bool) {
    assert_eq!(got.len(), want.len());
    assert!(!got.is_empty() && got.iter().chain(want).all(|x| x.is_finite()));
    let range =
        want.iter().copied().fold(f32::NEG_INFINITY, f32::max) - want.iter().copied().fold(f32::INFINITY, f32::min);
    let mut errors: Vec<_> = got.iter().zip(want).map(|(g, w)| (g - w).abs()).collect();
    let mean = (errors.iter().map(|&e| e as f64).sum::<f64>() / errors.len() as f64) as f32;
    let (idx, &max) = errors.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    let k = errors.len() * 999 / 1000;
    let p999 = *errors.select_nth_unstable_by(k, f32::total_cmp).1;
    eprintln!("{name}: R={range} mean={mean:e} p999={p999:e} max={max:e} at {idx}");
    if !half {
        let center = |a: &[f32]| a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
        let (g, w) = (center(got), center(want));
        let (mut gg, mut ww, mut gw) = (0., 0., 0.);
        for (&a, &b) in got.iter().zip(want) {
            let (x, y) = (a as f64 - g, b as f64 - w);
            gg += x * x;
            ww += y * y;
            gw += x * y;
        }
        if ww > 0. {
            assert!(gw / (gg * ww).sqrt() >= 0.999999);
        }
    }
    if !half || name.ends_with("/depth") {
        let (ma, peak) = if half { (0.003, 0.05) } else { (1e-5, 1e-4) };
        assert!(mean <= (ma * range).max(1e-5) && max <= (peak * range).max(1e-5));
    }
}
#[test]
fn sizes() {
    assert_eq!(fit_size(640, 360).unwrap(), (630, 350));
    assert_eq!(fit_size(1080, 1920).unwrap(), (266, 476));
    assert_eq!(fit_size(1, 1000).unwrap(), (14, 476));
    assert!(fit_size(0, 10).is_err());
}
fn parity(device: Device, half: bool) {
    if barz_testing::absent("BARZ_DA2_SMALL") || barz_testing::absent("BARZ_DA2_REFERENCE") {
        return;
    }
    let model = std::env::var("BARZ_DA2_SMALL").unwrap();
    let root = std::env::var("BARZ_DA2_REFERENCE").unwrap();
    let dt = if half { dtype::MLX_FLOAT16 } else { dtype::MLX_FLOAT32 };
    let s = Stream::new(device);
    let m = Da2::load(Path::new(&model), device, dt).unwrap();
    for (name, h, w) in [
        ("wide", 350, 630),
        ("disk", 392, 518),
        ("coffee", 420, 630),
        ("rocket", 476, 126),
        ("large", 350, 630),
    ] {
        let dir = Path::new(&root).join(name);
        let input = floats(&dir.join("input"));
        if name == "large" {
            let rgb = std::fs::read(dir.join("rgb")).unwrap();
            let frame = barz_track::Rgb8 {
                width: 1920,
                height: 1080,
                pixels: &rgb,
            };
            let normalized = barz_track::dinov3::preprocess(frame, h, w, &Default::default()).unwrap();
            compare("antialiased input", &normalized, &input, false);
            let map = m.predict(frame).unwrap();
            // Same normalized limits as the grid, including RGB input and final resize.
            compare("predict/depth", &map.inverse_depth, &floats(&dir.join("predict")), half);
            assert_eq!(
                (map.width, map.height, map.inverse_depth.len()),
                (1920, 1080, 1920 * 1080)
            );
        }
        let y = m
            .forward_grid(&input, h, w, |key, arr| {
                if name == "wide" {
                    compare(key, &s.to_f32(arr)?, &floats(&dir.join(key)), half)
                }
                Ok(())
            })
            .unwrap();
        compare(
            &format!("{name}/depth"),
            &s.to_f32(&y).unwrap(),
            &floats(&dir.join("depth")),
            half,
        );
    }
}
#[test]
fn cpu_parity() {
    parity(Device::Cpu, false)
}

#[test]
fn gpu_fp32() {
    if !barz_testing::gpu_present() {
        return;
    }
    // Only this nextest process should change MLX precision.
    if std::env::var("MLX_ENABLE_TF32").as_deref() != Ok("0") {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .env("MLX_ENABLE_TF32", "0")
                .args(["--exact", "gpu_fp32", "--nocapture"])
                .status()
                .unwrap()
                .success()
        );
        return;
    }
    parity(Device::Gpu, false)
}
#[test]
fn gpu_fp16() {
    if !barz_testing::gpu_present() {
        return;
    }
    parity(Device::Gpu, true)
}
