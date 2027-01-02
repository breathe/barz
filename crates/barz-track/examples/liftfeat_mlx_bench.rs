//! Side-by-side parity and warm latency benchmark (including host readback) for LiftFeat
//! on macOS MLX (`Float32` and `Float16`) vs LiteRT (`GPU FP32` and `CPU FP32`).
//!
//!   BARZ_LIFTFEAT_MLX=$(nix build --no-link --print-out-paths .#liftfeat-mlx) \
//!   BARZ_LIFTFEAT_TESTDATA=$(nix build --no-link --print-out-paths .#liftfeat-litert) \
//!   cargo run --release -p barz-track --features litert,mlx --example liftfeat_mlx_bench

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("liftfeat_mlx_bench requires macOS or x86_64-linux with --features mlx");
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mac {
    use barz_track::liftfeat::{Lie, LiftFeat, LiftFeatDtype, LiftFeatMlx, NET_CHANNELS, NET_HEIGHT, NET_WIDTH};
    use barz_track::{Features, Rect, Settings, Tracker, matches};
    use std::path::PathBuf;
    use std::time::Instant;

    const WARMUP: usize = 5;
    const RUNS: usize = 30;

    fn read_f32s(dir: &std::path::Path, name: &str) -> Vec<f32> {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect()
    }

    fn chw_to_rgb(chw: &[f32]) -> Vec<u8> {
        let plane = NET_HEIGHT * NET_WIDTH;
        let mut rgb = vec![0u8; plane * 3];
        for i in 0..plane {
            rgb[i * 3] = (chw[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[i * 3 + 1] = (chw[plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[i * 3 + 2] = (chw[2 * plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        rgb
    }

    fn stats(a: &[f32], b: &[f32]) -> (f32, f32, f64) {
        let mut max_abs = 0.0f32;
        let mut sum_abs = 0.0f64;
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            1.0
        };
        (max_abs, (sum_abs / a.len() as f64) as f32, cos)
    }

    fn percentiles(mut ms: Vec<f64>) -> (f64, f64, f64) {
        ms.sort_by(f64::total_cmp);
        let min = ms[0];
        let p50 = ms[ms.len() / 2];
        let p95 = ms[((ms.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(ms.len() - 1)];
        (min, p50, p95)
    }

    fn bench_step<T>(mut f: impl FnMut() -> T) -> (f64, f64, f64) {
        for _ in 0..WARMUP {
            let _ = f();
        }
        let mut times = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let t0 = Instant::now();
            let _ = f();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        percentiles(times)
    }

    pub fn run() {
        let test_dir: PathBuf = barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA");
        let mlx_dir: PathBuf = barz_testing::data_path("BARZ_LIFTFEAT_MLX");
        let settings = Settings::default();
        let lie = Lie::of(NET_WIDTH, NET_HEIGHT);

        let ref_in = read_f32s(&test_dir, "ref_input.f32");
        let live_in = read_f32s(&test_dir, "live_input.f32");
        let ref_rgb = chw_to_rgb(&ref_in);
        let live_rgb = chw_to_rgb(&live_in);
        let want_ref_g = read_f32s(&test_dir, "ref_torch_descriptors.f32");
        let want_ref_h = read_f32s(&test_dir, "ref_torch_heatmap.f32");
        let want_live_g = read_f32s(&test_dir, "live_torch_descriptors.f32");
        let want_live_h = read_f32s(&test_dir, "live_torch_heatmap.f32");

        let torch_ref_f = Features::of(&want_ref_h, &want_ref_g, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &settings);
        let torch_live_f = Features::of(
            &want_live_h,
            &want_live_g,
            NET_CHANNELS,
            NET_HEIGHT,
            NET_WIDTH,
            &settings,
        );
        let torch_matches = matches(
            torch_ref_f.descriptors(),
            torch_live_f.descriptors(),
            NET_CHANNELS,
            settings.min_similarity,
        );
        let listed = std::fs::read_to_string(test_dir.join("boxes.txt")).unwrap();
        let rows: Vec<Vec<f64>> = listed
            .lines()
            .map(|l| l.split_whitespace().take(8).map(|w| w.parse().unwrap()).collect())
            .collect();
        let given: Vec<Rect> = rows
            .iter()
            .map(|r| Rect {
                x0: r[0],
                y0: r[1],
                x1: r[2],
                y1: r[3],
            })
            .collect();

        println!(
            "PyTorch reference: ref_kpts={}, live_kpts={}, mutual_matches={}",
            torch_ref_f.points.len(),
            torch_live_f.points.len(),
            torch_matches.len()
        );

        // 1. MLX FP32 and FP16
        for dt in [LiftFeatDtype::Float32, LiftFeatDtype::Float16] {
            barz_mlx::reset_peak_memory();
            let t_load = Instant::now();
            let raw = LiftFeatMlx::load(&mlx_dir, dt).unwrap();
            let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

            let (rg, rh, _) = raw.forward_nchw(&ref_in).unwrap();
            let (lg, lh, _) = raw.forward_nchw(&live_in).unwrap();
            let (rd_max, rd_mean, rd_cos) = stats(&rg, &want_ref_g);
            let (rh_max, rh_mean, rh_cos) = stats(&rh, &want_ref_h);
            let (ld_max, _, ld_cos) = stats(&lg, &want_live_g);
            let (lh_max, _, lh_cos) = stats(&lh, &want_live_h);

            let rf = Features::of(&rh, &rg, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &settings);
            let lf_feat = Features::of(&lh, &lg, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &settings);
            let m = matches(
                rf.descriptors(),
                lf_feat.descriptors(),
                NET_CHANNELS,
                settings.min_similarity,
            );
            let followed = Tracker::new(rf, settings).follow(&lf_feat, &given);
            let box_errs: Vec<f64> = rows
                .iter()
                .zip(&followed)
                .map(|(row, f)| {
                    let f = f.as_ref().unwrap();
                    [f.rect.x0, f.rect.y0, f.rect.x1, f.rect.y1]
                        .iter()
                        .zip(&row[4..8])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max)
                })
                .collect();

            let (net_min, net_p50, net_p95) =
                bench_step(|| raw.forward_rgb(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie).unwrap());
            let (pool_min, pool_p50, pool_p95) = bench_step(|| {
                raw.forward_pooled_heatmap_rgb(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie)
                    .unwrap()
            });

            let mut wrapped = LiftFeat::from_mlx(raw);
            let (feat_min, feat_p50, feat_p95) = bench_step(|| {
                wrapped
                    .features_with_grid(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie)
                    .unwrap()
            });
            let _ = wrapped
                .features_with_grid(&live_rgb, NET_WIDTH, NET_HEIGHT, lie)
                .unwrap();

            println!("\n=== MLX GPU ({}) ===", dt.as_str());
            println!(
                "  load={load_ms:.1} ms | active={:.1} MiB | peak={:.1} MiB",
                barz_mlx::active_memory() as f64 / (1024.0 * 1024.0),
                barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0)
            );
            println!(
                "  ref  desc: max_abs={rd_max:.6e} mean_abs={rd_mean:.6e} cos={rd_cos:.8} | heat: max_abs={rh_max:.6e} mean_abs={rh_mean:.6e} cos={rh_cos:.8}"
            );
            println!("  live desc: max_abs={ld_max:.6e} cos={ld_cos:.8} | heat: max_abs={lh_max:.6e} cos={lh_cos:.8}");
            println!(
                "  matching: matches={}/{} | box_errs_px={box_errs:.3?}",
                m.len(),
                torch_matches.len()
            );
            println!(
                "  warm 640x480 (n={RUNS}): forward_rgb+readback min={net_min:.2} p50={net_p50:.2} p95={net_p95:.2} ms | features_with_grid min={feat_min:.2} p50={feat_p50:.2} p95={feat_p95:.2} ms | pooled_heatmap min={pool_min:.2} p50={pool_p50:.2} p95={pool_p95:.2} ms"
            );
        }

        // 2. LiteRT comparison when built with --features litert
        #[cfg(feature = "litert")]
        {
            let tflite = test_dir.join("liftfeat_480x640.tflite");
            for (label, on_gpu) in [("LiteRT GPU FP32", true), ("LiteRT CPU FP32", false)] {
                let t_load = Instant::now();
                let mut lf = LiftFeat::load(&tflite, on_gpu).unwrap();
                let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

                let (rf, rg, _) = lf.features_with_grid(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie).unwrap();
                let (lf_feat, _, _) = lf.features_with_grid(&live_rgb, NET_WIDTH, NET_HEIGHT, lie).unwrap();
                let m = matches(
                    rf.descriptors(),
                    lf_feat.descriptors(),
                    NET_CHANNELS,
                    settings.min_similarity,
                );
                let (rd_max, rd_mean, rd_cos) = stats(&rg, &want_ref_g);

                let (feat_min, feat_p50, feat_p95) =
                    bench_step(|| lf.features_with_grid(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie).unwrap());
                let (pool_min, pool_p50, pool_p95) =
                    bench_step(|| lf.pooled_heatmap(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie).unwrap());
                let mut net_times = Vec::with_capacity(RUNS);
                for _ in 0..RUNS {
                    let (_, _, ms) = lf.features_with_grid(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie).unwrap();
                    net_times.push(ms);
                }
                let (net_min, net_p50, net_p95) = percentiles(net_times);

                println!("\n=== {label} ===");
                println!(
                    "  load={load_ms:.1} ms | ref_rgb desc max_abs={rd_max:.6e} mean={rd_mean:.6e} cos={rd_cos:.8} | matches={}/{}",
                    m.len(),
                    torch_matches.len()
                );
                println!(
                    "  warm 640x480 (n={RUNS}): net_run min={net_min:.2} p50={net_p50:.2} p95={net_p95:.2} ms | features_with_grid min={feat_min:.2} p50={feat_p50:.2} p95={feat_p95:.2} ms | pooled_heatmap min={pool_min:.2} p50={pool_p50:.2} p95={pool_p95:.2} ms"
                );
            }
        }
    }
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    mac::run();
}
