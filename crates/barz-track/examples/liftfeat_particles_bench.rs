//! Offline pre-implementation measurements for LiftFeat-steered mirror particles:
//!
//! 1. Standalone LiftFeat timing (LiteRT FP32 GPU vs LiteRT CPU) on real DAVIS 480p clip
//!    frames, plus consecutive-frame keypoint matching latency and inlier counts.
//! 2. Paced 30 Hz mirror concurrency beside DINOv3 MLX FP16 (`384x688` / `24x43` patches,
//!    using an independently paced producer and 1-slot latest-frame mailbox matching
//!    `BarzMirror`): DINOv3 step latency, late updates (`> 33.3 ms` step / `> 36 ms` gap),
//!    dropped frames, and true frame age (`overlay_ready - frame_pushed`), across:
//!      - DINOv3 alone
//!      - DINOv3 (30 Hz) + LiftFeat LiteRT GPU (30 Hz and 15 Hz)
//!      - DINOv3 (30 Hz) + LiftFeat LiteRT CPU (30 Hz and 15 Hz)
//! 3. Heatmap temporal jitter on still scenes (`coffee.png` and `blackswan/00000.png`) under
//!    synthetic Gaussian camera sensor noise (`sigma = 0, 3, 6 / 255`): raw `60x80` field
//!    gradient jitter vs spatially (`3x3` Gaussian) + temporally (`EMA alpha=0.25`) smoothed
//!    gradient jitter.
//!
//! Usage (macOS, under `/usr/bin/lockf -k ~/.local/state/barz/mac-gpu.lock`):
//! ```sh
//! cargo run --release -p barz-track --features "litert mlx" --example liftfeat_particles_bench -- \
//!   <liftfeat_480x640.tflite> <dinov3_dir> <clips_dir> <still_png>
//! ```

#[cfg(not(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("liftfeat_particles_bench requires macOS with --features \"litert mlx\"");
    std::process::exit(1);
}

#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    app::run();
}

#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod app {
    use barz_mlx::Device;
    use barz_track::dinov3::mlx::{Dinov3Mlx, Dtype};
    use barz_track::dinov3::{Rgb8, pack_patches, preprocess};
    use barz_track::liftfeat::{Lie, LiftFeat, NET_HEIGHT, NET_WIDTH};
    use barz_track::{Rect, Settings, Tracker};
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    const TARGET_H: usize = 384;
    const TARGET_W: usize = 688;
    const PATCH_SIZE: usize = 16;
    const FIELD_H: usize = NET_HEIGHT / 8; // 60
    const FIELD_W: usize = NET_WIDTH / 8; // 80

    #[derive(Clone)]
    struct Img {
        width: usize,
        height: usize,
        rgb: Vec<u8>,
    }

    fn decode_png_rgb(path: &Path) -> Img {
        let f = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let mut dec = png::Decoder::new(std::io::BufReader::new(f));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec
            .read_info()
            .unwrap_or_else(|e| panic!("png info {}: {e}", path.display()));
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let bytes = &buf[..info.buffer_size()];
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => bytes.as_chunks::<4>().0.iter().flat_map(|c| &c[..3]).copied().collect(),
            png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
            png::ColorType::GrayscaleAlpha => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|c| [c[0], c[0], c[0]])
                .collect(),
            other => panic!("unsupported PNG color type {other:?} in {}", path.display()),
        };
        Img {
            width: info.width as usize,
            height: info.height as usize,
            rgb,
        }
    }

    fn load_clip_frames(dir: &Path, limit: usize) -> Vec<Img> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "png"))
            .collect();
        files.sort();
        files.truncate(limit);
        assert!(!files.is_empty(), "no PNG frames in {}", dir.display());
        files.iter().map(|p| decode_png_rgb(p)).collect()
    }

    fn stats(vals: &[f64]) -> (f64, f64, f64) {
        if vals.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let p50 = s[s.len() / 2];
        let p95 = s[((s.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(s.len() - 1)];
        let max = *s.last().unwrap();
        (p50, p95, max)
    }

    /// Bounded 1-slot latest-frame mailbox matching BarzMirror's `FrameMailbox`.
    struct Mailbox<T> {
        state: Mutex<MailboxInner<T>>,
        cv: Condvar,
    }

    struct MailboxInner<T> {
        item: Option<T>,
        dropped: u64,
        closed: bool,
    }

    impl<T> Mailbox<T> {
        fn new() -> Self {
            Self {
                state: Mutex::new(MailboxInner {
                    item: None,
                    dropped: 0,
                    closed: false,
                }),
                cv: Condvar::new(),
            }
        }

        fn put(&self, val: T) {
            let mut g = self.state.lock().unwrap();
            if g.item.is_some() {
                g.dropped += 1;
            }
            g.item = Some(val);
            self.cv.notify_one();
        }

        fn take_blocking(&self) -> Option<T> {
            let mut g = self.state.lock().unwrap();
            while g.item.is_none() && !g.closed {
                g = self.cv.wait(g).unwrap();
            }
            g.item.take()
        }

        fn close(&self) {
            let mut g = self.state.lock().unwrap();
            g.closed = true;
            self.cv.notify_all();
        }

        fn dropped(&self) -> u64 {
            self.state.lock().unwrap().dropped
        }
    }

    struct DinoRunStats {
        processed: usize,
        dropped: u64,
        step_ms: Vec<f64>,
        age_ms: Vec<f64>,
        gap_ms: Vec<f64>,
    }

    struct LfRunStats {
        processed: usize,
        dropped: u64,
        step_ms: Vec<f64>,
        age_ms: Vec<f64>,
    }

    fn run_dinov3_step(enc: &mut Dinov3Mlx, img: &Img) -> f64 {
        let t0 = Instant::now();
        let nchw = preprocess(
            Rgb8 {
                width: img.width,
                height: img.height,
                pixels: &img.rgb,
            },
            TARGET_H,
            TARGET_W,
            enc.preprocess_config(),
        )
        .unwrap();
        let packed = pack_patches(&nchw, TARGET_H, TARGET_W, PATCH_SIZE).unwrap();
        let hp = TARGET_H / PATCH_SIZE;
        let wp = TARGET_W / PATCH_SIZE;
        let hidden = enc.forward_packed_array(&packed, hp, wp).unwrap();
        // Force GPU completion + compact readback (matching BarzMirror's single eval/readback).
        hidden.eval().unwrap();
        let _ = enc.read_f32(&hidden).unwrap();
        t0.elapsed().as_secs_f64() * 1e3
    }

    fn bench_paced_arm(
        label: &str,
        dinov3_dir: &Path,
        lf_path: &Path,
        frames: &[Arc<Img>],
        lf_mode: Option<(bool, usize)>, // Some((on_gpu, stride: 1=30Hz, 2=15Hz))
        num_ticks: usize,
    ) {
        let dino_mb = Arc::new(Mailbox::<(usize, Instant, Arc<Img>)>::new());
        let lf_mb = Arc::new(Mailbox::<(usize, Instant, Arc<Img>)>::new());
        let (dino_ready_tx, dino_ready_rx) = mpsc::channel::<Result<(), String>>();
        let (lf_ready_tx, lf_ready_rx) = mpsc::channel::<Result<(), String>>();
        let stop = Arc::new(AtomicBool::new(false));

        let dino_dir_owned = dinov3_dir.to_path_buf();
        let dino_mb_w = dino_mb.clone();
        let warm_img = frames[0].clone();
        let dino_handle = thread::spawn(move || -> Result<DinoRunStats, String> {
            let mut enc = Dinov3Mlx::load(&dino_dir_owned, Device::Gpu, Dtype::Float16).map_err(|e| e.to_string())?;
            for _ in 0..3 {
                let _ = run_dinov3_step(&mut enc, &warm_img);
            }
            let _ = dino_ready_tx.send(Ok(()));

            let mut step_ms = Vec::new();
            let mut age_ms = Vec::new();
            let mut gap_ms = Vec::new();
            let mut last_done: Option<Instant> = None;
            while let Some((_id, pushed_at, img)) = dino_mb_w.take_blocking() {
                let s = run_dinov3_step(&mut enc, &img);
                let done_at = Instant::now();
                step_ms.push(s);
                age_ms.push((done_at - pushed_at).as_secs_f64() * 1e3);
                if let Some(prev) = last_done {
                    gap_ms.push((done_at - prev).as_secs_f64() * 1e3);
                }
                last_done = Some(done_at);
            }
            Ok(DinoRunStats {
                processed: step_ms.len(),
                dropped: dino_mb_w.dropped(),
                step_ms,
                age_ms,
                gap_ms,
            })
        });

        let lf_handle = if let Some((on_gpu, _stride)) = lf_mode {
            let lf_path_owned = lf_path.to_path_buf();
            let lf_mb_w = lf_mb.clone();
            let warm_img2 = frames[0].clone();
            let stop_w = stop.clone();
            Some(thread::spawn(move || -> Result<LfRunStats, String> {
                let mut lf = LiftFeat::load(&lf_path_owned, on_gpu)?;
                let lie = Lie::of(warm_img2.width, warm_img2.height);
                for _ in 0..3 {
                    let _ = lf.features_with_heatmap(&warm_img2.rgb, warm_img2.width, warm_img2.height, lie)?;
                }
                let _ = lf_ready_tx.send(Ok(()));

                let mut step_ms = Vec::new();
                let mut age_ms = Vec::new();
                while let Some((_id, pushed_at, img)) = lf_mb_w.take_blocking() {
                    if stop_w.load(Ordering::Acquire) {
                        break;
                    }
                    let t0 = Instant::now();
                    let lie = Lie::of(img.width, img.height);
                    let _ = lf.features_with_heatmap(&img.rgb, img.width, img.height, lie)?;
                    let done_at = Instant::now();
                    step_ms.push((done_at - t0).as_secs_f64() * 1e3);
                    age_ms.push((done_at - pushed_at).as_secs_f64() * 1e3);
                }
                Ok(LfRunStats {
                    processed: step_ms.len(),
                    dropped: lf_mb_w.dropped(),
                    step_ms,
                    age_ms,
                })
            }))
        } else {
            None
        };

        dino_ready_rx.recv().unwrap().unwrap();
        if lf_handle.is_some() {
            lf_ready_rx.recv().unwrap().unwrap();
        }

        // Independently paced 30 Hz camera producer (33.333 ms period).
        let period = Duration::from_nanos(33_333_333);
        let t_start = Instant::now();
        for tick in 0..num_ticks {
            let deadline = t_start + period * tick as u32;
            let now = Instant::now();
            if deadline > now {
                thread::sleep(deadline - now);
            }
            let pushed = Instant::now();
            let img = frames[tick % frames.len()].clone();
            dino_mb.put((tick, pushed, img.clone()));
            if let Some((_, stride)) = lf_mode
                && tick % stride == 0
            {
                lf_mb.put((tick, pushed, img));
            }
        }
        // Let the last tick settle cleanly before closing mailboxes.
        thread::sleep(Duration::from_millis(60));
        stop.store(true, Ordering::Release);
        dino_mb.close();
        lf_mb.close();

        let d = dino_handle.join().unwrap().unwrap();
        let l = lf_handle.map(|h| h.join().unwrap().unwrap());

        let (ds50, ds95, dsm) = stats(&d.step_ms);
        let (da50, da95, dam) = stats(&d.age_ms);
        let (dg50, dg95, dgm) = stats(&d.gap_ms);
        let late_step = d.step_ms.iter().filter(|&&x| x > 33.33).count();
        let late_gap_36 = d.gap_ms.iter().filter(|&&x| x > 36.0).count();
        let late_gap_50 = d.gap_ms.iter().filter(|&&x| x > 50.0).count();

        print!(
            "{:<24} | DINO proc={:>2}/{:<2} drop={:>2} step={:>5.2}/{:>5.2}/{:>5.2}ms late(>33.3)={:>2} gap={:>5.2}/{:>5.2}/{:>5.2}ms (>36:{:>2} >50:{:>2}) age={:>5.2}/{:>5.2}/{:>5.2}ms",
            label,
            d.processed,
            num_ticks,
            d.dropped,
            ds50,
            ds95,
            dsm,
            late_step,
            dg50,
            dg95,
            dgm,
            late_gap_36,
            late_gap_50,
            da50,
            da95,
            dam
        );
        if let Some(lf) = l {
            let (ls50, ls95, lsm) = stats(&lf.step_ms);
            let (la50, la95, _) = stats(&lf.age_ms);
            println!(
                " | LF proc={:>2} drop={:>2} step={:>5.2}/{:>5.2}/{:>5.2}ms age={:>5.2}/{:>5.2}ms",
                lf.processed, lf.dropped, ls50, ls95, lsm, la50, la95
            );
        } else {
            println!(" | LF off");
        }
        barz_mlx::clear_cache();
    }

    /// Downsample `[480, 640]` heatmap to `[60, 80]` by 8x8 cell average pooling.
    fn downsample_heatmap(heat: &[f32]) -> Vec<f32> {
        let mut grid = vec![0.0f32; FIELD_H * FIELD_W];
        for fy in 0..FIELD_H {
            for fx in 0..FIELD_W {
                let mut sum = 0.0f32;
                for dy in 0..8 {
                    let row = (fy * 8 + dy) * NET_WIDTH + fx * 8;
                    for dx in 0..8 {
                        sum += heat[row + dx];
                    }
                }
                grid[fy * FIELD_W + fx] = sum / 64.0;
            }
        }
        grid
    }

    fn blur_3x3(grid: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; FIELD_H * FIELD_W];
        let k = [1.0f32, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0];
        for y in 0..FIELD_H {
            for x in 0..FIELD_W {
                let mut acc = 0.0f32;
                let mut wsum = 0.0f32;
                for ky in -1i32..=1 {
                    let yy = (y as i32 + ky).clamp(0, FIELD_H as i32 - 1) as usize;
                    for kx in -1i32..=1 {
                        let xx = (x as i32 + kx).clamp(0, FIELD_W as i32 - 1) as usize;
                        let w = k[((ky + 1) * 3 + (kx + 1)) as usize];
                        acc += grid[yy * FIELD_W + xx] * w;
                        wsum += w;
                    }
                }
                out[y * FIELD_W + x] = acc / wsum;
            }
        }
        out
    }

    fn gradients(grid: &[f32]) -> Vec<(f32, f32)> {
        let mut out = vec![(0.0f32, 0.0f32); FIELD_H * FIELD_W];
        for y in 0..FIELD_H {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(FIELD_H - 1);
            for x in 0..FIELD_W {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(FIELD_W - 1);
                let gx = 0.5 * (grid[y * FIELD_W + xp] - grid[y * FIELD_W + xm]);
                let gy = 0.5 * (grid[yp * FIELD_W + x] - grid[ym * FIELD_W + x]);
                out[y * FIELD_W + x] = (gx, gy);
            }
        }
        out
    }

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn next_normal(&mut self) -> f32 {
            // Box-Muller using two uniform samples in (0, 1].
            let u1 = ((self.next_u64() >> 40) as f32 + 1.0) / ((1u32 << 24) as f32 + 1.0);
            let u2 = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    fn add_sensor_noise(img: &Img, sigma: f32, rng: &mut Rng) -> Img {
        if sigma <= 0.0 {
            return img.clone();
        }
        let rgb = img
            .rgb
            .iter()
            .map(|&p| (p as f32 + rng.next_normal() * sigma).round().clamp(0.0, 255.0) as u8)
            .collect();
        Img {
            width: img.width,
            height: img.height,
            rgb,
        }
    }

    fn measure_heatmap_jitter(lf: &mut LiftFeat, label: &str, img: &Img) {
        let lie = Lie::of(img.width, img.height);
        for &sigma in &[0.0f32, 3.0, 6.0] {
            let mut rng = Rng(0xDEADBEEF_u64 ^ (sigma.to_bits() as u64));
            let n_frames = 25usize;
            let mut raw_grids = Vec::with_capacity(n_frames);
            let mut smooth_grids = Vec::with_capacity(n_frames);
            let mut ema: Option<Vec<f32>> = None;
            let alpha = 0.25f32;

            for _ in 0..n_frames {
                let noisy = add_sensor_noise(img, sigma, &mut rng);
                let (_, heat, _) = lf
                    .features_with_heatmap(&noisy.rgb, noisy.width, noisy.height, lie)
                    .unwrap();
                let g = downsample_heatmap(&heat);
                let b = blur_3x3(&g);
                let sm = match &mut ema {
                    None => {
                        ema = Some(b.clone());
                        b
                    }
                    Some(prev) => {
                        for (p, &cur) in prev.iter_mut().zip(&b) {
                            *p = alpha * cur + (1.0 - alpha) * *p;
                        }
                        prev.clone()
                    }
                };
                raw_grids.push(g);
                smooth_grids.push(sm);
            }

            let eval_series = |series: &[Vec<f32>]| -> (f64, f64, f64, f64) {
                // Skip first 5 frames so EMA is warmed up.
                let start = 5;
                let ref_g = gradients(&series[start]);
                let mut ref_mags: Vec<f64> = ref_g
                    .iter()
                    .map(|&(gx, gy)| ((gx * gx + gy * gy) as f64).sqrt())
                    .collect();
                ref_mags.sort_by(|a, b| a.total_cmp(b));
                let p95_mag = ref_mags[((ref_mags.len() as f64 * 0.95) as usize).min(ref_mags.len() - 1)].max(1e-8);
                let thresh = 0.20 * p95_mag;

                let mut heat_rms_sum = 0.0;
                let mut heat_mean_sum = 0.0;
                let mut grad_rms_sum = 0.0;
                let mut ang_deg_samples = Vec::new();
                let mut pairs = 0usize;

                for t in (start + 1)..series.len() {
                    let a = &series[t - 1];
                    let b = &series[t];
                    let mut h_sq = 0.0;
                    let mut h_m = 0.0;
                    for (&x, &y) in a.iter().zip(b) {
                        h_sq += ((x - y) as f64).powi(2);
                        h_m += x as f64;
                    }
                    heat_rms_sum += (h_sq / a.len() as f64).sqrt();
                    heat_mean_sum += h_m / a.len() as f64;

                    let ga = gradients(a);
                    let gb = gradients(b);
                    let mut g_sq = 0.0;
                    for (&(ax, ay), &(bx, by)) in ga.iter().zip(&gb) {
                        g_sq += ((ax - bx) as f64).powi(2) + ((ay - by) as f64).powi(2);
                        let ma = ((ax * ax + ay * ay) as f64).sqrt();
                        let mb = ((bx * bx + by * by) as f64).sqrt();
                        if ma >= thresh && mb >= thresh {
                            let cos = ((ax as f64 * bx as f64 + ay as f64 * by as f64) / (ma * mb)).clamp(-1.0, 1.0);
                            ang_deg_samples.push(cos.acos().to_degrees());
                        }
                    }
                    grad_rms_sum += (g_sq / ga.len() as f64).sqrt() / p95_mag;
                    pairs += 1;
                }
                let mean_rel_h = (heat_rms_sum / pairs as f64) / (heat_mean_sum / pairs as f64).max(1e-8);
                let mean_rel_g = grad_rms_sum / pairs as f64;
                let (ang_p50, ang_p95, _) = stats(&ang_deg_samples);
                (mean_rel_h * 100.0, mean_rel_g * 100.0, ang_p50, ang_p95)
            };

            let (rh, rg, ra50, ra95) = eval_series(&raw_grids);
            let (sh, sg, sa50, sa95) = eval_series(&smooth_grids);
            // Also compare capture-time fixed tau=0.055s and motion-adaptive tau (0.11s -> 0.020s)
            // on the exact same noisy sequence (at 30 Hz, dt = 1/30 s).
            let run_mode = |tau_still: f32, tau_move: f32| -> Vec<Vec<f32>> {
                let dt = 1.0f32 / 30.0;
                let mut state: Option<Vec<f32>> = None;
                let mut out = Vec::with_capacity(raw_grids.len());
                for g in &raw_grids {
                    let b = blur_3x3(g);
                    let mut sorted = b.clone();
                    sorted.sort_by(|a, c| a.total_cmp(c));
                    let p95 = sorted[((sorted.len() as f32 * 0.95) as usize).min(sorted.len() - 1)].max(1e-4);
                    let next = match &mut state {
                        None => {
                            state = Some(b.clone());
                            b
                        }
                        Some(prev) => {
                            for (p, &cur) in prev.iter_mut().zip(&b) {
                                let tau = if (tau_still - tau_move).abs() < 1e-6 {
                                    tau_still
                                } else {
                                    let rel = (cur - *p).abs() / p95;
                                    let t = ((rel - 0.08) / (0.35 - 0.08)).clamp(0.0, 1.0);
                                    let mv = t * t * (3.0 - 2.0 * t);
                                    tau_still + (tau_move - tau_still) * mv
                                };
                                let a = 1.0 - (-dt / tau).exp();
                                *p = a * cur + (1.0 - a) * *p;
                            }
                            prev.clone()
                        }
                    };
                    out.push(next);
                }
                out
            };
            let (fh, fg, fa50, fa95) = eval_series(&run_mode(0.055, 0.055));
            let (ah, ag, aa50, aa95) = eval_series(&run_mode(0.11, 0.020));
            println!(
                "jitter {:<12} sigma={:.0}/255 | RAW heat={:>5.2}% grad={:>5.2}% ang={:>5.2}/{:>5.2}deg | tau110 heat={:>4.2}% grad={:>4.2}% ang={:>4.2}/{:>5.2} | tau55 heat={:>4.2}% grad={:>4.2}% ang={:>4.2}/{:>5.2} | adapt(110->20ms) heat={:>4.2}% grad={:>4.2}% ang={:>4.2}/{:>5.2}",
                label, sigma, rh, rg, ra50, ra95, sh, sg, sa50, sa95, fh, fg, fa50, fa95, ah, ag, aa50, aa95
            );
        }
    }

    /// Measures moving-peak lag on a real DAVIS clip by finding the 2D shift (dx, dy) in cells
    /// that maximizes correlation between the smoothed heatmap and the current raw blurred heatmap,
    /// plus RMS tracking error relative to the unsmoothed current frame at 30 Hz and 15 Hz.
    fn measure_moving_lag(lf: &mut LiftFeat, clip_name: &str, frames: &[Arc<Img>]) {
        let lie = Lie::of(frames[0].width, frames[0].height);
        let raw_blurred: Vec<Vec<f32>> = frames
            .iter()
            .take(36)
            .map(|f| {
                let (pooled, _, _, _) = lf.pooled_heatmap(&f.rgb, f.width, f.height, lie).unwrap();
                blur_3x3(&pooled)
            })
            .collect();

        for (rate_label, stride, dt) in [("30Hz", 1usize, 1.0f32 / 30.0), ("15Hz", 2usize, 1.0f32 / 15.0)] {
            let seq: Vec<&Vec<f32>> = raw_blurred.iter().step_by(stride).collect();
            for (mode_label, tau_still, tau_move) in [
                ("tau=110ms", 0.11f32, 0.11f32),
                ("tau=55ms", 0.055f32, 0.055f32),
                ("adapt(110->20ms)", 0.11f32, 0.020f32),
            ] {
                let mut state: Option<Vec<f32>> = None;
                let mut grad_cos_cur = Vec::new();
                let mut peak_dist_cells = Vec::new();
                for (idx, cur) in seq.iter().enumerate() {
                    let mut sorted = (*cur).clone();
                    sorted.sort_by(|a, b| a.total_cmp(b));
                    let p95 = sorted[((sorted.len() as f32 * 0.95) as usize).min(sorted.len() - 1)].max(1e-4);
                    let sm = match &mut state {
                        None => {
                            state = Some((*cur).clone());
                            (*cur).clone()
                        }
                        Some(prev) => {
                            for (p, &c) in prev.iter_mut().zip(cur.iter()) {
                                let tau = if (tau_still - tau_move).abs() < 1e-6 {
                                    tau_still
                                } else {
                                    let rel = (c - *p).abs() / p95;
                                    let t = ((rel - 0.08) / (0.35 - 0.08)).clamp(0.0, 1.0);
                                    let mv = t * t * (3.0 - 2.0 * t);
                                    tau_still + (tau_move - tau_still) * mv
                                };
                                let a = 1.0 - (-dt / tau).exp();
                                *p = a * c + (1.0 - a) * *p;
                            }
                            prev.clone()
                        }
                    };
                    if idx < 4 {
                        continue;
                    }
                    // Compare local peak centroid lag in the center 50% crop (moving foreground).
                    let centroid = |grid: &[f32]| -> (f64, f64) {
                        let mut sx = 0.0;
                        let mut sy = 0.0;
                        let mut sw = 0.0;
                        let mut vals = Vec::new();
                        for y in (FIELD_H / 4)..(3 * FIELD_H / 4) {
                            for x in (FIELD_W / 4)..(3 * FIELD_W / 4) {
                                vals.push(grid[y * FIELD_W + x]);
                            }
                        }
                        vals.sort_by(|a, b| a.total_cmp(b));
                        let thr = vals[((vals.len() as f32 * 0.85) as usize).min(vals.len() - 1)];
                        for y in (FIELD_H / 4)..(3 * FIELD_H / 4) {
                            for x in (FIELD_W / 4)..(3 * FIELD_W / 4) {
                                let v = grid[y * FIELD_W + x];
                                if v >= thr {
                                    let w = (v - thr) as f64;
                                    sx += x as f64 * w;
                                    sy += y as f64 * w;
                                    sw += w;
                                }
                            }
                        }
                        if sw > 0.0 {
                            (sx / sw, sy / sw)
                        } else {
                            (FIELD_W as f64 * 0.5, FIELD_H as f64 * 0.5)
                        }
                    };
                    let (cx0, cy0) = centroid(cur);
                    let (cx1, cy1) = centroid(&sm);
                    peak_dist_cells.push(((cx1 - cx0).powi(2) + (cy1 - cy0).powi(2)).sqrt());

                    // Gradient cosine alignment with current unsmoothed frame on strong cells.
                    let g_cur = gradients(cur);
                    let g_sm = gradients(&sm);
                    let mut dot_sum = 0.0;
                    let mut cnt = 0usize;
                    let g_thr = p95 as f64 * 0.15;
                    for (&(ax, ay), &(bx, by)) in g_cur.iter().zip(&g_sm) {
                        let ma = ((ax * ax + ay * ay) as f64).sqrt();
                        let mb = ((bx * bx + by * by) as f64).sqrt();
                        if ma >= g_thr && mb >= g_thr {
                            dot_sum += (ax as f64 * bx as f64 + ay as f64 * by as f64) / (ma * mb);
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        grad_cos_cur.push(dot_sum / cnt as f64);
                    }
                }
                let (d50, d95, dmax) = stats(&peak_dist_cells);
                let (c50, _, _) = stats(&grad_cos_cur);
                println!(
                    "lag {:<12} {:<4} {:<16} | centroid_lag={:>4.2}/{:>4.2}/{:>4.2} cells (1 cell = 1.25% W) | grad_cos_with_cur_p50={:.3}",
                    clip_name, rate_label, mode_label, d50, d95, dmax, c50
                );
            }
        }
    }

    fn measure_consecutive_matching(lf: &mut LiftFeat, clip_name: &str, frames: &[Arc<Img>]) {
        let mut match_ms = Vec::new();
        let mut inlier_counts = Vec::new();
        let mut kp_counts = Vec::new();
        // Centered box covering middle 40% of image (representative clicked object).
        let center_box = Rect {
            x0: 0.30 * (NET_WIDTH - 1) as f64,
            y0: 0.30 * (NET_HEIGHT - 1) as f64,
            x1: 0.70 * (NET_WIDTH - 1) as f64,
            y1: 0.70 * (NET_HEIGHT - 1) as f64,
        };
        let settings = Settings::default();
        let mut prev_feats = None;
        for f in frames.iter().take(35) {
            let lie = Lie::of(f.width, f.height);
            let (feats, _) = lf.features(&f.rgb, f.width, f.height, lie).unwrap();
            kp_counts.push(feats.points.len() as f64);
            if let Some(prev) = prev_feats.take() {
                let t0 = Instant::now();
                let tracker = Tracker::new(prev, settings);
                let followed = tracker.follow(&feats, &[center_box]);
                match_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                let inliers = followed[0].as_ref().map_or(0, |f| f.agreed);
                inlier_counts.push(inliers as f64);
            }
            prev_feats = Some(feats);
        }
        let (m50, m95, _) = stats(&match_ms);
        let (i50, i95, imax) = stats(&inlier_counts);
        let zero_inliers = inlier_counts.iter().filter(|&&x| x == 0.0).count();
        let (k50, _, _) = stats(&kp_counts);
        println!(
            "motion_match {:<14} | kps_p50={:>5.0} match={:>5.2}/{:>5.2}ms inliers p50={:>4.0} p95={:>4.0} max={:>4.0} (no_lock={}/{})",
            clip_name,
            k50,
            m50,
            m95,
            i50,
            i95,
            imax,
            zero_inliers,
            inlier_counts.len()
        );
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        if args.len() < 5 {
            eprintln!(
                "usage: {} <liftfeat.tflite> <dinov3_dir> <prepared_val_dir> <still_png>",
                args[0]
            );
            std::process::exit(2);
        }
        let lf_path = Path::new(&args[1]);
        let dinov3_dir = Path::new(&args[2]);
        let val_dir = Path::new(&args[3]);
        let still_png = Path::new(&args[4]);
        let lag_only = args.get(5).map(String::as_str) == Some("--lag-only");

        let blackswan: Vec<Arc<Img>> = load_clip_frames(&val_dir.join("blackswan"), 50)
            .into_iter()
            .map(Arc::new)
            .collect();
        let bike: Vec<Arc<Img>> = load_clip_frames(&val_dir.join("bike-packing"), 40)
            .into_iter()
            .map(Arc::new)
            .collect();
        let bmx: Vec<Arc<Img>> = load_clip_frames(&val_dir.join("bmx-trees"), 40)
            .into_iter()
            .map(Arc::new)
            .collect();
        let coffee = decode_png_rgb(still_png);

        println!("=== Part A: LiftFeat standalone timing (blackswan 854x480 -> 480x640, 50 frames) ===");
        for (label, on_gpu) in [("LiteRT-GPU-FP32", true), ("LiteRT-CPU", false)] {
            if lag_only && !on_gpu {
                continue;
            }
            let mut lf = LiftFeat::load(lf_path, on_gpu).unwrap();
            let lie = Lie::of(blackswan[0].width, blackswan[0].height);
            for f in blackswan.iter().take(5) {
                let _ = lf.features_with_heatmap(&f.rgb, f.width, f.height, lie).unwrap();
            }
            let mut net_ms = Vec::new();
            let mut total_ms = Vec::new();
            let mut kps = Vec::new();
            for f in &blackswan {
                let t0 = Instant::now();
                let (feats, _heat, n_ms) = lf.features_with_heatmap(&f.rgb, f.width, f.height, lie).unwrap();
                total_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                net_ms.push(n_ms);
                kps.push(feats.points.len() as f64);
            }
            let (n50, n95, nmax) = stats(&net_ms);
            let (t50, t95, tmax) = stats(&total_ms);
            let (k50, _, _) = stats(&kps);
            println!(
                "{:<16} | net={:>6.2}/{:>6.2}/{:>6.2}ms total(pre+net+post)={:>6.2}/{:>6.2}/{:>6.2}ms kps_p50={:.0}",
                label, n50, n95, nmax, t50, t95, tmax, k50
            );
            if on_gpu {
                let mut pool_net_ms = Vec::new();
                let mut pool_total_ms = Vec::new();
                for f in &blackswan {
                    let t0 = Instant::now();
                    let (_p, _, _, n_ms) = lf.pooled_heatmap(&f.rgb, f.width, f.height, lie).unwrap();
                    pool_total_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    pool_net_ms.push(n_ms);
                }
                let (pn50, pn95, pnmax) = stats(&pool_net_ms);
                let (pt50, pt95, ptmax) = stats(&pool_total_ms);
                println!(
                    "LiteRT-GPU-POOL  | net={:>6.2}/{:>6.2}/{:>6.2}ms total(pre+net+pool)={:>6.2}/{:>6.2}/{:>6.2}ms (skips Features::of)",
                    pn50, pn95, pnmax, pt50, pt95, ptmax
                );
                if !lag_only {
                    println!("=== Part A2: Consecutive-frame matching (Step 2 Motion preview) ===");
                    measure_consecutive_matching(&mut lf, "blackswan", &blackswan);
                    measure_consecutive_matching(&mut lf, "bike-packing", &bike);
                    measure_consecutive_matching(&mut lf, "bmx-trees", &bmx);
                }
                println!("=== Part C: Heatmap & gradient jitter on still scenes (Step 1 Detail preview) ===");
                measure_heatmap_jitter(&mut lf, "coffee", &coffee);
                measure_heatmap_jitter(&mut lf, "blackswan_f0", &blackswan[0]);
                println!("=== Part C2: Moving-clip lag vs capture-time smoothing (30Hz & 15Hz) ===");
                measure_moving_lag(&mut lf, "blackswan", &blackswan);
                measure_moving_lag(&mut lf, "bike-packing", &bike);
                measure_moving_lag(&mut lf, "bmx-trees", &bmx);
            }
        }
        if lag_only {
            return;
        }

        println!("=== Part B: Paced 30 Hz mirror concurrency beside DINOv3 MLX FP16 (90 ticks = 3.0 s) ===");
        bench_paced_arm("DINOv3 alone", dinov3_dir, lf_path, &blackswan, None, 90);
        bench_paced_arm(
            "DINO + LF-GPU @30Hz",
            dinov3_dir,
            lf_path,
            &blackswan,
            Some((true, 1)),
            90,
        );
        bench_paced_arm(
            "DINO + LF-GPU @15Hz",
            dinov3_dir,
            lf_path,
            &blackswan,
            Some((true, 2)),
            90,
        );
        bench_paced_arm(
            "DINO + LF-CPU @30Hz",
            dinov3_dir,
            lf_path,
            &blackswan,
            Some((false, 1)),
            90,
        );
        bench_paced_arm(
            "DINO + LF-CPU @15Hz",
            dinov3_dir,
            lf_path,
            &blackswan,
            Some((false, 2)),
            90,
        );
    }
}
