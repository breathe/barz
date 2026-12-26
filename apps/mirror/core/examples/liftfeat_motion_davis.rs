//! Offline DAVIS validation benchmark for BarzMirror LiftFeat Motion carry.
//!
//! Evaluates the production [`LiftFeatDetailEngine`] + [`MotionTracker`] + [`MirrorEngine`]
//! over local DAVIS-2017 480p clips (kept strictly out of Git) to measure:
//! 1. Per-frame LiftFeat worker times for Detail-only, Motion-only, and Detail+Motion (one
//!    LiftFeat GPU pass per frame).
//! 2. Carried particle-cloud tracking fidelity against ground-truth DAVIS object masks over
//!    1.5–2.0 s (`45–60` frames at 30 Hz):
//!    - **Motion OFF** (today's DINOv3 similarity-gradient particles) vs
//!    - **Motion ON** (translation-only `MotionTracker` carry + DINOv3 particles), plus
//!    - **Pure carried cloud** (no DINOv3 pull/respawns, measuring pure LiftFeat translation
//!      carry vs ground-truth mask centroid error and inside-mask fraction) to show whether
//!      translation-only follows rotating/scaling objects or leaves the cloud behind.
//!
//! Usage (macOS, under `/usr/bin/lockf -k ~/.local/state/barz/mac-gpu.lock`):
//! ```sh
//! cargo run --release -p barz-mirror --example liftfeat_motion_davis -- \
//!   <liftfeat_480x640.tflite> <dinov3_dir> <prepared_val_dir> <davis_annotations_480p_dir>
//! ```

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("liftfeat_motion_davis requires macOS (MLX + LiteRT Metal GPU)");
    std::process::exit(1);
}

#[cfg(target_os = "macos")]
fn main() {
    app::run();
}

#[cfg(target_os = "macos")]
mod app {
    use barz_mirror::detail::LiftFeatDetailEngine;
    use barz_mirror::engine::MirrorEngine;
    use barz_mirror::motion::SimMaskRef;
    use barz_mirror::state::SelectOutcome;
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const TUNING_CLIPS: &[&str] = &[
        "blackswan",
        "bike-packing",
        "bmx-trees",
        "car-roundabout",
        "car-shadow",
        "dogs-jump",
        "horsejump-high",
        "dance-twirl",
    ];

    const HELDOUT_CLIPS: &[&str] = &[
        "breakdance",
        "camel",
        "cows",
        "dog",
        "drift-straight",
        "goat",
        "parkour",
        "soapbox",
    ];

    struct RgbImg {
        w: usize,
        h: usize,
        rgb: Vec<u8>,
    }

    struct MaskImg {
        w: usize,
        h: usize,
        /// Non-zero for target object pixels (DAVIS object ID 1).
        fg: Vec<bool>,
    }

    fn load_rgb_png(path: &Path) -> RgbImg {
        let mut dec = png::Decoder::new(std::io::BufReader::new(
            File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display())),
        ));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let bytes = &buf[..info.buffer_size()];
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| [c[0], c[1], c[2]])
                .collect(),
            png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
            other => panic!("unsupported rgb png {other:?}"),
        };
        RgbImg {
            w: info.width as usize,
            h: info.height as usize,
            rgb,
        }
    }

    /// Loads a DAVIS palette-indexed annotation PNG and extracts object ID 1 (the primary
    /// annotated object, falling back to any non-zero foreground pixel if ID 1 is absent).
    fn load_davis_mask_png(path: &Path) -> MaskImg {
        let dec = png::Decoder::new(std::io::BufReader::new(
            File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display())),
        ));
        let mut reader = dec.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        let w = info.width as usize;
        let h = info.height as usize;
        let bytes = &buf[..info.buffer_size()];
        let fg: Vec<bool> = match info.color_type {
            png::ColorType::Indexed | png::ColorType::Grayscale => {
                let has_1 = bytes.contains(&1);
                if has_1 {
                    bytes.iter().map(|&v| v == 1).collect()
                } else {
                    bytes.iter().map(|&v| v != 0).collect()
                }
            }
            png::ColorType::Rgb => bytes
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| c[0] != 0 || c[1] != 0 || c[2] != 0)
                .collect(),
            png::ColorType::Rgba => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| c[0] != 0 || c[1] != 0 || c[2] != 0)
                .collect(),
            other => panic!("unsupported mask color type {other:?}"),
        };
        MaskImg { w, h, fg }
    }

    type SeedAndPoints = ((f64, f64), Vec<(f64, f64)>);

    fn mask_centroid_and_points(mask: &MaskImg, max_pts: usize) -> Option<SeedAndPoints> {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut coords = Vec::new();
        for y in 0..mask.h {
            for x in 0..mask.w {
                if mask.fg[y * mask.w + x] {
                    let u = (x as f64 + 0.5) / mask.w as f64;
                    let v = (y as f64 + 0.5) / mask.h as f64;
                    sx += u;
                    sy += v;
                    coords.push((u, v));
                }
            }
        }
        if coords.is_empty() {
            return None;
        }
        let n = coords.len();
        let centroid = (sx / n as f64, sy / n as f64);
        // Pick the interior mask pixel closest to the centroid so non-convex masks (like a
        // biker or jumping dog) never seed DINOv3 on background pixels.
        let seed = coords
            .iter()
            .copied()
            .min_by(|a, b| {
                let da = (a.0 - centroid.0).powi(2) + (a.1 - centroid.1).powi(2);
                let db = (b.0 - centroid.0).powi(2) + (b.1 - centroid.1).powi(2);
                da.total_cmp(&db)
            })
            .unwrap_or(centroid);
        let step = (n / max_pts).max(1);
        let sample: Vec<(f64, f64)> = coords.into_iter().step_by(step).take(max_pts).collect();
        Some((seed, sample))
    }

    /// Evaluates a particle cloud against a ground-truth mask:
    /// `(fraction_inside_mask, mean_dist_to_centroid_uv, centroid_error_uv)`.
    fn eval_cloud(pts: &[(f64, f64)], mask: &MaskImg, gt_centroid: (f64, f64)) -> (f64, f64) {
        if pts.is_empty() {
            return (0.0, 1.0);
        }
        let mut inside = 0usize;
        let mut cx = 0.0;
        let mut cy = 0.0;
        for &(u, v) in pts {
            cx += u;
            cy += v;
            let px = ((u * mask.w as f64).floor() as isize).clamp(0, mask.w as isize - 1) as usize;
            let py = ((v * mask.h as f64).floor() as isize).clamp(0, mask.h as isize - 1) as usize;
            if mask.fg[py * mask.w + px] {
                inside += 1;
            }
        }
        let n = pts.len() as f64;
        let err = (cx / n - gt_centroid.0).hypot(cy / n - gt_centroid.1);
        (inside as f64 / n, err)
    }

    fn sample_sim(sim: &[u8], wp: usize, hp: usize, u: f64, v: f64) -> f64 {
        let fx = (u.clamp(0.0, 1.0) * wp as f64 - 0.5).clamp(0.0, (wp - 1) as f64);
        let fy = (v.clamp(0.0, 1.0) * hp as f64 - 0.5).clamp(0.0, (hp - 1) as f64);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(wp - 1);
        let y1 = (y0 + 1).min(hp - 1);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let s00 = sim[y0 * wp + x0] as f64;
        let s10 = sim[y0 * wp + x1] as f64;
        let s01 = sim[y1 * wp + x0] as f64;
        let s11 = sim[y1 * wp + x1] as f64;
        let top = s00 + (s10 - s00) * tx;
        let bot = s01 + (s11 - s01) * tx;
        (top + (bot - top) * ty) / 255.0
    }

    /// Advances a lightweight CPU mirror of `particleUpdateKernel` by one 30 Hz frame (`dt = 1/30 s`)
    /// with optional translation carry `(du, dv)` applied BEFORE sampling `sim`.
    fn step_particles(
        pts: &mut [(f64, f64)],
        vels: &mut [(f64, f64)],
        sim: &[u8],
        wp: usize,
        hp: usize,
        carry: (f64, f64),
    ) {
        let dt = 1.0 / 30.0;
        let h1 = 0.035;
        let h2 = 0.10;
        for (p, v) in pts.iter_mut().zip(vels.iter_mut()) {
            let s_before = sample_sim(sim, wp, hp, p.0, p.1);
            if carry.0.abs() > 0.0 || carry.1.abs() > 0.0 {
                let cand = ((p.0 + carry.0).clamp(0.015, 0.985), (p.1 + carry.1).clamp(0.015, 0.985));
                let s_after = sample_sim(sim, wp, hp, cand.0, cand.1);
                let s_sup = s_before.max(s_after);
                let w_in = ((s_sup - 0.20) / 0.32).clamp(0.0, 1.0);
                let w_smooth = w_in * w_in * (3.0 - 2.0 * w_in);
                p.0 = (p.0 + carry.0 * w_smooth).clamp(0.015, 0.985);
                p.1 = (p.1 + carry.1 * w_smooth).clamp(0.015, 0.985);
            }
            let s0 = sample_sim(sim, wp, hp, p.0, p.1);
            let t_in = ((s0 - 0.28) / 0.30).clamp(0.0, 1.0);
            let inward = 1.0 - t_in * t_in * (3.0 - 2.0 * t_in);
            let mut ax = 0.0;
            let mut ay = 0.0;
            if inward > 0.001 {
                let gx1 =
                    (sample_sim(sim, wp, hp, p.0 + h1, p.1) - sample_sim(sim, wp, hp, p.0 - h1, p.1)) / (2.0 * h1);
                let gy1 =
                    (sample_sim(sim, wp, hp, p.0, p.1 + h1) - sample_sim(sim, wp, hp, p.0, p.1 - h1)) / (2.0 * h1);
                let gx2 =
                    (sample_sim(sim, wp, hp, p.0 + h2, p.1) - sample_sim(sim, wp, hp, p.0 - h2, p.1)) / (2.0 * h2);
                let gy2 =
                    (sample_sim(sim, wp, hp, p.0, p.1 + h2) - sample_sim(sim, wp, hp, p.0, p.1 - h2)) / (2.0 * h2);
                let gx = gx1 * 0.55 + gx2 * 0.45;
                let gy = gy1 * 0.55 + gy2 * 0.45;
                let gl = gx.hypot(gy);
                if gl > 1e-4 {
                    ax = (gx / gl) * gl.min(2.5) * 0.48 * inward;
                    ay = (gy / gl) * gl.min(2.5) * 0.48 * inward;
                }
            }
            v.0 = (v.0 + ax * dt) * (-dt / 0.22f64).exp2();
            v.1 = (v.1 + ay * dt) * (-dt / 0.22f64).exp2();
            let sp = v.0.hypot(v.1);
            if sp > 0.55 {
                v.0 *= 0.55 / sp;
                v.1 *= 0.55 / sp;
            }
            let mut dx = v.0 * dt;
            let mut dy = v.1 * dt;
            let sl = dx.hypot(dy);
            if sl > 0.025 {
                dx *= 0.025 / sl;
                dy *= 0.025 / sl;
            }
            p.0 = (p.0 + dx).clamp(0.015, 0.985);
            p.1 = (p.1 + dy).clamp(0.015, 0.985);
        }
    }

    fn p50_p95(vals: &[f64]) -> (f64, f64) {
        if vals.is_empty() {
            return (0.0, 0.0);
        }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let p50 = s[s.len() / 2];
        let p95 = s[((s.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(s.len() - 1)];
        (p50, p95)
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        if args.len() < 5 {
            eprintln!(
                "usage: {} <liftfeat_480x640.tflite> <dinov3_dir> <prepared_val_dir> <davis_annotations_480p_dir>",
                args[0]
            );
            std::process::exit(2);
        }
        let lf_path = PathBuf::from(&args[1]);
        let dino_dir = PathBuf::from(&args[2]);
        let val_dir = PathBuf::from(&args[3]);
        let ann_dir = PathBuf::from(&args[4]);

        let mut min_weight_share = 0.0f64;
        let mut use_heldout = false;
        let mut skip_timing = false;
        let mut i_arg = 5usize;
        while i_arg < args.len() {
            match args[i_arg].as_str() {
                "--min-weight-share" if i_arg + 1 < args.len() => {
                    min_weight_share = args[i_arg + 1].parse().expect("parse --min-weight-share");
                    i_arg += 2;
                }
                "--heldout" => {
                    use_heldout = true;
                    i_arg += 1;
                }
                "--skip-timing" => {
                    skip_timing = true;
                    i_arg += 1;
                }
                other => {
                    eprintln!("unknown flag {other}");
                    std::process::exit(2);
                }
            }
        }
        let clips = if use_heldout { HELDOUT_CLIPS } else { TUNING_CLIPS };
        let set_label = if use_heldout { "HELDOUT" } else { "TUNING" };

        let mut lf = LiftFeatDetailEngine::open(&lf_path).expect("open LiftFeat");
        lf.set_motion_min_weight_share(min_weight_share);
        let mut dino = MirrorEngine::open(&dino_dir, true).expect("open DINOv3");

        if !skip_timing {
            // 1. Worker per-frame timings on blackswan (40 frames): Detail-only vs Motion-only vs Both.
            let bs_dir = val_dir.join("blackswan");
            let bs_frames: Vec<RgbImg> = (0..40)
                .map(|i| load_rgb_png(&bs_dir.join(format!("{i:05}.png"))))
                .collect();
            let bs_ann0 = load_davis_mask_png(&ann_dir.join("blackswan").join("00000.png"));
            let (bs_c0, _) = mask_centroid_and_points(&bs_ann0, 64).expect("blackswan mask0");
            let mut bs_masks: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(bs_frames.len());
            for (i, img) in bs_frames.iter().enumerate() {
                let fid = (i + 1) as u64;
                let ns = fid * 33_333_333;
                let ov = dino.step(fid, ns, &img.rgb, img.w, img.h, img.w, img.h, false).unwrap();
                if i == 0 {
                    match dino.select(fid, bs_c0.0 as f32, bs_c0.1 as f32).unwrap() {
                        SelectOutcome::Applied(sel_ov) => {
                            bs_masks.push((sel_ov.width_patches, sel_ov.height_patches, sel_ov.similarity));
                        }
                        other => panic!("select failed: {other:?}"),
                    }
                } else {
                    bs_masks.push((ov.width_patches, ov.height_patches, ov.similarity.clone()));
                }
            }

            // Warm up once.
            let _ = lf.step_frame(
                &bs_frames[0].rgb,
                bs_frames[0].w,
                bs_frames[0].h,
                bs_frames[0].w,
                bs_frames[0].h,
                1,
                33_333_333,
                true,
                true,
            );
            lf.reset();

            let mut detail_only_ms = Vec::new();
            for (i, img) in bs_frames.iter().enumerate() {
                let t0 = Instant::now();
                let _ = lf
                    .step_frame(
                        &img.rgb,
                        img.w,
                        img.h,
                        img.w,
                        img.h,
                        (i + 1) as u64,
                        (i + 1) as u64 * 33_333_333,
                        true,
                        false,
                    )
                    .unwrap();
                detail_only_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            lf.reset();
            let mut motion_only_ms = Vec::new();
            for (i, img) in bs_frames.iter().enumerate() {
                let fid = (i + 1) as u64;
                let ns = fid * 33_333_333;
                let t0 = Instant::now();
                let _ = lf
                    .step_frame(&img.rgb, img.w, img.h, img.w, img.h, fid, ns, false, true)
                    .unwrap();
                let cur_m = SimMaskRef {
                    width_patches: bs_masks[i].0,
                    height_patches: bs_masks[i].1,
                    capture_ns: ns,
                    effect_generation: 1,
                    similarity: &bs_masks[i].2,
                };
                let prev_m = (i > 0).then(|| SimMaskRef {
                    width_patches: bs_masks[i - 1].0,
                    height_patches: bs_masks[i - 1].1,
                    capture_ns: (fid - 1) * 33_333_333,
                    effect_generation: 1,
                    similarity: &bs_masks[i - 1].2,
                });
                let _ = lf.compute_motion(1, prev_m, Some(cur_m)).unwrap();
                motion_only_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            lf.reset();
            let mut both_detail_ms = Vec::new();
            let mut both_total_ms = Vec::new();
            for (i, img) in bs_frames.iter().enumerate() {
                let fid = (i + 1) as u64;
                let ns = fid * 33_333_333;
                let t0 = Instant::now();
                let _ = lf
                    .step_frame(&img.rgb, img.w, img.h, img.w, img.h, fid, ns, true, true)
                    .unwrap();
                both_detail_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                let cur_m = SimMaskRef {
                    width_patches: bs_masks[i].0,
                    height_patches: bs_masks[i].1,
                    capture_ns: ns,
                    effect_generation: 1,
                    similarity: &bs_masks[i].2,
                };
                let prev_m = (i > 0).then(|| SimMaskRef {
                    width_patches: bs_masks[i - 1].0,
                    height_patches: bs_masks[i - 1].1,
                    capture_ns: (fid - 1) * 33_333_333,
                    effect_generation: 1,
                    similarity: &bs_masks[i - 1].2,
                });
                let _ = lf.compute_motion(1, prev_m, Some(cur_m)).unwrap();
                both_total_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let (d50, d95) = p50_p95(&detail_only_ms);
            let (m50, m95) = p50_p95(&motion_only_ms);
            let (bd50, bd95) = p50_p95(&both_detail_ms);
            let (bt50, bt95) = p50_p95(&both_total_ms);
            println!(
                "WORKER_TIMING (blackswan 40f, 1 LiftFeat pass/frame): detail_only={d50:.2}/{d95:.2}ms | motion_only={m50:.2}/{m95:.2}ms | both_detail_ready={bd50:.2}/{bd95:.2}ms both_total={bt50:.2}/{bt95:.2}ms"
            );
        }

        // 2. DAVIS 8-clip CPU proxy carry evaluation (up to 50 frames = 1.67 s per clip):
        println!("\n=== {set_label} (min_weight_share={min_weight_share:.2}) ===");
        println!("CLIP              FRAMES  EMIT  INL_P50  OFF_IN  ON_IN   PURE_IN  OFF_ERR  ON_ERR   PURE_ERR");
        let mut sum_off_in = 0.0;
        let mut sum_on_in = 0.0;
        let mut sum_pure_in = 0.0;
        let mut sum_off_err = 0.0;
        let mut sum_on_err = 0.0;
        let mut sum_pure_err = 0.0;
        let mut clip_cnt = 0usize;

        let mut fid_global = 1000u64;
        for &clip in clips {
            let cdir = val_dir.join(clip);
            let adir = ann_dir.join(clip);
            if !cdir.is_dir() || !adir.is_dir() {
                continue;
            }
            let mut pngs: Vec<PathBuf> = std::fs::read_dir(&cdir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "png"))
                .collect();
            pngs.sort();
            pngs.truncate(50);
            if pngs.len() < 15 {
                continue;
            }

            dino.clear_selection();
            dino.reset_basis();
            lf.reset();

            let mask0 = load_davis_mask_png(&adir.join("00000.png"));
            let Some((c0, init_pts)) = mask_centroid_and_points(&mask0, 256) else {
                continue;
            };
            let mut pts_off = init_pts.clone();
            let mut vels_off = vec![(0.0, 0.0); pts_off.len()];
            let mut pts_on = init_pts.clone();
            let mut vels_on = vec![(0.0, 0.0); pts_on.len()];
            let mut pts_pure = init_pts;

            let mut prev_sim: Option<(usize, usize, u64, Vec<u8>)> = None;
            let mut emitted_cnt = 0usize;
            let mut inliers_all = Vec::new();
            let mut off_in_acc = 0.0;
            let mut on_in_acc = 0.0;
            let mut pure_in_acc = 0.0;
            let mut off_err_acc = 0.0;
            let mut on_err_acc = 0.0;
            let mut pure_err_acc = 0.0;
            let mut eval_frames = 0usize;

            for (fi, png_path) in pngs.iter().enumerate() {
                let stem = png_path.file_name().unwrap();
                let img = load_rgb_png(png_path);
                let gt_mask = load_davis_mask_png(&adir.join(stem));
                fid_global += 1;
                let ns = (fi as u64 + 1) * 33_333_333;

                let ov = dino
                    .step(fid_global, ns, &img.rgb, img.w, img.h, img.w, img.h, false)
                    .unwrap();
                let (wp, hp, cur_sim_vec) = if fi == 0 {
                    match dino.select(fid_global, c0.0 as f32, c0.1 as f32).unwrap() {
                        SelectOutcome::Applied(sel_ov) => {
                            (sel_ov.width_patches, sel_ov.height_patches, sel_ov.similarity)
                        }
                        other => panic!("{clip} select failed: {other:?}"),
                    }
                } else {
                    (ov.width_patches, ov.height_patches, ov.similarity.clone())
                };

                let _ = lf
                    .step_frame(&img.rgb, img.w, img.h, img.w, img.h, fid_global, ns, false, true)
                    .unwrap();
                let cur_m = SimMaskRef {
                    width_patches: wp,
                    height_patches: hp,
                    capture_ns: ns,
                    effect_generation: 1,
                    similarity: &cur_sim_vec,
                };
                let prev_m = prev_sim.as_ref().map(|(pw, ph, pns, ps)| SimMaskRef {
                    width_patches: *pw,
                    height_patches: *ph,
                    capture_ns: *pns,
                    effect_generation: 1,
                    similarity: ps,
                });
                let (m_out, _) = lf.compute_motion(1, prev_m, Some(cur_m)).unwrap();
                let carry = if m_out.emitted {
                    emitted_cnt += 1;
                    inliers_all.push(m_out.inliers as f64);
                    (m_out.step_du as f64, m_out.step_dv as f64)
                } else {
                    (0.0, 0.0)
                };

                if fi > 0 {
                    step_particles(&mut pts_off, &mut vels_off, &cur_sim_vec, wp, hp, (0.0, 0.0));
                    step_particles(&mut pts_on, &mut vels_on, &cur_sim_vec, wp, hp, carry);
                    for p in &mut pts_pure {
                        p.0 = (p.0 + carry.0).clamp(0.015, 0.985);
                        p.1 = (p.1 + carry.1).clamp(0.015, 0.985);
                    }
                    if let Some((gt_c, _)) = mask_centroid_and_points(&gt_mask, 16) {
                        let (oi, oe) = eval_cloud(&pts_off, &gt_mask, gt_c);
                        let (ni, ne) = eval_cloud(&pts_on, &gt_mask, gt_c);
                        let (pi, pe) = eval_cloud(&pts_pure, &gt_mask, gt_c);
                        off_in_acc += oi;
                        on_in_acc += ni;
                        pure_in_acc += pi;
                        off_err_acc += oe;
                        on_err_acc += ne;
                        pure_err_acc += pe;
                        eval_frames += 1;
                    }
                }
                prev_sim = Some((wp, hp, ns, cur_sim_vec));
            }

            if eval_frames > 0 {
                let ef = eval_frames as f64;
                let (inl50, _) = p50_p95(&inliers_all);
                let oi = off_in_acc / ef;
                let ni = on_in_acc / ef;
                let pi = pure_in_acc / ef;
                let oe = off_err_acc / ef;
                let ne = on_err_acc / ef;
                let pe = pure_err_acc / ef;
                println!(
                    "{clip:<16}  {eval_frames:>4}    {emitted_cnt:>3}   {inl50:>6.1}   {oi:>5.1}%  {ni:>5.1}%   {pi:>5.1}%   {oe:>6.4}   {ne:>6.4}   {pe:>6.4}",
                    oi = oi * 100.0,
                    ni = ni * 100.0,
                    pi = pi * 100.0,
                );
                sum_off_in += oi;
                sum_on_in += ni;
                sum_pure_in += pi;
                sum_off_err += oe;
                sum_on_err += ne;
                sum_pure_err += pe;
                clip_cnt += 1;
            }
        }

        if clip_cnt > 0 {
            let n = clip_cnt as f64;
            println!(
                "MEAN ({clip_cnt} clips)                  OFF_IN={:.1}% ON_IN={:.1}% PURE_IN={:.1}% | OFF_ERR={:.4} ON_ERR={:.4} PURE_ERR={:.4}",
                (sum_off_in / n) * 100.0,
                (sum_on_in / n) * 100.0,
                (sum_pure_in / n) * 100.0,
                sum_off_err / n,
                sum_on_err / n,
                sum_pure_err / n,
            );
        }
    }
}
