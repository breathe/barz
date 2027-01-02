//! Native MLX LiftFeat tests (macOS Metal and x86_64-linux ROCm): synthetic GPU checks
//! plus real-checkpoint FP32/FP16 numerical parity against PyTorch (`BARZ_LIFTFEAT_MLX` +
//! `BARZ_LIFTFEAT_TESTDATA`) and downstream keypoint, descriptor, dense-grid,
//! pooled-heatmap, and box-following parity.

#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

use barz_testing::absent;
use barz_track::dense::{DenseTemplate, prepare_centered_grid};
use barz_track::liftfeat::{
    ImageTracker, Lie, LiftFeat, LiftFeatDtype, LiftFeatMlx, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, mlx, pool_heatmap_8x8,
};
use barz_track::{By, Features, Rect, Settings, Tracker, matches};
use std::path::PathBuf;

fn testdata() -> PathBuf {
    barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA")
}

fn mlx_weights() -> PathBuf {
    barz_testing::data_path("BARZ_LIFTFEAT_MLX")
}

fn read_f32s(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(testdata().join(name)).unwrap();
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "{name} is not a whole number of float32s");
    words.iter().map(|w| f32::from_le_bytes(*w)).collect()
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    }
}

#[test]
fn liftfeat_mlx_gpu_synthetic_fp32_fp16_and_pooled_parity() {
    if !barz_testing::gpu_present() {
        return;
    }
    let t_f32 = mlx::synthetic_tensors(42);
    let t_port = mlx::synthetic_tensors(42);
    let t_f16 = mlx::synthetic_tensors(42);
    let m_f32 = LiftFeatMlx::from_tensors(t_f32, barz_mlx::Device::Gpu, LiftFeatDtype::Float32).unwrap();
    let m_port =
        LiftFeatMlx::from_tensors_with_options(t_port, barz_mlx::Device::Gpu, LiftFeatDtype::Float32, false).unwrap();
    let m_f16 = LiftFeatMlx::from_tensors(t_f16, barz_mlx::Device::Gpu, LiftFeatDtype::Float16).unwrap();

    let mut rgb = vec![0u8; NET_WIDTH * NET_HEIGHT * 3];
    for y in 0..NET_HEIGHT {
        for x in 0..NET_WIDTH {
            let off = (y * NET_WIDTH + x) * 3;
            rgb[off] = ((x * 7 + y * 3) % 256) as u8;
            rgb[off + 1] = ((x * 5 + y * 11) % 256) as u8;
            rgb[off + 2] = ((x * 13 + y * 2) % 256) as u8;
        }
    }
    let lie_land = Lie::of(NET_WIDTH, NET_HEIGHT);
    assert!(m_f32.forward_rgb(&rgb[1..], NET_WIDTH, NET_HEIGHT, lie_land).is_err());
    assert!(m_f32.forward_pooled_heatmap_rgb(&[], 0, 1, lie_land).is_err());
    let (g32, h32, _) = m_f32.forward_rgb(&rgb, NET_WIDTH, NET_HEIGHT, lie_land).unwrap();
    let (gp, hp, _) = m_port.forward_rgb(&rgb, NET_WIDTH, NET_HEIGHT, lie_land).unwrap();
    let (g16, h16, _) = m_f16.forward_rgb(&rgb, NET_WIDTH, NET_HEIGHT, lie_land).unwrap();
    assert_eq!(g32.len(), NET_CHANNELS * (NET_HEIGHT / 8) * (NET_WIDTH / 8));
    assert_eq!(h32.len(), NET_HEIGHT * NET_WIDTH);
    assert!(g32.iter().all(|v| v.is_finite()) && h32.iter().all(|v| v.is_finite()));
    assert!(g16.iter().all(|v| v.is_finite()) && h16.iter().all(|v| v.is_finite()));
    assert!(h32.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!(h16.iter().all(|&v| (0.0..=1.0).contains(&v)));

    // Portable MLX op graph (used off Metal / ROCm / CPU) matches the Metal-kernel fast path.
    assert!(
        max_abs_diff(&g32, &gp) < 1e-4,
        "portable vs metal desc diff={}",
        max_abs_diff(&g32, &gp)
    );
    assert!(
        max_abs_diff(&h32, &hp) < 1e-4,
        "portable vs metal heat diff={}",
        max_abs_diff(&h32, &hp)
    );

    // Every spatial cell descriptor is L2 unit normalized.
    let cells = (NET_HEIGHT / 8) * (NET_WIDTH / 8);
    for idx in [0usize, cells / 3, cells - 1] {
        let norm: f32 = (0..NET_CHANNELS)
            .map(|c| {
                let v = g32[c * cells + idx];
                v * v
            })
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "cell {idx} norm={norm}");
    }

    // FP32 vs FP16 close agreement on synthetic weights.
    assert!(
        max_abs_diff(&g32, &g16) < 2e-2,
        "desc diff={}",
        max_abs_diff(&g32, &g16)
    );
    assert!(
        max_abs_diff(&h32, &h16) < 1e-2,
        "heat diff={}",
        max_abs_diff(&h32, &h16)
    );

    // Fast pooled_heatmap path equals pool_heatmap_8x8(full heatmap) in both orientations.
    let (p_fast, fw, fh, _) = m_f32
        .forward_pooled_heatmap_rgb(&rgb, NET_WIDTH, NET_HEIGHT, lie_land)
        .unwrap();
    let (p_ref, rw, rh) = pool_heatmap_8x8(&h32, lie_land);
    assert_eq!((fw, fh), (rw, rh));
    assert!(max_abs_diff(&p_fast, &p_ref) < 1e-5);

    let lie_port = Lie::of(NET_HEIGHT, NET_WIDTH);
    let (_, h_port, _) = m_f32.forward_rgb(&rgb, NET_HEIGHT, NET_WIDTH, lie_port).unwrap();
    let (pp_fast, pfw, pfh, _) = m_f32
        .forward_pooled_heatmap_rgb(&rgb, NET_HEIGHT, NET_WIDTH, lie_port)
        .unwrap();
    let (pp_ref, prw, prh) = pool_heatmap_8x8(&h_port, lie_port);
    assert_eq!((pfw, pfh), (prw, prh));
    assert!(max_abs_diff(&pp_fast, &pp_ref) < 1e-5);

    // Missing tensor fails cleanly at load time.
    let mut incomplete = mlx::synthetic_tensors(42);
    incomplete.remove("conv1a.weight");
    assert!(LiftFeatMlx::from_tensors(incomplete, barz_mlx::Device::Gpu, LiftFeatDtype::Float32).is_err());
}

fn verify_real_parity(dtype: LiftFeatDtype, desc_tol: f32, heat_tol: f32, box_tol_px: f64) {
    let model = LiftFeatMlx::load(&mlx_weights(), dtype).unwrap();
    let settings = Settings::default();

    let mut worst_desc = 0.0f32;
    let mut worst_heat = 0.0f32;
    let mut worst_desc_cos = 1.0f64;
    let mut worst_heat_cos = 1.0f64;
    let mut run_img = |name: &str| {
        let inp = read_f32s(&format!("{name}_input.f32"));
        let (grid, heat, ms) = model.forward_nchw(&inp).unwrap();
        let want_grid = read_f32s(&format!("{name}_torch_descriptors.f32"));
        let want_heat = read_f32s(&format!("{name}_torch_heatmap.f32"));
        let dg = max_abs_diff(&grid, &want_grid);
        let dh = max_abs_diff(&heat, &want_heat);
        let cg = cosine(&grid, &want_grid);
        let ch = cosine(&heat, &want_heat);
        eprintln!(
            "MLX {dtype:?} {name}: desc_max_abs={dg:.6e} (cos={cg:.8}), heat_max_abs={dh:.6e} (cos={ch:.8}), {ms:.2} ms"
        );
        worst_desc = worst_desc.max(dg);
        worst_heat = worst_heat.max(dh);
        worst_desc_cos = worst_desc_cos.min(cg);
        worst_heat_cos = worst_heat_cos.min(ch);
        (
            Features::of(&heat, &grid, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &settings),
            grid,
            heat,
        )
    };
    let (ref_f, ref_g, ref_h) = run_img("ref");
    let (live_f, live_g, _) = run_img("live");

    assert!(
        worst_desc <= desc_tol,
        "MLX {dtype:?} descriptor max_abs {worst_desc} > {desc_tol}"
    );
    assert!(
        worst_heat <= heat_tol,
        "MLX {dtype:?} heatmap max_abs {worst_heat} > {heat_tol}"
    );
    assert!(worst_desc_cos >= 0.999, "MLX {dtype:?} desc cos={worst_desc_cos}");
    assert!(worst_heat_cos >= 0.999, "MLX {dtype:?} heat cos={worst_heat_cos}");

    // Downstream mutual matching & Tracker::follow against PyTorch reference boxes.
    let torch_ref = Features::of(
        &read_f32s("ref_torch_heatmap.f32"),
        &read_f32s("ref_torch_descriptors.f32"),
        NET_CHANNELS,
        NET_HEIGHT,
        NET_WIDTH,
        &settings,
    );
    let torch_live = Features::of(
        &read_f32s("live_torch_heatmap.f32"),
        &read_f32s("live_torch_descriptors.f32"),
        NET_CHANNELS,
        NET_HEIGHT,
        NET_WIDTH,
        &settings,
    );
    let ref_matches = matches(
        torch_ref.descriptors(),
        torch_live.descriptors(),
        NET_CHANNELS,
        settings.min_similarity,
    );
    let got_matches = matches(
        ref_f.descriptors(),
        live_f.descriptors(),
        NET_CHANNELS,
        settings.min_similarity,
    );
    eprintln!(
        "MLX {dtype:?} matches: got={} vs torch={} (kpts ref={}/{}, live={}/{})",
        got_matches.len(),
        ref_matches.len(),
        ref_f.points.len(),
        torch_ref.points.len(),
        live_f.points.len(),
        torch_live.points.len()
    );
    assert!(
        got_matches.len() >= (ref_matches.len() * 9) / 10,
        "MLX {dtype:?} match count dropped too far: {} vs {}",
        got_matches.len(),
        ref_matches.len()
    );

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
        .map(|r| Rect {
            x0: r[0],
            y0: r[1],
            x1: r[2],
            y1: r[3],
        })
        .collect();
    let followed = Tracker::new(ref_f.clone(), settings).follow(&live_f, &given);
    let by: Vec<By> = followed.iter().map(|f| f.as_ref().unwrap().by).collect();
    assert_eq!(by, [By::Own, By::Own, By::Whole], "MLX {dtype:?} boxes: {followed:?}");
    // Boxes 0 and 1 are present in both photos (By::Own); box 2 is an absent bystander whose
    // unguarded By::Whole extrapolation is discarded by ImageTracker below.
    for (i, (row, found)) in rows.iter().zip(&followed).take(2).enumerate() {
        let f = found.as_ref().unwrap();
        let got = [f.rect.x0, f.rect.y0, f.rect.x1, f.rect.y1];
        let far = got
            .iter()
            .zip(&row[4..8])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            far <= box_tol_px && f.agreed >= 20,
            "MLX {dtype:?} box {i}: far={far:.3}px, agreed={}",
            f.agreed
        );
    }

    // End-to-end ImageTracker::load_mlx + LiftFeat::load_mlx (RGB8 path, dense grid, pooled heatmap).
    let ref_rgb = chw_to_rgb(&read_f32s("ref_input.f32"));
    let live_rgb = chw_to_rgb(&read_f32s("live_input.f32"));
    let lie = Lie::of(NET_WIDTH, NET_HEIGHT);
    let to_norm = |r: &[f64]| {
        let (x0, y0) = lie.out_of_net(r[0], r[1]);
        let (x1, y1) = lie.out_of_net(r[2], r[3]);
        Rect { x0, y0, x1, y1 }
    };
    let given_norm: Vec<Rect> = rows.iter().map(|r| to_norm(&r[0..4])).collect();
    let exp_norm: Vec<Rect> = rows.iter().map(|r| to_norm(&r[4..8])).collect();

    let mut tracker = ImageTracker::load_mlx(&mlx_weights(), dtype).unwrap();
    tracker.reference(&ref_rgb, NET_WIDTH, NET_HEIGHT).unwrap();
    let frame = tracker.follow(&live_rgb, NET_WIDTH, NET_HEIGHT, &given_norm).unwrap();
    for i in 0..2 {
        let found = frame.boxes[i].as_ref().unwrap_or_else(|| panic!("box {i} lost"));
        assert_eq!(found.by, By::Own);
        assert!(found.agreed >= 20);
        let err_px = ((found.rect.x0 - exp_norm[i].x0).abs() * (NET_WIDTH - 1) as f64)
            .max((found.rect.x1 - exp_norm[i].x1).abs() * (NET_WIDTH - 1) as f64)
            .max((found.rect.y0 - exp_norm[i].y0).abs() * (NET_HEIGHT - 1) as f64)
            .max((found.rect.y1 - exp_norm[i].y1).abs() * (NET_HEIGHT - 1) as f64);
        assert!(
            err_px <= box_tol_px,
            "MLX {dtype:?} ImageTracker box {i} err={err_px:.3}px"
        );
    }
    assert!(
        frame.boxes[2].is_none(),
        "MLX {dtype:?} absent box 2 must be dropped, got {:?}",
        frame.boxes[2]
    );

    // Dense template center error <= 2.0 px on boxes 0 and 1.
    let ref_c = prepare_centered_grid(&ref_g);
    let live_c = prepare_centered_grid(&live_g);
    let (_, whole) = Tracker::new(ref_f, settings).follow_own_and_whole(&live_f, &[]);
    for (i, row) in rows.iter().take(2).enumerate() {
        let r = Rect {
            x0: row[0],
            y0: row[1],
            x1: row[2],
            y1: row[3],
        };
        let hit = DenseTemplate::build(&ref_c, r).search(&live_c, r, whole);
        let cerr = (0.5 * (hit.rect.x0 + hit.rect.x1) - 0.5 * (row[4] + row[6]))
            .hypot(0.5 * (hit.rect.y0 + hit.rect.y1) - 0.5 * (row[5] + row[7]));
        assert!(cerr <= 2.0, "MLX {dtype:?} box {i} dense center err={cerr:.3}px");
    }

    // LiftFeat::load_mlx pooled_heatmap fast path agrees with pool_heatmap_8x8(full).
    let mut lf = LiftFeat::load_mlx(&mlx_weights(), dtype).unwrap();
    let (pooled, fw, fh, _) = lf.pooled_heatmap(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie).unwrap();
    let (want_pooled, ww, wh) = pool_heatmap_8x8(&ref_h, lie);
    assert_eq!((fw, fh), (ww, wh));
    assert!(
        max_abs_diff(&pooled, &want_pooled) <= heat_tol.max(1e-3),
        "MLX {dtype:?} pooled_heatmap diff={}",
        max_abs_diff(&pooled, &want_pooled)
    );

    // Shifted copy with box 2 locally defocused falls back to By::Dense; blank frame drops box.
    // Defocusing only box 2 keeps background corners sharp for global top-1024 selection so
    // box 2 reliably drops below the By::Own keypoint threshold on both Metal and ROCm FP16.
    let shifted_sharp = shift_rgb(&ref_rgb, NET_WIDTH, NET_HEIGHT, 24, 16);
    let mut shifted = shifted_sharp.clone();
    let bx0 = ((given_norm[2].x0 * (NET_WIDTH - 1) as f64).floor() as isize + 24 - 8).clamp(0, NET_WIDTH as isize - 1)
        as usize;
    let bx1 = ((given_norm[2].x1 * (NET_WIDTH - 1) as f64).ceil() as isize + 24 + 8).clamp(0, NET_WIDTH as isize - 1)
        as usize;
    let by0 = ((given_norm[2].y0 * (NET_HEIGHT - 1) as f64).floor() as isize + 16 - 8).clamp(0, NET_HEIGHT as isize - 1)
        as usize;
    let by1 = ((given_norm[2].y1 * (NET_HEIGHT - 1) as f64).ceil() as isize + 16 + 8).clamp(0, NET_HEIGHT as isize - 1)
        as usize;
    for y in by0..=by1 {
        for x in bx0..=bx1 {
            let mut acc = [0u32; 3];
            let mut cnt = 0u32;
            for dy in -3isize..=3 {
                let yy = (y as isize + dy).clamp(0, NET_HEIGHT as isize - 1) as usize;
                for dx in -3isize..=3 {
                    let xx = (x as isize + dx).clamp(0, NET_WIDTH as isize - 1) as usize;
                    let off = (yy * NET_WIDTH + xx) * 3;
                    for c in 0..3 {
                        acc[c] += shifted_sharp[off + c] as u32;
                    }
                    cnt += 1;
                }
            }
            let dst = (y * NET_WIDTH + x) * 3;
            for c in 0..3 {
                shifted[dst + c] = (acc[c] / cnt) as u8;
            }
        }
    }
    let shifted_frame = tracker
        .follow(&shifted, NET_WIDTH, NET_HEIGHT, &[given_norm[2]])
        .unwrap();
    let dense = shifted_frame.boxes[0]
        .as_ref()
        .expect("low-kp box on shifted scene should match via dense");
    assert_eq!(dense.by, By::Dense);
    assert_eq!(dense.agreed, 0);
    let blank = vec![128u8; NET_WIDTH * NET_HEIGHT * 3];
    assert!(
        tracker
            .follow(&blank, NET_WIDTH, NET_HEIGHT, &[given_norm[2]])
            .unwrap()
            .boxes[0]
            .is_none()
    );
}

#[test]
fn liftfeat_mlx_fp32_matches_pytorch_and_follows_boxes_on_the_gpu() {
    if absent("BARZ_LIFTFEAT_MLX") || absent("BARZ_LIFTFEAT_TESTDATA") {
        return;
    }
    if !barz_testing::gpu_present() {
        return;
    }
    verify_real_parity(LiftFeatDtype::Float32, 2e-3, 1e-4, 1.0);

    // Verify portable MLX graph matches Metal-kernel path on real weights.
    let ref_in = read_f32s("ref_input.f32");
    let metal = LiftFeatMlx::load(&mlx_weights(), LiftFeatDtype::Float32).unwrap();
    let portable = LiftFeatMlx::load_portable(&mlx_weights(), barz_mlx::Device::Gpu, LiftFeatDtype::Float32).unwrap();
    let (gm, hm, _) = metal.forward_nchw(&ref_in).unwrap();
    let (gp, hp, _) = portable.forward_nchw(&ref_in).unwrap();
    assert!(
        max_abs_diff(&gm, &gp) < 5e-4,
        "real portable vs metal desc diff={}",
        max_abs_diff(&gm, &gp)
    );
    assert!(
        max_abs_diff(&hm, &hp) < 5e-5,
        "real portable vs metal heat diff={}",
        max_abs_diff(&hm, &hp)
    );
}

#[test]
fn liftfeat_mlx_fp16_matches_pytorch_and_follows_boxes_on_the_gpu() {
    if absent("BARZ_LIFTFEAT_MLX") || absent("BARZ_LIFTFEAT_TESTDATA") {
        return;
    }
    if !barz_testing::gpu_present() {
        return;
    }
    // On macOS Metal, ref/live FP16 heatmap max_abs is ~8.9e-3 (bound 2e-2). On Linux
    // ROCm (gfx1151), FP16 conv2d rounding shifts a single sharp softmax peak to 3.16e-2
    // (mean_abs 4.92e-5, cos 0.999985, 278/279 matches, boxes within 1.21 px).
    let heat_tol = if cfg!(target_os = "macos") { 2e-2 } else { 4e-2 };
    verify_real_parity(LiftFeatDtype::Float16, 5e-3, heat_tol, 2.0);
}
