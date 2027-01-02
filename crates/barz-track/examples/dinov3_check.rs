//! Private real-weight verification of `barz_track::dinov3` against Hugging Face
//! `transformers`' float32 reference (`nix/testdata/dinov3-reference.nix`).
//!
//! Exits non-zero if `BARZ_DINOV3_VITS16` or `BARZ_DINOV3_REFERENCE_TESTDATA` is missing or
//! if any pre-committed pass limit is violated. Never skips.
//!
//! ```sh
//! BARZ_DINOV3_VITS16=... BARZ_DINOV3_REFERENCE_TESTDATA=... \
//!   cargo run --release -p barz-track --features mlx --example dinov3_check
//! ```
//!
//! Model acknowledgement: validated against Meta AI's DINOv3 ViT-S/16 pretrained on
//! LVD-1689M (`facebook/dinov3-vits16-pretrain-lvd1689m`, Meta DINOv3 License). Built with DINO.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_mlx::Device;
    use barz_track::dinov3::mlx::{Dinov3Mlx, Dtype};
    use barz_track::dinov3::{Features, Rgb8, compare_tokens, max_abs_diff, preprocess};
    use serde_json::Value;
    use std::path::PathBuf;

    // Pre-committed accuracy pass limits (fixed before the first real run; never widened).
    const PREPROCESS_MAX_ABS: f32 = 1e-4;
    const FP32_REF_PIXELS_MIN_COS: f64 = 0.99999;
    const FP32_REF_PIXELS_MAX_ABS: f32 = 5e-3;
    const FP32_REF_PIXELS_MEAN_ABS: f64 = 5e-4;
    const FP32_E2E_MIN_COS: f64 = 0.9999;
    const FP32_E2E_MAX_ABS: f32 = 2e-2;
    const FP32_E2E_MEAN_ABS: f64 = 2e-3;
    const FP16_E2E_MEAN_COS: f64 = 0.999;
    const FP16_E2E_MIN_COS: f64 = 0.995;
    const FP16_E2E_MEAN_ABS: f64 = 5e-2;
    // Translated 480x640 (30x40 patches) correspondence bounds (2-patch border excluded).
    const SHIFT_BORDER: usize = 2;
    const AMBIGUOUS_MARGIN: f64 = 0.01;
    const SHIFT_FP32_EXACT_MIN: f64 = 0.90;
    const SHIFT_FP16_VS_FP32_MIN: f64 = 0.95;

    // Enforce true float32 (no TF32) before MLX initializes.
    // SAFETY: single-threaded startup before any MLX call.
    unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };

    let model_dir = PathBuf::from(
        std::env::var_os("BARZ_DINOV3_VITS16")
            .expect("BARZ_DINOV3_VITS16 must point to the dinov3-vits16 store directory"),
    );
    let ref_dir = PathBuf::from(
        std::env::var_os("BARZ_DINOV3_REFERENCE_TESTDATA")
            .expect("BARZ_DINOV3_REFERENCE_TESTDATA must point to the dinov3 reference directory"),
    );

    let index: Value =
        serde_json::from_str(&std::fs::read_to_string(ref_dir.join("index.json")).expect("read index.json"))
            .expect("parse index.json");
    println!(
        "DINOv3 reference: repo={} commit={}",
        index["model"]["repo"].as_str().unwrap_or("?"),
        index["model"]["commit"].as_str().unwrap_or("?"),
    );
    println!(
        "  versions: transformers={} torch={} torchvision={} processor={} backend={} attn={}",
        index["versions"]["transformers"].as_str().unwrap_or("?"),
        index["versions"]["torch"].as_str().unwrap_or("?"),
        index["versions"]["torchvision"].as_str().unwrap_or("?"),
        index["versions"]["image_processor"].as_str().unwrap_or("?"),
        index["versions"]["image_backend"].as_str().unwrap_or("?"),
        index["versions"]["attn_implementation"].as_str().unwrap_or("?"),
    );

    let read_f32_file = |rel: &str| -> Vec<f32> {
        let bytes = std::fs::read(ref_dir.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };

    let read_png_rgb = |rel: &str| -> (usize, usize, Vec<u8>) {
        let file = std::fs::File::open(ref_dir.join(rel)).unwrap_or_else(|e| panic!("open {rel}: {e}"));
        let decoder = png::Decoder::new(std::io::BufReader::new(file));
        let mut reader = decoder.read_info().expect("decode png");
        let mut buf = vec![0u8; reader.output_buffer_size().expect("png size")];
        let info = reader.next_frame(&mut buf).expect("png frame");
        assert_eq!(info.color_type, png::ColorType::Rgb, "expected RGB PNG for {rel}");
        assert_eq!(info.bit_depth, png::BitDepth::Eight, "expected 8-bit PNG for {rel}");
        buf.truncate(info.buffer_size());
        (info.height as usize, info.width as usize, buf)
    };

    let flatten_features = |f: &Features| -> Vec<f32> {
        let mut out = Vec::with_capacity(f.cls.len() + f.registers.len() + f.patches.len());
        out.extend_from_slice(&f.cls);
        out.extend_from_slice(&f.registers);
        out.extend_from_slice(&f.patches);
        out
    };

    let mut enc_f32 = Dinov3Mlx::load(&model_dir, Device::Gpu, Dtype::Float32).expect("load FP32");
    let mut enc_f16 = Dinov3Mlx::load(&model_dir, Device::Gpu, Dtype::Float16).expect("load FP16");
    let pre_cfg = enc_f32.preprocess_config().clone();
    let hidden_size = enc_f32.config().hidden_size;

    let cases = index["cases"].as_array().expect("cases array");
    let mut failed = false;

    println!("\n== 1. Preprocessing + 2. Encoder (ref pixels) + 3. End-to-end FP32 & FP16 ==");
    println!(
        "| {:<15} | {:>9} | {:>10} | {:>16} | {:>16} | {:>17} | {:>17} |",
        "case", "HxW", "pre max|d|", "f32(ref) cos/max", "f32(e2e) cos/max", "f16 vs ref m/mean", "f16 vs f32 m/mean"
    );

    let mut shift_ref: std::collections::BTreeMap<String, Features> = Default::default();
    let mut shift_f32: std::collections::BTreeMap<String, Features> = Default::default();
    let mut shift_f16: std::collections::BTreeMap<String, Features> = Default::default();

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let h = case["height"].as_u64().unwrap() as usize;
        let w = case["width"].as_u64().unwrap() as usize;
        let hp = case["height_patches"].as_u64().unwrap() as usize;
        let wp = case["width_patches"].as_u64().unwrap() as usize;
        let prefix = case["prefix_tokens"].as_u64().unwrap() as usize;

        let (src_h, src_w, rgb_bytes) = read_png_rgb(case["image"].as_str().unwrap());
        let ref_pixels = read_f32_file(case["pixels"].as_str().unwrap());
        let ref_hidden = read_f32_file(case["hidden"].as_str().unwrap());

        let rgb = Rgb8 {
            width: src_w,
            height: src_h,
            pixels: &rgb_bytes,
        };
        let got_pixels = preprocess(rgb, h, w, &pre_cfg).expect("preprocess");
        let pre_max = max_abs_diff(&got_pixels, &ref_pixels).expect("finite preprocess pixels");

        let f32_from_ref = enc_f32.forward_nchw(&ref_pixels, h, w).expect("f32 from ref");
        assert_eq!((f32_from_ref.height_patches, f32_from_ref.width_patches), (hp, wp));
        assert_eq!(f32_from_ref.patches.len(), hp * wp * hidden_size);
        let r =
            compare_tokens(&flatten_features(&f32_from_ref), &ref_hidden, hidden_size).expect("finite f32(ref) tokens");

        let f32_e2e = enc_f32.forward_nchw(&got_pixels, h, w).expect("f32 e2e");
        let f32_e2e_flat = flatten_features(&f32_e2e);
        let e = compare_tokens(&f32_e2e_flat, &ref_hidden, hidden_size).expect("finite f32(e2e) tokens");

        let f16_e2e = enc_f16.forward_nchw(&got_pixels, h, w).expect("f16 e2e");
        let f16_e2e_flat = flatten_features(&f16_e2e);
        let h_ref = compare_tokens(&f16_e2e_flat, &ref_hidden, hidden_size).expect("finite f16 vs ref tokens");
        let h_f32 = compare_tokens(&f16_e2e_flat, &f32_e2e_flat, hidden_size).expect("finite f16 vs f32 tokens");

        println!(
            "| {:<15} | {:>4}x{:<4} | {:>10.6} | {:>8.6}/{:<7.5} | {:>8.6}/{:<7.5} | {:>8.6}/{:<8.6} | {:>8.6}/{:<8.6} |",
            name,
            h,
            w,
            pre_max,
            r.min_cos,
            r.max_abs,
            e.min_cos,
            e.max_abs,
            h_ref.min_cos,
            h_ref.mean_cos,
            h_f32.min_cos,
            h_f32.mean_cos
        );

        if !pre_max.is_finite() || pre_max > PREPROCESS_MAX_ABS {
            eprintln!("FAIL {name} {h}x{w}: preprocess max_abs {pre_max:.6} > {PREPROCESS_MAX_ABS}");
            failed = true;
        }
        if !r.min_cos.is_finite()
            || r.min_cos < FP32_REF_PIXELS_MIN_COS
            || !r.max_abs.is_finite()
            || r.max_abs > FP32_REF_PIXELS_MAX_ABS
            || !r.mean_abs.is_finite()
            || r.mean_abs > FP32_REF_PIXELS_MEAN_ABS
        {
            eprintln!(
                "FAIL {name} {h}x{w}: FP32(ref pixels) min_cos={:.6} max_abs={:.6} mean_abs={:.6}",
                r.min_cos, r.max_abs, r.mean_abs
            );
            failed = true;
        }
        if !e.min_cos.is_finite()
            || e.min_cos < FP32_E2E_MIN_COS
            || !e.max_abs.is_finite()
            || e.max_abs > FP32_E2E_MAX_ABS
            || !e.mean_abs.is_finite()
            || e.mean_abs > FP32_E2E_MEAN_ABS
        {
            eprintln!(
                "FAIL {name} {h}x{w}: FP32(e2e) min_cos={:.6} max_abs={:.6} mean_abs={:.6}",
                e.min_cos, e.max_abs, e.mean_abs
            );
            failed = true;
        }
        for (label, d) in [("FP16 vs ref", h_ref), ("FP16 vs FP32", h_f32)] {
            if !d.mean_cos.is_finite()
                || d.mean_cos < FP16_E2E_MEAN_COS
                || !d.min_cos.is_finite()
                || d.min_cos < FP16_E2E_MIN_COS
                || !d.mean_abs.is_finite()
                || d.mean_abs > FP16_E2E_MEAN_ABS
            {
                eprintln!(
                    "FAIL {name} {h}x{w}: {label} mean_cos={:.6} min_cos={:.6} mean_abs={:.6}",
                    d.mean_cos, d.min_cos, d.mean_abs
                );
                failed = true;
            }
        }

        if name == "shift_a" || name == "shift_b" {
            let ref_feat = Features {
                height_patches: hp,
                width_patches: wp,
                width: hidden_size,
                cls: ref_hidden[..hidden_size].to_vec(),
                registers: ref_hidden[hidden_size..prefix * hidden_size].to_vec(),
                patches: ref_hidden[prefix * hidden_size..].to_vec(),
            };
            shift_ref.insert(name.to_string(), ref_feat);
            shift_f32.insert(name.to_string(), f32_e2e);
            shift_f16.insert(name.to_string(), f16_e2e);
        }
    }

    // 4. Nontrivial translated-pair correspondence on 480x640 (30x40 patches).
    println!("\n== 4. Translated-pair correspondence (480x640 -> 30x40 patches, border={SHIFT_BORDER} excluded) ==");
    let dy = index["shift_pair"]["dy_patches"].as_u64().unwrap() as usize;
    let dx = index["shift_pair"]["dx_patches"].as_u64().unwrap() as usize;
    let (hp, wp) = (30usize, 40usize);
    assert_eq!(
        (shift_f32["shift_a"].height_patches, shift_f32["shift_a"].width_patches),
        (hp, wp)
    );
    assert_eq!(
        (shift_f32["shift_b"].height_patches, shift_f32["shift_b"].width_patches),
        (hp, wp)
    );

    // Returns for each interior patch in shift_b: (best_idx_in_a, margin_to_second_best).
    let match_b_to_a = |fa: &Features, fb: &Features| -> Vec<((usize, usize), usize, f64)> {
        let mut out = Vec::new();
        for by in SHIFT_BORDER..(hp - SHIFT_BORDER - dy) {
            for bx in SHIFT_BORDER..(wp - SHIFT_BORDER - dx) {
                let sims = fa.cosine_map(fb.patch(by, bx));
                let mut best = (0usize, f64::NEG_INFINITY);
                let mut second = f64::NEG_INFINITY;
                for (idx, &s) in sims.iter().enumerate() {
                    let s = s as f64;
                    assert!(
                        s.is_finite(),
                        "non-finite cosine similarity at patch ({by}, {bx}) -> {idx}"
                    );
                    if s > best.1 {
                        second = best.1;
                        best = (idx, s);
                    } else if s > second {
                        second = s;
                    }
                }
                out.push(((by, bx), best.0, best.1 - second));
            }
        }
        out
    };

    let m_ref = match_b_to_a(&shift_ref["shift_a"], &shift_ref["shift_b"]);
    let m_f32 = match_b_to_a(&shift_f32["shift_a"], &shift_f32["shift_b"]);
    let m_f16 = match_b_to_a(&shift_f16["shift_a"], &shift_f16["shift_b"]);

    let summarize_shift = |label: &str, matches: &[((usize, usize), usize, f64)]| -> f64 {
        let total = matches.len();
        let mut exact = 0usize;
        let mut within1 = 0usize;
        let mut ambig = 0usize;
        for &((by, bx), idx, margin) in matches {
            let (ay, ax) = (idx / wp, idx % wp);
            let (ty, tx) = (by + dy, bx + dx);
            if ay == ty && ax == tx {
                exact += 1;
            }
            if ay.abs_diff(ty) <= 1 && ax.abs_diff(tx) <= 1 {
                within1 += 1;
            }
            if margin < AMBIGUOUS_MARGIN {
                ambig += 1;
            }
        }
        let exact_rate = exact as f64 / total as f64;
        println!(
            "  {label:<10}: exact={exact}/{total} ({:.1}%), within-1={within1}/{total} ({:.1}%), ambiguous(margin<{AMBIGUOUS_MARGIN})={ambig}/{total}",
            exact_rate * 100.0,
            within1 as f64 / total as f64 * 100.0,
        );
        exact_rate
    };

    let _ref_exact = summarize_shift("ref(f32)", &m_ref);
    let f32_exact = summarize_shift("mlx(f32)", &m_f32);
    let _f16_exact = summarize_shift("mlx(f16)", &m_f16);

    let agree_unambig = |label: &str, a: &[((usize, usize), usize, f64)], b: &[((usize, usize), usize, f64)]| -> f64 {
        let mut unambig = 0usize;
        let mut same = 0usize;
        let mut ambig = 0usize;
        let mut ambig_same = 0usize;
        for (&(_, ia, ma), &(_, ib, mb)) in a.iter().zip(b) {
            if ma < AMBIGUOUS_MARGIN || mb < AMBIGUOUS_MARGIN {
                ambig += 1;
                ambig_same += usize::from(ia == ib);
            } else {
                unambig += 1;
                same += usize::from(ia == ib);
            }
        }
        let rate = same as f64 / unambig.max(1) as f64;
        println!(
            "  {label:<18}: unambiguous agree={same}/{unambig} ({:.1}%), ambiguous agree={ambig_same}/{ambig}",
            rate * 100.0,
        );
        rate
    };

    let _f32_vs_ref = agree_unambig("mlx(f32) vs ref", &m_f32, &m_ref);
    let f16_vs_f32 = agree_unambig("mlx(f16) vs f32", &m_f16, &m_f32);
    let _f16_vs_ref = agree_unambig("mlx(f16) vs ref", &m_f16, &m_ref);

    if f32_exact < SHIFT_FP32_EXACT_MIN {
        eprintln!("FAIL shift pair: mlx(f32) exact match rate {f32_exact:.4} < {SHIFT_FP32_EXACT_MIN}");
        failed = true;
    }
    if f16_vs_f32 < SHIFT_FP16_VS_FP32_MIN {
        eprintln!(
            "FAIL shift pair: mlx(f16) vs mlx(f32) unambiguous agreement {f16_vs_f32:.4} < {SHIFT_FP16_VS_FP32_MIN}"
        );
        failed = true;
    }

    if failed {
        std::process::exit(1);
    }
    println!("\nALL DINOv3 ViT-S/16 CHECKS PASSED.");
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("dinov3_check runs on MLX, on macOS");
    std::process::exit(1);
}
