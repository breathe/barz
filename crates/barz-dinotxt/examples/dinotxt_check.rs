//! Real-checkpoint parity verification and synchronized Mac GPU benchmark for `barz-dinotxt`.
//!
//! Usage:
//!   cargo run --release -p barz-dinotxt --features mlx --example dinotxt_check -- \
//!     --model-dir <converted-dir> \
//!     --verify <ref-dir> \
//!     --dtype bf16 --bench 20

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("dinotxt_check requires macOS with --features mlx");
    std::process::exit(1);
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use barz_dinotxt::mlx::{DinoTxtMlx, Dtype};
    use barz_dinotxt::{Rgb8, estimate_offline_storage, score_frame_cpu};
    use barz_mlx::{Device, Stream};
    use std::path::PathBuf;
    use std::time::Instant;

    let mut model_dir: Option<PathBuf> = None;
    let mut vocab_path: Option<PathBuf> = None;
    let mut verify_dir: Option<PathBuf> = None;
    let mut dtype = Dtype::Float32;
    let mut device = Device::Gpu;
    let mut bench_iters: usize = 0;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(args.next().ok_or("missing --model-dir value")?)),
            "--vocab" => vocab_path = Some(PathBuf::from(args.next().ok_or("missing --vocab value")?)),
            "--verify" => verify_dir = Some(PathBuf::from(args.next().ok_or("missing --verify value")?)),
            "--dtype" => {
                dtype = match args.next().ok_or("missing --dtype value")?.as_str() {
                    "f32" | "float32" => Dtype::Float32,
                    "bf16" | "bfloat16" => Dtype::BFloat16,
                    other => return Err(format!("unsupported dtype {other} (use f32 or bf16)").into()),
                }
            }
            "--device" => {
                device = match args.next().ok_or("missing --device value")?.as_str() {
                    "gpu" => Device::Gpu,
                    "cpu" => Device::Cpu,
                    other => return Err(format!("unsupported device {other}").into()),
                }
            }
            "--bench" => {
                bench_iters = args.next().ok_or("missing --bench value")?.parse()?;
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let model_dir = model_dir.ok_or("--model-dir is required")?;

    barz_mlx::reset_peak_memory();
    let t_load = Instant::now();
    let mut model = DinoTxtMlx::load(&model_dir, vocab_path.as_deref(), device, dtype)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    println!(
        "Loaded barz-dinotxt ({device:?}, {dtype:?}) in {load_ms:.1} ms | active={:.1} MiB peak={:.1} MiB | logit_scale.exp={:.6}",
        barz_mlx::active_memory() as f64 / (1024.0 * 1024.0),
        barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0),
        model.logit_scale_exp(),
    );

    if let Some(ref_dir) = verify_dir {
        let meta_text = std::fs::read_to_string(ref_dir.join("reference_meta.json"))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_text)?;
        let prompts: Vec<String> = meta["prompts"]
            .as_array()
            .ok_or("missing prompts in reference_meta.json")?
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        let prompt_refs: Vec<&str> = prompts.iter().map(String::as_str).collect();

        let s_cpu = Stream::new(Device::Cpu);
        let ref_tensors = s_cpu.load_safetensors(&ref_dir.join("reference.safetensors"))?;
        let get_f32 = |name: &str| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let a = ref_tensors
                .get(name)
                .ok_or_else(|| format!("missing ref tensor {name}"))?;
            Ok(s_cpu.to_f32(a)?)
        };

        // 1. Verify CLIP BPE tokenization bit-for-bit against upstream reference.
        let tok = model.tokenizer().ok_or("tokenizer required for --verify")?;
        let got_tokens = tok.tokenize(&prompt_refs);
        let ref_tokens_f = get_f32("prompt_tokens")?;
        let ref_tokens: Vec<i32> = ref_tokens_f.iter().map(|&v| v as i32).collect();
        let mut tok_mismatches = 0usize;
        for (p_idx, row) in got_tokens.iter().enumerate() {
            let ref_row = &ref_tokens[p_idx * 77..(p_idx + 1) * 77];
            if row.as_slice() != ref_row {
                eprintln!("TOKEN MISMATCH prompt[{p_idx}] ({:?}):", prompts[p_idx]);
                for k in 0..77 {
                    if row[k] != ref_row[k] {
                        eprintln!("  pos {k}: got={} ref={}", row[k], ref_row[k]);
                    }
                }
                tok_mismatches += 1;
            }
        }
        println!(
            "Tokenizer parity: {}/{} prompts exact",
            prompts.len() - tok_mismatches,
            prompts.len()
        );
        if tok_mismatches > 0 {
            return Err(format!("{tok_mismatches} prompt tokenizations disagreed with upstream").into());
        }

        // 2. Verify logit_scale, text_raw, text_norm_2048, and text_patch_half_norm_1024 separately.
        let ref_logit_scale = get_f32("logit_scale")?[0];
        let ls_err = (model.logit_scale() - ref_logit_scale).abs();
        let ls_exp_err = (model.logit_scale_exp() - ref_logit_scale.exp()).abs();
        println!("logit_scale err={ls_err:.3e}, logit_scale.exp() err={ls_exp_err:.3e}");

        let t_cold_text = Instant::now();
        let cached_text = model.encode_text_cached(&prompt_refs)?;
        let cold_text_ms = t_cold_text.elapsed().as_secs_f64() * 1e3;
        let text_cpu = model.text_to_cpu(&cached_text)?;

        let text_raw_err = max_abs(&text_cpu.raw, &get_f32("text_raw_2048")?);
        let text_norm_err = max_abs(&text_cpu.global_norm, &get_f32("text_norm_2048")?);
        let text_half_err = max_abs(&text_cpu.patch_half_norm, &get_f32("text_patch_half_norm_1024")?);
        let text_norm_cos = min_row_cos(&text_cpu.global_norm, &get_f32("text_norm_2048")?, 2048);
        let text_half_cos = min_row_cos(&text_cpu.patch_half_norm, &get_f32("text_patch_half_norm_1024")?, 1024);
        println!(
            "Text tower ({} prompts, cold {cold_text_ms:.2} ms): raw_max_abs={text_raw_err:.3e} | global_norm_max_abs={text_norm_err:.3e} (min_cos={text_norm_cos:.6}) | patch_half_norm_max_abs={text_half_err:.3e} (min_cos={text_half_cos:.6})",
            prompts.len()
        );

        if ![
            ls_err,
            ls_exp_err,
            text_raw_err,
            text_norm_err,
            text_half_err,
            text_norm_cos,
            text_half_cos,
        ]
        .iter()
        .all(|x| x.is_finite())
            || ls_err > 1e-5
            || ls_exp_err > 1e-3
            || text_norm_cos < 0.998
            || text_half_cos < 0.998
        {
            return Err("text tower or logit scale parity failure".into());
        }

        // 3. Verify square (224x224) and non-square (224x336) images: backbone, head, global logits,
        //    and derived patch cosine maps separately.
        for case in meta["cases"]
            .as_array()
            .filter(|c| !c.is_empty())
            .ok_or("missing cases")?
        {
            let name = case["name"].as_str().unwrap();
            let h = case["height"].as_u64().unwrap() as usize;
            let w = case["width"].as_u64().unwrap() as usize;
            let rgb_f = get_f32(&format!("{name}.rgb_u8"))?;
            let rgb_u8: Vec<u8> = rgb_f.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
            let rgb = Rgb8 {
                width: w,
                height: h,
                pixels: &rgb_u8,
            };

            let (bb_cls, bb_reg, bb_pat) = model.debug_backbone_features(rgb, Some((h, w)))?;
            let bb_cls_err = max_abs(&bb_cls, &get_f32(&format!("{name}.backbone_cls"))?);
            let bb_reg_err = max_abs(&bb_reg, &get_f32(&format!("{name}.backbone_reg"))?);
            let bb_pat_err = max_abs(&bb_pat, &get_f32(&format!("{name}.backbone_patches"))?);

            let t_cold_img = Instant::now();
            let cached_frame = model.encode_image_cached(rgb, Some((h, w)))?;
            let cold_img_ms = t_cold_img.elapsed().as_secs_f64() * 1e3;
            let frame_cpu = model.frame_to_cpu(&cached_frame)?;

            let ref_img_glob = get_f32(&format!("{name}.image_global_norm_2048"))?;
            let ref_img_pat = get_f32(&format!("{name}.head_patches_norm_1024"))?;
            let img_glob_err = max_abs(&frame_cpu.global_norm, &ref_img_glob);
            let img_pat_err = max_abs(&frame_cpu.patches_norm, &ref_img_pat);
            let (img_glob_cos, _) = cos_stats(&frame_cpu.global_norm, &ref_img_glob, 2048);
            let (img_pat_min_cos, img_pat_mean_cos) = cos_stats(&frame_cpu.patches_norm, &ref_img_pat, 1024);

            let (gl_gpu, pm_gpu) = model.score_cached(&cached_frame, &cached_text)?;
            let (gl_cpu, pm_cpu) = score_frame_cpu(&frame_cpu, &text_cpu)?;
            let ref_logits = get_f32(&format!("{name}.global_logits"))?;
            let ref_patch_cos = get_f32(&format!("{name}.patch_cosine"))?;

            let logits_err = max_abs(&gl_gpu.logits, &ref_logits);
            let patch_cos_err = max_abs(&pm_gpu.cosines, &ref_patch_cos);
            let gpu_vs_cpu_logits = max_abs(&gl_gpu.logits, &gl_cpu.logits);
            let gpu_vs_cpu_patch = max_abs(&pm_gpu.cosines, &pm_cpu.cosines);

            println!(
                "Case {name} ({h}x{w}, grid {}x{}, cold {cold_img_ms:.2} ms):\n  backbone_max_abs: cls={bb_cls_err:.3e} reg={bb_reg_err:.3e} patches={bb_pat_err:.3e}\n  head_max_abs:     global_norm={img_glob_err:.3e} (cos={img_glob_cos:.6}) patches_norm={img_pat_err:.3e} (mean_cos={img_pat_mean_cos:.6} min_cos={img_pat_min_cos:.6})\n  global_logits:    max_abs={logits_err:.3e} (gpu_vs_cpu={gpu_vs_cpu_logits:.3e})\n  patch_cosine:     max_abs={patch_cos_err:.3e} (gpu_vs_cpu={gpu_vs_cpu_patch:.3e})",
                cached_frame.grid_h, cached_frame.grid_w
            );

            let tf32_disabled = std::env::var("MLX_ENABLE_TF32").ok().as_deref() == Some("0");
            let (min_glob_cos, min_pat_mean_cos, tol_logits, tol_patch) = match dtype {
                Dtype::Float32 if tf32_disabled || device == Device::Cpu => (0.999_999, 0.999_999, 1e-3, 1e-4),
                Dtype::Float32 => (0.999, 0.999, 0.10, 1e-2),
                Dtype::BFloat16 => (0.998, 0.990, 0.50, 5e-2),
            };
            let all_finite = bb_cls_err.is_finite()
                && bb_reg_err.is_finite()
                && bb_pat_err.is_finite()
                && img_glob_err.is_finite()
                && img_pat_err.is_finite()
                && img_glob_cos.is_finite()
                && img_pat_mean_cos.is_finite()
                && img_pat_min_cos.is_finite()
                && logits_err.is_finite()
                && patch_cos_err.is_finite()
                && gpu_vs_cpu_logits.is_finite()
                && gpu_vs_cpu_patch.is_finite();
            if !all_finite
                || img_glob_cos < min_glob_cos
                || img_pat_mean_cos < min_pat_mean_cos
                || logits_err > tol_logits
                || patch_cos_err > tol_patch
            {
                return Err(format!(
                    "parity failure on {name} ({dtype:?}): finite={all_finite} glob_cos={img_glob_cos:.6} pat_mean_cos={img_pat_mean_cos:.6} pat_min_cos={img_pat_min_cos:.6} logits={logits_err:.3e} patch_cos={patch_cos_err:.3e}"
                )
                .into());
            }
        }
    }

    if bench_iters > 0 {
        println!("\n=== Synchronized Benchmark ({device:?}, {dtype:?}, iters={bench_iters}) ===");
        let single_prompt = ["a red sports car driving on a coastal highway"];
        let sixteen_prompts: Vec<String> = (0..16).map(|i| format!("a photo of object class {i}")).collect();
        let sixteen_refs: Vec<&str> = sixteen_prompts.iter().map(String::as_str).collect();

        // Cold first prompt encoding (if --verify wasn't run) + warm 1-prompt & 16-prompt timings.
        let t_p1_cold = Instant::now();
        let cached_p1 = model.encode_text_cached(&single_prompt)?;
        let p1_cold_ms = t_p1_cold.elapsed().as_secs_f64() * 1e3;

        let mut p1_warm = Vec::with_capacity(bench_iters);
        for _ in 0..3 {
            let _ = model.encode_text_cached(&single_prompt)?;
        }
        for _ in 0..bench_iters {
            let t = Instant::now();
            let _ = model.encode_text_cached(&single_prompt)?;
            p1_warm.push(t.elapsed().as_secs_f64() * 1e3);
        }

        let mut p16_warm = Vec::with_capacity(bench_iters);
        let cached_p16 = model.encode_text_cached(&sixteen_refs)?;
        for _ in 0..bench_iters {
            let t = Instant::now();
            let _ = model.encode_text_cached(&sixteen_refs)?;
            p16_warm.push(t.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "Text encode 1 prompt:  first={p1_cold_ms:.2} ms | warm med={:.2} ms p95={:.2} ms",
            median(&p1_warm),
            p95(&p1_warm)
        );
        println!(
            "Text encode 16 prompts: warm med={:.2} ms p95={:.2} ms ({:.2} ms/prompt)",
            median(&p16_warm),
            p95(&p16_warm),
            median(&p16_warm) / 16.0
        );

        for &(h, w) in &[(224usize, 224usize), (224, 336), (384, 512), (512, 512)] {
            let pixels = vec![128u8; h * w * 3];
            let rgb = Rgb8 {
                width: w,
                height: h,
                pixels: &pixels,
            };

            let t_img_cold = Instant::now();
            let cached_frame = model.encode_image_cached(rgb, Some((h, w)))?;
            let img_cold_ms = t_img_cold.elapsed().as_secs_f64() * 1e3;

            let mut img_warm = Vec::with_capacity(bench_iters);
            for _ in 0..3 {
                let _ = model.encode_image_cached(rgb, Some((h, w)))?;
            }
            for _ in 0..bench_iters {
                let t = Instant::now();
                let _ = model.encode_image_cached(rgb, Some((h, w)))?;
                img_warm.push(t.elapsed().as_secs_f64() * 1e3);
            }

            // Offline batched 8-frame encode
            let batch_rgbs = vec![rgb; 8];
            let _ = model.encode_images_batch(&batch_rgbs, (h, w))?;
            let mut batch_warm = Vec::with_capacity(bench_iters.min(8));
            for _ in 0..bench_iters.min(8) {
                let t = Instant::now();
                let _ = model.encode_images_batch(&batch_rgbs, (h, w))?;
                batch_warm.push(t.elapsed().as_secs_f64() * 1e3);
            }

            // Cached scoring against 1 prompt and 16 prompts (no vision pass!)
            let mut score1_warm = Vec::with_capacity(bench_iters);
            let mut score16_warm = Vec::with_capacity(bench_iters);
            let _ = model.score_cached(&cached_frame, &cached_p1)?;
            let _ = model.score_cached(&cached_frame, &cached_p16)?;
            for _ in 0..bench_iters {
                let t = Instant::now();
                let _ = model.score_cached(&cached_frame, &cached_p1)?;
                score1_warm.push(t.elapsed().as_secs_f64() * 1e3);

                let t2 = Instant::now();
                let _ = model.score_cached(&cached_frame, &cached_p16)?;
                score16_warm.push(t2.elapsed().as_secs_f64() * 1e3);
            }

            let est_2fps = estimate_offline_storage(cached_frame.grid_h, cached_frame.grid_w, 1024, 2.0, 16);
            let est_24fps = estimate_offline_storage(cached_frame.grid_h, cached_frame.grid_w, 1024, 24.0, 16);
            let est_30fps = estimate_offline_storage(cached_frame.grid_h, cached_frame.grid_w, 1024, 30.0, 16);

            let retarget_1min_24fps_ms = median(&p1_warm) + median(&score1_warm) * 1440.0;
            println!(
                "Frame {h}x{w} (grid {}x{}, {} patches):\n  live 1-frame encode: cold={img_cold_ms:.2} ms | warm med={:.2} ms p95={:.2} ms\n  offline batch=8:     med={:.2} ms ({:.2} ms/frame)\n  cached score (1p):   med={:.3} ms p95={:.3} ms\n  cached score (16p):  med={:.3} ms p95={:.3} ms\n  storage f16 emb vs 16-prompt maps:\n    2 fps:  {:.1} MiB/min vs {:.2} MiB/min\n    24 fps: {:.1} MiB/min vs {:.2} MiB/min (retarget 1 min new prompt: ~{:.1} ms)\n    30 fps: {:.1} MiB/min vs {:.2} MiB/min",
                cached_frame.grid_h,
                cached_frame.grid_w,
                cached_frame.grid_h * cached_frame.grid_w,
                median(&img_warm),
                p95(&img_warm),
                median(&batch_warm),
                median(&batch_warm) / 8.0,
                median(&score1_warm),
                p95(&score1_warm),
                median(&score16_warm),
                p95(&score16_warm),
                est_2fps.embedding_bytes_per_minute_f16 as f64 / (1024.0 * 1024.0),
                est_2fps.map_bytes_per_minute_f16 as f64 / (1024.0 * 1024.0),
                est_24fps.embedding_bytes_per_minute_f16 as f64 / (1024.0 * 1024.0),
                est_24fps.map_bytes_per_minute_f16 as f64 / (1024.0 * 1024.0),
                retarget_1min_24fps_ms,
                est_30fps.embedding_bytes_per_minute_f16 as f64 / (1024.0 * 1024.0),
                est_30fps.map_bytes_per_minute_f16 as f64 / (1024.0 * 1024.0),
            );
        }
        println!(
            "MLX memory after bench: active={:.1} MiB peak={:.1} MiB",
            barz_mlx::active_memory() as f64 / (1024.0 * 1024.0),
            barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0),
        );
    }

    Ok(())
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch {} vs {}", a.len(), b.len());
    let mut best = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return f32::NAN;
        }
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn min_row_cos(a: &[f32], b: &[f32], dim: usize) -> f32 {
    cos_stats(a, b, dim).0
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn cos_stats(a: &[f32], b: &[f32], dim: usize) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut min_c = 1.0f64;
    let mut sum_c = 0.0f64;
    let mut count = 0usize;
    for (ra, rb) in a.chunks_exact(dim).zip(b.chunks_exact(dim)) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            if !x.is_finite() || !y.is_finite() {
                return (f32::NAN, f32::NAN);
            }
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        let c = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        if !c.is_finite() {
            return (f32::NAN, f32::NAN);
        }
        if c < min_c {
            min_c = c;
        }
        sum_c += c;
        count += 1;
    }
    (min_c as f32, (sum_c / count.max(1) as f64) as f32)
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn p95(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(v.len() - 1);
    v[idx]
}
