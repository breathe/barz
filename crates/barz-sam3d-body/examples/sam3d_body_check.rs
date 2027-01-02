//! Runnable end-to-end example and local numerical parity / latency verifier for
//! `barz-sam3d-body` on macOS MLX.
//!
//! Usage (run in `provable shell --`):
//!   # 1. Verify numerical parity & benchmark latency against local CPU float32 PyTorch reference:
//!   cargo run --release -p barz-sam3d-body --features mlx --example sam3d_body_check -- \
//!       --model-dir /path/to/sam3d-body-converted \
//!       --mhr-assets /path/to/mhr-v1.2.2/assets \
//!       --verify /path/to/sam3d-body-ref/reference.safetensors \
//!       --dtype f16 --mode both --bench 5
//!
//!   # 2. Run end-to-end inference on a local PNG image (or synthetic mannequin if --image omitted)
//!   #    and write a posed 3D mesh (.obj):
//!   cargo run --release -p barz-sam3d-body --features mlx --example sam3d_body_check -- \
//!       --model-dir /path/to/sam3d-body-converted \
//!       --mhr-assets /path/to/mhr-v1.2.2/assets \
//!       --image /path/to/person.png --bbox 100,40,500,720 \
//!       --lod 1 --dtype f16 --mode body --out-obj /tmp/person.obj

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("sam3d_body_check requires macOS with `--features mlx`");
    std::process::exit(1);
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    mac::run()
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mac {
    use barz_mlx::{Device, Stream};
    use barz_sam3d_body::mlx::{Dtype, Sam3dBodyMlx};
    use barz_sam3d_body::{BBox, BodyEstimate, CameraIntrinsics, InferenceMode, write_obj};
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    struct Args {
        model_dir: PathBuf,
        mhr_assets: PathBuf,
        verify: Option<PathBuf>,
        image: Option<PathBuf>,
        bbox: Option<BBox>,
        out_obj: Option<PathBuf>,
        lod: u8,
        device: Device,
        dtype: Dtype,
        mode: String,
        bench: usize,
        camera_space_obj: bool,
    }

    fn parse_args() -> Result<Args, Box<dyn std::error::Error>> {
        let mut model_dir: Option<PathBuf> = None;
        let mut mhr_assets: Option<PathBuf> = None;
        let mut verify: Option<PathBuf> = None;
        let mut image: Option<PathBuf> = None;
        let mut bbox: Option<BBox> = None;
        let mut out_obj: Option<PathBuf> = None;
        let mut lod: u8 = 1;
        let mut device = Device::Gpu;
        let mut dtype = Dtype::Float16;
        let mut mode = "body".to_string();
        let mut bench: usize = 0;
        let mut camera_space_obj = false;

        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--model-dir" => model_dir = Some(PathBuf::from(it.next().ok_or("missing --model-dir")?)),
                "--mhr-assets" => mhr_assets = Some(PathBuf::from(it.next().ok_or("missing --mhr-assets")?)),
                "--verify" => verify = Some(PathBuf::from(it.next().ok_or("missing --verify")?)),
                "--image" => image = Some(PathBuf::from(it.next().ok_or("missing --image")?)),
                "--bbox" => {
                    let s = it.next().ok_or("missing --bbox")?;
                    let vals: Vec<f32> = s
                        .split(',')
                        .map(|p| p.trim().parse::<f32>())
                        .collect::<Result<_, _>>()?;
                    if vals.len() != 4 {
                        return Err("--bbox expects x1,y1,x2,y2".into());
                    }
                    bbox = Some(BBox::new(vals[0], vals[1], vals[2], vals[3])?);
                }
                "--out-obj" => out_obj = Some(PathBuf::from(it.next().ok_or("missing --out-obj")?)),
                "--lod" => lod = it.next().ok_or("missing --lod")?.parse()?,
                "--device" => {
                    let d = it.next().ok_or("missing --device")?;
                    device = match d.as_str() {
                        "gpu" => Device::Gpu,
                        "cpu" => Device::Cpu,
                        _ => return Err(format!("unknown --device {d:?}").into()),
                    };
                }
                "--dtype" => {
                    let d = it.next().ok_or("missing --dtype")?;
                    dtype = match d.as_str() {
                        "f32" | "float32" => Dtype::Float32,
                        "f16" | "float16" => Dtype::Float16,
                        "bf16" | "bfloat16" => Dtype::BFloat16,
                        _ => return Err(format!("unknown --dtype {d:?}").into()),
                    };
                }
                "--mode" => {
                    mode = it.next().ok_or("missing --mode")?;
                    if !matches!(mode.as_str(), "body" | "full" | "both") {
                        return Err(format!("--mode must be body, full, or both; got {mode:?}").into());
                    }
                }
                "--bench" => bench = it.next().ok_or("missing --bench")?.parse()?,
                "--camera-space-obj" => camera_space_obj = true,
                other => return Err(format!("unknown argument {other:?}").into()),
            }
        }

        Ok(Args {
            model_dir: model_dir.ok_or("required: --model-dir <path>")?,
            mhr_assets: mhr_assets.ok_or("required: --mhr-assets <path>")?,
            verify,
            image,
            bbox,
            out_obj,
            lod,
            device,
            dtype,
            mode,
            bench,
            camera_space_obj,
        })
    }

    fn load_png_rgb(path: &Path) -> Result<(Vec<u8>, usize, usize), Box<dyn std::error::Error>> {
        let mut decoder = png::Decoder::new(std::io::BufReader::new(File::open(path)?));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info()?;
        let mut buf = vec![0u8; reader.output_buffer_size().ok_or("unknown png buffer size")?];
        let info = reader.next_frame(&mut buf)?;
        let bytes = &buf[..info.buffer_size()];
        let w = info.width as usize;
        let h = info.height as usize;
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in bytes.as_chunks::<4>().0 {
                    out.extend_from_slice(&px[..3]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity(w * h * 3);
                for &g in bytes {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in bytes.as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0]]);
                }
                out
            }
            other => return Err(format!("unsupported PNG color type {other:?}").into()),
        };
        Ok((rgb, w, h))
    }

    fn make_synthetic_mannequin(w: usize, h: usize) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        for y in 0..h {
            let yf = y as f32 / (h - 1) as f32;
            for x in 0..w {
                let xf = x as f32 / (w - 1) as f32;
                let torso = (xf - 0.50).abs() < 0.11 && yf > 0.28 && yf < 0.62;
                let dy = (yf - 0.20) * (h as f32 / w as f32);
                let head = (xf - 0.50).powi(2) + dy * dy < 0.055 * 0.055;
                let larm = xf > 0.28 && xf < 0.39 && yf > 0.30 && yf < 0.44;
                let rarm = xf > 0.61 && xf < 0.72 && yf > 0.30 && yf < 0.44;
                let lleg = xf > 0.41 && xf < 0.48 && yf > 0.62 && yf < 0.88;
                let rleg = xf > 0.52 && xf < 0.59 && yf > 0.62 && yf < 0.88;
                let (r, g, b) = if torso || head || larm || rarm || lleg || rleg {
                    (0.82, 0.68, 0.56)
                } else {
                    (
                        0.25 + 0.35 * (xf * 6.0).sin() * (yf * 4.0).cos() + 0.2 * yf,
                        0.30 + 0.25 * (xf * 5.0 + 0.5).cos() + 0.2 * (1.0 - xf),
                        0.35 + 0.20 * ((xf + yf) * 7.0).sin(),
                    )
                };
                let dst = (y * w + x) * 3;
                out[dst] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                out[dst + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                out[dst + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    fn compare_vecs(name: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{name} length mismatch");
        let mut max_abs = 0.0f64;
        let mut sum_abs = 0.0f64;
        let mut dot = 0.0f64;
        let mut ng = 0.0f64;
        let mut nw = 0.0f64;
        for (&g, &w) in got.iter().zip(want.iter()) {
            assert!(g.is_finite() && w.is_finite(), "{name} contains non-finite values");
            let gf = g as f64;
            let wf = w as f64;
            let d = (gf - wf).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d;
            dot += gf * wf;
            ng += gf * gf;
            nw += wf * wf;
        }
        let mean_abs = sum_abs / (got.len().max(1) as f64);
        let cos = if ng > 0.0 && nw > 0.0 {
            dot / (ng.sqrt() * nw.sqrt())
        } else if ng == nw {
            1.0
        } else {
            0.0
        };
        println!("  {name:24} max_abs={max_abs:.6e}  mean_abs={mean_abs:.6e}  cos={cos:.8}");
    }

    fn compare_nchw_vs_nhwc(name: &str, got_nhwc: &[f32], want_nchw: &[f32], h: usize, w: usize, c: usize) {
        let mut want_nhwc = vec![0.0f32; h * w * c];
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    want_nhwc[(y * w + x) * c + ch] = want_nchw[(ch * h + y) * w + x];
                }
            }
        }
        compare_vecs(name, got_nhwc, &want_nhwc);
    }

    fn compare_vec3_mm(name: &str, got: &[[f32; 3]], want_flat: &[f32]) {
        assert_eq!(got.len() * 3, want_flat.len(), "{name} length mismatch");
        let mut max_mm = 0.0f64;
        let mut sum_mm = 0.0f64;
        for (i, g) in got.iter().enumerate() {
            let dx = (g[0] - want_flat[i * 3]) as f64;
            let dy = (g[1] - want_flat[i * 3 + 1]) as f64;
            let dz = (g[2] - want_flat[i * 3 + 2]) as f64;
            let dist_mm = (dx * dx + dy * dy + dz * dz).sqrt() * 1000.0;
            assert!(dist_mm.is_finite(), "{name} contains non-finite values");
            if dist_mm > max_mm {
                max_mm = dist_mm;
            }
            sum_mm += dist_mm;
        }
        let mean_mm = sum_mm / (got.len().max(1) as f64);
        println!("  {name:24} mean_err={mean_mm:.4} mm  max_err={max_mm:.4} mm");
    }

    fn compare_estimate(
        label: &str,
        est: &BodyEstimate,
        ref_t: &std::collections::BTreeMap<String, barz_mlx::Array>,
        s: &Stream,
        pfx: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        println!("[parity: {label}]");
        let mp_ref = s.to_f32(&ref_t[&format!("{pfx}_mhr_model_params")])?;
        let sh_ref = s.to_f32(&ref_t[&format!("{pfx}_shape")])?;
        let ct_ref = s.to_f32(&ref_t[&format!("{pfx}_pred_cam_t")])?;
        let kp3_ref = s.to_f32(&ref_t[&format!("{pfx}_keypoints_3d")])?;
        let kp2_ref = s.to_f32(&ref_t[&format!("{pfx}_keypoints_2d")])?;
        let jc_ref = s.to_f32(&ref_t[&format!("{pfx}_joint_coords")])?;
        compare_vecs("mhr_model_params", &est.mhr_model_params, &mp_ref);
        compare_vecs("shape_params", &est.shape_params, &sh_ref);
        compare_vecs("pred_cam_t", &est.pred_cam_t, &ct_ref);
        compare_vec3_mm("keypoints_3d", &est.keypoints_3d, &kp3_ref);
        compare_vec3_mm("joint_coords", &est.joint_coords, &jc_ref);
        let kp2_flat: Vec<f32> = est.keypoints_2d.iter().flat_map(|p| *p).collect();
        compare_vecs("keypoints_2d (px)", &kp2_flat, &kp2_ref);
        if est.vertices.len() * 3 == ref_t[&format!("{pfx}_vertices")].shape().iter().product::<i32>() as usize {
            let v_ref = s.to_f32(&ref_t[&format!("{pfx}_vertices")])?;
            compare_vec3_mm("vertices (LOD 1)", &est.vertices, &v_ref);
        } else {
            println!("Vertex comparison skipped because mesh sizes differ. Use --lod 1 for the reference mesh.");
        }
        Ok(())
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let args = parse_args()?;
        barz_mlx::reset_peak_memory();
        let t_load = Instant::now();
        let model = Sam3dBodyMlx::load(&args.model_dir, &args.mhr_assets, args.lod, args.device, args.dtype)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        println!(
            "loaded SAM 3D Body ({:?}, {:?}, output LOD {}) in {:.1} ms (active={:.1} MiB, peak={:.1} MiB)",
            args.device,
            args.dtype,
            args.lod,
            load_ms,
            barz_mlx::active_memory() as f64 / (1024.0 * 1024.0),
            barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0),
        );

        let (rgb, width, height, bbox, cam_int, ref_tensors) = if let Some(ref ref_path) = args.verify {
            let s = Stream::new(Device::Cpu);
            let ref_t = s.load_safetensors(ref_path)?;
            let img_a = &ref_t["input_rgb"];
            let img_shape = img_a.shape();
            let h = img_shape[0] as usize;
            let w = img_shape[1] as usize;
            let img_f = s.to_f32(img_a)?;
            let rgb: Vec<u8> = img_f.into_iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect();
            let bb = s.to_f32(&ref_t["bbox"])?;
            let bbox = BBox::new(bb[0], bb[1], bb[2], bb[3])?;
            let ci = s.to_f32(&ref_t["cam_int"])?;
            let cam_int = CameraIntrinsics {
                fx: ci[0],
                fy: ci[4],
                cx: ci[2],
                cy: ci[5],
            };
            (rgb, w, h, bbox, Some(cam_int), Some((s, ref_t)))
        } else if let Some(ref img_path) = args.image {
            let (rgb, w, h) = load_png_rgb(img_path)?;
            let bbox = match args.bbox {
                Some(b) => b,
                None => BBox::new(0.0, 0.0, w as f32, h as f32)?,
            };
            (rgb, w, h, bbox, None, None)
        } else {
            let (w, h) = (640, 480);
            let rgb = make_synthetic_mannequin(w, h);
            let bbox = match args.bbox {
                Some(b) => b,
                None => BBox::new(w as f32 * 0.22, h as f32 * 0.10, w as f32 * 0.78, h as f32 * 0.92)?,
            };
            (rgb, w, h, bbox, None, None)
        };

        let modes: Vec<(&str, InferenceMode)> = match args.mode.as_str() {
            "body" => vec![("body", InferenceMode::BodyOnly)],
            "full" => vec![("full", InferenceMode::Full)],
            "both" => vec![("body", InferenceMode::BodyOnly), ("full", InferenceMode::Full)],
            _ => unreachable!(),
        };

        let mut last_est: Option<BodyEstimate> = None;
        for (name, imode) in modes {
            let t0 = Instant::now();
            let (est, debug) = model.estimate_with_debug(
                &rgb,
                width,
                height,
                bbox,
                cam_int,
                imode,
                ref_tensors.is_some() && name == "body",
            )?;
            let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let crops = if imode == InferenceMode::BodyOnly { 1 } else { 3 };
            println!(
                "mode={name} ({crops} crop(s)): cold={first_ms:.2} ms  verts={}  faces={}  cam_t=[{:.4}, {:.4}, {:.4}]",
                est.vertices.len(),
                est.faces.len(),
                est.pred_cam_t[0],
                est.pred_cam_t[1],
                est.pred_cam_t[2],
            );

            if let (Some((s, ref_t)), Some(dbg)) = (&ref_tensors, debug) {
                let [iw, ih] = model.config().image_size;
                let (gh, gw) = model.config().grid_size();
                let d = model.config().backbone.embed_dim;
                println!(
                    "  stages (1 body crop): backbone+ray={:.2} ms  decoder+subset_mhr={:.2} ms  full_mhr_mesh={:.2} ms",
                    dbg.backbone_ms, dbg.decoder_ms, dbg.mhr_mesh_ms
                );
                println!("[parity: intermediates]");
                let xn_ref = s.to_f32(&ref_t["x_norm"])?;
                compare_nchw_vs_nhwc("x_norm", &dbg.x_norm_nhwc, &xn_ref, ih, iw, 3);
                let bb_ref = s.to_f32(&ref_t["backbone_out"])?;
                compare_nchw_vs_nhwc("backbone_out", &dbg.backbone_nhwc, &bb_ref, gh, gw, d);
                let ray_ref = s.to_f32(&ref_t["ray_out"])?;
                compare_nchw_vs_nhwc("ray_out", &dbg.ray_out_nhwc, &ray_ref, gh, gw, d);
            }

            if let Some((s, ref_t)) = &ref_tensors {
                if !ref_t.contains_key(&format!("{name}_vertices")) {
                    return Err(format!("reference has no {name} outputs, check --mode").into());
                }
                compare_estimate(name, &est, ref_t, s, name)?;
            }

            if args.bench > 0 {
                // Warmup pass before timing.
                let _ = model.estimate(&rgb, width, height, bbox, cam_int, imode)?;
                let mut times = Vec::with_capacity(args.bench);
                for _ in 0..args.bench {
                    let tb = Instant::now();
                    let _ = model.estimate(&rgb, width, height, bbox, cam_int, imode)?;
                    times.push(tb.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[times.len() / 2];
                let p95 = times[((times.len() as f64 * 0.95).ceil() as usize)
                    .saturating_sub(1)
                    .min(times.len() - 1)];
                println!(
                    "  bench ({} runs, {crops} crop(s), LOD {}): median={med:.2} ms  p95={p95:.2} ms  min={:.2} ms  peak={:.1} MiB",
                    args.bench,
                    args.lod,
                    times[0],
                    barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0),
                );
                if imode == InferenceMode::BodyOnly
                    && let (_, Some(wdbg)) =
                        model.estimate_with_debug(&rgb, width, height, bbox, cam_int, imode, true)?
                {
                    println!(
                        "  warm stages (1 body crop, LOD {}): backbone+ray={:.2} ms  decoder+subset_mhr={:.2} ms  full_mhr_mesh={:.2} ms",
                        args.lod, wdbg.backbone_ms, wdbg.decoder_ms, wdbg.mhr_mesh_ms
                    );
                }
            }

            last_est = Some(est);
        }

        if let (Some(out_path), Some(est)) = (args.out_obj, last_est) {
            let ct = if args.camera_space_obj {
                Some(est.pred_cam_t)
            } else {
                None
            };
            write_obj(&out_path, &est.vertices, &est.faces, ct)?;
            println!(
                "wrote {} ({} vertices, {} faces)",
                out_path.display(),
                est.vertices.len(),
                est.faces.len()
            );
        }

        Ok(())
    }
}
