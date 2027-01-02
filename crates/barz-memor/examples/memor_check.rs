//! Local real-checkpoint verifier and synchronized GPU benchmark for `barz-memor` Stage 1.
//!
//! Compares Rust/MLX `SceneMemory` + `GeometryDecoder` (DPT and Linear heads, offline and
//! online causal extension at 2 and 4 views) against `tools/memor_reference.py` (`exact_eager`),
//! checking strict finiteness on every output element.

#[cfg(not(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))))]
fn main() {
    eprintln!("memor_check requires macOS MLX");
}

#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
mod mac {
    use barz_memor::mlx::{Dtype, GeometryDecoderMlx, GroundingDecoderMlx, TrackingDecoderMlx, load_stage1};
    use barz_memor::{
        DecodeOptions, GeometryPrediction, GroundingDecodeOptions, GroundingPrediction, PointmapHeadKind,
        TrackDecodeOptions, TrackPrediction, TrackQuery, pose_matrix_to_7d,
    };
    use std::path::PathBuf;
    use std::time::Instant;

    struct Stats {
        max_abs: f32,
        mean_abs: f32,
        cos: f64,
    }

    fn compare(label: &str, got: &[f32], want: &[f32]) -> Result<Stats, String> {
        if got.len() != want.len() {
            return Err(format!(
                "{label}: length mismatch got {} vs want {}",
                got.len(),
                want.len()
            ));
        }
        let mut max_abs = 0.0f32;
        let mut sum_abs = 0.0f64;
        let mut dot = 0.0f64;
        let mut ng = 0.0f64;
        let mut nw = 0.0f64;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if !g.is_finite() || !w.is_finite() {
                return Err(format!("{label}: non-finite value at index {i} (got={g}, want={w})"));
            }
            let d = (g - w).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
            let gf = g as f64;
            let wf = w as f64;
            dot += gf * wf;
            ng += gf * gf;
            nw += wf * wf;
        }
        let cos = if ng > 0.0 && nw > 0.0 {
            dot / (ng.sqrt() * nw.sqrt())
        } else {
            1.0
        };
        let stats = Stats {
            max_abs,
            mean_abs: (sum_abs / (got.len().max(1) as f64)) as f32,
            cos,
        };
        println!(
            "  {label:<24} max_abs={:.6e}  mean_abs={:.6e}  cos={:.8}",
            stats.max_abs, stats.mean_abs, stats.cos
        );
        Ok(stats)
    }

    fn flatten_c2w(mats: &[[[f32; 4]; 4]]) -> Vec<f32> {
        let mut out = Vec::with_capacity(mats.len() * 16);
        for m in mats {
            for row in m {
                out.extend_from_slice(row);
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn check_geom_pair(
        prefix: &str,
        dpt: &GeometryPrediction,
        lin: &GeometryPrediction,
        ref_scale: &[f32],
        ref_c2w: &[f32],
        ref_dpt_local: &[f32],
        ref_dpt_world: &[f32],
        ref_lin_local: &[f32],
        ref_lin_world: &[f32],
    ) -> Result<(), String> {
        let got_scale = [dpt.scale.ok_or("missing scale")?];
        compare(&format!("{prefix}_scale"), &got_scale, ref_scale)?;
        compare(&format!("{prefix}_c2w"), &flatten_c2w(&dpt.camera_to_world), ref_c2w)?;
        compare(&format!("{prefix}_dpt_local"), &dpt.local_points, ref_dpt_local)?;
        compare(&format!("{prefix}_dpt_world"), &dpt.points, ref_dpt_world)?;
        compare(&format!("{prefix}_lin_local"), &lin.local_points, ref_lin_local)?;
        compare(&format!("{prefix}_lin_world"), &lin.points, ref_lin_world)?;
        let dpt_valid = dpt.mask.iter().filter(|&&m| m).count();
        let lin_valid = lin.mask.iter().filter(|&&m| m).count();
        println!(
            "  {prefix}_valid_mask        dpt={dpt_valid}/{}  lin={lin_valid}/{}",
            dpt.mask.len(),
            lin.mask.len()
        );
        Ok(())
    }

    type RefResult = Result<(Vec<i32>, Vec<f32>), Box<dyn std::error::Error>>;

    fn check_track_pred(
        prefix: &str,
        pred: &TrackPrediction,
        get_ref: &dyn Fn(&str) -> RefResult,
    ) -> Result<(), Box<dyn std::error::Error>> {
        compare(
            &format!("{prefix}_points"),
            &pred.points,
            &get_ref(&format!("{prefix}_points"))?.1,
        )?;
        compare(
            &format!("{prefix}_vis"),
            &pred.visibility,
            &get_ref(&format!("{prefix}_vis"))?.1,
        )?;
        if let Some(conf) = &pred.confidence {
            compare(&format!("{prefix}_conf"), conf, &get_ref(&format!("{prefix}_conf"))?.1)?;
        }
        if let Some(uv) = &pred.uv {
            compare(&format!("{prefix}_uv"), uv, &get_ref(&format!("{prefix}_uv"))?.1)?;
        }
        if let Some(disp) = &pred.displacement {
            compare(&format!("{prefix}_disp"), disp, &get_ref(&format!("{prefix}_disp"))?.1)?;
        }
        Ok(())
    }

    fn check_grounding_pred(
        prefix: &str,
        pred: &GroundingPrediction,
        get_ref: &dyn Fn(&str) -> RefResult,
    ) -> Result<(), Box<dyn std::error::Error>> {
        compare(
            &format!("{prefix}_logits"),
            &pred.logits,
            &get_ref(&format!("{prefix}_logits"))?.1,
        )?;
        compare(
            &format!("{prefix}_scores"),
            &pred.scores,
            &get_ref(&format!("{prefix}_scores"))?.1,
        )?;
        Ok(())
    }

    fn unflatten_c2w(flat: &[f32]) -> Result<[[f32; 4]; 4], String> {
        if flat.len() != 16 {
            return Err(format!("expected 16 floats for c2w, got {}", flat.len()));
        }
        let mut m = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                m[r][c] = flat[r * 4 + c];
            }
        }
        Ok(m)
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut model_dir: Option<PathBuf> = None;
        let mut tracking_dir: Option<PathBuf> = None;
        let mut with_tracking = false;
        let mut grounding_dir: Option<PathBuf> = None;
        let mut with_grounding = false;
        let mut verify_file: Option<PathBuf> = None;
        let mut dtype = Dtype::BFloat16;
        let mut bench_iters: usize = 0;

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model-dir" => model_dir = Some(PathBuf::from(args.next().ok_or("--model-dir needs path")?)),
                "--tracking-dir" => {
                    tracking_dir = Some(PathBuf::from(args.next().ok_or("--tracking-dir needs path")?));
                    with_tracking = true;
                }
                "--with-tracking" => with_tracking = true,
                "--grounding-dir" => {
                    grounding_dir = Some(PathBuf::from(args.next().ok_or("--grounding-dir needs path")?));
                    with_grounding = true;
                }
                "--with-grounding" => with_grounding = true,
                "--verify" => verify_file = Some(PathBuf::from(args.next().ok_or("--verify needs path")?)),
                "--dtype" => {
                    dtype = match args.next().ok_or("--dtype needs value")?.as_str() {
                        "bf16" => Dtype::BFloat16,
                        "f32" => Dtype::Float32,
                        other => return Err(format!("unsupported dtype {other:?}").into()),
                    };
                }
                "--bench" => {
                    bench_iters = args.next().ok_or("--bench needs count")?.parse()?;
                }
                other => return Err(format!("unknown flag {other}").into()),
            }
        }

        let model_dir = model_dir.ok_or("missing --model-dir")?;
        let verify_file = verify_file.ok_or("missing --verify <reference.safetensors>")?;

        barz_mlx::reset_peak_memory();
        let t_load = Instant::now();
        let (memor, mut geom_dpt) = load_stage1(&model_dir, Some(PointmapHeadKind::Dpt), dtype)?;
        let mut geom_lin = GeometryDecoderMlx::load(&model_dir, Some(PointmapHeadKind::Linear), dtype)?;
        let tracker = if with_tracking {
            let tdir = tracking_dir.unwrap_or_else(|| model_dir.join("tracking"));
            Some(TrackingDecoderMlx::load(&tdir, memor.config().clone(), dtype)?)
        } else {
            None
        };
        let mut grounding = if with_grounding {
            let gdir = grounding_dir.unwrap_or_else(|| model_dir.join("grounding"));
            Some(GroundingDecoderMlx::load(&gdir, None, dtype)?)
        } else {
            None
        };
        let stages_tag = match (tracker.is_some(), grounding.is_some()) {
            (false, false) => "1",
            (true, false) => "1+2 (Tracking)",
            (false, true) => "1+3 (Grounding)",
            (true, true) => "1+2+3 (Tracking+Grounding)",
        };
        println!(
            "Loaded Memor Stage {stages_tag} ({}) in {:.2}s (active={:.1} MiB, peak={:.1} MiB)",
            dtype.as_str(),
            t_load.elapsed().as_secs_f64(),
            barz_mlx::active_memory() as f64 / (1024.0 * 1024.0),
            barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0),
        );

        let cpu_stream = barz_mlx::Stream::new(barz_mlx::Device::Cpu);
        let ref_map = cpu_stream.load_safetensors(&verify_file)?;
        let get_ref = |k: &str| -> Result<(Vec<i32>, Vec<f32>), Box<dyn std::error::Error>> {
            let arr = ref_map.get(k).ok_or_else(|| format!("missing reference tensor {k}"))?;
            let sh = arr.shape();
            let data = cpu_stream.to_f32(arr)?;
            Ok((sh, data))
        };

        let (img_sh, images_4) = get_ref("images_4")?;
        let (v_total, h, w) = (img_sh[0] as usize, img_sh[2] as usize, img_sh[3] as usize);
        assert_eq!(v_total, 4);
        let per_view = 3 * h * w;
        let images_2 = &images_4[..2 * per_view];
        let images_tail2 = &images_4[2 * per_view..];
        let sparse_queries: Vec<TrackQuery> = if tracker.is_some() {
            let (_, q_flat) = get_ref("track_sparse_queries")?;
            q_flat
                .as_chunks::<3>()
                .0
                .iter()
                .map(|r| TrackQuery {
                    source_view: r[0] as usize,
                    u: r[1],
                    v: r[2],
                })
                .collect()
        } else {
            Vec::new()
        };
        let trk_opts = TrackDecodeOptions::default();
        let grd_prompts = ["the red chair", "a wooden table near the window.", "floor"];
        let grd_opts_rt = GroundingDecodeOptions::default();
        let grd_opts_r = GroundingDecodeOptions {
            use_translation: false,
            ..GroundingDecodeOptions::default()
        };

        println!("\n=== Parity vs exact_eager ({}x{}, {}) ===", h, w, dtype.as_str());

        if let Some(grd) = &mut grounding {
            let (got_ids, got_lens, _max_len) = grd
                .tokenizer()
                .encode_batch(&grd_prompts, grd.config().text_max_length)?;
            let ref_ids_f32 = get_ref("grd_prompt_ids")?.1;
            let ref_ids: Vec<i32> = ref_ids_f32.iter().map(|&x| x as i32).collect();
            let ref_lens: Vec<usize> = get_ref("grd_prompt_lengths")?.1.iter().map(|&x| x as usize).collect();
            if got_ids != ref_ids || got_lens != ref_lens {
                return Err(format!(
                    "grd tokenizer mismatch: got ids={got_ids:?} lens={got_lens:?} vs ref ids={ref_ids:?} lens={ref_lens:?}"
                )
                .into());
            }
            println!(
                "  {:<24} exact match ({} tokens, lens={:?})",
                "grd_prompt_ids",
                got_ids.len(),
                got_lens
            );
            let (text_feats, _) = grd.encode_prompts(&grd_prompts)?;
            compare(
                "grd_text_features",
                &grd.to_f32(&text_feats)?,
                &get_ref("grd_text_features")?.1,
            )?;
        }

        // 1. Encoder standalone (2 views).
        let (p2, c2) = memor.encode_f32_nchw(images_2, 2, h, w)?;
        compare(
            "v2_enc_patches",
            &memor.to_f32(&p2)?,
            &get_ref("v2_enc_patches_nhwc")?.1,
        )?;
        compare("v2_enc_cls", &memor.to_f32(&c2)?, &get_ref("v2_enc_cls")?.1)?;

        // 2. 2-view offline bidirectional.
        let t_v2 = Instant::now();
        let mut mem2 = memor.build_memory_f32_nchw(images_2, 2, h, w)?;
        let dt_v2_mem = t_v2.elapsed().as_secs_f64() * 1000.0;
        let t_v2_dpt = Instant::now();
        let dpt2 = geom_dpt.decode(&mem2, DecodeOptions::default())?;
        let dt_v2_dpt = t_v2_dpt.elapsed().as_secs_f64() * 1000.0;
        let t_v2_lin = Instant::now();
        let lin2 = geom_lin.decode(&mem2, DecodeOptions::default())?;
        let dt_v2_lin = t_v2_lin.elapsed().as_secs_f64() * 1000.0;

        compare(
            "v2_off_embeddings",
            &memor.read_memory_embeddings_f32(&mem2)?,
            &get_ref("v2_off_embeddings")?.1,
        )?;
        check_geom_pair(
            "v2_off",
            &dpt2,
            &lin2,
            &get_ref("v2_off_scale")?.1,
            &get_ref("v2_off_c2w")?.1,
            &get_ref("v2_off_dpt_local")?.1,
            &get_ref("v2_off_dpt_world")?.1,
            &get_ref("v2_off_lin_local")?.1,
            &get_ref("v2_off_lin_world")?.1,
        )?;
        if let Some(trk) = &tracker {
            let sp = trk.decode_sparse(&mem2, &mut geom_dpt, &sparse_queries, &trk_opts)?;
            let dn = trk.decode_dense(&mem2, &mut geom_dpt, 0, &trk_opts)?;
            check_track_pred("v2_off_trk_sp", &sp, &get_ref)?;
            check_track_pred("v2_off_trk_dn", &dn, &get_ref)?;
        }
        if let Some(grd) = &mut grounding {
            let pts = get_ref("v2_off_grd_points")?.1;
            let cam7 = pose_matrix_to_7d(unflatten_c2w(&get_ref("v2_off_grd_cam0_c2w")?.1)?)?;
            let p_nocam = grd.decode_points(&mem2, &grd_prompts, &pts, None, None, &grd_opts_rt)?;
            let p_rt = grd.decode_points(&mem2, &grd_prompts, &pts, None, Some(&[cam7]), &grd_opts_rt)?;
            let p_r = grd.decode_points(&mem2, &grd_prompts, &pts, None, Some(&[cam7]), &grd_opts_r)?;
            check_grounding_pred("v2_off_grd_nocam", &p_nocam, &get_ref)?;
            check_grounding_pred("v2_off_grd_cam_rt", &p_rt, &get_ref)?;
            check_grounding_pred("v2_off_grd_cam_r", &p_r, &get_ref)?;
            // Also verify full-scene decode_geometry on converted Memor metric coordinates.
            let dpt2_mem = dpt2.to_memor_coordinate(None)?;
            let full_grd = grd.decode_geometry(
                &mem2,
                &dpt2_mem,
                &grd_prompts,
                Some(&[dpt2_mem.camera_to_world[0]]),
                &grd_opts_rt,
            )?;
            let finite_valid = full_grd.valid_mask.iter().enumerate().all(|(i, &ok)| {
                !ok || (0..grd_prompts.len()).all(|q| full_grd.logits[i * grd_prompts.len() + q].is_finite())
            });
            if !finite_valid {
                return Err("v2_off full decode_geometry produced non-finite output".into());
            }
            println!(
                "  {:<24} finite ({} pts x {} prompts)",
                "v2_off_grd_full_geom",
                full_grd.num_points,
                grd_prompts.len()
            );
        }

        // 3. 4-view online causal extension (build 2 + extend 2).
        let t_ext = Instant::now();
        mem2.extend_f32_nchw(&memor, images_tail2, 2, h, w)?;
        let dt_v4_ext = t_ext.elapsed().as_secs_f64() * 1000.0;
        let t_v4_on_dpt = Instant::now();
        let dpt4_on = geom_dpt.decode(&mem2, DecodeOptions::default())?;
        let dt_v4_on_dpt = t_v4_on_dpt.elapsed().as_secs_f64() * 1000.0;
        let lin4_on = geom_lin.decode(&mem2, DecodeOptions::default())?;

        compare(
            "v4_on_embeddings",
            &memor.read_memory_embeddings_f32(&mem2)?,
            &get_ref("v4_on_embeddings")?.1,
        )?;
        check_geom_pair(
            "v4_on",
            &dpt4_on,
            &lin4_on,
            &get_ref("v4_on_scale")?.1,
            &get_ref("v4_on_c2w")?.1,
            &get_ref("v4_on_dpt_local")?.1,
            &get_ref("v4_on_dpt_world")?.1,
            &get_ref("v4_on_lin_local")?.1,
            &get_ref("v4_on_lin_world")?.1,
        )?;
        if let Some(trk) = &tracker {
            let sp = trk.decode_sparse(&mem2, &mut geom_dpt, &sparse_queries, &trk_opts)?;
            let dn = trk.decode_dense(&mem2, &mut geom_dpt, 0, &trk_opts)?;
            check_track_pred("v4_on_trk_sp", &sp, &get_ref)?;
            check_track_pred("v4_on_trk_dn", &dn, &get_ref)?;
        }
        if let Some(grd) = &mut grounding {
            let pts = get_ref("v4_on_grd_points")?.1;
            let cam7 = pose_matrix_to_7d(unflatten_c2w(&get_ref("v4_on_grd_cam0_c2w")?.1)?)?;
            let p_nocam = grd.decode_points(&mem2, &grd_prompts, &pts, None, None, &grd_opts_rt)?;
            let p_rt = grd.decode_points(&mem2, &grd_prompts, &pts, None, Some(&[cam7]), &grd_opts_rt)?;
            let p_r = grd.decode_points(&mem2, &grd_prompts, &pts, None, Some(&[cam7]), &grd_opts_r)?;
            check_grounding_pred("v4_on_grd_nocam", &p_nocam, &get_ref)?;
            check_grounding_pred("v4_on_grd_cam_rt", &p_rt, &get_ref)?;
            check_grounding_pred("v4_on_grd_cam_r", &p_r, &get_ref)?;
        }

        // 4. 4-view offline bidirectional.
        let t_v4_off = Instant::now();
        let mem4 = memor.build_memory_f32_nchw(&images_4, 4, h, w)?;
        let dt_v4_off = t_v4_off.elapsed().as_secs_f64() * 1000.0;
        let t_v4_off_dpt = Instant::now();
        let dpt4_off = geom_dpt.decode(&mem4, DecodeOptions::default())?;
        let dt_v4_off_dpt = t_v4_off_dpt.elapsed().as_secs_f64() * 1000.0;
        let lin4_off = geom_lin.decode(&mem4, DecodeOptions::default())?;

        compare(
            "v4_off_embeddings",
            &memor.read_memory_embeddings_f32(&mem4)?,
            &get_ref("v4_off_embeddings")?.1,
        )?;
        check_geom_pair(
            "v4_off",
            &dpt4_off,
            &lin4_off,
            &get_ref("v4_off_scale")?.1,
            &get_ref("v4_off_c2w")?.1,
            &get_ref("v4_off_dpt_local")?.1,
            &get_ref("v4_off_dpt_world")?.1,
            &get_ref("v4_off_lin_local")?.1,
            &get_ref("v4_off_lin_world")?.1,
        )?;
        if let Some(trk) = &tracker {
            let sp = trk.decode_sparse(&mem4, &mut geom_dpt, &sparse_queries, &trk_opts)?;
            let dn = trk.decode_dense(&mem4, &mut geom_dpt, 0, &trk_opts)?;
            check_track_pred("v4_off_trk_sp", &sp, &get_ref)?;
            check_track_pred("v4_off_trk_dn", &dn, &get_ref)?;
        }
        if let Some(grd) = &mut grounding {
            let pts = get_ref("v4_off_grd_points")?.1;
            let cam7 = pose_matrix_to_7d(unflatten_c2w(&get_ref("v4_off_grd_cam0_c2w")?.1)?)?;
            let p_nocam = grd.decode_points(&mem4, &grd_prompts, &pts, None, None, &grd_opts_rt)?;
            let p_rt = grd.decode_points(&mem4, &grd_prompts, &pts, None, Some(&[cam7]), &grd_opts_rt)?;
            let p_r = grd.decode_points(&mem4, &grd_prompts, &pts, None, Some(&[cam7]), &grd_opts_r)?;
            check_grounding_pred("v4_off_grd_nocam", &p_nocam, &get_ref)?;
            check_grounding_pred("v4_off_grd_cam_rt", &p_rt, &get_ref)?;
            check_grounding_pred("v4_off_grd_cam_r", &p_r, &get_ref)?;
        }

        println!(
            "\nCold single-run timings ({}x{}, {}): v2_build={:.1}ms, v2_dpt={:.1}ms, v2_lin={:.1}ms, v4_extend(+2)={:.1}ms, v4_on_dpt={:.1}ms, v4_off_build={:.1}ms, v4_off_dpt={:.1}ms",
            h,
            w,
            dtype.as_str(),
            dt_v2_mem,
            dt_v2_dpt,
            dt_v2_lin,
            dt_v4_ext,
            dt_v4_on_dpt,
            dt_v4_off,
            dt_v4_off_dpt
        );
        println!(
            "MLX memory: active={:.1} MiB, peak={:.1} MiB, kept={:.1} MiB",
            barz_mlx::active_memory() as f64 / (1024.0 * 1024.0),
            barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0),
            barz_mlx::kept_memory() as f64 / (1024.0 * 1024.0),
        );

        if bench_iters > 0 {
            let mut build_ms = Vec::with_capacity(bench_iters);
            let mut dpt_ms = Vec::with_capacity(bench_iters);
            let mut lin_ms = Vec::with_capacity(bench_iters);
            let mut trk_sp_ms = Vec::with_capacity(bench_iters);
            let mut trk_dn_ms = Vec::with_capacity(bench_iters);
            let mut grd_64_ms = Vec::with_capacity(bench_iters);
            let mut grd_4k_ms = Vec::with_capacity(bench_iters);
            let grd_bench_pts = if grounding.is_some() {
                get_ref("v2_off_grd_points")?.1
            } else {
                Vec::new()
            };
            let grd_bench_cam = if grounding.is_some() {
                Some([pose_matrix_to_7d(unflatten_c2w(&get_ref("v2_off_grd_cam0_c2w")?.1)?)?])
            } else {
                None
            };
            let dpt2_mem_bench = if grounding.is_some() {
                Some(dpt2.to_memor_coordinate(None)?)
            } else {
                None
            };
            for _ in 0..bench_iters {
                let t0 = Instant::now();
                let mem = memor.build_memory_f32_nchw(images_2, 2, h, w)?;
                build_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

                let t1 = Instant::now();
                let _ = geom_dpt.decode(&mem, DecodeOptions::default())?;
                dpt_ms.push(t1.elapsed().as_secs_f64() * 1000.0);

                let t2 = Instant::now();
                let _ = geom_lin.decode(&mem, DecodeOptions::default())?;
                lin_ms.push(t2.elapsed().as_secs_f64() * 1000.0);

                if let Some(trk) = &tracker {
                    let t3 = Instant::now();
                    let _ = trk.decode_sparse(&mem, &mut geom_dpt, &sparse_queries, &trk_opts)?;
                    trk_sp_ms.push(t3.elapsed().as_secs_f64() * 1000.0);

                    let t4 = Instant::now();
                    let _ = trk.decode_dense(&mem, &mut geom_dpt, 0, &trk_opts)?;
                    trk_dn_ms.push(t4.elapsed().as_secs_f64() * 1000.0);
                }

                if let Some(grd) = &mut grounding {
                    let cam_slice = grd_bench_cam.as_ref().map(|c| c.as_slice());
                    let t5 = Instant::now();
                    let _ = grd.decode_points(&mem, &grd_prompts, &grd_bench_pts, None, cam_slice, &grd_opts_rt)?;
                    grd_64_ms.push(t5.elapsed().as_secs_f64() * 1000.0);

                    if let Some(dm) = &dpt2_mem_bench {
                        let pts_4k = &dm.points[..dm.points.len().min(4096 * 3)];
                        let t6 = Instant::now();
                        let _ = grd.decode_points(&mem, &grd_prompts, pts_4k, None, cam_slice, &grd_opts_rt)?;
                        grd_4k_ms.push(t6.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            }
            build_ms.sort_by(f64::total_cmp);
            dpt_ms.sort_by(f64::total_cmp);
            lin_ms.sort_by(f64::total_cmp);
            let mid = bench_iters / 2;
            print!(
                "Warm 2-view median (n={bench_iters}, {}x{}, {}): build_memory={:.1}ms, decode_dpt={:.1}ms, decode_lin={:.1}ms",
                h,
                w,
                dtype.as_str(),
                build_ms[mid],
                dpt_ms[mid],
                lin_ms[mid]
            );
            if tracker.is_some() {
                trk_sp_ms.sort_by(f64::total_cmp);
                trk_dn_ms.sort_by(f64::total_cmp);
                print!(
                    ", track_sparse(4q)={:.1}ms, track_dense={:.1}ms",
                    trk_sp_ms[mid], trk_dn_ms[mid]
                );
            }
            if grounding.is_some() {
                grd_64_ms.sort_by(f64::total_cmp);
                grd_4k_ms.sort_by(f64::total_cmp);
                print!(
                    ", ground_64pts(3p)={:.1}ms, ground_4096pts(3p)={:.1}ms",
                    grd_64_ms[mid], grd_4k_ms[mid]
                );
            }
            println!();
        }

        Ok(())
    }
}

#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    mac::run()
}
