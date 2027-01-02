//! Synchronized Mac GPU benchmark comparing fresh-window batch recomputation vs incremental
//! visual feature reuse on a 25-frame window and single-frame advances, plus accuracy vs CPU
//! and MLX memory reporting (zero external checkpoints required).
//!
//! Usage (run under GPU lock in `provable shell --`):
//!   cargo run --release -p barz-avspeech --features mlx --example avspeech_bench -- --dtype f32
//!   cargo run --release -p barz-avspeech --features mlx --example avspeech_bench -- --dtype f16

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("avspeech_bench requires macOS with `--features mlx`");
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
    use barz_avspeech::mlx::{Dtype, IncrementalAvSpeechMlx, synthetic_tensors};
    use barz_avspeech::{
        AudioConfig, Config, DecoderConfig, EdgeMode, EncoderConfig, MOUTH_CROP_PIXELS, MouthFrame, VideoShift,
        VisualConfig, WindowConfig,
    };
    use barz_mlx::Device;
    use std::time::Instant;

    /// Full-scale ResNet-18 (64/128/256/512) + 12-layer 768-d AV Transformer encoder + 6-layer
    /// 768-d decoder (realistic parameter budget for AVSR models, synthetic weights).
    fn full_scale_config() -> Config {
        Config {
            visual: VisualConfig {
                input_size: 88,
                stem_channels: 64,
                stage_channels: [64, 128, 256, 512],
                stage_blocks: [2, 2, 2, 2],
                feature_dim: 512,
                pixel_mean: 0.421,
                pixel_std: 0.165,
            },
            audio: AudioConfig {
                sample_rate_hz: 16_000,
                num_mel_bins: 26,
                stack_factor: 4,
                window_ms: 25.0,
                hop_ms: 10.0,
                layer_norm_eps: 1e-5,
            },
            encoder: EncoderConfig {
                dim: 768,
                depth: 12,
                num_heads: 12,
                ffn_dim: 3072,
                layer_norm_eps: 1e-5,
            },
            decoder: DecoderConfig {
                dim: 768,
                depth: 6,
                num_heads: 12,
                ffn_dim: 3072,
                vocab_size: 1000,
                bos_token_id: 2,
                eos_token_id: 3,
                pad_token_id: 0,
                max_target_positions: 64,
                layer_norm_eps: 1e-5,
            },
        }
    }

    fn make_patch(seed: u64) -> [u8; MOUTH_CROP_PIXELS] {
        let mut out = [0u8; MOUTH_CROP_PIXELS];
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_55aa;
        for b in &mut out {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x >> 56) as u8;
        }
        out
    }

    fn stats(mut xs: Vec<f64>) -> (f64, f64, f64) {
        xs.sort_by(|a, b| a.total_cmp(b));
        let med = xs[xs.len() / 2];
        let p95 = xs[((xs.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(xs.len() - 1)];
        (med, p95, xs[0])
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut dtype = Dtype::Float32;
        let mut window_frames = 25usize;
        let mut warmup = 5usize;
        let mut iters = 20usize;
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--dtype" => {
                    let v = it.next().ok_or("missing --dtype")?;
                    dtype = match v.as_str() {
                        "f32" | "float32" => Dtype::Float32,
                        "f16" | "float16" => Dtype::Float16,
                        _ => return Err(format!("unknown --dtype {v:?}").into()),
                    };
                }
                "--window-frames" => {
                    window_frames = it.next().ok_or("missing --window-frames")?.parse()?;
                }
                "--warmup" => warmup = it.next().ok_or("missing --warmup")?.parse()?,
                "--iters" => iters = it.next().ok_or("missing --iters")?.parse()?,
                other => return Err(format!("unknown argument {other:?}").into()),
            }
        }
        let duration_s = window_frames as f64 / 25.0;

        let cfg = full_scale_config();
        let wcfg = WindowConfig {
            max_window_s: duration_s.max(6.0),
            max_cached_frames_per_track: (window_frames + 50).max(200),
            ..WindowConfig::default()
        };

        let total_frames = window_frames + warmup + iters + 10;
        let patches: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..total_frames).map(|i| make_patch(10 + i as u64)).collect();
        let frames: Vec<MouthFrame<'_>> = (0..total_frames)
            .map(|i| MouthFrame {
                track_id: 1,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 54.0,
                gray_88x88: &patches[i],
            })
            .collect();
        let pcm: Vec<f32> = (0..(total_frames * 640))
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin())
            .collect();
        let cand: &[u32] = &[12, 45, 78, 101, 3];
        let check_end = 5 + window_frames;
        let check_end_s = check_end as f64 / 25.0;

        // 1. CPU f32 reference on [5..5+window_frames] (exact fresh-window baseline).
        let cpu_ref_model = IncrementalAvSpeechMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 1234),
            wcfg,
            Device::Cpu,
            Dtype::Float32,
        )?;
        let cpu_ref = cpu_ref_model.score_candidates_offline(
            &frames[5..check_end],
            check_end_s,
            duration_s,
            0.0,
            &pcm,
            &[cand],
            Some(VideoShift::DelayFrames(12)),
            true,
        )?;
        drop(cpu_ref_model);

        barz_mlx::clear_cache();
        barz_mlx::reset_peak_memory();
        let t_load = Instant::now();
        let mut gpu =
            IncrementalAvSpeechMlx::from_tensors(cfg.clone(), synthetic_tensors(&cfg, 1234), wcfg, Device::Gpu, dtype)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let load_active_mib = barz_mlx::active_memory() as f64 / (1024.0 * 1024.0);

        // Prime track with frames [0..check_end] and check GPU incremental vs CPU offline accuracy.
        gpu.push_mouth_frames(&frames[0..check_end])?;
        let gpu_inc_check = gpu.score_candidates(
            1,
            check_end_s,
            duration_s,
            0.0,
            &pcm,
            &[cand],
            Some(VideoShift::DelayFrames(12)),
            EdgeMode::WindowZeroPadded,
            true,
        )?;
        let gpu_off_check = gpu.score_candidates_offline(
            &frames[5..check_end],
            check_end_s,
            duration_s,
            0.0,
            &pcm,
            &[cand],
            Some(VideoShift::DelayFrames(12)),
            true,
        )?;

        let diff_vs_cpu = gpu_inc_check.comparisons[0]
            .aligned
            .token_logprobs
            .iter()
            .zip(cpu_ref.comparisons[0].aligned.token_logprobs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let diff_inc_vs_off = gpu_inc_check.comparisons[0]
            .aligned
            .token_logprobs
            .iter()
            .zip(gpu_off_check.comparisons[0].aligned.token_logprobs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        println!(
            "avspeech_bench (ResNet-18 + 12L/6L 768-d AV Transformer, Gpu, {dtype:?}, T={window_frames} frames, load={load_ms:.1} ms, weights={load_active_mib:.1} MiB)"
        );
        println!(
            "  accuracy on [5..{check_end}] ({window_frames} frames, WindowZeroPadded, reused={}/{window_frames}): max_abs_vs_cpu_f32={diff_vs_cpu:.6e}  max_abs_inc_vs_gpu_offline={diff_inc_vs_off:.6e}",
            gpu_inc_check.diagnostics.reused_visual_frames
        );

        // 2. Benchmark fresh-window offline batch recomputation.
        for _ in 0..warmup {
            let _ = gpu.score_candidates_offline(
                &frames[5..check_end],
                check_end_s,
                duration_s,
                0.0,
                &pcm,
                &[cand],
                Some(VideoShift::DelayFrames(12)),
                false,
            )?;
        }
        let mut batch_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = gpu.score_candidates_offline(
                &frames[5..check_end],
                check_end_s,
                duration_s,
                0.0,
                &pcm,
                &[cand],
                Some(VideoShift::DelayFrames(12)),
                false,
            )?;
            batch_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let (b_med, b_p95, b_min) = stats(batch_ms);

        // 3. Benchmark single-frame incremental advance (`push_mouth_frame` + `score_candidates`)
        //    under BOTH `WindowZeroPadded` (T-4 cached) and `ContinuousTrack` (T-2 cached).
        for edge_mode in [EdgeMode::WindowZeroPadded, EdgeMode::ContinuousTrack] {
            gpu.reset_all();
            gpu.push_mouth_frames(&frames[0..window_frames])?;
            let mut cursor = window_frames;
            for _ in 0..warmup {
                let _ = gpu.push_mouth_frame(frames[cursor])?;
                cursor += 1;
                let end_s = cursor as f64 / 25.0;
                let _ = gpu.score_candidates(
                    1,
                    end_s,
                    duration_s,
                    0.0,
                    &pcm,
                    &[cand],
                    Some(VideoShift::DelayFrames(12)),
                    edge_mode,
                    false,
                )?;
            }
            let mut push_times = Vec::with_capacity(iters);
            let mut score_times = Vec::with_capacity(iters);
            let mut total_times = Vec::with_capacity(iters);
            let mut last_reused = 0usize;
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = gpu.push_mouth_frame(frames[cursor])?;
                let t1 = Instant::now();
                cursor += 1;
                let end_s = cursor as f64 / 25.0;
                let rep = gpu.score_candidates(
                    1,
                    end_s,
                    duration_s,
                    0.0,
                    &pcm,
                    &[cand],
                    Some(VideoShift::DelayFrames(12)),
                    edge_mode,
                    false,
                )?;
                let t2 = Instant::now();
                last_reused = rep.diagnostics.reused_visual_frames;
                push_times.push((t1 - t0).as_secs_f64() * 1000.0);
                score_times.push((t2 - t1).as_secs_f64() * 1000.0);
                total_times.push((t2 - t0).as_secs_f64() * 1000.0);
            }
            let (p_med, p_p95, _) = stats(push_times);
            let (s_med, s_p95, _) = stats(score_times);
            let (t_med, t_p95, t_min) = stats(total_times);
            println!(
                "  incremental 1-frame advance ({edge_mode:?}, reused={last_reused}/{window_frames}): push={p_med:.2}/{p_p95:.2} ms  score={s_med:.2}/{s_p95:.2} ms  total={t_med:.2} ms med / {t_p95:.2} ms p95 (min {t_min:.2} ms, {:.2}x vs batch)",
                b_med / t_med
            );
        }

        let active_mib = barz_mlx::active_memory() as f64 / (1024.0 * 1024.0);
        let peak_mib = barz_mlx::peak_memory() as f64 / (1024.0 * 1024.0);
        println!(
            "  batch fresh {window_frames}-frame window (0/{window_frames} reused): median={b_med:.2} ms  p95={b_p95:.2} ms  min={b_min:.2} ms"
        );
        println!("  MLX memory: active={active_mib:.1} MiB  peak={peak_mib:.1} MiB");
        Ok(())
    }
}
