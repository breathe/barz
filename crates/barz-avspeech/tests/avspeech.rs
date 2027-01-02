use barz_avspeech::audio::LogMelFrontend;
use barz_avspeech::stream::{TrackManager, normalize_mouth_patch, reference_conv3d_5x7x7};
use barz_avspeech::vocab::TokenVocab;
use barz_avspeech::{
    AudioConfig, Config, EdgeMode, Error, IngestAction, MOUTH_CROP_PIXELS, MouthFrame, VideoShift, WindowConfig,
};

fn tiny_config_json() -> &'static str {
    r#"{
      "architecture": "av_speech",
      "visual": {
        "input_size": 88,
        "stem_channels": 8,
        "stage_channels": [8, 12, 16, 24],
        "stage_blocks": [1, 1, 1, 1],
        "feature_dim": 24,
        "pixel_mean": 0.421,
        "pixel_std": 0.165
      },
      "audio": {
        "sample_rate_hz": 16000,
        "num_mel_bins": 26,
        "stack_factor": 4,
        "window_ms": 25.0,
        "hop_ms": 10.0,
        "layer_norm_eps": 1e-5
      },
      "encoder": {
        "dim": 32,
        "depth": 2,
        "num_heads": 4,
        "ffn_dim": 64,
        "layer_norm_eps": 1e-5
      },
      "decoder": {
        "dim": 32,
        "depth": 2,
        "num_heads": 4,
        "ffn_dim": 64,
        "vocab_size": 64,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "pad_token_id": 0,
        "max_target_positions": 32,
        "layer_norm_eps": 1e-5
      }
    }"#
}

fn make_patch(seed: u64) -> [u8; MOUTH_CROP_PIXELS] {
    let mut out = [0u8; MOUTH_CROP_PIXELS];
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678;
    for b in &mut out {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 56) as u8;
    }
    out
}

fn make_audio(len_samples: usize, freq_hz: f32) -> Vec<f32> {
    (0..len_samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.25 * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
                + 0.1 * (2.0 * std::f32::consts::PI * (freq_hz * 2.3) * t).cos()
        })
        .collect()
}

#[test]
fn config_and_window_validation() {
    let cfg = Config::from_json(tiny_config_json()).expect("valid config");
    assert_eq!(cfg.audio.feature_dim(), 104);
    assert_eq!(cfg.decoder.bos_token_id, 2);

    let bad_arch = tiny_config_json().replace("av_speech", "other");
    assert!(matches!(Config::from_json(&bad_arch), Err(Error::Config(_))));

    let bad_size = tiny_config_json().replace("\"input_size\": 88", "\"input_size\": 64");
    assert!(matches!(Config::from_json(&bad_size), Err(Error::Config(_))));

    let bad_bos = tiny_config_json().replace("\"bos_token_id\": 2", "\"bos_token_id\": 999");
    assert!(matches!(Config::from_json(&bad_bos), Err(Error::Config(_))));

    assert!(VideoShift::from_signed_frames(0).is_err());
    assert_eq!(
        VideoShift::from_signed_ms(480.0, 25.0).unwrap(),
        VideoShift::DelayFrames(12)
    );
    assert_eq!(
        VideoShift::from_signed_ms(-480.0, 25.0).unwrap(),
        VideoShift::AdvanceFrames(12)
    );
    assert!(VideoShift::DelayFrames(25).validate_for_window(25).is_err());

    let bad_win = WindowConfig {
        max_cached_frames_per_track: 10,
        ..WindowConfig::default()
    };
    assert!(matches!(bad_win.validate(), Err(Error::Config(_))));
}

#[test]
fn vocab_model_specific_tokenization() {
    let vocab_json = r#"{
      "<pad>": 0,
      "<s>": 2,
      "</s>": 3,
      "▁major": 11,
      "▁tom": 12,
      "▁co": 13,
      "smic": 14
    }"#;
    let vocab = TokenVocab::from_json(vocab_json, 2, 3, 0).unwrap();
    let ids = vocab.encode_text("major tom cosmic", true).unwrap();
    assert_eq!(ids, vec![11, 12, 13, 14, 3]);
    assert_eq!(vocab.decode_ids(&ids), "major tom cosmic");
    assert!(vocab.encode_text("major zzz", false).is_err());
}

#[test]
fn audio_frontend_alignment_and_refusals() {
    let cfg = AudioConfig {
        sample_rate_hz: 16_000,
        num_mel_bins: 26,
        stack_factor: 4,
        window_ms: 25.0,
        hop_ms: 10.0,
        layer_norm_eps: 1e-5,
    };
    let fe = LogMelFrontend::new(cfg).unwrap();
    let pcm = make_audio(32_000, 440.0); // 2.0s
    let feats = fe.extract_window(0.0, &pcm, 0.5, 1.0, 25).unwrap();
    assert_eq!(feats.len(), 25 * 104);
    for frame in feats.as_chunks::<104>().0 {
        let mean: f32 = frame.iter().sum::<f32>() / 104.0;
        assert!(mean.abs() < 1e-4, "expected normalized mean ~0, got {mean}");
        assert!(frame.iter().all(|v| v.is_finite()));
    }

    // Refuse audio starting after window start, truncated tail, or NaN samples.
    assert!(matches!(
        fe.extract_window(0.6, &pcm, 0.5, 1.0, 25),
        Err(Error::Window(_))
    ));
    assert!(matches!(
        fe.extract_window(0.0, &pcm, 1.5, 1.0, 25),
        Err(Error::Window(_))
    ));
    let mut bad_pcm = pcm.clone();
    bad_pcm[10_000] = f32::NAN;
    assert!(matches!(
        fe.extract_window(0.0, &bad_pcm, 0.5, 1.0, 25),
        Err(Error::Input(_))
    ));
}

#[test]
fn stream_reset_bounded_memory_flush_and_distinct_coverage() {
    let wcfg = WindowConfig {
        max_window_s: 2.0,
        max_tracks: 2,
        max_cached_frames_per_track: 60,
        min_distinct_frame_ratio: 0.80,
        ..WindowConfig::default()
    };
    let mut mgr = TrackManager::new(wcfg, 0.421, 0.165).unwrap();

    // 1. Two-frame lookahead settling & idempotent flush (no double-emission).
    let p0 = make_patch(1);
    let p1 = make_patch(2);
    let p2 = make_patch(3);
    let p3 = make_patch(4);
    let (a0, s0) = mgr
        .ingest_frame(MouthFrame {
            track_id: 1,
            timestamp_s: 0.02,
            mouth_width_px: 48.0,
            gray_88x88: &p0,
        })
        .unwrap();
    assert_eq!(a0, IngestAction::StartedNewSegment);
    assert_eq!(s0.len(), 0);
    assert_eq!(mgr.pending_tail_count(1), 1);

    let (a1, s1) = mgr
        .ingest_frame(MouthFrame {
            track_id: 1,
            timestamp_s: 0.06,
            mouth_width_px: 48.0,
            gray_88x88: &p1,
        })
        .unwrap();
    assert_eq!(a1, IngestAction::Appended);
    assert_eq!(s1.len(), 0);
    assert_eq!(mgr.pending_tail_count(1), 2);

    let (_, s2) = mgr
        .ingest_frame(MouthFrame {
            track_id: 1,
            timestamp_s: 0.10,
            mouth_width_px: 48.0,
            gray_88x88: &p2,
        })
        .unwrap();
    assert_eq!(s2.len(), 1);
    assert_eq!(s2[0].seq, 0);
    assert_eq!(s2[0].neighborhood, [None, None, Some(0), Some(1), Some(2)]);
    mgr.commit_settled_features(1, &s2, vec![vec![0.0; 4]]).unwrap();

    let (_, s3) = mgr
        .ingest_frame(MouthFrame {
            track_id: 1,
            timestamp_s: 0.14,
            mouth_width_px: 48.0,
            gray_88x88: &p3,
        })
        .unwrap();
    assert_eq!(s3.len(), 1);
    assert_eq!(s3[0].seq, 1);
    mgr.commit_settled_features(1, &s3, vec![vec![1.0; 4]]).unwrap();

    let f1 = mgr.collect_flush_patches(1);
    assert_eq!(f1.len(), 2);
    assert_eq!(f1[0].seq, 2);
    assert_eq!(f1[0].neighborhood, [Some(0), Some(1), Some(2), Some(3), None]);
    assert_eq!(f1[1].seq, 3);
    assert_eq!(f1[1].neighborhood, [Some(1), Some(2), Some(3), None, None]);
    mgr.commit_settled_features(1, &f1, vec![vec![2.0; 4], vec![3.0; 4]])
        .unwrap();
    // Second flush is idempotent -> zero double-emission.
    assert!(mgr.collect_flush_patches(1).is_empty());

    // 2. Explicit resets on timestamp gap and timestamp overlap.
    let (ag, _) = mgr
        .ingest_frame(MouthFrame {
            track_id: 1,
            timestamp_s: 1.00,
            mouth_width_px: 48.0,
            gray_88x88: &p0,
        })
        .unwrap();
    assert_eq!(ag, IngestAction::StartedNewSegment); // post-flush starts fresh segment
    let (a_gap, _) = mgr
        .ingest_frame(MouthFrame {
            track_id: 1,
            timestamp_s: 1.50,
            mouth_width_px: 48.0,
            gray_88x88: &p1,
        })
        .unwrap();
    assert!(matches!(a_gap, IngestAction::ResetGap { .. }));
    let (a_ov, _) = mgr
        .ingest_frame(MouthFrame {
            track_id: 1,
            timestamp_s: 1.50,
            mouth_width_px: 48.0,
            gray_88x88: &p2,
        })
        .unwrap();
    assert!(matches!(a_ov, IngestAction::ResetOverlap { .. }));

    // 3. Bounded memory across many tracks & frames.
    for tid in 10..20u64 {
        let (_, _) = mgr
            .ingest_frame(MouthFrame {
                track_id: tid,
                timestamp_s: 0.04,
                mouth_width_px: 48.0,
                gray_88x88: &p0,
            })
            .unwrap();
        assert!(mgr.active_tracks() <= wcfg.max_tracks);
    }
    mgr.reset_all();
    for i in 0..150u64 {
        let (_, patches) = mgr
            .ingest_frame(MouthFrame {
                track_id: 99,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 50.0,
                gray_88x88: &p0,
            })
            .unwrap();
        if !patches.is_empty() {
            let feats = vec![vec![0.0; 4]; patches.len()];
            mgr.commit_settled_features(99, &patches, feats).unwrap();
        }
    }
    assert!(mgr.cached_feature_count(99) <= wcfg.max_cached_frames_per_track);
    assert!(mgr.stored_frame_count(99) <= wcfg.max_cached_frames_per_track + 4);

    // 4. 15 Hz camera stream MUST NOT masquerade as 25 Hz (distinct_frame_ratio = 0.60 < 0.80).
    mgr.reset_all();
    for i in 0..20u64 {
        let (_, patches) = mgr
            .ingest_frame(MouthFrame {
                track_id: 7,
                timestamp_s: (i as f64 + 0.5) / 15.0,
                mouth_width_px: 55.0,
                gray_88x88: &p0,
            })
            .unwrap();
        if !patches.is_empty() {
            let feats = vec![vec![0.0; 4]; patches.len()];
            mgr.commit_settled_features(7, &patches, feats).unwrap();
        }
    }
    let err_15hz = mgr
        .plan_window(7, 1.0, 1.0, VideoShift::DelayFrames(12), EdgeMode::WindowZeroPadded)
        .unwrap_err();
    let msg = err_15hz.to_string();
    assert!(
        msg.contains("distinct frame coverage"),
        "expected distinct frame coverage rejection for 15 Hz, got: {msg}"
    );

    // With relaxed threshold, distinct_frame_ratio & effective_fps still report 15 Hz honestly.
    let mut mgr_diag = TrackManager::new(
        WindowConfig {
            min_distinct_frame_ratio: 0.50,
            ..wcfg
        },
        0.421,
        0.165,
    )
    .unwrap();
    for i in 0..20u64 {
        let (_, _) = mgr_diag
            .ingest_frame(MouthFrame {
                track_id: 7,
                timestamp_s: (i as f64 + 0.5) / 15.0,
                mouth_width_px: 55.0,
                gray_88x88: &p0,
            })
            .unwrap();
    }
    let plan = mgr_diag
        .plan_window(7, 1.0, 1.0, VideoShift::DelayFrames(12), EdgeMode::WindowZeroPadded)
        .unwrap();
    assert_eq!(plan.diagnostics.window_frames, 25);
    assert_eq!(plan.diagnostics.coverage_ratio, 1.0);
    assert_eq!(plan.diagnostics.distinct_source_frames, 15);
    assert!((plan.diagnostics.distinct_frame_ratio - 0.60).abs() < 1e-6);
    assert!((plan.diagnostics.effective_fps - 15.0).abs() < 1e-6);

    // 5. Narrow mouth (< 32 px) and missing coverage rejected.
    mgr.reset_all();
    for i in 0..25u64 {
        let (_, _) = mgr
            .ingest_frame(MouthFrame {
                track_id: 8,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 20.0,
                gray_88x88: &p0,
            })
            .unwrap();
    }
    assert!(matches!(
        mgr.plan_window(8, 1.0, 1.0, VideoShift::DelayFrames(12), EdgeMode::WindowZeroPadded),
        Err(Error::Window(_))
    ));

    // Confirm normalize_mouth_patch & reference_conv3d_5x7x7 sanity on tiny dimensions.
    let norm = normalize_mouth_patch(&p0, 0.421, 0.165);
    assert!(norm.iter().all(|v| v.is_finite()));
    let c3 = reference_conv3d_5x7x7(&vec![1.0; 2 * 8 * 8], 2, 8, 8, &vec![0.1; 2 * 5 * 49], 2);
    assert_eq!(c3.len(), 2 * 4 * 4 * 2);
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mlx_tests {
    use super::{make_audio, make_patch, tiny_config_json};
    use barz_avspeech::mlx::{Dtype, IncrementalAvSpeechMlx, synthetic_tensors};
    use barz_avspeech::stream::{normalize_mouth_patch, reference_conv3d_5x7x7};
    use barz_avspeech::{
        Config, EdgeMode, Error, IngestAction, MOUTH_CROP_PIXELS, MOUTH_CROP_SIZE, MouthFrame, VideoShift, WindowConfig,
    };
    use barz_mlx::{Device, Stream};

    #[test]
    fn folded_conv2d_matches_reference_3d_convolution_cpu_and_gpu() {
        let cfg = Config::from_json(tiny_config_json()).unwrap();
        let tensors = synthetic_tensors(&cfg, 7);
        let s_cpu = Stream::new(Device::Cpu);
        let w_ref = s_cpu.to_f32(&tensors["visual.stem.weight"]).unwrap();

        for device in [Device::Cpu, Device::Gpu] {
            let model = IncrementalAvSpeechMlx::from_tensors(
                cfg.clone(),
                synthetic_tensors(&cfg, 7),
                WindowConfig::default(),
                device,
                Dtype::Float32,
            )
            .unwrap();

            for t_len in [1usize, 2, 5, 25] {
                let patches: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..t_len).map(|i| make_patch(100 + i as u64)).collect();
                let norm_frames: Vec<Box<[f32; MOUTH_CROP_PIXELS]>> = patches
                    .iter()
                    .map(|p| normalize_mouth_patch(p, cfg.visual.pixel_mean, cfg.visual.pixel_std))
                    .collect();

                let mut video_flat = Vec::with_capacity(t_len * MOUTH_CROP_PIXELS);
                for nf in &norm_frames {
                    video_flat.extend_from_slice(&nf[..]);
                }
                let ref_out = reference_conv3d_5x7x7(
                    &video_flat,
                    t_len,
                    MOUTH_CROP_SIZE,
                    MOUTH_CROP_SIZE,
                    &w_ref,
                    cfg.visual.stem_channels,
                );

                // Build exact 5-frame channel-stacked NHWC tensor [t_len, 88, 88, 5].
                let mut stacked = vec![0.0f32; t_len * MOUTH_CROP_PIXELS * 5];
                for t in 0..t_len {
                    for kt in 0..5usize {
                        let it = t as isize + kt as isize - 2;
                        if it < 0 || it >= t_len as isize {
                            continue;
                        }
                        let src = &norm_frames[it as usize];
                        let dst_frame = &mut stacked[t * MOUTH_CROP_PIXELS * 5..(t + 1) * MOUTH_CROP_PIXELS * 5];
                        for px in 0..MOUTH_CROP_PIXELS {
                            dst_frame[px * 5 + kt] = src[px];
                        }
                    }
                }
                let got = model.debug_stem_conv_only(&stacked, t_len).unwrap();
                assert_eq!(got.len(), ref_out.len());
                let max_err = got
                    .iter()
                    .zip(ref_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 2e-5,
                    "{device:?} T={t_len}: folded conv2d vs 3D conv max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn streaming_vs_offline_irregular_chunks_rolling_windows_flush_gaps_and_tracks_gpu() {
        let cfg = Config::from_json(tiny_config_json()).unwrap();
        let wcfg = WindowConfig {
            max_window_s: 2.0,
            max_cached_frames_per_track: 80,
            ..WindowConfig::default()
        };
        let mut model = IncrementalAvSpeechMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 42),
            wcfg,
            Device::Gpu,
            Dtype::Float32,
        )
        .unwrap();

        let total_frames = 35usize; // 1.40 s at 25 Hz
        let patches_a: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..total_frames).map(|i| make_patch(1000 + i as u64)).collect();
        let patches_b: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..total_frames).map(|i| make_patch(2000 + i as u64)).collect();
        let frames_a: Vec<MouthFrame<'_>> = (0..total_frames)
            .map(|i| MouthFrame {
                track_id: 1,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 52.0,
                gray_88x88: &patches_a[i],
            })
            .collect();
        let frames_b: Vec<MouthFrame<'_>> = (0..total_frames)
            .map(|i| MouthFrame {
                track_id: 2,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 48.0,
                gray_88x88: &patches_b[i],
            })
            .collect();

        let pcm = make_audio(16_000 * 3, 330.0);
        let cand1: &[u32] = &[7, 15, 22, 3];
        let cand2: &[u32] = &[9, 4, 3];

        // Feed irregular chunk sizes interleaved with track 2, scoring rolling 25-frame windows.
        let chunks = [1usize, 3, 2, 7, 1, 5, 4, 2, 1, 4, 5]; // sum = 35
        assert_eq!(chunks.iter().sum::<usize>(), total_frames);
        let mut cursor = 0usize;
        let mut scored_windows = 0usize;
        for &sz in &chunks {
            let _ = model.push_mouth_frames(&frames_a[cursor..cursor + sz]).unwrap();
            let _ = model.push_mouth_frames(&frames_b[cursor..cursor + sz]).unwrap();
            cursor += sz;

            if cursor >= 25 {
                let end_s = cursor as f64 / 25.0;
                let stream_rep = model
                    .score_candidates(
                        1,
                        end_s,
                        1.0,
                        0.0,
                        &pcm,
                        &[cand1, cand2],
                        Some(VideoShift::DelayFrames(12)),
                        EdgeMode::WindowZeroPadded,
                        true,
                    )
                    .unwrap();
                let offline_rep = model
                    .score_candidates_offline(
                        &frames_a[cursor - 25..cursor],
                        end_s,
                        1.0,
                        0.0,
                        &pcm,
                        &[cand1, cand2],
                        Some(VideoShift::DelayFrames(12)),
                        true,
                    )
                    .unwrap();

                // Verify interior cache reuse (21 of 25 reused once >= 25 frames pushed; 21/25 on rolling shifts).
                let start_idx = cursor - 25;
                let expected_reused = if start_idx == 0 { 23 } else { 21 };
                assert_eq!(
                    stream_rep.diagnostics.reused_visual_frames, expected_reused,
                    "cursor={cursor}: expected {expected_reused} reused frames"
                );
                assert_eq!(stream_rep.diagnostics.computed_visual_frames, 25 - expected_reused);
                assert_eq!(stream_rep.diagnostics.distinct_source_frames, 25);

                for (cs, co) in stream_rep.comparisons.iter().zip(offline_rep.comparisons.iter()) {
                    for (a, b) in cs.aligned.token_logprobs.iter().zip(co.aligned.token_logprobs.iter()) {
                        assert!(
                            (a - b).abs() < 1e-4,
                            "cursor={cursor} aligned mismatch: stream={a} offline={b}"
                        );
                    }
                    for (a, b) in cs
                        .shifted_video
                        .token_logprobs
                        .iter()
                        .zip(co.shifted_video.token_logprobs.iter())
                    {
                        assert!(
                            (a - b).abs() < 1e-4,
                            "cursor={cursor} shifted mismatch: stream={a} offline={b}"
                        );
                    }
                }
                scored_windows += 1;
            }
        }
        assert!(scored_windows >= 3);

        // Flush track 1 (emits final 2 trailing frames once, idempotent second flush).
        let fl1 = model.flush_track(1).unwrap();
        assert_eq!(fl1.newly_settled, 2);
        let fl2 = model.flush_track(1).unwrap();
        assert_eq!(fl2.newly_settled, 0);

        // Resetting track 2 does not corrupt track 1.
        model.reset_track(2);
        let post_flush_stream = model
            .score_candidates(
                1,
                1.40,
                1.0,
                0.0,
                &pcm,
                &[cand1],
                None,
                EdgeMode::WindowZeroPadded,
                false,
            )
            .unwrap();
        let post_flush_offline = model
            .score_candidates_offline(&frames_a[10..35], 1.40, 1.0, 0.0, &pcm, &[cand1], None, false)
            .unwrap();
        assert_eq!(post_flush_stream.diagnostics.reused_visual_frames, 23);
        assert!(
            (post_flush_stream.comparisons[0].aligned.total_logprob
                - post_flush_offline.comparisons[0].aligned.total_logprob)
                .abs()
                < 1e-4
        );

        // Gap on track 1 resets segment cleanly; pre-gap window is refused.
        let r_gap = model
            .push_mouth_frame(MouthFrame {
                track_id: 1,
                timestamp_s: 2.50,
                mouth_width_px: 52.0,
                gray_88x88: &patches_a[0],
            })
            .unwrap();
        assert_eq!(r_gap.action, IngestAction::StartedNewSegment);
        assert!(matches!(
            model.score_candidates(
                1,
                1.40,
                1.0,
                0.0,
                &pcm,
                &[cand1],
                None,
                EdgeMode::WindowZeroPadded,
                false
            ),
            Err(Error::Window(_))
        ));
    }

    #[test]
    fn controls_modality_isolation_shift_direction_and_teacher_forcing_alignment_gpu() {
        let cfg = Config::from_json(tiny_config_json()).unwrap();
        let wcfg = WindowConfig::default();

        let mut gpu_f32 = IncrementalAvSpeechMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 99),
            wcfg,
            Device::Gpu,
            Dtype::Float32,
        )
        .unwrap();
        let mut cpu_f32 = IncrementalAvSpeechMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 99),
            wcfg,
            Device::Cpu,
            Dtype::Float32,
        )
        .unwrap();
        let mut gpu_f16 = IncrementalAvSpeechMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 99),
            wcfg,
            Device::Gpu,
            Dtype::Float16,
        )
        .unwrap();

        let patches1: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..25).map(|i| make_patch(500 + i as u64)).collect();
        let patches2: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..25).map(|i| make_patch(900 + i as u64)).collect();
        let frames1: Vec<MouthFrame<'_>> = (0..25)
            .map(|i| MouthFrame {
                track_id: 1,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 50.0,
                gray_88x88: &patches1[i],
            })
            .collect();
        let frames2: Vec<MouthFrame<'_>> = (0..25)
            .map(|i| MouthFrame {
                track_id: 1,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 50.0,
                gray_88x88: &patches2[i],
            })
            .collect();

        let pcm1 = make_audio(16_000, 440.0);
        let pcm2 = make_audio(16_000, 880.0);
        let cand: &[u32] = &[5, 17, 29, 3];

        gpu_f32.push_mouth_frames(&frames1).unwrap();
        cpu_f32.push_mouth_frames(&frames1).unwrap();
        gpu_f16.push_mouth_frames(&frames1).unwrap();

        let rep_gpu = gpu_f32
            .score_candidates(
                1,
                1.0,
                1.0,
                0.0,
                &pcm1,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                true,
            )
            .unwrap();
        let rep_cpu = cpu_f32
            .score_candidates(
                1,
                1.0,
                1.0,
                0.0,
                &pcm1,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                true,
            )
            .unwrap();
        let rep_f16 = gpu_f16
            .score_candidates(
                1,
                1.0,
                1.0,
                0.0,
                &pcm1,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                true,
            )
            .unwrap();

        // 1. CPU vs GPU Float32 parity and Float16 finiteness/proximity.
        for (g, c) in rep_gpu.comparisons[0]
            .aligned
            .token_logprobs
            .iter()
            .zip(rep_cpu.comparisons[0].aligned.token_logprobs.iter())
        {
            assert!((g - c).abs() < 1e-4, "CPU vs GPU f32 mismatch: {g} vs {c}");
        }
        for (h, c) in rep_f16.comparisons[0]
            .aligned
            .token_logprobs
            .iter()
            .zip(rep_cpu.comparisons[0].aligned.token_logprobs.iter())
        {
            assert!(h.is_finite() && (h - c).abs() < 5e-2, "GPU f16 vs CPU f32: {h} vs {c}");
        }

        // 2. Teacher-forcing causal token alignment: scoring prefixes [5], [5, 17], [5, 17, 29],
        //    [5, 17, 29, 3] must reproduce the exact same log-prob at each position.
        for k in 1..=cand.len() {
            let prefix = &cand[..k];
            let p_rep = gpu_f32
                .score_candidates(
                    1,
                    1.0,
                    1.0,
                    0.0,
                    &pcm1,
                    &[prefix],
                    Some(VideoShift::DelayFrames(10)),
                    EdgeMode::WindowZeroPadded,
                    false,
                )
                .unwrap();
            let got_lp = p_rep.comparisons[0].aligned.token_logprobs[k - 1];
            let full_lp = rep_gpu.comparisons[0].aligned.token_logprobs[k - 1];
            assert!(
                (got_lp - full_lp).abs() < 1e-5,
                "teacher-forcing prefix[{k}] mismatch: {got_lp} vs {full_lp}"
            );
        }

        // 3. Explicit shift direction: DelayFrames(10) != AdvanceFrames(10).
        let rep_adv = gpu_f32
            .score_candidates(
                1,
                1.0,
                1.0,
                0.0,
                &pcm1,
                &[cand],
                Some(VideoShift::AdvanceFrames(10)),
                EdgeMode::WindowZeroPadded,
                false,
            )
            .unwrap();
        let shift_diff = (rep_gpu.comparisons[0].shifted_video.total_logprob
            - rep_adv.comparisons[0].shifted_video.total_logprob)
            .abs();
        assert!(
            shift_diff > 1e-5,
            "delay vs advance shift should produce distinct video controls, diff={shift_diff}"
        );

        // 4. Modality isolation:
        //    - Changing video leaves `audio_only` invariant.
        //    - Changing audio leaves `video_only` invariant.
        let rep_diff_audio = gpu_f32
            .score_candidates(
                1,
                1.0,
                1.0,
                0.0,
                &pcm2,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                true,
            )
            .unwrap();
        let v_only_1 = rep_gpu.comparisons[0].video_only.as_ref().unwrap();
        let v_only_2 = rep_diff_audio.comparisons[0].video_only.as_ref().unwrap();
        for (a, b) in v_only_1.token_logprobs.iter().zip(v_only_2.token_logprobs.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "video_only changed when audio changed: {a} vs {b}"
            );
        }

        let rep_diff_video = gpu_f32
            .score_candidates_offline(
                &frames2,
                1.0,
                1.0,
                0.0,
                &pcm1,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                true,
            )
            .unwrap();
        for (a, b) in rep_gpu.comparisons[0]
            .audio_only
            .token_logprobs
            .iter()
            .zip(rep_diff_video.comparisons[0].audio_only.token_logprobs.iter())
        {
            assert!(
                (a - b).abs() < 1e-5,
                "audio_only changed when video changed: {a} vs {b}"
            );
        }
    }

    #[test]
    fn push_mouth_frames_matches_sequential_across_subbatches_resets_and_invalid_batch_gpu() {
        let cfg = Config::from_json(tiny_config_json()).unwrap();
        let wcfg = WindowConfig {
            max_window_s: 1.5,
            max_cached_frames_per_track: 40,
            ..WindowConfig::default()
        };
        let mut batched = IncrementalAvSpeechMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 123),
            wcfg,
            Device::Gpu,
            Dtype::Float32,
        )
        .unwrap();
        let mut seq = IncrementalAvSpeechMlx::from_tensors(
            cfg.clone(),
            synthetic_tensors(&cfg, 123),
            wcfg,
            Device::Gpu,
            Dtype::Float32,
        )
        .unwrap();

        let pcm = make_audio(16_000 * 10, 400.0);
        let cand: &[u32] = &[6, 14, 21, 3];

        // 1. Single same-track slice exceeding MAX_VISUAL_PATCH_BATCH (32) and max_cached_frames_per_track (40).
        let long_patches: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..45).map(|i| make_patch(3000 + i as u64)).collect();
        let long_frames: Vec<MouthFrame<'_>> = (0..45)
            .map(|i| MouthFrame {
                track_id: 1,
                timestamp_s: (i as f64 + 0.5) / 25.0,
                mouth_width_px: 50.0,
                gray_88x88: &long_patches[i],
            })
            .collect();

        let batched_long = batched.push_mouth_frames(&long_frames).unwrap();
        let seq_long: Vec<_> = long_frames.iter().map(|&f| seq.push_mouth_frame(f).unwrap()).collect();
        assert_eq!(batched_long, seq_long);
        assert_eq!(batched.tracks().cached_feature_count(1), 40);
        assert_eq!(seq.tracks().cached_feature_count(1), 40);
        assert_eq!(batched.tracks().pending_tail_count(1), 2);

        let b_rep = batched
            .score_candidates(
                1,
                1.80,
                1.0,
                0.0,
                &pcm,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                false,
            )
            .unwrap();
        let s_rep = seq
            .score_candidates(
                1,
                1.80,
                1.0,
                0.0,
                &pcm,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                false,
            )
            .unwrap();
        assert_eq!(b_rep.diagnostics, s_rep.diagnostics);
        for (a, b) in b_rep.comparisons[0]
            .aligned
            .token_logprobs
            .iter()
            .zip(s_rep.comparisons[0].aligned.token_logprobs.iter())
        {
            assert!((a - b).abs() < 1e-4, "subbatch aligned mismatch: {a} vs {b}");
        }

        // 2. Mid-batch resets (post-flush StartedNewSegment, ResetGap, ResetOverlap equal and
        //    backward) plus track switching inside a single push_mouth_frames call.
        assert_eq!(batched.flush_track(1).unwrap(), seq.flush_track(1).unwrap());

        let mixed_patches: Vec<[u8; MOUTH_CROP_PIXELS]> = (0..45).map(|i| make_patch(4000 + i as u64)).collect();
        let mut mixed = Vec::new();
        let mut p_idx = 0usize;
        // 6 frames starting after flush -> StartedNewSegment + 5 Appended (4 settled before gap).
        for i in 0..6usize {
            mixed.push(MouthFrame {
                track_id: 1,
                timestamp_s: 2.00 + (i as f64 + 0.5) / 25.0,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[p_idx],
            });
            p_idx += 1;
        }
        // Gap (+0.50s > 0.25s) -> ResetGap, followed by 4 appended frames (3 settled).
        for i in 0..5usize {
            mixed.push(MouthFrame {
                track_id: 1,
                timestamp_s: 2.75 + (i as f64 + 0.5) / 25.0,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[p_idx],
            });
            p_idx += 1;
        }
        // Equal timestamp -> ResetOverlap.
        let prev_ts = mixed.last().unwrap().timestamp_s;
        mixed.push(MouthFrame {
            track_id: 1,
            timestamp_s: prev_ts,
            mouth_width_px: 52.0,
            gray_88x88: &mixed_patches[p_idx],
        });
        p_idx += 1;
        // Backward timestamp -> ResetOverlap.
        mixed.push(MouthFrame {
            track_id: 1,
            timestamp_s: prev_ts - 0.04,
            mouth_width_px: 52.0,
            gray_88x88: &mixed_patches[p_idx],
        });
        p_idx += 1;
        // Switch to track 2 for 3 frames.
        for i in 0..3usize {
            mixed.push(MouthFrame {
                track_id: 2,
                timestamp_s: 3.00 + (i as f64 + 0.5) / 25.0,
                mouth_width_px: 48.0,
                gray_88x88: &mixed_patches[p_idx],
            });
            p_idx += 1;
        }
        // Resume track 1 with 26 frames starting after the backward-overlap frame (fresh gap reset + 25 appended).
        for i in 0..26usize {
            mixed.push(MouthFrame {
                track_id: 1,
                timestamp_s: 4.00 + (i as f64 + 0.5) / 25.0,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[p_idx],
            });
            p_idx += 1;
        }
        assert!(p_idx <= mixed_patches.len());

        let batched_mixed = batched.push_mouth_frames(&mixed).unwrap();
        let seq_mixed: Vec<_> = mixed.iter().map(|&f| seq.push_mouth_frame(f).unwrap()).collect();
        assert_eq!(batched_mixed, seq_mixed);
        assert!(matches!(batched_mixed[0].action, IngestAction::StartedNewSegment));
        assert_eq!(batched_mixed[5].newly_settled, 1);
        assert_eq!(batched_mixed[5].cached_frames, 4);
        assert!(matches!(batched_mixed[6].action, IngestAction::ResetGap { .. }));
        assert_eq!(batched_mixed[6].cached_frames, 0);
        assert!(matches!(batched_mixed[11].action, IngestAction::ResetOverlap { .. }));
        assert!(matches!(batched_mixed[12].action, IngestAction::ResetOverlap { .. }));

        let b_post = batched
            .score_candidates(
                1,
                5.04,
                1.0,
                0.0,
                &pcm,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                false,
            )
            .unwrap();
        let s_post = seq
            .score_candidates(
                1,
                5.04,
                1.0,
                0.0,
                &pcm,
                &[cand],
                Some(VideoShift::DelayFrames(10)),
                EdgeMode::WindowZeroPadded,
                false,
            )
            .unwrap();
        assert_eq!(b_post.diagnostics, s_post.diagnostics);
        for (a, b) in b_post.comparisons[0]
            .aligned
            .token_logprobs
            .iter()
            .zip(s_post.comparisons[0].aligned.token_logprobs.iter())
        {
            assert!((a - b).abs() < 1e-4, "post-reset aligned mismatch: {a} vs {b}");
        }

        // 3. Invalid frame mid-batch must be rejected before advancing settlement or mutating any track.
        let cached_before_1 = batched.tracks().cached_feature_count(1);
        let tail_before_1 = batched.tracks().pending_tail_count(1);
        let stored_before_1 = batched.tracks().stored_frame_count(1);
        let active_before = batched.tracks().active_tracks();

        let valid_next_ts = 4.00 + (26.0 + 0.5) / 25.0;
        let bad_nan_batch = [
            MouthFrame {
                track_id: 1,
                timestamp_s: valid_next_ts,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[0],
            },
            MouthFrame {
                track_id: 1,
                timestamp_s: valid_next_ts + 0.04,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[1],
            },
            MouthFrame {
                track_id: 1,
                timestamp_s: f64::NAN,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[2],
            },
            MouthFrame {
                track_id: 99,
                timestamp_s: 5.50,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[3],
            },
        ];
        assert!(matches!(
            batched.push_mouth_frames(&bad_nan_batch),
            Err(Error::Input(_))
        ));

        let bad_width_batch = [
            MouthFrame {
                track_id: 1,
                timestamp_s: valid_next_ts,
                mouth_width_px: 52.0,
                gray_88x88: &mixed_patches[0],
            },
            MouthFrame {
                track_id: 1,
                timestamp_s: valid_next_ts + 0.04,
                mouth_width_px: -1.0,
                gray_88x88: &mixed_patches[1],
            },
        ];
        assert!(matches!(
            batched.push_mouth_frames(&bad_width_batch),
            Err(Error::Input(_))
        ));

        assert_eq!(batched.tracks().cached_feature_count(1), cached_before_1);
        assert_eq!(batched.tracks().pending_tail_count(1), tail_before_1);
        assert_eq!(batched.tracks().stored_frame_count(1), stored_before_1);
        assert_eq!(batched.tracks().active_tracks(), active_before);
        assert_eq!(batched.tracks().stored_frame_count(99), 0);

        // Confirm subsequent valid frame continues cleanly from the unmutated state and matches seq.
        let follow = MouthFrame {
            track_id: 1,
            timestamp_s: valid_next_ts,
            mouth_width_px: 52.0,
            gray_88x88: &mixed_patches[0],
        };
        assert_eq!(
            batched.push_mouth_frame(follow).unwrap(),
            seq.push_mouth_frame(follow).unwrap()
        );
    }
}
