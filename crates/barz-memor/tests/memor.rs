use barz_memor::{
    DecodeOptions, Error, MAX_DENSE_VIEWS, MemorConfig, PointmapHeadKind, Rgb8, build_pose_prediction,
    closed_form_pose_inverse, make_rope_periods, mat4_mul, normalize_f32_nchw_to_nhwc, normalize_pose_7d_f64,
    normalized_view_plane_uv, pose_7d_to_matrix, preprocess_rgb8_nhwc, quaternion_to_rotation_matrix, rope_tables_2d,
    rotation_matrix_to_quaternion, transform_points_se3, uniform_grid_indices, valid_pointmap_mask,
};

fn hf_config_json() -> &'static str {
    r#"{
      "architectures": ["Memor"],
      "available_pointmap_heads": ["dpt", "linear"],
      "consolidator_depth": 16,
      "embed_dim": 4096,
      "encoder_depth": 20,
      "image_mean": [0.485, 0.456, 0.406],
      "image_std": [0.229, 0.224, 0.225],
      "layer_scale_init": 1e-05,
      "mlp_hidden_dim": 8192,
      "mlp_ratio": 3.0,
      "model_type": "memor",
      "norm_eps": 1e-05,
      "num_heads": 32,
      "num_storage_tokens": 4,
      "patch_size": 16,
      "pointmap_head_type": "mogev2_conv",
      "pose_head_hidden_dim": 512,
      "pose_head_num_mlp_layers": 2,
      "pose_query_downsample": 4,
      "qk_norm_eps": 1e-06,
      "qkv_bias": false,
      "rope_base": 100.0,
      "scale_head_hidden_dim": 512,
      "scale_head_num_mlp_layers": 2,
      "sparse_block_size": 64,
      "sparse_dense_below_prefix_views": 48,
      "sparse_dense_below_views": 32,
      "sparse_topk": 64,
      "vct_depth": 4
    }"#
}

fn make_rgb(height: usize, width: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; height * width * 3];
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xfeed_face;
    for b in &mut out {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 56) as u8;
    }
    out
}

#[test]
fn config_parsing_validation_and_view_cap() {
    let cfg = MemorConfig::from_json_str(hf_config_json()).expect("valid HF config");
    assert_eq!(cfg.embed_dim, 4096);
    assert_eq!(cfg.head_dim(), 128);
    assert_eq!(cfg.num_aat_kv_sites(), 8);
    assert_eq!(cfg.max_dense_views(), MAX_DENSE_VIEWS);
    assert_eq!(cfg.pointmap_head_type, PointmapHeadKind::Dpt);

    // 31 cumulative views accepted; 32 rejected.
    assert_eq!(cfg.validate_view_addition(0, 31).unwrap(), 31);
    assert_eq!(cfg.validate_view_addition(20, 11).unwrap(), 31);
    assert!(matches!(cfg.validate_view_addition(0, 32), Err(Error::Input(_))));
    assert!(matches!(cfg.validate_view_addition(31, 1), Err(Error::Input(_))));
    assert!(matches!(cfg.validate_view_addition(16, 16), Err(Error::Input(_))));
    assert!(matches!(cfg.validate_view_addition(0, 0), Err(Error::Input(_))));

    // Invalid configs fail explicitly.
    let bad_type = hf_config_json().replace("\"memor\"", "\"other\"");
    assert!(matches!(MemorConfig::from_json_str(&bad_type), Err(Error::Config(_))));
    let odd_depth = hf_config_json().replace("\"consolidator_depth\": 16", "\"consolidator_depth\": 15");
    assert!(matches!(MemorConfig::from_json_str(&odd_depth), Err(Error::Config(_))));
    let bad_head = hf_config_json().replace("\"mogev2_conv\"", "\"unknown_head\"");
    assert!(matches!(MemorConfig::from_json_str(&bad_head), Err(Error::Config(_))));
}

#[test]
fn preprocessing_rope_uv_and_se3_math() {
    let cfg = MemorConfig {
        patch_size: 4,
        ..MemorConfig::default()
    };
    let p0 = make_rgb(8, 12, 1);
    let p1 = make_rgb(8, 12, 2);
    let views = [
        Rgb8 {
            width: 12,
            height: 8,
            pixels: &p0,
        },
        Rgb8 {
            width: 12,
            height: 8,
            pixels: &p1,
        },
    ];
    let (nhwc, h, w) = preprocess_rgb8_nhwc(&views, &cfg).unwrap();
    assert_eq!((h, w), (8, 12));
    assert_eq!(nhwc.len(), 2 * 8 * 12 * 3);
    assert!(nhwc.iter().all(|x| x.is_finite()));

    // Non-divisible resolution rejected.
    let bad_px = make_rgb(6, 12, 3);
    assert!(matches!(
        preprocess_rgb8_nhwc(
            &[Rgb8 {
                width: 12,
                height: 6,
                pixels: &bad_px
            }],
            &cfg
        ),
        Err(Error::Input(_))
    ));

    // Non-finite float input rejected.
    let mut nchw = vec![0.5f32; 3 * 8 * 12];
    nchw[7] = f32::NAN;
    assert!(matches!(
        normalize_f32_nchw_to_nhwc(&nchw, 1, 8, 12, &cfg),
        Err(Error::Input(_))
    ));

    // 2D RoPE periods and tables: specials stay unrotated (cos=1, sin=0).
    let periods = make_rope_periods(16, 100.0).unwrap();
    assert_eq!(periods.len(), 4);
    assert!((periods[0] - 1.0).abs() < 1e-6);

    let enc_rope = rope_tables_2d(2, 3, 16, 100.0, 5, true).unwrap();
    assert_eq!(enc_rope.tokens_per_view, 11);
    for t in 0..5 {
        for k in 0..enc_rope.half_dim {
            assert_eq!(enc_rope.cos[t * enc_rope.half_dim + k], 1.0);
            assert_eq!(enc_rope.sin[t * enc_rope.half_dim + k], 0.0);
        }
    }
    let aat_rope = rope_tables_2d(2, 3, 16, 100.0, 1, false).unwrap();
    assert_eq!(aat_rope.tokens_per_view, 7);
    for k in 0..aat_rope.half_dim {
        assert_eq!(aat_rope.cos[6 * aat_rope.half_dim + k], 1.0);
        assert_eq!(aat_rope.sin[6 * aat_rope.half_dim + k], 0.0);
    }

    // Uniform bin-center grid indices & normalized UV grid.
    assert_eq!(uniform_grid_indices(8, 2).unwrap(), vec![2, 6]);
    assert_eq!(uniform_grid_indices(3, 1).unwrap(), vec![1]);
    let uv = normalized_view_plane_uv(4, 2, 2.0).unwrap();
    assert_eq!(uv.len(), 4 * 2 * 2);
    assert!(uv.iter().all(|x| x.is_finite()));
    // Symmetric around 0.
    assert!((uv[0] + uv[6]).abs() < 1e-6);
    assert!((uv[1] + uv[9]).abs() < 1e-6);

    // SE(3) inverse & quaternion round-trip across all 4 Shepperd branches.
    let test_quats: [[f32; 4]; 4] = [
        [0.1, -0.2, 0.3, 0.927_361_85],
        [0.95, 0.1, -0.2, 0.217_944_95],
        [-0.15, 0.96, 0.1, 0.214_242_85],
        [0.1, -0.15, 0.97, 0.163_095_06],
    ];
    for q in test_quats {
        let p = normalize_pose_7d_f64([0.5, -1.2, 2.3, q[0], q[1], q[2], q[3]]);
        let c2w = pose_7d_to_matrix(p);
        let inv = closed_form_pose_inverse(c2w);
        let eye = mat4_mul(inv, c2w);
        for (i, row) in eye.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((val - target).abs() < 1e-5, "inv * c2w != I at ({i},{j})");
            }
        }
        let rot = quaternion_to_rotation_matrix([p[3], p[4], p[5], p[6]]);
        let q_back = rotation_matrix_to_quaternion(rot);
        let rot_back = quaternion_to_rotation_matrix(q_back);
        assert!(q_back[3] >= 0.0);
        for i in 0..3 {
            for j in 0..3 {
                assert!((rot[i][j] - rot_back[i][j]).abs() < 1e-5);
            }
        }
    }

    // Relative-to-first-view sets c2w[0] = I and transforms points cleanly.
    let raw0 = normalize_pose_7d_f64([1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9]);
    let raw1 = normalize_pose_7d_f64([2.0, 1.5, 4.0, -0.2, 0.1, 0.2, 0.95]);
    let pred = build_pose_prediction(&[raw0, raw1], raw0, Some(2.0), DecodeOptions::default()).unwrap();
    for (i, row) in pred.camera_to_world[0].iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((val - expected).abs() < 1e-5);
        }
    }
    let local = vec![0.0, 0.0, 1.0, 0.0, 0.0, -0.5, 1.0, 0.0, 2.0, f32::NAN, 0.0, 1.0];
    let world = transform_points_se3(&local, 2, 1, 2, &pred.camera_to_world).unwrap();
    let mask = valid_pointmap_mask(&local, &world).unwrap();
    assert_eq!(mask, vec![true, false, true, false]);
}

#[cfg(all(feature = "mlx", target_os = "macos"))]
mod mlx_gpu_tests {
    use super::make_rgb;
    use barz_memor::mlx::{Dtype, GeometryDecoderMlx, MemorMlx, SceneMemoryMlx, synthetic_tensors};
    use barz_memor::{DecodeOptions, Error, MemorConfig, PointmapHeadKind, Rgb8};

    fn tiny_cfg(head: PointmapHeadKind) -> MemorConfig {
        MemorConfig {
            embed_dim: 32,
            encoder_depth: 1,
            consolidator_depth: 2,
            vct_depth: 1,
            num_heads: 4,
            mlp_hidden_dim: 64,
            num_storage_tokens: 2,
            patch_size: 4,
            qkv_bias: false,
            layer_scale_init: 1e-5,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-6,
            rope_base: 100.0,
            pose_query_downsample: 2,
            pose_head_hidden_dim: 16,
            pose_head_num_mlp_layers: 2,
            scale_head_hidden_dim: 16,
            scale_head_num_mlp_layers: 2,
            pointmap_head_type: head,
            sparse_dense_below_views: 32,
            image_mean: [0.485, 0.456, 0.406],
            image_std: [0.229, 0.224, 0.225],
        }
    }

    fn make_views(count: usize, h: usize, w: usize, seed_offset: u64) -> Vec<Vec<u8>> {
        (0..count)
            .map(|i| make_rgb(h, w, seed_offset + (i as u64) + 1))
            .collect()
    }

    fn as_rgb8<'a>(bufs: &'a [Vec<u8>], h: usize, w: usize) -> Vec<Rgb8<'a>> {
        bufs.iter()
            .map(|p| Rgb8 {
                width: w,
                height: h,
                pixels: p,
            })
            .collect()
    }

    #[test]
    fn memor_stage1_gpu_boundary_31_32_and_reset() {
        let cfg = tiny_cfg(PointmapHeadKind::Linear);
        let mut tensors = synthetic_tensors(&cfg, 42);
        let memor = MemorMlx::from_tensors(cfg.clone(), &mut tensors, Dtype::BFloat16, barz_mlx::Device::Gpu).unwrap();
        let mut geom = GeometryDecoderMlx::from_tensors(
            cfg.clone(),
            &mut tensors,
            Some(PointmapHeadKind::Linear),
            Dtype::BFloat16,
            barz_mlx::Device::Gpu,
        )
        .unwrap();

        // 1. Offline build_memory rejects 32 views outright.
        let bufs_32 = make_views(32, 8, 8, 100);
        let views_32 = as_rgb8(&bufs_32, 8, 8);
        assert!(matches!(memor.build_memory_rgb8(&views_32), Err(Error::Input(_))));

        // 2. Build 16 views, extend by 15 -> 31 cumulative views succeeds.
        let mut memory = memor.build_memory_rgb8(&views_32[..16]).unwrap();
        assert_eq!(memory.num_views(), 16);
        assert!(!memory.has_causal_cache());

        memory.extend_rgb8(&memor, &views_32[16..31]).unwrap();
        assert_eq!(memory.num_views(), 31);
        assert!(memory.has_causal_cache());
        assert_eq!(memory.total_memory_tokens(), 31 * (2 * 2 + 1));

        let emb_31_before = memor.read_memory_embeddings_f32(&memory).unwrap();
        assert!(emb_31_before.iter().all(|x| x.is_finite()));
        let version_31 = memory.version();

        let pred_31 = geom.decode(&memory, DecodeOptions::default()).unwrap();
        assert_eq!(pred_31.num_views, 31);
        assert!(pred_31.scale.unwrap().is_finite() && pred_31.scale.unwrap() > 0.0);
        assert!(pred_31.local_points.iter().all(|x| x.is_finite()));
        assert!(pred_31.points.iter().all(|x| x.is_finite()));

        // 3. Extending from 31 -> 32 MUST fail BEFORE any state mutation.
        let err_32 = memory.extend_rgb8(&memor, &views_32[31..32]);
        assert!(matches!(err_32, Err(Error::Input(_))));
        assert_eq!(memory.num_views(), 31);
        assert_eq!(memory.version(), version_31);
        assert_eq!(memory.total_memory_tokens(), 31 * 5);
        let emb_31_after = memor.read_memory_embeddings_f32(&memory).unwrap();
        assert_eq!(emb_31_before, emb_31_after, "rejected 32nd view mutated memory!");

        // 4. Mismatched resolution also fails with zero mutation.
        let wrong_res_buf = make_views(1, 12, 12, 500);
        let wrong_res = as_rgb8(&wrong_res_buf, 12, 12);
        assert!(matches!(memory.extend_rgb8(&memor, &wrong_res), Err(Error::Input(_))));
        assert_eq!(memory.num_views(), 31);
        assert_eq!(memory.version(), version_31);

        // 5. Explicit reset clears memory and allows fresh reuse at a new resolution.
        memory.reset();
        assert_eq!(memory.num_views(), 0);
        assert_eq!(memory.total_memory_tokens(), 0);
        assert!(!memory.has_causal_cache());
        assert!(matches!(
            geom.decode(&memory, DecodeOptions::default()),
            Err(Error::Input(_))
        ));

        let fresh_bufs = make_views(2, 8, 12, 700);
        let fresh_views = as_rgb8(&fresh_bufs, 8, 12);
        memory.extend_rgb8(&memor, &fresh_views).unwrap();
        assert_eq!(memory.num_views(), 2);
        assert_eq!(memory.image_hw(), Some((8, 12)));
        assert!(!memory.has_causal_cache());
        let pred_fresh = geom.decode(&memory, DecodeOptions::default()).unwrap();
        assert_eq!((pred_fresh.num_views, pred_fresh.height, pred_fresh.width), (2, 8, 12));
        assert!(pred_fresh.local_points.iter().all(|x| x.is_finite()));
        assert!(pred_fresh.points.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn memor_stage1_gpu_online_vs_offline_and_both_heads() {
        let cfg = tiny_cfg(PointmapHeadKind::Dpt);
        let base_tensors = synthetic_tensors(&cfg, 99);

        let mut t_f32 = base_tensors.clone();
        let memor_f32 = MemorMlx::from_tensors(cfg.clone(), &mut t_f32, Dtype::Float32, barz_mlx::Device::Gpu).unwrap();
        let mut geom_dpt_f32 = GeometryDecoderMlx::from_tensors(
            cfg.clone(),
            &mut t_f32,
            Some(PointmapHeadKind::Dpt),
            Dtype::Float32,
            barz_mlx::Device::Gpu,
        )
        .unwrap();

        let mut t_bf16 = base_tensors.clone();
        let memor_bf16 =
            MemorMlx::from_tensors(cfg.clone(), &mut t_bf16, Dtype::BFloat16, barz_mlx::Device::Gpu).unwrap();
        let mut geom_dpt_bf16 = GeometryDecoderMlx::from_tensors(
            cfg.clone(),
            &mut t_bf16,
            Some(PointmapHeadKind::Dpt),
            Dtype::BFloat16,
            barz_mlx::Device::Gpu,
        )
        .unwrap();

        let mut t_lin = base_tensors;
        let mut geom_lin_bf16 = GeometryDecoderMlx::from_tensors(
            cfg.clone(),
            &mut t_lin,
            Some(PointmapHeadKind::Linear),
            Dtype::BFloat16,
            barz_mlx::Device::Gpu,
        )
        .unwrap();

        let bufs = make_views(4, 8, 8, 10);
        let views = as_rgb8(&bufs, 8, 8);

        // Offline 4 views (bidirectional).
        let mem_off_f32 = memor_f32.build_memory_rgb8(&views).unwrap();
        let mem_off_bf16 = memor_bf16.build_memory_rgb8(&views).unwrap();
        let emb_off_f32 = memor_f32.read_memory_embeddings_f32(&mem_off_f32).unwrap();
        let emb_off_bf16 = memor_bf16.read_memory_embeddings_f32(&mem_off_bf16).unwrap();

        assert!(emb_off_f32.iter().all(|x| x.is_finite()));
        assert!(emb_off_bf16.iter().all(|x| x.is_finite()));
        let max_emb_diff = emb_off_f32
            .iter()
            .zip(emb_off_bf16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_emb_diff < 5e-2,
            "synthetic bf16 vs f32 offline embeddings diverged: {max_emb_diff}"
        );

        // Online: build 2 views, check prefix invariance under extend(2 views), and confirm
        // online semantics differ intentionally from bidirectional offline 4 views.
        let mut mem_on = memor_f32.build_memory_rgb8(&views[..2]).unwrap();
        let prefix_before = memor_f32.read_memory_embeddings_f32(&mem_on).unwrap();
        mem_on.extend_rgb8(&memor_f32, &views[2..4]).unwrap();
        let emb_on = memor_f32.read_memory_embeddings_f32(&mem_on).unwrap();
        assert_eq!(
            &emb_on[..prefix_before.len()],
            prefix_before.as_slice(),
            "online extend must not modify already-committed prefix embeddings"
        );
        let online_vs_offline_prefix = emb_on[..prefix_before.len()]
            .iter()
            .zip(emb_off_f32[..prefix_before.len()].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            online_vs_offline_prefix > 1e-6,
            "online prefix unexpectedly equal to bidirectional offline prefix"
        );

        // Decode with DPT (f32 + bf16) and Linear (bf16) heads and check finiteness + parity.
        let pred_dpt_f32 = geom_dpt_f32.decode(&mem_off_f32, DecodeOptions::default()).unwrap();
        let pred_dpt_bf16 = geom_dpt_bf16.decode(&mem_off_bf16, DecodeOptions::default()).unwrap();
        let pred_lin_bf16 = geom_lin_bf16.decode(&mem_off_bf16, DecodeOptions::default()).unwrap();

        for (label, pred) in [
            ("dpt_f32", &pred_dpt_f32),
            ("dpt_bf16", &pred_dpt_bf16),
            ("lin_bf16", &pred_lin_bf16),
        ] {
            assert_eq!((pred.num_views, pred.height, pred.width), (4, 8, 8));
            assert!(
                pred.scale.unwrap().is_finite() && pred.scale.unwrap() > 0.0,
                "{label} scale"
            );
            assert!(pred.local_points.iter().all(|x| x.is_finite()), "{label} local_points");
            assert!(pred.points.iter().all(|x| x.is_finite()), "{label} points");
            assert!(pred.mask.iter().any(|&m| m), "{label} mask had zero valid points");
            for (i, row) in pred.camera_to_world[0].iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    let eye = if i == j { 1.0 } else { 0.0 };
                    assert!((val - eye).abs() < 1e-5, "{label} view-0 c2w not identity");
                }
            }
        }

        // DPT f32 vs bf16 close agreement on synthetic weights.
        let scale_diff = (pred_dpt_f32.scale.unwrap() - pred_dpt_bf16.scale.unwrap()).abs();
        assert!(scale_diff < 5e-2, "scale f32 vs bf16 diff={scale_diff}");
        let pts_diff = pred_dpt_f32
            .local_points
            .iter()
            .zip(pred_dpt_bf16.local_points.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pts_diff < 5e-2, "DPT local_points f32 vs bf16 diff={pts_diff}");

        // Incremental VCT sync: decode after 2 views, extend by 2, decode again; matches fresh decoder.
        let mut mem_stream = SceneMemoryMlx::empty();
        mem_stream.extend_rgb8(&memor_bf16, &views[..2]).unwrap();
        let _first_2 = geom_lin_bf16.decode(&mem_stream, DecodeOptions::default()).unwrap();
        mem_stream.extend_rgb8(&memor_bf16, &views[2..4]).unwrap();
        let inc_4 = geom_lin_bf16.decode(&mem_stream, DecodeOptions::default()).unwrap();
        geom_lin_bf16.clear_cache();
        let fresh_4 = geom_lin_bf16.decode(&mem_stream, DecodeOptions::default()).unwrap();
        assert_eq!(inc_4.scale, fresh_4.scale);
        assert_eq!(inc_4.local_points, fresh_4.local_points);
        assert_eq!(inc_4.camera_to_world, fresh_4.camera_to_world);
    }
}
