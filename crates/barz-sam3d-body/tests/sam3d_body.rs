use barz_sam3d_body::mhr_params::{
    KeypointRegressor, NPOSE, compact_cont_to_model_params_body, compact_cont_to_model_params_hand, decode_raw_pose,
    euler_to_rotmat, fix_wrist_euler, full_to_crop, mat3_mul, mat3_transpose, perspective_projection_points,
    rot6d_to_rotmat, rotation_angle_difference, rotmat_to_euler, rotmat_to_unitquat, unitquat_to_rotmat, xyz_from_6d,
};
use barz_sam3d_body::preprocess::{
    bbox_xyxy_to_cs, compute_cliff_condition, compute_ray_fourier_nhwc, dinov3_rope_sin_cos, fix_aspect_ratio,
    flip_bbox_horizontal, flip_rgb_horizontal, get_warp_matrix, position_embedding_random_grid, prepare_crop,
    warp_affine_rgb,
};
use barz_sam3d_body::{BBox, CameraIntrinsics, Config, Error, write_obj};

fn sample_config_json() -> &'static str {
    r#"{
      "architecture": "sam_3d_body",
      "image_size": [32, 32],
      "image_mean": [0.485, 0.456, 0.406],
      "image_std": [0.229, 0.224, 0.225],
      "backbone": {
        "type": "dinov3_vith16plus",
        "embed_dim": 16,
        "patch_size": 16,
        "depth": 2,
        "num_heads": 2,
        "mlp_hidden_dim": 32,
        "num_storage_tokens": 2,
        "layer_norm_eps": 1e-5
      },
      "decoder": {
        "dim": 16,
        "depth": 2,
        "heads": 2,
        "head_dim": 8,
        "mlp_dim": 16,
        "layer_norm_eps": 1e-6,
        "repeat_pe": true,
        "use_intrin_center": true,
        "do_interm_preds": true,
        "do_hand_detect_tokens": true,
        "do_keypoint_tokens": true,
        "do_keypoint3d_tokens": true
      },
      "prompt_encoder": {
        "num_body_joints": 70,
        "mask_embed_type": "v2"
      },
      "camera_head": {
        "default_scale_factor_body": 1.0,
        "default_scale_factor_hand": 10.0
      },
      "enable_body": true,
      "enable_hand": true
    }"#
}

#[test]
fn config_parses_and_rejects_invalid_values() {
    let cfg = Config::from_json(sample_config_json()).expect("valid config");
    assert_eq!(cfg.grid_size(), (2, 2));

    let bad_arch = sample_config_json().replace("sam_3d_body", "other_model");
    assert!(matches!(Config::from_json(&bad_arch), Err(Error::Config(_))));

    let bad_div = sample_config_json().replace("[32, 32]", "[30, 32]");
    assert!(matches!(Config::from_json(&bad_div), Err(Error::Config(_))));

    let bad_std = sample_config_json().replace("0.229", "0.0");
    assert!(matches!(Config::from_json(&bad_std), Err(Error::Config(_))));

    let bad_joints = sample_config_json().replace("70", "17");
    assert!(matches!(Config::from_json(&bad_joints), Err(Error::Config(_))));
}

#[test]
fn bbox_affine_and_ray_fourier_math() {
    let bbox = BBox::new(10.0, 20.0, 50.0, 100.0).unwrap();
    let (center, scale) = bbox_xyxy_to_cs(bbox, 1.25);
    assert!((center[0] - 30.0).abs() < 1e-6);
    assert!((center[1] - 60.0).abs() < 1e-6);
    assert!((scale[0] - 50.0).abs() < 1e-6);
    assert!((scale[1] - 100.0).abs() < 1e-6);

    let fixed = fix_aspect_ratio(scale, 1.0);
    assert_eq!(fixed, [100.0, 100.0]);

    let affine = get_warp_matrix(center, fixed, [64, 64]);
    let mapped_cx = affine[0][0] * center[0] + affine[0][1] * center[1] + affine[0][2];
    let mapped_cy = affine[1][0] * center[0] + affine[1][1] * center[1] + affine[1][2];
    assert!((mapped_cx - 32.0).abs() < 1e-4);
    assert!((mapped_cy - 32.0).abs() < 1e-4);

    // Horizontal flip round-trip on RGB and bbox.
    let (w, h) = (16, 12);
    let rgb: Vec<u8> = (0..(w * h * 3)).map(|i| ((i * 37) % 256) as u8).collect();
    let flipped = flip_rgb_horizontal(&rgb, w, h).unwrap();
    let unflipped = flip_rgb_horizontal(&flipped, w, h).unwrap();
    assert_eq!(rgb, unflipped);

    let bb_small = BBox::new(2.0, 1.0, 10.0, 9.0).unwrap();
    let bb_f = flip_bbox_horizontal(bb_small, w);
    let bb_rt = flip_bbox_horizontal(bb_f, w);
    assert!((bb_rt.x1 - bb_small.x1).abs() < 1e-6);
    assert!((bb_rt.x2 - bb_small.x2).abs() < 1e-6);

    // Identity warp reproduces image identically.
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let warped = warp_affine_rgb(&rgb, w, h, id, w, h).unwrap();
    assert_eq!(warped, rgb);

    // Ray Fourier encoding has 99 channels, z == 1.0, and finite entries.
    let cam = CameraIntrinsics::default_for_image(640, 480).unwrap();
    let ray_f = compute_ray_fourier_nhwc(affine, cam, 64, 64, 16);
    assert_eq!(ray_f.len(), 4 * 4 * 99);
    for cell in ray_f.as_chunks::<99>().0 {
        assert!((cell[2] - 1.0).abs() < 1e-6);
        assert!(cell.iter().all(|v| v.is_finite()));
    }

    let cliff = compute_cliff_condition(center, fixed[0], [640.0, 480.0], cam, true);
    assert!(cliff.iter().all(|v| v.is_finite()));

    let (sin, cos) = dinov3_rope_sin_cos(2, 2, &[1.0, 10.0]);
    assert_eq!(sin.len(), 4 * 8);
    for (&s, &c) in sin.iter().zip(cos.iter()) {
        assert!((s * s + c * c - 1.0).abs() < 1e-5);
    }

    let gauss = vec![0.25f32; 2 * 8];
    let pe = position_embedding_random_grid(2, 2, &gauss, 8);
    assert_eq!(pe.len(), 4 * 16);
    assert!(pe.iter().all(|v| v.is_finite()));
}

#[test]
fn rotation_euler_and_mhr_param_conversions() {
    let angles = [0.42f32, -0.31, 0.77];
    for conv in ["ZYX", "XZY", "xyz"] {
        let r = euler_to_rotmat(conv, angles);
        let q = rotmat_to_unitquat(r);
        let r2 = unitquat_to_rotmat(q);
        assert!(
            rotation_angle_difference(r, r2) < 1e-4,
            "quat roundtrip failed for {conv}"
        );
        let e2 = rotmat_to_euler(conv, r);
        let r3 = euler_to_rotmat(conv, e2);
        assert!(
            rotation_angle_difference(r, r3) < 1e-4,
            "euler roundtrip failed for {conv}: {angles:?} -> {e2:?}"
        );
    }

    // 6D rotation produces a valid right-handed orthonormal matrix.
    let r6 = rot6d_to_rotmat([0.3, 0.7, -0.2, -0.5, 0.4, 0.9]);
    let prod = mat3_mul(mat3_transpose(r6), r6);
    for (i, row) in prod.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((val - want).abs() < 1e-5);
        }
    }

    // Identity 6D gives zero XYZ Euler.
    let e0 = xyz_from_6d([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    assert!(e0.iter().all(|v| v.abs() < 1e-6));

    // Wrist Euler fix preserves rotation matrix and reduces limit violation on wrapped angles.
    let bad_wrist = [2.6f32, -2.9, 2.7];
    let fixed = fix_wrist_euler(bad_wrist);
    let r_orig = euler_to_rotmat("XZY", bad_wrist);
    let r_fix = euler_to_rotmat("XZY", fixed);
    assert!(rotation_angle_difference(r_orig, r_fix) < 1e-4);
    assert!(fixed != bad_wrist);

    // Zero-initialized continuous body & hand params decode cleanly.
    let mut body_cont = vec![0.0f32; 260];
    for j in 0..23 {
        body_cont[j * 6] = 1.0;
        body_cont[j * 6 + 4] = 1.0;
    }
    for j in 0..58 {
        body_cont[138 + j * 2 + 1] = 1.0;
    }
    let body_p = compact_cont_to_model_params_body(&body_cont).unwrap();
    assert!(body_p.iter().all(|v| v.abs() < 1e-5));

    let mut hand_cont = vec![0.0f32; 54];
    let dofs = [3usize, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1];
    let mut off = 0;
    for d in dofs {
        if d == 3 {
            hand_cont[off] = 1.0;
            hand_cont[off + 4] = 1.0;
        } else {
            for k in 0..d {
                hand_cont[off + 2 * k + 1] = 1.0;
            }
        }
        off += 2 * d;
    }
    let hand_p = compact_cont_to_model_params_hand(&hand_cont).unwrap();
    assert!(hand_p.iter().all(|v| v.abs() < 1e-5));

    let mut raw = vec![0.0f32; NPOSE];
    raw[0] = 1.0;
    raw[4] = 1.0;
    raw[6..266].copy_from_slice(&body_cont);
    raw[518] = 9.0; // face must be zeroed by decode_raw_pose
    let dec = decode_raw_pose(&raw).unwrap();
    assert!(dec.face.iter().all(|&v| v == 0.0));
    assert_eq!(dec.prev_estimate_with_cam([0.5, 0.1, -0.1]).len(), NPOSE + 3);
}

#[test]
fn perspective_projection_keypoint_regressor_and_obj_export() {
    let cam = CameraIntrinsics::default_for_image(640, 480).unwrap();
    let pts = [[0.0f32, 0.0, 0.0], [0.5, -0.25, 0.1]];
    let (kp2d, depth, cam_t) = perspective_projection_points(
        &pts,
        [-0.8, 0.05, -0.02],
        1.0,
        [320.0, 240.0],
        400.0,
        [640.0, 480.0],
        cam,
        true,
    );
    assert_eq!(kp2d.len(), 2);
    assert!(depth.iter().all(|&z| z > 0.0));
    assert!(cam_t[2] > 0.0);

    let affine = get_warp_matrix([320.0, 240.0], [400.0, 400.0], [512, 512]);
    let cropped = full_to_crop(&kp2d, affine, [512, 512]);
    assert_eq!(cropped.len(), 2);
    assert!(cropped.iter().all(|p| p[0].is_finite() && p[1].is_finite()));

    // Sparse KeypointRegressor extracts only referenced vertices and applies hand_only mask.
    let num_verts = 8;
    let num_joints = 4;
    let mut dense = vec![0.0f32; 70 * (num_verts + num_joints)];
    dense[2] = 0.5; // kp 0 uses vert 2
    dense[num_verts + 1] = 0.5; // kp 0 uses joint 1
    dense[25 * (num_verts + num_joints) + 5] = 1.0; // kp 25 (right hand) uses vert 5
    let reg = KeypointRegressor::from_dense(&dense, 70, num_verts, num_joints).unwrap();
    assert_eq!(reg.unique_vert_indices, vec![2, 5]);
    let subset_v = [[100.0, 0.0, 0.0], [0.0, 200.0, 0.0]];
    let joints = [[0.0; 3], [0.0, 0.0, 300.0], [0.0; 3], [0.0; 3]];
    let body_kps = reg.regress(&subset_v, &joints, false);
    assert!((body_kps[0][0] - 0.5).abs() < 1e-6);
    assert!((body_kps[0][2] - 1.5).abs() < 1e-6);
    assert!((body_kps[25][1] - 2.0).abs() < 1e-6);
    let hand_kps = reg.regress(&subset_v, &joints, true);
    assert_eq!(hand_kps[0], [0.0, 0.0, 0.0]);
    assert!((hand_kps[25][1] - 2.0).abs() < 1e-6);

    // OBJ export writes 1-indexed faces and optional camera translation.
    let tmp = std::env::temp_dir().join("barz_sam3d_body_unit_test.obj");
    write_obj(
        &tmp,
        &[[0.0, 1.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        &[[0, 1, 2]],
        Some([1.0, 2.0, 3.0]),
    )
    .unwrap();
    let txt = std::fs::read_to_string(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(txt.contains("v 1.000000 3.000000 5.000000"));
    assert!(txt.contains("f 1 2 3"));
}

#[test]
fn invalid_inputs_are_refused() {
    assert!(BBox::new(10.0, 10.0, 10.0, 20.0).is_err());
    assert!(BBox::new(f32::NAN, 0.0, 10.0, 10.0).is_err());
    assert!(CameraIntrinsics::default_for_image(0, 480).is_err());
    assert!(
        CameraIntrinsics {
            fx: -100.0,
            fy: 100.0,
            cx: 50.0,
            cy: 50.0
        }
        .validate()
        .is_err()
    );
    let bbox = BBox::new(0.0, 0.0, 16.0, 16.0).unwrap();
    assert!(prepare_crop(&[0u8; 10], 16, 16, bbox, 1.25, [32, 32], [0.0; 3], [1.0; 3]).is_err());
}

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod mlx_synthetic {
    use super::sample_config_json;
    use barz_body::npz::{DType as NpyDType, encode_npy, encode_npz};
    use barz_body::{MhrModel, NUM_FACE_EXPRESSION_BLENDSHAPES, NUM_IDENTITY_BLENDSHAPES, PARAMETERS_PER_JOINT};
    use barz_mlx::{Array, Device};
    use barz_sam3d_body::mhr_params::{NPOSE, NUM_JOINTS, NUM_KEYPOINTS};
    use barz_sam3d_body::mlx::{Dtype, Sam3dBodyMlx};
    use barz_sam3d_body::{BBox, Config, InferenceMode};
    use std::collections::BTreeMap;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn i64_bytes(vals: &[i64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn unicode_bytes(strings: &[&str], width: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(strings.len() * width * 4);
        for &s in strings {
            let mut chars: Vec<u32> = s.chars().map(u32::from).collect();
            chars.resize(width, 0);
            for c in chars {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        out
    }

    /// Minimal schema-valid 127-joint, 8-vertex synthetic MHR rig matching SAM 3D Body's
    /// 204-param / 127-joint interface, with zero external files.
    fn synthetic_mhr_model() -> MhrModel {
        let nj = NUM_JOINTS; // 127
        let nv = 8usize;
        let num_shapes = NUM_IDENTITY_BLENDSHAPES + NUM_FACE_EXPRESSION_BLENDSHAPES; // 117
        let num_model_params = 204usize;
        let total_params = num_model_params + num_shapes; // 321
        let num_joint_params = nj * PARAMETERS_PER_JOINT; // 889

        let mut joint_offsets = vec![0.0f32; nj * 3];
        for j in 1..nj {
            joint_offsets[j * 3] = (j as f32) * 0.2;
            joint_offsets[j * 3 + 1] = 10.0 + (j as f32) * 0.3;
        }
        let mut joint_prerotations = vec![0.0f32; nj * 4];
        for j in 0..nj {
            joint_prerotations[j * 4 + 3] = 1.0;
        }
        let mut joint_parents = vec![0i32; nj];
        joint_parents[0] = -1;
        let jname_storage: Vec<String> = (0..nj).map(|j| format!("j{j}")).collect();
        let jname_refs: Vec<&str> = jname_storage.iter().map(String::as_str).collect();

        // Single-level star tree: joints 1..127 all attach directly to root 0.
        let mut fk_indices = Vec::with_capacity(2 * (nj - 1));
        for j in 1..nj {
            fk_indices.push(j as i64);
        }
        fk_indices.extend(std::iter::repeat_n(0i64, nj - 1));
        let fk_sizes = vec![(nj - 1) as i64];

        let mut inv_bind = vec![0.0f32; nj * 8];
        for j in 0..nj {
            inv_bind[j * 8] = -joint_offsets[j * 3];
            inv_bind[j * 8 + 1] = -joint_offsets[j * 3 + 1];
            inv_bind[j * 8 + 2] = -joint_offsets[j * 3 + 2];
            inv_bind[j * 8 + 6] = 1.0;
            inv_bind[j * 8 + 7] = 1.0;
        }

        let mut pt = vec![0.0f32; num_joint_params * total_params];
        for i in 0..num_model_params {
            pt[i * total_params + i] = 0.05;
        }
        let pname_storage: Vec<String> = (0..total_params).map(|i| format!("p{i}")).collect();
        let pname_refs: Vec<&str> = pname_storage.iter().map(String::as_str).collect();
        let flags = vec![0u8; total_params];
        let active_joints = vec![1u8; nj];

        let feat_dim = (nj - 2) * 6;
        let mut sparse_mask = vec![0u8; feat_dim];
        sparse_mask[0] = 1;

        let rig_arrays: Vec<(&str, Vec<u8>)> = vec![
            (
                "schema_version",
                encode_npy(NpyDType::I64, &[1], &i64_bytes(&[1])).unwrap(),
            ),
            (
                "joint_offsets",
                encode_npy(NpyDType::F32, &[nj, 3], &f32_bytes(&joint_offsets)).unwrap(),
            ),
            (
                "joint_prerotations",
                encode_npy(NpyDType::F32, &[nj, 4], &f32_bytes(&joint_prerotations)).unwrap(),
            ),
            (
                "joint_parents",
                encode_npy(NpyDType::I32, &[nj], &i32_bytes(&joint_parents)).unwrap(),
            ),
            (
                "joint_names",
                encode_npy(NpyDType::Unicode(8), &[nj], &unicode_bytes(&jname_refs, 8)).unwrap(),
            ),
            (
                "fk_indices",
                encode_npy(NpyDType::I64, &[2, nj - 1], &i64_bytes(&fk_indices)).unwrap(),
            ),
            (
                "fk_sizes",
                encode_npy(NpyDType::I64, &[1], &i64_bytes(&fk_sizes)).unwrap(),
            ),
            (
                "inverse_bind_pose",
                encode_npy(NpyDType::F32, &[nj, 8], &f32_bytes(&inv_bind)).unwrap(),
            ),
            (
                "parameter_transform",
                encode_npy(NpyDType::F32, &[num_joint_params, total_params], &f32_bytes(&pt)).unwrap(),
            ),
            (
                "parameter_names",
                encode_npy(NpyDType::Unicode(8), &[total_params], &unicode_bytes(&pname_refs, 8)).unwrap(),
            ),
            (
                "pose_parameters",
                encode_npy(NpyDType::Bool, &[total_params], &flags).unwrap(),
            ),
            (
                "rigid_parameters",
                encode_npy(NpyDType::Bool, &[total_params], &flags).unwrap(),
            ),
            (
                "scaling_parameters",
                encode_npy(NpyDType::Bool, &[total_params], &flags).unwrap(),
            ),
            (
                "active_joints",
                encode_npy(NpyDType::Bool, &[nj], &active_joints).unwrap(),
            ),
            (
                "limit_min",
                encode_npy(NpyDType::F32, &[1], &f32_bytes(&[-1.0])).unwrap(),
            ),
            (
                "limit_max",
                encode_npy(NpyDType::F32, &[1], &f32_bytes(&[1.0])).unwrap(),
            ),
            (
                "limit_weight",
                encode_npy(NpyDType::F32, &[1], &f32_bytes(&[1.0])).unwrap(),
            ),
            (
                "limit_parameter_index",
                encode_npy(NpyDType::I32, &[1], &i32_bytes(&[0])).unwrap(),
            ),
            (
                "posedirs_sparse_mask",
                encode_npy(NpyDType::Bool, &[1, feat_dim], &sparse_mask).unwrap(),
            ),
            (
                "0.sparse_indices",
                encode_npy(NpyDType::I64, &[2, 1], &i64_bytes(&[0, 0])).unwrap(),
            ),
            (
                "0.sparse_weight",
                encode_npy(NpyDType::F32, &[1], &f32_bytes(&[0.1])).unwrap(),
            ),
        ];

        let mut base_shape = vec![0.0f32; nv * 3];
        for v in 0..nv {
            base_shape[v * 3] = (v as f32 - 3.5) * 8.0;
            base_shape[v * 3 + 1] = (v as f32) * 12.0;
            base_shape[v * 3 + 2] = if v % 2 == 0 { 5.0 } else { -5.0 };
        }
        let shape_vectors = vec![0.0f32; num_shapes * nv * 3];
        let corrective_blendshapes = vec![0.0f32; nv * 3];
        let faces = vec![0i32, 1, 2, 2, 3, 4, 4, 5, 6, 5, 6, 7];
        let texcoords = vec![0.0f32; 8];
        let texcoord_faces = vec![0i32, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        let skin_indices: Vec<i32> = (0..nv).flat_map(|v| [v as i32, 0]).collect();
        let skin_weights: Vec<f32> = (0..nv).flat_map(|_| [1.0f32, 0.0]).collect();

        let lod_arrays: Vec<(&str, Vec<u8>)> = vec![
            (
                "schema_version",
                encode_npy(NpyDType::I64, &[1], &i64_bytes(&[1])).unwrap(),
            ),
            ("lod", encode_npy(NpyDType::I64, &[1], &i64_bytes(&[1])).unwrap()),
            (
                "base_shape",
                encode_npy(NpyDType::F32, &[nv, 3], &f32_bytes(&base_shape)).unwrap(),
            ),
            (
                "shape_vectors",
                encode_npy(NpyDType::F32, &[num_shapes, nv, 3], &f32_bytes(&shape_vectors)).unwrap(),
            ),
            (
                "corrective_blendshapes",
                encode_npy(NpyDType::F32, &[1, nv, 3], &f32_bytes(&corrective_blendshapes)).unwrap(),
            ),
            ("faces", encode_npy(NpyDType::I32, &[4, 3], &i32_bytes(&faces)).unwrap()),
            (
                "texcoords",
                encode_npy(NpyDType::F32, &[4, 2], &f32_bytes(&texcoords)).unwrap(),
            ),
            (
                "texcoord_faces",
                encode_npy(NpyDType::I32, &[4, 3], &i32_bytes(&texcoord_faces)).unwrap(),
            ),
            (
                "skin_indices",
                encode_npy(NpyDType::I32, &[nv, 2], &i32_bytes(&skin_indices)).unwrap(),
            ),
            (
                "skin_weights",
                encode_npy(NpyDType::F32, &[nv, 2], &f32_bytes(&skin_weights)).unwrap(),
            ),
        ];

        let rig_refs: Vec<(&str, &[u8])> = rig_arrays.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let lod_refs: Vec<(&str, &[u8])> = lod_arrays.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        MhrModel::from_npz_bytes(encode_npz(&rig_refs).unwrap(), encode_npz(&lod_refs).unwrap(), 1)
            .expect("synthetic MHR")
    }

    fn det_tensor(shape: &[i32], seed: u64, scale: f32) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            vals.push(u * scale);
        }
        Array::from_f32(&vals, shape)
    }

    fn ones(shape: &[i32]) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        Array::from_f32(&vec![1.0f32; n], shape)
    }

    fn zeros(shape: &[i32]) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        Array::from_f32(&vec![0.0f32; n], shape)
    }

    fn build_synthetic_tensors(cfg: &Config, num_verts: usize) -> BTreeMap<String, Array> {
        let mut t = BTreeMap::new();
        let d = cfg.backbone.embed_dim as i32;
        let p = cfg.backbone.patch_size as i32;
        let mlp = cfg.backbone.mlp_hidden_dim as i32;
        let hd = d / cfg.backbone.num_heads as i32;
        let d_dec = cfg.decoder.dim as i32;
        let inner = (cfg.decoder.heads * cfg.decoder.head_dim) as i32;
        let d_mlp = cfg.decoder.mlp_dim as i32;

        let mut ins = |k: String, a: Array| {
            t.insert(k, a);
        };

        // Backbone
        ins(
            "backbone.encoder.patch_embed.proj.weight".into(),
            det_tensor(&[d, 3, p, p], 1, 0.02),
        );
        ins("backbone.encoder.patch_embed.proj.bias".into(), zeros(&[d]));
        ins("backbone.encoder.cls_token".into(), det_tensor(&[1, 1, d], 2, 0.02));
        ins(
            "backbone.encoder.storage_tokens".into(),
            det_tensor(&[1, cfg.backbone.num_storage_tokens as i32, d], 3, 0.02),
        );
        let periods: Vec<f32> = (0..(hd / 4) as usize)
            .map(|k| 100.0f32.powf(2.0 * k as f32 / (hd / 2) as f32))
            .collect();
        ins(
            "backbone.encoder.rope_embed.periods".into(),
            Array::from_f32(&periods, &[hd / 4]),
        );
        for i in 0..cfg.backbone.depth {
            let pfx = format!("backbone.encoder.blocks.{i}");
            let s0 = 100 + i as u64 * 20;
            ins(format!("{pfx}.norm1.weight"), ones(&[d]));
            ins(format!("{pfx}.norm1.bias"), zeros(&[d]));
            ins(format!("{pfx}.attn.qkv.weight"), det_tensor(&[3 * d, d], s0 + 1, 0.03));
            ins(format!("{pfx}.attn.qkv.bias"), zeros(&[3 * d]));
            ins(format!("{pfx}.attn.proj.weight"), det_tensor(&[d, d], s0 + 2, 0.03));
            ins(format!("{pfx}.attn.proj.bias"), zeros(&[d]));
            ins(format!("{pfx}.ls1.gamma"), ones(&[d]));
            ins(format!("{pfx}.norm2.weight"), ones(&[d]));
            ins(format!("{pfx}.norm2.bias"), zeros(&[d]));
            ins(format!("{pfx}.mlp.w1.weight"), det_tensor(&[mlp, d], s0 + 3, 0.03));
            ins(format!("{pfx}.mlp.w1.bias"), zeros(&[mlp]));
            ins(format!("{pfx}.mlp.w2.weight"), det_tensor(&[mlp, d], s0 + 4, 0.03));
            ins(format!("{pfx}.mlp.w2.bias"), zeros(&[mlp]));
            ins(format!("{pfx}.mlp.w3.weight"), det_tensor(&[d, mlp], s0 + 5, 0.03));
            ins(format!("{pfx}.mlp.w3.bias"), zeros(&[d]));
            ins(format!("{pfx}.ls2.gamma"), ones(&[d]));
        }
        ins("backbone.encoder.norm.weight".into(), ones(&[d]));
        ins("backbone.encoder.norm.bias".into(), zeros(&[d]));

        // Prompt encoder & shared heads
        ins(
            "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix".into(),
            det_tensor(&[2, d / 2], 500, 0.5),
        );
        ins(
            "hand_pe_layer.positional_encoding_gaussian_matrix".into(),
            det_tensor(&[2, d / 2], 501, 0.5),
        );
        for i in 0..NUM_KEYPOINTS {
            ins(
                format!("prompt_encoder.point_embeddings.{i}.weight"),
                det_tensor(&[1, d], 600 + i as u64, 0.02),
            );
        }
        ins(
            "prompt_encoder.not_a_point_embed.weight".into(),
            det_tensor(&[1, d], 700, 0.02),
        );
        ins(
            "prompt_encoder.invalid_point_embed.weight".into(),
            det_tensor(&[1, d], 701, 0.02),
        );
        ins("prompt_encoder.no_mask_embed.weight".into(), zeros(&[1, d]));
        ins("prompt_to_token.weight".into(), det_tensor(&[d_dec, d], 702, 0.03));
        ins("prompt_to_token.bias".into(), zeros(&[d_dec]));
        ins("hand_box_embedding.weight".into(), det_tensor(&[2, d_dec], 703, 0.02));
        ins(
            "bbox_embed.layers.0.weight".into(),
            det_tensor(&[d_dec, d_dec], 704, 0.02),
        );
        ins("bbox_embed.layers.0.bias".into(), zeros(&[d_dec]));
        ins(
            "bbox_embed.layers.1.weight".into(),
            det_tensor(&[d_dec, d_dec], 705, 0.02),
        );
        ins("bbox_embed.layers.1.bias".into(), zeros(&[d_dec]));
        ins("bbox_embed.layers.2.weight".into(), det_tensor(&[4, d_dec], 706, 0.02));
        // Bias hand boxes toward sensible ~0.3-wide boxes inside the crop so Full mode crops validly.
        ins(
            "bbox_embed.layers.2.bias".into(),
            Array::from_f32(&[0.0, 0.0, -0.5, -0.5], &[4]),
        );
        ins("hand_cls_embed.weight".into(), det_tensor(&[2, d_dec], 707, 0.02));
        ins("hand_cls_embed.bias".into(), zeros(&[2]));

        // Body & hand decoder branches
        for (b_idx, sfx) in ["", "_hand"].iter().enumerate() {
            let base = 1000 + b_idx as u64 * 500;
            ins(
                format!("ray_cond_emb{sfx}.conv.weight"),
                det_tensor(&[d, d + 99, 1, 1], base + 1, 0.02),
            );
            ins(format!("ray_cond_emb{sfx}.norm.weight"), ones(&[d]));
            ins(format!("ray_cond_emb{sfx}.norm.bias"), zeros(&[d]));
            let mut init_p = vec![0.0f32; NPOSE];
            init_p[0] = 1.0;
            init_p[4] = 1.0;
            ins(
                format!("init_pose{sfx}.weight"),
                Array::from_f32(&init_p, &[1, NPOSE as i32]),
            );
            ins(
                format!("init_camera{sfx}.weight"),
                Array::from_f32(&[-0.6, 0.0, 0.0], &[1, 3]),
            );
            ins(
                format!("init_to_token_mhr{sfx}.weight"),
                det_tensor(&[d_dec, (NPOSE + 6) as i32], base + 2, 0.02),
            );
            ins(format!("init_to_token_mhr{sfx}.bias"), zeros(&[d_dec]));
            ins(
                format!("prev_to_token_mhr{sfx}.weight"),
                det_tensor(&[d_dec, (NPOSE + 3) as i32], base + 3, 0.02),
            );
            ins(format!("prev_to_token_mhr{sfx}.bias"), zeros(&[d_dec]));
            ins(
                format!("keypoint_embedding{sfx}.weight"),
                det_tensor(&[NUM_KEYPOINTS as i32, d_dec], base + 4, 0.02),
            );
            ins(
                format!("keypoint3d_embedding{sfx}.weight"),
                det_tensor(&[NUM_KEYPOINTS as i32, d_dec], base + 5, 0.02),
            );
            ins(
                format!("keypoint_posemb_linear{sfx}.layers.0.0.weight"),
                det_tensor(&[d_dec, 2], base + 6, 0.02),
            );
            ins(format!("keypoint_posemb_linear{sfx}.layers.0.0.bias"), zeros(&[d_dec]));
            ins(
                format!("keypoint_posemb_linear{sfx}.layers.1.weight"),
                det_tensor(&[d_dec, d_dec], base + 7, 0.02),
            );
            ins(format!("keypoint_posemb_linear{sfx}.layers.1.bias"), zeros(&[d_dec]));
            ins(
                format!("keypoint_feat_linear{sfx}.weight"),
                det_tensor(&[d_dec, d], base + 8, 0.02),
            );
            ins(format!("keypoint_feat_linear{sfx}.bias"), zeros(&[d_dec]));
            ins(
                format!("keypoint3d_posemb_linear{sfx}.layers.0.0.weight"),
                det_tensor(&[d_dec, 3], base + 9, 0.02),
            );
            ins(
                format!("keypoint3d_posemb_linear{sfx}.layers.0.0.bias"),
                zeros(&[d_dec]),
            );
            ins(
                format!("keypoint3d_posemb_linear{sfx}.layers.1.weight"),
                det_tensor(&[d_dec, d_dec], base + 10, 0.02),
            );
            ins(format!("keypoint3d_posemb_linear{sfx}.layers.1.bias"), zeros(&[d_dec]));

            for l in 0..cfg.decoder.depth {
                let lp = format!("decoder{sfx}.layers.{l}");
                let ls = base + 50 + l as u64 * 30;
                ins(format!("{lp}.ln1.weight"), ones(&[d_dec]));
                ins(format!("{lp}.ln1.bias"), zeros(&[d_dec]));
                ins(
                    format!("{lp}.self_attn.q_proj.weight"),
                    det_tensor(&[inner, d_dec], ls + 1, 0.03),
                );
                ins(format!("{lp}.self_attn.q_proj.bias"), zeros(&[inner]));
                ins(
                    format!("{lp}.self_attn.k_proj.weight"),
                    det_tensor(&[inner, d_dec], ls + 2, 0.03),
                );
                ins(format!("{lp}.self_attn.k_proj.bias"), zeros(&[inner]));
                ins(
                    format!("{lp}.self_attn.v_proj.weight"),
                    det_tensor(&[inner, d_dec], ls + 3, 0.03),
                );
                ins(format!("{lp}.self_attn.v_proj.bias"), zeros(&[inner]));
                ins(
                    format!("{lp}.self_attn.proj.weight"),
                    det_tensor(&[d_dec, inner], ls + 4, 0.03),
                );
                ins(format!("{lp}.self_attn.proj.bias"), zeros(&[d_dec]));
                ins(format!("{lp}.ln2_1.weight"), ones(&[d_dec]));
                ins(format!("{lp}.ln2_1.bias"), zeros(&[d_dec]));
                ins(format!("{lp}.ln2_2.weight"), ones(&[d]));
                ins(format!("{lp}.ln2_2.bias"), zeros(&[d]));
                ins(
                    format!("{lp}.cross_attn.q_proj.weight"),
                    det_tensor(&[inner, d_dec], ls + 5, 0.03),
                );
                ins(format!("{lp}.cross_attn.q_proj.bias"), zeros(&[inner]));
                ins(
                    format!("{lp}.cross_attn.k_proj.weight"),
                    det_tensor(&[inner, d], ls + 6, 0.03),
                );
                ins(format!("{lp}.cross_attn.k_proj.bias"), zeros(&[inner]));
                ins(
                    format!("{lp}.cross_attn.v_proj.weight"),
                    det_tensor(&[inner, d], ls + 7, 0.03),
                );
                ins(format!("{lp}.cross_attn.v_proj.bias"), zeros(&[inner]));
                ins(
                    format!("{lp}.cross_attn.proj.weight"),
                    det_tensor(&[d_dec, inner], ls + 8, 0.03),
                );
                ins(format!("{lp}.cross_attn.proj.bias"), zeros(&[d_dec]));
                ins(format!("{lp}.ln3.weight"), ones(&[d_dec]));
                ins(format!("{lp}.ln3.bias"), zeros(&[d_dec]));
                ins(
                    format!("{lp}.ffn.layers.0.0.weight"),
                    det_tensor(&[d_mlp, d_dec], ls + 9, 0.03),
                );
                ins(format!("{lp}.ffn.layers.0.0.bias"), zeros(&[d_mlp]));
                ins(
                    format!("{lp}.ffn.layers.1.weight"),
                    det_tensor(&[d_dec, d_mlp], ls + 10, 0.03),
                );
                ins(format!("{lp}.ffn.layers.1.bias"), zeros(&[d_dec]));
                ins(format!("{lp}.ln_pe_1.weight"), ones(&[d_dec]));
                ins(format!("{lp}.ln_pe_1.bias"), zeros(&[d_dec]));
                ins(format!("{lp}.ln_pe_2.weight"), ones(&[d]));
                ins(format!("{lp}.ln_pe_2.bias"), zeros(&[d]));
            }
            ins(format!("decoder{sfx}.norm_final.weight"), ones(&[d_dec]));
            ins(format!("decoder{sfx}.norm_final.bias"), zeros(&[d_dec]));

            ins(
                format!("head_pose{sfx}.proj.layers.0.0.weight"),
                det_tensor(&[d_dec, d_dec], base + 20, 0.02),
            );
            ins(format!("head_pose{sfx}.proj.layers.0.0.bias"), zeros(&[d_dec]));
            ins(
                format!("head_pose{sfx}.proj.layers.1.weight"),
                det_tensor(&[NPOSE as i32, d_dec], base + 21, 0.02),
            );
            ins(format!("head_pose{sfx}.proj.layers.1.bias"), zeros(&[NPOSE as i32]));
            ins(
                format!("head_camera{sfx}.proj.layers.0.0.weight"),
                det_tensor(&[d_dec, d_dec], base + 22, 0.02),
            );
            ins(format!("head_camera{sfx}.proj.layers.0.0.bias"), zeros(&[d_dec]));
            ins(
                format!("head_camera{sfx}.proj.layers.1.weight"),
                det_tensor(&[3, d_dec], base + 23, 0.02),
            );
            ins(format!("head_camera{sfx}.proj.layers.1.bias"), zeros(&[3]));
        }

        // Static MHR head buffers
        ins("head_pose.scale_mean".into(), zeros(&[68]));
        let mut sc = vec![0.0f32; 28 * 68];
        for i in 0..28 {
            sc[i * 68 + i] = 1.0;
        }
        ins("head_pose.scale_comps".into(), Array::from_f32(&sc, &[28, 68]));
        ins("head_pose.hand_pose_mean".into(), zeros(&[54]));
        let mut hpc = vec![0.0f32; 54 * 54];
        for i in 0..54 {
            hpc[i * 54 + i] = 1.0;
        }
        ins("head_pose.hand_pose_comps".into(), Array::from_f32(&hpc, &[54, 54]));
        let hl: Vec<i32> = (68..95).collect();
        let hr: Vec<i32> = (95..122).collect();
        ins("head_pose.hand_joint_idxs_left".into(), Array::from_i32(&hl, &[27]));
        ins("head_pose.hand_joint_idxs_right".into(), Array::from_i32(&hr, &[27]));

        let mut jr = vec![0.0f32; NUM_JOINTS * 9];
        for j in 0..NUM_JOINTS {
            jr[j * 9] = 1.0;
            jr[j * 9 + 4] = 1.0;
            jr[j * 9 + 8] = 1.0;
        }
        ins(
            "head_pose.joint_rotation".into(),
            Array::from_f32(&jr, &[NUM_JOINTS as i32, 3, 3]),
        );
        ins(
            "head_pose_hand.right_wrist_coords".into(),
            Array::from_f32(&[0.2, 0.3, 0.0], &[3]),
        );
        ins("head_pose_hand.root_coords".into(), zeros(&[3]));
        ins(
            "head_pose_hand.local_to_world_wrist".into(),
            Array::from_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[3, 3]),
        );
        let nonhand: Vec<i32> = (0..145).collect();
        ins(
            "head_pose_hand.nonhand_param_idxs".into(),
            Array::from_i32(&nonhand, &[145]),
        );

        let cols = num_verts + NUM_JOINTS;
        let mut kp_map = vec![0.0f32; NUM_KEYPOINTS * cols];
        for k in 0..NUM_KEYPOINTS {
            kp_map[k * cols + (k % num_verts)] = 0.5;
            kp_map[k * cols + num_verts + (k % NUM_JOINTS)] = 0.5;
        }
        ins(
            "head_pose.keypoint_mapping".into(),
            Array::from_f32(&kp_map, &[NUM_KEYPOINTS as i32, cols as i32]),
        );

        t
    }

    fn synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                out[i] = ((x * 5 + y * 3) % 256) as u8;
                out[i + 1] = ((x * 2 + y * 7) % 256) as u8;
                out[i + 2] = ((x * 11 + y) % 256) as u8;
            }
        }
        out
    }

    #[test]
    fn synthetic_mlx_cpu_body_and_full_modes() {
        let cfg = Config::from_json(sample_config_json()).unwrap();
        let mhr = synthetic_mhr_model();
        let tensors = build_synthetic_tensors(&cfg, mhr.num_vertices());
        let model = Sam3dBodyMlx::from_tensors(cfg, tensors, mhr, None, Device::Cpu, Dtype::Float32)
            .expect("build synthetic CPU model");

        let rgb = synthetic_rgb(64, 64);
        let bbox = BBox::new(8.0, 4.0, 56.0, 60.0).unwrap();

        let body = model
            .estimate(&rgb, 64, 64, bbox, None, InferenceMode::BodyOnly)
            .expect("body estimate");
        assert_eq!(body.vertices.len(), 8);
        assert_eq!(body.faces.len(), 4);
        assert_eq!(body.keypoints_3d.len(), 70);
        assert_eq!(body.keypoints_2d.len(), 70);
        assert_eq!(body.joint_coords.len(), 127);
        assert_eq!(body.mhr_model_params.len(), 204);
        assert!(body.vertices.iter().all(|v| v.iter().all(|c| c.is_finite())));

        let full = model
            .estimate(&rgb, 64, 64, bbox, None, InferenceMode::Full)
            .expect("full estimate");
        assert_eq!(full.vertices.len(), 8);
        assert!(full.vertices.iter().all(|v| v.iter().all(|c| c.is_finite())));
    }

    #[test]
    fn synthetic_mlx_gpu_matches_cpu_and_supports_reduced_dtypes() {
        let cfg = Config::from_json(sample_config_json()).unwrap();
        let mhr_cpu = synthetic_mhr_model();
        let mhr_gpu = synthetic_mhr_model();
        let mhr_bf16 = synthetic_mhr_model();

        let cpu = Sam3dBodyMlx::from_tensors(
            cfg.clone(),
            build_synthetic_tensors(&cfg, mhr_cpu.num_vertices()),
            mhr_cpu,
            None,
            Device::Cpu,
            Dtype::Float32,
        )
        .unwrap();
        let gpu = Sam3dBodyMlx::from_tensors(
            cfg.clone(),
            build_synthetic_tensors(&cfg, mhr_gpu.num_vertices()),
            mhr_gpu,
            None,
            Device::Gpu,
            Dtype::Float32,
        )
        .unwrap();
        let gpu_bf16 = Sam3dBodyMlx::from_tensors(
            cfg.clone(),
            build_synthetic_tensors(&cfg, mhr_bf16.num_vertices()),
            mhr_bf16,
            None,
            Device::Gpu,
            Dtype::BFloat16,
        )
        .unwrap();

        let rgb = synthetic_rgb(64, 64);
        let bbox = BBox::new(8.0, 4.0, 56.0, 60.0).unwrap();

        let e_cpu = cpu.estimate(&rgb, 64, 64, bbox, None, InferenceMode::Full).unwrap();
        let e_gpu = gpu.estimate(&rgb, 64, 64, bbox, None, InferenceMode::Full).unwrap();
        let e_bf16 = gpu_bf16
            .estimate(&rgb, 64, 64, bbox, None, InferenceMode::BodyOnly)
            .unwrap();

        let max_v_diff = e_cpu
            .vertices
            .iter()
            .zip(e_gpu.vertices.iter())
            .flat_map(|(a, b)| [(a[0] - b[0]).abs(), (a[1] - b[1]).abs(), (a[2] - b[2]).abs()])
            .fold(0.0f32, f32::max);
        assert!(max_v_diff < 1e-4, "CPU vs GPU synthetic vertex mismatch: {max_v_diff}");
        assert!(e_bf16.vertices.iter().all(|v| v.iter().all(|c| c.is_finite())));
    }
}
