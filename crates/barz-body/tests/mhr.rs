use std::f32::consts::FRAC_PI_2;

use barz_body::npz::{DType, NpyArray, NpzArchive, encode_npy, encode_npz};
use barz_body::{
    Error, MhrModel, MhrParams, NUM_FACE_EXPRESSION_BLENDSHAPES, NUM_IDENTITY_BLENDSHAPES, PARAMETERS_PER_JOINT,
    compute_vertex_normals,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f64_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn unicode_bytes(strings: &[&str], width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(strings.len() * width * 4);
    for &s in strings {
        let mut chars: Vec<u32> = s.chars().map(u32::from).collect();
        assert!(chars.len() <= width);
        chars.resize(width, 0);
        for c in chars {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

fn assert_vec3_close(got: [f32; 3], want: [f32; 3], tol: f32, label: &str) {
    for c in 0..3 {
        let diff = (got[c] - want[c]).abs();
        assert!(
            diff <= tol,
            "{label}[{c}]: got {}, want {}, diff {} > tol {}",
            got[c],
            want[c],
            diff,
            tol
        );
    }
}

/// Builds a compact, schema-valid 4-joint / 8-vertex synthetic MHR rig & LOD archive.
///
/// Skeleton chain:
/// - joint 0 (`body_world`): offset (0, 0, 0), parent -1
/// - joint 1 (`root`): offset (1, 0, 0), parent 0
/// - joint 2 (`arm`): offset (0, 2, 0), parent 1
/// - joint 3 (`hand`): offset (0, 3, 0), parent 2
///
/// Bind world positions: j0=(0,0,0), j1=(1,0,0), j2=(1,2,0), j3=(1,5,0).
/// Parameter transform maps `model_parameters[0..28]` directly 1-to-1 to `joint_params[0..28]`.
fn build_synthetic_rig(schema_version: i64, lod_in_file: i64) -> (Vec<u8>, Vec<u8>) {
    let num_joints = 4usize;
    let num_verts = 8usize;
    let num_shapes = NUM_IDENTITY_BLENDSHAPES + NUM_FACE_EXPRESSION_BLENDSHAPES; // 117
    let num_model_params = num_joints * PARAMETERS_PER_JOINT; // 28
    let total_params = num_model_params + num_shapes; // 145

    let joint_offsets: Vec<f32> = vec![
        0.0, 0.0, 0.0, // j0
        1.0, 0.0, 0.0, // j1
        0.0, 2.0, 0.0, // j2
        0.0, 3.0, 0.0, // j3
    ];
    let joint_prerotations: Vec<f32> = vec![
        0.0, 0.0, 0.0, 1.0, // j0 identity
        0.0, 0.0, 0.0, 1.0, // j1 identity
        0.0, 0.0, 0.0, 1.0, // j2 identity
        0.0, 0.0, 0.0, 1.0, // j3 identity
    ];
    let joint_parents: Vec<i32> = vec![-1, 0, 1, 2];
    let joint_names = ["body_world", "root", "arm", "hand"];

    // Parallel prefix scan for chain 0 -> 1 -> 2 -> 3:
    // Level 0: (1, 0), (2, 1), (3, 2) -> j1 = g0*l1, j2 = l1*l2, j3 = l2*l3
    // Level 1: (2, 0), (3, 1)         -> j2 = g0*(l1*l2), j3 = (g0*l1)*(l2*l3)
    // Notice level 0 reads j1 and j2 before overwriting them, testing out-of-place level semantics!
    let fk_indices: Vec<i64> = vec![
        1, 2, 3, 2, 3, // children
        0, 1, 2, 0, 1, // parents
    ];
    let fk_sizes: Vec<i64> = vec![3, 2];

    // Inverse bind pose = inverse of bind world positions (translations negated, identity rot, scale 1).
    let inverse_bind_pose: Vec<f32> = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, // j0
        -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, // j1
        -1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, // j2
        -1.0, -5.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, // j3
    ];

    // Parameter transform: [28, total_params], identity on the first 28 columns.
    let mut pt = vec![0.0_f32; num_model_params * total_params];
    for r in 0..num_model_params {
        pt[r * total_params + r] = 1.0;
    }

    let param_name_storage: Vec<String> = (0..total_params).map(|i| format!("p_{i}")).collect();
    let param_name_refs: Vec<&str> = param_name_storage.iter().map(String::as_str).collect();
    let flags = vec![0u8; total_params];
    let active_joints = vec![1u8; num_joints];

    // Pose correctives: 2 non-root joints (j2, j3) -> 12 pose features -> 2 components.
    // Component 0 activates positively when j2 rotates around Y (feat[2] = -sin(ry) -> weight -1.0 -> +sin(ry))
    // Component 1 activates with weight +1.0 on feat[2] (= -sin(ry), so negative when ry > 0 -> ReLU zeros it!)
    let num_comp = 2usize;
    let feat_dim = (num_joints - 2) * 6; // 12
    let mut sparse_mask = vec![0u8; num_comp * feat_dim];
    sparse_mask[2] = 1; // (0, 2)
    sparse_mask[feat_dim + 2] = 1; // (1, 2)
    let sparse_indices: Vec<i64> = vec![
        0, 1, // rows
        2, 2, // cols
    ];
    let sparse_weight: Vec<f32> = vec![-1.0, 1.0];

    let rig_arrays: Vec<(&str, Vec<u8>)> = vec![
        (
            "schema_version",
            encode_npy(DType::I64, &[1], &i64_bytes(&[schema_version])).unwrap(),
        ),
        (
            "joint_offsets",
            encode_npy(DType::F32, &[num_joints, 3], &f32_bytes(&joint_offsets)).unwrap(),
        ),
        (
            "joint_prerotations",
            encode_npy(DType::F32, &[num_joints, 4], &f32_bytes(&joint_prerotations)).unwrap(),
        ),
        (
            "joint_parents",
            encode_npy(DType::I32, &[num_joints], &i32_bytes(&joint_parents)).unwrap(),
        ),
        (
            "joint_names",
            encode_npy(DType::Unicode(16), &[num_joints], &unicode_bytes(&joint_names, 16)).unwrap(),
        ),
        (
            "fk_indices",
            encode_npy(DType::I64, &[2, 5], &i64_bytes(&fk_indices)).unwrap(),
        ),
        ("fk_sizes", encode_npy(DType::I64, &[2], &i64_bytes(&fk_sizes)).unwrap()),
        (
            "inverse_bind_pose",
            encode_npy(DType::F32, &[num_joints, 8], &f32_bytes(&inverse_bind_pose)).unwrap(),
        ),
        (
            "parameter_transform",
            encode_npy(DType::F32, &[num_model_params, total_params], &f32_bytes(&pt)).unwrap(),
        ),
        (
            "parameter_names",
            encode_npy(DType::Unicode(8), &[total_params], &unicode_bytes(&param_name_refs, 8)).unwrap(),
        ),
        (
            "pose_parameters",
            encode_npy(DType::Bool, &[total_params], &flags).unwrap(),
        ),
        (
            "rigid_parameters",
            encode_npy(DType::Bool, &[total_params], &flags).unwrap(),
        ),
        (
            "scaling_parameters",
            encode_npy(DType::Bool, &[total_params], &flags).unwrap(),
        ),
        (
            "active_joints",
            encode_npy(DType::Bool, &[num_joints], &active_joints).unwrap(),
        ),
        ("limit_min", encode_npy(DType::F32, &[1], &f32_bytes(&[-1.0])).unwrap()),
        ("limit_max", encode_npy(DType::F32, &[1], &f32_bytes(&[1.0])).unwrap()),
        (
            "limit_weight",
            encode_npy(DType::F32, &[1], &f32_bytes(&[1.0])).unwrap(),
        ),
        (
            "limit_parameter_index",
            encode_npy(DType::I32, &[1], &i32_bytes(&[0])).unwrap(),
        ),
        (
            "posedirs_sparse_mask",
            encode_npy(DType::Bool, &[num_comp, feat_dim], &sparse_mask).unwrap(),
        ),
        (
            "0.sparse_indices",
            encode_npy(DType::I64, &[2, 2], &i64_bytes(&sparse_indices)).unwrap(),
        ),
        (
            "0.sparse_weight",
            encode_npy(DType::F32, &[2], &f32_bytes(&sparse_weight)).unwrap(),
        ),
    ];

    // Base mesh: 8 vertices near the 4 joints.
    let base_shape: Vec<f32> = vec![
        0.0, 0.0, 0.0, // v0 on j0
        1.0, 0.0, 0.0, // v1 on j1
        2.0, 2.0, 0.0, // v2 on j2 (+1 in X from j2)
        1.0, 6.0, 0.0, // v3 on j3 (+1 in Y from j3)
        1.5, 4.0, 0.0, // v4 blended 0.5 j2 + 0.5 j3
        0.0, 0.0, 1.0, // v5 on j0
        1.0, 0.0, 1.0, // v6 on j1
        1.0, 2.0, 1.0, // v7 on j2 (with ignored 1e-6 weight on j3)
    ];

    // Identity shape 0 shifts v0 by (+0.5, 0, 0); face expr 0 (shape 45) shifts v1 by (0, +0.25, 0).
    let mut shape_vectors = vec![0.0_f32; num_shapes * num_verts * 3];
    shape_vectors[0] = 0.5;
    let face0_base = NUM_IDENTITY_BLENDSHAPES * num_verts * 3;
    shape_vectors[face0_base + 3 + 1] = 0.25;

    // Corrective component 0 shifts v2 by (0, 0, +0.5); component 1 shifts v2 by (0, 0, -10.0).
    let mut corrective_blendshapes = vec![0.0_f32; num_comp * num_verts * 3];
    corrective_blendshapes[2 * 3 + 2] = 0.5;
    corrective_blendshapes[num_verts * 3 + 2 * 3 + 2] = -10.0;

    let faces: Vec<i32> = vec![0, 1, 5, 1, 6, 5];
    let texcoords: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let texcoord_faces: Vec<i32> = vec![0, 1, 2, 1, 3, 2];

    let skin_indices: Vec<i32> = vec![
        0, 0, // v0 -> j0
        1, 0, // v1 -> j1
        2, 0, // v2 -> j2
        3, 0, // v3 -> j3
        2, 3, // v4 -> 0.5 j2 + 0.5 j3
        0, 0, // v5 -> j0
        1, 0, // v6 -> j1
        2, 3, // v7 -> 1.0 j2 + 1e-6 j3 (must be filtered out!)
    ];
    let skin_weights: Vec<f32> = vec![
        1.0, 0.0, // v0
        1.0, 0.0, // v1
        1.0, 0.0, // v2
        1.0, 0.0, // v3
        0.5, 0.5, // v4
        1.0, 0.0, // v5
        1.0, 0.0, // v6
        1.0, 1e-6, // v7 (1e-6 <= 1e-5 ignored)
    ];

    let lod_arrays: Vec<(&str, Vec<u8>)> = vec![
        (
            "schema_version",
            encode_npy(DType::I64, &[1], &i64_bytes(&[schema_version])).unwrap(),
        ),
        ("lod", encode_npy(DType::I64, &[1], &i64_bytes(&[lod_in_file])).unwrap()),
        (
            "base_shape",
            encode_npy(DType::F32, &[num_verts, 3], &f32_bytes(&base_shape)).unwrap(),
        ),
        (
            "shape_vectors",
            encode_npy(DType::F32, &[num_shapes, num_verts, 3], &f32_bytes(&shape_vectors)).unwrap(),
        ),
        (
            "corrective_blendshapes",
            encode_npy(
                DType::F32,
                &[num_comp, num_verts, 3],
                &f32_bytes(&corrective_blendshapes),
            )
            .unwrap(),
        ),
        ("faces", encode_npy(DType::I32, &[2, 3], &i32_bytes(&faces)).unwrap()),
        (
            "texcoords",
            encode_npy(DType::F32, &[4, 2], &f32_bytes(&texcoords)).unwrap(),
        ),
        (
            "texcoord_faces",
            encode_npy(DType::I32, &[2, 3], &i32_bytes(&texcoord_faces)).unwrap(),
        ),
        (
            "skin_indices",
            encode_npy(DType::I32, &[num_verts, 2], &i32_bytes(&skin_indices)).unwrap(),
        ),
        (
            "skin_weights",
            encode_npy(DType::F32, &[num_verts, 2], &f32_bytes(&skin_weights)).unwrap(),
        ),
    ];

    let rig_refs: Vec<(&str, &[u8])> = rig_arrays.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let lod_refs: Vec<(&str, &[u8])> = lod_arrays.iter().map(|(k, v)| (*k, v.as_slice())).collect();

    (encode_npz(&rig_refs).unwrap(), encode_npz(&lod_refs).unwrap())
}

#[test]
fn npz_roundtrip_and_refusals() {
    let f32_npy = encode_npy(DType::F32, &[2, 2], &f32_bytes(&[1.5, -2.0, 0.25, 4.0])).unwrap();
    let f64_npy = encode_npy(DType::F64, &[2], &f64_bytes(&[1.25, -3.5])).unwrap();
    let i32_npy = encode_npy(DType::I32, &[3], &i32_bytes(&[-1, 0, 42])).unwrap();
    let i64_npy = encode_npy(DType::I64, &[1], &i64_bytes(&[7])).unwrap();
    let bool_npy = encode_npy(DType::Bool, &[3], &[0, 1, 0]).unwrap();
    let str_npy = encode_npy(DType::Unicode(6), &[2], &unicode_bytes(&["hip", "hand"], 6)).unwrap();

    let bytes = encode_npz(&[
        ("a_f32", &f32_npy),
        ("b_f64", &f64_npy),
        ("c_i32", &i32_npy),
        ("d_i64", &i64_npy),
        ("e_bool", &bool_npy),
        ("f_str", &str_npy),
    ])
    .unwrap();

    let archive = NpzArchive::from_bytes(bytes.clone()).unwrap();
    assert_eq!(
        archive.names(),
        vec!["a_f32", "b_f64", "c_i32", "d_i64", "e_bool", "f_str"]
    );
    assert_eq!(archive.array("a_f32").unwrap().shape(), &[2, 2]);
    assert_eq!(
        archive.array("a_f32").unwrap().to_f32_vec().unwrap(),
        vec![1.5, -2.0, 0.25, 4.0]
    );
    assert_eq!(archive.array("b_f64").unwrap().to_f64_vec().unwrap(), vec![1.25, -3.5]);
    assert_eq!(archive.array("c_i32").unwrap().to_i32_vec().unwrap(), vec![-1, 0, 42]);
    assert_eq!(archive.array("d_i64").unwrap().to_scalar_i64().unwrap(), 7);
    assert_eq!(
        archive.array("e_bool").unwrap().to_bool_vec().unwrap(),
        vec![false, true, false]
    );
    assert_eq!(
        archive.array("f_str").unwrap().to_string_vec().unwrap(),
        vec!["hip".to_string(), "hand".to_string()]
    );

    // A flipped mantissa bit still yields a valid float, but the archive is corrupt.
    let mut corrupt = bytes.clone();
    let payload = corrupt.windows(f32_npy.len()).position(|w| w == f32_npy).unwrap();
    corrupt[payload + f32_npy.len() - 4] ^= 1;
    assert!(matches!(NpzArchive::from_bytes(corrupt), Err(Error::Format(msg)) if msg.contains("CRC")));
    let mut renamed = bytes.clone();
    renamed[30] ^= 1;
    assert!(matches!(NpzArchive::from_bytes(renamed), Err(Error::Format(msg)) if msg.contains("local header")));

    // Refuse compressed ZIP entry (flip compression method byte in central directory).
    let mut compressed = bytes;
    let cd_sig = 0x0201_4b50u32.to_le_bytes();
    let cd_pos = compressed
        .windows(4)
        .position(|w| w == cd_sig)
        .expect("central directory signature");
    compressed[cd_pos + 10] = 8; // Deflate
    let err = NpzArchive::from_bytes(compressed).unwrap_err();
    assert!(matches!(err, Error::Format(msg) if msg.contains("compressed")));

    // Refuse Fortran-order .npy array.
    let fortran_header = b"{'descr': '<f4', 'fortran_order': True, 'shape': (1,), }        \n";
    let mut fortran_npy = Vec::new();
    fortran_npy.extend_from_slice(b"\x93NUMPY\x01\x00");
    fortran_npy.extend_from_slice(&(fortran_header.len() as u16).to_le_bytes());
    fortran_npy.extend_from_slice(fortran_header);
    fortran_npy.extend_from_slice(&1.0f32.to_le_bytes());
    let err = NpyArray::parse(&fortran_npy).unwrap_err();
    assert!(matches!(err, Error::Format(msg) if msg.contains("Fortran")));

    // Refuse truncated .npy payload.
    let err = NpyArray::parse(&f32_npy[..f32_npy.len() - 2]).unwrap_err();
    assert!(matches!(err, Error::Format(msg) if msg.contains("mismatch")));
}

#[test]
fn synthetic_mhr_neutral_non_neutral_correctives_and_normals() {
    let (rig_bytes, lod_bytes) = build_synthetic_rig(1, 3);
    let model = MhrModel::from_npz_bytes(rig_bytes, lod_bytes, 3).unwrap();
    assert_eq!(model.lod(), 3);
    assert_eq!(model.num_joints(), 4);
    assert_eq!(model.num_vertices(), 8);
    assert_eq!(model.num_faces(), 2);
    assert_eq!(model.num_model_parameters(), 28);
    assert!(model.has_pose_correctives());

    let zeros_id = vec![0.0_f32; NUM_IDENTITY_BLENDSHAPES];
    let zeros_mp = vec![0.0_f32; model.num_model_parameters()];

    // 1. Neutral pose reproduces base_shape and bind world joint positions exactly.
    let neutral = model
        .evaluate(&MhrParams {
            identity: &zeros_id,
            model_parameters: &zeros_mp,
            face_expression: None,
            apply_correctives: true,
        })
        .unwrap();
    for (v, (&got, &want)) in neutral.vertices.iter().zip(model.base_shape().iter()).enumerate() {
        assert_vec3_close(got, want, 1e-6, &format!("neutral v{v}"));
    }
    let bind_joints = neutral.joint_positions();
    assert_vec3_close(bind_joints[0], [0.0, 0.0, 0.0], 1e-6, "bind j0");
    assert_vec3_close(bind_joints[1], [1.0, 0.0, 0.0], 1e-6, "bind j1");
    assert_vec3_close(bind_joints[2], [1.0, 2.0, 0.0], 1e-6, "bind j2");
    assert_vec3_close(bind_joints[3], [1.0, 5.0, 0.0], 1e-6, "bind j3");

    // 2. Non-neutral FK + scale + LBS + blendshapes + pose correctives:
    // - identity[0] = 2.0 -> v0 rest shifts by (+1.0, 0, 0)
    // - face_expr[0] = 4.0 -> v1 rest shifts by (0, +1.0, 0)
    // - j0 root tx = +10.0
    // - j1 rz = +90 deg -> maps local (x, y, z) -> (-y, x, z)
    // - j2 ry = +90 deg, log2_scale = 1.0 (scale 2.0) -> maps local (x, y, z) -> (2z, 2y, -2x)
    //
    // Expected world joints:
    //   j0 = (10, 0, 0), rot=I, s=1
    //   j1 = (11, 0, 0), rot=Rz(90), s=1
    //   j2 = j1 + Rz(90)*(0, 2, 0) = (11, 0, 0) + (-2, 0, 0) = (9, 0, 0), rot=Rz(90)*Ry(90), s=2
    //   j3 = j2 + 2 * Rz(90)*Ry(90)*(0, 3, 0) = (9, 0, 0) + (-6, 0, 0) = (3, 0, 0), rot=Rz(90)*Ry(90), s=2
    //
    // Expected posed vertices without correctives:
    //   v0 (j0, rest=(1,0,0)): (11, 0, 0)
    //   v1 (j1, rest=(1,1,0), local=(0,1,0)): (11,0,0) + Rz(90)*(0,1,0) = (10, 0, 0)
    //   v2 (j2, rest=(2,2,0), local=(1,0,0)): (9,0,0) + 2*Rz(90)*Ry(90)*(1,0,0) = (9,0,0) + (0,0,-2) = (9, 0, -2)
    //   v3 (j3, rest=(1,6,0), local=(0,1,0)): (3,0,0) + 2*Rz(90)*Ry(90)*(0,1,0) = (3,0,0) + (-2,0,0) = (1, 0, 0)
    //   v7 (j2, rest=(1,2,1), local=(0,0,1)): (9,0,0) + 2*Rz(90)*Ry(90)*(0,0,1) = (9,0,0) + (0,2,0) = (9, 2, 0)
    //      (its 1e-6 weight on j3 is filtered out!)
    let mut id = vec![0.0_f32; NUM_IDENTITY_BLENDSHAPES];
    id[0] = 2.0;
    let mut expr = vec![0.0_f32; NUM_FACE_EXPRESSION_BLENDSHAPES];
    expr[0] = 4.0;
    let mut mp = vec![0.0_f32; model.num_model_parameters()];
    mp[0] = 10.0; // j0 tx
    mp[PARAMETERS_PER_JOINT + 5] = FRAC_PI_2; // j1 rz = +90 deg
    mp[2 * PARAMETERS_PER_JOINT + 4] = FRAC_PI_2; // j2 ry = +90 deg
    mp[2 * PARAMETERS_PER_JOINT + 6] = 1.0; // j2 log2_scale = 1 -> scale 2.0

    let posed_nocorr = model
        .evaluate(&MhrParams {
            identity: &id,
            model_parameters: &mp,
            face_expression: Some(&expr),
            apply_correctives: false,
        })
        .unwrap();

    let jpos = posed_nocorr.joint_positions();
    assert_vec3_close(jpos[0], [10.0, 0.0, 0.0], 1e-5, "posed j0");
    assert_vec3_close(jpos[1], [11.0, 0.0, 0.0], 1e-5, "posed j1");
    assert_vec3_close(jpos[2], [9.0, 0.0, 0.0], 1e-5, "posed j2");
    assert_vec3_close(jpos[3], [3.0, 0.0, 0.0], 1e-5, "posed j3");
    assert!((posed_nocorr.joint_states[2][7] - 2.0).abs() < 1e-5);
    assert!((posed_nocorr.joint_states[3][7] - 2.0).abs() < 1e-5);

    assert_vec3_close(posed_nocorr.vertices[0], [11.0, 0.0, 0.0], 1e-5, "v0");
    assert_vec3_close(posed_nocorr.vertices[1], [10.0, 0.0, 0.0], 1e-5, "v1");
    assert_vec3_close(posed_nocorr.vertices[2], [9.0, 0.0, -2.0], 1e-5, "v2");
    assert_vec3_close(posed_nocorr.vertices[3], [1.0, 0.0, 0.0], 1e-5, "v3");
    assert_vec3_close(posed_nocorr.vertices[7], [9.0, 2.0, 0.0], 1e-5, "v7");

    // 3. With pose correctives enabled:
    // j2 ry = +90 deg -> feat[2] = -sin(pi/2) = -1.0.
    // Component 0 activation = -1.0 * (-1.0) = +1.0 -> ReLU = 1.0 -> adds (0, 0, +0.5) to v2 unposed.
    // Component 1 activation = +1.0 * (-1.0) = -1.0 -> ReLU = 0.0 (gated out!).
    // Skinning transforms the extra local (0, 0, +0.5) by 2 * Rz(90)*Ry(90) -> (0, +1.0, 0)!
    // So v2 moves from (9, 0, -2) to (9, 1, -2), while all other vertices are unchanged.
    let posed_corr = model
        .evaluate(&MhrParams {
            identity: &id,
            model_parameters: &mp,
            face_expression: Some(&expr),
            apply_correctives: true,
        })
        .unwrap();
    assert_vec3_close(posed_corr.vertices[2], [9.0, 1.0, -2.0], 1e-5, "v2 corr");
    assert_vec3_close(posed_corr.vertices[3], posed_nocorr.vertices[3], 1e-6, "v3 unchanged");

    // 3b. evaluate_subset matches evaluate identically for requested vertices and all joints.
    let subset_indices = [7u32, 2, 0];
    let subset = model
        .evaluate_subset(
            &MhrParams {
                identity: &id,
                model_parameters: &mp,
                face_expression: Some(&expr),
                apply_correctives: true,
            },
            &subset_indices,
        )
        .unwrap();
    assert_eq!(subset.joint_states, posed_corr.joint_states);
    assert_eq!(subset.vertices.len(), subset_indices.len());
    for (k, &v) in subset_indices.iter().enumerate() {
        assert_eq!(subset.vertices[k], posed_corr.vertices[v as usize]);
    }
    assert!(
        model
            .evaluate_subset(
                &MhrParams {
                    identity: &id,
                    model_parameters: &mp,
                    face_expression: Some(&expr),
                    apply_correctives: true,
                },
                &[8],
            )
            .is_err()
    );

    // 4. Vertex normals on a planar quad in the XZ plane (y = 0) with faces (0,1,5) and (1,6,5):
    // e1 = (1,0,0), e2 = (0,0,1) -> e1 x e2 = (0, -1, 0). Isolated vertex 2 gets [0,0,0].
    let normals = neutral.compute_vertex_normals(model.faces());
    assert_eq!(normals.len(), 8);
    assert_vec3_close(normals[0], [0.0, -1.0, 0.0], 1e-6, "normal v0");
    assert_vec3_close(normals[1], [0.0, -1.0, 0.0], 1e-6, "normal v1");
    assert_vec3_close(normals[2], [0.0, 0.0, 0.0], 1e-6, "isolated v2");

    // Standalone normal helper matches method.
    assert_eq!(normals, compute_vertex_normals(&neutral.vertices, model.faces()));
}

#[test]
fn mhr_refuses_bad_schema_lod_and_inputs() {
    let (bad_schema_rig, bad_schema_lod) = build_synthetic_rig(2, 3);
    let err = MhrModel::from_npz_bytes(bad_schema_rig, bad_schema_lod, 3).unwrap_err();
    assert!(matches!(err, Error::Format(msg) if msg.contains("schema_version")));

    let (rig_bytes, lod_bytes) = build_synthetic_rig(1, 3);
    let err = MhrModel::from_npz_bytes(rig_bytes.clone(), lod_bytes.clone(), 4).unwrap_err();
    assert!(matches!(err, Error::Format(msg) if msg.contains("lod=3")));

    let err = MhrModel::from_npz_bytes(rig_bytes.clone(), lod_bytes.clone(), 7).unwrap_err();
    assert!(matches!(err, Error::Input(msg) if msg.contains("LOD")));

    let model = MhrModel::from_npz_bytes(rig_bytes, lod_bytes, 3).unwrap();
    let id = vec![0.0_f32; NUM_IDENTITY_BLENDSHAPES];
    let mp = vec![0.0_f32; model.num_model_parameters()];

    // Wrong identity length.
    let err = model
        .evaluate(&MhrParams {
            identity: &id[..10],
            model_parameters: &mp,
            face_expression: None,
            apply_correctives: true,
        })
        .unwrap_err();
    assert!(matches!(err, Error::Input(msg) if msg.contains("identity")));

    // Non-finite parameter refused.
    let mut bad_mp = mp.clone();
    bad_mp[3] = f32::NAN;
    let err = model
        .evaluate(&MhrParams {
            identity: &id,
            model_parameters: &bad_mp,
            face_expression: None,
            apply_correctives: true,
        })
        .unwrap_err();
    assert!(matches!(err, Error::Input(msg) if msg.contains("non-finite")));
}
