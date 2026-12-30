//! Pure-Rust MHR parameter decoding, 3D rotation / Tait-Bryan Euler conversions (matching
//! `naver/roma` and `sam_3d_body/models/modules/{geometry_utils,mhr_utils}.py`), sparse
//! keypoint regression, perspective projection, and wrist IK fusion.

use crate::{CameraIntrinsics, Error, Result};
use barz_body::{MhrModel, MhrParams};
use std::collections::BTreeMap;
use std::f32::consts::PI;

pub type Mat3 = [[f32; 3]; 3];
/// `(keypoints_3d_m, joint_coords_m, joint_global_rots)` returned by subset MHR evaluation.
pub type KeypointEval = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<Mat3>);

/// Total pose prediction vector length (`head_pose.npose = 519`).
pub const NPOSE: usize = 519;
pub const BODY_CONT_DIM: usize = 260;
pub const NUM_SHAPE_COMPS: usize = 45;
pub const NUM_SCALE_COMPS: usize = 28;
pub const NUM_HAND_COMPS: usize = 54;
pub const NUM_FACE_COMPS: usize = 72;
pub const NUM_KEYPOINTS: usize = 70;
pub const NUM_JOINTS: usize = 127;

pub const ALL_PARAM_3DOF_ROT_IDXS: [[usize; 3]; 23] = [
    [0, 2, 4],
    [6, 8, 10],
    [12, 13, 14],
    [15, 16, 17],
    [18, 19, 20],
    [21, 22, 23],
    [24, 25, 26],
    [27, 28, 29],
    [34, 35, 36],
    [37, 38, 39],
    [44, 45, 46],
    [53, 54, 55],
    [64, 65, 66],
    [85, 69, 73],
    [86, 70, 79],
    [87, 71, 82],
    [88, 72, 76],
    [91, 92, 93],
    [112, 96, 100],
    [113, 97, 106],
    [114, 98, 109],
    [115, 99, 103],
    [130, 131, 132],
];

pub const ALL_PARAM_1DOF_ROT_IDXS: [usize; 58] = [
    1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 61, 62, 63, 67, 68,
    74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120,
    121, 122, 123,
];

pub const ALL_PARAM_1DOF_TRANS_IDXS: [usize; 6] = [124, 125, 126, 127, 128, 129];

pub const HAND_DOFS_IN_ORDER: [usize; 16] = [3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1];

#[inline]
pub fn mat3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
pub fn mat3_transpose(a: Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
pub fn mat3_vec(a: Mat3, v: [f32; 3]) -> [f32; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / n, v[1] / n, v[2] / n]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Convert an `xyzw` unit quaternion to a `3 x 3` rotation matrix.
pub fn unitquat_to_rotmat(q: [f32; 4]) -> Mat3 {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-12);
    let [x, y, z, w] = [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

/// Shepperd's method converting a `3 x 3` rotation matrix to an `xyzw` unit quaternion.
pub fn rotmat_to_unitquat(m: Mat3) -> [f32; 4] {
    let t = m[0][0] + m[1][1] + m[2][2];
    if t > 0.0 {
        let s = (t + 1.0).max(1e-12).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        ]
    } else if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).max(1e-12).sqrt() * 2.0;
        [
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] >= m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).max(1e-12).sqrt() * 2.0;
        [
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).max(1e-12).sqrt() * 2.0;
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        ]
    }
}

fn quat_mul(p: [f32; 4], q: [f32; 4]) -> [f32; 4] {
    let [px, py, pz, pw] = p;
    let [qx, qy, qz, qw] = q;
    [
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
        pw * qw - px * qx - py * qy - pz * qz,
    ]
}

fn axis_quat(axis: u8, angle: f32) -> [f32; 4] {
    let half = 0.5 * angle;
    let (s, c) = half.sin_cos();
    match axis {
        b'x' => [s, 0.0, 0.0, c],
        b'y' => [0.0, s, 0.0, c],
        b'z' => [0.0, 0.0, s, c],
        _ => unreachable!("invalid Euler axis"),
    }
}

/// Tait-Bryan Euler angles -> `3 x 3` rotation matrix matching `roma.euler_to_rotmat`.
/// Uppercase conventions (`"ZYX"`, `"XZY"`) are intrinsic; lowercase (`"xyz"`) are extrinsic.
pub fn euler_to_rotmat(convention: &str, angles: [f32; 3]) -> Mat3 {
    let bytes = convention.as_bytes();
    assert_eq!(bytes.len(), 3);
    let extrinsic = bytes[0].is_ascii_lowercase();
    let seq: [(u8, f32); 3] = if extrinsic {
        [
            (bytes[2].to_ascii_lowercase(), angles[2]),
            (bytes[1].to_ascii_lowercase(), angles[1]),
            (bytes[0].to_ascii_lowercase(), angles[0]),
        ]
    } else {
        [
            (bytes[0].to_ascii_lowercase(), angles[0]),
            (bytes[1].to_ascii_lowercase(), angles[1]),
            (bytes[2].to_ascii_lowercase(), angles[2]),
        ]
    };
    let mut q = axis_quat(seq[0].0, seq[0].1);
    q = quat_mul(q, axis_quat(seq[1].0, seq[1].1));
    q = quat_mul(q, axis_quat(seq[2].0, seq[2].1));
    unitquat_to_rotmat(q)
}

/// `3 x 3` rotation matrix -> Tait-Bryan Euler angles matching `roma.rotmat_to_euler`.
pub fn rotmat_to_euler(convention: &str, r: Mat3) -> [f32; 3] {
    unitquat_to_euler(convention, rotmat_to_unitquat(r))
}

/// Exact Tait-Bryan quaternion -> Euler conversion matching `naver/roma` (`3-Clause BSD`).
pub fn unitquat_to_euler(convention: &str, quat: [f32; 4]) -> [f32; 3] {
    let bytes = convention.as_bytes();
    assert_eq!(bytes.len(), 3);
    let extrinsic = bytes[0].is_ascii_lowercase();
    let conv_lower = if extrinsic {
        [
            bytes[0].to_ascii_lowercase(),
            bytes[1].to_ascii_lowercase(),
            bytes[2].to_ascii_lowercase(),
        ]
    } else {
        [
            bytes[2].to_ascii_lowercase(),
            bytes[1].to_ascii_lowercase(),
            bytes[0].to_ascii_lowercase(),
        ]
    };
    let axis_idx = |c: u8| -> usize {
        match c {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => unreachable!("invalid Euler axis"),
        }
    };
    let (i, j, k) = (
        axis_idx(conv_lower[0]),
        axis_idx(conv_lower[1]),
        axis_idx(conv_lower[2]),
    );
    let sign = ((i as isize - j as isize) * (j as isize - k as isize) * (k as isize - i as isize) / 2) as f32;

    let n = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3])
        .sqrt()
        .max(1e-12);
    let q = [quat[0] / n, quat[1] / n, quat[2] / n, quat[3] / n];

    let a = q[3] - q[j];
    let b = q[i] + q[k] * sign;
    let c = q[j] + q[3];
    let d = q[k] * sign - q[i];

    let (first, third) = if extrinsic { (0, 2) } else { (2, 0) };
    let mut ang = [0.0f32; 3];
    ang[1] = 2.0 * c.hypot(d).atan2(a.hypot(b));
    let eps = 1e-7f32;
    let case1 = ang[1].abs() <= eps;
    let case2 = (ang[1] - PI).abs() <= eps;
    let half_sum = b.atan2(a);
    let half_diff = d.atan2(c);
    ang[first] = half_sum - half_diff;
    ang[third] = half_sum + half_diff;
    if case1 || case2 {
        ang[2] = 0.0;
    }
    if case1 {
        ang[0] = 2.0 * half_sum;
    }
    if case2 {
        ang[0] = 2.0 * (if extrinsic { -1.0 } else { 1.0 }) * half_diff;
    }
    ang[third] *= sign;
    ang[1] -= PI * 0.5;
    for v in &mut ang {
        if *v < -PI {
            *v += 2.0 * PI;
        } else if *v > PI {
            *v -= 2.0 * PI;
        }
    }
    ang
}

/// 6D rotation representation (two 3D columns `[a1, a2]`) -> `3 x 3` rotation matrix.
pub fn rot6d_to_rotmat(x: [f32; 6]) -> Mat3 {
    let a1 = [x[0], x[1], x[2]];
    let a2 = [x[3], x[4], x[5]];
    let b1 = normalize3(a1);
    let proj = dot3(b1, a2);
    let b2 = normalize3([a2[0] - proj * b1[0], a2[1] - proj * b1[1], a2[2] - proj * b1[2]]);
    let b3 = cross3(b1, b2);
    [[b1[0], b2[0], b3[0]], [b1[1], b2[1], b3[1]], [b1[2], b2[2], b3[2]]]
}

/// Convert a 6D rotation vector to XYZ Euler angles matching `mhr_utils.py::batchXYZfrom6D`.
pub fn xyz_from_6d(pose6: [f32; 6]) -> [f32; 3] {
    let x = normalize3([pose6[0], pose6[1], pose6[2]]);
    let y_raw = [pose6[3], pose6[4], pose6[5]];
    let z = normalize3(cross3(x, y_raw));
    let y = cross3(z, x);
    let m = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
    let sy = (m[0][0] * m[0][0] + m[1][0] * m[1][0]).sqrt();
    if sy < 1e-6 {
        [m[1][2].neg().atan2(m[1][1]), (-m[2][0]).atan2(sy), 0.0]
    } else {
        [m[2][1].atan2(m[2][2]), (-m[2][0]).atan2(sy), m[1][0].atan2(m[0][0])]
    }
}

trait FloatNeg {
    fn neg(self) -> Self;
}
impl FloatNeg for f32 {
    #[inline]
    fn neg(self) -> Self {
        -self
    }
}

/// Decode 260 continuous body pose parameters into 133 MHR body Euler/translation parameters,
/// matching `mhr_utils.py::compact_cont_to_model_params_body`.
pub fn compact_cont_to_model_params_body(cont: &[f32]) -> Result<[f32; 133]> {
    if cont.len() != BODY_CONT_DIM {
        return Err(Error::Input(format!(
            "expected {BODY_CONT_DIM} body continuous params, got {}",
            cont.len()
        )));
    }
    let mut out = [0.0f32; 133];
    // 23 3-DoF joints * 6 = 138 values
    for (j, &[i0, i1, i2]) in ALL_PARAM_3DOF_ROT_IDXS.iter().enumerate() {
        let base = j * 6;
        let e = xyz_from_6d([
            cont[base],
            cont[base + 1],
            cont[base + 2],
            cont[base + 3],
            cont[base + 4],
            cont[base + 5],
        ]);
        out[i0] = e[0];
        out[i1] = e[1];
        out[i2] = e[2];
    }
    // 58 1-DoF joints * 2 = 116 values (sin, cos)
    let off_1dof = ALL_PARAM_3DOF_ROT_IDXS.len() * 6;
    for (j, &idx) in ALL_PARAM_1DOF_ROT_IDXS.iter().enumerate() {
        let base = off_1dof + j * 2;
        out[idx] = cont[base].atan2(cont[base + 1]);
    }
    // 6 translation params
    let off_trans = off_1dof + ALL_PARAM_1DOF_ROT_IDXS.len() * 2;
    for (j, &idx) in ALL_PARAM_1DOF_TRANS_IDXS.iter().enumerate() {
        out[idx] = cont[off_trans + j];
    }
    Ok(out)
}

/// Decode 54 continuous hand parameters into 27 MHR hand joint angles, matching
/// `mhr_utils.py::compact_cont_to_model_params_hand`.
pub fn compact_cont_to_model_params_hand(cont: &[f32]) -> Result<[f32; 27]> {
    if cont.len() != NUM_HAND_COMPS {
        return Err(Error::Input(format!(
            "expected {NUM_HAND_COMPS} hand continuous params, got {}",
            cont.len()
        )));
    }
    let mut out = [0.0f32; 27];
    let mut c_off = 0usize;
    let mut o_off = 0usize;
    for &dof in &HAND_DOFS_IN_ORDER {
        if dof == 3 {
            let e = xyz_from_6d([
                cont[c_off],
                cont[c_off + 1],
                cont[c_off + 2],
                cont[c_off + 3],
                cont[c_off + 4],
                cont[c_off + 5],
            ]);
            out[o_off] = e[0];
            out[o_off + 1] = e[1];
            out[o_off + 2] = e[2];
        } else {
            for k in 0..dof {
                out[o_off + k] = cont[c_off + 2 * k].atan2(cont[c_off + 2 * k + 1]);
            }
        }
        c_off += 2 * dof;
        o_off += dof;
    }
    Ok(out)
}

/// Angle difference in radians between two `SO(3)` matrices.
pub fn rotation_angle_difference(a: Mat3, b: Mat3) -> f32 {
    let rel = mat3_mul(a, mat3_transpose(b));
    let trace = rel[0][0] + rel[1][1] + rel[2][2];
    ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos()
}

/// Choose the equivalent XZY wrist Euler triple with smaller joint-limit violation, matching
/// `mhr_utils.py::fix_wrist_euler`.
pub fn fix_wrist_euler(wrist_xzy: [f32; 3]) -> [f32; 3] {
    let [x, z, y] = wrist_xzy;
    let x_alt = (x + PI).sin().atan2((x + PI).cos());
    let z_alt = (-(z + PI)).sin().atan2((-(z + PI)).cos());
    let y_alt = (y + PI).sin().atan2((y + PI).cos());

    let viol = |val: f32, lo: f32, hi: f32| -> f32 {
        let below = (lo - val).max(0.0);
        let above = (val - hi).max(0.0);
        below * below + above * above
    };
    let v_orig = viol(x, -2.2, 1.0) + viol(z, -2.2, 1.5) + viol(y, -1.2, 1.5);
    let v_alt = viol(x_alt, -2.2, 1.0) + viol(z_alt, -2.2, 1.5) + viol(y_alt, -1.2, 1.5);
    if v_alt < v_orig {
        [x_alt, z_alt, y_alt]
    } else {
        wrist_xzy
    }
}

/// Project 3D points (in meters, camera-aligned frame) onto original image pixels, matching
/// `PerspectiveHead::perspective_projection`.
/// Returns `(points_2d, depths, pred_cam_t)`.
#[allow(clippy::too_many_arguments)]
pub fn perspective_projection_points(
    points_3d: &[[f32; 3]],
    pred_cam: [f32; 3],
    default_scale_factor: f32,
    bbox_center: [f32; 2],
    bbox_size: f32,
    orig_size: [f32; 2],
    cam_int: CameraIntrinsics,
    use_intrin_center: bool,
) -> (Vec<[f32; 2]>, Vec<f32>, [f32; 3]) {
    let s = -pred_cam[0];
    let tx = pred_cam[1];
    let ty = -pred_cam[2];
    let bs = bbox_size * s * default_scale_factor + 1e-8;
    let f = cam_int.fx;
    let tz = 2.0 * f / bs;
    let (ox, oy) = if use_intrin_center {
        (cam_int.cx, cam_int.cy)
    } else {
        (orig_size[0] * 0.5, orig_size[1] * 0.5)
    };
    let cx = 2.0 * (bbox_center[0] - ox) / bs;
    let cy = 2.0 * (bbox_center[1] - oy) / bs;
    let cam_t = [tx + cx, ty + cy, tz];

    let mut pts2d = Vec::with_capacity(points_3d.len());
    let mut depths = Vec::with_capacity(points_3d.len());
    for p in points_3d {
        let x = p[0] + cam_t[0];
        let y = p[1] + cam_t[1];
        let z = p[2] + cam_t[2];
        let u = (cam_int.fx * x + cam_int.cx * z) / z;
        let v = (cam_int.fy * y + cam_int.cy * z) / z;
        pts2d.push([u, v]);
        depths.push(z);
    }
    (pts2d, depths, cam_t)
}

/// Transform original-image 2D points into crop-normalized `[-0.5, 0.5]` coordinates, matching
/// `SAM3DBody::_full_to_crop`.
pub fn full_to_crop(points_2d: &[[f32; 2]], affine: [[f32; 3]; 2], out_size: [usize; 2]) -> Vec<[f32; 2]> {
    let inv_w = 1.0 / out_size[0] as f32;
    let inv_h = 1.0 / out_size[1] as f32;
    points_2d
        .iter()
        .map(|&[x, y]| {
            let cx = affine[0][0] * x + affine[0][1] * y + affine[0][2];
            let cy = affine[1][0] * x + affine[1][1] * y + affine[1][2];
            [cx * inv_w - 0.5, cy * inv_h - 0.5]
        })
        .collect()
}

/// Sparse 70-keypoint linear regressor extracted from `head_pose.keypoint_mapping [70, V + 127]`.
/// Only the referenced subset of LOD 1 vertices (~468 of 18,439) needs skinning at intermediate
/// decoder layers.
#[derive(Debug, Clone)]
pub struct KeypointRegressor {
    pub num_keypoints: usize,
    pub unique_vert_indices: Vec<u32>,
    /// `(kp_idx, slot_in_unique_vert_indices, weight)`
    vert_entries: Vec<(usize, usize, f32)>,
    /// `(kp_idx, joint_idx, weight)`
    joint_entries: Vec<(usize, usize, f32)>,
}

impl KeypointRegressor {
    /// Build a sparse regressor from dense row-major `[num_kp, num_verts + num_joints]` weights.
    pub fn from_dense(mapping: &[f32], num_kp: usize, num_verts: usize, num_joints: usize) -> Result<Self> {
        let cols = num_verts + num_joints;
        if mapping.len() != num_kp * cols {
            return Err(Error::Config(format!(
                "keypoint_mapping length {} does not match {num_kp} x ({num_verts} + {num_joints})",
                mapping.len()
            )));
        }
        let mut vert_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut unique_vert_indices = Vec::new();
        let mut vert_entries = Vec::new();
        let mut joint_entries = Vec::new();

        for kp in 0..num_kp {
            let row = &mapping[kp * cols..(kp + 1) * cols];
            for (v_idx, &w) in row[..num_verts].iter().enumerate() {
                if w != 0.0 {
                    let slot = *vert_map.entry(v_idx).or_insert_with(|| {
                        let next = unique_vert_indices.len();
                        unique_vert_indices.push(v_idx as u32);
                        next
                    });
                    vert_entries.push((kp, slot, w));
                }
            }
            for (j_idx, &w) in row[num_verts..].iter().enumerate() {
                if w != 0.0 {
                    joint_entries.push((kp, j_idx, w));
                }
            }
        }

        Ok(Self {
            num_keypoints: num_kp,
            unique_vert_indices,
            vert_entries,
            joint_entries,
        })
    }

    /// Regress 3D keypoints in meters (before camera `[y, z]` flip) from subset vertices and
    /// skeleton joint positions in centimeters.
    pub fn regress(
        &self,
        subset_verts_cm: &[[f32; 3]],
        joint_coords_cm: &[[f32; 3]],
        hand_only: bool,
    ) -> Vec<[f32; 3]> {
        let mut out = vec![[0.0f32; 3]; self.num_keypoints];
        let inv_100 = 0.01f32;
        for &(kp, slot, w) in &self.vert_entries {
            let v = subset_verts_cm[slot];
            let ws = w * inv_100;
            out[kp][0] += ws * v[0];
            out[kp][1] += ws * v[1];
            out[kp][2] += ws * v[2];
        }
        for &(kp, j, w) in &self.joint_entries {
            let jc = joint_coords_cm[j];
            let ws = w * inv_100;
            out[kp][0] += ws * jc[0];
            out[kp][1] += ws * jc[1];
            out[kp][2] += ws * jc[2];
        }
        if hand_only {
            for (idx, kp) in out.iter_mut().enumerate() {
                if !(21..42).contains(&idx) {
                    *kp = [0.0, 0.0, 0.0];
                }
            }
        }
        out
    }
}

/// Decoded raw 519-dim pose head output before MHR evaluation.
#[derive(Debug, Clone)]
pub struct DecodedPose {
    pub global_rot_6d: [f32; 6],
    pub body_cont: [f32; BODY_CONT_DIM],
    pub global_rot_euler: [f32; 3],
    pub body_pose: [f32; 133],
    pub shape: [f32; NUM_SHAPE_COMPS],
    pub scale: [f32; NUM_SCALE_COMPS],
    pub hand: [f32; NUM_HAND_COMPS * 2],
    pub face: [f32; NUM_FACE_COMPS],
}

impl DecodedPose {
    /// Concatenate `[global_rot_6d, body_cont, shape, scale, hand, face, pred_cam]` (`522` values)
    /// for keypoint-prompted body decoder refinement.
    pub fn prev_estimate_with_cam(&self, pred_cam: [f32; 3]) -> Vec<f32> {
        let mut out = Vec::with_capacity(NPOSE + 3);
        out.extend_from_slice(&self.global_rot_6d);
        out.extend_from_slice(&self.body_cont);
        out.extend_from_slice(&self.shape);
        out.extend_from_slice(&self.scale);
        out.extend_from_slice(&self.hand);
        out.extend_from_slice(&self.face);
        out.extend_from_slice(&pred_cam);
        out
    }
}

/// Split and decode a raw 519-element MHR pose head prediction (`proj(pose_token) + init_pose`).
pub fn decode_raw_pose(pred: &[f32]) -> Result<DecodedPose> {
    if pred.len() != NPOSE {
        return Err(Error::Input(format!(
            "expected {NPOSE} pose parameters, got {}",
            pred.len()
        )));
    }
    let mut global_rot_6d = [0.0f32; 6];
    global_rot_6d.copy_from_slice(&pred[0..6]);
    let global_rot_euler = rotmat_to_euler("ZYX", rot6d_to_rotmat(global_rot_6d));

    let mut body_cont = [0.0f32; BODY_CONT_DIM];
    body_cont.copy_from_slice(&pred[6..6 + BODY_CONT_DIM]);
    let mut body_pose = compact_cont_to_model_params_body(&body_cont)?;
    // Zero-out hand slots (62..=115) and jaw (130..133), matching MHRHead::forward.
    for slot in &mut body_pose[62..=115] {
        *slot = 0.0;
    }
    for slot in &mut body_pose[130..133] {
        *slot = 0.0;
    }

    let mut off = 6 + BODY_CONT_DIM;
    let mut shape = [0.0f32; NUM_SHAPE_COMPS];
    shape.copy_from_slice(&pred[off..off + NUM_SHAPE_COMPS]);
    off += NUM_SHAPE_COMPS;

    let mut scale = [0.0f32; NUM_SCALE_COMPS];
    scale.copy_from_slice(&pred[off..off + NUM_SCALE_COMPS]);
    off += NUM_SCALE_COMPS;

    let mut hand = [0.0f32; NUM_HAND_COMPS * 2];
    hand.copy_from_slice(&pred[off..off + NUM_HAND_COMPS * 2]);

    // Face parameters are explicitly multiplied by 0 in SAM 3D Body's MHRHead::forward.
    let face = [0.0f32; NUM_FACE_COMPS];

    Ok(DecodedPose {
        global_rot_6d,
        body_cont,
        global_rot_euler,
        body_pose,
        shape,
        scale,
        hand,
        face,
    })
}

/// Static checkpoint buffers shared by `head_pose` and `head_pose_hand` for assembling 204-element
/// MHR parameter vectors and regressing 70 keypoints from Apache-2.0 MHR evaluations.
#[derive(Debug, Clone)]
pub struct MhrHeadBuffers {
    pub scale_mean: [f32; 68],
    pub scale_comps: Vec<f32>, // [28, 68]
    pub hand_pose_mean: [f32; 54],
    pub hand_pose_comps: Vec<f32>, // [54, 54]
    pub hand_joint_idxs_left: [usize; 27],
    pub hand_joint_idxs_right: [usize; 27],
    pub joint_rotation: Vec<Mat3>, // [127]
    pub right_wrist_coords: [f32; 3],
    pub root_coords: [f32; 3],
    pub local_to_world_wrist: Mat3,
    pub nonhand_param_idxs: Vec<usize>, // [145]
    pub keypoint_regressor: KeypointRegressor,
}

impl MhrHeadBuffers {
    /// Assemble the 204-element MHR `model_params` vector matching `MHRHead::mhr_forward`.
    pub fn build_model_params(
        &self,
        global_rot: [f32; 3],
        body_pose: &[f32; 133],
        hand: &[f32; 108],
        scale: &[f32; 28],
        enable_hand_model: bool,
    ) -> Result<[f32; 204]> {
        let (final_trans, final_rot) = if enable_hand_model {
            let rot_mat = mat3_mul(euler_to_rotmat("xyz", global_rot), self.local_to_world_wrist);
            let rot = rotmat_to_euler("xyz", rot_mat);
            let delta = [
                self.right_wrist_coords[0] - self.root_coords[0],
                self.right_wrist_coords[1] - self.root_coords[1],
                self.right_wrist_coords[2] - self.root_coords[2],
            ];
            let rotated = mat3_vec(euler_to_rotmat("xyz", rot), delta);
            let trans = [
                -(rotated[0] + self.root_coords[0]),
                -(rotated[1] + self.root_coords[1]),
                -(rotated[2] + self.root_coords[2]),
            ];
            (trans, rot)
        } else {
            ([0.0, 0.0, 0.0], global_rot)
        };

        let mut model_params = [0.0f32; 204];
        // Global translation (scaled by 10) + global rotation + 130 body pose params = 136.
        model_params[0] = final_trans[0] * 10.0;
        model_params[1] = final_trans[1] * 10.0;
        model_params[2] = final_trans[2] * 10.0;
        model_params[3] = final_rot[0];
        model_params[4] = final_rot[1];
        model_params[5] = final_rot[2];
        model_params[6..136].copy_from_slice(&body_pose[..130]);

        // Replace left & right hand joint slots via hand_pose_mean + hand @ hand_pose_comps.
        let mut left_cont = self.hand_pose_mean;
        let mut right_cont = self.hand_pose_mean;
        for a in 0..54 {
            let la = hand[a];
            let ra = hand[54 + a];
            let row = &self.hand_pose_comps[a * 54..(a + 1) * 54];
            for b in 0..54 {
                left_cont[b] += la * row[b];
                right_cont[b] += ra * row[b];
            }
        }
        let left_params = compact_cont_to_model_params_hand(&left_cont)?;
        let right_params = compact_cont_to_model_params_hand(&right_cont)?;
        for k in 0..27 {
            model_params[self.hand_joint_idxs_left[k]] = left_params[k];
            model_params[self.hand_joint_idxs_right[k]] = right_params[k];
        }

        // Scale parameters: scale_mean + scale @ scale_comps -> [68] at indices 136..204.
        let mut scales = self.scale_mean;
        for a in 0..28 {
            let sa = scale[a];
            let row = &self.scale_comps[a * 68..(a + 1) * 68];
            for b in 0..68 {
                scales[b] += sa * row[b];
            }
        }
        model_params[136..204].copy_from_slice(&scales);

        if enable_hand_model {
            for &idx in &self.nonhand_param_idxs {
                model_params[idx] = 0.0;
            }
        }
        Ok(model_params)
    }

    /// Fast subset MHR evaluation for intermediate decoder iterations and hand-model passes:
    /// skins only the ~468 vertices referenced by `keypoint_mapping[:70]` on LOD 1.
    /// Returns `(keypoints_3d_m, joint_coords_m, joint_global_rots)` where keypoints & joint
    /// coords have `[y, z]` flipped into SAM 3D Body's camera-aligned frame.
    pub fn evaluate_keypoints(
        &self,
        mhr_lod1: &MhrModel,
        model_params: &[f32; 204],
        shape: &[f32; 45],
        enable_hand_model: bool,
    ) -> Result<KeypointEval> {
        let params = MhrParams {
            identity: shape,
            model_parameters: model_params,
            face_expression: None,
            apply_correctives: true,
        };
        let posed = mhr_lod1.evaluate_subset(&params, &self.keypoint_regressor.unique_vert_indices)?;
        let joint_coords_cm: Vec<[f32; 3]> = posed.joint_positions();
        let joint_rots: Vec<Mat3> = posed
            .joint_states
            .iter()
            .map(|j| unitquat_to_rotmat([j[3], j[4], j[5], j[6]]))
            .collect();
        let mut kp3d = self
            .keypoint_regressor
            .regress(&posed.vertices, &joint_coords_cm, enable_hand_model);
        for p in &mut kp3d {
            p[1] = -p[1];
            p[2] = -p[2];
        }
        let joint_coords_m: Vec<[f32; 3]> = joint_coords_cm
            .iter()
            .map(|j| [j[0] * 0.01, -j[1] * 0.01, -j[2] * 0.01])
            .collect();
        Ok((kp3d, joint_coords_m, joint_rots))
    }

    /// Evaluate the full posed mesh on the caller's chosen output MHR LOD (e.g. LOD 1 or LOD 3),
    /// returning vertices in meters with `[y, z]` flipped into SAM 3D Body's camera-aligned frame.
    pub fn evaluate_full_mesh(
        &self,
        mhr_out: &MhrModel,
        model_params: &[f32; 204],
        shape: &[f32; 45],
    ) -> Result<Vec<[f32; 3]>> {
        let params = MhrParams {
            identity: shape,
            model_parameters: model_params,
            face_expression: None,
            apply_correctives: true,
        };
        let posed = mhr_out.evaluate(&params)?;
        let verts = posed
            .vertices
            .into_iter()
            .map(|v| [v[0] * 0.01, -v[1] * 0.01, -v[2] * 0.01])
            .collect();
        Ok(verts)
    }
}
