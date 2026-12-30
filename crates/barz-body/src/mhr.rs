//! Momentum Human Rig (MHR) parametric human body evaluator.
//!
//! Independently implemented in pure Rust from the Apache-2.0
//! `facebookresearch/MHR` (`v1.2.2`) rig specification (`rig.npz` + `lod<N>.npz`):
//! - Rest-pose blendshape linear combination (`45` identity + `72` facial expression)
//! - Model-parameter to per-joint-parameter transform (`204` rigid/pose/scale
//!   parameters mapped to `7` parameters per joint: `tx, ty, tz, rx, ry, rz, log2_scale`)
//! - Double-precision forward kinematics over the precomputed parallel prefix
//!   schedule (`fk_indices`, `fk_sizes`)
//! - Optional non-linear pose-dependent corrective blendshapes (`batch6DFromXYZ`
//!   over non-root joints `2..`, sparse linear activation, ReLU, corrective basis)
//! - Linear blend skinning (`skin_weights > 1e-5`)

use std::ops::RangeInclusive;
use std::path::Path;

use crate::npz::NpzArchive;
use crate::{Error, Result};

/// Supported `rig.npz` / `lod<N>.npz` schema version (`mhr/_rig_schema.py`).
pub const RIG_SCHEMA_VERSION: i64 = 1;
/// Number of local transform parameters per joint (`tx, ty, tz, rx, ry, rz, log2_scale`).
pub const PARAMETERS_PER_JOINT: usize = 7;
/// Number of body identity blendshape coefficients in MHR v1.x.
pub const NUM_IDENTITY_BLENDSHAPES: usize = 45;
/// Number of facial expression blendshape coefficients in MHR v1.x.
pub const NUM_FACE_EXPRESSION_BLENDSHAPES: usize = 72;
/// Valid official MHR mesh LOD range (`0` highest detail through `6` coarsest).
pub const SUPPORTED_LODS: RangeInclusive<u8> = 0..=6;
/// Minimum skinning weight retained by linear blend skinning (`_LinearBlendSkinning`).
pub const SKIN_WEIGHT_THRESHOLD: f32 = 1e-5;

/// Exact `ln(2)` multiplier used by `_Skeleton.forward` (`0.6931471824645996` in f32).
const LN_2_SCALE: f32 = std::f32::consts::LN_2;
/// Minimum quaternion norm clamp matching `torch.nn.functional.normalize(..., eps=1e-12)`.
const NORM_EPS_F32: f32 = 1e-12;
const NORM_EPS_F64: f64 = 1e-12;

/// Input parameter slices for a single MHR evaluation.
#[derive(Debug, Clone, Copy)]
pub struct MhrParams<'a> {
    /// Body identity shape coefficients (length `45` for official MHR assets).
    pub identity: &'a [f32],
    /// Rigid, pose, and skeleton scaling parameters (length `204` for official MHR assets).
    pub model_parameters: &'a [f32],
    /// Optional facial expression coefficients (length `72` for official MHR assets; `None` = zeros).
    pub face_expression: Option<&'a [f32]>,
    /// Whether to apply pose-dependent corrective blendshapes when loaded.
    pub apply_correctives: bool,
}

/// Output of evaluating an [`MhrModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct PosedMesh {
    /// Posed 3D vertex positions `[num_vertices][3]` (in MHR rig units, centimetres).
    pub vertices: Vec<[f32; 3]>,
    /// World-space 3D joint states `[num_joints][8]`: `[tx, ty, tz, qx, qy, qz, qw, scale]`.
    pub joint_states: Vec<[f32; 8]>,
}

impl PosedMesh {
    /// Extracts the 3D world-space translation `[tx, ty, tz]` of every joint.
    pub fn joint_positions(&self) -> Vec<[f32; 3]> {
        self.joint_states.iter().map(|s| [s[0], s[1], s[2]]).collect()
    }

    /// Computes smooth area-weighted unit vertex normals for the given triangle faces.
    pub fn compute_vertex_normals(&self, faces: &[[u32; 3]]) -> Vec<[f32; 3]> {
        compute_vertex_normals(&self.vertices, faces)
    }
}

/// Computes smooth area-weighted unit vertex normals from posed vertices and triangle faces.
///
/// Degenerate triangles contribute zero; vertices with zero accumulated normal
/// length receive `[0.0, 0.0, 0.0]`.
pub fn compute_vertex_normals(vertices: &[[f32; 3]], faces: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut accum = vec![[0.0_f32; 3]; vertices.len()];
    for &[i0, i1, i2] in faces {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = cross_f32(e1, e2);
        for idx in [i0 as usize, i1 as usize, i2 as usize] {
            accum[idx][0] += n[0];
            accum[idx][1] += n[1];
            accum[idx][2] += n[2];
        }
    }
    for n in &mut accum {
        let len_sq = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if len_sq > 0.0 {
            let inv = len_sq.sqrt().recip();
            n[0] *= inv;
            n[1] *= inv;
            n[2] *= inv;
        }
    }
    accum
}

#[derive(Debug, Clone)]
struct PoseCorrectives {
    num_components: usize,
    pose_feature_dim: usize,
    /// Sparse COO entries `(out_row, in_col, weight)`.
    sparse_entries: Vec<(u32, u32, f32)>,
    /// Contiguous `[num_components * num_vertices * 3]` corrective offsets.
    blendshapes: Vec<f32>,
}

/// Loaded Momentum Human Rig for a single mesh LOD.
#[derive(Debug, Clone)]
pub struct MhrModel {
    lod: u8,
    num_joints: usize,
    num_vertices: usize,
    num_model_parameters: usize,
    num_identity: usize,
    num_face_expression: usize,

    joint_names: Vec<String>,
    joint_parents: Vec<i32>,
    joint_offsets: Vec<[f32; 3]>,
    joint_prerotations: Vec<[f32; 4]>,
    inverse_bind_pose: Vec<[f32; 8]>,
    /// Forward-kinematics parallel prefix levels: each level is a slice of `(child, parent)` pairs.
    fk_levels: Vec<Vec<(usize, usize)>>,

    parameter_names: Vec<String>,
    /// Row-major `[num_joints * 7, num_model_parameters]` slice of `parameter_transform`.
    parameter_transform: Vec<f32>,

    base_shape: Vec<[f32; 3]>,
    /// Contiguous `[num_shapes * num_vertices * 3]` identity + expression blendshapes.
    shape_vectors: Vec<f32>,
    faces: Vec<[u32; 3]>,
    texcoords: Vec<[f32; 2]>,
    texcoord_faces: Vec<[u32; 3]>,

    /// Per-vertex skinning influences with `weight > SKIN_WEIGHT_THRESHOLD`, stored in CSR form.
    skin_offsets: Vec<usize>,
    skin_joints: Vec<u32>,
    skin_weights: Vec<f32>,

    correctives: Option<PoseCorrectives>,
}

impl MhrModel {
    /// Loads `rig.npz` and `lod<lod>.npz` from `assets_dir`.
    pub fn load(assets_dir: impl AsRef<Path>, lod: u8) -> Result<Self> {
        if !SUPPORTED_LODS.contains(&lod) {
            return Err(Error::Input(format!("unsupported MHR LOD {lod}; expected 0..=6")));
        }
        let dir = assets_dir.as_ref();
        let rig_path = dir.join("rig.npz");
        let lod_path = dir.join(format!("lod{lod}.npz"));
        let rig = NpzArchive::open(&rig_path).map_err(|err| Error::Format(format!("{}: {err}", rig_path.display())))?;
        let lod_archive =
            NpzArchive::open(&lod_path).map_err(|err| Error::Format(format!("{}: {err}", lod_path.display())))?;
        Self::from_archives(&rig, &lod_archive, lod)
    }

    /// Loads an MHR model from in-memory `rig.npz` and `lod<N>.npz` archive bytes.
    pub fn from_npz_bytes(rig_bytes: Vec<u8>, lod_bytes: Vec<u8>, expected_lod: u8) -> Result<Self> {
        if !SUPPORTED_LODS.contains(&expected_lod) {
            return Err(Error::Input(format!(
                "unsupported MHR LOD {expected_lod}; expected 0..=6"
            )));
        }
        let rig = NpzArchive::from_bytes(rig_bytes)?;
        let lod_archive = NpzArchive::from_bytes(lod_bytes)?;
        Self::from_archives(&rig, &lod_archive, expected_lod)
    }

    fn from_archives(rig: &NpzArchive, lod_archive: &NpzArchive, expected_lod: u8) -> Result<Self> {
        // 1. Validate required arrays & schema versions.
        let rig_schema = rig.array("schema_version")?.to_scalar_i64()?;
        if rig_schema != RIG_SCHEMA_VERSION {
            return Err(Error::Format(format!(
                "unsupported rig.npz schema_version {rig_schema}; expected {RIG_SCHEMA_VERSION}"
            )));
        }
        let lod_schema = lod_archive.array("schema_version")?.to_scalar_i64()?;
        if lod_schema != RIG_SCHEMA_VERSION {
            return Err(Error::Format(format!(
                "unsupported lod{expected_lod}.npz schema_version {lod_schema}; expected {RIG_SCHEMA_VERSION}"
            )));
        }
        let file_lod = lod_archive.array("lod")?.to_scalar_i64()?;
        if file_lod != i64::from(expected_lod) {
            return Err(Error::Format(format!(
                "lod file declares lod={file_lod}, expected {expected_lod}"
            )));
        }

        // Check presence of remaining schema-required rig metadata arrays.
        for required in [
            "pose_parameters",
            "rigid_parameters",
            "scaling_parameters",
            "active_joints",
            "limit_min",
            "limit_max",
            "limit_weight",
            "limit_parameter_index",
        ] {
            if !rig.contains(required) {
                return Err(Error::Format(format!("rig.npz is missing required array '{required}'")));
            }
        }

        // 2. Parse skeleton arrays.
        let offsets_arr = rig.array("joint_offsets")?;
        if offsets_arr.shape().len() != 2 || offsets_arr.shape()[1] != 3 {
            return Err(Error::Format(format!(
                "invalid joint_offsets shape {:?}",
                offsets_arr.shape()
            )));
        }
        let num_joints = offsets_arr.shape()[0];
        if num_joints == 0 {
            return Err(Error::Format("rig.npz has zero joints".into()));
        }
        let joint_offsets_flat = offsets_arr.to_f32_vec()?;
        ensure_all_finite(&joint_offsets_flat, "joint_offsets")?;
        let joint_offsets = chunks3(&joint_offsets_flat);

        let prerot_arr = rig.array("joint_prerotations")?;
        if prerot_arr.shape() != [num_joints, 4] {
            return Err(Error::Format(format!(
                "invalid joint_prerotations shape {:?}, expected [{num_joints}, 4]",
                prerot_arr.shape()
            )));
        }
        let prerot_flat = prerot_arr.to_f32_vec()?;
        ensure_all_finite(&prerot_flat, "joint_prerotations")?;
        let joint_prerotations = chunks4(&prerot_flat);

        let parents_arr = rig.array("joint_parents")?;
        if parents_arr.shape() != [num_joints] {
            return Err(Error::Format(format!(
                "invalid joint_parents shape {:?}, expected [{num_joints}]",
                parents_arr.shape()
            )));
        }
        let joint_parents = parents_arr.to_i32_vec()?;
        for (j, &p) in joint_parents.iter().enumerate() {
            if p < -1 || p >= num_joints as i32 || p == j as i32 {
                return Err(Error::Format(format!(
                    "invalid parent {p} for joint {j} (num_joints={num_joints})"
                )));
            }
        }

        let joint_names_arr = rig.array("joint_names")?;
        if joint_names_arr.shape() != [num_joints] {
            return Err(Error::Format(format!(
                "invalid joint_names shape {:?}, expected [{num_joints}]",
                joint_names_arr.shape()
            )));
        }
        let joint_names = joint_names_arr.to_string_vec()?;

        let inv_bind_arr = rig.array("inverse_bind_pose")?;
        if inv_bind_arr.shape() != [num_joints, 8] {
            return Err(Error::Format(format!(
                "invalid inverse_bind_pose shape {:?}, expected [{num_joints}, 8]",
                inv_bind_arr.shape()
            )));
        }
        let inv_bind_flat = inv_bind_arr.to_f32_vec()?;
        ensure_all_finite(&inv_bind_flat, "inverse_bind_pose")?;
        let inverse_bind_pose = chunks8(&inv_bind_flat);

        let fk_indices_arr = rig.array("fk_indices")?;
        let fk_sizes_arr = rig.array("fk_sizes")?;
        if fk_indices_arr.shape().len() != 2 || fk_indices_arr.shape()[0] != 2 {
            return Err(Error::Format(format!(
                "invalid fk_indices shape {:?}",
                fk_indices_arr.shape()
            )));
        }
        if fk_sizes_arr.shape().len() != 1 {
            return Err(Error::Format(format!(
                "invalid fk_sizes shape {:?}",
                fk_sizes_arr.shape()
            )));
        }
        let fk_total = fk_indices_arr.shape()[1];
        let fk_indices_flat = fk_indices_arr.to_i64_vec()?;
        let fk_sizes_raw = fk_sizes_arr.to_i64_vec()?;
        let mut fk_size_sum = 0usize;
        for &sz in &fk_sizes_raw {
            if sz < 0 {
                return Err(Error::Format(format!("negative fk_sizes entry {sz}")));
            }
            fk_size_sum = fk_size_sum
                .checked_add(sz as usize)
                .ok_or_else(|| Error::Format("overflow summing fk_sizes".into()))?;
        }
        if fk_size_sum != fk_total {
            return Err(Error::Format(format!(
                "fk_sizes sum ({fk_size_sum}) != fk_indices columns ({fk_total})"
            )));
        }
        let children_row = &fk_indices_flat[..fk_total];
        let parents_row = &fk_indices_flat[fk_total..];
        let mut fk_levels = Vec::with_capacity(fk_sizes_raw.len());
        let mut offset = 0usize;
        let mut seen_child = vec![false; num_joints];
        for &sz in &fk_sizes_raw {
            let sz = sz as usize;
            seen_child.fill(false);
            let mut level = Vec::with_capacity(sz);
            for k in offset..offset + sz {
                let child = usize::try_from(children_row[k]).ok().filter(|&c| c < num_joints);
                let parent = usize::try_from(parents_row[k]).ok().filter(|&p| p < num_joints);
                let (Some(child), Some(parent)) = (child, parent) else {
                    return Err(Error::Format(format!(
                        "fk_indices entry ({}, {}) out of bounds for {num_joints} joints",
                        children_row[k], parents_row[k]
                    )));
                };
                if seen_child[child] {
                    return Err(Error::Format(format!("duplicate child joint {child} in FK level")));
                }
                seen_child[child] = true;
                level.push((child, parent));
            }
            fk_levels.push(level);
            offset += sz;
        }

        // 3. Parse parameter_transform and blendshapes.
        let base_arr = lod_archive.array("base_shape")?;
        if base_arr.shape().len() != 2 || base_arr.shape()[1] != 3 {
            return Err(Error::Format(format!(
                "invalid base_shape shape {:?}",
                base_arr.shape()
            )));
        }
        let num_vertices = base_arr.shape()[0];
        if num_vertices == 0 {
            return Err(Error::Format("lod asset has zero vertices".into()));
        }
        let base_flat = base_arr.to_f32_vec()?;
        ensure_all_finite(&base_flat, "base_shape")?;
        let base_shape = chunks3(&base_flat);

        let shapes_arr = lod_archive.array("shape_vectors")?;
        let expected_num_shapes = NUM_IDENTITY_BLENDSHAPES + NUM_FACE_EXPRESSION_BLENDSHAPES;
        if shapes_arr.shape() != [expected_num_shapes, num_vertices, 3] {
            return Err(Error::Format(format!(
                "invalid shape_vectors shape {:?}, expected [{expected_num_shapes}, {num_vertices}, 3]",
                shapes_arr.shape()
            )));
        }
        let shape_vectors = shapes_arr.to_f32_vec()?;
        ensure_all_finite(&shape_vectors, "shape_vectors")?;

        let pt_arr = rig.array("parameter_transform")?;
        let expected_joint_params = num_joints * PARAMETERS_PER_JOINT;
        if pt_arr.shape().len() != 2 || pt_arr.shape()[0] != expected_joint_params {
            return Err(Error::Format(format!(
                "invalid parameter_transform shape {:?}, expected [{expected_joint_params}, total_params]",
                pt_arr.shape()
            )));
        }
        let total_params = pt_arr.shape()[1];
        if total_params <= expected_num_shapes {
            return Err(Error::Format(format!(
                "parameter_transform has {total_params} columns, must exceed {expected_num_shapes} blendshape padding columns"
            )));
        }
        let num_model_parameters = total_params - expected_num_shapes;
        let pt_full = pt_arr.to_f32_vec()?;
        ensure_all_finite(&pt_full, "parameter_transform")?;

        let param_names_arr = rig.array("parameter_names")?;
        if param_names_arr.shape() != [total_params] {
            return Err(Error::Format(format!(
                "invalid parameter_names shape {:?}, expected [{total_params}]",
                param_names_arr.shape()
            )));
        }
        let parameter_names = param_names_arr.to_string_vec()?;

        // Slice columns `0..num_model_parameters` (the trailing `expected_num_shapes` columns are
        // multiplied by zero padding in `MHR.forward`).
        let mut parameter_transform = Vec::with_capacity(expected_joint_params * num_model_parameters);
        for row in 0..expected_joint_params {
            let row_start = row * total_params;
            parameter_transform.extend_from_slice(&pt_full[row_start..row_start + num_model_parameters]);
        }

        // 4. Parse mesh faces & texcoords.
        let faces_arr = lod_archive.array("faces")?;
        if faces_arr.shape().len() != 2 || faces_arr.shape()[1] != 3 {
            return Err(Error::Format(format!("invalid faces shape {:?}", faces_arr.shape())));
        }
        let faces_raw = faces_arr.to_i32_vec()?;
        let mut faces = Vec::with_capacity(faces_arr.shape()[0]);
        for tri in faces_raw.as_chunks::<3>().0 {
            let mut out = [0u32; 3];
            for k in 0..3 {
                let idx = usize::try_from(tri[k]).ok().filter(|&v| v < num_vertices);
                let Some(idx) = idx else {
                    return Err(Error::Format(format!(
                        "face vertex index {} out of bounds (num_vertices={num_vertices})",
                        tri[k]
                    )));
                };
                out[k] = idx as u32;
            }
            faces.push(out);
        }

        let tc_arr = lod_archive.array("texcoords")?;
        if tc_arr.shape().len() != 2 || tc_arr.shape()[1] != 2 {
            return Err(Error::Format(format!("invalid texcoords shape {:?}", tc_arr.shape())));
        }
        let tc_flat = tc_arr.to_f32_vec()?;
        ensure_all_finite(&tc_flat, "texcoords")?;
        let texcoords: Vec<[f32; 2]> = tc_flat.as_chunks::<2>().0.to_vec();

        let tcf_arr = lod_archive.array("texcoord_faces")?;
        if tcf_arr.shape().len() != 2 || tcf_arr.shape()[1] != 3 {
            return Err(Error::Format(format!(
                "invalid texcoord_faces shape {:?}",
                tcf_arr.shape()
            )));
        }
        let tcf_raw = tcf_arr.to_i32_vec()?;
        let mut texcoord_faces = Vec::with_capacity(tcf_arr.shape()[0]);
        for tri in tcf_raw.as_chunks::<3>().0 {
            let mut out = [0u32; 3];
            for k in 0..3 {
                let idx = usize::try_from(tri[k]).ok().filter(|&v| v < texcoords.len());
                let Some(idx) = idx else {
                    return Err(Error::Format(format!(
                        "texcoord_faces index {} out of bounds (num_texcoords={})",
                        tri[k],
                        texcoords.len()
                    )));
                };
                out[k] = idx as u32;
            }
            texcoord_faces.push(out);
        }

        // 5. Parse skinning weights and pre-filter `weight > 1e-5` in exact slot order.
        let skin_idx_arr = lod_archive.array("skin_indices")?;
        let skin_w_arr = lod_archive.array("skin_weights")?;
        if skin_idx_arr.shape() != skin_w_arr.shape()
            || skin_idx_arr.shape().len() != 2
            || skin_idx_arr.shape()[0] != num_vertices
        {
            return Err(Error::Format(format!(
                "invalid skin_indices {:?} / skin_weights {:?} for {num_vertices} vertices",
                skin_idx_arr.shape(),
                skin_w_arr.shape()
            )));
        }
        let max_influences = skin_idx_arr.shape()[1];
        let skin_idx_raw = skin_idx_arr.to_i32_vec()?;
        let skin_w_raw = skin_w_arr.to_f32_vec()?;
        ensure_all_finite(&skin_w_raw, "skin_weights")?;

        let mut skin_offsets = Vec::with_capacity(num_vertices + 1);
        let mut skin_joints = Vec::new();
        let mut skin_weights = Vec::new();
        skin_offsets.push(0);
        for v in 0..num_vertices {
            let base = v * max_influences;
            for k in 0..max_influences {
                let j_raw = skin_idx_raw[base + k];
                let j = usize::try_from(j_raw).ok().filter(|&idx| idx < num_joints);
                let Some(j) = j else {
                    return Err(Error::Format(format!(
                        "skin_indices[{v}, {k}] = {j_raw} out of bounds (num_joints={num_joints})"
                    )));
                };
                let w = skin_w_raw[base + k];
                if w > SKIN_WEIGHT_THRESHOLD {
                    skin_joints.push(j as u32);
                    skin_weights.push(w);
                }
            }
            skin_offsets.push(skin_joints.len());
        }

        // 6. Parse optional pose-dependent correctives.
        let correctives = if lod_archive.contains("corrective_blendshapes") {
            if num_joints <= 2 {
                return Err(Error::Format("pose correctives require more than 2 joints".into()));
            }
            let cb_arr = lod_archive.array("corrective_blendshapes")?;
            if cb_arr.shape().len() != 3 || cb_arr.shape()[1] != num_vertices || cb_arr.shape()[2] != 3 {
                return Err(Error::Format(format!(
                    "invalid corrective_blendshapes shape {:?}, expected [C, {num_vertices}, 3]",
                    cb_arr.shape()
                )));
            }
            let num_components = cb_arr.shape()[0];
            let pose_feature_dim = (num_joints - 2) * 6;
            let mask_arr = rig.array("posedirs_sparse_mask")?;
            if mask_arr.shape() != [num_components, pose_feature_dim] {
                return Err(Error::Format(format!(
                    "invalid posedirs_sparse_mask shape {:?}, expected [{num_components}, {pose_feature_dim}]",
                    mask_arr.shape()
                )));
            }
            let _ = mask_arr.to_bool_vec()?;

            let si_arr = rig.array("0.sparse_indices")?;
            let sw_arr = rig.array("0.sparse_weight")?;
            if si_arr.shape().len() != 2 || si_arr.shape()[0] != 2 {
                return Err(Error::Format(format!(
                    "invalid 0.sparse_indices shape {:?}",
                    si_arr.shape()
                )));
            }
            let nnz = si_arr.shape()[1];
            if sw_arr.shape() != [nnz] {
                return Err(Error::Format(format!(
                    "invalid 0.sparse_weight shape {:?}, expected [{nnz}]",
                    sw_arr.shape()
                )));
            }
            let si_flat = si_arr.to_i64_vec()?;
            let sw_flat = sw_arr.to_f32_vec()?;
            ensure_all_finite(&sw_flat, "0.sparse_weight")?;
            let rows = &si_flat[..nnz];
            let cols = &si_flat[nnz..];
            let mut sparse_entries = Vec::with_capacity(nnz);
            for k in 0..nnz {
                let row = usize::try_from(rows[k]).ok().filter(|&r| r < num_components);
                let col = usize::try_from(cols[k]).ok().filter(|&c| c < pose_feature_dim);
                let (Some(row), Some(col)) = (row, col) else {
                    return Err(Error::Format(format!(
                        "0.sparse_indices entry ({}, {}) out of bounds for [{num_components}, {pose_feature_dim}]",
                        rows[k], cols[k]
                    )));
                };
                sparse_entries.push((row as u32, col as u32, sw_flat[k]));
            }
            let blendshapes = cb_arr.to_f32_vec()?;
            ensure_all_finite(&blendshapes, "corrective_blendshapes")?;

            Some(PoseCorrectives {
                num_components,
                pose_feature_dim,
                sparse_entries,
                blendshapes,
            })
        } else {
            None
        };

        Ok(Self {
            lod: expected_lod,
            num_joints,
            num_vertices,
            num_model_parameters,
            num_identity: NUM_IDENTITY_BLENDSHAPES,
            num_face_expression: NUM_FACE_EXPRESSION_BLENDSHAPES,
            joint_names,
            joint_parents,
            joint_offsets,
            joint_prerotations,
            inverse_bind_pose,
            fk_levels,
            parameter_names,
            parameter_transform,
            base_shape,
            shape_vectors,
            faces,
            texcoords,
            texcoord_faces,
            skin_offsets,
            skin_joints,
            skin_weights,
            correctives,
        })
    }

    /// Returns the loaded mesh LOD (`0..=6`).
    pub fn lod(&self) -> u8 {
        self.lod
    }

    /// Returns the number of skeleton joints (`127` for official MHR).
    pub fn num_joints(&self) -> usize {
        self.num_joints
    }

    /// Returns the number of mesh vertices for this LOD (`4,899` for LOD 3).
    pub fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    /// Returns the number of triangle faces for this LOD (`9,794` for LOD 3).
    pub fn num_faces(&self) -> usize {
        self.faces.len()
    }

    /// Returns the expected length of `MhrParams::model_parameters` (`204` for official MHR).
    pub fn num_model_parameters(&self) -> usize {
        self.num_model_parameters
    }

    /// Returns the expected length of `MhrParams::identity` (`45` for official MHR).
    pub fn num_identity_blendshapes(&self) -> usize {
        self.num_identity
    }

    /// Returns the expected length of `MhrParams::face_expression` (`72` for official MHR).
    pub fn num_face_expression_blendshapes(&self) -> usize {
        self.num_face_expression
    }

    /// Returns whether this LOD loaded pose-dependent corrective blendshapes.
    pub fn has_pose_correctives(&self) -> bool {
        self.correctives.is_some()
    }

    /// Returns joint names in skeleton index order.
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Returns parent joint indices (`-1` for roots).
    pub fn joint_parents(&self) -> &[i32] {
        &self.joint_parents
    }

    /// Returns all rig parameter names (`model_parameters` followed by blendshape names).
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }

    /// Returns the rest-pose base mesh vertices.
    pub fn base_shape(&self) -> &[[f32; 3]] {
        &self.base_shape
    }

    /// Returns the mesh triangle vertex indices `[num_faces][3]`.
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }

    /// Returns the UV texture coordinates.
    pub fn texcoords(&self) -> &[[f32; 2]] {
        &self.texcoords
    }

    /// Returns the UV triangle indices `[num_faces][3]`.
    pub fn texcoord_faces(&self) -> &[[u32; 3]] {
        &self.texcoord_faces
    }

    /// Evaluates the MHR rig for one pose/shape parameter vector.
    pub fn evaluate(&self, params: &MhrParams<'_>) -> Result<PosedMesh> {
        let (joint_params, joint_states) = self.evaluate_skeleton(params)?;

        // 1. Rest-pose blendshapes: base_shape + sum_n coeffs[n] * shape_vectors[n].
        let v3 = self.num_vertices * 3;
        let mut unposed = Vec::with_capacity(v3);
        for v in &self.base_shape {
            unposed.extend_from_slice(v);
        }
        for (i, &coeff) in params.identity.iter().enumerate() {
            if coeff != 0.0 {
                let basis = &self.shape_vectors[i * v3..(i + 1) * v3];
                axpy_f32(&mut unposed, coeff, basis);
            }
        }
        if let Some(expr) = params.face_expression {
            for (i, &coeff) in expr.iter().enumerate() {
                if coeff != 0.0 {
                    let shape_idx = self.num_identity + i;
                    let basis = &self.shape_vectors[shape_idx * v3..(shape_idx + 1) * v3];
                    axpy_f32(&mut unposed, coeff, basis);
                }
            }
        }

        // 2. Optional non-linear pose-dependent corrective blendshapes.
        if params.apply_correctives
            && let Some(corr) = &self.correctives
        {
            let activations = self.corrective_activations(&joint_params, corr);
            for (c, &act) in activations.iter().enumerate() {
                if act > 0.0 {
                    let basis = &corr.blendshapes[c * v3..(c + 1) * v3];
                    axpy_f32(&mut unposed, act, basis);
                }
            }
        }

        // 3. Linear blend skinning.
        let skin_xforms = self.compute_skin_xforms(&joint_states);
        let mut vertices = Vec::with_capacity(self.num_vertices);
        for v in 0..self.num_vertices {
            let p = [unposed[v * 3], unposed[v * 3 + 1], unposed[v * 3 + 2]];
            vertices.push(self.skin_vertex(v, p, &skin_xforms));
        }

        Ok(PosedMesh { vertices, joint_states })
    }

    /// Evaluates all skeleton joint states and only the requested subset of mesh vertex indices.
    ///
    /// Output `vertices` has the same length and order as `vertex_indices`, and each vertex
    /// matches [`Self::evaluate`] identically while skipping unreferenced vertices.
    pub fn evaluate_subset(&self, params: &MhrParams<'_>, vertex_indices: &[u32]) -> Result<PosedMesh> {
        for &v in vertex_indices {
            if (v as usize) >= self.num_vertices {
                return Err(Error::Input(format!(
                    "vertex index {v} out of bounds for {} vertices",
                    self.num_vertices
                )));
            }
        }
        let (joint_params, joint_states) = self.evaluate_skeleton(params)?;
        let v3 = self.num_vertices * 3;
        let mut unposed: Vec<[f32; 3]> = vertex_indices.iter().map(|&v| self.base_shape[v as usize]).collect();

        for (i, &coeff) in params.identity.iter().enumerate() {
            if coeff != 0.0 {
                let basis = &self.shape_vectors[i * v3..(i + 1) * v3];
                for (out, &v) in unposed.iter_mut().zip(vertex_indices.iter()) {
                    let off = (v as usize) * 3;
                    out[0] += coeff * basis[off];
                    out[1] += coeff * basis[off + 1];
                    out[2] += coeff * basis[off + 2];
                }
            }
        }
        if let Some(expr) = params.face_expression {
            for (i, &coeff) in expr.iter().enumerate() {
                if coeff != 0.0 {
                    let shape_idx = self.num_identity + i;
                    let basis = &self.shape_vectors[shape_idx * v3..(shape_idx + 1) * v3];
                    for (out, &v) in unposed.iter_mut().zip(vertex_indices.iter()) {
                        let off = (v as usize) * 3;
                        out[0] += coeff * basis[off];
                        out[1] += coeff * basis[off + 1];
                        out[2] += coeff * basis[off + 2];
                    }
                }
            }
        }

        if params.apply_correctives
            && let Some(corr) = &self.correctives
        {
            let activations = self.corrective_activations(&joint_params, corr);
            for (c, &act) in activations.iter().enumerate() {
                if act > 0.0 {
                    let basis = &corr.blendshapes[c * v3..(c + 1) * v3];
                    for (out, &v) in unposed.iter_mut().zip(vertex_indices.iter()) {
                        let off = (v as usize) * 3;
                        out[0] += act * basis[off];
                        out[1] += act * basis[off + 1];
                        out[2] += act * basis[off + 2];
                    }
                }
            }
        }

        let skin_xforms = self.compute_skin_xforms(&joint_states);
        let mut vertices = Vec::with_capacity(vertex_indices.len());
        for (&v, &p) in vertex_indices.iter().zip(unposed.iter()) {
            vertices.push(self.skin_vertex(v as usize, p, &skin_xforms));
        }

        Ok(PosedMesh { vertices, joint_states })
    }

    fn evaluate_skeleton(&self, params: &MhrParams<'_>) -> Result<(Vec<f32>, Vec<[f32; 8]>)> {
        if params.identity.len() != self.num_identity {
            return Err(Error::Input(format!(
                "expected {} identity coefficients, got {}",
                self.num_identity,
                params.identity.len()
            )));
        }
        if params.model_parameters.len() != self.num_model_parameters {
            return Err(Error::Input(format!(
                "expected {} model parameters, got {}",
                self.num_model_parameters,
                params.model_parameters.len()
            )));
        }
        if let Some(expr) = params.face_expression
            && expr.len() != self.num_face_expression
        {
            return Err(Error::Input(format!(
                "expected {} facial expression coefficients, got {}",
                self.num_face_expression,
                expr.len()
            )));
        }
        ensure_all_finite_input(params.identity, "identity")?;
        ensure_all_finite_input(params.model_parameters, "model_parameters")?;
        if let Some(expr) = params.face_expression {
            ensure_all_finite_input(expr, "face_expression")?;
        }

        let num_jp = self.num_joints * PARAMETERS_PER_JOINT;
        let mut joint_params = vec![0.0_f32; num_jp];
        let mp = params.model_parameters;
        let mp_len = self.num_model_parameters;
        for (row, out_val) in joint_params.iter_mut().enumerate() {
            let weights = &self.parameter_transform[row * mp_len..(row + 1) * mp_len];
            let mut sum = 0.0_f32;
            for k in 0..mp_len {
                sum += weights[k] * mp[k];
            }
            *out_val = sum;
        }

        let mut fk_state = Vec::with_capacity(self.num_joints);
        for j in 0..self.num_joints {
            let jp = &joint_params[j * PARAMETERS_PER_JOINT..(j + 1) * PARAMETERS_PER_JOINT];
            let off = self.joint_offsets[j];
            let t = [jp[0] + off[0], jp[1] + off[1], jp[2] + off[2]];
            let q = quat_mul_f32(self.joint_prerotations[j], euler_xyz_to_quat_f32([jp[3], jp[4], jp[5]]));
            let s = (LN_2_SCALE * jp[6]).exp();
            fk_state.push([
                f64::from(t[0]),
                f64::from(t[1]),
                f64::from(t[2]),
                f64::from(q[0]),
                f64::from(q[1]),
                f64::from(q[2]),
                f64::from(q[3]),
                f64::from(s),
            ]);
        }

        let mut level_updates = Vec::new();
        for level in &self.fk_levels {
            level_updates.clear();
            for &(child, parent) in level {
                let combined = state_mul_f64(fk_state[parent], fk_state[child]);
                level_updates.push((child, combined));
            }
            for &(child, combined) in &level_updates {
                fk_state[child] = combined;
            }
        }

        let joint_states: Vec<[f32; 8]> = fk_state
            .into_iter()
            .map(|s| {
                [
                    s[0] as f32,
                    s[1] as f32,
                    s[2] as f32,
                    s[3] as f32,
                    s[4] as f32,
                    s[5] as f32,
                    s[6] as f32,
                    s[7] as f32,
                ]
            })
            .collect();

        Ok((joint_params, joint_states))
    }

    fn corrective_activations(&self, joint_params: &[f32], corr: &PoseCorrectives) -> Vec<f32> {
        let mut pose_feats = vec![0.0_f32; corr.pose_feature_dim];
        for j in 2..self.num_joints {
            let jp = &joint_params[j * PARAMETERS_PER_JOINT..(j + 1) * PARAMETERS_PER_JOINT];
            let mut f6 = batch_6d_from_xyz([jp[3], jp[4], jp[5]]);
            f6[0] -= 1.0;
            f6[4] -= 1.0;
            let dst = (j - 2) * 6;
            pose_feats[dst..dst + 6].copy_from_slice(&f6);
        }
        let mut activations = vec![0.0_f32; corr.num_components];
        for &(row, col, weight) in &corr.sparse_entries {
            activations[row as usize] += weight * pose_feats[col as usize];
        }
        activations
    }

    fn compute_skin_xforms(&self, joint_states: &[[f32; 8]]) -> Vec<[f32; 8]> {
        let mut skin_xforms = Vec::with_capacity(self.num_joints);
        for j in 0..self.num_joints {
            let mut st = state_mul_f32(joint_states[j], self.inverse_bind_pose[j]);
            let q = normalize_quat_f32([st[3], st[4], st[5], st[6]]);
            st[3] = q[0];
            st[4] = q[1];
            st[5] = q[2];
            st[6] = q[3];
            skin_xforms.push(st);
        }
        skin_xforms
    }

    #[inline]
    fn skin_vertex(&self, v: usize, p: [f32; 3], skin_xforms: &[[f32; 8]]) -> [f32; 3] {
        let start = self.skin_offsets[v];
        let end = self.skin_offsets[v + 1];
        let mut acc = [0.0_f32; 3];
        for k in start..end {
            let st = skin_xforms[self.skin_joints[k] as usize];
            let w = self.skin_weights[k];
            let tp = transform_point_unit_q_f32(st, p);
            acc[0] += w * tp[0];
            acc[1] += w * tp[1];
            acc[2] += w * tp[2];
        }
        acc
    }
}

#[inline]
fn axpy_f32(dst: &mut [f32], alpha: f32, src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

#[inline]
fn batch_6d_from_xyz(r: [f32; 3]) -> [f32; 6] {
    let (sx, cx) = r[0].sin_cos();
    let (sy, cy) = r[1].sin_cos();
    let (sz, cz) = r[2].sin_cos();
    // First two columns of R_z(z) * R_y(y) * R_x(x), matching mhr/utils.py::batch6DFromXYZ.
    [
        cy * cz,
        cy * sz,
        -sy,
        -cx * sz + sx * sy * cz,
        cx * cz + sx * sy * sz,
        sx * cy,
    ]
}

#[inline]
fn euler_xyz_to_quat_f32(euler: [f32; 3]) -> [f32; 4] {
    let (sr, cr) = (euler[0] * 0.5).sin_cos();
    let (sp, cp) = (euler[1] * 0.5).sin_cos();
    let (sy, cy) = (euler[2] * 0.5).sin_cos();
    [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]
}

#[inline]
fn quat_mul_f32(q1: [f32; 4], q2: [f32; 4]) -> [f32; 4] {
    let [x1, y1, z1, w1] = q1;
    let [x2, y2, z2, w2] = q2;
    [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]
}

#[inline]
fn quat_mul_f64(q1: [f64; 4], q2: [f64; 4]) -> [f64; 4] {
    let [x1, y1, z1, w1] = q1;
    let [x2, y2, z2, w2] = q2;
    [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]
}

#[inline]
fn normalize_quat_f32(q: [f32; 4]) -> [f32; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(NORM_EPS_F32);
    let inv = norm.recip();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn normalize_quat_f64(q: [f64; 4]) -> [f64; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(NORM_EPS_F64);
    let inv = norm.recip();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
fn cross_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn cross_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn rotate_vec_unit_q_f32(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let axis = [q[0], q[1], q[2]];
    let s = q[3];
    let axv = cross_f32(axis, v);
    let axaxv = cross_f32(axis, axv);
    [
        v[0] + 2.0 * (s * axv[0] + axaxv[0]),
        v[1] + 2.0 * (s * axv[1] + axaxv[1]),
        v[2] + 2.0 * (s * axv[2] + axaxv[2]),
    ]
}

#[inline]
fn rotate_vec_unit_q_f64(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let axis = [q[0], q[1], q[2]];
    let s = q[3];
    let axv = cross_f64(axis, v);
    let axaxv = cross_f64(axis, axv);
    [
        v[0] + 2.0 * (s * axv[0] + axaxv[0]),
        v[1] + 2.0 * (s * axv[1] + axaxv[1]),
        v[2] + 2.0 * (s * axv[2] + axaxv[2]),
    ]
}

#[inline]
fn state_mul_f32(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    let qa = normalize_quat_f32([a[3], a[4], a[5], a[6]]);
    let qb = normalize_quat_f32([b[3], b[4], b[5], b[6]]);
    let rot_bt = rotate_vec_unit_q_f32(qa, [b[0], b[1], b[2]]);
    let q = quat_mul_f32(qa, qb);
    [
        a[0] + a[7] * rot_bt[0],
        a[1] + a[7] * rot_bt[1],
        a[2] + a[7] * rot_bt[2],
        q[0],
        q[1],
        q[2],
        q[3],
        a[7] * b[7],
    ]
}

#[inline]
fn state_mul_f64(a: [f64; 8], b: [f64; 8]) -> [f64; 8] {
    let qa = normalize_quat_f64([a[3], a[4], a[5], a[6]]);
    let qb = normalize_quat_f64([b[3], b[4], b[5], b[6]]);
    let rot_bt = rotate_vec_unit_q_f64(qa, [b[0], b[1], b[2]]);
    let q = quat_mul_f64(qa, qb);
    [
        a[0] + a[7] * rot_bt[0],
        a[1] + a[7] * rot_bt[1],
        a[2] + a[7] * rot_bt[2],
        q[0],
        q[1],
        q[2],
        q[3],
        a[7] * b[7],
    ]
}

#[inline]
fn transform_point_unit_q_f32(state: [f32; 8], point: [f32; 3]) -> [f32; 3] {
    let scaled = [point[0] * state[7], point[1] * state[7], point[2] * state[7]];
    let rot = rotate_vec_unit_q_f32([state[3], state[4], state[5], state[6]], scaled);
    [state[0] + rot[0], state[1] + rot[1], state[2] + rot[2]]
}

fn ensure_all_finite(values: &[f32], name: &str) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Format(format!(
            "array '{name}' contains non-finite float values"
        )));
    }
    Ok(())
}

fn ensure_all_finite_input(values: &[f32], name: &str) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Input(format!(
            "parameter '{name}' contains non-finite float values"
        )));
    }
    Ok(())
}

fn chunks3(flat: &[f32]) -> Vec<[f32; 3]> {
    flat.as_chunks::<3>().0.to_vec()
}

fn chunks4(flat: &[f32]) -> Vec<[f32; 4]> {
    flat.as_chunks::<4>().0.to_vec()
}

fn chunks8(flat: &[f32]) -> Vec<[f32; 8]> {
    flat.as_chunks::<8>().0.to_vec()
}
