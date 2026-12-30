//! Native macOS MLX inference for SAM 3D Body (`facebook/sam-3d-body-dinov3`), paired with
//! pure-Rust Apache-2.0 MHR evaluation via [`barz_body::MhrModel`] (zero Python, zero TorchScript).

use crate::mhr_params::{
    DecodedPose, KeypointRegressor, Mat3, MhrHeadBuffers, NPOSE, NUM_JOINTS, NUM_KEYPOINTS, decode_raw_pose,
    euler_to_rotmat, fix_wrist_euler, full_to_crop, mat3_mul, mat3_transpose, perspective_projection_points,
    rotation_angle_difference, rotmat_to_euler,
};
use crate::preprocess::{
    PreparedCrop, compute_cliff_condition, compute_ray_fourier_nhwc, dinov3_rope_sin_cos, flip_bbox_horizontal,
    flip_rgb_horizontal, position_embedding_random_grid, position_embedding_random_points, prepare_crop,
};
use crate::{BBox, BodyEstimate, CameraIntrinsics, Config, Error, InferenceMode, Result};
use barz_body::MhrModel;
use barz_mlx::{Array, Device, Function, Mask, Stream, dtype};
use std::collections::BTreeMap;
use std::path::Path;

/// Backbone computation precision on MLX.
///
/// The promptable decoder, camera encoder, and pose/camera heads stay in `Float32` (matching
/// official SAM 3D Body's mixed-precision layout, where only the 841M-parameter DINOv3 backbone
/// runs in reduced precision).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Float32,
    Float16,
    BFloat16,
}

impl Dtype {
    fn mlx(self) -> barz_mlx::Dtype {
        match self {
            Dtype::Float32 => dtype::MLX_FLOAT32,
            Dtype::Float16 => dtype::MLX_FLOAT16,
            Dtype::BFloat16 => dtype::MLX_BFLOAT16,
        }
    }
}

fn runtime(e: barz_mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

fn compile_exact_gelu(device: Device) -> Result<Function> {
    Function::compile(device, move |inputs| {
        let s = Stream::new(device);
        let x = &inputs[0];
        let dt = x.dtype();
        let half = s.astype(&Array::scalar(0.5), dt)?;
        let one = s.astype(&Array::scalar(1.0), dt)?;
        let inv_sqrt2 = s.astype(&Array::scalar(std::f32::consts::FRAC_1_SQRT_2), dt)?;
        let scaled = s.multiply(x, &inv_sqrt2)?;
        let erf = s.erf(&scaled)?;
        let gate = s.multiply(&half, &s.add(&one, &erf)?)?;
        Ok(vec![s.multiply(x, &gate)?])
    })
    .map_err(runtime)
}

fn take_tensor(tensors: &mut BTreeMap<String, Array>, name: &str, expected: &[i32]) -> Result<Array> {
    let a = tensors
        .remove(name)
        .ok_or_else(|| Error::Config(format!("missing tensor {name:?} in model.safetensors")))?;
    let shape = a.shape();
    if shape != expected {
        return Err(Error::Config(format!(
            "tensor {name:?} has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(a)
}

fn take_f32_vec(s: &Stream, tensors: &mut BTreeMap<String, Array>, name: &str, expected: &[i32]) -> Result<Vec<f32>> {
    let a = take_tensor(tensors, name, expected)?;
    s.to_f32(&a).map_err(runtime)
}

fn take_usize_vec(
    s: &Stream,
    tensors: &mut BTreeMap<String, Array>,
    name: &str,
    expected: &[i32],
) -> Result<Vec<usize>> {
    let a = take_tensor(tensors, name, expected)?;
    let vals = s.to_f32(&a).map_err(runtime)?;
    let mut out = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(Error::Config(format!(
                "index tensor {name:?}[{i}] must be a non-negative integer, got {v}"
            )));
        }
        out.push(v.round() as usize);
    }
    Ok(out)
}

#[derive(Debug)]
struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    fn load(
        s: &Stream,
        tensors: &mut BTreeMap<String, Array>,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        dt: barz_mlx::Dtype,
    ) -> Result<Self> {
        let w = take_tensor(
            tensors,
            &format!("{prefix}.weight"),
            &[out_features as i32, in_features as i32],
        )?;
        let w = s.astype(&w, dt).map_err(runtime)?;
        let weight_t = s.transpose(&w, &[1, 0]).map_err(runtime)?;
        let bias = if has_bias {
            let b = take_tensor(tensors, &format!("{prefix}.bias"), &[out_features as i32])?;
            Some(s.astype(&b, dt).map_err(runtime)?)
        } else {
            None
        };
        Ok(Self { weight_t, bias })
    }

    fn run(&self, s: &Stream, x: &Array) -> Result<Array> {
        let y = s.matmul(x, &self.weight_t).map_err(runtime)?;
        match &self.bias {
            Some(b) => s.add(&y, b).map_err(runtime),
            None => Ok(y),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        match &self.bias {
            Some(b) => vec![&self.weight_t, b],
            None => vec![&self.weight_t],
        }
    }
}

/// 2-layer FFN (`layers.0.0` -> ReLU/GELU -> `layers.1`), matching `transformer.py::FFN`.
#[derive(Debug)]
struct TwoLayerFfn {
    fc1: Linear,
    fc2: Linear,
}

impl TwoLayerFfn {
    fn load(
        s: &Stream,
        tensors: &mut BTreeMap<String, Array>,
        prefix: &str,
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        dt: barz_mlx::Dtype,
    ) -> Result<Self> {
        let fc1 = Linear::load(
            s,
            tensors,
            &format!("{prefix}.layers.0.0"),
            in_dim,
            hidden_dim,
            true,
            dt,
        )?;
        let fc2 = Linear::load(s, tensors, &format!("{prefix}.layers.1"), hidden_dim, out_dim, true, dt)?;
        Ok(Self { fc1, fc2 })
    }

    fn run_relu(&self, s: &Stream, x: &Array) -> Result<Array> {
        let h = self.fc1.run(s, x)?;
        let zero = s.astype(&Array::scalar(0.0), h.dtype()).map_err(runtime)?;
        let h = s.maximum(&h, &zero).map_err(runtime)?;
        self.fc2.run(s, &h)
    }

    fn run_gelu(&self, s: &Stream, gelu: &Function, x: &Array) -> Result<Array> {
        let h = self.fc1.run(s, x)?;
        let h = gelu.call(&[&h]).map_err(runtime)?.pop().unwrap();
        self.fc2.run(s, &h)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.fc1.arrays();
        all.extend(self.fc2.arrays());
        all
    }
}

/// 3-layer ReLU MLP (`layers.0`, `layers.1`, `layers.2`) for `bbox_embed`.
#[derive(Debug)]
struct ThreeLayerMlp {
    fc0: Linear,
    fc1: Linear,
    fc2: Linear,
}

impl ThreeLayerMlp {
    fn load(
        s: &Stream,
        tensors: &mut BTreeMap<String, Array>,
        prefix: &str,
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        dt: barz_mlx::Dtype,
    ) -> Result<Self> {
        let fc0 = Linear::load(s, tensors, &format!("{prefix}.layers.0"), in_dim, hidden_dim, true, dt)?;
        let fc1 = Linear::load(
            s,
            tensors,
            &format!("{prefix}.layers.1"),
            hidden_dim,
            hidden_dim,
            true,
            dt,
        )?;
        let fc2 = Linear::load(s, tensors, &format!("{prefix}.layers.2"), hidden_dim, out_dim, true, dt)?;
        Ok(Self { fc0, fc1, fc2 })
    }

    fn run(&self, s: &Stream, x: &Array) -> Result<Array> {
        let zero = s.astype(&Array::scalar(0.0), x.dtype()).map_err(runtime)?;
        let h = s.maximum(&self.fc0.run(s, x)?, &zero).map_err(runtime)?;
        let h = s.maximum(&self.fc1.run(s, &h)?, &zero).map_err(runtime)?;
        self.fc2.run(s, &h)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.fc0.arrays();
        all.extend(self.fc1.arrays());
        all.extend(self.fc2.arrays());
        all
    }
}

#[derive(Debug)]
struct Dinov3Block {
    norm1_w: Array,
    norm1_b: Array,
    qkv: Linear,
    proj: Linear,
    ls1: Array,
    norm2_w: Array,
    norm2_b: Array,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    ls2: Array,
}

impl Dinov3Block {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![
            &self.norm1_w,
            &self.norm1_b,
            &self.ls1,
            &self.norm2_w,
            &self.norm2_b,
            &self.ls2,
        ];
        all.extend(self.qkv.arrays());
        all.extend(self.proj.arrays());
        all.extend(self.w1.arrays());
        all.extend(self.w2.arrays());
        all.extend(self.w3.arrays());
        all
    }
}

#[derive(Debug)]
struct Dinov3BackboneMlx {
    dtype: Dtype,
    embed_dim: usize,
    patch_size: usize,
    num_heads: usize,
    head_dim: usize,
    prefix_len: usize,
    grid_h: usize,
    grid_w: usize,
    eps: f32,
    /// `[D, P, P, 3]` (OHWI)
    patch_w_ohwi: Array,
    /// `[D]`
    patch_b: Array,
    /// `[1, 1 + S, D]`
    prefix: Array,
    /// `[1, 1, Hp * Wp, head_dim]`
    rope_sin: Array,
    /// `[1, 1, Hp * Wp, head_dim]`
    rope_cos: Array,
    blocks: Vec<Dinov3Block>,
    norm_w: Array,
    norm_b: Array,
}

impl Dinov3BackboneMlx {
    fn load(s: &Stream, config: &Config, tensors: &mut BTreeMap<String, Array>, dt_enum: Dtype) -> Result<Self> {
        let dt = dt_enum.mlx();
        let bb = &config.backbone;
        let d = bb.embed_dim;
        let p = bb.patch_size;
        let h_dim = d / bb.num_heads;
        let (grid_h, grid_w) = config.grid_size();

        let pw_oihw = take_tensor(
            tensors,
            "backbone.encoder.patch_embed.proj.weight",
            &[d as i32, 3, p as i32, p as i32],
        )?;
        let patch_w_ohwi = s
            .astype(&s.transpose(&pw_oihw, &[0, 2, 3, 1]).map_err(runtime)?, dt)
            .map_err(runtime)?;
        let patch_b = s
            .astype(
                &take_tensor(tensors, "backbone.encoder.patch_embed.proj.bias", &[d as i32])?,
                dt,
            )
            .map_err(runtime)?;

        let cls = s
            .astype(
                &take_tensor(tensors, "backbone.encoder.cls_token", &[1, 1, d as i32])?,
                dt,
            )
            .map_err(runtime)?;
        let prefix = if bb.num_storage_tokens > 0 {
            let st = s
                .astype(
                    &take_tensor(
                        tensors,
                        "backbone.encoder.storage_tokens",
                        &[1, bb.num_storage_tokens as i32, d as i32],
                    )?,
                    dt,
                )
                .map_err(runtime)?;
            s.concatenate(&[&cls, &st], 1).map_err(runtime)?
        } else {
            cls
        };

        let periods = take_f32_vec(s, tensors, "backbone.encoder.rope_embed.periods", &[(h_dim / 4) as i32])?;
        let (sin_v, cos_v) = dinov3_rope_sin_cos(grid_h, grid_w, &periods);
        let n_pat = (grid_h * grid_w) as i32;
        let rope_sin = s
            .astype(&Array::from_f32(&sin_v, &[1, 1, n_pat, h_dim as i32]), dt)
            .map_err(runtime)?;
        let rope_cos = s
            .astype(&Array::from_f32(&cos_v, &[1, 1, n_pat, h_dim as i32]), dt)
            .map_err(runtime)?;

        let mut blocks = Vec::with_capacity(bb.depth);
        for i in 0..bb.depth {
            let pfx = format!("backbone.encoder.blocks.{i}");
            let norm1_w = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm1.weight"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm1_b = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm1.bias"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let qkv = Linear::load(s, tensors, &format!("{pfx}.attn.qkv"), d, 3 * d, true, dt)?;
            let proj = Linear::load(s, tensors, &format!("{pfx}.attn.proj"), d, d, true, dt)?;
            let ls1 = s
                .astype(&take_tensor(tensors, &format!("{pfx}.ls1.gamma"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm2_w = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm2.weight"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let norm2_b = s
                .astype(&take_tensor(tensors, &format!("{pfx}.norm2.bias"), &[d as i32])?, dt)
                .map_err(runtime)?;
            let w1 = Linear::load(s, tensors, &format!("{pfx}.mlp.w1"), d, bb.mlp_hidden_dim, true, dt)?;
            let w2 = Linear::load(s, tensors, &format!("{pfx}.mlp.w2"), d, bb.mlp_hidden_dim, true, dt)?;
            let w3 = Linear::load(s, tensors, &format!("{pfx}.mlp.w3"), bb.mlp_hidden_dim, d, true, dt)?;
            let ls2 = s
                .astype(&take_tensor(tensors, &format!("{pfx}.ls2.gamma"), &[d as i32])?, dt)
                .map_err(runtime)?;
            blocks.push(Dinov3Block {
                norm1_w,
                norm1_b,
                qkv,
                proj,
                ls1,
                norm2_w,
                norm2_b,
                w1,
                w2,
                w3,
                ls2,
            });
        }

        let norm_w = s
            .astype(&take_tensor(tensors, "backbone.encoder.norm.weight", &[d as i32])?, dt)
            .map_err(runtime)?;
        let norm_b = s
            .astype(&take_tensor(tensors, "backbone.encoder.norm.bias", &[d as i32])?, dt)
            .map_err(runtime)?;

        Ok(Self {
            dtype: dt_enum,
            embed_dim: d,
            patch_size: p,
            num_heads: bb.num_heads,
            head_dim: h_dim,
            prefix_len: 1 + bb.num_storage_tokens,
            grid_h,
            grid_w,
            eps: bb.layer_norm_eps,
            patch_w_ohwi,
            patch_b,
            prefix,
            rope_sin,
            rope_cos,
            blocks,
            norm_w,
            norm_b,
        })
    }

    fn apply_rope(&self, s: &Stream, x: &Array) -> Result<Array> {
        let h = self.num_heads as i32;
        let p_len = self.prefix_len as i32;
        let total = p_len + (self.grid_h * self.grid_w) as i32;
        let hd = self.head_dim as i32;
        let half = hd / 2;

        let pref = s.slice(x, &[0, 0, 0, 0], &[1, h, p_len, hd]).map_err(runtime)?;
        let pat = s.slice(x, &[0, 0, p_len, 0], &[1, h, total, hd]).map_err(runtime)?;

        let p0 = s
            .slice(&pat, &[0, 0, 0, 0], &[1, h, total - p_len, half])
            .map_err(runtime)?;
        let p1 = s
            .slice(&pat, &[0, 0, 0, half], &[1, h, total - p_len, hd])
            .map_err(runtime)?;
        let neg_p1 = s.negative(&p1).map_err(runtime)?;
        let rot_half = s.concatenate(&[&neg_p1, &p0], 3).map_err(runtime)?;

        let a = s.multiply(&pat, &self.rope_cos).map_err(runtime)?;
        let b = s.multiply(&rot_half, &self.rope_sin).map_err(runtime)?;
        let pat_rot = s.add(&a, &b).map_err(runtime)?;
        s.concatenate(&[&pref, &pat_rot], 2).map_err(runtime)
    }

    /// Run DINOv3 on a normalized NHWC crop `[1, H, W, 3]`, returning `[1, grid_h, grid_w, D]`
    /// in `Float32`.
    fn forward(&self, s: &Stream, crop_nhwc_f32: &Array) -> Result<Array> {
        let dt = self.dtype.mlx();
        let x_in = s.astype(crop_nhwc_f32, dt).map_err(runtime)?;
        let ps = self.patch_size as i32;
        let pat = s
            .conv2d(&x_in, &self.patch_w_ohwi, [ps, ps], [0, 0], [1, 1], 1)
            .map_err(runtime)?;
        let pat = s.add(&pat, &self.patch_b).map_err(runtime)?;
        let n_pat = (self.grid_h * self.grid_w) as i32;
        let d = self.embed_dim as i32;
        let pat = s.reshape(&pat, &[1, n_pat, d]).map_err(runtime)?;

        let mut x = s.concatenate(&[&self.prefix, &pat], 1).map_err(runtime)?;
        let total = (self.prefix_len + self.grid_h * self.grid_w) as i32;
        let heads = self.num_heads as i32;
        let hd = self.head_dim as i32;
        let scale = (self.head_dim as f32).powf(-0.5);

        for blk in &self.blocks {
            let h1 = s
                .layer_norm(&x, &blk.norm1_w, &blk.norm1_b, self.eps)
                .map_err(runtime)?;
            let qkv = blk.qkv.run(s, &h1)?;
            let qkv = s.reshape(&qkv, &[1, total, 3, heads, hd]).map_err(runtime)?;
            let qkv = s.transpose(&qkv, &[2, 0, 3, 1, 4]).map_err(runtime)?;
            let q = s
                .reshape(
                    &s.slice(&qkv, &[0, 0, 0, 0, 0], &[1, 1, heads, total, hd])
                        .map_err(runtime)?,
                    &[1, heads, total, hd],
                )
                .map_err(runtime)?;
            let k = s
                .reshape(
                    &s.slice(&qkv, &[1, 0, 0, 0, 0], &[2, 1, heads, total, hd])
                        .map_err(runtime)?,
                    &[1, heads, total, hd],
                )
                .map_err(runtime)?;
            let v = s
                .reshape(
                    &s.slice(&qkv, &[2, 0, 0, 0, 0], &[3, 1, heads, total, hd])
                        .map_err(runtime)?,
                    &[1, heads, total, hd],
                )
                .map_err(runtime)?;

            let q = self.apply_rope(s, &q)?;
            let k = self.apply_rope(s, &k)?;

            let attn = s.attention(&q, &k, &v, scale, Mask::All).map_err(runtime)?;
            let attn = s.transpose(&attn, &[0, 2, 1, 3]).map_err(runtime)?;
            let attn = s.reshape(&attn, &[1, total, d]).map_err(runtime)?;
            let attn = blk.proj.run(s, &attn)?;
            let attn = s.multiply(&attn, &blk.ls1).map_err(runtime)?;
            x = s.add(&x, &attn).map_err(runtime)?;

            let h2 = s
                .layer_norm(&x, &blk.norm2_w, &blk.norm2_b, self.eps)
                .map_err(runtime)?;
            let g = blk.w1.run(s, &h2)?;
            let sig_g = s.sigmoid(&g).map_err(runtime)?;
            let silu_g = s.multiply(&g, &sig_g).map_err(runtime)?;
            let up = blk.w2.run(s, &h2)?;
            let prod = s.multiply(&silu_g, &up).map_err(runtime)?;
            let mlp = blk.w3.run(s, &prod)?;
            let mlp = s.multiply(&mlp, &blk.ls2).map_err(runtime)?;
            x = s.add(&x, &mlp).map_err(runtime)?;
        }

        let normed = s
            .layer_norm(&x, &self.norm_w, &self.norm_b, self.eps)
            .map_err(runtime)?;
        let patches = s
            .slice(&normed, &[0, self.prefix_len as i32, 0], &[1, total, d])
            .map_err(runtime)?;
        let out_f32 = s.astype(&patches, dtype::MLX_FLOAT32).map_err(runtime)?;
        s.reshape(&out_f32, &[1, self.grid_h as i32, self.grid_w as i32, d])
            .map_err(runtime)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![
            &self.patch_w_ohwi,
            &self.patch_b,
            &self.prefix,
            &self.rope_sin,
            &self.rope_cos,
            &self.norm_w,
            &self.norm_b,
        ];
        for b in &self.blocks {
            all.extend(b.arrays());
        }
        all
    }
}

#[derive(Debug)]
struct CameraEncoderMlx {
    /// `[D + 99, D]` transposed 1x1 conv weight
    conv_w_t: Array,
    norm_w: Array,
    norm_b: Array,
}

impl CameraEncoderMlx {
    fn load(s: &Stream, tensors: &mut BTreeMap<String, Array>, prefix: &str, embed_dim: usize) -> Result<Self> {
        let dt = dtype::MLX_FLOAT32;
        let cw = take_tensor(
            tensors,
            &format!("{prefix}.conv.weight"),
            &[embed_dim as i32, (embed_dim + 99) as i32, 1, 1],
        )?;
        let cw = s
            .reshape(&cw, &[embed_dim as i32, (embed_dim + 99) as i32])
            .map_err(runtime)?;
        let conv_w_t = s
            .astype(&s.transpose(&cw, &[1, 0]).map_err(runtime)?, dt)
            .map_err(runtime)?;
        let norm_w = s
            .astype(
                &take_tensor(tensors, &format!("{prefix}.norm.weight"), &[embed_dim as i32])?,
                dt,
            )
            .map_err(runtime)?;
        let norm_b = s
            .astype(
                &take_tensor(tensors, &format!("{prefix}.norm.bias"), &[embed_dim as i32])?,
                dt,
            )
            .map_err(runtime)?;
        Ok(Self {
            conv_w_t,
            norm_w,
            norm_b,
        })
    }

    /// `img_nhwc`: `[1, H, W, D]`, `ray_fourier_nhwc`: `[1, H, W, 99]` -> `[1, H, W, D]`.
    fn forward(&self, s: &Stream, img_nhwc: &Array, ray_fourier_nhwc: &Array) -> Result<Array> {
        let z = s.concatenate(&[img_nhwc, ray_fourier_nhwc], 3).map_err(runtime)?;
        let z = s.matmul(&z, &self.conv_w_t).map_err(runtime)?;
        s.layer_norm(&z, &self.norm_w, &self.norm_b, 1e-6).map_err(runtime)
    }

    fn arrays(&self) -> Vec<&Array> {
        vec![&self.conv_w_t, &self.norm_w, &self.norm_b]
    }
}

#[derive(Debug)]
struct DecoderAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    proj: Linear,
    heads: usize,
    head_dim: usize,
}

impl DecoderAttn {
    fn load(
        s: &Stream,
        tensors: &mut BTreeMap<String, Array>,
        prefix: &str,
        q_dim: usize,
        kv_dim: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let dt = dtype::MLX_FLOAT32;
        let inner = heads * head_dim;
        Ok(Self {
            q_proj: Linear::load(s, tensors, &format!("{prefix}.q_proj"), q_dim, inner, true, dt)?,
            k_proj: Linear::load(s, tensors, &format!("{prefix}.k_proj"), kv_dim, inner, true, dt)?,
            v_proj: Linear::load(s, tensors, &format!("{prefix}.v_proj"), kv_dim, inner, true, dt)?,
            proj: Linear::load(s, tensors, &format!("{prefix}.proj"), inner, q_dim, true, dt)?,
            heads,
            head_dim,
        })
    }

    fn run(&self, s: &Stream, q_in: &Array, k_in: &Array, v_in: &Array) -> Result<Array> {
        let nq = q_in.shape()[1];
        let nk = k_in.shape()[1];
        let h = self.heads as i32;
        let hd = self.head_dim as i32;
        let scale = (self.head_dim as f32).powf(-0.5);

        let q = self.q_proj.run(s, q_in)?;
        let q = s.reshape(&q, &[1, nq, h, hd]).map_err(runtime)?;
        let q = s.transpose(&q, &[0, 2, 1, 3]).map_err(runtime)?;

        let k = self.k_proj.run(s, k_in)?;
        let k = s.reshape(&k, &[1, nk, h, hd]).map_err(runtime)?;
        let k = s.transpose(&k, &[0, 2, 1, 3]).map_err(runtime)?;

        let v = self.v_proj.run(s, v_in)?;
        let v = s.reshape(&v, &[1, nk, h, hd]).map_err(runtime)?;
        let v = s.transpose(&v, &[0, 2, 1, 3]).map_err(runtime)?;

        let out = s.attention(&q, &k, &v, scale, Mask::All).map_err(runtime)?;
        let out = s.transpose(&out, &[0, 2, 1, 3]).map_err(runtime)?;
        let out = s.reshape(&out, &[1, nq, h * hd]).map_err(runtime)?;
        self.proj.run(s, &out)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.q_proj.arrays();
        all.extend(self.k_proj.arrays());
        all.extend(self.v_proj.arrays());
        all.extend(self.proj.arrays());
        all
    }
}

#[derive(Debug)]
struct DecoderLayer {
    ln1_w: Array,
    ln1_b: Array,
    self_attn: DecoderAttn,
    ln2_1_w: Array,
    ln2_1_b: Array,
    ln2_2_w: Array,
    ln2_2_b: Array,
    cross_attn: DecoderAttn,
    ln3_w: Array,
    ln3_b: Array,
    ffn: TwoLayerFfn,
    ln_pe_1_w: Array,
    ln_pe_1_b: Array,
    ln_pe_2_w: Array,
    ln_pe_2_b: Array,
}

impl DecoderLayer {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![
            &self.ln1_w,
            &self.ln1_b,
            &self.ln2_1_w,
            &self.ln2_1_b,
            &self.ln2_2_w,
            &self.ln2_2_b,
            &self.ln3_w,
            &self.ln3_b,
            &self.ln_pe_1_w,
            &self.ln_pe_1_b,
            &self.ln_pe_2_w,
            &self.ln_pe_2_b,
        ];
        all.extend(self.self_attn.arrays());
        all.extend(self.cross_attn.arrays());
        all.extend(self.ffn.arrays());
        all
    }
}

/// Complete decoder branch (either body or hand).
#[derive(Debug)]
struct DecoderBranch {
    enable_hand_model: bool,
    default_scale_factor: f32,
    eps: f32,
    ray_cond_emb: CameraEncoderMlx,
    /// `[1, Hp * Wp, embed_dim]`
    image_pe: Array,
    init_pose: Array,        // [1, 1, 519]
    init_pose_f32: Vec<f32>, // [519]
    init_camera: Array,      // [1, 1, 3]
    init_camera_f32: [f32; 3],
    init_to_token: Linear,
    prev_to_token: Linear,
    keypoint_embedding: Array,   // [1, 70, dec_dim]
    keypoint3d_embedding: Array, // [1, 70, dec_dim]
    keypoint_posemb_linear: TwoLayerFfn,
    keypoint_feat_linear: Linear,
    keypoint3d_posemb_linear: TwoLayerFfn,
    layers: Vec<DecoderLayer>,
    norm_final_w: Array,
    norm_final_b: Array,
    head_pose_proj: TwoLayerFfn,
    head_camera_proj: TwoLayerFfn,
}

impl DecoderBranch {
    #[allow(clippy::too_many_arguments)]
    fn load(
        s: &Stream,
        config: &Config,
        tensors: &mut BTreeMap<String, Array>,
        enable_hand_model: bool,
        image_pe: Array,
    ) -> Result<Self> {
        let dt = dtype::MLX_FLOAT32;
        let dec = &config.decoder;
        let d_img = config.backbone.embed_dim;
        let d_dec = dec.dim;
        let sfx = if enable_hand_model { "_hand" } else { "" };

        let ray_cond_emb = CameraEncoderMlx::load(s, tensors, &format!("ray_cond_emb{sfx}"), d_img)?;
        let init_pose_raw = take_tensor(tensors, &format!("init_pose{sfx}.weight"), &[1, NPOSE as i32])?;
        let init_pose_f32 = s.to_f32(&init_pose_raw).map_err(runtime)?;
        let init_pose = s
            .reshape(&s.astype(&init_pose_raw, dt).map_err(runtime)?, &[1, 1, NPOSE as i32])
            .map_err(runtime)?;

        let init_cam_raw = take_tensor(tensors, &format!("init_camera{sfx}.weight"), &[1, 3])?;
        let init_cam_v = s.to_f32(&init_cam_raw).map_err(runtime)?;
        let init_camera_f32 = [init_cam_v[0], init_cam_v[1], init_cam_v[2]];
        let init_camera = s
            .reshape(&s.astype(&init_cam_raw, dt).map_err(runtime)?, &[1, 1, 3])
            .map_err(runtime)?;

        let init_to_token = Linear::load(
            s,
            tensors,
            &format!("init_to_token_mhr{sfx}"),
            NPOSE + 3 + 3,
            d_dec,
            true,
            dt,
        )?;
        let prev_to_token = Linear::load(
            s,
            tensors,
            &format!("prev_to_token_mhr{sfx}"),
            NPOSE + 3,
            d_dec,
            true,
            dt,
        )?;

        let keypoint_embedding = s
            .reshape(
                &s.astype(
                    &take_tensor(
                        tensors,
                        &format!("keypoint_embedding{sfx}.weight"),
                        &[NUM_KEYPOINTS as i32, d_dec as i32],
                    )?,
                    dt,
                )
                .map_err(runtime)?,
                &[1, NUM_KEYPOINTS as i32, d_dec as i32],
            )
            .map_err(runtime)?;

        let keypoint3d_embedding = s
            .reshape(
                &s.astype(
                    &take_tensor(
                        tensors,
                        &format!("keypoint3d_embedding{sfx}.weight"),
                        &[NUM_KEYPOINTS as i32, d_dec as i32],
                    )?,
                    dt,
                )
                .map_err(runtime)?,
                &[1, NUM_KEYPOINTS as i32, d_dec as i32],
            )
            .map_err(runtime)?;

        let keypoint_posemb_linear =
            TwoLayerFfn::load(s, tensors, &format!("keypoint_posemb_linear{sfx}"), 2, d_dec, d_dec, dt)?;
        let keypoint_feat_linear = Linear::load(
            s,
            tensors,
            &format!("keypoint_feat_linear{sfx}"),
            d_img,
            d_dec,
            true,
            dt,
        )?;
        let keypoint3d_posemb_linear = TwoLayerFfn::load(
            s,
            tensors,
            &format!("keypoint3d_posemb_linear{sfx}"),
            3,
            d_dec,
            d_dec,
            dt,
        )?;

        let dec_pfx = format!("decoder{sfx}");
        let mut layers = Vec::with_capacity(dec.depth);
        for i in 0..dec.depth {
            let lp = format!("{dec_pfx}.layers.{i}");
            let ln1_w = s
                .astype(&take_tensor(tensors, &format!("{lp}.ln1.weight"), &[d_dec as i32])?, dt)
                .map_err(runtime)?;
            let ln1_b = s
                .astype(&take_tensor(tensors, &format!("{lp}.ln1.bias"), &[d_dec as i32])?, dt)
                .map_err(runtime)?;
            let self_attn = DecoderAttn::load(
                s,
                tensors,
                &format!("{lp}.self_attn"),
                d_dec,
                d_dec,
                dec.heads,
                dec.head_dim,
            )?;
            let ln2_1_w = s
                .astype(
                    &take_tensor(tensors, &format!("{lp}.ln2_1.weight"), &[d_dec as i32])?,
                    dt,
                )
                .map_err(runtime)?;
            let ln2_1_b = s
                .astype(&take_tensor(tensors, &format!("{lp}.ln2_1.bias"), &[d_dec as i32])?, dt)
                .map_err(runtime)?;
            let ln2_2_w = s
                .astype(
                    &take_tensor(tensors, &format!("{lp}.ln2_2.weight"), &[d_img as i32])?,
                    dt,
                )
                .map_err(runtime)?;
            let ln2_2_b = s
                .astype(&take_tensor(tensors, &format!("{lp}.ln2_2.bias"), &[d_img as i32])?, dt)
                .map_err(runtime)?;
            let cross_attn = DecoderAttn::load(
                s,
                tensors,
                &format!("{lp}.cross_attn"),
                d_dec,
                d_img,
                dec.heads,
                dec.head_dim,
            )?;
            let ln3_w = s
                .astype(&take_tensor(tensors, &format!("{lp}.ln3.weight"), &[d_dec as i32])?, dt)
                .map_err(runtime)?;
            let ln3_b = s
                .astype(&take_tensor(tensors, &format!("{lp}.ln3.bias"), &[d_dec as i32])?, dt)
                .map_err(runtime)?;
            let ffn = TwoLayerFfn::load(s, tensors, &format!("{lp}.ffn"), d_dec, dec.mlp_dim, d_dec, dt)?;
            let ln_pe_1_w = s
                .astype(
                    &take_tensor(tensors, &format!("{lp}.ln_pe_1.weight"), &[d_dec as i32])?,
                    dt,
                )
                .map_err(runtime)?;
            let ln_pe_1_b = s
                .astype(
                    &take_tensor(tensors, &format!("{lp}.ln_pe_1.bias"), &[d_dec as i32])?,
                    dt,
                )
                .map_err(runtime)?;
            let ln_pe_2_w = s
                .astype(
                    &take_tensor(tensors, &format!("{lp}.ln_pe_2.weight"), &[d_img as i32])?,
                    dt,
                )
                .map_err(runtime)?;
            let ln_pe_2_b = s
                .astype(
                    &take_tensor(tensors, &format!("{lp}.ln_pe_2.bias"), &[d_img as i32])?,
                    dt,
                )
                .map_err(runtime)?;

            layers.push(DecoderLayer {
                ln1_w,
                ln1_b,
                self_attn,
                ln2_1_w,
                ln2_1_b,
                ln2_2_w,
                ln2_2_b,
                cross_attn,
                ln3_w,
                ln3_b,
                ffn,
                ln_pe_1_w,
                ln_pe_1_b,
                ln_pe_2_w,
                ln_pe_2_b,
            });
        }

        let norm_final_w = s
            .astype(
                &take_tensor(tensors, &format!("{dec_pfx}.norm_final.weight"), &[d_dec as i32])?,
                dt,
            )
            .map_err(runtime)?;
        let norm_final_b = s
            .astype(
                &take_tensor(tensors, &format!("{dec_pfx}.norm_final.bias"), &[d_dec as i32])?,
                dt,
            )
            .map_err(runtime)?;

        let head_pose_proj = TwoLayerFfn::load(s, tensors, &format!("head_pose{sfx}.proj"), d_dec, d_dec, NPOSE, dt)?;
        let head_camera_proj = TwoLayerFfn::load(s, tensors, &format!("head_camera{sfx}.proj"), d_dec, d_dec, 3, dt)?;

        let default_scale_factor = if enable_hand_model {
            config.camera_head.default_scale_factor_hand
        } else {
            config.camera_head.default_scale_factor_body
        };

        Ok(Self {
            enable_hand_model,
            default_scale_factor,
            eps: dec.layer_norm_eps,
            ray_cond_emb,
            image_pe,
            init_pose,
            init_pose_f32,
            init_camera,
            init_camera_f32,
            init_to_token,
            prev_to_token,
            keypoint_embedding,
            keypoint3d_embedding,
            keypoint_posemb_linear,
            keypoint_feat_linear,
            keypoint3d_posemb_linear,
            layers,
            norm_final_w,
            norm_final_b,
            head_pose_proj,
            head_camera_proj,
        })
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.ray_cond_emb.arrays();
        all.extend([
            &self.image_pe,
            &self.init_pose,
            &self.init_camera,
            &self.keypoint_embedding,
            &self.keypoint3d_embedding,
            &self.norm_final_w,
            &self.norm_final_b,
        ]);
        all.extend(self.init_to_token.arrays());
        all.extend(self.prev_to_token.arrays());
        all.extend(self.keypoint_posemb_linear.arrays());
        all.extend(self.keypoint_feat_linear.arrays());
        all.extend(self.keypoint3d_posemb_linear.arrays());
        for l in &self.layers {
            all.extend(l.arrays());
        }
        all.extend(self.head_pose_proj.arrays());
        all.extend(self.head_camera_proj.arrays());
        all
    }
}

/// Shared prompt encoder weights (CPU tables for sparse 1–4 point prompts + MLX projections).
#[derive(Debug)]
struct PromptEncoderState {
    embed_dim: usize,
    gaussian_matrix: Vec<f32>,       // [2 * (embed_dim / 2)]
    point_embeddings: Vec<Vec<f32>>, // 70 x [embed_dim]
    not_a_point_embed: Vec<f32>,     // [embed_dim]
    invalid_point_embed: Vec<f32>,   // [embed_dim]
    no_mask_embed: Array,            // [1, 1, 1, embed_dim]
    prompt_to_token: Linear,
    hand_box_embedding: Array, // [1, 2, dec_dim]
    bbox_embed: ThreeLayerMlp,
    hand_cls_embed: Linear,
}

impl PromptEncoderState {
    fn encode_points_mlx(&self, s: &Stream, keypoints: &[[f32; 3]]) -> Result<Array> {
        let n = keypoints.len();
        let d = self.embed_dim;
        let pts: Vec<[f32; 2]> = keypoints.iter().map(|k| [k[0], k[1]]).collect();
        let mut out = position_embedding_random_points(&pts, &self.gaussian_matrix, d / 2);
        for (i, kp) in keypoints.iter().enumerate() {
            let label = kp[2].round() as i32;
            let row = &mut out[i * d..(i + 1) * d];
            if label == -2 {
                row.copy_from_slice(&self.invalid_point_embed);
            } else if label == -1 {
                row.copy_from_slice(&self.not_a_point_embed);
            } else if label >= 0 && (label as usize) < self.point_embeddings.len() {
                let emb = &self.point_embeddings[label as usize];
                for (dst, &e) in row.iter_mut().zip(emb.iter()) {
                    *dst += e;
                }
            }
        }
        let arr = Array::from_f32(&out, &[1, n as i32, d as i32]);
        self.prompt_to_token.run(s, &arr)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![&self.no_mask_embed, &self.hand_box_embedding];
        all.extend(self.prompt_to_token.arrays());
        all.extend(self.bbox_embed.arrays());
        all.extend(self.hand_cls_embed.arrays());
        all
    }
}

/// Exact PyTorch `F.grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False)`
/// on an NHWC feature map `[H, W, C]` at normalized `[-1, 1]` `(x, y)` coordinates.
fn grid_sample_bilinear_nhwc(
    feat: &[f32],
    h: usize,
    w: usize,
    c: usize,
    coords_neg1_1: &[[f32; 2]],
    invalid_mask: &[bool],
) -> Vec<f32> {
    let mut out = vec![0.0f32; coords_neg1_1.len() * c];
    let hi = h as isize;
    let wi = w as isize;
    for (i, (&[gx, gy], &invalid)) in coords_neg1_1.iter().zip(invalid_mask.iter()).enumerate() {
        if invalid {
            continue;
        }
        let ix = ((gx + 1.0) * w as f32 - 1.0) * 0.5;
        let iy = ((gy + 1.0) * h as f32 - 1.0) * 0.5;
        let x0 = ix.floor() as isize;
        let y0 = iy.floor() as isize;
        let fx = ix - x0 as f32;
        let fy = iy - y0 as f32;

        let dst = &mut out[i * c..(i + 1) * c];
        let corners = [
            (y0, x0, (1.0 - fy) * (1.0 - fx)),
            (y0, x0 + 1, (1.0 - fy) * fx),
            (y0 + 1, x0, fy * (1.0 - fx)),
            (y0 + 1, x0 + 1, fy * fx),
        ];
        for (yy, xx, wt) in corners {
            if yy < 0 || yy >= hi || xx < 0 || xx >= wi || wt == 0.0 {
                continue;
            }
            let src_off = ((yy as usize) * w + (xx as usize)) * c;
            let src = &feat[src_off..src_off + c];
            for k in 0..c {
                dst[k] += wt * src[k];
            }
        }
    }
    out
}

/// Internal per-decoder pass output used for both `BodyOnly` and `Full` hand fusion.
#[derive(Debug, Clone)]
struct DecoderPassOutput {
    decoded: DecodedPose,
    pred_cam: [f32; 3],
    pred_cam_t: [f32; 3],
    focal_length: f32,
    model_params: [f32; 204],
    keypoints_3d: Vec<[f32; 3]>,
    keypoints_2d: Vec<[f32; 2]>,
    keypoints_2d_cropped: Vec<[f32; 2]>,
    joint_coords: Vec<[f32; 3]>,
    joint_global_rots: Vec<Mat3>,
    hand_boxes: [[f32; 4]; 2],
    hand_logits: [[f32; 2]; 2],
}

/// Intermediate tensors and single-pass stage timings exposed for local parity verification.
#[derive(Debug, Clone)]
pub struct DebugIntermediates {
    /// `[H, W, 3]` NHWC normalized input crop fed to the DINOv3 backbone.
    pub x_norm_nhwc: Vec<f32>,
    /// `[grid_h, grid_w, embed_dim]` NHWC backbone output before mask & ray conditioning.
    pub backbone_nhwc: Vec<f32>,
    /// `[grid_h, grid_w, embed_dim]` NHWC ray-conditioned features fed to the body decoder.
    pub ray_out_nhwc: Vec<f32>,
    /// Measured body-crop DINOv3 backbone time in milliseconds (1 crop).
    pub backbone_ms: f64,
    /// Measured body decoder (+ 6 intermediate subset MHR evaluations) time in milliseconds.
    pub decoder_ms: f64,
    /// Measured final full-LOD MHR mesh evaluation time in milliseconds.
    pub mhr_mesh_ms: f64,
}

/// SAM 3D Body estimator on macOS MLX paired with pure-Rust Apache-2.0 MHR evaluation.
#[derive(Debug)]
pub struct Sam3dBodyMlx {
    s: Stream,
    config: Config,
    dtype: Dtype,
    gelu: Function,
    backbone: Dinov3BackboneMlx,
    prompt_encoder: PromptEncoderState,
    body_decoder: DecoderBranch,
    hand_decoder: DecoderBranch,
    head_buffers: MhrHeadBuffers,
    mhr_lod1: MhrModel,
    mhr_out: Option<MhrModel>,
}

impl Sam3dBodyMlx {
    /// Load a converted local SAM 3D Body directory (`config.json` + `model.safetensors`) and
    /// official Apache-2.0 MHR v1.2.2 assets (`rig.npz`, `lod1.npz`, and `lod<output_lod>.npz`).
    ///
    /// `output_lod` controls the output mesh resolution (typically `1` for 18,439 vertices or `3`
    /// for 4,637 vertices). Internal keypoint regression always uses `lod1.npz` to match the
    /// checkpoint's `keypoint_mapping`.
    pub fn load(model_dir: &Path, mhr_assets_dir: &Path, output_lod: u8, device: Device, dtype: Dtype) -> Result<Self> {
        let config = Config::from_file(&model_dir.join("config.json"))?;
        let s = Stream::new(device);
        let tensors = s
            .load_safetensors(&model_dir.join("model.safetensors"))
            .map_err(runtime)?;
        let mhr_lod1 = MhrModel::load(mhr_assets_dir, 1)?;
        let mhr_out = if output_lod == 1 {
            None
        } else {
            Some(MhrModel::load(mhr_assets_dir, output_lod)?)
        };
        Self::from_tensors(config, tensors, mhr_lod1, mhr_out, device, dtype)
    }

    /// Construct an estimator directly from in-memory tensors and MHR models (useful for
    /// zero-file synthetic unit tests).
    pub fn from_tensors(
        config: Config,
        mut tensors: BTreeMap<String, Array>,
        mhr_lod1: MhrModel,
        mhr_out: Option<MhrModel>,
        device: Device,
        dtype_enum: Dtype,
    ) -> Result<Self> {
        config.validate()?;
        let s = Stream::new(device);
        let dt_f32 = dtype::MLX_FLOAT32;
        let gelu = compile_exact_gelu(device)?;

        let backbone = Dinov3BackboneMlx::load(&s, &config, &mut tensors, dtype_enum)?;

        let d_img = config.backbone.embed_dim;
        let d_dec = config.decoder.dim;
        let (grid_h, grid_w) = config.grid_size();

        let pe_gauss = take_f32_vec(
            &s,
            &mut tensors,
            "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
            &[2, (d_img / 2) as i32],
        )?;
        let hand_pe_gauss = take_f32_vec(
            &s,
            &mut tensors,
            "hand_pe_layer.positional_encoding_gaussian_matrix",
            &[2, (d_img / 2) as i32],
        )?;

        let body_pe_vec = position_embedding_random_grid(grid_h, grid_w, &pe_gauss, d_img / 2);
        let body_pe = Array::from_f32(&body_pe_vec, &[1, (grid_h * grid_w) as i32, d_img as i32]);
        let hand_pe_vec = position_embedding_random_grid(grid_h, grid_w, &hand_pe_gauss, d_img / 2);
        let hand_pe = Array::from_f32(&hand_pe_vec, &[1, (grid_h * grid_w) as i32, d_img as i32]);

        let mut point_embeddings = Vec::with_capacity(NUM_KEYPOINTS);
        for i in 0..NUM_KEYPOINTS {
            point_embeddings.push(take_f32_vec(
                &s,
                &mut tensors,
                &format!("prompt_encoder.point_embeddings.{i}.weight"),
                &[1, d_img as i32],
            )?);
        }
        let not_a_point_embed = take_f32_vec(
            &s,
            &mut tensors,
            "prompt_encoder.not_a_point_embed.weight",
            &[1, d_img as i32],
        )?;
        let invalid_point_embed = take_f32_vec(
            &s,
            &mut tensors,
            "prompt_encoder.invalid_point_embed.weight",
            &[1, d_img as i32],
        )?;
        let no_mask_embed = s
            .reshape(
                &s.astype(
                    &take_tensor(&mut tensors, "prompt_encoder.no_mask_embed.weight", &[1, d_img as i32])?,
                    dt_f32,
                )
                .map_err(runtime)?,
                &[1, 1, 1, d_img as i32],
            )
            .map_err(runtime)?;

        let prompt_to_token = Linear::load(&s, &mut tensors, "prompt_to_token", d_img, d_dec, true, dt_f32)?;
        let hand_box_embedding = s
            .reshape(
                &s.astype(
                    &take_tensor(&mut tensors, "hand_box_embedding.weight", &[2, d_dec as i32])?,
                    dt_f32,
                )
                .map_err(runtime)?,
                &[1, 2, d_dec as i32],
            )
            .map_err(runtime)?;
        let bbox_embed = ThreeLayerMlp::load(&s, &mut tensors, "bbox_embed", d_dec, d_dec, 4, dt_f32)?;
        let hand_cls_embed = Linear::load(&s, &mut tensors, "hand_cls_embed", d_dec, 2, true, dt_f32)?;

        let prompt_encoder = PromptEncoderState {
            embed_dim: d_img,
            gaussian_matrix: pe_gauss,
            point_embeddings,
            not_a_point_embed,
            invalid_point_embed,
            no_mask_embed,
            prompt_to_token,
            hand_box_embedding,
            bbox_embed,
            hand_cls_embed,
        };

        let body_decoder = DecoderBranch::load(&s, &config, &mut tensors, false, body_pe)?;
        let hand_decoder = DecoderBranch::load(&s, &config, &mut tensors, true, hand_pe)?;

        // Load MHR head static buffers (shared between head_pose and head_pose_hand).
        let scale_mean_v = take_f32_vec(&s, &mut tensors, "head_pose.scale_mean", &[68])?;
        let mut scale_mean = [0.0f32; 68];
        scale_mean.copy_from_slice(&scale_mean_v);
        let scale_comps = take_f32_vec(&s, &mut tensors, "head_pose.scale_comps", &[28, 68])?;

        let hand_pose_mean_v = take_f32_vec(&s, &mut tensors, "head_pose.hand_pose_mean", &[54])?;
        let mut hand_pose_mean = [0.0f32; 54];
        hand_pose_mean.copy_from_slice(&hand_pose_mean_v);
        let hand_pose_comps = take_f32_vec(&s, &mut tensors, "head_pose.hand_pose_comps", &[54, 54])?;

        let hl_v = take_usize_vec(&s, &mut tensors, "head_pose.hand_joint_idxs_left", &[27])?;
        let hr_v = take_usize_vec(&s, &mut tensors, "head_pose.hand_joint_idxs_right", &[27])?;
        let mut hand_joint_idxs_left = [0usize; 27];
        let mut hand_joint_idxs_right = [0usize; 27];
        hand_joint_idxs_left.copy_from_slice(&hl_v);
        hand_joint_idxs_right.copy_from_slice(&hr_v);

        let num_joints = mhr_lod1.num_joints();
        let jr_flat = take_f32_vec(&s, &mut tensors, "head_pose.joint_rotation", &[num_joints as i32, 3, 3])?;
        let mut joint_rotation = Vec::with_capacity(num_joints);
        for j in 0..num_joints {
            let b = j * 9;
            joint_rotation.push([
                [jr_flat[b], jr_flat[b + 1], jr_flat[b + 2]],
                [jr_flat[b + 3], jr_flat[b + 4], jr_flat[b + 5]],
                [jr_flat[b + 6], jr_flat[b + 7], jr_flat[b + 8]],
            ]);
        }

        // Wrist-centric hand model transform buffers come from head_pose_hand.
        let rwc = take_f32_vec(&s, &mut tensors, "head_pose_hand.right_wrist_coords", &[3])?;
        let rc = take_f32_vec(&s, &mut tensors, "head_pose_hand.root_coords", &[3])?;
        let l2w = take_f32_vec(&s, &mut tensors, "head_pose_hand.local_to_world_wrist", &[3, 3])?;
        let nonhand_param_idxs = take_usize_vec(&s, &mut tensors, "head_pose_hand.nonhand_param_idxs", &[145])?;

        let num_verts = mhr_lod1.num_vertices();
        let kp_map = take_f32_vec(
            &s,
            &mut tensors,
            "head_pose.keypoint_mapping",
            &[NUM_KEYPOINTS as i32, (num_verts + num_joints) as i32],
        )?;
        let keypoint_regressor = KeypointRegressor::from_dense(&kp_map, NUM_KEYPOINTS, num_verts, num_joints)?;

        let head_buffers = MhrHeadBuffers {
            scale_mean,
            scale_comps,
            hand_pose_mean,
            hand_pose_comps,
            hand_joint_idxs_left,
            hand_joint_idxs_right,
            joint_rotation,
            right_wrist_coords: [rwc[0], rwc[1], rwc[2]],
            root_coords: [rc[0], rc[1], rc[2]],
            local_to_world_wrist: [
                [l2w[0], l2w[1], l2w[2]],
                [l2w[3], l2w[4], l2w[5]],
                [l2w[6], l2w[7], l2w[8]],
            ],
            nonhand_param_idxs,
            keypoint_regressor,
        };

        let model = Self {
            s,
            config,
            dtype: dtype_enum,
            gelu,
            backbone,
            prompt_encoder,
            body_decoder,
            hand_decoder,
            head_buffers,
            mhr_lod1,
            mhr_out,
        };

        // Materialize all static weights on the target device up front.
        let mut all_arrays = model.backbone.arrays();
        all_arrays.extend(model.prompt_encoder.arrays());
        all_arrays.extend(model.body_decoder.arrays());
        all_arrays.extend(model.hand_decoder.arrays());
        barz_mlx::eval(&all_arrays).map_err(runtime)?;

        Ok(model)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn output_mhr(&self) -> &MhrModel {
        self.mhr_out.as_ref().unwrap_or(&self.mhr_lod1)
    }

    /// Run backbone + mask + ray conditioning on a prepared crop.
    /// Returns `(bb_nhwc, ray_out_nhwc, ray_out_cpu_vec)`.
    fn encode_crop(
        &self,
        crop: &PreparedCrop,
        cam_int: CameraIntrinsics,
        branch: &DecoderBranch,
    ) -> Result<(Array, Array, Vec<f32>)> {
        let [w, h] = self.config.image_size;
        let (grid_h, grid_w) = self.config.grid_size();
        let crop_arr = Array::from_f32(&crop.crop_rgb_norm, &[1, h as i32, w as i32, 3]);
        let bb_nhwc = self.backbone.forward(&self.s, &crop_arr)?;
        let img_with_mask = self
            .s
            .add(&bb_nhwc, &self.prompt_encoder.no_mask_embed)
            .map_err(runtime)?;
        let ray_fourier = compute_ray_fourier_nhwc(crop.affine, cam_int, w, h, self.config.backbone.patch_size);
        let ray_arr = Array::from_f32(&ray_fourier, &[1, grid_h as i32, grid_w as i32, 99]);
        let ray_out = branch.ray_cond_emb.forward(&self.s, &img_with_mask, &ray_arr)?;
        let ray_out_cpu = self.s.to_f32(&ray_out).map_err(runtime)?;
        Ok((bb_nhwc, ray_out, ray_out_cpu))
    }

    /// Run a single promptable decoder pass (body or hand) on already ray-conditioned image
    /// embeddings.
    #[allow(clippy::too_many_arguments)]
    fn run_decoder(
        &self,
        branch: &DecoderBranch,
        ray_out_nhwc: &Array,
        ray_out_cpu: &[f32],
        crop: &PreparedCrop,
        cam_int: CameraIntrinsics,
        keypoints_prompt: &[[f32; 3]],
        prev_estimate_522: Option<&[f32]>,
    ) -> Result<DecoderPassOutput> {
        let s = &self.s;
        let (grid_h, grid_w) = self.config.grid_size();
        let d_img = self.config.backbone.embed_dim;
        let d_dec = self.config.decoder.dim as i32;

        let cliff = compute_cliff_condition(
            crop.bbox_center,
            crop.bbox_scale[0],
            crop.orig_size,
            cam_int,
            self.config.decoder.use_intrin_center,
        );
        let cliff_arr = Array::from_f32(&cliff, &[1, 1, 3]);
        let init_est = s
            .concatenate(&[&branch.init_pose, &branch.init_camera], 2)
            .map_err(runtime)?;
        let init_in = s.concatenate(&[&cliff_arr, &init_est], 2).map_err(runtime)?;
        let tok_init = branch.init_to_token.run(s, &init_in)?;

        let prev_est = match prev_estimate_522 {
            Some(v) => Array::from_f32(v, &[1, 1, (NPOSE + 3) as i32]),
            None => init_est,
        };
        let tok_prev = branch.prev_to_token.run(s, &prev_est)?;
        let tok_prompt = self.prompt_encoder.encode_points_mlx(s, keypoints_prompt)?;
        let n_prompt = keypoints_prompt.len() as i32;

        let mut token_embeddings = s
            .concatenate(
                &[
                    &tok_init,
                    &tok_prev,
                    &tok_prompt,
                    &self.prompt_encoder.hand_box_embedding,
                    &branch.keypoint_embedding,
                    &branch.keypoint3d_embedding,
                ],
                1,
            )
            .map_err(runtime)?;

        let hand_det_start = 2 + n_prompt;
        let kps2d_start = hand_det_start + 2;
        let kps3d_start = kps2d_start + NUM_KEYPOINTS as i32;

        let z1 = s.zeros(&[1, 1, d_dec], dtype::MLX_FLOAT32).map_err(runtime)?;
        let z_tail = s
            .zeros(&[1, 2 + 2 * NUM_KEYPOINTS as i32, d_dec], dtype::MLX_FLOAT32)
            .map_err(runtime)?;
        let mut token_augment = s
            .concatenate(&[&z1, &tok_prev, &tok_prompt, &z_tail], 1)
            .map_err(runtime)?;

        let ctx_flat = s
            .reshape(ray_out_nhwc, &[1, (grid_h * grid_w) as i32, d_img as i32])
            .map_err(runtime)?;

        let mut last_pass: Option<DecoderPassOutput> = None;
        let num_layers = branch.layers.len();

        for (layer_idx, layer) in branch.layers.iter().enumerate() {
            let x_pe = s
                .layer_norm(&token_augment, &layer.ln_pe_1_w, &layer.ln_pe_1_b, branch.eps)
                .map_err(runtime)?;
            let ctx_pe = s
                .layer_norm(&branch.image_pe, &layer.ln_pe_2_w, &layer.ln_pe_2_b, branch.eps)
                .map_err(runtime)?;

            // 1. Self-attention (skip_first_pe on layer 0).
            let x_n1 = s
                .layer_norm(&token_embeddings, &layer.ln1_w, &layer.ln1_b, branch.eps)
                .map_err(runtime)?;
            let qk_sa = if layer_idx == 0 {
                x_n1.clone()
            } else {
                s.add(&x_n1, &x_pe).map_err(runtime)?
            };
            let sa_out = layer.self_attn.run(s, &qk_sa, &qk_sa, &x_n1)?;
            token_embeddings = s.add(&token_embeddings, &sa_out).map_err(runtime)?;

            // 2. Cross-attention.
            let x_n2 = s
                .layer_norm(&token_embeddings, &layer.ln2_1_w, &layer.ln2_1_b, branch.eps)
                .map_err(runtime)?;
            let ctx_n2 = s
                .layer_norm(&ctx_flat, &layer.ln2_2_w, &layer.ln2_2_b, branch.eps)
                .map_err(runtime)?;
            let q_ca = s.add(&x_n2, &x_pe).map_err(runtime)?;
            let k_ca = s.add(&ctx_n2, &ctx_pe).map_err(runtime)?;
            let ca_out = layer.cross_attn.run(s, &q_ca, &k_ca, &ctx_n2)?;
            token_embeddings = s.add(&token_embeddings, &ca_out).map_err(runtime)?;

            // 3. GELU FFN.
            let x_n3 = s
                .layer_norm(&token_embeddings, &layer.ln3_w, &layer.ln3_b, branch.eps)
                .map_err(runtime)?;
            let ffn_out = layer.ffn.run_gelu(s, &self.gelu, &x_n3)?;
            token_embeddings = s.add(&token_embeddings, &ffn_out).map_err(runtime)?;

            // Intermediate or final pose/camera/keypoint prediction.
            let normed = s
                .layer_norm(
                    &token_embeddings,
                    &branch.norm_final_w,
                    &branch.norm_final_b,
                    branch.eps,
                )
                .map_err(runtime)?;
            let pose_tok = s
                .reshape(
                    &s.slice(&normed, &[0, 0, 0], &[1, 1, d_dec]).map_err(runtime)?,
                    &[1, d_dec],
                )
                .map_err(runtime)?;

            let pose_delta = branch.head_pose_proj.run_relu(s, &pose_tok)?;
            let cam_delta = branch.head_camera_proj.run_relu(s, &pose_tok)?;

            let (hand_boxes, hand_logits) = if layer_idx + 1 == num_layers {
                let h_tok = s
                    .slice(&normed, &[0, hand_det_start, 0], &[1, hand_det_start + 2, d_dec])
                    .map_err(runtime)?;
                let hb_raw = self.prompt_encoder.bbox_embed.run(s, &h_tok)?;
                let hb_sig = s.sigmoid(&hb_raw).map_err(runtime)?;
                let hl_raw = self.prompt_encoder.hand_cls_embed.run(s, &h_tok)?;
                barz_mlx::eval(&[&pose_delta, &cam_delta, &hb_sig, &hl_raw]).map_err(runtime)?;
                let hbv = s.to_f32(&hb_sig).map_err(runtime)?;
                let hlv = s.to_f32(&hl_raw).map_err(runtime)?;
                (
                    [[hbv[0], hbv[1], hbv[2], hbv[3]], [hbv[4], hbv[5], hbv[6], hbv[7]]],
                    [[hlv[0], hlv[1]], [hlv[2], hlv[3]]],
                )
            } else {
                barz_mlx::eval(&[&pose_delta, &cam_delta]).map_err(runtime)?;
                ([[0.0; 4]; 2], [[0.0; 2]; 2])
            };

            let mut pred_pose = s.to_f32(&pose_delta).map_err(runtime)?;
            for (p, &init) in pred_pose.iter_mut().zip(branch.init_pose_f32.iter()) {
                *p += init;
            }
            let cam_v = s.to_f32(&cam_delta).map_err(runtime)?;
            let pred_cam = [
                cam_v[0] + branch.init_camera_f32[0],
                cam_v[1] + branch.init_camera_f32[1],
                cam_v[2] + branch.init_camera_f32[2],
            ];

            let decoded = decode_raw_pose(&pred_pose)?;
            let model_params = self.head_buffers.build_model_params(
                decoded.global_rot_euler,
                &decoded.body_pose,
                &decoded.hand,
                &decoded.scale,
                branch.enable_hand_model,
            )?;
            let (kp3d, joint_coords, joint_global_rots) = self.head_buffers.evaluate_keypoints(
                &self.mhr_lod1,
                &model_params,
                &decoded.shape,
                branch.enable_hand_model,
            )?;
            let (kp2d, kp2d_depth, pred_cam_t) = perspective_projection_points(
                &kp3d,
                pred_cam,
                branch.default_scale_factor,
                crop.bbox_center,
                crop.bbox_scale[0],
                crop.orig_size,
                cam_int,
                self.config.decoder.use_intrin_center,
            );
            let kp2d_cropped = full_to_crop(&kp2d, crop.affine, crop.out_size);

            if layer_idx + 1 < num_layers {
                // Update 2D and 3D keypoint tokens for the next decoder layer.
                let mut invalid_mask = [false; NUM_KEYPOINTS];
                let mut kp2d_flat = Vec::with_capacity(NUM_KEYPOINTS * 2);
                let mut sample_pts = [[0.0f32; 2]; NUM_KEYPOINTS];
                let mut valid_f32 = [1.0f32; NUM_KEYPOINTS];
                for k in 0..NUM_KEYPOINTS {
                    let [cx, cy] = kp2d_cropped[k];
                    let x01 = cx + 0.5;
                    let y01 = cy + 0.5;
                    let inv = x01 < 0.0 || x01 > 1.0 || y01 < 0.0 || y01 > 1.0 || kp2d_depth[k] < 1e-5;
                    invalid_mask[k] = inv;
                    valid_f32[k] = if inv { 0.0 } else { 1.0 };
                    kp2d_flat.push(cx);
                    kp2d_flat.push(cy);
                    sample_pts[k] = [cx * 2.0, cy * 2.0];
                }

                let kp2d_arr = Array::from_f32(&kp2d_flat, &[1, NUM_KEYPOINTS as i32, 2]);
                let valid_arr = Array::from_f32(&valid_f32, &[1, NUM_KEYPOINTS as i32, 1]);
                let kp2d_pe = branch.keypoint_posemb_linear.run_relu(s, &kp2d_arr)?;
                let kp2d_pe = s.multiply(&kp2d_pe, &valid_arr).map_err(runtime)?;

                let sampled = grid_sample_bilinear_nhwc(ray_out_cpu, grid_h, grid_w, d_img, &sample_pts, &invalid_mask);
                let sampled_arr = Array::from_f32(&sampled, &[1, NUM_KEYPOINTS as i32, d_img as i32]);
                let kp2d_feat = branch.keypoint_feat_linear.run(s, &sampled_arr)?;

                // Pelvis-normalized 3D keypoints (left_hip = 9, right_hip = 10).
                let pelvis = [
                    (kp3d[9][0] + kp3d[10][0]) * 0.5,
                    (kp3d[9][1] + kp3d[10][1]) * 0.5,
                    (kp3d[9][2] + kp3d[10][2]) * 0.5,
                ];
                let mut kp3d_flat = Vec::with_capacity(NUM_KEYPOINTS * 3);
                for p in &kp3d {
                    kp3d_flat.push(p[0] - pelvis[0]);
                    kp3d_flat.push(p[1] - pelvis[1]);
                    kp3d_flat.push(p[2] - pelvis[2]);
                }
                let kp3d_arr = Array::from_f32(&kp3d_flat, &[1, NUM_KEYPOINTS as i32, 3]);
                let kp3d_pe = branch.keypoint3d_posemb_linear.run_relu(s, &kp3d_arr)?;

                // Add sampled 2D features to token_embeddings[kps2d_start..kps2d_start+70].
                let cur_kps2d = s
                    .slice(
                        &token_embeddings,
                        &[0, kps2d_start, 0],
                        &[1, kps2d_start + NUM_KEYPOINTS as i32, d_dec],
                    )
                    .map_err(runtime)?;
                let upd_kps2d = s.add(&cur_kps2d, &kp2d_feat).map_err(runtime)?;
                token_embeddings = s
                    .slice_update(
                        token_embeddings,
                        &upd_kps2d,
                        &[0, kps2d_start, 0],
                        &[1, kps2d_start + NUM_KEYPOINTS as i32, d_dec],
                    )
                    .map_err(runtime)?;

                // Replace 2D & 3D positional augmentations.
                token_augment = s
                    .slice_update(
                        token_augment,
                        &kp2d_pe,
                        &[0, kps2d_start, 0],
                        &[1, kps2d_start + NUM_KEYPOINTS as i32, d_dec],
                    )
                    .map_err(runtime)?;
                token_augment = s
                    .slice_update(
                        token_augment,
                        &kp3d_pe,
                        &[0, kps3d_start, 0],
                        &[1, kps3d_start + NUM_KEYPOINTS as i32, d_dec],
                    )
                    .map_err(runtime)?;
            } else {
                last_pass = Some(DecoderPassOutput {
                    decoded,
                    pred_cam,
                    pred_cam_t,
                    focal_length: cam_int.fx,
                    model_params,
                    keypoints_3d: kp3d,
                    keypoints_2d: kp2d,
                    keypoints_2d_cropped: kp2d_cropped,
                    joint_coords,
                    joint_global_rots,
                    hand_boxes,
                    hand_logits,
                });
            }
        }

        last_pass.ok_or_else(|| Error::Runtime("decoder produced no output".into()))
    }

    /// Run SAM 3D Body inference on a single person RGB8 image and bounding box.
    pub fn estimate(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        bbox: BBox,
        cam_int: Option<CameraIntrinsics>,
        mode: InferenceMode,
    ) -> Result<BodyEstimate> {
        let (est, _) = self.estimate_with_debug(rgb, width, height, bbox, cam_int, mode, false)?;
        Ok(est)
    }

    /// Same as [`Self::estimate`], optionally returning intermediate backbone and ray-conditioned
    /// tensors for local numerical parity verification.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_with_debug(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        bbox: BBox,
        cam_int: Option<CameraIntrinsics>,
        mode: InferenceMode,
        capture_debug: bool,
    ) -> Result<(BodyEstimate, Option<DebugIntermediates>)> {
        bbox.validate()?;
        let cam_int = match cam_int {
            Some(c) => {
                c.validate()?;
                c
            }
            None => CameraIntrinsics::default_for_image(width, height)?,
        };

        let body_crop = prepare_crop(
            rgb,
            width,
            height,
            bbox,
            1.25,
            self.config.image_size,
            self.config.image_mean,
            self.config.image_std,
        )?;
        let t_bb = std::time::Instant::now();
        let (bb_nhwc, body_ray_nhwc, body_ray_cpu) = self.encode_crop(&body_crop, cam_int, &self.body_decoder)?;
        let backbone_ms = t_bb.elapsed().as_secs_f64() * 1000.0;
        let backbone_nhwc = if capture_debug {
            Some(self.s.to_f32(&bb_nhwc).map_err(runtime)?)
        } else {
            None
        };

        let dummy_prompt = [[0.0f32, 0.0, -2.0]];
        let t_dec = std::time::Instant::now();
        let mut body_out = self.run_decoder(
            &self.body_decoder,
            &body_ray_nhwc,
            &body_ray_cpu,
            &body_crop,
            cam_int,
            &dummy_prompt,
            None,
        )?;
        let decoder_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        if mode == InferenceMode::Full {
            body_out = self.refine_full_with_hands(
                rgb,
                width,
                height,
                cam_int,
                &body_crop,
                &body_ray_nhwc,
                &body_ray_cpu,
                body_out,
            )?;
        }

        let mhr_out = self.output_mhr();
        let t_mesh = std::time::Instant::now();
        let vertices =
            self.head_buffers
                .evaluate_full_mesh(mhr_out, &body_out.model_params, &body_out.decoded.shape)?;
        let mhr_mesh_ms = t_mesh.elapsed().as_secs_f64() * 1000.0;

        let debug = backbone_nhwc.map(|backbone_nhwc| DebugIntermediates {
            x_norm_nhwc: body_crop.crop_rgb_norm.clone(),
            backbone_nhwc,
            ray_out_nhwc: body_ray_cpu.clone(),
            backbone_ms,
            decoder_ms,
            mhr_mesh_ms,
        });

        Ok((
            BodyEstimate {
                vertices,
                faces: mhr_out.faces().to_vec(),
                keypoints_3d: body_out.keypoints_3d,
                keypoints_2d: body_out.keypoints_2d,
                joint_coords: body_out.joint_coords,
                pred_cam: body_out.pred_cam,
                pred_cam_t: body_out.pred_cam_t,
                focal_length: body_out.focal_length,
                mhr_model_params: body_out.model_params.to_vec(),
                shape_params: body_out.decoded.shape.to_vec(),
                hand_boxes: body_out.hand_boxes,
                hand_logits: body_out.hand_logits,
            },
            debug,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_full_with_hands(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        cam_int: CameraIntrinsics,
        body_crop: &PreparedCrop,
        body_ray_nhwc: &Array,
        body_ray_cpu: &[f32],
        mut body_out: DecoderPassOutput,
    ) -> Result<DecoderPassOutput> {
        const THRESH_WRIST_ANGLE: f32 = 1.4;
        const HAND_BOX_SIZE_THRESH: f32 = 64.0;
        const HAND_KPS2D_THRESH: f32 = 0.5;
        const HAND_WRIST_KPS2D_THRESH: f32 = 0.25;

        let (left_xyxy, right_xyxy) =
            hand_boxes_crop_to_full(body_out.hand_boxes, body_crop.affine, self.config.image_size[0] as f32);

        let ori_local_wrist_rotmat = [
            euler_to_rotmat(
                "XZY",
                [
                    body_out.decoded.body_pose[41],
                    body_out.decoded.body_pose[43],
                    body_out.decoded.body_pose[42],
                ],
            ),
            euler_to_rotmat(
                "XZY",
                [
                    body_out.decoded.body_pose[31],
                    body_out.decoded.body_pose[33],
                    body_out.decoded.body_pose[32],
                ],
            ),
        ];

        let dummy_prompt = [[0.0f32, 0.0, -2.0]];

        // Step 2a: Left hand (horizontally flipped image & box).
        let flipped_rgb = flip_rgb_horizontal(rgb, width, height)?;
        let left_xyxy_flipped = flip_bbox_horizontal(left_xyxy, width);
        let mut lhand_crop = prepare_crop(
            &flipped_rgb,
            width,
            height,
            left_xyxy_flipped,
            0.9,
            self.config.image_size,
            self.config.image_mean,
            self.config.image_std,
        )?;
        let (_, lh_ray, lh_ray_cpu) = self.encode_crop(&lhand_crop, cam_int, &self.hand_decoder)?;
        let mut lhand_out = self.run_decoder(
            &self.hand_decoder,
            &lh_ray,
            &lh_ray_cpu,
            &lhand_crop,
            cam_int,
            &dummy_prompt,
            None,
        )?;

        // Unflip left hand scale, global wrist rotation, hand pose, and box center.
        let scale_r_mean = self.head_buffers.scale_mean[8];
        let scale_l_mean = self.head_buffers.scale_mean[9];
        let scale_r_std = self.head_buffers.scale_comps[8 * 68 + 8];
        let scale_l_std = self.head_buffers.scale_comps[9 * 68 + 9];
        lhand_out.decoded.scale[9] =
            ((scale_r_mean + scale_r_std * lhand_out.decoded.scale[8]) - scale_l_mean) / scale_l_std;
        let mut r42 = lhand_out.joint_global_rots[42];
        for c in 0..3 {
            r42[1][c] = -r42[1][c];
            r42[2][c] = -r42[2][c];
        }
        lhand_out.joint_global_rots[78] = r42;
        let rhand_slice: [f32; 54] = lhand_out.decoded.hand[54..108].try_into().unwrap();
        lhand_out.decoded.hand[0..54].copy_from_slice(&rhand_slice);
        lhand_crop.bbox_center[0] = width as f32 - lhand_crop.bbox_center[0] - 1.0;

        // Step 2b: Right hand.
        let rhand_crop = prepare_crop(
            rgb,
            width,
            height,
            right_xyxy,
            0.9,
            self.config.image_size,
            self.config.image_mean,
            self.config.image_std,
        )?;
        let (_, rh_ray, rh_ray_cpu) = self.encode_crop(&rhand_crop, cam_int, &self.hand_decoder)?;
        let rhand_out = self.run_decoder(
            &self.hand_decoder,
            &rh_ray,
            &rh_ray_cpu,
            &rhand_crop,
            cam_int,
            &dummy_prompt,
            None,
        )?;

        // Step 3: Four hand validity criteria (left = 0, right = 1).
        let pred_global_wrist_rotmat = [lhand_out.joint_global_rots[78], rhand_out.joint_global_rots[42]];
        let lowarm_idxs = [76usize, 40];
        let wrist_twist_idxs = [77usize, 41];

        let mut angle_valid = [false; 2];
        for side in 0..2 {
            let wrist_zero = mat3_mul(
                body_out.joint_global_rots[lowarm_idxs[side]],
                self.head_buffers.joint_rotation[wrist_twist_idxs[side]],
            );
            let fused_local = mat3_mul(mat3_transpose(wrist_zero), pred_global_wrist_rotmat[side]);
            let diff = rotation_angle_difference(ori_local_wrist_rotmat[side], fused_local);
            angle_valid[side] = diff < THRESH_WRIST_ANGLE;
        }

        let box_size_valid = [
            lhand_crop.bbox_scale[0] > HAND_BOX_SIZE_THRESH && lhand_crop.bbox_scale[1] > HAND_BOX_SIZE_THRESH,
            rhand_crop.bbox_scale[0] > HAND_BOX_SIZE_THRESH && rhand_crop.bbox_scale[1] > HAND_BOX_SIZE_THRESH,
        ];

        let max_abs_kp =
            |kps: &[[f32; 2]]| -> f32 { kps.iter().flat_map(|p| [p[0].abs(), p[1].abs()]).fold(0.0f32, f32::max) };
        let kps2d_valid = [
            max_abs_kp(&lhand_out.keypoints_2d_cropped) < HAND_KPS2D_THRESH,
            max_abs_kp(&rhand_out.keypoints_2d_cropped) < HAND_KPS2D_THRESH,
        ];

        // Criteria 4: 2D wrist distance (matches sam3d_body.py:1356-1361 denominator order).
        const KPS_RIGHT_WRIST: usize = 41;
        const KPS_LEFT_WRIST: usize = 62;
        let right_wrist_full = rhand_out.keypoints_2d[KPS_RIGHT_WRIST];
        let left_wrist_raw = lhand_out.keypoints_2d[KPS_RIGHT_WRIST];
        let left_wrist_full = [width as f32 - left_wrist_raw[0] - 1.0, left_wrist_raw[1]];
        let body_right_wrist = body_out.keypoints_2d[KPS_RIGHT_WRIST];
        let body_left_wrist = body_out.keypoints_2d[KPS_LEFT_WRIST];

        let right_dist = (right_wrist_full[0] - body_right_wrist[0]).hypot(right_wrist_full[1] - body_right_wrist[1])
            / lhand_crop.bbox_scale[0];
        let left_dist = (left_wrist_full[0] - body_left_wrist[0]).hypot(left_wrist_full[1] - body_left_wrist[1])
            / rhand_crop.bbox_scale[0];
        let wrist_dist_valid = [
            left_dist < HAND_WRIST_KPS2D_THRESH,
            right_dist < HAND_WRIST_KPS2D_THRESH,
        ];

        let hand_valid = [
            angle_valid[0] && box_size_valid[0] && kps2d_valid[0] && wrist_dist_valid[0],
            angle_valid[1] && box_size_valid[1] && kps2d_valid[1] && wrist_dist_valid[1],
        ];

        // Step 4: Keypoint-prompted body decoder refinement (reusing cached body_ray_nhwc).
        const KPS_RIGHT_ELBOW: usize = 8;
        const KPS_LEFT_ELBOW: usize = 7;
        let cand_full = [
            right_wrist_full,
            left_wrist_full,
            body_out.keypoints_2d[KPS_RIGHT_ELBOW],
            body_out.keypoints_2d[KPS_LEFT_ELBOW],
        ];
        let cand_labels = [
            KPS_RIGHT_WRIST as f32,
            KPS_LEFT_WRIST as f32,
            KPS_RIGHT_ELBOW as f32,
            KPS_LEFT_ELBOW as f32,
        ];
        let cand_valid_side = [hand_valid[1], hand_valid[0], hand_valid[1], hand_valid[0]];
        let cand_crop = full_to_crop(&cand_full, body_crop.affine, body_crop.out_size);
        let mut kp_prompts = Vec::new();
        for i in 0..4 {
            let [cx, cy] = cand_crop[i];
            if cand_valid_side[i] && cx > -0.5 && cx < 0.5 && cy > -0.5 && cy < 0.5 {
                kp_prompts.push([(cx + 0.5).clamp(0.0, 1.0), (cy + 0.5).clamp(0.0, 1.0), cand_labels[i]]);
            }
        }
        if !kp_prompts.is_empty() {
            let prev_est = body_out.decoded.prev_estimate_with_cam(body_out.pred_cam);
            body_out = self.run_decoder(
                &self.body_decoder,
                body_ray_nhwc,
                body_ray_cpu,
                body_crop,
                cam_int,
                &kp_prompts,
                Some(&prev_est),
            )?;
        }

        // Step 5: Tentatively drop in hand pose/scale/shape, run FK, and compute wrist IK.
        let mut updated_hand = [0.0f32; 108];
        updated_hand[0..54].copy_from_slice(&lhand_out.decoded.hand[0..54]);
        updated_hand[54..108].copy_from_slice(&rhand_out.decoded.hand[54..108]);

        let mut updated_scale = body_out.decoded.scale;
        updated_scale[9] = lhand_out.decoded.scale[9];
        updated_scale[8] = rhand_out.decoded.scale[8];
        for i in 18..28 {
            updated_scale[i] = (lhand_out.decoded.scale[i] + rhand_out.decoded.scale[i]) * 0.5;
        }

        let mut updated_shape = body_out.decoded.shape;
        for i in 40..45 {
            updated_shape[i] = (lhand_out.decoded.shape[i] + rhand_out.decoded.shape[i]) * 0.5;
        }

        let fk_params = self.head_buffers.build_model_params(
            body_out.decoded.global_rot_euler,
            &body_out.decoded.body_pose,
            &updated_hand,
            &updated_scale,
            false,
        )?;
        let (_, _, fk_joint_rots) =
            self.head_buffers
                .evaluate_keypoints(&self.mhr_lod1, &fk_params, &updated_shape, false)?;

        let mut final_valid = [false; 2];
        let mut wrist_xzy = [[0.0f32; 3]; 2];
        for side in 0..2 {
            let wrist_zero = mat3_mul(
                fk_joint_rots[lowarm_idxs[side]],
                self.head_buffers.joint_rotation[wrist_twist_idxs[side]],
            );
            let fused_local = mat3_mul(mat3_transpose(wrist_zero), pred_global_wrist_rotmat[side]);
            wrist_xzy[side] = fix_wrist_euler(rotmat_to_euler("XZY", fused_local));
            let diff = rotation_angle_difference(ori_local_wrist_rotmat[side], fused_local);
            final_valid[side] = diff < THRESH_WRIST_ANGLE && hand_valid[side];
        }

        if final_valid[0] {
            body_out.decoded.body_pose[41] = wrist_xzy[0][0];
            body_out.decoded.body_pose[43] = wrist_xzy[0][1];
            body_out.decoded.body_pose[42] = wrist_xzy[0][2];
            body_out.decoded.hand[0..54].copy_from_slice(&updated_hand[0..54]);
            body_out.decoded.scale[9] = updated_scale[9];
        }
        if final_valid[1] {
            body_out.decoded.body_pose[31] = wrist_xzy[1][0];
            body_out.decoded.body_pose[33] = wrist_xzy[1][1];
            body_out.decoded.body_pose[32] = wrist_xzy[1][2];
            body_out.decoded.hand[54..108].copy_from_slice(&updated_hand[54..108]);
            body_out.decoded.scale[8] = updated_scale[8];
        }

        let valid_count = (final_valid[0] as u8 + final_valid[1] as u8) as f32;
        if valid_count > 0.0 {
            let w0 = if final_valid[0] { 1.0 } else { 0.0 };
            let w1 = if final_valid[1] { 1.0 } else { 0.0 };
            let denom = valid_count + 1e-8;
            for i in 18..28 {
                body_out.decoded.scale[i] = (lhand_out.decoded.scale[i] * w0 + rhand_out.decoded.scale[i] * w1) / denom;
            }
            for i in 40..45 {
                body_out.decoded.shape[i] = (lhand_out.decoded.shape[i] * w0 + rhand_out.decoded.shape[i] * w1) / denom;
            }
        }

        // Step 6: Final MHR evaluation and 2D projection.
        body_out.model_params = self.head_buffers.build_model_params(
            body_out.decoded.global_rot_euler,
            &body_out.decoded.body_pose,
            &body_out.decoded.hand,
            &body_out.decoded.scale,
            false,
        )?;
        let (kp3d, joint_coords, joint_global_rots) = self.head_buffers.evaluate_keypoints(
            &self.mhr_lod1,
            &body_out.model_params,
            &body_out.decoded.shape,
            false,
        )?;
        body_out.keypoints_3d = kp3d;
        body_out.joint_coords = joint_coords;
        body_out.joint_global_rots = joint_global_rots;

        let half_w = width as f32 * 0.5;
        let half_h = height as f32 * 0.5;
        let f = body_out.focal_length;
        let ct = body_out.pred_cam_t;
        body_out.keypoints_2d = body_out
            .keypoints_3d
            .iter()
            .map(|p| {
                let x = p[0] + ct[0];
                let y = p[1] + ct[1];
                let z = p[2] + ct[2];
                [(f * x + half_w * z) / z, (f * y + half_h * z) / z]
            })
            .collect();

        Ok(body_out)
    }
}

fn hand_boxes_crop_to_full(hand_boxes: [[f32; 4]; 2], affine: [[f32; 3]; 2], img_size: f32) -> (BBox, BBox) {
    let a00 = affine[0][0];
    let tx = affine[0][2];
    let ty = affine[1][2];
    let convert = |hb: [f32; 4]| -> BBox {
        let cx_crop = hb[0] * img_size;
        let cy_crop = hb[1] * img_size;
        let s_crop = (hb[2] * img_size).max(hb[3] * img_size);
        let s_full = s_crop / a00;
        let cx = (cx_crop - tx) / a00;
        let cy = (cy_crop - ty) / a00;
        let half = s_full * 0.5;
        BBox {
            x1: cx - half,
            y1: cy - half,
            x2: cx + half,
            y2: cy + half,
        }
    };
    (convert(hand_boxes[0]), convert(hand_boxes[1]))
}

/// Silence unused constant warning when compiled in synthetic tests with smaller joint counts.
const _: usize = NUM_JOINTS;
