//! Native macOS MLX inference for Memor Stages 1–3 (`SceneMemory`, `GeometryDecoder`,
//! `TrackingDecoder`, and `GroundingDecoder`).
//!
//! Separately licensed for **noncommercial research only** (including outputs and results)
//! under Meta's FAIR Noncommercial Research License v1 and FAIR Acceptable Use Policy
//! (see `LICENSE` and `NOTICE` in this crate).

#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

use crate::{
    BertWordPieceTokenizer, CameraEncodingType, DecodeOptions, Error, GeometryPrediction, GroundingConfig,
    GroundingDecodeOptions, GroundingPrediction, MemorConfig, PointmapHeadKind, PosePrediction, Result, Rgb8,
    TrackCameraFrame, TrackConditioningCombine, TrackDecodeOptions, TrackFrameToken, TrackHeadConfig, TrackPrediction,
    TrackQuery, alibi_slopes, build_pose_prediction, normalize_f32_nchw_to_nhwc, normalize_pose_7d_f64,
    normalized_view_plane_uv, pose_matrix_to_7d, preprocess_rgb8_nhwc, rope_tables_2d, standardize_pose_7d,
    transform_points_se3, uniform_grid_indices, unpack_track_channels, valid_pointmap_mask,
};
use barz_mlx as mlx;
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MEMORY_ID: AtomicU64 = AtomicU64::new(1);

/// Compute dtype for 2D transformer / exporter projections on MLX.
///
/// Matches upstream `facebookresearch/memor`: residual streams, LayerNorms, QK-norms,
/// LayerScale, RoPE trigonometry, and all physical geometry heads (pose, scale, pointmap)
/// always execute in IEEE `Float32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// `bfloat16` compute (recommended default; matches upstream `torch.bfloat16`).
    BFloat16,
    /// Full `float32` compute.
    Float32,
}

impl Dtype {
    pub fn as_mlx(self) -> mlx::Dtype {
        match self {
            Self::BFloat16 => mlx::dtype::MLX_BFLOAT16,
            Self::Float32 => mlx::dtype::MLX_FLOAT32,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BFloat16 => "bf16",
            Self::Float32 => "f32",
        }
    }
}

fn map_mlx(e: mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

fn take_tensor(tensors: &mut BTreeMap<String, mlx::Array>, key: &str) -> Result<mlx::Array> {
    tensors
        .remove(key)
        .ok_or_else(|| Error::Config(format!("missing tensor {key:?}")))
}

fn take_optional_tensor(tensors: &mut BTreeMap<String, mlx::Array>, key: &str) -> Option<mlx::Array> {
    tensors.remove(key)
}

fn cast_eval(stream: &mlx::Stream, arr: mlx::Array, to: mlx::Dtype) -> Result<mlx::Array> {
    if arr.dtype() == to {
        return Ok(arr);
    }
    let out = stream.astype(&arr, to).map_err(map_mlx)?;
    out.eval().map_err(map_mlx)?;
    Ok(out)
}

fn take_f32(stream: &mlx::Stream, tensors: &mut BTreeMap<String, mlx::Array>, key: &str) -> Result<mlx::Array> {
    let arr = take_tensor(tensors, key)?;
    cast_eval(stream, arr, mlx::dtype::MLX_FLOAT32)
}

fn take_compute(
    stream: &mlx::Stream,
    tensors: &mut BTreeMap<String, mlx::Array>,
    key: &str,
    dtype: Dtype,
) -> Result<mlx::Array> {
    let arr = take_tensor(tensors, key)?;
    cast_eval(stream, arr, dtype.as_mlx())
}

fn take_optional_compute(
    stream: &mlx::Stream,
    tensors: &mut BTreeMap<String, mlx::Array>,
    key: &str,
    dtype: Dtype,
) -> Result<Option<mlx::Array>> {
    match take_optional_tensor(tensors, key) {
        None => Ok(None),
        Some(arr) => Ok(Some(cast_eval(stream, arr, dtype.as_mlx())?)),
    }
}

/// Linear layer storing pre-transposed weight `[in_dim, out_dim]` for direct `matmul(x, w_t)`.
struct Linear {
    w_t: mlx::Array,
    bias: Option<mlx::Array>,
    dtype: mlx::Dtype,
}

impl Linear {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        dtype: mlx::Dtype,
        require_bias: bool,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let w = take_tensor(tensors, &w_key)?;
        let w_cast = if w.dtype() == dtype {
            w
        } else {
            stream.astype(&w, dtype).map_err(map_mlx)?
        };
        let w_t = stream.transpose(&w_cast, &[1, 0]).map_err(map_mlx)?;
        w_t.eval().map_err(map_mlx)?;
        let bias = if require_bias {
            let b = take_tensor(tensors, &b_key)?;
            Some(cast_eval(stream, b, dtype)?)
        } else if let Some(b) = take_optional_tensor(tensors, &b_key) {
            Some(cast_eval(stream, b, dtype)?)
        } else {
            None
        };
        Ok(Self { w_t, bias, dtype })
    }

    fn forward(&self, stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
        let x_in = if x.dtype() == self.dtype {
            x.clone()
        } else {
            stream.astype(x, self.dtype).map_err(map_mlx)?
        };
        let y = stream.matmul(&x_in, &self.w_t).map_err(map_mlx)?;
        match &self.bias {
            Some(b) => stream.add(&y, b).map_err(map_mlx),
            None => Ok(y),
        }
    }
}

struct LayerNorm {
    weight: mlx::Array,
    bias: mlx::Array,
    eps: f32,
}

impl LayerNorm {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        eps: f32,
    ) -> Result<Self> {
        let weight = take_f32(stream, tensors, &format!("{prefix}.weight"))?;
        let bias = take_f32(stream, tensors, &format!("{prefix}.bias"))?;
        Ok(Self { weight, bias, eps })
    }

    fn forward_f32(&self, stream: &mlx::Stream, x_f32: &mlx::Array) -> Result<mlx::Array> {
        stream
            .layer_norm(x_f32, &self.weight, &self.bias, self.eps)
            .map_err(map_mlx)
    }
}

struct ZeroCenteredHeadwiseRmsNorm {
    /// Precomputed FP32 `(1.0 + weight)` gain of shape `[head_dim]`.
    gain_f32: mlx::Array,
    eps: f32,
}

impl ZeroCenteredHeadwiseRmsNorm {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        eps: f32,
    ) -> Result<Self> {
        let w = take_f32(stream, tensors, &format!("{prefix}.weight"))?;
        let one = mlx::Array::scalar(1.0);
        let gain_f32 = stream.add(&one, &w).map_err(map_mlx)?;
        gain_f32.eval().map_err(map_mlx)?;
        Ok(Self { gain_f32, eps })
    }

    fn forward(&self, stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
        let orig_dtype = x.dtype();
        let x_f32 = if orig_dtype == mlx::dtype::MLX_FLOAT32 {
            x.clone()
        } else {
            stream.astype(x, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
        };
        let normed = stream
            .rms_norm(&x_f32, Some(&self.gain_f32), self.eps)
            .map_err(map_mlx)?;
        if orig_dtype == mlx::dtype::MLX_FLOAT32 {
            Ok(normed)
        } else {
            stream.astype(&normed, orig_dtype).map_err(map_mlx)
        }
    }
}

struct SwiGlu {
    w12: Linear,
    w3: Linear,
    hidden_dim: i32,
}

impl SwiGlu {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        hidden_dim: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let w12 = Linear::from_tensors(stream, tensors, &format!("{prefix}.w12"), dtype.as_mlx(), true)?;
        let w3 = Linear::from_tensors(stream, tensors, &format!("{prefix}.w3"), dtype.as_mlx(), true)?;
        Ok(Self {
            w12,
            w3,
            hidden_dim: hidden_dim as i32,
        })
    }

    fn forward(&self, stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
        let gv = self.w12.forward(stream, x)?;
        let shape = gv.shape();
        let rank = shape.len();
        let mut start_g = vec![0; rank];
        let mut stop_g = shape.clone();
        stop_g[rank - 1] = self.hidden_dim;
        let mut start_v = vec![0; rank];
        start_v[rank - 1] = self.hidden_dim;
        let stop_v = shape;
        start_g[rank - 1] = 0;
        let gate = stream.slice(&gv, &start_g, &stop_g).map_err(map_mlx)?;
        let val = stream.slice(&gv, &start_v, &stop_v).map_err(map_mlx)?;
        let sig = stream.sigmoid(&gate).map_err(map_mlx)?;
        let silu = stream.multiply(&gate, &sig).map_err(map_mlx)?;
        let hidden = stream.multiply(&silu, &val).map_err(map_mlx)?;
        self.w3.forward(stream, &hidden)
    }
}

struct SelfAttentionBlock {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ls1: mlx::Array,
    norm2: LayerNorm,
    mlp: SwiGlu,
    ls2: mlx::Array,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl SelfAttentionBlock {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm1 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm1"), cfg.norm_eps)?;
        let qkv = Linear::from_tensors(
            stream,
            tensors,
            &format!("{prefix}.attn.qkv"),
            dtype.as_mlx(),
            cfg.qkv_bias,
        )?;
        let proj = Linear::from_tensors(stream, tensors, &format!("{prefix}.attn.proj"), dtype.as_mlx(), true)?;
        let ls1 = take_f32(stream, tensors, &format!("{prefix}.ls1.gamma"))?;
        let norm2 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm2"), cfg.norm_eps)?;
        let mlp = SwiGlu::from_tensors(stream, tensors, &format!("{prefix}.mlp"), cfg.mlp_hidden_dim, dtype)?;
        let ls2 = take_f32(stream, tensors, &format!("{prefix}.ls2.gamma"))?;
        let head_dim = cfg.head_dim() as i32;
        Ok(Self {
            norm1,
            qkv,
            proj,
            ls1,
            norm2,
            mlp,
            ls2,
            num_heads: cfg.num_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    /// Project Q, K, V in `[batch, seq, num_heads, head_dim]` from FP32 residual.
    fn project_qkv(
        &self,
        stream: &mlx::Stream,
        residual_f32: &mlx::Array,
        rope: Option<(&mlx::Array, &mlx::Array)>,
    ) -> Result<(mlx::Array, mlx::Array, mlx::Array)> {
        let shape = residual_f32.shape();
        let (batch, seq) = (shape[0], shape[1]);
        let ln1 = self.norm1.forward_f32(stream, residual_f32)?;
        let qkv = self.qkv.forward(stream, &ln1)?;
        let qkv = stream
            .reshape(&qkv, &[batch, seq, 3, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let mut q = stream
            .slice(&qkv, &[0, 0, 0, 0, 0], &[batch, seq, 1, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        q = stream
            .reshape(&q, &[batch, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let mut k = stream
            .slice(&qkv, &[0, 0, 1, 0, 0], &[batch, seq, 2, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        k = stream
            .reshape(&k, &[batch, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v = stream
            .slice(&qkv, &[0, 0, 2, 0, 0], &[batch, seq, 3, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v = stream
            .reshape(&v, &[batch, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        if let Some((cos, sin)) = rope {
            q = apply_rope_2d_bn_hd(stream, &q, cos, sin)?;
            k = apply_rope_2d_bn_hd(stream, &k, cos, sin)?;
        }
        Ok((q, k, v))
    }

    /// Finish block after attention: `proj -> ls1 -> residual += -> norm2 -> mlp -> ls2 -> residual +=`.
    /// `attended` has shape `[batch, seq, dim]`.
    fn finish(&self, stream: &mlx::Stream, residual_f32: &mlx::Array, attended: &mlx::Array) -> Result<mlx::Array> {
        let attn_out = self.proj.forward(stream, attended)?;
        let attn_f32 = stream.astype(&attn_out, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        let attn_scaled = stream.multiply(&attn_f32, &self.ls1).map_err(map_mlx)?;
        let res1 = stream.add(residual_f32, &attn_scaled).map_err(map_mlx)?;

        let ln2 = self.norm2.forward_f32(stream, &res1)?;
        let mlp_out = self.mlp.forward(stream, &ln2)?;
        let mlp_f32 = stream.astype(&mlp_out, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        let mlp_scaled = stream.multiply(&mlp_f32, &self.ls2).map_err(map_mlx)?;
        stream.add(&res1, &mlp_scaled).map_err(map_mlx)
    }

    fn forward_self_attn(
        &self,
        stream: &mlx::Stream,
        residual_f32: &mlx::Array,
        rope: Option<(&mlx::Array, &mlx::Array)>,
    ) -> Result<mlx::Array> {
        let shape = residual_f32.shape();
        let (batch, seq, dim) = (shape[0], shape[1], shape[2]);
        let (q, k, v) = self.project_qkv(stream, residual_f32, rope)?;
        let qt = stream.transpose(&q, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let kt = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let vt = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = stream
            .attention(&qt, &kt, &vt, self.scale, mlx::Mask::All)
            .map_err(map_mlx)?;
        let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = stream.reshape(&att, &[batch, seq, dim]).map_err(map_mlx)?;
        self.finish(stream, residual_f32, &att)
    }
}

/// Apply 2D axial RoPE in FP32 to `x` of shape `[batch, seq, heads, head_dim]`,
/// where `cos` and `sin` have shape `[1, seq, 1, head_dim / 2]` (or broadcastable along batch).
fn apply_rope_2d_bn_hd(stream: &mlx::Stream, x: &mlx::Array, cos: &mlx::Array, sin: &mlx::Array) -> Result<mlx::Array> {
    let orig_dtype = x.dtype();
    let shape = x.shape();
    let (b, n, h, d) = (shape[0], shape[1], shape[2], shape[3]);
    let half = d / 2;
    let xf = if orig_dtype == mlx::dtype::MLX_FLOAT32 {
        x.clone()
    } else {
        stream.astype(x, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
    };
    let first = stream.slice(&xf, &[0, 0, 0, 0], &[b, n, h, half]).map_err(map_mlx)?;
    let second = stream.slice(&xf, &[0, 0, 0, half], &[b, n, h, d]).map_err(map_mlx)?;

    let f_cos = stream.multiply(&first, cos).map_err(map_mlx)?;
    let s_sin = stream.multiply(&second, sin).map_err(map_mlx)?;
    let out_first = stream.subtract(&f_cos, &s_sin).map_err(map_mlx)?;

    let f_sin = stream.multiply(&first, sin).map_err(map_mlx)?;
    let s_cos = stream.multiply(&second, cos).map_err(map_mlx)?;
    let out_second = stream.add(&f_sin, &s_cos).map_err(map_mlx)?;

    let rotated = stream.concatenate(&[&out_first, &out_second], 3).map_err(map_mlx)?;
    if orig_dtype == mlx::dtype::MLX_FLOAT32 {
        Ok(rotated)
    } else {
        stream.astype(&rotated, orig_dtype).map_err(map_mlx)
    }
}

fn build_rope_arrays(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    rope_base: f32,
    special_len: usize,
    specials_first: bool,
    repeat_views: usize,
) -> Result<(mlx::Array, mlx::Array)> {
    let tables = rope_tables_2d(grid_h, grid_w, head_dim, rope_base, special_len, specials_first)?;
    let total_tokens = tables.tokens_per_view * repeat_views;
    let mut cos_all = Vec::with_capacity(tables.cos.len() * repeat_views);
    let mut sin_all = Vec::with_capacity(tables.sin.len() * repeat_views);
    for _ in 0..repeat_views {
        cos_all.extend_from_slice(&tables.cos);
        sin_all.extend_from_slice(&tables.sin);
    }
    let shape = [1, total_tokens as i32, 1, tables.half_dim as i32];
    Ok((
        mlx::Array::from_f32(&cos_all, &shape),
        mlx::Array::from_f32(&sin_all, &shape),
    ))
}

struct DinoV3Encoder {
    /// Conv2d weight in MLX OHWI layout `[embed_dim, patch_size, patch_size, 3]` in compute dtype.
    patch_weight_ohwi: mlx::Array,
    patch_bias: mlx::Array,
    cls_token: mlx::Array,
    storage_tokens: Option<mlx::Array>,
    blocks: Vec<SelfAttentionBlock>,
    patch_size: i32,
    embed_dim: i32,
    num_storage_tokens: usize,
    head_dim: usize,
    rope_base: f32,
    dtype: Dtype,
}

impl DinoV3Encoder {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let w_oihw = take_tensor(tensors, "encoder.patch_embed.proj.weight")?;
        let w_ohwi = stream.transpose(&w_oihw, &[0, 2, 3, 1]).map_err(map_mlx)?;
        let patch_weight_ohwi = cast_eval(stream, w_ohwi, dtype.as_mlx())?;
        let patch_bias = take_compute(stream, tensors, "encoder.patch_embed.proj.bias", dtype)?;
        let cls_token = take_compute(stream, tensors, "encoder.cls_token", dtype)?;
        let storage_tokens = if cfg.num_storage_tokens > 0 {
            Some(take_compute(stream, tensors, "encoder.storage_tokens", dtype)?)
        } else {
            take_optional_tensor(tensors, "encoder.storage_tokens");
            None
        };
        take_optional_tensor(tensors, "encoder.rope_periods");

        let mut blocks = Vec::with_capacity(cfg.encoder_depth);
        for i in 0..cfg.encoder_depth {
            blocks.push(SelfAttentionBlock::from_tensors(
                stream,
                tensors,
                &format!("encoder.blocks.{i}"),
                cfg,
                dtype,
            )?);
        }

        Ok(Self {
            patch_weight_ohwi,
            patch_bias,
            cls_token,
            storage_tokens,
            blocks,
            patch_size: cfg.patch_size as i32,
            embed_dim: cfg.embed_dim as i32,
            num_storage_tokens: cfg.num_storage_tokens,
            head_dim: cfg.head_dim(),
            rope_base: cfg.rope_base,
            dtype,
        })
    }

    /// Encode normalized `[V, H, W, 3]` FP32 images into:
    /// - `patch_features`: FP32 `[V, H_p, W_p, C]` (NHWC)
    /// - `cls_tokens`: FP32 `[V, 1, C]`
    fn forward(&self, stream: &mlx::Stream, images_nhwc_f32: &mlx::Array) -> Result<(mlx::Array, mlx::Array)> {
        let shape = images_nhwc_f32.shape();
        let (v, h, w) = (shape[0], shape[1], shape[2]);
        let hp = (h / self.patch_size) as usize;
        let wp = (w / self.patch_size) as usize;
        let num_patches = (hp * wp) as i32;

        let x_in = if self.dtype == Dtype::Float32 {
            images_nhwc_f32.clone()
        } else {
            stream.astype(images_nhwc_f32, self.dtype.as_mlx()).map_err(map_mlx)?
        };
        let conv = stream
            .conv2d(
                &x_in,
                &self.patch_weight_ohwi,
                [self.patch_size, self.patch_size],
                [0, 0],
                [1, 1],
                1,
            )
            .map_err(map_mlx)?;
        let conv = stream.add(&conv, &self.patch_bias).map_err(map_mlx)?;
        let patch_tokens = stream
            .reshape(&conv, &[v, num_patches, self.embed_dim])
            .map_err(map_mlx)?;

        let cls = stream
            .broadcast_to(&self.cls_token, &[v, 1, self.embed_dim])
            .map_err(map_mlx)?;
        let tokens = match &self.storage_tokens {
            Some(st) => {
                let st_b = stream
                    .broadcast_to(st, &[v, self.num_storage_tokens as i32, self.embed_dim])
                    .map_err(map_mlx)?;
                stream.concatenate(&[&cls, &st_b, &patch_tokens], 1).map_err(map_mlx)?
            }
            None => stream.concatenate(&[&cls, &patch_tokens], 1).map_err(map_mlx)?,
        };

        let special_len = 1 + self.num_storage_tokens;
        let (cos, sin) = build_rope_arrays(hp, wp, self.head_dim, self.rope_base, special_len, true, 1)?;

        let mut residual = stream.astype(&tokens, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        for block in &self.blocks {
            residual = block.forward_self_attn(stream, &residual, Some((&cos, &sin)))?;
        }

        let total_seq = special_len as i32 + num_patches;
        let cls_out = stream
            .slice(&residual, &[0, 0, 0], &[v, 1, self.embed_dim])
            .map_err(map_mlx)?;
        let patches_out = stream
            .slice(&residual, &[0, special_len as i32, 0], &[v, total_seq, self.embed_dim])
            .map_err(map_mlx)?;
        let patches_nhwc = stream
            .reshape(&patches_out, &[v, hp as i32, wp as i32, self.embed_dim])
            .map_err(map_mlx)?;
        Ok((patches_nhwc, cls_out))
    }
}

/// Packed K-first AAT KV exporter owning `num_sites` (`consolidator_depth / 2`) independent
/// global-layer KV projections for causal streaming extension.
struct PackedKvExporter {
    /// Per-site transposed K projection weights `[C, C]` in compute dtype.
    k_w_t: Vec<mlx::Array>,
    /// Per-site transposed V projection weights `[C, C]` in compute dtype.
    v_w_t: Vec<mlx::Array>,
    k_bias: Option<Vec<mlx::Array>>,
    v_bias: Option<Vec<mlx::Array>>,
    /// Per-site LayerNorm affine weights `[C]` in FP32.
    gamma: Vec<mlx::Array>,
    /// Per-site LayerNorm affine biases `[C]` in FP32.
    beta: Vec<mlx::Array>,
    /// Unit FP32 weights/zeros for one shared standardization pass.
    ones_f32: mlx::Array,
    zeros_f32: mlx::Array,
    num_heads: i32,
    head_dim: i32,
    norm_eps: f32,
    rope_base: f32,
    dtype: Dtype,
}

impl PackedKvExporter {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let s = cfg.num_aat_kv_sites() as i32;
        let c = cfg.embed_dim as i32;
        let w = take_compute(stream, tensors, "consolidator.kv_exporter.weight", dtype)?;
        let w = stream.reshape(&w, &[2, s, c, c]).map_err(map_mlx)?;
        let b_opt = take_optional_compute(stream, tensors, "consolidator.kv_exporter.bias", dtype)?
            .map(|b| stream.reshape(&b, &[2, s, c]).map_err(map_mlx))
            .transpose()?;
        let nw = take_f32(stream, tensors, "consolidator.kv_exporter.norm_weight")?;
        let nw = stream.reshape(&nw, &[s, c]).map_err(map_mlx)?;
        let nb = take_f32(stream, tensors, "consolidator.kv_exporter.norm_bias")?;
        let nb = stream.reshape(&nb, &[s, c]).map_err(map_mlx)?;

        let mut k_w_t = Vec::with_capacity(s as usize);
        let mut v_w_t = Vec::with_capacity(s as usize);
        let mut k_bias_vec = b_opt.as_ref().map(|_| Vec::with_capacity(s as usize));
        let mut v_bias_vec = b_opt.as_ref().map(|_| Vec::with_capacity(s as usize));
        let mut gamma = Vec::with_capacity(s as usize);
        let mut beta = Vec::with_capacity(s as usize);

        for site in 0..s {
            let kw = stream
                .slice(&w, &[0, site, 0, 0], &[1, site + 1, c, c])
                .map_err(map_mlx)?;
            let kw = stream.reshape(&kw, &[c, c]).map_err(map_mlx)?;
            let kw_t = stream.transpose(&kw, &[1, 0]).map_err(map_mlx)?;
            kw_t.eval().map_err(map_mlx)?;
            k_w_t.push(kw_t);

            let vw = stream
                .slice(&w, &[1, site, 0, 0], &[2, site + 1, c, c])
                .map_err(map_mlx)?;
            let vw = stream.reshape(&vw, &[c, c]).map_err(map_mlx)?;
            let vw_t = stream.transpose(&vw, &[1, 0]).map_err(map_mlx)?;
            vw_t.eval().map_err(map_mlx)?;
            v_w_t.push(vw_t);

            if let Some(b) = &b_opt {
                let kb = stream.slice(b, &[0, site, 0], &[1, site + 1, c]).map_err(map_mlx)?;
                let kb = stream.reshape(&kb, &[c]).map_err(map_mlx)?;
                kb.eval().map_err(map_mlx)?;
                k_bias_vec.as_mut().unwrap().push(kb);

                let vb = stream.slice(b, &[1, site, 0], &[2, site + 1, c]).map_err(map_mlx)?;
                let vb = stream.reshape(&vb, &[c]).map_err(map_mlx)?;
                vb.eval().map_err(map_mlx)?;
                v_bias_vec.as_mut().unwrap().push(vb);
            }

            let g = stream.slice(&nw, &[site, 0], &[site + 1, c]).map_err(map_mlx)?;
            let g = stream.reshape(&g, &[c]).map_err(map_mlx)?;
            g.eval().map_err(map_mlx)?;
            gamma.push(g);

            let bt = stream.slice(&nb, &[site, 0], &[site + 1, c]).map_err(map_mlx)?;
            let bt = stream.reshape(&bt, &[c]).map_err(map_mlx)?;
            bt.eval().map_err(map_mlx)?;
            beta.push(bt);
        }

        let ones_f32 = mlx::Array::from_f32(&vec![1.0f32; cfg.embed_dim], &[c]);
        let zeros_f32 = mlx::Array::from_f32(&vec![0.0f32; cfg.embed_dim], &[c]);

        Ok(Self {
            k_w_t,
            v_w_t,
            k_bias: k_bias_vec,
            v_bias: v_bias_vec,
            gamma,
            beta,
            ones_f32,
            zeros_f32,
            num_heads: cfg.num_heads as i32,
            head_dim: cfg.head_dim() as i32,
            norm_eps: cfg.norm_eps,
            rope_base: cfg.rope_base,
            dtype,
        })
    }

    /// Export final FP32 AAT embeddings `[N, C]` into per-site `(keys, values)` each of
    /// shape `[1, num_heads, N, head_dim]` in compute dtype (with patch-first 2D RoPE on `K`).
    fn export(
        &self,
        stream: &mlx::Stream,
        embeddings_f32: &mlx::Array,
        patch_grid_hw: (usize, usize),
        tokens_per_view: usize,
    ) -> Result<(Vec<mlx::Array>, Vec<mlx::Array>)> {
        let n = embeddings_f32.shape()[0];
        let num_views = (n as usize) / tokens_per_view;
        let (cos, sin) = build_rope_arrays(
            patch_grid_hw.0,
            patch_grid_hw.1,
            self.head_dim as usize,
            self.rope_base,
            1,
            false,
            num_views,
        )?;
        let std_x = stream
            .layer_norm(embeddings_f32, &self.ones_f32, &self.zeros_f32, self.norm_eps)
            .map_err(map_mlx)?;

        let num_sites = self.k_w_t.len();
        let mut keys = Vec::with_capacity(num_sites);
        let mut values = Vec::with_capacity(num_sites);
        for site in 0..num_sites {
            let scaled = stream.multiply(&std_x, &self.gamma[site]).map_err(map_mlx)?;
            let operand = stream.add(&scaled, &self.beta[site]).map_err(map_mlx)?;
            let op_in = if self.dtype == Dtype::Float32 {
                operand
            } else {
                stream.astype(&operand, self.dtype.as_mlx()).map_err(map_mlx)?
            };

            let mut k = stream.matmul(&op_in, &self.k_w_t[site]).map_err(map_mlx)?;
            if let Some(kb) = &self.k_bias {
                k = stream.add(&k, &kb[site]).map_err(map_mlx)?;
            }
            k = stream
                .reshape(&k, &[1, n, self.num_heads, self.head_dim])
                .map_err(map_mlx)?;
            k = apply_rope_2d_bn_hd(stream, &k, &cos, &sin)?;
            let k_bhd = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;

            let mut v = stream.matmul(&op_in, &self.v_w_t[site]).map_err(map_mlx)?;
            if let Some(vb) = &self.v_bias {
                v = stream.add(&v, &vb[site]).map_err(map_mlx)?;
            }
            v = stream
                .reshape(&v, &[1, n, self.num_heads, self.head_dim])
                .map_err(map_mlx)?;
            let v_bhd = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;

            keys.push(k_bhd);
            values.push(v_bhd);
        }
        Ok((keys, values))
    }
}

struct SparseAat {
    blocks: Vec<SelfAttentionBlock>,
    kv_exporter: PackedKvExporter,
    embed_dim: i32,
    num_heads: i32,
    head_dim: i32,
    rope_base: f32,
}

impl SparseAat {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        take_optional_tensor(tensors, "consolidator.rope_periods");
        let mut blocks = Vec::with_capacity(cfg.consolidator_depth);
        for i in 0..cfg.consolidator_depth {
            blocks.push(SelfAttentionBlock::from_tensors(
                stream,
                tensors,
                &format!("consolidator.blocks.{i}"),
                cfg,
                dtype,
            )?);
        }
        let kv_exporter = PackedKvExporter::from_tensors(stream, tensors, cfg, dtype)?;
        Ok(Self {
            blocks,
            kv_exporter,
            embed_dim: cfg.embed_dim as i32,
            num_heads: cfg.num_heads as i32,
            head_dim: cfg.head_dim() as i32,
            rope_base: cfg.rope_base,
        })
    }

    /// Bidirectional consolidation over `[num_views, tokens_per_view, C]` (dense `< 32` views).
    /// Returns FP32 consolidated embeddings `[num_views * tokens_per_view, C]`.
    fn forward_bidirectional(
        &self,
        stream: &mlx::Stream,
        tokens: &mlx::Array,
        patch_grid_hw: (usize, usize),
        tokens_per_view: usize,
    ) -> Result<mlx::Array> {
        let shape = tokens.shape();
        let num_views = shape[0] as usize;
        let total_tokens = (num_views * tokens_per_view) as i32;
        let (cos, sin) = build_rope_arrays(
            patch_grid_hw.0,
            patch_grid_hw.1,
            self.head_dim as usize,
            self.rope_base,
            1,
            false,
            num_views,
        )?;
        let mut residual = stream.astype(tokens, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        residual = stream
            .reshape(&residual, &[1, total_tokens, self.embed_dim])
            .map_err(map_mlx)?;

        let tpv = tokens_per_view as i32;
        let nv = num_views as i32;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (q, k, v) = block.project_qkv(stream, &residual, Some((&cos, &sin)))?;
            let attended = if layer_idx % 2 == 0 {
                // Within-view dense self-attention.
                let ql = stream
                    .reshape(&q, &[nv, tpv, self.num_heads, self.head_dim])
                    .map_err(map_mlx)?;
                let kl = stream
                    .reshape(&k, &[nv, tpv, self.num_heads, self.head_dim])
                    .map_err(map_mlx)?;
                let vl = stream
                    .reshape(&v, &[nv, tpv, self.num_heads, self.head_dim])
                    .map_err(map_mlx)?;
                let qt = stream.transpose(&ql, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let kt = stream.transpose(&kl, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let vt = stream.transpose(&vl, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let att = stream
                    .attention(&qt, &kt, &vt, block.scale, mlx::Mask::All)
                    .map_err(map_mlx)?;
                let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
                stream
                    .reshape(&att, &[1, total_tokens, self.embed_dim])
                    .map_err(map_mlx)?
            } else {
                // Global cross-view dense attention.
                let qt = stream.transpose(&q, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let kt = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let vt = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let att = stream
                    .attention(&qt, &kt, &vt, block.scale, mlx::Mask::All)
                    .map_err(map_mlx)?;
                let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
                stream
                    .reshape(&att, &[1, total_tokens, self.embed_dim])
                    .map_err(map_mlx)?
            };
            residual = block.finish(stream, &residual, &attended)?;
        }

        stream
            .reshape(&residual, &[total_tokens, self.embed_dim])
            .map_err(map_mlx)
    }

    /// Causal group consolidation over `[G, tokens_per_view, C]` against historical per-site KV
    /// (`hist_k[site]`, `hist_v[site]` of shape `[1, H, N_hist, D]`).
    /// Returns FP32 consolidated embeddings `[G * tokens_per_view, C]`.
    fn forward_causal_group(
        &self,
        stream: &mlx::Stream,
        tokens: &mlx::Array,
        patch_grid_hw: (usize, usize),
        tokens_per_view: usize,
        hist_k: &[mlx::Array],
        hist_v: &[mlx::Array],
    ) -> Result<mlx::Array> {
        let shape = tokens.shape();
        let num_views = shape[0] as usize;
        let new_tokens = (num_views * tokens_per_view) as i32;
        let (cos, sin) = build_rope_arrays(
            patch_grid_hw.0,
            patch_grid_hw.1,
            self.head_dim as usize,
            self.rope_base,
            1,
            false,
            num_views,
        )?;
        let mut residual = stream.astype(tokens, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        residual = stream
            .reshape(&residual, &[1, new_tokens, self.embed_dim])
            .map_err(map_mlx)?;

        let tpv = tokens_per_view as i32;
        let nv = num_views as i32;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let (q, k, v) = block.project_qkv(stream, &residual, Some((&cos, &sin)))?;
            let attended = if layer_idx % 2 == 0 {
                let ql = stream
                    .reshape(&q, &[nv, tpv, self.num_heads, self.head_dim])
                    .map_err(map_mlx)?;
                let kl = stream
                    .reshape(&k, &[nv, tpv, self.num_heads, self.head_dim])
                    .map_err(map_mlx)?;
                let vl = stream
                    .reshape(&v, &[nv, tpv, self.num_heads, self.head_dim])
                    .map_err(map_mlx)?;
                let qt = stream.transpose(&ql, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let kt = stream.transpose(&kl, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let vt = stream.transpose(&vl, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let att = stream
                    .attention(&qt, &kt, &vt, block.scale, mlx::Mask::All)
                    .map_err(map_mlx)?;
                let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
                stream
                    .reshape(&att, &[1, new_tokens, self.embed_dim])
                    .map_err(map_mlx)?
            } else {
                let site = layer_idx / 2;
                let qt = stream.transpose(&q, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let kt = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let vt = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;
                let all_k = stream.concatenate(&[&hist_k[site], &kt], 2).map_err(map_mlx)?;
                let all_v = stream.concatenate(&[&hist_v[site], &vt], 2).map_err(map_mlx)?;
                let att = stream
                    .attention(&qt, &all_k, &all_v, block.scale, mlx::Mask::All)
                    .map_err(map_mlx)?;
                let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
                stream
                    .reshape(&att, &[1, new_tokens, self.embed_dim])
                    .map_err(map_mlx)?
            };
            residual = block.finish(stream, &residual, &attended)?;
        }

        stream
            .reshape(&residual, &[new_tokens, self.embed_dim])
            .map_err(map_mlx)
    }
}

/// Memor SceneMemory builder (`DINOv3Encoder` + `SparseAAT`) on macOS MLX.
pub struct MemorMlx {
    config: MemorConfig,
    dtype: Dtype,
    stream: mlx::Stream,
    encoder: DinoV3Encoder,
    consolidator: SparseAat,
}

impl fmt::Debug for MemorMlx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemorMlx")
            .field("dtype", &self.dtype)
            .field("embed_dim", &self.config.embed_dim)
            .field("encoder_depth", &self.config.encoder_depth)
            .field("consolidator_depth", &self.config.consolidator_depth)
            .finish()
    }
}

impl MemorMlx {
    pub fn config(&self) -> &MemorConfig {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Load `encoder.*` and `consolidator.*` directly from a local `facebook/memor` directory
    /// containing `config.json` and `model.safetensors`.
    pub fn load(model_dir: &Path, dtype: Dtype) -> Result<Self> {
        let config = MemorConfig::from_json_file(&model_dir.join("config.json"))?;
        let weights_path = model_dir.join("model.safetensors");
        let stream = mlx::Stream::new(mlx::Device::Gpu);
        let mut tensors = stream.load_safetensors(&weights_path).map_err(map_mlx)?;
        tensors.retain(|k, _| k.starts_with("encoder.") || k.starts_with("consolidator."));
        Self::from_tensors(config, &mut tensors, dtype, mlx::Device::Gpu)
    }

    /// Construct from an in-memory tensor map (draining consumed `encoder.*`/`consolidator.*` keys).
    pub fn from_tensors(
        config: MemorConfig,
        tensors: &mut BTreeMap<String, mlx::Array>,
        dtype: Dtype,
        device: mlx::Device,
    ) -> Result<Self> {
        config.validate()?;
        let stream = mlx::Stream::new(device);
        let encoder = DinoV3Encoder::from_tensors(&stream, tensors, &config, dtype)?;
        let consolidator = SparseAat::from_tensors(&stream, tensors, &config, dtype)?;
        Ok(Self {
            config,
            dtype,
            stream,
            encoder,
            consolidator,
        })
    }

    /// Encode RGB8 views into `(patch_features_nhwc_f32 [V, H_p, W_p, C], cls_tokens_f32 [V, 1, C])`.
    pub fn encode_rgb8(&self, views: &[Rgb8<'_>]) -> Result<(mlx::Array, mlx::Array)> {
        let (nhwc, h, w) = preprocess_rgb8_nhwc(views, &self.config)?;
        let x = mlx::Array::from_f32(&nhwc, &[views.len() as i32, h as i32, w as i32, 3]);
        self.encoder.forward(&self.stream, &x)
    }

    /// Encode `[V, 3, H, W]` floating-point RGB images in `[0, 1]` into `(patch_features, cls_tokens)`.
    pub fn encode_f32_nchw(
        &self,
        nchw: &[f32],
        num_views: usize,
        height: usize,
        width: usize,
    ) -> Result<(mlx::Array, mlx::Array)> {
        let nhwc = normalize_f32_nchw_to_nhwc(nchw, num_views, height, width, &self.config)?;
        let x = mlx::Array::from_f32(&nhwc, &[num_views as i32, height as i32, width as i32, 3]);
        self.encoder.forward(&self.stream, &x)
    }

    /// Build a new `SceneMemoryMlx` via single-pass bidirectional consolidation (offline mode).
    ///
    /// Rejects `views.is_empty()` or `views.len() >= 32` before running the encoder.
    pub fn build_memory_rgb8(&self, views: &[Rgb8<'_>]) -> Result<SceneMemoryMlx> {
        self.config.validate_view_addition(0, views.len())?;
        let (nhwc, h, w) = preprocess_rgb8_nhwc(views, &self.config)?;
        let x = mlx::Array::from_f32(&nhwc, &[views.len() as i32, h as i32, w as i32, 3]);
        self.build_memory_from_normalized(&x, views.len(), h, w)
    }

    /// Build a new `SceneMemoryMlx` from `[V, 3, H, W]` float32 RGB images in `[0, 1]`.
    pub fn build_memory_f32_nchw(
        &self,
        nchw: &[f32],
        num_views: usize,
        height: usize,
        width: usize,
    ) -> Result<SceneMemoryMlx> {
        self.config.validate_view_addition(0, num_views)?;
        let nhwc = normalize_f32_nchw_to_nhwc(nchw, num_views, height, width, &self.config)?;
        let x = mlx::Array::from_f32(&nhwc, &[num_views as i32, height as i32, width as i32, 3]);
        self.build_memory_from_normalized(&x, num_views, height, width)
    }

    fn build_memory_from_normalized(
        &self,
        images_nhwc_f32: &mlx::Array,
        num_views: usize,
        height: usize,
        width: usize,
    ) -> Result<SceneMemoryMlx> {
        let hp = height / self.config.patch_size;
        let wp = width / self.config.patch_size;
        let tpv = hp * wp + 1;
        let (patches_nhwc, cls_tok) = self.encoder.forward(&self.stream, images_nhwc_f32)?;
        let mem_tokens = self.pack_memory_tokens(&patches_nhwc, &cls_tok, num_views, hp * wp)?;
        let consolidated = self
            .consolidator
            .forward_bidirectional(&self.stream, &mem_tokens, (hp, wp), tpv)?;
        mlx::eval(&[&consolidated, &patches_nhwc, &cls_tok]).map_err(map_mlx)?;
        let cls_2d = self
            .stream
            .reshape(&cls_tok, &[num_views as i32, self.config.embed_dim as i32])
            .map_err(map_mlx)?;
        Ok(SceneMemoryMlx {
            id: NEXT_MEMORY_ID.fetch_add(1, Ordering::Relaxed),
            reset_count: 0,
            version: 0,
            num_views,
            image_hw: Some((height, width)),
            patch_grid_hw: Some((hp, wp)),
            tokens_per_view: tpv,
            embeddings_f32: Some(consolidated),
            query_features_nhwc: Some(patches_nhwc),
            cls_tokens_f32: Some(cls_2d),
            causal_aat_kv: None,
        })
    }

    /// Pack `[V, H_p, W_p, C]` patches + `[V, 1, C]` cls into patch-first `[V, H_p*W_p + 1, C]`
    /// rounded to `self.dtype` (matching upstream `_encode_memory_and_query_features`).
    fn pack_memory_tokens(
        &self,
        patches_nhwc: &mlx::Array,
        cls_tok: &mlx::Array,
        num_views: usize,
        num_patches: usize,
    ) -> Result<mlx::Array> {
        let c = self.config.embed_dim as i32;
        let patch_flat = self
            .stream
            .reshape(patches_nhwc, &[num_views as i32, num_patches as i32, c])
            .map_err(map_mlx)?;
        let patch_cast = self.stream.astype(&patch_flat, self.dtype.as_mlx()).map_err(map_mlx)?;
        let cls_cast = self.stream.astype(cls_tok, self.dtype.as_mlx()).map_err(map_mlx)?;
        self.stream.concatenate(&[&patch_cast, &cls_cast], 1).map_err(map_mlx)
    }

    /// Read consolidated AAT embeddings as flat host `Vec<f32>` (`[total_tokens, embed_dim]`).
    pub fn read_memory_embeddings_f32(&self, memory: &SceneMemoryMlx) -> Result<Vec<f32>> {
        let emb = memory
            .embeddings_f32
            .as_ref()
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        self.stream.to_f32(emb).map_err(map_mlx)
    }

    /// Read an `mlx::Array` to host `Vec<f32>`.
    pub fn to_f32(&self, arr: &mlx::Array) -> Result<Vec<f32>> {
        self.stream.to_f32(arr).map_err(map_mlx)
    }
}

struct CausalAatKv {
    keys: Vec<mlx::Array>,
    values: Vec<mlx::Array>,
}

/// Consolidated scene memory container holding raw FP32 AAT embeddings, archived encoder
/// patch features, and the lazily promoted 8-site causal AAT KV cache.
pub struct SceneMemoryMlx {
    id: u64,
    reset_count: u64,
    version: u64,
    num_views: usize,
    image_hw: Option<(usize, usize)>,
    patch_grid_hw: Option<(usize, usize)>,
    tokens_per_view: usize,
    /// Raw unstandardized FP32 AAT embeddings `[num_views * tokens_per_view, embed_dim]`.
    embeddings_f32: Option<mlx::Array>,
    /// Archived encoder patch features `[num_views, H_p, W_p, embed_dim]` (FP32, NHWC).
    query_features_nhwc: Option<mlx::Array>,
    /// Archived encoder CLS tokens `[num_views, embed_dim]` (FP32).
    cls_tokens_f32: Option<mlx::Array>,
    /// Lazy 8-site causal AAT KV cache, promoted on the first `extend()` call.
    causal_aat_kv: Option<CausalAatKv>,
}

impl fmt::Debug for SceneMemoryMlx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SceneMemoryMlx")
            .field("id", &self.id)
            .field("reset_count", &self.reset_count)
            .field("version", &self.version)
            .field("num_views", &self.num_views)
            .field("image_hw", &self.image_hw)
            .field("tokens_per_view", &self.tokens_per_view)
            .field("has_causal_cache", &self.causal_aat_kv.is_some())
            .finish()
    }
}

impl SceneMemoryMlx {
    /// Create an empty `SceneMemoryMlx` (populated by the first `extend_*` call).
    pub fn empty() -> Self {
        Self {
            id: NEXT_MEMORY_ID.fetch_add(1, Ordering::Relaxed),
            reset_count: 0,
            version: 0,
            num_views: 0,
            image_hw: None,
            patch_grid_hw: None,
            tokens_per_view: 0,
            embeddings_f32: None,
            query_features_nhwc: None,
            cls_tokens_f32: None,
            causal_aat_kv: None,
        }
    }

    pub fn num_views(&self) -> usize {
        self.num_views
    }

    pub fn total_memory_tokens(&self) -> usize {
        self.num_views * self.tokens_per_view
    }

    pub fn image_hw(&self) -> Option<(usize, usize)> {
        self.image_hw
    }

    pub fn patch_grid_hw(&self) -> Option<(usize, usize)> {
        self.patch_grid_hw
    }

    pub fn tokens_per_view(&self) -> usize {
        self.tokens_per_view
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn has_causal_cache(&self) -> bool {
        self.causal_aat_kv.is_some()
    }

    /// Clear all stored views, embeddings, archived encoder features, and causal AAT KV cache.
    ///
    /// Increments `reset_count` so any attached `GeometryDecoderMlx` drops its stale VCT bank
    /// on the next decode call.
    pub fn reset(&mut self) {
        self.reset_count += 1;
        self.version = 0;
        self.num_views = 0;
        self.image_hw = None;
        self.patch_grid_hw = None;
        self.tokens_per_view = 0;
        self.embeddings_f32 = None;
        self.query_features_nhwc = None;
        self.cls_tokens_f32 = None;
        self.causal_aat_kv = None;
    }

    /// Extend `SceneMemoryMlx` with a new causal group of RGB8 views (online mode).
    ///
    /// Validates `new_views` (non-empty, resolution matching existing memory, and cumulative
    /// count `< 32`) **before** any encoding or state mutation. If the memory is currently
    /// empty (e.g. after `reset()`), consolidates `new_views` as the initial bidirectional group.
    pub fn extend_rgb8(&mut self, model: &MemorMlx, new_views: &[Rgb8<'_>]) -> Result<()> {
        model.config.validate_view_addition(self.num_views, new_views.len())?;
        let (nhwc, h, w) = preprocess_rgb8_nhwc(new_views, &model.config)?;
        if let Some(expected_hw) = self.image_hw
            && expected_hw != (h, w)
        {
            return Err(Error::Input(format!(
                "extend() resolution ({h}, {w}) does not match SceneMemory resolution {expected_hw:?}"
            )));
        }
        let x = mlx::Array::from_f32(&nhwc, &[new_views.len() as i32, h as i32, w as i32, 3]);
        self.extend_from_normalized(model, &x, new_views.len(), h, w)
    }

    /// Extend `SceneMemoryMlx` with `[G, 3, H, W]` float32 RGB images in `[0, 1]`.
    ///
    /// Validates all preconditions (including cumulative `< 32` views and matching resolution)
    /// **before** any encoding or state mutation.
    pub fn extend_f32_nchw(
        &mut self,
        model: &MemorMlx,
        nchw: &[f32],
        num_new_views: usize,
        height: usize,
        width: usize,
    ) -> Result<()> {
        model.config.validate_view_addition(self.num_views, num_new_views)?;
        if let Some(expected_hw) = self.image_hw
            && expected_hw != (height, width)
        {
            return Err(Error::Input(format!(
                "extend() resolution ({height}, {width}) does not match SceneMemory resolution {expected_hw:?}"
            )));
        }
        let nhwc = normalize_f32_nchw_to_nhwc(nchw, num_new_views, height, width, &model.config)?;
        let x = mlx::Array::from_f32(&nhwc, &[num_new_views as i32, height as i32, width as i32, 3]);
        self.extend_from_normalized(model, &x, num_new_views, height, width)
    }

    fn extend_from_normalized(
        &mut self,
        model: &MemorMlx,
        images_nhwc_f32: &mlx::Array,
        num_new_views: usize,
        height: usize,
        width: usize,
    ) -> Result<()> {
        let hp = height / model.config.patch_size;
        let wp = width / model.config.patch_size;
        let tpv = hp * wp + 1;

        if self.num_views == 0 {
            let built = model.build_memory_from_normalized(images_nhwc_f32, num_new_views, height, width)?;
            self.num_views = built.num_views;
            self.image_hw = built.image_hw;
            self.patch_grid_hw = built.patch_grid_hw;
            self.tokens_per_view = built.tokens_per_view;
            self.embeddings_f32 = built.embeddings_f32;
            self.query_features_nhwc = built.query_features_nhwc;
            self.cls_tokens_f32 = built.cls_tokens_f32;
            self.causal_aat_kv = None;
            self.version += 1;
            return Ok(());
        }

        // Compute everything into locals first so any error leaves `self` completely untouched.
        let (new_patches_nhwc, new_cls_tok) = model.encoder.forward(&model.stream, images_nhwc_f32)?;
        let new_mem_tokens = model.pack_memory_tokens(&new_patches_nhwc, &new_cls_tok, num_new_views, hp * wp)?;

        // Lazily export historical 8-site AAT KV from retained initial FP32 embeddings if needed.
        let (hist_k, hist_v) = match &self.causal_aat_kv {
            Some(kv) => (kv.keys.clone(), kv.values.clone()),
            None => {
                let init_emb = self
                    .embeddings_f32
                    .as_ref()
                    .ok_or_else(|| Error::Runtime("missing initial AAT embeddings".into()))?;
                model
                    .consolidator
                    .kv_exporter
                    .export(&model.stream, init_emb, (hp, wp), tpv)?
            }
        };

        let new_emb =
            model
                .consolidator
                .forward_causal_group(&model.stream, &new_mem_tokens, (hp, wp), tpv, &hist_k, &hist_v)?;
        let (new_site_k, new_site_v) = model
            .consolidator
            .kv_exporter
            .export(&model.stream, &new_emb, (hp, wp), tpv)?;

        let mut merged_k = Vec::with_capacity(hist_k.len());
        let mut merged_v = Vec::with_capacity(hist_v.len());
        for site in 0..hist_k.len() {
            merged_k.push(
                model
                    .stream
                    .concatenate(&[&hist_k[site], &new_site_k[site]], 2)
                    .map_err(map_mlx)?,
            );
            merged_v.push(
                model
                    .stream
                    .concatenate(&[&hist_v[site], &new_site_v[site]], 2)
                    .map_err(map_mlx)?,
            );
        }

        let old_emb = self.embeddings_f32.as_ref().unwrap();
        let merged_emb = model.stream.concatenate(&[old_emb, &new_emb], 0).map_err(map_mlx)?;
        let old_q = self.query_features_nhwc.as_ref().unwrap();
        let merged_q = model
            .stream
            .concatenate(&[old_q, &new_patches_nhwc], 0)
            .map_err(map_mlx)?;
        let new_cls_2d = model
            .stream
            .reshape(&new_cls_tok, &[num_new_views as i32, model.config.embed_dim as i32])
            .map_err(map_mlx)?;
        let old_cls = self.cls_tokens_f32.as_ref().unwrap();
        let merged_cls = model.stream.concatenate(&[old_cls, &new_cls_2d], 0).map_err(map_mlx)?;

        let mut to_eval: Vec<&mlx::Array> = Vec::with_capacity(3 + 2 * merged_k.len());
        to_eval.push(&merged_emb);
        to_eval.push(&merged_q);
        to_eval.push(&merged_cls);
        for k in &merged_k {
            to_eval.push(k);
        }
        for v in &merged_v {
            to_eval.push(v);
        }
        mlx::eval(&to_eval).map_err(map_mlx)?;

        self.embeddings_f32 = Some(merged_emb);
        self.query_features_nhwc = Some(merged_q);
        self.cls_tokens_f32 = Some(merged_cls);
        self.causal_aat_kv = Some(CausalAatKv {
            keys: merged_k,
            values: merged_v,
        });
        self.num_views += num_new_views;
        self.version += 1;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// GeometryDecoder: VCTKVExporter, VCTBlock, PoseDecoder, ScaleDecoder, PointmapDecoder
// ---------------------------------------------------------------------------

struct VctKvExporter {
    norm_y: LayerNorm,
    projk: Linear,
    projv: Linear,
    k_norm: ZeroCenteredHeadwiseRmsNorm,
    num_heads: i32,
    head_dim: i32,
}

impl VctKvExporter {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm_y = LayerNorm::from_tensors(stream, tensors, "vct_kv_exporter.norm_y", cfg.norm_eps)?;
        let projk = Linear::from_tensors(stream, tensors, "vct_kv_exporter.projk", dtype.as_mlx(), cfg.qkv_bias)?;
        let projv = Linear::from_tensors(stream, tensors, "vct_kv_exporter.projv", dtype.as_mlx(), cfg.qkv_bias)?;
        let k_norm =
            ZeroCenteredHeadwiseRmsNorm::from_tensors(stream, tensors, "vct_kv_exporter.k_norm", cfg.qk_norm_eps)?;
        Ok(Self {
            norm_y,
            projk,
            projv,
            k_norm,
            num_heads: cfg.num_heads as i32,
            head_dim: cfg.head_dim() as i32,
        })
    }

    /// Project raw FP32 AAT embeddings `[N, C]` into `[1, H, N, D]` K and V in compute dtype.
    fn forward(&self, stream: &mlx::Stream, embeddings_f32: &mlx::Array) -> Result<(mlx::Array, mlx::Array)> {
        let n = embeddings_f32.shape()[0];
        let normed = self.norm_y.forward_f32(stream, embeddings_f32)?;
        let k = self.projk.forward(stream, &normed)?;
        let k = stream
            .reshape(&k, &[1, n, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let k = self.k_norm.forward(stream, &k)?;
        let k_bhd = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;

        let v = self.projv.forward(stream, &normed)?;
        let v = stream
            .reshape(&v, &[1, n, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v_bhd = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;
        Ok((k_bhd, v_bhd))
    }
}

struct CrossAttentionReader {
    projq: Linear,
    q_norm: Option<ZeroCenteredHeadwiseRmsNorm>,
    proj: Linear,
    num_heads: i32,
    head_dim: i32,
    dim: i32,
    scale: f32,
}

impl CrossAttentionReader {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        Self::from_tensors_dims(
            stream,
            tensors,
            prefix,
            cfg.embed_dim,
            cfg.num_heads,
            cfg.qkv_bias,
            true,
            cfg.qk_norm_eps,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_tensors_dims(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        dim: usize,
        num_heads: usize,
        qkv_bias: bool,
        qk_norm: bool,
        qk_norm_eps: f32,
        dtype: Dtype,
    ) -> Result<Self> {
        let projq = Linear::from_tensors(stream, tensors, &format!("{prefix}.projq"), dtype.as_mlx(), qkv_bias)?;
        let q_norm = if qk_norm {
            Some(ZeroCenteredHeadwiseRmsNorm::from_tensors(
                stream,
                tensors,
                &format!("{prefix}.q_norm"),
                qk_norm_eps,
            )?)
        } else {
            take_optional_tensor(tensors, &format!("{prefix}.q_norm.weight"));
            None
        };
        let proj = Linear::from_tensors(stream, tensors, &format!("{prefix}.proj"), dtype.as_mlx(), true)?;
        let head_dim = (dim / num_heads) as i32;
        Ok(Self {
            projq,
            q_norm,
            proj,
            num_heads: num_heads as i32,
            head_dim,
            dim: dim as i32,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn forward(
        &self,
        stream: &mlx::Stream,
        x: &mlx::Array,
        vct_k_bhd: &mlx::Array,
        vct_v_bhd: &mlx::Array,
    ) -> Result<mlx::Array> {
        let shape = x.shape();
        let (batch, num_q) = (shape[0], shape[1]);
        let total_q = batch * num_q;
        let q = self.projq.forward(stream, x)?;
        let mut q = stream
            .reshape(&q, &[1, total_q, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward(stream, &q)?;
        }
        let qt = stream.transpose(&q, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = stream
            .attention(&qt, vct_k_bhd, vct_v_bhd, self.scale, mlx::Mask::All)
            .map_err(map_mlx)?;
        let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = stream.reshape(&att, &[batch, num_q, self.dim]).map_err(map_mlx)?;
        self.proj.forward(stream, &att)
    }

    fn forward_with_kv_fn(
        &self,
        stream: &mlx::Stream,
        x: &mlx::Array,
        attend: impl FnOnce(&mlx::Array, f32) -> Result<mlx::Array>,
    ) -> Result<mlx::Array> {
        let shape = x.shape();
        let (batch, num_q) = (shape[0], shape[1]);
        let q = self.projq.forward(stream, x)?;
        let mut q = stream
            .reshape(&q, &[batch, num_q, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward(stream, &q)?;
        }
        let qt = stream.transpose(&q, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = attend(&qt, self.scale)?;
        let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = stream.reshape(&att, &[batch, num_q, self.dim]).map_err(map_mlx)?;
        self.proj.forward(stream, &att)
    }
}

struct VctSelfAttentionPart {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ls1: mlx::Array,
    num_heads: i32,
    head_dim: i32,
    dim: i32,
    scale: f32,
}

impl VctSelfAttentionPart {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm1 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm1"), cfg.norm_eps)?;
        let qkv = Linear::from_tensors(
            stream,
            tensors,
            &format!("{prefix}.attn.qkv"),
            dtype.as_mlx(),
            cfg.qkv_bias,
        )?;
        let proj = Linear::from_tensors(stream, tensors, &format!("{prefix}.attn.proj"), dtype.as_mlx(), true)?;
        let ls1 = take_f32(stream, tensors, &format!("{prefix}.ls1.gamma"))?;
        let head_dim = cfg.head_dim() as i32;
        Ok(Self {
            norm1,
            qkv,
            proj,
            ls1,
            num_heads: cfg.num_heads as i32,
            head_dim,
            dim: cfg.embed_dim as i32,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn forward(&self, stream: &mlx::Stream, residual_f32: &mlx::Array) -> Result<mlx::Array> {
        let shape = residual_f32.shape();
        let (batch, seq) = (shape[0], shape[1]);
        let ln1 = self.norm1.forward_f32(stream, residual_f32)?;
        let qkv = self.qkv.forward(stream, &ln1)?;
        let qkv = stream
            .reshape(&qkv, &[batch, seq, 3, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let q = stream
            .slice(&qkv, &[0, 0, 0, 0, 0], &[batch, seq, 1, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let q = stream
            .reshape(&q, &[batch, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let k = stream
            .slice(&qkv, &[0, 0, 1, 0, 0], &[batch, seq, 2, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let k = stream
            .reshape(&k, &[batch, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v = stream
            .slice(&qkv, &[0, 0, 2, 0, 0], &[batch, seq, 3, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v = stream
            .reshape(&v, &[batch, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let qt = stream.transpose(&q, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let kt = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let vt = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = stream
            .attention(&qt, &kt, &vt, self.scale, mlx::Mask::All)
            .map_err(map_mlx)?;
        let att = stream.transpose(&att, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let att = stream.reshape(&att, &[batch, seq, self.dim]).map_err(map_mlx)?;
        let out = self.proj.forward(stream, &att)?;
        let out_f32 = stream.astype(&out, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        let scaled = stream.multiply(&out_f32, &self.ls1).map_err(map_mlx)?;
        stream.add(residual_f32, &scaled).map_err(map_mlx)
    }
}

struct VctBlock {
    norm2: LayerNorm,
    cross_attn: CrossAttentionReader,
    ls2: mlx::Array,
    self_attn: Option<VctSelfAttentionPart>,
    norm3: LayerNorm,
    mlp: SwiGlu,
    ls3: mlx::Array,
}

impl VctBlock {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &MemorConfig,
        with_self_attention: bool,
        dtype: Dtype,
    ) -> Result<Self> {
        let self_attn = if with_self_attention {
            Some(VctSelfAttentionPart::from_tensors(stream, tensors, prefix, cfg, dtype)?)
        } else {
            None
        };
        let norm2 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm2"), cfg.norm_eps)?;
        let cross_attn =
            CrossAttentionReader::from_tensors(stream, tensors, &format!("{prefix}.cross_attn"), cfg, dtype)?;
        let ls2 = take_f32(stream, tensors, &format!("{prefix}.ls2.gamma"))?;
        let norm3 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm3"), cfg.norm_eps)?;
        let mlp = SwiGlu::from_tensors(stream, tensors, &format!("{prefix}.mlp"), cfg.mlp_hidden_dim, dtype)?;
        let ls3 = take_f32(stream, tensors, &format!("{prefix}.ls3.gamma"))?;
        Ok(Self {
            norm2,
            cross_attn,
            ls2,
            self_attn,
            norm3,
            mlp,
            ls3,
        })
    }

    fn from_tensors_grounding(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &GroundingConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm2 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm2"), cfg.norm_eps)?;
        let cross_attn = CrossAttentionReader::from_tensors_dims(
            stream,
            tensors,
            &format!("{prefix}.cross_attn"),
            cfg.dim,
            cfg.num_heads,
            cfg.qkv_bias,
            cfg.qk_norm,
            cfg.qk_norm_eps,
            dtype,
        )?;
        let ls2 = take_f32(stream, tensors, &format!("{prefix}.ls2.gamma"))?;
        let norm3 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm3"), cfg.norm_eps)?;
        let mlp = SwiGlu::from_tensors(stream, tensors, &format!("{prefix}.mlp"), cfg.mlp_hidden_dim, dtype)?;
        let ls3 = take_f32(stream, tensors, &format!("{prefix}.ls3.gamma"))?;
        Ok(Self {
            norm2,
            cross_attn,
            ls2,
            self_attn: None,
            norm3,
            mlp,
            ls3,
        })
    }

    fn forward(
        &self,
        stream: &mlx::Stream,
        x: &mlx::Array,
        vct_k_bhd: &mlx::Array,
        vct_v_bhd: &mlx::Array,
    ) -> Result<mlx::Array> {
        let mut residual = if x.dtype() == mlx::dtype::MLX_FLOAT32 {
            x.clone()
        } else {
            stream.astype(x, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
        };

        // 1. Cross-attention always runs first.
        let ln2 = self.norm2.forward_f32(stream, &residual)?;
        let cross = self.cross_attn.forward(stream, &ln2, vct_k_bhd, vct_v_bhd)?;
        let cross_f32 = stream.astype(&cross, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        let cross_scaled = stream.multiply(&cross_f32, &self.ls2).map_err(map_mlx)?;
        residual = stream.add(&residual, &cross_scaled).map_err(map_mlx)?;

        // 2. Optional self-attention (PoseDecoder).
        if let Some(sa) = &self.self_attn {
            residual = sa.forward(stream, &residual)?;
        }

        // 3. SwiGLU FFN.
        let ln3 = self.norm3.forward_f32(stream, &residual)?;
        let mlp_out = self.mlp.forward(stream, &ln3)?;
        let mlp_f32 = stream.astype(&mlp_out, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        let mlp_scaled = stream.multiply(&mlp_f32, &self.ls3).map_err(map_mlx)?;
        stream.add(&residual, &mlp_scaled).map_err(map_mlx)
    }

    fn forward_with_kv_fn(
        &self,
        stream: &mlx::Stream,
        x: &mlx::Array,
        attend: impl FnOnce(&mlx::Array, f32) -> Result<mlx::Array>,
    ) -> Result<mlx::Array> {
        let mut residual = if x.dtype() == mlx::dtype::MLX_FLOAT32 {
            x.clone()
        } else {
            stream.astype(x, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
        };

        let ln2 = self.norm2.forward_f32(stream, &residual)?;
        let cross = self.cross_attn.forward_with_kv_fn(stream, &ln2, attend)?;
        let cross_f32 = stream.astype(&cross, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        let cross_scaled = stream.multiply(&cross_f32, &self.ls2).map_err(map_mlx)?;
        residual = stream.add(&residual, &cross_scaled).map_err(map_mlx)?;

        if let Some(sa) = &self.self_attn {
            residual = sa.forward(stream, &residual)?;
        }

        let ln3 = self.norm3.forward_f32(stream, &residual)?;
        let mlp_out = self.mlp.forward(stream, &ln3)?;
        let mlp_f32 = stream.astype(&mlp_out, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?;
        let mlp_scaled = stream.multiply(&mlp_f32, &self.ls3).map_err(map_mlx)?;
        stream.add(&residual, &mlp_scaled).map_err(map_mlx)
    }
}

fn relu(stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
    let zero = mlx::Array::scalar(0.0);
    stream.maximum(x, &zero).map_err(map_mlx)
}

// ---------------------------------------------------------------------------
// MoGeV2ConvHead (DPT pointmap head in FP32)
// ---------------------------------------------------------------------------

struct Conv2dF32 {
    weight_ohwi: mlx::Array,
    bias: mlx::Array,
}

impl Conv2dF32 {
    fn from_tensors(stream: &mlx::Stream, tensors: &mut BTreeMap<String, mlx::Array>, prefix: &str) -> Result<Self> {
        let w_oihw = take_f32(stream, tensors, &format!("{prefix}.weight"))?;
        let weight_ohwi = stream.transpose(&w_oihw, &[0, 2, 3, 1]).map_err(map_mlx)?;
        weight_ohwi.eval().map_err(map_mlx)?;
        let bias = take_f32(stream, tensors, &format!("{prefix}.bias"))?;
        Ok(Self { weight_ohwi, bias })
    }

    fn forward_1x1(&self, stream: &mlx::Stream, x_nhwc: &mlx::Array) -> Result<mlx::Array> {
        let y = stream
            .conv2d(x_nhwc, &self.weight_ohwi, [1, 1], [0, 0], [1, 1], 1)
            .map_err(map_mlx)?;
        stream.add(&y, &self.bias).map_err(map_mlx)
    }

    fn forward_3x3_replicate(&self, stream: &mlx::Stream, x_nhwc: &mlx::Array) -> Result<mlx::Array> {
        let padded = replicate_pad_1_nhwc(stream, x_nhwc)?;
        let y = stream
            .conv2d(&padded, &self.weight_ohwi, [1, 1], [0, 0], [1, 1], 1)
            .map_err(map_mlx)?;
        stream.add(&y, &self.bias).map_err(map_mlx)
    }
}

fn replicate_pad_1_nhwc(stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
    let shape = x.shape();
    let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
    let top = stream.slice(x, &[0, 0, 0, 0], &[b, 1, w, c]).map_err(map_mlx)?;
    let bot = stream.slice(x, &[0, h - 1, 0, 0], &[b, h, w, c]).map_err(map_mlx)?;
    let pad_h = stream.concatenate(&[&top, x, &bot], 1).map_err(map_mlx)?;
    let h2 = h + 2;
    let left = stream.slice(&pad_h, &[0, 0, 0, 0], &[b, h2, 1, c]).map_err(map_mlx)?;
    let right = stream
        .slice(&pad_h, &[0, 0, w - 1, 0], &[b, h2, w, c])
        .map_err(map_mlx)?;
    stream.concatenate(&[&left, &pad_h, &right], 2).map_err(map_mlx)
}

/// Exact PyTorch `F.interpolate(..., mode="bilinear", align_corners=...)` on NHWC FP32 `[B, H, W, C]`.
fn bilinear_resize_nhwc(
    stream: &mlx::Stream,
    x: &mlx::Array,
    out_h: usize,
    out_w: usize,
    align_corners: bool,
) -> Result<mlx::Array> {
    let shape = x.shape();
    let in_h = shape[1] as usize;
    let in_w = shape[2] as usize;
    if in_h == out_h && in_w == out_w {
        return Ok(x.clone());
    }
    let build_1d = |in_len: usize, out_len: usize| -> (Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>) {
        let mut i0 = Vec::with_capacity(out_len);
        let mut i1 = Vec::with_capacity(out_len);
        let mut w0 = Vec::with_capacity(out_len);
        let mut w1 = Vec::with_capacity(out_len);
        let max_idx = (in_len - 1) as f32;
        for j in 0..out_len {
            let src = if align_corners {
                if out_len <= 1 || in_len <= 1 {
                    0.0f32
                } else {
                    (j as f32) * ((in_len - 1) as f32) / ((out_len - 1) as f32)
                }
            } else {
                (((j as f32) + 0.5) * (in_len as f32) / (out_len as f32) - 0.5).clamp(0.0, max_idx)
            };
            let lo = src.floor() as usize;
            let hi = (lo + 1).min(in_len - 1);
            let frac = src - (lo as f32);
            i0.push(lo as i32);
            i1.push(hi as i32);
            w0.push(1.0 - frac);
            w1.push(frac);
        }
        (i0, i1, w0, w1)
    };

    // Interpolate along H (axis 1).
    let (h_i0, h_i1, h_w0, h_w1) = build_1d(in_h, out_h);
    let h_i0_arr = mlx::Array::from_i32(&h_i0, &[out_h as i32]);
    let h_i1_arr = mlx::Array::from_i32(&h_i1, &[out_h as i32]);
    let h_w0_arr = mlx::Array::from_f32(&h_w0, &[1, out_h as i32, 1, 1]);
    let h_w1_arr = mlx::Array::from_f32(&h_w1, &[1, out_h as i32, 1, 1]);
    let t0 = stream.take(x, &h_i0_arr, 1).map_err(map_mlx)?;
    let t1 = stream.take(x, &h_i1_arr, 1).map_err(map_mlx)?;
    let p0 = stream.multiply(&t0, &h_w0_arr).map_err(map_mlx)?;
    let p1 = stream.multiply(&t1, &h_w1_arr).map_err(map_mlx)?;
    let y_h = stream.add(&p0, &p1).map_err(map_mlx)?;

    // Interpolate along W (axis 2).
    let (w_i0, w_i1, w_w0, w_w1) = build_1d(in_w, out_w);
    let w_i0_arr = mlx::Array::from_i32(&w_i0, &[out_w as i32]);
    let w_i1_arr = mlx::Array::from_i32(&w_i1, &[out_w as i32]);
    let w_w0_arr = mlx::Array::from_f32(&w_w0, &[1, 1, out_w as i32, 1]);
    let w_w1_arr = mlx::Array::from_f32(&w_w1, &[1, 1, out_w as i32, 1]);
    let s0 = stream.take(&y_h, &w_i0_arr, 2).map_err(map_mlx)?;
    let s1 = stream.take(&y_h, &w_i1_arr, 2).map_err(map_mlx)?;
    let q0 = stream.multiply(&s0, &w_w0_arr).map_err(map_mlx)?;
    let q1 = stream.multiply(&s1, &w_w1_arr).map_err(map_mlx)?;
    stream.add(&q0, &q1).map_err(map_mlx)
}

struct ResidualConvBlockF32 {
    conv1: Conv2dF32,
    conv2: Conv2dF32,
}

impl ResidualConvBlockF32 {
    fn from_tensors(stream: &mlx::Stream, tensors: &mut BTreeMap<String, mlx::Array>, prefix: &str) -> Result<Self> {
        let conv1 = Conv2dF32::from_tensors(stream, tensors, &format!("{prefix}.layers.2"))?;
        let conv2 = Conv2dF32::from_tensors(stream, tensors, &format!("{prefix}.layers.5"))?;
        Ok(Self { conv1, conv2 })
    }

    fn forward(&self, stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
        let y = relu(stream, x)?;
        let y = self.conv1.forward_3x3_replicate(stream, &y)?;
        let y = relu(stream, &y)?;
        let y = self.conv2.forward_3x3_replicate(stream, &y)?;
        stream.add(x, &y).map_err(map_mlx)
    }
}

enum ResamplerF32 {
    ConvTranspose {
        /// MLX OHWI weight = PyTorch IOHW permuted `[1, 2, 3, 0]`.
        deconv_w_ohwi: mlx::Array,
        deconv_bias: mlx::Array,
        conv: Conv2dF32,
    },
    Bilinear {
        conv: Conv2dF32,
    },
}

impl ResamplerF32 {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        is_bilinear: bool,
    ) -> Result<Self> {
        let conv = Conv2dF32::from_tensors(stream, tensors, &format!("{prefix}.1"))?;
        if is_bilinear {
            Ok(Self::Bilinear { conv })
        } else {
            let w_iohw = take_f32(stream, tensors, &format!("{prefix}.0.weight"))?;
            let deconv_w_ohwi = stream.transpose(&w_iohw, &[1, 2, 3, 0]).map_err(map_mlx)?;
            deconv_w_ohwi.eval().map_err(map_mlx)?;
            let deconv_bias = take_f32(stream, tensors, &format!("{prefix}.0.bias"))?;
            Ok(Self::ConvTranspose {
                deconv_w_ohwi,
                deconv_bias,
                conv,
            })
        }
    }

    fn forward(&self, stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
        let up = match self {
            Self::ConvTranspose {
                deconv_w_ohwi,
                deconv_bias,
                ..
            } => {
                let d = stream
                    .conv_transpose2d(x, deconv_w_ohwi, [2, 2], [0, 0])
                    .map_err(map_mlx)?;
                stream.add(&d, deconv_bias).map_err(map_mlx)?
            }
            Self::Bilinear { .. } => {
                let shape = x.shape();
                let out_h = (shape[1] as usize) * 2;
                let out_w = (shape[2] as usize) * 2;
                bilinear_resize_nhwc(stream, x, out_h, out_w, false)?
            }
        };
        match self {
            Self::ConvTranspose { conv, .. } | Self::Bilinear { conv } => conv.forward_3x3_replicate(stream, &up),
        }
    }
}

struct ConvStackF32 {
    input_blocks: Vec<Conv2dF32>,
    res_blocks: Vec<Vec<ResidualConvBlockF32>>,
    resamplers: Vec<ResamplerF32>,
    last_output_block: Option<Conv2dF32>,
}

impl ConvStackF32 {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        num_res_blocks: [usize; 5],
        has_last_output: bool,
    ) -> Result<Self> {
        let mut input_blocks = Vec::with_capacity(5);
        for i in 0..5 {
            input_blocks.push(Conv2dF32::from_tensors(
                stream,
                tensors,
                &format!("{prefix}.input_blocks.{i}"),
            )?);
        }
        let mut res_blocks = Vec::with_capacity(5);
        for (i, &count) in num_res_blocks.iter().enumerate() {
            let mut level = Vec::with_capacity(count);
            for j in 0..count {
                level.push(ResidualConvBlockF32::from_tensors(
                    stream,
                    tensors,
                    &format!("{prefix}.res_blocks.{i}.{j}"),
                )?);
            }
            res_blocks.push(level);
        }
        let mut resamplers = Vec::with_capacity(4);
        for i in 0..4 {
            resamplers.push(ResamplerF32::from_tensors(
                stream,
                tensors,
                &format!("{prefix}.resamplers.{i}"),
                i == 3,
            )?);
        }
        let last_output_block = if has_last_output {
            Some(Conv2dF32::from_tensors(
                stream,
                tensors,
                &format!("{prefix}.output_blocks.4"),
            )?)
        } else {
            None
        };
        Ok(Self {
            input_blocks,
            res_blocks,
            resamplers,
            last_output_block,
        })
    }

    fn forward_hidden(&self, stream: &mlx::Stream, inputs: &[mlx::Array]) -> Result<Vec<mlx::Array>> {
        let mut hidden = Vec::with_capacity(5);
        let mut x: Option<mlx::Array> = None;
        for i in 0..5 {
            let feat = self.input_blocks[i].forward_1x1(stream, &inputs[i])?;
            let mut cur = match x.take() {
                None => feat,
                Some(prev) => stream.add(&prev, &feat).map_err(map_mlx)?,
            };
            for rb in &self.res_blocks[i] {
                cur = rb.forward(stream, &cur)?;
            }
            hidden.push(cur.clone());
            if i < 4 {
                x = Some(self.resamplers[i].forward(stream, &cur)?);
            }
        }
        Ok(hidden)
    }

    fn forward_last_at_shape(
        &self,
        stream: &mlx::Stream,
        inputs: &[mlx::Array],
        target_hw: (usize, usize),
    ) -> Result<mlx::Array> {
        let hidden = self.forward_hidden(stream, inputs)?;
        let mut last = hidden.into_iter().last().unwrap();
        let sh = last.shape();
        if (sh[1] as usize, sh[2] as usize) != target_hw {
            last = bilinear_resize_nhwc(stream, &last, target_hw.0, target_hw.1, true)?;
        }
        let out_block = self
            .last_output_block
            .as_ref()
            .ok_or_else(|| Error::Runtime("ConvStack missing last output block".into()))?;
        out_block.forward_1x1(stream, &last)
    }
}

struct MoGeV2ConvHead {
    neck: ConvStackF32,
    points_head: ConvStackF32,
    patch_size: usize,
}

impl MoGeV2ConvHead {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        patch_size: usize,
    ) -> Result<Self> {
        let neck = ConvStackF32::from_tensors(stream, tensors, &format!("{prefix}.neck"), [0, 2, 2, 2, 0], false)?;
        let points_head = ConvStackF32::from_tensors(
            stream,
            tensors,
            &format!("{prefix}.sub_heads.points"),
            [0, 1, 1, 1, 0],
            true,
        )?;
        Ok(Self {
            neck,
            points_head,
            patch_size,
        })
    }

    /// Decode `[V, H_p, W_p, C]` FP32 features into `[V, H, W, 3]` FP32 camera-frame XYZ.
    fn forward(&self, stream: &mlx::Stream, base_nhwc_f32: &mlx::Array) -> Result<mlx::Array> {
        let shape = base_nhwc_f32.shape();
        let batch = shape[0];
        let base_h = shape[1] as usize;
        let base_w = shape[2] as usize;
        let target_h = base_h * self.patch_size;
        let target_w = base_w * self.patch_size;
        let aspect_ratio = (target_w as f32) / (target_h as f32);

        let mut neck_inputs = Vec::with_capacity(5);
        for level in 0..5usize {
            let scale = 1usize << level;
            let lw = base_w * scale;
            let lh = base_h * scale;
            let uv_vec = normalized_view_plane_uv(lw, lh, aspect_ratio)?;
            let uv = mlx::Array::from_f32(&uv_vec, &[1, lh as i32, lw as i32, 2]);
            let uv_b = stream
                .broadcast_to(&uv, &[batch, lh as i32, lw as i32, 2])
                .map_err(map_mlx)?;
            if level == 0 {
                let cat = stream.concatenate(&[base_nhwc_f32, &uv_b], 3).map_err(map_mlx)?;
                neck_inputs.push(cat);
            } else {
                neck_inputs.push(uv_b);
            }
        }
        let neck_features = self.neck.forward_hidden(stream, &neck_inputs)?;
        self.points_head
            .forward_last_at_shape(stream, &neck_features, (target_h, target_w))
    }
}

enum PointmapHead {
    Dpt(MoGeV2ConvHead),
    Linear { proj: Linear, patch_size: i32 },
}

struct PointmapDecoder {
    blocks: Vec<VctBlock>,
    norm: LayerNorm,
    head: PointmapHead,
    head_kind: PointmapHeadKind,
    embed_dim: i32,
}

impl PointmapDecoder {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        cfg: &MemorConfig,
        head_kind: PointmapHeadKind,
        dtype: Dtype,
    ) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.vct_depth);
        for i in 0..cfg.vct_depth {
            blocks.push(VctBlock::from_tensors(
                stream,
                tensors,
                &format!("pointmap_decoder.blocks.{i}"),
                cfg,
                false,
                dtype,
            )?);
        }
        let norm = LayerNorm::from_tensors(stream, tensors, "pointmap_decoder.norm", cfg.norm_eps)?;
        let head = match head_kind {
            PointmapHeadKind::Dpt => PointmapHead::Dpt(MoGeV2ConvHead::from_tensors(
                stream,
                tensors,
                "pointmap_decoder.head",
                cfg.patch_size,
            )?),
            PointmapHeadKind::Linear => {
                let prefix = if tensors.contains_key("pointmap_decoder.linear_head.weight") {
                    "pointmap_decoder.linear_head"
                } else {
                    "pointmap_decoder.head"
                };
                let proj = Linear::from_tensors(stream, tensors, prefix, mlx::dtype::MLX_FLOAT32, true)?;
                PointmapHead::Linear {
                    proj,
                    patch_size: cfg.patch_size as i32,
                }
            }
        };
        Ok(Self {
            blocks,
            norm,
            head,
            head_kind,
            embed_dim: cfg.embed_dim as i32,
        })
    }

    /// Decode `[V, H_p, W_p, C]` encoder patch features into `[V, H, W, 3]` FP32 camera-frame XYZ.
    fn forward(
        &self,
        stream: &mlx::Stream,
        patches_nhwc: &mlx::Array,
        vct_k_bhd: &mlx::Array,
        vct_v_bhd: &mlx::Array,
    ) -> Result<mlx::Array> {
        let sh = patches_nhwc.shape();
        let (v, hp, wp, c) = (sh[0], sh[1], sh[2], sh[3]);
        let mut tokens = stream.reshape(patches_nhwc, &[v, hp * wp, c]).map_err(map_mlx)?;
        for block in &self.blocks {
            tokens = block.forward(stream, &tokens, vct_k_bhd, vct_v_bhd)?;
        }
        let normed = self.norm.forward_f32(stream, &tokens)?;
        let grid_nhwc = stream.reshape(&normed, &[v, hp, wp, self.embed_dim]).map_err(map_mlx)?;
        match &self.head {
            PointmapHead::Dpt(moge) => moge.forward(stream, &grid_nhwc),
            PointmapHead::Linear { proj, patch_size } => {
                // Linear -> [V, H_p, W_p, 4 * P * P] -> pixel_shuffle (4, P, P) -> [V, H, W, 3].
                let p = *patch_size;
                let dec = proj.forward(stream, &grid_nhwc)?;
                let dec = stream.reshape(&dec, &[v, hp, wp, 4, p, p]).map_err(map_mlx)?;
                let dec = stream.transpose(&dec, &[0, 1, 4, 2, 5, 3]).map_err(map_mlx)?;
                let dec = stream.reshape(&dec, &[v, hp * p, wp * p, 4]).map_err(map_mlx)?;
                stream
                    .slice(&dec, &[0, 0, 0, 0], &[v, hp * p, wp * p, 3])
                    .map_err(map_mlx)
            }
        }
    }
}

struct PoseDecoder {
    blocks: Vec<VctBlock>,
    norm: LayerNorm,
    mlp_layers: Vec<Linear>,
    final_linear: Linear,
    query_downsample: usize,
    embed_dim: i32,
}

impl PoseDecoder {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.vct_depth);
        for i in 0..cfg.vct_depth {
            blocks.push(VctBlock::from_tensors(
                stream,
                tensors,
                &format!("pose_decoder.blocks.{i}"),
                cfg,
                true,
                dtype,
            )?);
        }
        let norm = LayerNorm::from_tensors(stream, tensors, "pose_decoder.norm", cfg.norm_eps)?;
        let mut mlp_layers = Vec::with_capacity(cfg.pose_head_num_mlp_layers);
        for k in 0..cfg.pose_head_num_mlp_layers {
            mlp_layers.push(Linear::from_tensors(
                stream,
                tensors,
                &format!("pose_decoder.camera_head.mlp.{}", 2 * k),
                mlx::dtype::MLX_FLOAT32,
                true,
            )?);
        }
        let final_linear = Linear::from_tensors(
            stream,
            tensors,
            &format!("pose_decoder.camera_head.mlp.{}", 2 * cfg.pose_head_num_mlp_layers),
            mlx::dtype::MLX_FLOAT32,
            true,
        )?;
        Ok(Self {
            blocks,
            norm,
            mlp_layers,
            final_linear,
            query_downsample: cfg.pose_query_downsample,
            embed_dim: cfg.embed_dim as i32,
        })
    }

    /// Decode `[V, H_p, W_p, C]` encoder patch features into FP64-normalized `[V][7]` poses.
    fn forward(
        &self,
        stream: &mlx::Stream,
        patches_nhwc: &mlx::Array,
        vct_k_bhd: &mlx::Array,
        vct_v_bhd: &mlx::Array,
    ) -> Result<Vec<[f32; 7]>> {
        let sh = patches_nhwc.shape();
        let (v, hp, wp) = (sh[0], sh[1] as usize, sh[2] as usize);
        let out_h = (hp / self.query_downsample).max(1);
        let out_w = (wp / self.query_downsample).max(1);
        let h_idx = uniform_grid_indices(hp, out_h)?;
        let w_idx = uniform_grid_indices(wp, out_w)?;
        let h_arr = mlx::Array::from_i32(&h_idx, &[out_h as i32]);
        let w_arr = mlx::Array::from_i32(&w_idx, &[out_w as i32]);
        let sub = stream.take(patches_nhwc, &h_arr, 1).map_err(map_mlx)?;
        let sub = stream.take(&sub, &w_arr, 2).map_err(map_mlx)?;
        let mut tokens = stream
            .reshape(&sub, &[v, (out_h * out_w) as i32, self.embed_dim])
            .map_err(map_mlx)?;

        for block in &self.blocks {
            tokens = block.forward(stream, &tokens, vct_k_bhd, vct_v_bhd)?;
        }
        let normed = self.norm.forward_f32(stream, &tokens)?;
        let pooled = stream.mean_axis(&normed, 1, false).map_err(map_mlx)?;
        let mut h = pooled;
        for layer in &self.mlp_layers {
            h = layer.forward(stream, &h)?;
            h = relu(stream, &h)?;
        }
        let raw_7d = self.final_linear.forward(stream, &h)?;
        let flat = stream.to_f32(&raw_7d).map_err(map_mlx)?;
        let mut poses = Vec::with_capacity(v as usize);
        for &arr in flat.as_chunks::<7>().0 {
            for &val in &arr {
                if !val.is_finite() {
                    return Err(Error::Runtime("non-finite raw camera pose output".into()));
                }
            }
            poses.push(normalize_pose_7d_f64(arr));
        }
        Ok(poses)
    }
}

struct ScaleDecoder {
    scale_token: mlx::Array,
    blocks: Vec<VctBlock>,
    norm: LayerNorm,
    proj: Linear,
    mlp_layers: Vec<Linear>,
    output_proj: Linear,
    embed_dim: i32,
}

impl ScaleDecoder {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        cfg: &MemorConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let scale_token = take_f32(stream, tensors, "scale_decoder.scale_token")?;
        let mut blocks = Vec::with_capacity(cfg.vct_depth);
        for i in 0..cfg.vct_depth {
            blocks.push(VctBlock::from_tensors(
                stream,
                tensors,
                &format!("scale_decoder.blocks.{i}"),
                cfg,
                false,
                dtype,
            )?);
        }
        let norm = LayerNorm::from_tensors(stream, tensors, "scale_decoder.norm", cfg.norm_eps)?;
        let proj = Linear::from_tensors(stream, tensors, "scale_decoder.mlp.proj", mlx::dtype::MLX_FLOAT32, true)?;
        let mut mlp_layers = Vec::with_capacity(cfg.scale_head_num_mlp_layers);
        for k in 0..cfg.scale_head_num_mlp_layers {
            mlp_layers.push(Linear::from_tensors(
                stream,
                tensors,
                &format!("scale_decoder.mlp.mlp.{k}.0"),
                mlx::dtype::MLX_FLOAT32,
                true,
            )?);
        }
        let output_proj = Linear::from_tensors(
            stream,
            tensors,
            "scale_decoder.mlp.output_proj",
            mlx::dtype::MLX_FLOAT32,
            true,
        )?;
        Ok(Self {
            scale_token,
            blocks,
            norm,
            proj,
            mlp_layers,
            output_proj,
            embed_dim: cfg.embed_dim as i32,
        })
    }

    fn forward(&self, stream: &mlx::Stream, vct_k_bhd: &mlx::Array, vct_v_bhd: &mlx::Array) -> Result<f32> {
        let mut tokens = stream
            .reshape(&self.scale_token, &[1, 1, self.embed_dim])
            .map_err(map_mlx)?;
        for block in &self.blocks {
            tokens = block.forward(stream, &tokens, vct_k_bhd, vct_v_bhd)?;
        }
        let normed = self.norm.forward_f32(stream, &tokens)?;
        let flat = stream.reshape(&normed, &[1, self.embed_dim]).map_err(map_mlx)?;
        let mut h = self.proj.forward(stream, &flat)?;
        for layer in &self.mlp_layers {
            h = layer.forward(stream, &h)?;
            h = relu(stream, &h)?;
        }
        let raw = self.output_proj.forward(stream, &h)?;
        let raw_vec = stream.to_f32(&raw).map_err(map_mlx)?;
        let val = raw_vec[0].exp().max(0.0);
        if !val.is_finite() {
            return Err(Error::Runtime(format!(
                "non-finite metric scale decoded (raw={})",
                raw_vec[0]
            )));
        }
        Ok(val)
    }
}

struct CachedVctBank {
    memory_id: u64,
    reset_count: u64,
    version: u64,
    num_tokens: usize,
    vct_k_bhd: mlx::Array,
    vct_v_bhd: mlx::Array,
    cached_scale: Option<f32>,
    cached_poses: Option<Vec<[f32; 7]>>,
}

/// Decoupled 3D geometry decoder (`VCTKVExporter` + `PoseDecoder`, `ScaleDecoder`,
/// `PointmapDecoder`) on macOS MLX.
pub struct GeometryDecoderMlx {
    config: MemorConfig,
    dtype: Dtype,
    stream: mlx::Stream,
    vct_kv_exporter: VctKvExporter,
    pointmap_decoder: PointmapDecoder,
    pose_decoder: PoseDecoder,
    scale_decoder: ScaleDecoder,
    cache: Option<CachedVctBank>,
}

impl fmt::Debug for GeometryDecoderMlx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeometryDecoderMlx")
            .field("dtype", &self.dtype)
            .field("pointmap_head", &self.pointmap_decoder.head_kind)
            .field("vct_depth", &self.config.vct_depth)
            .finish()
    }
}

impl GeometryDecoderMlx {
    pub fn config(&self) -> &MemorConfig {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn pointmap_head_kind(&self) -> PointmapHeadKind {
        self.pointmap_decoder.head_kind
    }

    /// Load `vct_kv_exporter.*` + geometry head tensors directly from a local `facebook/memor` directory.
    pub fn load(model_dir: &Path, head_kind: Option<PointmapHeadKind>, dtype: Dtype) -> Result<Self> {
        let config = MemorConfig::from_json_file(&model_dir.join("config.json"))?;
        let weights_path = model_dir.join("model.safetensors");
        let stream = mlx::Stream::new(mlx::Device::Gpu);
        let mut tensors = stream.load_safetensors(&weights_path).map_err(map_mlx)?;
        tensors.retain(|k, _| {
            k.starts_with("vct_kv_exporter.")
                || k.starts_with("pointmap_decoder.")
                || k.starts_with("pose_decoder.")
                || k.starts_with("scale_decoder.")
        });
        Self::from_tensors(config, &mut tensors, head_kind, dtype, mlx::Device::Gpu)
    }

    /// Construct from an in-memory tensor map (draining consumed geometry keys).
    pub fn from_tensors(
        mut config: MemorConfig,
        tensors: &mut BTreeMap<String, mlx::Array>,
        head_kind: Option<PointmapHeadKind>,
        dtype: Dtype,
        device: mlx::Device,
    ) -> Result<Self> {
        config.validate()?;
        let selected_head = head_kind.unwrap_or(config.pointmap_head_type);
        config.pointmap_head_type = selected_head;
        let stream = mlx::Stream::new(device);
        let vct_kv_exporter = VctKvExporter::from_tensors(&stream, tensors, &config, dtype)?;
        let pointmap_decoder = PointmapDecoder::from_tensors(&stream, tensors, &config, selected_head, dtype)?;
        let pose_decoder = PoseDecoder::from_tensors(&stream, tensors, &config, dtype)?;
        let scale_decoder = ScaleDecoder::from_tensors(&stream, tensors, &config, dtype)?;
        Ok(Self {
            config,
            dtype,
            stream,
            vct_kv_exporter,
            pointmap_decoder,
            pose_decoder,
            scale_decoder,
            cache: None,
        })
    }

    /// Release any cached VCT KV bank and decoded scale/pose values.
    pub fn clear_cache(&mut self) {
        self.cache = None;
    }

    /// Lazily build or incrementally append newly extended AAT tokens into the VCT KV bank.
    fn sync_vct_bank(&mut self, memory: &SceneMemoryMlx) -> Result<()> {
        let emb = memory
            .embeddings_f32
            .as_ref()
            .ok_or_else(|| Error::Input("SceneMemory is empty; build or extend before decoding".into()))?;
        let total_tokens = memory.total_memory_tokens();
        let c = self.config.embed_dim as i32;

        let can_reuse = self.cache.as_ref().is_some_and(|c| {
            c.memory_id == memory.id && c.reset_count == memory.reset_count && c.num_tokens <= total_tokens
        });

        if can_reuse {
            let cached = self.cache.as_mut().unwrap();
            if cached.num_tokens == total_tokens && cached.version == memory.version {
                return Ok(());
            }
            if total_tokens > cached.num_tokens {
                let slice = self
                    .stream
                    .slice(emb, &[cached.num_tokens as i32, 0], &[total_tokens as i32, c])
                    .map_err(map_mlx)?;
                let (new_k, new_v) = self.vct_kv_exporter.forward(&self.stream, &slice)?;
                let merged_k = self
                    .stream
                    .concatenate(&[&cached.vct_k_bhd, &new_k], 2)
                    .map_err(map_mlx)?;
                let merged_v = self
                    .stream
                    .concatenate(&[&cached.vct_v_bhd, &new_v], 2)
                    .map_err(map_mlx)?;
                mlx::eval(&[&merged_k, &merged_v]).map_err(map_mlx)?;
                cached.vct_k_bhd = merged_k;
                cached.vct_v_bhd = merged_v;
                cached.num_tokens = total_tokens;
            }
            cached.version = memory.version;
            cached.cached_scale = None;
            cached.cached_poses = None;
            return Ok(());
        }

        let (vct_k_bhd, vct_v_bhd) = self.vct_kv_exporter.forward(&self.stream, emb)?;
        mlx::eval(&[&vct_k_bhd, &vct_v_bhd]).map_err(map_mlx)?;
        self.cache = Some(CachedVctBank {
            memory_id: memory.id,
            reset_count: memory.reset_count,
            version: memory.version,
            num_tokens: total_tokens,
            vct_k_bhd,
            vct_v_bhd,
            cached_scale: None,
            cached_poses: None,
        });
        Ok(())
    }

    /// Decode the positive scalar per-scene metric scale factor (read-through cached until `extend`/`reset`).
    pub fn decode_scale(&mut self, memory: &SceneMemoryMlx) -> Result<f32> {
        self.sync_vct_bank(memory)?;
        if let Some(scale) = self.cache.as_ref().and_then(|c| c.cached_scale) {
            return Ok(scale);
        }
        let scale = {
            let bank = self.cache.as_ref().unwrap();
            self.scale_decoder
                .forward(&self.stream, &bank.vct_k_bhd, &bank.vct_v_bhd)?
        };
        if let Some(bank) = self.cache.as_mut() {
            bank.cached_scale = Some(scale);
        }
        Ok(scale)
    }

    fn decode_raw_poses(&mut self, memory: &SceneMemoryMlx) -> Result<Vec<[f32; 7]>> {
        self.sync_vct_bank(memory)?;
        if let Some(poses) = self.cache.as_ref().and_then(|c| c.cached_poses.clone()) {
            return Ok(poses);
        }
        let patches = memory
            .query_features_nhwc
            .as_ref()
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let poses = {
            let bank = self.cache.as_ref().unwrap();
            self.pose_decoder
                .forward(&self.stream, patches, &bank.vct_k_bhd, &bank.vct_v_bhd)?
        };
        if let Some(bank) = self.cache.as_mut() {
            bank.cached_poses = Some(poses.clone());
        }
        Ok(poses)
    }

    /// Decode camera-to-world poses for all views in `memory`.
    pub fn decode_poses(&mut self, memory: &SceneMemoryMlx, options: DecodeOptions) -> Result<PosePrediction> {
        let effective_scale = if options.metric {
            Some(self.decode_scale(memory)?)
        } else {
            None
        };
        let raw = self.decode_raw_poses(memory)?;
        let anchor = raw[0];
        build_pose_prediction(&raw, anchor, effective_scale, options)
    }

    /// Decode full 3D geometry (poses, metric scale, camera/world pointmaps, and validity mask)
    /// for all views in `memory`.
    pub fn decode(&mut self, memory: &SceneMemoryMlx, options: DecodeOptions) -> Result<GeometryPrediction> {
        let (height, width) = memory
            .image_hw
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let num_views = memory.num_views;
        let poses = self.decode_poses(memory, options)?;
        let patches = memory
            .query_features_nhwc
            .as_ref()
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let local_arr = {
            let bank = self.cache.as_ref().unwrap();
            self.pointmap_decoder
                .forward(&self.stream, patches, &bank.vct_k_bhd, &bank.vct_v_bhd)?
        };
        let mut local_points = self.stream.to_f32(&local_arr).map_err(map_mlx)?;
        if let Some(s) = poses.scale {
            for val in &mut local_points {
                *val *= s;
            }
        }
        let world_points = transform_points_se3(&local_points, num_views, height, width, &poses.camera_to_world)?;
        let mask = valid_pointmap_mask(&local_points, &world_points)?;
        Ok(GeometryPrediction {
            num_views,
            height,
            width,
            camera_to_world: poses.camera_to_world,
            translation: poses.translation,
            quaternion: poses.quaternion,
            local_points,
            points: world_points,
            mask,
            scale: poses.scale,
            metric: options.metric,
            relative_to_first_view: options.relative_to_first_view,
            first_view_to_memor: poses.first_view_to_memor,
        })
    }

    /// Sync and return borrowed references to this decoder's projected shared VCT KV bank
    /// (`[1, H, N_mem, D]`), allowing `TrackingDecoderMlx` to share it with zero duplicate VRAM.
    fn sync_and_borrow_vct_kv(&mut self, memory: &SceneMemoryMlx) -> Result<(&mlx::Array, &mlx::Array)> {
        self.sync_vct_bank(memory)?;
        let bank = self.cache.as_ref().unwrap();
        Ok((&bank.vct_k_bhd, &bank.vct_v_bhd))
    }
}

// ---------------------------------------------------------------------------
// Stage 2: TrackingDecoderMlx (4D point tracking sharing GeometryDecoder's VCT KV bank)
// ---------------------------------------------------------------------------

const MAX_TRACK_DECODE_TOKENS_PER_CHUNK: usize = 16_384;

fn gelu_exact(stream: &mlx::Stream, x: &mlx::Array) -> Result<mlx::Array> {
    let orig_dtype = x.dtype();
    let xf = if orig_dtype == mlx::dtype::MLX_FLOAT32 {
        x.clone()
    } else {
        stream.astype(x, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
    };
    let inv_sqrt2 = mlx::Array::scalar(std::f32::consts::FRAC_1_SQRT_2);
    let half = mlx::Array::scalar(0.5);
    let one = mlx::Array::scalar(1.0);
    let scaled = stream.multiply(&xf, &inv_sqrt2).map_err(map_mlx)?;
    let erf_val = stream.erf(&scaled).map_err(map_mlx)?;
    let one_plus = stream.add(&one, &erf_val).map_err(map_mlx)?;
    let half_x = stream.multiply(&xf, &half).map_err(map_mlx)?;
    let out = stream.multiply(&half_x, &one_plus).map_err(map_mlx)?;
    if orig_dtype == mlx::dtype::MLX_FLOAT32 {
        Ok(out)
    } else {
        stream.astype(&out, orig_dtype).map_err(map_mlx)
    }
}

enum TrackConditioning {
    ConcatMlp {
        norm: LayerNorm,
        mlp_in: Linear,
        mlp_out: Linear,
    },
    LinearSum {
        /// Ordered to match `TrackConditioningFrames::roles()`.
        projections: Vec<(&'static str, Linear)>,
    },
}

/// Decoupled 4D point-tracking decoder (`TrackingDecoder`) on macOS MLX.
///
/// Shares `GeometryDecoderMlx`'s projected VCT KV bank directly (zero duplicate VCT KV
/// projection or GPU memory), supporting both dense `(T, H, W, ...)` and sparse `(T, K, ...)`
/// queries with exact slot deduplication.
pub struct TrackingDecoderMlx {
    model_config: MemorConfig,
    track_config: TrackHeadConfig,
    dtype: Dtype,
    stream: mlx::Stream,
    conditioning: TrackConditioning,
    blocks: Vec<VctBlock>,
    norm: LayerNorm,
    head: Linear,
}

impl fmt::Debug for TrackingDecoderMlx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrackingDecoderMlx")
            .field("dtype", &self.dtype)
            .field("head_channels", &self.track_config.head_channels)
            .field("frame_token", &self.track_config.frame_token)
            .field("conditioning_frames", &self.track_config.conditioning_frames)
            .field("conditioning_combine", &self.track_config.conditioning_combine)
            .field("depth", &self.blocks.len())
            .finish()
    }
}

impl TrackingDecoderMlx {
    pub fn model_config(&self) -> &MemorConfig {
        &self.model_config
    }

    pub fn track_config(&self) -> &TrackHeadConfig {
        &self.track_config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Load `tracking/config.json` and `tracking/model.safetensors` from a local
    /// `facebook/memor/tracking` directory (accepting either `track_decoder.*` prefixed
    /// or unprefixed keys).
    pub fn load(tracking_dir: &Path, model_config: MemorConfig, dtype: Dtype) -> Result<Self> {
        let track_cfg_path = if tracking_dir.join("config.json").is_file() {
            tracking_dir.join("config.json")
        } else {
            tracking_dir.join("track_head_config.json")
        };
        let track_config = TrackHeadConfig::from_json_file(&track_cfg_path)?;
        let weights_path = if tracking_dir.join("model.safetensors").is_file() {
            tracking_dir.join("model.safetensors")
        } else {
            tracking_dir.join("track_head.safetensors")
        };
        let stream = mlx::Stream::new(mlx::Device::Gpu);
        let mut tensors = stream.load_safetensors(&weights_path).map_err(map_mlx)?;
        Self::from_tensors(model_config, track_config, &mut tensors, dtype, mlx::Device::Gpu)
    }

    /// Construct from an in-memory tensor map (draining consumed `track_decoder.*` or
    /// unprefixed track keys).
    pub fn from_tensors(
        model_config: MemorConfig,
        track_config: TrackHeadConfig,
        tensors: &mut BTreeMap<String, mlx::Array>,
        dtype: Dtype,
        device: mlx::Device,
    ) -> Result<Self> {
        model_config.validate()?;
        track_config.validate()?;
        let stream = mlx::Stream::new(device);

        let has_prefix = tensors.keys().any(|k| k.starts_with("track_decoder."));
        let pfx = if has_prefix { "track_decoder." } else { "" };

        let depth = track_config.resolved_depth(&model_config);
        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            blocks.push(VctBlock::from_tensors(
                &stream,
                tensors,
                &format!("{pfx}blocks.{i}"),
                &model_config,
                false,
                dtype,
            )?);
        }
        let norm = LayerNorm::from_tensors(&stream, tensors, &format!("{pfx}norm"), model_config.norm_eps)?;
        let head = Linear::from_tensors(&stream, tensors, &format!("{pfx}head"), mlx::dtype::MLX_FLOAT32, true)?;

        let conditioning = match track_config.conditioning_combine {
            TrackConditioningCombine::ConcatMlp => {
                let cond_norm = LayerNorm::from_tensors(
                    &stream,
                    tensors,
                    &format!("{pfx}conditioning_norm"),
                    model_config.norm_eps,
                )?;
                let mlp_in = Linear::from_tensors(
                    &stream,
                    tensors,
                    &format!("{pfx}conditioning_mlp.0"),
                    dtype.as_mlx(),
                    true,
                )?;
                let mlp_out = Linear::from_tensors(
                    &stream,
                    tensors,
                    &format!("{pfx}conditioning_mlp.2"),
                    dtype.as_mlx(),
                    true,
                )?;
                TrackConditioning::ConcatMlp {
                    norm: cond_norm,
                    mlp_in,
                    mlp_out,
                }
            }
            TrackConditioningCombine::LinearSum => {
                let mut projections = Vec::new();
                for &role in track_config.conditioning_frames.roles() {
                    let proj = Linear::from_tensors(
                        &stream,
                        tensors,
                        &format!("{pfx}{role}_time_projection"),
                        dtype.as_mlx(),
                        true,
                    )?;
                    projections.push((role, proj));
                }
                TrackConditioning::LinearSum { projections }
            }
        };

        Ok(Self {
            model_config,
            track_config,
            dtype,
            stream,
            conditioning,
            blocks,
            norm,
            head,
        })
    }

    fn resolve_frame_tokens(&self, memory: &SceneMemoryMlx) -> Result<mlx::Array> {
        let num_views = memory.num_views as i32;
        let c = self.model_config.embed_dim as i32;
        match self.track_config.frame_token {
            TrackFrameToken::PatchMean => {
                let q = memory
                    .query_features_nhwc
                    .as_ref()
                    .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
                let m1 = self.stream.mean_axis(q, 1, false).map_err(map_mlx)?;
                self.stream.mean_axis(&m1, 1, false).map_err(map_mlx)
            }
            TrackFrameToken::Cls => memory
                .cls_tokens_f32
                .clone()
                .ok_or_else(|| Error::Input("SceneMemory missing encoder CLS tokens".into())),
            TrackFrameToken::MemoryMean => {
                let emb = memory
                    .embeddings_f32
                    .as_ref()
                    .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
                let tpv = memory.tokens_per_view as i32;
                let per_view = self.stream.reshape(emb, &[num_views, tpv, c]).map_err(map_mlx)?;
                let patches = self
                    .stream
                    .slice(&per_view, &[0, 0, 0], &[num_views, tpv - 1, c])
                    .map_err(map_mlx)?;
                self.stream.mean_axis(&patches, 1, false).map_err(map_mlx)
            }
            TrackFrameToken::MemoryCls => {
                let emb = memory
                    .embeddings_f32
                    .as_ref()
                    .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
                let tpv = memory.tokens_per_view as i32;
                let per_view = self.stream.reshape(emb, &[num_views, tpv, c]).map_err(map_mlx)?;
                let cls = self
                    .stream
                    .slice(&per_view, &[0, tpv - 1, 0], &[num_views, tpv, c])
                    .map_err(map_mlx)?;
                self.stream.reshape(&cls, &[num_views, c]).map_err(map_mlx)
            }
        }
    }

    fn resolve_target_views(&self, memory: &SceneMemoryMlx, target_views: Option<&[usize]>) -> Result<Vec<usize>> {
        if memory.num_views == 0 {
            return Err(Error::Input("SceneMemory is empty".into()));
        }
        match target_views {
            None => Ok((0..memory.num_views).collect()),
            Some(list) => {
                if list.is_empty() {
                    return Err(Error::Input("target_views must contain at least one index".into()));
                }
                for &v in list {
                    if v >= memory.num_views {
                        return Err(Error::Input(format!(
                            "target view index {v} out of range for SceneMemory with {} views",
                            memory.num_views
                        )));
                    }
                }
                Ok(list.to_vec())
            }
        }
    }

    fn resolve_scale(
        &self,
        memory: &SceneMemoryMlx,
        geometry: &mut GeometryDecoderMlx,
        options: &TrackDecodeOptions,
    ) -> Result<Option<f32>> {
        if !options.metric {
            return Ok(None);
        }
        if let Some(s) = options.scale {
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::Input(format!(
                    "metric scale must be finite and positive, got {s}"
                )));
            }
            return Ok(Some(s));
        }
        Ok(Some(geometry.decode_scale(memory)?))
    }

    /// Compute `[R, Q, C]` conditioning tensor in compute dtype from `[V, C]` FP32 `frame_tokens`.
    /// `src_ids`, `tgt_ids`, and `cam_ids` are each broadcastable to `(rows, cols)`.
    fn compute_conditioning(
        &self,
        frame_tokens_f32: &mlx::Array,
        rows: i32,
        cols: i32,
        src_ids: (&[i32], [i32; 2]),
        tgt_ids: (&[i32], [i32; 2]),
        cam_ids: (&[i32], [i32; 2]),
    ) -> Result<mlx::Array> {
        let c = self.model_config.embed_dim as i32;
        let gather_role = |tokens: &mlx::Array, ids: (&[i32], [i32; 2])| -> Result<mlx::Array> {
            let idx_arr = mlx::Array::from_i32(ids.0, &[ids.0.len() as i32]);
            let gathered = self.stream.take(tokens, &idx_arr, 0).map_err(map_mlx)?;
            let reshaped = self
                .stream
                .reshape(&gathered, &[ids.1[0], ids.1[1], c])
                .map_err(map_mlx)?;
            if ids.1[0] == rows && ids.1[1] == cols {
                Ok(reshaped)
            } else {
                self.stream.broadcast_to(&reshaped, &[rows, cols, c]).map_err(map_mlx)
            }
        };

        let role_ids = |role: &str| match role {
            "source" => src_ids,
            "target" => tgt_ids,
            "cam" => cam_ids,
            _ => unreachable!("invalid conditioning role"),
        };

        match &self.conditioning {
            TrackConditioning::ConcatMlp { norm, mlp_in, mlp_out } => {
                let normed = norm.forward_f32(&self.stream, frame_tokens_f32)?;
                let normed_cast = if self.dtype == Dtype::Float32 {
                    normed
                } else {
                    self.stream.astype(&normed, self.dtype.as_mlx()).map_err(map_mlx)?
                };
                let roles = self.track_config.conditioning_frames.roles();
                let mut parts = Vec::with_capacity(roles.len());
                for &role in roles {
                    parts.push(gather_role(&normed_cast, role_ids(role))?);
                }
                let refs: Vec<&mlx::Array> = parts.iter().collect();
                let concat = self.stream.concatenate(&refs, 2).map_err(map_mlx)?;
                let h = mlp_in.forward(&self.stream, &concat)?;
                let h = gelu_exact(&self.stream, &h)?;
                mlp_out.forward(&self.stream, &h)
            }
            TrackConditioning::LinearSum { projections } => {
                let tokens_cast = if self.dtype == Dtype::Float32 {
                    frame_tokens_f32.clone()
                } else {
                    self.stream
                        .astype(frame_tokens_f32, self.dtype.as_mlx())
                        .map_err(map_mlx)?
                };
                let mut total: Option<mlx::Array> = None;
                for (role, proj) in projections {
                    let part = gather_role(&tokens_cast, role_ids(role))?;
                    let term = proj.forward(&self.stream, &part)?;
                    total = Some(match total {
                        None => term,
                        Some(acc) => self.stream.add(&acc, &term).map_err(map_mlx)?,
                    });
                }
                total.ok_or_else(|| Error::Runtime("empty tracking conditioning roles".into()))
            }
        }
    }

    /// Forward `[R, Q, C]` source patches + `[R, Q, C]` conditioning -> `[R, Q, P, P, ch]` FP32.
    fn forward_blocks(
        &self,
        source_patches: &mlx::Array,
        conditioning: &mlx::Array,
        vct_k_bhd: &mlx::Array,
        vct_v_bhd: &mlx::Array,
    ) -> Result<mlx::Array> {
        let sh = source_patches.shape();
        let (r, q) = (sh[0], sh[1]);
        let src_cast = self
            .stream
            .astype(source_patches, self.dtype.as_mlx())
            .map_err(map_mlx)?;
        let cond_cast = self.stream.astype(conditioning, self.dtype.as_mlx()).map_err(map_mlx)?;
        let mut tokens = self.stream.add(&src_cast, &cond_cast).map_err(map_mlx)?;
        for block in &self.blocks {
            tokens = block.forward(&self.stream, &tokens, vct_k_bhd, vct_v_bhd)?;
        }
        let normed = self.norm.forward_f32(&self.stream, &tokens)?;
        let raw = self.head.forward(&self.stream, &normed)?;
        let ch = self.track_config.head_channels as i32;
        let p = self.model_config.patch_size as i32;
        let reshaped = self.stream.reshape(&raw, &[r, q, ch, p, p]).map_err(map_mlx)?;
        self.stream.transpose(&reshaped, &[0, 1, 3, 4, 2]).map_err(map_mlx)
    }

    /// Decode dense 4D tracks `(T, H, W, ...)` for every pixel of `source_view` across
    /// `options.target_views`, reusing `geometry`'s shared VCT KV bank.
    pub fn decode_dense(
        &self,
        memory: &SceneMemoryMlx,
        geometry: &mut GeometryDecoderMlx,
        source_view: usize,
        options: &TrackDecodeOptions,
    ) -> Result<TrackPrediction> {
        let target_views = self.resolve_target_views(memory, options.target_views.as_deref())?;
        if source_view >= memory.num_views {
            return Err(Error::Input(format!(
                "source_view={source_view} out of range for SceneMemory with {} views",
                memory.num_views
            )));
        }
        if let TrackCameraFrame::View(cv) = options.camera_view
            && cv >= memory.num_views
        {
            return Err(Error::Input(format!(
                "camera_view={cv} out of range for SceneMemory with {} views",
                memory.num_views
            )));
        }

        let (height, width) = memory
            .image_hw
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let (hp, wp) = memory
            .patch_grid_hw
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let num_patches = hp * wp;
        let p = self.model_config.patch_size as i32;
        let c = self.model_config.embed_dim as i32;
        let ch = self.track_config.head_channels;

        let effective_scale = self.resolve_scale(memory, geometry, options)?;
        let frame_tokens = self.resolve_frame_tokens(memory)?;
        let (vct_k_ref, vct_v_ref) = geometry.sync_and_borrow_vct_kv(memory)?;
        let vct_k = vct_k_ref.clone();
        let vct_v = vct_v_ref.clone();

        let q_all = memory
            .query_features_nhwc
            .as_ref()
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let src_feat = self
            .stream
            .slice(
                q_all,
                &[source_view as i32, 0, 0, 0],
                &[(source_view + 1) as i32, hp as i32, wp as i32, c],
            )
            .map_err(map_mlx)?;
        let src_patches = self
            .stream
            .reshape(&src_feat, &[1, num_patches as i32, c])
            .map_err(map_mlx)?;

        let step = (MAX_TRACK_DECODE_TOKENS_PER_CHUNK / num_patches.max(1)).max(1);
        let mut raw_all = Vec::with_capacity(target_views.len() * height * width * ch);

        for chunk in target_views.chunks(step) {
            let t_cnt = chunk.len() as i32;
            let src_id = [source_view as i32];
            let tgt_ids: Vec<i32> = chunk.iter().map(|&v| v as i32).collect();
            let cam_single: [i32; 1];
            let cam_spec: (&[i32], [i32; 2]) = match options.camera_view {
                TrackCameraFrame::Source => (&src_id, [1, 1]),
                TrackCameraFrame::Target => (&tgt_ids, [t_cnt, 1]),
                TrackCameraFrame::View(cv) => {
                    cam_single = [cv as i32];
                    (&cam_single, [1, 1])
                }
            };
            let cond_t1 = self.compute_conditioning(
                &frame_tokens,
                t_cnt,
                1,
                (&src_id, [1, 1]),
                (&tgt_ids, [t_cnt, 1]),
                cam_spec,
            )?;
            let cond = self
                .stream
                .broadcast_to(&cond_t1, &[t_cnt, num_patches as i32, c])
                .map_err(map_mlx)?;
            let src_b = self
                .stream
                .broadcast_to(&src_patches, &[t_cnt, num_patches as i32, c])
                .map_err(map_mlx)?;
            let blocks = self.forward_blocks(&src_b, &cond, &vct_k, &vct_v)?;
            let img = self
                .stream
                .reshape(&blocks, &[t_cnt, hp as i32, wp as i32, p, p, ch as i32])
                .map_err(map_mlx)?;
            let img = self.stream.transpose(&img, &[0, 1, 3, 2, 4, 5]).map_err(map_mlx)?;
            let img = self
                .stream
                .reshape(&img, &[t_cnt, height as i32, width as i32, ch as i32])
                .map_err(map_mlx)?;
            let chunk_f32 = self.stream.to_f32(&img).map_err(map_mlx)?;
            raw_all.extend_from_slice(&chunk_f32);
        }

        let mut dense_source_uv = Vec::with_capacity(height * width);
        for y in 0..height {
            for x in 0..width {
                dense_source_uv.push([x as f32, y as f32]);
            }
        }
        let unpacked = unpack_track_channels(
            &raw_all,
            target_views.len(),
            &dense_source_uv,
            width,
            height,
            &self.track_config,
            effective_scale,
        )?;

        Ok(TrackPrediction {
            num_target_views: target_views.len(),
            height,
            width,
            num_queries: None,
            points: unpacked.points,
            visibility: unpacked.visibility,
            confidence: unpacked.confidence,
            uv: unpacked.uv,
            displacement: unpacked.displacement,
            target_views,
            camera_view: options.camera_view,
            source_view: Some(source_view),
            query_views: None,
            query_uv: None,
            scale: effective_scale,
            metric: options.metric,
        })
    }

    /// Decode sparse 4D tracks `(T, K, ...)` for queried pixels across one or multiple
    /// source views, deduplicating unique `(source_view, patch_y, patch_x)` slots and
    /// reusing `geometry`'s shared VCT KV bank.
    pub fn decode_sparse(
        &self,
        memory: &SceneMemoryMlx,
        geometry: &mut GeometryDecoderMlx,
        queries: &[TrackQuery],
        options: &TrackDecodeOptions,
    ) -> Result<TrackPrediction> {
        if queries.is_empty() {
            return Err(Error::Input("queries must contain at least one TrackQuery".into()));
        }
        let target_views = self.resolve_target_views(memory, options.target_views.as_deref())?;
        if let TrackCameraFrame::View(cv) = options.camera_view
            && cv >= memory.num_views
        {
            return Err(Error::Input(format!(
                "camera_view={cv} out of range for SceneMemory with {} views",
                memory.num_views
            )));
        }

        let (height, width) = memory
            .image_hw
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let (hp, wp) = memory
            .patch_grid_hw
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let p = self.model_config.patch_size;
        let num_patches = hp * wp;
        let c = self.model_config.embed_dim as i32;
        let ch = self.track_config.head_channels;

        let mut query_views = Vec::with_capacity(queries.len());
        let mut query_uv = Vec::with_capacity(queries.len());
        let mut source_pixel_uv = Vec::with_capacity(queries.len());
        let mut patch_keys = Vec::with_capacity(queries.len());
        let mut sub_vu = Vec::with_capacity(queries.len());
        let mut first_src = None;
        let mut all_same_src = true;

        for (i, q) in queries.iter().enumerate() {
            if q.source_view >= memory.num_views {
                return Err(Error::Input(format!(
                    "query[{i}].source_view={} out of range for SceneMemory with {} views",
                    q.source_view, memory.num_views
                )));
            }
            if !q.u.is_finite() || !q.v.is_finite() {
                return Err(Error::Input(format!(
                    "query[{i}] has non-finite coordinates ({}, {})",
                    q.u, q.v
                )));
            }
            match first_src {
                None => first_src = Some(q.source_view),
                Some(s) if s != q.source_view => all_same_src = false,
                _ => {}
            }
            // Match PyTorch torch.round (round half to even), clamped to valid pixel bounds.
            let px_u = (q.u.round_ties_even() as isize).clamp(0, (width - 1) as isize) as usize;
            let px_v = (q.v.round_ties_even() as isize).clamp(0, (height - 1) as isize) as usize;
            let py = px_v / p;
            let px = px_u / p;
            patch_keys.push(q.source_view * num_patches + py * wp + px);
            sub_vu.push((px_v % p, px_u % p));
            query_views.push(q.source_view);
            query_uv.push([q.u, q.v]);
            source_pixel_uv.push([px_u as f32, px_v as f32]);
        }

        // Deduplicate unique (source_view, patch_y, patch_x) keys in ascending order.
        let mut key_to_slot: BTreeMap<usize, usize> = BTreeMap::new();
        let mut unique_keys_i32: Vec<i32> = Vec::new();
        let mut slot_src_views_i32: Vec<i32> = Vec::new();
        for &key in &patch_keys {
            key_to_slot.entry(key).or_insert(0);
        }
        for (slot_idx, (&key, slot_val)) in key_to_slot.iter_mut().enumerate() {
            *slot_val = slot_idx;
            unique_keys_i32.push(key as i32);
            slot_src_views_i32.push((key / num_patches) as i32);
        }
        let inverse_slots: Vec<usize> = patch_keys.iter().map(|k| key_to_slot[k]).collect();
        let num_unique = unique_keys_i32.len();

        let effective_scale = self.resolve_scale(memory, geometry, options)?;
        let frame_tokens = self.resolve_frame_tokens(memory)?;
        let (vct_k_ref, vct_v_ref) = geometry.sync_and_borrow_vct_kv(memory)?;
        let vct_k = vct_k_ref.clone();
        let vct_v = vct_v_ref.clone();

        let q_all = memory
            .query_features_nhwc
            .as_ref()
            .ok_or_else(|| Error::Input("SceneMemory is empty".into()))?;
        let flat_q = self
            .stream
            .reshape(q_all, &[(memory.num_views * num_patches) as i32, c])
            .map_err(map_mlx)?;
        let unique_idx_arr = mlx::Array::from_i32(&unique_keys_i32, &[num_unique as i32]);
        let gathered_u = self.stream.take(&flat_q, &unique_idx_arr, 0).map_err(map_mlx)?;
        let unique_patches = self
            .stream
            .reshape(&gathered_u, &[1, num_unique as i32, c])
            .map_err(map_mlx)?;

        let single_source_view = if all_same_src { first_src } else { None };
        let single_src_arr = [single_source_view.unwrap_or(0) as i32];
        let cond_cols: i32 = if single_source_view.is_some() {
            1
        } else {
            num_unique as i32
        };
        let src_spec: (&[i32], [i32; 2]) = if single_source_view.is_some() {
            (&single_src_arr, [1, 1])
        } else {
            (&slot_src_views_i32, [1, num_unique as i32])
        };

        let step = (MAX_TRACK_DECODE_TOKENS_PER_CHUNK / num_unique.max(1)).max(1);
        let mut raw_sparse = Vec::with_capacity(target_views.len() * queries.len() * ch);

        for chunk in target_views.chunks(step) {
            let t_cnt = chunk.len() as i32;
            let tgt_ids: Vec<i32> = chunk.iter().map(|&v| v as i32).collect();
            let cam_single: [i32; 1];
            let cam_spec: (&[i32], [i32; 2]) = match options.camera_view {
                TrackCameraFrame::Source => src_spec,
                TrackCameraFrame::Target => (&tgt_ids, [t_cnt, 1]),
                TrackCameraFrame::View(cv) => {
                    cam_single = [cv as i32];
                    (&cam_single, [1, 1])
                }
            };
            let cond_raw = self.compute_conditioning(
                &frame_tokens,
                t_cnt,
                cond_cols,
                src_spec,
                (&tgt_ids, [t_cnt, 1]),
                cam_spec,
            )?;
            let cond = if cond_cols == num_unique as i32 {
                cond_raw
            } else {
                self.stream
                    .broadcast_to(&cond_raw, &[t_cnt, num_unique as i32, c])
                    .map_err(map_mlx)?
            };
            let src_b = self
                .stream
                .broadcast_to(&unique_patches, &[t_cnt, num_unique as i32, c])
                .map_err(map_mlx)?;
            let blocks = self.forward_blocks(&src_b, &cond, &vct_k, &vct_v)?;
            let host = self.stream.to_f32(&blocks).map_err(map_mlx)?;
            // host layout: [t_cnt, num_unique, p, p, ch]
            let stride_p = ch;
            let stride_y = p * stride_p;
            let stride_slot = p * stride_y;
            let stride_t = num_unique * stride_slot;
            for t_local in 0..chunk.len() {
                let t_base = t_local * stride_t;
                for (q_idx, &slot) in inverse_slots.iter().enumerate() {
                    let (sv, su) = sub_vu[q_idx];
                    let off = t_base + slot * stride_slot + sv * stride_y + su * stride_p;
                    raw_sparse.extend_from_slice(&host[off..off + ch]);
                }
            }
        }

        let unpacked = unpack_track_channels(
            &raw_sparse,
            target_views.len(),
            &source_pixel_uv,
            width,
            height,
            &self.track_config,
            effective_scale,
        )?;

        Ok(TrackPrediction {
            num_target_views: target_views.len(),
            height,
            width,
            num_queries: Some(queries.len()),
            points: unpacked.points,
            visibility: unpacked.visibility,
            confidence: unpacked.confidence,
            uv: unpacked.uv,
            displacement: unpacked.displacement,
            target_views,
            camera_view: options.camera_view,
            source_view: single_source_view,
            query_views: Some(query_views),
            query_uv: Some(query_uv),
            scale: effective_scale,
            metric: options.metric,
        })
    }
}

/// Convenience loader reading `model.safetensors` once to construct both `MemorMlx` and
/// `GeometryDecoderMlx` without duplicating peak load memory.
pub fn load_stage1(
    model_dir: &Path,
    head_kind: Option<PointmapHeadKind>,
    dtype: Dtype,
) -> Result<(MemorMlx, GeometryDecoderMlx)> {
    let config = MemorConfig::from_json_file(&model_dir.join("config.json"))?;
    let weights_path = model_dir.join("model.safetensors");
    let stream = mlx::Stream::new(mlx::Device::Gpu);
    let mut tensors = stream.load_safetensors(&weights_path).map_err(map_mlx)?;
    let memor = MemorMlx::from_tensors(config.clone(), &mut tensors, dtype, mlx::Device::Gpu)?;
    let geometry = GeometryDecoderMlx::from_tensors(config, &mut tensors, head_kind, dtype, mlx::Device::Gpu)?;
    drop(tensors);
    mlx::clear_cache();
    Ok((memor, geometry))
}

// ---------------------------------------------------------------------------
// Stage 3: GroundingDecoderMlx (Jina-BERT ALiBi text encoder + 4-layer dual-stream VCT)
// ---------------------------------------------------------------------------

struct JinaBertLayer {
    wqkv: Linear,
    out_proj: Linear,
    norm1: LayerNorm,
    gated_layers: Linear,
    wo: Linear,
    norm2: LayerNorm,
    num_heads: i32,
    head_dim: i32,
    embed_dim: i32,
    intermediate_size: i32,
    scale: f32,
    dtype: Dtype,
}

impl JinaBertLayer {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &GroundingConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let wqkv = Linear::from_tensors(stream, tensors, &format!("{prefix}.mixer.Wqkv"), dtype.as_mlx(), true)?;
        let out_proj = Linear::from_tensors(
            stream,
            tensors,
            &format!("{prefix}.mixer.out_proj"),
            dtype.as_mlx(),
            true,
        )?;
        let norm1 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm1"), cfg.text_layer_norm_eps)?;
        let gated_layers = Linear::from_tensors(
            stream,
            tensors,
            &format!("{prefix}.mlp.gated_layers"),
            dtype.as_mlx(),
            false,
        )?;
        let wo = Linear::from_tensors(stream, tensors, &format!("{prefix}.mlp.wo"), dtype.as_mlx(), true)?;
        let norm2 = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm2"), cfg.text_layer_norm_eps)?;
        let head_dim = cfg.text_head_dim() as i32;
        Ok(Self {
            wqkv,
            out_proj,
            norm1,
            gated_layers,
            wo,
            norm2,
            num_heads: cfg.text_num_heads as i32,
            head_dim,
            embed_dim: cfg.text_dim as i32,
            intermediate_size: cfg.text_intermediate_size as i32,
            scale: (head_dim as f32).powf(-0.5),
            dtype,
        })
    }

    fn forward(
        &self,
        stream: &mlx::Stream,
        x_f32: &mlx::Array,
        alibi_bias: &mlx::Array,
        valid_key_cond: Option<&mlx::Array>,
        neg_10000: &mlx::Array,
    ) -> Result<mlx::Array> {
        let shape = x_f32.shape();
        let (batch, seq_len) = (shape[0], shape[1]);

        let qkv = self.wqkv.forward(stream, x_f32)?;
        let qkv = stream
            .reshape(&qkv, &[batch, seq_len, 3, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let q = stream
            .slice(
                &qkv,
                &[0, 0, 0, 0, 0],
                &[batch, seq_len, 1, self.num_heads, self.head_dim],
            )
            .map_err(map_mlx)?;
        let q = stream
            .reshape(&q, &[batch, seq_len, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let k = stream
            .slice(
                &qkv,
                &[0, 0, 1, 0, 0],
                &[batch, seq_len, 2, self.num_heads, self.head_dim],
            )
            .map_err(map_mlx)?;
        let k = stream
            .reshape(&k, &[batch, seq_len, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v = stream
            .slice(
                &qkv,
                &[0, 0, 2, 0, 0],
                &[batch, seq_len, 3, self.num_heads, self.head_dim],
            )
            .map_err(map_mlx)?;
        let v = stream
            .reshape(&v, &[batch, seq_len, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;

        let q_bh = stream.transpose(&q, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let k_bh = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let v_bh = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;

        let q_f = if q_bh.dtype() == mlx::dtype::MLX_FLOAT32 {
            q_bh
        } else {
            stream.astype(&q_bh, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
        };
        let k_f = if k_bh.dtype() == mlx::dtype::MLX_FLOAT32 {
            k_bh
        } else {
            stream.astype(&k_bh, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
        };
        let kt_f = stream.transpose(&k_f, &[0, 1, 3, 2]).map_err(map_mlx)?;
        let raw_scores = stream.matmul(&q_f, &kt_f).map_err(map_mlx)?;
        let scale_arr = mlx::Array::scalar(self.scale);
        let scaled = stream.multiply(&raw_scores, &scale_arr).map_err(map_mlx)?;
        let mut scores = stream.subtract(&scaled, alibi_bias).map_err(map_mlx)?;
        if let Some(cond) = valid_key_cond {
            scores = stream.select(cond, &scores, neg_10000).map_err(map_mlx)?;
        }
        let attn_f = stream.softmax(&scores, 3).map_err(map_mlx)?;
        let attn = if self.dtype == Dtype::Float32 {
            attn_f
        } else {
            stream.astype(&attn_f, self.dtype.as_mlx()).map_err(map_mlx)?
        };
        let ctx = stream.matmul(&attn, &v_bh).map_err(map_mlx)?;
        let ctx = stream.transpose(&ctx, &[0, 2, 1, 3]).map_err(map_mlx)?;
        let ctx = stream
            .reshape(&ctx, &[batch, seq_len, self.embed_dim])
            .map_err(map_mlx)?;
        let attn_out = self.out_proj.forward(stream, &ctx)?;
        let attn_out_f32 = if attn_out.dtype() == mlx::dtype::MLX_FLOAT32 {
            attn_out
        } else {
            stream.astype(&attn_out, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
        };
        let sum1 = stream.add(&attn_out_f32, x_f32).map_err(map_mlx)?;
        let h = self.norm1.forward_f32(stream, &sum1)?;

        // GEGLU FFN: wo(gelu(gated) * non_gated)
        let proj = self.gated_layers.forward(stream, &h)?;
        let gated = stream
            .slice(&proj, &[0, 0, 0], &[batch, seq_len, self.intermediate_size])
            .map_err(map_mlx)?;
        let non_gated = stream
            .slice(
                &proj,
                &[0, 0, self.intermediate_size],
                &[batch, seq_len, 2 * self.intermediate_size],
            )
            .map_err(map_mlx)?;
        let act = gelu_exact(stream, &gated)?;
        let hidden = stream.multiply(&act, &non_gated).map_err(map_mlx)?;
        let mlp_out = self.wo.forward(stream, &hidden)?;
        let mlp_out_f32 = if mlp_out.dtype() == mlx::dtype::MLX_FLOAT32 {
            mlp_out
        } else {
            stream.astype(&mlp_out, mlx::dtype::MLX_FLOAT32).map_err(map_mlx)?
        };
        let sum2 = stream.add(&mlp_out_f32, &h).map_err(map_mlx)?;
        self.norm2.forward_f32(stream, &sum2)
    }
}

struct JinaBertTextEncoder {
    word_embeddings: mlx::Array,
    /// Pre-sliced row 0 of `token_type_embeddings` (`[1, 1, text_dim]` FP32), since
    /// `token_type_ids` is always zeros.
    token_type_zero: Option<mlx::Array>,
    emb_ln: LayerNorm,
    layers: Vec<JinaBertLayer>,
    slopes: Vec<f32>,
    vocab_size: usize,
    num_heads: usize,
}

impl JinaBertTextEncoder {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &GroundingConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let word_embeddings = take_f32(stream, tensors, &format!("{prefix}.embeddings.word_embeddings.weight"))?;
        let token_type_zero = if cfg.text_type_vocab_size > 0 {
            let tt = take_f32(
                stream,
                tensors,
                &format!("{prefix}.embeddings.token_type_embeddings.weight"),
            )?;
            let row0 = stream.slice(&tt, &[0, 0], &[1, cfg.text_dim as i32]).map_err(map_mlx)?;
            let row0 = stream.reshape(&row0, &[1, 1, cfg.text_dim as i32]).map_err(map_mlx)?;
            row0.eval().map_err(map_mlx)?;
            Some(row0)
        } else {
            take_optional_tensor(tensors, &format!("{prefix}.embeddings.token_type_embeddings.weight"));
            None
        };
        let emb_ln = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.emb_ln"), cfg.text_layer_norm_eps)?;
        let mut layers = Vec::with_capacity(cfg.text_num_layers);
        for i in 0..cfg.text_num_layers {
            layers.push(JinaBertLayer::from_tensors(
                stream,
                tensors,
                &format!("{prefix}.encoder.layers.{i}"),
                cfg,
                dtype,
            )?);
        }
        let slopes = alibi_slopes(cfg.text_num_heads)?;
        Ok(Self {
            word_embeddings,
            token_type_zero,
            emb_ln,
            layers,
            slopes,
            vocab_size: cfg.text_vocab_size,
            num_heads: cfg.text_num_heads,
        })
    }

    /// Encode padded `input_ids` `[Q, S]` into FP32 hidden states `[Q, S, text_dim]`.
    fn forward(
        &self,
        stream: &mlx::Stream,
        input_ids_flat: &[i32],
        lengths: &[usize],
        max_len: usize,
    ) -> Result<mlx::Array> {
        let q = lengths.len();
        for &id in input_ids_flat {
            if id < 0 || (id as usize) >= self.vocab_size {
                return Err(Error::Input(format!(
                    "token id {id} out of range for text_vocab_size={}",
                    self.vocab_size
                )));
            }
        }
        let ids_arr = mlx::Array::from_i32(input_ids_flat, &[q as i32, max_len as i32]);
        let mut x = stream.take(&self.word_embeddings, &ids_arr, 0).map_err(map_mlx)?;
        if let Some(tt0) = &self.token_type_zero {
            x = stream.add(&x, tt0).map_err(map_mlx)?;
        }
        x = self.emb_ln.forward_f32(stream, &x)?;

        // Build symmetric ALiBi bias [1, H, S, S] in FP32.
        let mut alibi = Vec::with_capacity(self.num_heads * max_len * max_len);
        for &slope in &self.slopes {
            for i in 0..max_len {
                for j in 0..max_len {
                    alibi.push((i.abs_diff(j) as f32) * slope);
                }
            }
        }
        let alibi_arr = mlx::Array::from_f32(&alibi, &[1, self.num_heads as i32, max_len as i32, max_len as i32]);

        let needs_mask = lengths.iter().any(|&l| l < max_len);
        let valid_cond = if needs_mask {
            let mut mask_vals = Vec::with_capacity(q * max_len);
            for &len in lengths {
                for j in 0..max_len {
                    mask_vals.push(if j < len { 1i32 } else { 0i32 });
                }
            }
            let mask_i32 = mlx::Array::from_i32(&mask_vals, &[q as i32, 1, 1, max_len as i32]);
            let one_i32 = mlx::Array::scalar_i32(1);
            Some(stream.greater_equal(&mask_i32, &one_i32).map_err(map_mlx)?)
        } else {
            None
        };
        let neg_10000 = mlx::Array::scalar(-10000.0);

        for layer in &self.layers {
            x = layer.forward(stream, &x, &alibi_arr, valid_cond.as_ref(), &neg_10000)?;
        }
        Ok(x)
    }
}

struct GroundingLayerKvExporter {
    norm_y: LayerNorm,
    projk: Linear,
    projv: Linear,
    k_norm: Option<ZeroCenteredHeadwiseRmsNorm>,
    num_heads: i32,
    head_dim: i32,
}

impl GroundingLayerKvExporter {
    fn from_tensors(
        stream: &mlx::Stream,
        tensors: &mut BTreeMap<String, mlx::Array>,
        prefix: &str,
        cfg: &GroundingConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm_y = LayerNorm::from_tensors(stream, tensors, &format!("{prefix}.norm_y"), cfg.norm_eps)?;
        let projk = Linear::from_tensors(
            stream,
            tensors,
            &format!("{prefix}.projk"),
            dtype.as_mlx(),
            cfg.qkv_bias,
        )?;
        let projv = Linear::from_tensors(
            stream,
            tensors,
            &format!("{prefix}.projv"),
            dtype.as_mlx(),
            cfg.qkv_bias,
        )?;
        let k_norm = if cfg.qk_norm {
            Some(ZeroCenteredHeadwiseRmsNorm::from_tensors(
                stream,
                tensors,
                &format!("{prefix}.k_norm"),
                cfg.qk_norm_eps,
            )?)
        } else {
            take_optional_tensor(tensors, &format!("{prefix}.k_norm.weight"));
            None
        };
        Ok(Self {
            norm_y,
            projk,
            projv,
            k_norm,
            num_heads: cfg.num_heads as i32,
            head_dim: cfg.head_dim() as i32,
        })
    }

    /// Project raw FP32 AAT scene-memory embeddings `[N, C]` into ephemeral `[1, H, N, D]` K, V.
    fn export_memory(&self, stream: &mlx::Stream, embeddings_f32: &mlx::Array) -> Result<(mlx::Array, mlx::Array)> {
        let n = embeddings_f32.shape()[0];
        let normed = self.norm_y.forward_f32(stream, embeddings_f32)?;
        let k = self.projk.forward(stream, &normed)?;
        let mut k = stream
            .reshape(&k, &[1, n, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        if let Some(kn) = &self.k_norm {
            k = kn.forward(stream, &k)?;
        }
        let k_bhd = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;

        let v = self.projv.forward(stream, &normed)?;
        let v = stream
            .reshape(&v, &[1, n, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v_bhd = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;
        Ok((k_bhd, v_bhd))
    }

    /// Project updated FP32 language states `[Q, L_t, C]` into `[Q, H, L_t, D]` K, V.
    fn export_language(&self, stream: &mlx::Stream, lang_f32: &mlx::Array) -> Result<(mlx::Array, mlx::Array)> {
        let sh = lang_f32.shape();
        let (q, seq) = (sh[0], sh[1]);
        let normed = self.norm_y.forward_f32(stream, lang_f32)?;
        let k = self.projk.forward(stream, &normed)?;
        let mut k = stream
            .reshape(&k, &[q, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        if let Some(kn) = &self.k_norm {
            k = kn.forward(stream, &k)?;
        }
        let k_bhd = stream.transpose(&k, &[0, 2, 1, 3]).map_err(map_mlx)?;

        let v = self.projv.forward(stream, &normed)?;
        let v = stream
            .reshape(&v, &[q, seq, self.num_heads, self.head_dim])
            .map_err(map_mlx)?;
        let v_bhd = stream.transpose(&v, &[0, 2, 1, 3]).map_err(map_mlx)?;
        Ok((k_bhd, v_bhd))
    }
}

struct Mlp2F32 {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp2F32 {
    fn from_tensors(stream: &mlx::Stream, tensors: &mut BTreeMap<String, mlx::Array>, prefix: &str) -> Result<Self> {
        let fc1 = Linear::from_tensors(stream, tensors, &format!("{prefix}.0"), mlx::dtype::MLX_FLOAT32, true)?;
        let fc2 = Linear::from_tensors(stream, tensors, &format!("{prefix}.2"), mlx::dtype::MLX_FLOAT32, true)?;
        Ok(Self { fc1, fc2 })
    }

    fn forward(&self, stream: &mlx::Stream, x_f32: &mlx::Array) -> Result<mlx::Array> {
        let h = self.fc1.forward(stream, x_f32)?;
        let h = gelu_exact(stream, &h)?;
        self.fc2.forward(stream, &h)
    }
}

/// Decoupled 3D referring language grounding decoder (`GroundingDecoder`) on macOS MLX.
///
/// Runs a standalone ALiBi Jina-BERT text encoder (reading `memor.grounding_vocab` from
/// `grounding/model.safetensors` metadata with zero external `jinaai/*` files), caches
/// prompt-only text projections across decode calls, and projects its 4 per-layer scene-memory
/// KV banks **ephemerally** inside each decode call (dropping them before returning).
pub struct GroundingDecoderMlx {
    config: GroundingConfig,
    dtype: Dtype,
    stream: mlx::Stream,
    tokenizer: BertWordPieceTokenizer,
    text_encoder: JinaBertTextEncoder,
    text_projection: Linear,
    point_projection: Mlp2F32,
    rotation_projection: Option<Mlp2F32>,
    translation_projection: Option<Mlp2F32>,
    kv_exporters: Vec<GroundingLayerKvExporter>,
    language_blocks: Vec<VctBlock>,
    point_blocks: Vec<VctBlock>,
    points_norm: LayerNorm,
    readout: Linear,
    prompt_cache: Option<(Vec<String>, mlx::Array, Vec<usize>)>,
}

impl fmt::Debug for GroundingDecoderMlx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GroundingDecoderMlx")
            .field("dtype", &self.dtype)
            .field("dim", &self.config.dim)
            .field("depth", &self.config.depth)
            .field("camera_encoding", &self.config.camera_encoding)
            .field("vocab_size", &self.tokenizer.vocab_size())
            .field("prompt_cached", &self.prompt_cache.is_some())
            .finish()
    }
}

impl GroundingDecoderMlx {
    pub fn config(&self) -> &GroundingConfig {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn tokenizer(&self) -> &BertWordPieceTokenizer {
        &self.tokenizer
    }

    /// Clear cached prompt text features (prompt-only cache; scene KV is never cached).
    pub fn clear_prompt_cache(&mut self) {
        self.prompt_cache = None;
    }

    /// Load `grounding/config.json` and `grounding/model.safetensors` from a local
    /// `facebook/memor/grounding` directory.
    ///
    /// Resolves the WordPiece vocabulary from `vocab_path` if supplied, otherwise from
    /// the embedded `memor.grounding_vocab` safetensors header metadata, falling back to
    /// `grounding_dir/vocab.txt`.
    pub fn load(grounding_dir: &Path, vocab_path: Option<&Path>, dtype: Dtype) -> Result<Self> {
        let config = GroundingConfig::from_json_file(&grounding_dir.join("config.json"))?;
        let weights_path = grounding_dir.join("model.safetensors");
        let tokenizer = if let Some(vp) = vocab_path {
            BertWordPieceTokenizer::from_vocab_file(vp)?
        } else if let Some(tok) = BertWordPieceTokenizer::from_safetensors_metadata(&weights_path)? {
            tok
        } else {
            let fallback = grounding_dir.join("vocab.txt");
            if fallback.is_file() {
                BertWordPieceTokenizer::from_vocab_file(&fallback)?
            } else {
                return Err(Error::Config(format!(
                    "no WordPiece vocabulary found in {} metadata or {}",
                    weights_path.display(),
                    fallback.display()
                )));
            }
        };
        let stream = mlx::Stream::new(mlx::Device::Gpu);
        let mut tensors = stream.load_safetensors(&weights_path).map_err(map_mlx)?;
        Self::from_tensors(config, tokenizer, &mut tensors, dtype, mlx::Device::Gpu)
    }

    /// Construct from an in-memory tensor map (draining consumed `grounding_head.*` or
    /// unprefixed grounding keys).
    pub fn from_tensors(
        config: GroundingConfig,
        tokenizer: BertWordPieceTokenizer,
        tensors: &mut BTreeMap<String, mlx::Array>,
        dtype: Dtype,
        device: mlx::Device,
    ) -> Result<Self> {
        config.validate()?;
        let stream = mlx::Stream::new(device);

        let has_prefix = tensors.keys().any(|k| k.starts_with("grounding_head."));
        let pfx = if has_prefix { "grounding_head." } else { "" };

        let text_encoder =
            JinaBertTextEncoder::from_tensors(&stream, tensors, &format!("{pfx}text_encoder"), &config, dtype)?;
        let text_projection =
            Linear::from_tensors(&stream, tensors, &format!("{pfx}text_projection"), dtype.as_mlx(), true)?;
        let point_projection = Mlp2F32::from_tensors(&stream, tensors, &format!("{pfx}point_projection"))?;
        let rotation_projection = match config.camera_encoding {
            CameraEncodingType::Rotation | CameraEncodingType::RotationTranslation => Some(Mlp2F32::from_tensors(
                &stream,
                tensors,
                &format!("{pfx}rotation_projection"),
            )?),
            CameraEncodingType::None => None,
        };
        let translation_projection = match config.camera_encoding {
            CameraEncodingType::RotationTranslation => Some(Mlp2F32::from_tensors(
                &stream,
                tensors,
                &format!("{pfx}translation_projection"),
            )?),
            CameraEncodingType::None | CameraEncodingType::Rotation => None,
        };

        let mut kv_exporters = Vec::with_capacity(config.depth);
        let mut language_blocks = Vec::with_capacity(config.depth);
        let mut point_blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            kv_exporters.push(GroundingLayerKvExporter::from_tensors(
                &stream,
                tensors,
                &format!("{pfx}kv_exporters.{i}"),
                &config,
                dtype,
            )?);
            language_blocks.push(VctBlock::from_tensors_grounding(
                &stream,
                tensors,
                &format!("{pfx}language_blocks.{i}"),
                &config,
                dtype,
            )?);
            point_blocks.push(VctBlock::from_tensors_grounding(
                &stream,
                tensors,
                &format!("{pfx}point_blocks.{i}"),
                &config,
                dtype,
            )?);
        }

        let points_norm = LayerNorm::from_tensors(&stream, tensors, &format!("{pfx}points_norm"), config.norm_eps)?;
        let readout = Linear::from_tensors(
            &stream,
            tensors,
            &format!("{pfx}readout"),
            mlx::dtype::MLX_FLOAT32,
            true,
        )?;

        Ok(Self {
            config,
            dtype,
            stream,
            tokenizer,
            text_encoder,
            text_projection,
            point_projection,
            rotation_projection,
            translation_projection,
            kv_exporters,
            language_blocks,
            point_blocks,
            points_norm,
            readout,
            prompt_cache: None,
        })
    }

    /// Encode text prompts through Jina-BERT + `text_projection` into FP32 `[Q, L_t, dim]`
    /// and per-prompt unpadded token lengths (prompt-only cached).
    pub fn encode_prompts(&mut self, prompts: &[&str]) -> Result<(mlx::Array, Vec<usize>)> {
        if prompts.is_empty() {
            return Err(Error::Input("provide at least one nonempty text prompt".into()));
        }
        let trimmed: Vec<String> = prompts.iter().map(|s| s.trim().to_string()).collect();
        if trimmed.iter().any(|s| s.is_empty()) {
            return Err(Error::Input("provide at least one nonempty text prompt".into()));
        }
        if let Some((cached_prompts, cached_feats, cached_lens)) = &self.prompt_cache
            && *cached_prompts == trimmed
        {
            return Ok((cached_feats.clone(), cached_lens.clone()));
        }

        let refs: Vec<&str> = trimmed.iter().map(|s| s.as_str()).collect();
        let (input_ids, lengths, max_len) = self.tokenizer.encode_batch(&refs, self.config.text_max_length)?;
        let text_hidden = self.text_encoder.forward(&self.stream, &input_ids, &lengths, max_len)?;
        let projected = self.text_projection.forward(&self.stream, &text_hidden)?;
        let projected_f32 = if projected.dtype() == mlx::dtype::MLX_FLOAT32 {
            projected
        } else {
            self.stream
                .astype(&projected, mlx::dtype::MLX_FLOAT32)
                .map_err(map_mlx)?
        };
        projected_f32.eval().map_err(map_mlx)?;
        self.prompt_cache = Some((trimmed, projected_f32.clone(), lengths.clone()));
        Ok((projected_f32, lengths))
    }

    /// Read an `mlx::Array` to host `Vec<f32>`.
    pub fn to_f32(&self, arr: &mlx::Array) -> Result<Vec<f32>> {
        self.stream.to_f32(arr).map_err(map_mlx)
    }

    /// Score arbitrary 3D points (flat row-major `[N, 3]` in **Memor metric coordinates**)
    /// against `prompts` using `memory` (with ephemeral per-layer scene-memory KV dropped
    /// before returning).
    ///
    /// Optional `camera_poses` accepts either 1 canonical `[tx, ty, tz, qx, qy, qz, qw]` pose
    /// (broadcast to all prompts) or `prompts.len()` per-prompt poses, in Memor metric coordinates.
    pub fn decode_points(
        &mut self,
        memory: &SceneMemoryMlx,
        prompts: &[&str],
        points_memor: &[f32],
        valid_mask: Option<&[bool]>,
        camera_poses: Option<&[[f32; 7]]>,
        options: &GroundingDecodeOptions,
    ) -> Result<GroundingPrediction> {
        let emb = memory
            .embeddings_f32
            .as_ref()
            .ok_or_else(|| Error::Input("SceneMemory is empty; build or extend before grounding".into()))?;
        let emb_shape = emb.shape();
        if emb_shape.len() != 2 || emb_shape[1] != self.config.dim as i32 {
            return Err(Error::Input(format!(
                "SceneMemory embedding dim {:?} does not match grounding dim {}",
                emb_shape, self.config.dim
            )));
        }
        if options.point_batch_size == 0 {
            return Err(Error::Input("point_batch_size must be positive".into()));
        }
        if !points_memor.len().is_multiple_of(3) {
            return Err(Error::Input(format!(
                "points_memor length {} must be divisible by 3",
                points_memor.len()
            )));
        }
        let num_points = points_memor.len() / 3;
        if let Some(vm) = valid_mask
            && vm.len() != num_points
        {
            return Err(Error::Input(format!(
                "valid_mask length {} != num_points {num_points}",
                vm.len()
            )));
        }

        let (text_all, lengths) = self.encode_prompts(prompts)?;
        let prompt_strings: Vec<String> = prompts.iter().map(|s| s.trim().to_string()).collect();
        let num_prompts = prompt_strings.len();

        let canonical_cams: Option<Vec<[f32; 7]>> = match camera_poses {
            None => None,
            Some(poses) => {
                if poses.len() != 1 && poses.len() != num_prompts {
                    return Err(Error::Input(format!(
                        "camera_poses length {} must be 1 or prompts.len() ({num_prompts})",
                        poses.len()
                    )));
                }
                let mut std_poses = Vec::with_capacity(num_prompts);
                if poses.len() == 1 {
                    let p = standardize_pose_7d(poses[0])?;
                    for _ in 0..num_prompts {
                        std_poses.push(p);
                    }
                } else {
                    for &raw in poses {
                        std_poses.push(standardize_pose_7d(raw)?);
                    }
                }
                Some(std_poses)
            }
        };

        let mut eff_valid = Vec::with_capacity(num_points);
        let mut valid_indices = Vec::new();
        let mut valid_xyz = Vec::new();
        for (idx, xyz) in points_memor.as_chunks::<3>().0.iter().enumerate() {
            let finite = xyz[0].is_finite() && xyz[1].is_finite() && xyz[2].is_finite();
            let ok = finite && valid_mask.is_none_or(|m| m[idx]);
            eff_valid.push(ok);
            if ok {
                valid_indices.push(idx);
                valid_xyz.extend_from_slice(xyz);
            }
        }

        let mut logits_out = vec![f32::NAN; num_points * num_prompts];
        let mut scores_out = vec![f32::NAN; num_points * num_prompts];
        if valid_indices.is_empty() {
            return Ok(GroundingPrediction {
                prompts: prompt_strings,
                num_points,
                logits: logits_out,
                scores: scores_out,
                valid_mask: eff_valid,
                camera_pose: canonical_cams,
            });
        }

        // Optional FP32 camera conditioning [Q, C].
        let cam_emb: Option<mlx::Array> = match (&canonical_cams, &self.rotation_projection) {
            (Some(cams), Some(rot_mlp)) => {
                let q_i32 = num_prompts as i32;
                let mut q_vals = Vec::with_capacity(num_prompts * 4);
                let mut t_vals = Vec::with_capacity(num_prompts * 3);
                for c in cams {
                    t_vals.extend_from_slice(&c[0..3]);
                    q_vals.extend_from_slice(&c[3..7]);
                }
                let q_arr = mlx::Array::from_f32(&q_vals, &[q_i32, 4]);
                let mut emb_c = rot_mlp.forward(&self.stream, &q_arr)?;
                if let Some(trans_mlp) = &self.translation_projection
                    && options.use_translation
                {
                    let t_arr = mlx::Array::from_f32(&t_vals, &[q_i32, 3]);
                    let t_emb = trans_mlp.forward(&self.stream, &t_arr)?;
                    emb_c = self.stream.add(&emb_c, &t_emb).map_err(map_mlx)?;
                }
                Some(self.stream.expand_dims(&emb_c, 1).map_err(map_mlx)?)
            }
            _ => None,
        };

        let depth = self.config.depth;
        let q_i32 = num_prompts as i32;
        let c_i32 = self.config.dim as i32;
        let h_i32 = self.config.num_heads as i32;
        let d_i32 = self.config.head_dim() as i32;

        // Ephemeral per-layer scene-memory KV projection (never persisted on SceneMemoryMlx).
        let mut mem_ks = Vec::with_capacity(depth);
        let mut mem_vs = Vec::with_capacity(depth);
        for l in 0..depth {
            let (km, vm) = self.kv_exporters[l].export_memory(&self.stream, emb)?;
            mem_ks.push(km);
            mem_vs.push(vm);
        }

        // Language stream runs once across all depth layers, exporting live language KV per layer.
        let mut lang = text_all;
        let mut lang_ks = Vec::with_capacity(depth);
        let mut lang_vs = Vec::with_capacity(depth);
        for l in 0..depth {
            lang = self.language_blocks[l].forward(&self.stream, &lang, &mem_ks[l], &mem_vs[l])?;
            let (kl, vl) = self.kv_exporters[l].export_language(&self.stream, &lang)?;
            lang_ks.push(kl);
            lang_vs.push(vl);
        }
        drop(lang);

        // Stream valid 3D query points in batches through the 4 point blocks + FP32 readout.
        let num_valid = valid_indices.len();
        let mut start = 0usize;
        while start < num_valid {
            let end = (start + options.point_batch_size).min(num_valid);
            let p_cnt = (end - start) as i32;
            let xyz_arr = mlx::Array::from_f32(&valid_xyz[start * 3..end * 3], &[p_cnt, 3]);
            let pts_base = self.point_projection.forward(&self.stream, &xyz_arr)?;
            let pts_1pc = self.stream.expand_dims(&pts_base, 0).map_err(map_mlx)?;
            let mut pts = match &cam_emb {
                Some(ce) => self.stream.add(&pts_1pc, ce).map_err(map_mlx)?,
                None if num_prompts > 1 => self
                    .stream
                    .broadcast_to(&pts_1pc, &[q_i32, p_cnt, c_i32])
                    .map_err(map_mlx)?,
                None => pts_1pc,
            };

            for l in 0..depth {
                let km = &mem_ks[l];
                let vm = &mem_vs[l];
                let kl = &lang_ks[l];
                let vl = &lang_vs[l];
                pts = self.point_blocks[l].forward_with_kv_fn(&self.stream, &pts, |qt, scale| {
                    let mut per_prompt = Vec::with_capacity(num_prompts);
                    for (qi, &len_q) in lengths.iter().enumerate() {
                        let q_idx = qi as i32;
                        let qt_q = self
                            .stream
                            .slice(qt, &[q_idx, 0, 0, 0], &[q_idx + 1, h_i32, p_cnt, d_i32])
                            .map_err(map_mlx)?;
                        let kl_q = self
                            .stream
                            .slice(kl, &[q_idx, 0, 0, 0], &[q_idx + 1, h_i32, len_q as i32, d_i32])
                            .map_err(map_mlx)?;
                        let vl_q = self
                            .stream
                            .slice(vl, &[q_idx, 0, 0, 0], &[q_idx + 1, h_i32, len_q as i32, d_i32])
                            .map_err(map_mlx)?;
                        let joint_k = self.stream.concatenate(&[km, &kl_q], 2).map_err(map_mlx)?;
                        let joint_v = self.stream.concatenate(&[vm, &vl_q], 2).map_err(map_mlx)?;
                        let att_q = self
                            .stream
                            .attention(&qt_q, &joint_k, &joint_v, scale, mlx::Mask::All)
                            .map_err(map_mlx)?;
                        per_prompt.push(att_q);
                    }
                    if per_prompt.len() == 1 {
                        Ok(per_prompt.into_iter().next().unwrap())
                    } else {
                        let refs: Vec<&mlx::Array> = per_prompt.iter().collect();
                        self.stream.concatenate(&refs, 0).map_err(map_mlx)
                    }
                })?;
            }

            let normed = self.points_norm.forward_f32(&self.stream, &pts)?;
            let raw_qp1 = self.readout.forward(&self.stream, &normed)?;
            let raw_pq1 = self.stream.transpose(&raw_qp1, &[1, 0, 2]).map_err(map_mlx)?;
            let batch_logits = self.stream.to_f32(&raw_pq1).map_err(map_mlx)?;

            for (local_i, &orig_idx) in valid_indices[start..end].iter().enumerate() {
                for qi in 0..num_prompts {
                    let logit = batch_logits[local_i * num_prompts + qi];
                    if !logit.is_finite() {
                        return Err(Error::Runtime(format!(
                            "non-finite grounding logit at point {orig_idx}, prompt {qi}: {logit}"
                        )));
                    }
                    let score = 1.0 / (1.0 + (-logit).exp());
                    let out_off = orig_idx * num_prompts + qi;
                    logits_out[out_off] = logit;
                    scores_out[out_off] = score;
                }
            }
            start = end;
        }

        // Explicitly drop ephemeral scene & language KV banks before returning.
        drop(mem_ks);
        drop(mem_vs);
        drop(lang_ks);
        drop(lang_vs);

        Ok(GroundingPrediction {
            prompts: prompt_strings,
            num_points,
            logits: logits_out,
            scores: scores_out,
            valid_mask: eff_valid,
            camera_pose: canonical_cams,
        })
    }

    /// Score all world points of a `GeometryPrediction` against `prompts`.
    ///
    /// Explicitly refuses view-0-anchored (`relative_to_first_view = true`) or up-to-scale
    /// (`metric = false`) geometry; callers convert via `geometry.to_memor_coordinate(...)` first.
    pub fn decode_geometry(
        &mut self,
        memory: &SceneMemoryMlx,
        geometry: &GeometryPrediction,
        prompts: &[&str],
        camera_poses_c2w: Option<&[[[f32; 4]; 4]]>,
        options: &GroundingDecodeOptions,
    ) -> Result<GroundingPrediction> {
        if !geometry.metric || geometry.relative_to_first_view {
            return Err(Error::Input(
                "GroundingDecoderMlx::decode_geometry requires Memor metric coordinates \
                 (metric=true, relative_to_first_view=false); call \
                 geometry.to_memor_coordinate(...) first"
                    .into(),
            ));
        }
        let poses_7d = match camera_poses_c2w {
            None => None,
            Some(mats) => {
                let mut v = Vec::with_capacity(mats.len());
                for &m in mats {
                    v.push(pose_matrix_to_7d(m)?);
                }
                Some(v)
            }
        };
        self.decode_points(
            memory,
            prompts,
            &geometry.points,
            Some(&geometry.mask),
            poses_7d.as_deref(),
            options,
        )
    }
}

// ---------------------------------------------------------------------------
// Deterministic synthetic weight builder for zero-file gate tests
// ---------------------------------------------------------------------------

struct SynthBuilder {
    state: u64,
    map: BTreeMap<String, mlx::Array>,
}

impl SynthBuilder {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            map: BTreeMap::new(),
        }
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        let u = ((self.state >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn put(&mut self, name: impl Into<String>, shape: &[i32], scale: f32) {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..len).map(|_| self.next_f32(scale)).collect();
        self.map.insert(name.into(), mlx::Array::from_f32(&vals, shape));
    }

    fn put_const(&mut self, name: impl Into<String>, shape: &[i32], val: f32) {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        self.map
            .insert(name.into(), mlx::Array::from_f32(&vec![val; len], shape));
    }

    fn put_sa_block(&mut self, prefix: &str, cfg: &MemorConfig) {
        let c = cfg.embed_dim as i32;
        let m = cfg.mlp_hidden_dim as i32;
        self.put_const(format!("{prefix}.norm1.weight"), &[c], 1.0);
        self.put_const(format!("{prefix}.norm1.bias"), &[c], 0.0);
        self.put(format!("{prefix}.attn.qkv.weight"), &[3 * c, c], 0.04);
        if cfg.qkv_bias {
            self.put(format!("{prefix}.attn.qkv.bias"), &[3 * c], 0.01);
        }
        self.put(format!("{prefix}.attn.proj.weight"), &[c, c], 0.04);
        self.put(format!("{prefix}.attn.proj.bias"), &[c], 0.01);
        self.put_const(format!("{prefix}.ls1.gamma"), &[c], 0.1);
        self.put_const(format!("{prefix}.norm2.weight"), &[c], 1.0);
        self.put_const(format!("{prefix}.norm2.bias"), &[c], 0.0);
        self.put(format!("{prefix}.mlp.w12.weight"), &[2 * m, c], 0.04);
        self.put(format!("{prefix}.mlp.w12.bias"), &[2 * m], 0.01);
        self.put(format!("{prefix}.mlp.w3.weight"), &[c, m], 0.04);
        self.put(format!("{prefix}.mlp.w3.bias"), &[c], 0.01);
        self.put_const(format!("{prefix}.ls2.gamma"), &[c], 0.1);
    }

    fn put_vct_block(&mut self, prefix: &str, cfg: &MemorConfig, with_sa: bool) {
        let c = cfg.embed_dim as i32;
        let m = cfg.mlp_hidden_dim as i32;
        let hd = cfg.head_dim() as i32;
        if with_sa {
            self.put_const(format!("{prefix}.norm1.weight"), &[c], 1.0);
            self.put_const(format!("{prefix}.norm1.bias"), &[c], 0.0);
            self.put(format!("{prefix}.attn.qkv.weight"), &[3 * c, c], 0.04);
            if cfg.qkv_bias {
                self.put(format!("{prefix}.attn.qkv.bias"), &[3 * c], 0.01);
            }
            self.put(format!("{prefix}.attn.proj.weight"), &[c, c], 0.04);
            self.put(format!("{prefix}.attn.proj.bias"), &[c], 0.01);
            self.put_const(format!("{prefix}.ls1.gamma"), &[c], 0.1);
        }
        self.put_const(format!("{prefix}.norm2.weight"), &[c], 1.0);
        self.put_const(format!("{prefix}.norm2.bias"), &[c], 0.0);
        self.put(format!("{prefix}.cross_attn.projq.weight"), &[c, c], 0.04);
        if cfg.qkv_bias {
            self.put(format!("{prefix}.cross_attn.projq.bias"), &[c], 0.01);
        }
        self.put(format!("{prefix}.cross_attn.q_norm.weight"), &[hd], 0.02);
        self.put(format!("{prefix}.cross_attn.proj.weight"), &[c, c], 0.04);
        self.put(format!("{prefix}.cross_attn.proj.bias"), &[c], 0.01);
        self.put_const(format!("{prefix}.ls2.gamma"), &[c], 0.1);
        self.put_const(format!("{prefix}.norm3.weight"), &[c], 1.0);
        self.put_const(format!("{prefix}.norm3.bias"), &[c], 0.0);
        self.put(format!("{prefix}.mlp.w12.weight"), &[2 * m, c], 0.04);
        self.put(format!("{prefix}.mlp.w12.bias"), &[2 * m], 0.01);
        self.put(format!("{prefix}.mlp.w3.weight"), &[c, m], 0.04);
        self.put(format!("{prefix}.mlp.w3.bias"), &[c], 0.01);
        self.put_const(format!("{prefix}.ls3.gamma"), &[c], 0.1);
    }

    fn put_conv_stack(&mut self, prefix: &str, dim_in: [i32; 5], num_res: [usize; 5], out_ch: Option<i32>) {
        let dims = [1024i32, 256, 128, 64, 32];
        for i in 0..5 {
            self.put(
                format!("{prefix}.input_blocks.{i}.weight"),
                &[dims[i], dim_in[i], 1, 1],
                0.02,
            );
            self.put(format!("{prefix}.input_blocks.{i}.bias"), &[dims[i]], 0.01);
        }
        for (i, &count) in num_res.iter().enumerate() {
            for j in 0..count {
                self.put(
                    format!("{prefix}.res_blocks.{i}.{j}.layers.2.weight"),
                    &[dims[i], dims[i], 3, 3],
                    0.02,
                );
                self.put(format!("{prefix}.res_blocks.{i}.{j}.layers.2.bias"), &[dims[i]], 0.01);
                self.put(
                    format!("{prefix}.res_blocks.{i}.{j}.layers.5.weight"),
                    &[dims[i], dims[i], 3, 3],
                    0.02,
                );
                self.put(format!("{prefix}.res_blocks.{i}.{j}.layers.5.bias"), &[dims[i]], 0.01);
            }
        }
        for i in 0..4 {
            if i < 3 {
                self.put(
                    format!("{prefix}.resamplers.{i}.0.weight"),
                    &[dims[i], dims[i + 1], 2, 2],
                    0.02,
                );
                self.put(format!("{prefix}.resamplers.{i}.0.bias"), &[dims[i + 1]], 0.01);
                self.put(
                    format!("{prefix}.resamplers.{i}.1.weight"),
                    &[dims[i + 1], dims[i + 1], 3, 3],
                    0.02,
                );
                self.put(format!("{prefix}.resamplers.{i}.1.bias"), &[dims[i + 1]], 0.01);
            } else {
                self.put(
                    format!("{prefix}.resamplers.{i}.1.weight"),
                    &[dims[i + 1], dims[i], 3, 3],
                    0.02,
                );
                self.put(format!("{prefix}.resamplers.{i}.1.bias"), &[dims[i + 1]], 0.01);
            }
        }
        if let Some(oc) = out_ch {
            self.put(format!("{prefix}.output_blocks.4.weight"), &[oc, dims[4], 1, 1], 0.02);
            let mut ob = vec![0.0f32; oc as usize];
            if oc >= 3 {
                ob[2] = 1.5;
            }
            self.map.insert(
                format!("{prefix}.output_blocks.4.bias"),
                mlx::Array::from_f32(&ob, &[oc]),
            );
        }
    }
}

/// Build deterministic, small-magnitude synthetic weights matching the exact `facebook/memor`
/// safetensors key layout (both `dpt`/`mogev2_conv` and `linear` pointmap heads).
pub fn synthetic_tensors(cfg: &MemorConfig, seed: u64) -> BTreeMap<String, mlx::Array> {
    let mut b = SynthBuilder::new(seed);
    let c = cfg.embed_dim as i32;
    let p = cfg.patch_size as i32;
    let hd = cfg.head_dim() as i32;
    let sites = cfg.num_aat_kv_sites() as i32;

    b.put("encoder.patch_embed.proj.weight", &[c, 3, p, p], 0.05);
    b.put("encoder.patch_embed.proj.bias", &[c], 0.02);
    b.put("encoder.cls_token", &[1, 1, c], 0.05);
    if cfg.num_storage_tokens > 0 {
        b.put("encoder.storage_tokens", &[1, cfg.num_storage_tokens as i32, c], 0.05);
    }

    for i in 0..cfg.encoder_depth {
        b.put_sa_block(&format!("encoder.blocks.{i}"), cfg);
    }
    for i in 0..cfg.consolidator_depth {
        b.put_sa_block(&format!("consolidator.blocks.{i}"), cfg);
    }
    b.put("consolidator.kv_exporter.weight", &[2 * sites * c, c], 0.04);
    if cfg.qkv_bias {
        b.put("consolidator.kv_exporter.bias", &[2 * sites * c], 0.01);
    }
    b.put_const("consolidator.kv_exporter.norm_weight", &[sites * c], 1.0);
    b.put_const("consolidator.kv_exporter.norm_bias", &[sites * c], 0.0);

    b.put_const("vct_kv_exporter.norm_y.weight", &[c], 1.0);
    b.put_const("vct_kv_exporter.norm_y.bias", &[c], 0.0);
    b.put("vct_kv_exporter.projk.weight", &[c, c], 0.04);
    b.put("vct_kv_exporter.projv.weight", &[c, c], 0.04);
    if cfg.qkv_bias {
        b.put("vct_kv_exporter.projk.bias", &[c], 0.01);
        b.put("vct_kv_exporter.projv.bias", &[c], 0.01);
    }
    b.put("vct_kv_exporter.k_norm.weight", &[hd], 0.02);

    for i in 0..cfg.vct_depth {
        b.put_vct_block(&format!("pose_decoder.blocks.{i}"), cfg, true);
    }
    b.put_const("pose_decoder.norm.weight", &[c], 1.0);
    b.put_const("pose_decoder.norm.bias", &[c], 0.0);
    let ph = cfg.pose_head_hidden_dim as i32;
    b.put("pose_decoder.camera_head.mlp.0.weight", &[ph, c], 0.04);
    b.put("pose_decoder.camera_head.mlp.0.bias", &[ph], 0.01);
    for k in 1..cfg.pose_head_num_mlp_layers {
        b.put(
            format!("pose_decoder.camera_head.mlp.{}.weight", 2 * k),
            &[ph, ph],
            0.04,
        );
        b.put(format!("pose_decoder.camera_head.mlp.{}.bias", 2 * k), &[ph], 0.01);
    }
    let last_pose = 2 * cfg.pose_head_num_mlp_layers;
    b.put(
        format!("pose_decoder.camera_head.mlp.{last_pose}.weight"),
        &[7, ph],
        0.04,
    );
    b.map.insert(
        format!("pose_decoder.camera_head.mlp.{last_pose}.bias"),
        mlx::Array::from_f32(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], &[7]),
    );

    b.put("scale_decoder.scale_token", &[c], 0.05);
    for i in 0..cfg.vct_depth {
        b.put_vct_block(&format!("scale_decoder.blocks.{i}"), cfg, false);
    }
    b.put_const("scale_decoder.norm.weight", &[c], 1.0);
    b.put_const("scale_decoder.norm.bias", &[c], 0.0);
    let sh = cfg.scale_head_hidden_dim as i32;
    b.put("scale_decoder.mlp.proj.weight", &[sh, c], 0.04);
    b.put("scale_decoder.mlp.proj.bias", &[sh], 0.01);
    for k in 0..cfg.scale_head_num_mlp_layers {
        b.put(format!("scale_decoder.mlp.mlp.{k}.0.weight"), &[sh, sh], 0.04);
        b.put(format!("scale_decoder.mlp.mlp.{k}.0.bias"), &[sh], 0.01);
    }
    b.put("scale_decoder.mlp.output_proj.weight", &[1, sh], 0.04);
    b.put_const("scale_decoder.mlp.output_proj.bias", &[1], 0.0);

    for i in 0..cfg.vct_depth {
        b.put_vct_block(&format!("pointmap_decoder.blocks.{i}"), cfg, false);
    }
    b.put_const("pointmap_decoder.norm.weight", &[c], 1.0);
    b.put_const("pointmap_decoder.norm.bias", &[c], 0.0);
    b.put("pointmap_decoder.linear_head.weight", &[4 * p * p, c], 0.04);
    let mut lin_bias = vec![0.0f32; (4 * p * p) as usize];
    for val in lin_bias
        .iter_mut()
        .take((3 * p * p) as usize)
        .skip((2 * p * p) as usize)
    {
        *val = 1.5;
    }
    b.map.insert(
        "pointmap_decoder.linear_head.bias".into(),
        mlx::Array::from_f32(&lin_bias, &[4 * p * p]),
    );

    let dims = [1024i32, 256, 128, 64, 32];
    b.put_conv_stack("pointmap_decoder.head.neck", [c + 2, 2, 2, 2, 2], [0, 2, 2, 2, 0], None);
    b.put_conv_stack("pointmap_decoder.head.sub_heads.points", dims, [0, 1, 1, 1, 0], Some(3));

    b.map
}

/// Build deterministic synthetic weights for `TrackingDecoderMlx` matching `tracking/model.safetensors`.
pub fn synthetic_tracking_tensors(
    cfg: &MemorConfig,
    track_cfg: &TrackHeadConfig,
    seed: u64,
) -> BTreeMap<String, mlx::Array> {
    let mut b = SynthBuilder::new(seed);
    let c = cfg.embed_dim as i32;
    let p = cfg.patch_size as i32;
    let depth = track_cfg.resolved_depth(cfg);
    for i in 0..depth {
        b.put_vct_block(&format!("track_decoder.blocks.{i}"), cfg, false);
    }
    b.put_const("track_decoder.norm.weight", &[c], 1.0);
    b.put_const("track_decoder.norm.bias", &[c], 0.0);
    let out_rows = (track_cfg.head_channels as i32) * p * p;
    b.put("track_decoder.head.weight", &[out_rows, c], 0.04);
    b.put("track_decoder.head.bias", &[out_rows], 0.01);

    let roles = track_cfg.conditioning_frames.roles();
    match track_cfg.conditioning_combine {
        TrackConditioningCombine::ConcatMlp => {
            b.put_const("track_decoder.conditioning_norm.weight", &[c], 1.0);
            b.put_const("track_decoder.conditioning_norm.bias", &[c], 0.0);
            b.put(
                "track_decoder.conditioning_mlp.0.weight",
                &[c, (roles.len() as i32) * c],
                0.04,
            );
            b.put("track_decoder.conditioning_mlp.0.bias", &[c], 0.01);
            b.put("track_decoder.conditioning_mlp.2.weight", &[c, c], 0.04);
            b.put("track_decoder.conditioning_mlp.2.bias", &[c], 0.01);
        }
        TrackConditioningCombine::LinearSum => {
            for &role in roles {
                b.put(format!("track_decoder.{role}_time_projection.weight"), &[c, c], 0.04);
                b.put(format!("track_decoder.{role}_time_projection.bias"), &[c], 0.01);
            }
        }
    }

    b.map
}

/// Build deterministic synthetic weights for `GroundingDecoderMlx` matching `grounding/model.safetensors`.
pub fn synthetic_grounding_tensors(cfg: &GroundingConfig, seed: u64) -> BTreeMap<String, mlx::Array> {
    let mut b = SynthBuilder::new(seed);
    let c = cfg.dim as i32;
    let m = cfg.mlp_hidden_dim as i32;
    let hd = cfg.head_dim() as i32;
    let td = cfg.text_dim as i32;
    let ti = cfg.text_intermediate_size as i32;
    let tv = cfg.text_vocab_size as i32;

    b.put(
        "grounding_head.text_encoder.embeddings.word_embeddings.weight",
        &[tv, td],
        0.04,
    );
    if cfg.text_type_vocab_size > 0 {
        b.put(
            "grounding_head.text_encoder.embeddings.token_type_embeddings.weight",
            &[cfg.text_type_vocab_size as i32, td],
            0.02,
        );
    }
    b.put_const("grounding_head.text_encoder.emb_ln.weight", &[td], 1.0);
    b.put_const("grounding_head.text_encoder.emb_ln.bias", &[td], 0.0);

    for i in 0..cfg.text_num_layers {
        let lp = format!("grounding_head.text_encoder.encoder.layers.{i}");
        b.put(format!("{lp}.mixer.Wqkv.weight"), &[3 * td, td], 0.04);
        b.put(format!("{lp}.mixer.Wqkv.bias"), &[3 * td], 0.01);
        b.put(format!("{lp}.mixer.out_proj.weight"), &[td, td], 0.04);
        b.put(format!("{lp}.mixer.out_proj.bias"), &[td], 0.01);
        b.put_const(format!("{lp}.norm1.weight"), &[td], 1.0);
        b.put_const(format!("{lp}.norm1.bias"), &[td], 0.0);
        b.put(format!("{lp}.mlp.gated_layers.weight"), &[2 * ti, td], 0.04);
        b.put(format!("{lp}.mlp.wo.weight"), &[td, ti], 0.04);
        b.put(format!("{lp}.mlp.wo.bias"), &[td], 0.01);
        b.put_const(format!("{lp}.norm2.weight"), &[td], 1.0);
        b.put_const(format!("{lp}.norm2.bias"), &[td], 0.0);
    }

    b.put("grounding_head.text_projection.weight", &[c, td], 0.04);
    b.put("grounding_head.text_projection.bias", &[c], 0.01);

    b.put("grounding_head.point_projection.0.weight", &[c, 3], 0.04);
    b.put("grounding_head.point_projection.0.bias", &[c], 0.01);
    b.put("grounding_head.point_projection.2.weight", &[c, c], 0.04);
    b.put("grounding_head.point_projection.2.bias", &[c], 0.01);

    if matches!(
        cfg.camera_encoding,
        CameraEncodingType::Rotation | CameraEncodingType::RotationTranslation
    ) {
        b.put("grounding_head.rotation_projection.0.weight", &[c, 4], 0.04);
        b.put("grounding_head.rotation_projection.0.bias", &[c], 0.01);
        b.put("grounding_head.rotation_projection.2.weight", &[c, c], 0.04);
        b.put("grounding_head.rotation_projection.2.bias", &[c], 0.01);
    }
    if cfg.camera_encoding == CameraEncodingType::RotationTranslation {
        b.put("grounding_head.translation_projection.0.weight", &[c, 3], 0.04);
        b.put("grounding_head.translation_projection.0.bias", &[c], 0.01);
        b.put("grounding_head.translation_projection.2.weight", &[c, c], 0.04);
        b.put("grounding_head.translation_projection.2.bias", &[c], 0.01);
    }

    for i in 0..cfg.depth {
        let kp = format!("grounding_head.kv_exporters.{i}");
        b.put_const(format!("{kp}.norm_y.weight"), &[c], 1.0);
        b.put_const(format!("{kp}.norm_y.bias"), &[c], 0.0);
        b.put(format!("{kp}.projk.weight"), &[c, c], 0.04);
        b.put(format!("{kp}.projv.weight"), &[c, c], 0.04);
        if cfg.qkv_bias {
            b.put(format!("{kp}.projk.bias"), &[c], 0.01);
            b.put(format!("{kp}.projv.bias"), &[c], 0.01);
        }
        if cfg.qk_norm {
            b.put(format!("{kp}.k_norm.weight"), &[hd], 0.02);
        }

        for stream_name in ["language_blocks", "point_blocks"] {
            let bp = format!("grounding_head.{stream_name}.{i}");
            b.put_const(format!("{bp}.norm2.weight"), &[c], 1.0);
            b.put_const(format!("{bp}.norm2.bias"), &[c], 0.0);
            b.put(format!("{bp}.cross_attn.projq.weight"), &[c, c], 0.04);
            if cfg.qkv_bias {
                b.put(format!("{bp}.cross_attn.projq.bias"), &[c], 0.01);
            }
            if cfg.qk_norm {
                b.put(format!("{bp}.cross_attn.q_norm.weight"), &[hd], 0.02);
            }
            b.put(format!("{bp}.cross_attn.proj.weight"), &[c, c], 0.04);
            b.put(format!("{bp}.cross_attn.proj.bias"), &[c], 0.01);
            b.put_const(format!("{bp}.ls2.gamma"), &[c], 0.1);
            b.put_const(format!("{bp}.norm3.weight"), &[c], 1.0);
            b.put_const(format!("{bp}.norm3.bias"), &[c], 0.0);
            b.put(format!("{bp}.mlp.w12.weight"), &[2 * m, c], 0.04);
            b.put(format!("{bp}.mlp.w12.bias"), &[2 * m], 0.01);
            b.put(format!("{bp}.mlp.w3.weight"), &[c, m], 0.04);
            b.put(format!("{bp}.mlp.w3.bias"), &[c], 0.01);
            b.put_const(format!("{bp}.ls3.gamma"), &[c], 0.1);
        }
    }

    b.put_const("grounding_head.points_norm.weight", &[c], 1.0);
    b.put_const("grounding_head.points_norm.bias", &[c], 0.0);
    b.put("grounding_head.readout.weight", &[1, c], 0.04);
    b.put("grounding_head.readout.bias", &[1], 0.01);

    b.map
}
