//! Memor 3D scene memory and geometry decoder (Stage 1: `SceneMemory` + `GeometryDecoder`).
//!
//! Separately licensed for **noncommercial research only** (including outputs and results)
//! under Meta's FAIR Noncommercial Research License v1 and FAIR Acceptable Use Policy
//! (see `LICENSE` and `NOTICE` in this crate). Kept strictly out of all `barz` application
//! and permissive crate dependency graphs.
//!
//! Without features, this crate provides pure-Rust configuration validation, ImageNet RGB8
//! preprocessing, 2D axial RoPE tables (special-first and patch-first), uniform bin-center
//! query subsampling, MoGe v2 normalized UV plane grids, and OpenCV SE(3) / FP64-normalized
//! XYZW quaternion / pointmap coordinate math on every platform.
//!
//! Enabling `--features mlx` on macOS adds native MLX inference for Stage 1:
//! - `DINOv3Encoder` (20-layer ViT-7B/16, no final LayerNorm, special-first 2D RoPE)
//! - `SparseAAT` consolidator + `SceneMemoryMlx` (offline bidirectional `build_memory` and
//!   online causal group `extend` via `PackedKVExporter`, exact dense attention for strictly
//!   `< 32` cumulative views, rejecting cumulative `>= 32` views before state mutation, plus
//!   explicit `reset()`)
//! - `GeometryDecoderMlx` (`VCTKVExporter` + `PoseDecoder`, `ScaleDecoder`, and
//!   `PointmapDecoder` supporting both bundled `dpt`/`mogev2_conv` and `linear` heads)

use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;
use std::fmt;
use std::io::Read;
use std::path::Path;

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

/// Maximum cumulative view count supported by Stage 1 dense attention routing.
///
/// Upstream `MemorConfig::sparse_dense_below_views` defaults to `32`, so strictly
/// `< 32` cumulative views (`1..=31`) execute exact dense attention without sparse
/// block-routing approximations. Cumulative view counts `>= 32` are rejected before
/// any state mutation.
pub const MAX_DENSE_VIEWS: usize = 31;

/// Errors returned by `barz-memor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Io(String),
    Config(String),
    Input(String),
    Runtime(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(m) => write!(f, "memor i/o: {m}"),
            Error::Config(m) => write!(f, "memor config: {m}"),
            Error::Input(m) => write!(f, "memor input: {m}"),
            Error::Runtime(m) => write!(f, "memor runtime: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Interleaved RGB8 image buffer (`height * width * 3` bytes).
#[derive(Debug, Clone, Copy)]
pub struct Rgb8<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

/// Which bundled pointmap head to use inside `PointmapDecoder`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointmapHeadKind {
    /// MoGe v2 convolutional DPT pyramid (`mogev2_conv` / `dpt`).
    Dpt,
    /// Per-patch linear projection + pixel-shuffle (`linear`).
    Linear,
}

impl PointmapHeadKind {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "mogev2_conv" | "dpt" => Ok(Self::Dpt),
            "linear" => Ok(Self::Linear),
            other => Err(Error::Config(format!(
                "unsupported pointmap_head_type {other:?}; expected \"mogev2_conv\", \"dpt\", or \"linear\""
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dpt => "mogev2_conv",
            Self::Linear => "linear",
        }
    }
}

/// Memor Stage 1 architecture configuration (parsed from `facebook/memor/config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct MemorConfig {
    pub embed_dim: usize,
    pub encoder_depth: usize,
    pub consolidator_depth: usize,
    pub vct_depth: usize,
    pub num_heads: usize,
    pub mlp_hidden_dim: usize,
    pub num_storage_tokens: usize,
    pub patch_size: usize,
    pub qkv_bias: bool,
    pub layer_scale_init: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub rope_base: f32,
    pub pose_query_downsample: usize,
    pub pose_head_hidden_dim: usize,
    pub pose_head_num_mlp_layers: usize,
    pub scale_head_hidden_dim: usize,
    pub scale_head_num_mlp_layers: usize,
    pub pointmap_head_type: PointmapHeadKind,
    pub sparse_dense_below_views: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl Default for MemorConfig {
    fn default() -> Self {
        Self {
            embed_dim: 4096,
            encoder_depth: 20,
            consolidator_depth: 16,
            vct_depth: 4,
            num_heads: 32,
            mlp_hidden_dim: 8192,
            num_storage_tokens: 4,
            patch_size: 16,
            qkv_bias: false,
            layer_scale_init: 1e-5,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-6,
            rope_base: 100.0,
            pose_query_downsample: 4,
            pose_head_hidden_dim: 512,
            pose_head_num_mlp_layers: 2,
            scale_head_hidden_dim: 512,
            scale_head_num_mlp_layers: 2,
            pointmap_head_type: PointmapHeadKind::Dpt,
            sparse_dense_below_views: 32,
            image_mean: [0.485, 0.456, 0.406],
            image_std: [0.229, 0.224, 0.225],
        }
    }
}

impl MemorConfig {
    /// Parse a `config.json` string from `facebook/memor` and validate all Stage 1 invariants.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| Error::Config(format!("invalid Memor config.json: {e}")))?;
        let obj = v
            .as_object()
            .ok_or_else(|| Error::Config("config.json root must be a JSON object".into()))?;
        let def = Self::default();

        if let Some(mt) = obj.get("model_type").and_then(|x| x.as_str())
            && mt != "memor"
        {
            return Err(Error::Config(format!(
                "unsupported model_type {mt:?}; expected \"memor\""
            )));
        }

        let get_usize = |key: &str, fallback: usize| -> Result<usize> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => val
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| Error::Config(format!("{key} must be a non-negative integer"))),
            }
        };
        let get_f32 = |key: &str, fallback: f32| -> Result<f32> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => val
                    .as_f64()
                    .map(|x| x as f32)
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| Error::Config(format!("{key} must be a finite number"))),
            }
        };
        let get_bool = |key: &str, fallback: bool| -> Result<bool> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => val
                    .as_bool()
                    .ok_or_else(|| Error::Config(format!("{key} must be a boolean"))),
            }
        };
        let get_rgb = |key: &str, fallback: [f32; 3]| -> Result<[f32; 3]> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => {
                    let arr = val
                        .as_array()
                        .ok_or_else(|| Error::Config(format!("{key} must be a 3-element array")))?;
                    if arr.len() != 3 {
                        return Err(Error::Config(format!("{key} must have length 3")));
                    }
                    let mut out = [0.0f32; 3];
                    for (dst, item) in out.iter_mut().zip(arr.iter()) {
                        let n = item
                            .as_f64()
                            .map(|x| x as f32)
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| Error::Config(format!("{key} elements must be finite numbers")))?;
                        *dst = n;
                    }
                    Ok(out)
                }
            }
        };

        let embed_dim = get_usize("embed_dim", def.embed_dim)?;
        let mlp_hidden_dim = match obj.get("mlp_hidden_dim") {
            Some(serde_json::Value::Null) | None => {
                let ratio = get_f32("mlp_ratio", 3.0)?;
                let raw = ((embed_dim as f64) * (ratio as f64) * (2.0 / 3.0)) as usize;
                raw.div_ceil(128) * 128
            }
            Some(_) => get_usize("mlp_hidden_dim", def.mlp_hidden_dim)?,
        };
        let pointmap_head_type = match obj.get("pointmap_head_type") {
            None | Some(serde_json::Value::Null) => def.pointmap_head_type,
            Some(val) => {
                let s = val
                    .as_str()
                    .ok_or_else(|| Error::Config("pointmap_head_type must be a string".into()))?;
                PointmapHeadKind::parse(s)?
            }
        };

        let cfg = Self {
            embed_dim,
            encoder_depth: get_usize("encoder_depth", def.encoder_depth)?,
            consolidator_depth: get_usize("consolidator_depth", def.consolidator_depth)?,
            vct_depth: get_usize("vct_depth", def.vct_depth)?,
            num_heads: get_usize("num_heads", def.num_heads)?,
            mlp_hidden_dim,
            num_storage_tokens: get_usize("num_storage_tokens", def.num_storage_tokens)?,
            patch_size: get_usize("patch_size", def.patch_size)?,
            qkv_bias: get_bool("qkv_bias", def.qkv_bias)?,
            layer_scale_init: get_f32("layer_scale_init", def.layer_scale_init)?,
            norm_eps: get_f32("norm_eps", def.norm_eps)?,
            qk_norm_eps: get_f32("qk_norm_eps", def.qk_norm_eps)?,
            rope_base: get_f32("rope_base", def.rope_base)?,
            pose_query_downsample: get_usize("pose_query_downsample", def.pose_query_downsample)?,
            pose_head_hidden_dim: get_usize("pose_head_hidden_dim", def.pose_head_hidden_dim)?,
            pose_head_num_mlp_layers: get_usize("pose_head_num_mlp_layers", def.pose_head_num_mlp_layers)?,
            scale_head_hidden_dim: get_usize("scale_head_hidden_dim", def.scale_head_hidden_dim)?,
            scale_head_num_mlp_layers: get_usize("scale_head_num_mlp_layers", def.scale_head_num_mlp_layers)?,
            pointmap_head_type,
            sparse_dense_below_views: get_usize("sparse_dense_below_views", def.sparse_dense_below_views)?,
            image_mean: get_rgb("image_mean", def.image_mean)?,
            image_std: get_rgb("image_std", def.image_std)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
        Self::from_json_str(&text)
    }

    pub fn validate(&self) -> Result<()> {
        if self.embed_dim == 0 || self.num_heads == 0 || !self.embed_dim.is_multiple_of(self.num_heads) {
            return Err(Error::Config(format!(
                "embed_dim ({}) must be positive and divisible by num_heads ({})",
                self.embed_dim, self.num_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "head_dim ({head_dim}) must be a positive multiple of 4 for 2D axial RoPE"
            )));
        }
        if self.encoder_depth == 0 {
            return Err(Error::Config("encoder_depth must be positive".into()));
        }
        if self.consolidator_depth == 0 || !self.consolidator_depth.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "consolidator_depth ({}) must be positive and even",
                self.consolidator_depth
            )));
        }
        if self.vct_depth == 0 {
            return Err(Error::Config("vct_depth must be positive".into()));
        }
        if self.mlp_hidden_dim == 0 {
            return Err(Error::Config("mlp_hidden_dim must be positive".into()));
        }
        if self.patch_size == 0 {
            return Err(Error::Config("patch_size must be positive".into()));
        }
        if self.pose_query_downsample == 0 {
            return Err(Error::Config("pose_query_downsample must be positive".into()));
        }
        if self.pose_head_hidden_dim == 0 || self.pose_head_num_mlp_layers == 0 {
            return Err(Error::Config(
                "pose_head_hidden_dim and pose_head_num_mlp_layers must be positive".into(),
            ));
        }
        if self.scale_head_hidden_dim == 0 || self.scale_head_num_mlp_layers == 0 {
            return Err(Error::Config(
                "scale_head_hidden_dim and scale_head_num_mlp_layers must be positive".into(),
            ));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(Error::Config("norm_eps must be finite and positive".into()));
        }
        if !self.qk_norm_eps.is_finite() || self.qk_norm_eps <= 0.0 {
            return Err(Error::Config("qk_norm_eps must be finite and positive".into()));
        }
        if !self.rope_base.is_finite() || self.rope_base <= 0.0 {
            return Err(Error::Config("rope_base must be finite and positive".into()));
        }
        if self.sparse_dense_below_views < 2 {
            return Err(Error::Config(format!(
                "sparse_dense_below_views ({}) must be >= 2",
                self.sparse_dense_below_views
            )));
        }
        for (i, (&m, &s)) in self.image_mean.iter().zip(self.image_std.iter()).enumerate() {
            if !m.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(Error::Config(format!(
                    "image_mean[{i}]={m} and image_std[{i}]={s} must be finite with std > 0"
                )));
            }
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads
    }

    pub fn num_aat_kv_sites(&self) -> usize {
        self.consolidator_depth / 2
    }

    /// Maximum supported cumulative views in Stage 1 (`min(MAX_DENSE_VIEWS, sparse_dense_below_views - 1)`).
    pub fn max_dense_views(&self) -> usize {
        MAX_DENSE_VIEWS.min(self.sparse_dense_below_views.saturating_sub(1))
    }

    /// Validate an incoming batch of `new_views` appended onto `current_views`.
    ///
    /// Rejects `new_views == 0` and any cumulative total `>= sparse_dense_below_views`
    /// (or `> MAX_DENSE_VIEWS`) before any encoding or state mutation occurs.
    pub fn validate_view_addition(&self, current_views: usize, new_views: usize) -> Result<usize> {
        if new_views == 0 {
            return Err(Error::Input("expected at least 1 view, got 0".into()));
        }
        let limit = self.max_dense_views();
        let total = current_views.checked_add(new_views).ok_or_else(|| {
            Error::Input(format!(
                "cumulative view count overflow ({current_views} + {new_views})"
            ))
        })?;
        if total > limit {
            return Err(Error::Input(format!(
                "Stage 1 dense routing supports strictly fewer than {} cumulative views (max {}); \
                 cannot add {} view(s) to {} existing view(s) (total {})",
                limit + 1,
                limit,
                new_views,
                current_views,
                total
            )));
        }
        Ok(total)
    }
}

/// Validate and ImageNet-normalize a batch of RGB8 images into contiguous `[V, H, W, 3]` `f32`.
pub fn preprocess_rgb8_nhwc(views: &[Rgb8<'_>], config: &MemorConfig) -> Result<(Vec<f32>, usize, usize)> {
    if views.is_empty() {
        return Err(Error::Input("views must be non-empty".into()));
    }
    let height = views[0].height;
    let width = views[0].width;
    if height == 0 || width == 0 {
        return Err(Error::Input(format!(
            "image dimensions must be positive, got ({height}, {width})"
        )));
    }
    if !height.is_multiple_of(config.patch_size) || !width.is_multiple_of(config.patch_size) {
        return Err(Error::Input(format!(
            "image resolution ({height}, {width}) must be divisible by patch_size={}",
            config.patch_size
        )));
    }
    let expected_bytes = height
        .checked_mul(width)
        .and_then(|hw| hw.checked_mul(3))
        .ok_or_else(|| Error::Input("image dimensions overflow".into()))?;
    let mut out = Vec::with_capacity(views.len() * expected_bytes);
    let inv_255 = 1.0f32 / 255.0;
    let mean = config.image_mean;
    let inv_std = [
        1.0f32 / config.image_std[0],
        1.0f32 / config.image_std[1],
        1.0f32 / config.image_std[2],
    ];
    for (idx, img) in views.iter().enumerate() {
        if img.height != height || img.width != width {
            return Err(Error::Input(format!(
                "view {idx} resolution ({}, {}) does not match view 0 ({height}, {width})",
                img.height, img.width
            )));
        }
        if img.pixels.len() != expected_bytes {
            return Err(Error::Input(format!(
                "view {idx} pixel buffer length {} != expected {expected_bytes}",
                img.pixels.len()
            )));
        }
        for px in img.pixels.as_chunks::<3>().0 {
            out.push(((px[0] as f32) * inv_255 - mean[0]) * inv_std[0]);
            out.push(((px[1] as f32) * inv_255 - mean[1]) * inv_std[1]);
            out.push(((px[2] as f32) * inv_255 - mean[2]) * inv_std[2]);
        }
    }
    Ok((out, height, width))
}

/// Normalize `[V, 3, H, W]` floating-point RGB images in `[0, 1]` into `[V, H, W, 3]` `f32`.
///
/// Refuses non-finite inputs, empty batches, or dimensions not divisible by `patch_size`.
pub fn normalize_f32_nchw_to_nhwc(
    nchw: &[f32],
    num_views: usize,
    height: usize,
    width: usize,
    config: &MemorConfig,
) -> Result<Vec<f32>> {
    if num_views == 0 || height == 0 || width == 0 {
        return Err(Error::Input(format!(
            "invalid image batch shape ({num_views}, 3, {height}, {width})"
        )));
    }
    if !height.is_multiple_of(config.patch_size) || !width.is_multiple_of(config.patch_size) {
        return Err(Error::Input(format!(
            "image resolution ({height}, {width}) must be divisible by patch_size={}",
            config.patch_size
        )));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| Error::Input("image dimensions overflow".into()))?;
    let expected = num_views
        .checked_mul(3)
        .and_then(|n| n.checked_mul(hw))
        .ok_or_else(|| Error::Input("image buffer size overflow".into()))?;
    if nchw.len() != expected {
        return Err(Error::Input(format!(
            "nchw length {} != expected {expected} for ({num_views}, 3, {height}, {width})",
            nchw.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    let mean = config.image_mean;
    let std = config.image_std;
    for v in 0..num_views {
        let base_in = v * 3 * hw;
        let base_out = v * hw * 3;
        for c in 0..3 {
            let chan = &nchw[base_in + c * hw..base_in + (c + 1) * hw];
            let m = mean[c];
            let s = std[c];
            for (p, &val) in chan.iter().enumerate() {
                if !val.is_finite() {
                    return Err(Error::Input(format!(
                        "non-finite input pixel at view={v}, channel={c}, pixel={p}: {val}"
                    )));
                }
                out[base_out + p * 3 + c] = (val - m) / s;
            }
        }
    }
    Ok(out)
}

/// Construct the FP32 DINOv3 rotary periods vector of length `head_dim / 4`:
/// `periods[k] = rope_base^(2 * k / (head_dim / 2))`.
pub fn make_rope_periods(head_dim: usize, rope_base: f32) -> Result<Vec<f32>> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(Error::Config(format!(
            "head_dim ({head_dim}) must be a positive multiple of 4"
        )));
    }
    if !rope_base.is_finite() || rope_base <= 0.0 {
        return Err(Error::Config(format!(
            "rope_base ({rope_base}) must be finite and positive"
        )));
    }
    let quarter = head_dim / 4;
    let half = (head_dim / 2) as f32;
    let mut periods = Vec::with_capacity(quarter);
    for k in 0..quarter {
        let exp = (2.0 * (k as f32)) / half;
        periods.push(rope_base.powf(exp));
    }
    Ok(periods)
}

/// Precomputed per-view 2D axial RoPE cosine and sine tables (`[tokens_per_view, head_dim / 2]`).
#[derive(Debug, Clone, PartialEq)]
pub struct RopeTables2d {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub tokens_per_view: usize,
    pub half_dim: usize,
}

/// Build per-view 2D axial RoPE tables matching `memor/kernels/rope.py`.
///
/// - Patch coordinates are bin centers in `[-1, 1]`:
///   `y = ((row + 0.5) / grid_h) * 2 - 1`, `x = ((col + 0.5) / grid_w) * 2 - 1`.
/// - First quarter of channels uses `y`, second quarter uses `x`, paired with the second
///   half of `head_dim` under `(a*cos - b*sin, a*sin + b*cos)`.
/// - Special tokens (`special_len`, leading when `specials_first == true`, trailing when
///   `specials_first == false`) have `cos = 1.0, sin = 0.0` (unrotated).
pub fn rope_tables_2d(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    rope_base: f32,
    special_len: usize,
    specials_first: bool,
) -> Result<RopeTables2d> {
    if grid_h == 0 || grid_w == 0 {
        return Err(Error::Input(format!("invalid patch grid ({grid_h}, {grid_w})")));
    }
    let periods = make_rope_periods(head_dim, rope_base)?;
    let quarter = head_dim / 4;
    let half = head_dim / 2;
    let patch_count = grid_h * grid_w;
    let tokens_per_view = patch_count + special_len;
    let mut cos = vec![1.0f32; tokens_per_view * half];
    let mut sin = vec![0.0f32; tokens_per_view * half];
    let patch_offset = if specials_first { special_len } else { 0 };

    for r in 0..grid_h {
        let y = (((r as f32) + 0.5) / (grid_h as f32)) * 2.0 - 1.0;
        for c in 0..grid_w {
            let x = (((c as f32) + 0.5) / (grid_w as f32)) * 2.0 - 1.0;
            let row = patch_offset + r * grid_w + c;
            let base = row * half;
            for (k, &period) in periods.iter().enumerate() {
                let angle_y = TAU * y / period;
                let angle_x = TAU * x / period;
                cos[base + k] = angle_y.cos();
                sin[base + k] = angle_y.sin();
                cos[base + quarter + k] = angle_x.cos();
                sin[base + quarter + k] = angle_x.sin();
            }
        }
    }

    Ok(RopeTables2d {
        cos,
        sin,
        tokens_per_view,
        half_dim: half,
    })
}

/// Uniform bin-center sample indices `min(floor((i + 0.5) * input_size / output_size), input_size - 1)`
/// matching `memor/models/decoders.py::_uniform_grid_indices`.
pub fn uniform_grid_indices(input_size: usize, output_size: usize) -> Result<Vec<i32>> {
    if input_size == 0 || output_size == 0 {
        return Err(Error::Input(format!(
            "uniform_grid_indices requires positive sizes, got ({input_size}, {output_size})"
        )));
    }
    let max_idx = (input_size - 1) as i32;
    let mut out = Vec::with_capacity(output_size);
    for i in 0..output_size {
        let idx = (((i as f32) + 0.5) * (input_size as f32) / (output_size as f32)).floor() as i32;
        out.push(idx.clamp(0, max_idx));
    }
    Ok(out)
}

/// MoGe v2 normalized image-plane UV coordinates in row-major `[H, W, 2]` layout
/// matching `memor/models/decoders.py::normalized_view_plane_uv`.
pub fn normalized_view_plane_uv(width: usize, height: usize, aspect_ratio: f32) -> Result<Vec<f32>> {
    if width == 0 || height == 0 || !aspect_ratio.is_finite() || aspect_ratio <= 0.0 {
        return Err(Error::Input(format!(
            "invalid UV grid parameters width={width}, height={height}, aspect_ratio={aspect_ratio}"
        )));
    }
    let denom = (1.0f32 + aspect_ratio * aspect_ratio).sqrt();
    let span_x = aspect_ratio / denom;
    let span_y = 1.0f32 / denom;
    let max_u = span_x * ((width - 1) as f32) / (width as f32);
    let max_v = span_y * ((height - 1) as f32) / (height as f32);

    let mut us = Vec::with_capacity(width);
    if width == 1 {
        us.push(0.0f32);
    } else {
        let steps = (width - 1) as f32;
        for i in 0..width {
            let t = (i as f32) / steps;
            us.push(-max_u + (2.0 * max_u) * t);
        }
    }

    let mut vs = Vec::with_capacity(height);
    if height == 1 {
        vs.push(0.0f32);
    } else {
        let steps = (height - 1) as f32;
        for j in 0..height {
            let t = (j as f32) / steps;
            vs.push(-max_v + (2.0 * max_v) * t);
        }
    }

    let mut out = Vec::with_capacity(height * width * 2);
    for &v in &vs {
        for &u in &us {
            out.push(u);
            out.push(v);
        }
    }
    Ok(out)
}

/// Normalize a raw 7D camera pose `[tx, ty, tz, qx, qy, qz, qw]` using IEEE FP64 quaternion
/// normalization matching `CameraHead.forward` (`quat / norm(quat).clamp_min(1e-8)`).
pub fn normalize_pose_7d_f64(raw: [f32; 7]) -> [f32; 7] {
    let qx = raw[3] as f64;
    let qy = raw[4] as f64;
    let qz = raw[5] as f64;
    let qw = raw[6] as f64;
    let norm = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt().max(1e-8);
    [
        raw[0],
        raw[1],
        raw[2],
        (qx / norm) as f32,
        (qy / norm) as f32,
        (qz / norm) as f32,
        (qw / norm) as f32,
    ]
}

/// Convert an XYZW quaternion to a 3×3 rotation matrix (row-major).
pub fn quaternion_to_rotation_matrix(quat: [f32; 4]) -> [[f32; 3]; 3] {
    let norm = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3])
        .sqrt()
        .max(1e-12);
    let x = quat[0] / norm;
    let y = quat[1] / norm;
    let z = quat[2] / norm;
    let w = quat[3] / norm;

    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

/// Convert a 3×3 rotation matrix to a canonical XYZW unit quaternion (`w >= 0`),
/// matching `memor/utils/geometry.py::rotation_matrix_to_quaternion`.
pub fn rotation_matrix_to_quaternion(m: [[f32; 3]; 3]) -> [f32; 4] {
    let sqrt_pos = |x: f32| if x > 0.0 { x.sqrt() } else { 0.0 };
    let q_abs = [
        sqrt_pos(1.0 + m[0][0] + m[1][1] + m[2][2]),
        sqrt_pos(1.0 + m[0][0] - m[1][1] - m[2][2]),
        sqrt_pos(1.0 - m[0][0] + m[1][1] - m[2][2]),
        sqrt_pos(1.0 - m[0][0] - m[1][1] + m[2][2]),
    ];
    let quat_by_rijk = [
        [
            q_abs[0] * q_abs[0],
            m[2][1] - m[1][2],
            m[0][2] - m[2][0],
            m[1][0] - m[0][1],
        ],
        [
            m[2][1] - m[1][2],
            q_abs[1] * q_abs[1],
            m[1][0] + m[0][1],
            m[0][2] + m[2][0],
        ],
        [
            m[0][2] - m[2][0],
            m[1][0] + m[0][1],
            q_abs[2] * q_abs[2],
            m[1][2] + m[2][1],
        ],
        [
            m[1][0] - m[0][1],
            m[2][0] + m[0][2],
            m[2][1] + m[1][2],
            q_abs[3] * q_abs[3],
        ],
    ];
    let mut best = 0usize;
    for i in 1..4 {
        if q_abs[i] > q_abs[best] {
            best = i;
        }
    }
    let denom = 2.0 * q_abs[best].max(0.1);
    let wxyz = [
        quat_by_rijk[best][0] / denom,
        quat_by_rijk[best][1] / denom,
        quat_by_rijk[best][2] / denom,
        quat_by_rijk[best][3] / denom,
    ];
    let mut xyzw = [wxyz[1], wxyz[2], wxyz[3], wxyz[0]];
    let norm = (xyzw[0] * xyzw[0] + xyzw[1] * xyzw[1] + xyzw[2] * xyzw[2] + xyzw[3] * xyzw[3])
        .sqrt()
        .max(1e-12);
    for c in &mut xyzw {
        *c /= norm;
    }
    if xyzw[3] < 0.0 {
        for c in &mut xyzw {
            *c = -*c;
        }
    }
    xyzw
}

/// Convert a 7D `[tx, ty, tz, qx, qy, qz, qw]` pose to a 4×4 SE(3) matrix (row-major).
pub fn pose_7d_to_matrix(pose: [f32; 7]) -> [[f32; 4]; 4] {
    let r = quaternion_to_rotation_matrix([pose[3], pose[4], pose[5], pose[6]]);
    [
        [r[0][0], r[0][1], r[0][2], pose[0]],
        [r[1][0], r[1][1], r[1][2], pose[1]],
        [r[2][0], r[2][1], r[2][2], pose[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Closed-form SE(3) rigid inverse `[[R^T, -R^T t], [0, 1]]`.
pub fn closed_form_pose_inverse(se3: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let t = [se3[0][3], se3[1][3], se3[2][3]];
    let mut inv = [[0.0f32; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            inv[i][j] = se3[j][i];
        }
        inv[i][3] = -(inv[i][0] * t[0] + inv[i][1] * t[1] + inv[i][2] * t[2]);
    }
    inv[3][3] = 1.0;
    inv
}

/// Multiply two 4×4 matrices.
pub fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    out
}

/// Transform `[V, H, W, 3]` camera-frame points to world space using `[V, 4, 4]` `c2w` matrices.
pub fn transform_points_se3(
    local_points: &[f32],
    num_views: usize,
    height: usize,
    width: usize,
    camera_to_world: &[[[f32; 4]; 4]],
) -> Result<Vec<f32>> {
    if camera_to_world.len() != num_views {
        return Err(Error::Input(format!(
            "camera_to_world len {} != num_views {num_views}",
            camera_to_world.len()
        )));
    }
    let per_view = height
        .checked_mul(width)
        .and_then(|hw| hw.checked_mul(3))
        .ok_or_else(|| Error::Input("pointmap dimensions overflow".into()))?;
    let expected = num_views
        .checked_mul(per_view)
        .ok_or_else(|| Error::Input("pointmap size overflow".into()))?;
    if local_points.len() != expected {
        return Err(Error::Input(format!(
            "local_points length {} != expected {expected}",
            local_points.len()
        )));
    }
    let mut world = vec![0.0f32; expected];
    for v in 0..num_views {
        let m = camera_to_world[v];
        let src = &local_points[v * per_view..(v + 1) * per_view];
        let dst = &mut world[v * per_view..(v + 1) * per_view];
        for (p_in, p_out) in src.as_chunks::<3>().0.iter().zip(dst.as_chunks_mut::<3>().0.iter_mut()) {
            let x = p_in[0];
            let y = p_in[1];
            let z = p_in[2];
            p_out[0] = m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3];
            p_out[1] = m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3];
            p_out[2] = m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3];
        }
    }
    Ok(world)
}

/// Build the `[V, H, W]` boolean validity mask: finite local & world XYZ and positive z-depth.
pub fn valid_pointmap_mask(local_points: &[f32], world_points: &[f32]) -> Result<Vec<bool>> {
    if local_points.len() != world_points.len() || !local_points.len().is_multiple_of(3) {
        return Err(Error::Input(format!(
            "pointmap length mismatch: local={}, world={}",
            local_points.len(),
            world_points.len()
        )));
    }
    let mut mask = Vec::with_capacity(local_points.len() / 3);
    for (loc, wrd) in local_points
        .as_chunks::<3>()
        .0
        .iter()
        .zip(world_points.as_chunks::<3>().0.iter())
    {
        let ok = loc[0].is_finite()
            && loc[1].is_finite()
            && loc[2].is_finite()
            && wrd[0].is_finite()
            && wrd[1].is_finite()
            && wrd[2].is_finite()
            && loc[2] > 0.0;
        mask.push(ok);
    }
    Ok(mask)
}

/// Options controlling `GeometryDecoder` coordinate conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Apply the decoded scalar metric scale factor (meters) to poses and pointmaps.
    pub metric: bool,
    /// Express camera poses and world pointmaps relative to view 0 (`c2w[0] = I`).
    pub relative_to_first_view: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            metric: true,
            relative_to_first_view: true,
        }
    }
}

/// Decoded camera-to-world poses (OpenCV axes: +X right, +Y down, +Z forward).
#[derive(Debug, Clone, PartialEq)]
pub struct PosePrediction {
    pub camera_to_world: Vec<[[f32; 4]; 4]>,
    pub translation: Vec<[f32; 3]>,
    pub quaternion: Vec<[f32; 4]>,
    pub scale: Option<f32>,
    pub metric: bool,
    pub relative_to_first_view: bool,
    pub first_view_to_memor: [[f32; 4]; 4],
}

/// Full 3D geometry prediction combining poses, metric scale, local/world pointmaps, and validity mask.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryPrediction {
    pub num_views: usize,
    pub height: usize,
    pub width: usize,
    pub camera_to_world: Vec<[[f32; 4]; 4]>,
    pub translation: Vec<[f32; 3]>,
    pub quaternion: Vec<[f32; 4]>,
    /// Row-major `[V, H, W, 3]` camera-frame XYZ points.
    pub local_points: Vec<f32>,
    /// Row-major `[V, H, W, 3]` world-frame XYZ points.
    pub points: Vec<f32>,
    /// Row-major `[V, H, W]` finite positive-depth validity mask.
    pub mask: Vec<bool>,
    pub scale: Option<f32>,
    pub metric: bool,
    pub relative_to_first_view: bool,
    pub first_view_to_memor: [[f32; 4]; 4],
}

/// Assemble a `PosePrediction` from raw per-view FP64-normalized 7D poses and an optional
/// anchor view-0 7D pose (used when `relative_to_first_view == true`).
pub fn build_pose_prediction(
    raw_poses_7d: &[[f32; 7]],
    anchor_view0_7d: [f32; 7],
    effective_scale: Option<f32>,
    options: DecodeOptions,
) -> Result<PosePrediction> {
    if raw_poses_7d.is_empty() {
        return Err(Error::Input("raw_poses_7d must be non-empty".into()));
    }
    if let Some(s) = effective_scale
        && !s.is_finite()
    {
        return Err(Error::Runtime(format!("non-finite metric scale: {s}")));
    }
    let scale_pose = |mut p: [f32; 7]| -> [f32; 7] {
        if let Some(s) = effective_scale {
            p[0] *= s;
            p[1] *= s;
            p[2] *= s;
        }
        p
    };
    let anchor_c2w = pose_7d_to_matrix(scale_pose(anchor_view0_7d));
    let inv_anchor = closed_form_pose_inverse(anchor_c2w);
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    let mut camera_to_world = Vec::with_capacity(raw_poses_7d.len());
    let mut translation = Vec::with_capacity(raw_poses_7d.len());
    let mut quaternion = Vec::with_capacity(raw_poses_7d.len());
    for &raw in raw_poses_7d {
        let scaled = scale_pose(raw);
        let mat = pose_7d_to_matrix(scaled);
        if options.relative_to_first_view {
            let rel = mat4_mul(inv_anchor, mat);
            let rot = [
                [rel[0][0], rel[0][1], rel[0][2]],
                [rel[1][0], rel[1][1], rel[1][2]],
                [rel[2][0], rel[2][1], rel[2][2]],
            ];
            translation.push([rel[0][3], rel[1][3], rel[2][3]]);
            quaternion.push(rotation_matrix_to_quaternion(rot));
            camera_to_world.push(rel);
        } else {
            translation.push([scaled[0], scaled[1], scaled[2]]);
            quaternion.push([scaled[3], scaled[4], scaled[5], scaled[6]]);
            camera_to_world.push(mat);
        }
    }

    Ok(PosePrediction {
        camera_to_world,
        translation,
        quaternion,
        scale: effective_scale,
        metric: options.metric,
        relative_to_first_view: options.relative_to_first_view,
        first_view_to_memor: if options.relative_to_first_view {
            anchor_c2w
        } else {
            identity
        },
    })
}

// ---------------------------------------------------------------------------
// Stage 2: 4D Point Tracking configuration, coordinate math, and predictions
// ---------------------------------------------------------------------------

/// Which per-view summary token feeds the 4D track decoder's query conditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackFrameToken {
    Cls,
    PatchMean,
    MemoryMean,
    MemoryCls,
}

impl TrackFrameToken {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "cls" => Ok(Self::Cls),
            "patch_mean" => Ok(Self::PatchMean),
            "memory_mean" => Ok(Self::MemoryMean),
            "memory_cls" => Ok(Self::MemoryCls),
            other => Err(Error::Config(format!("unsupported track frame_token {other:?}"))),
        }
    }
}

/// Which frame roles condition the 4D track decoder queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackConditioningFrames {
    Tgt,
    SrcTgt,
    SrcTgtCam,
}

impl TrackConditioningFrames {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "tgt" => Ok(Self::Tgt),
            "src_tgt" => Ok(Self::SrcTgt),
            "src_tgt_cam" => Ok(Self::SrcTgtCam),
            other => Err(Error::Config(format!(
                "unsupported track conditioning_frames {other:?}"
            ))),
        }
    }

    pub fn roles(self) -> &'static [&'static str] {
        match self {
            Self::Tgt => &["target"],
            Self::SrcTgt => &["source", "target"],
            Self::SrcTgtCam => &["source", "target", "cam"],
        }
    }

    pub fn uses_cam(self) -> bool {
        matches!(self, Self::SrcTgtCam)
    }
}

/// How conditioning role tokens are combined into a per-query conditioning vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackConditioningCombine {
    LinearSum,
    ConcatMlp,
}

impl TrackConditioningCombine {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "linear_sum" => Ok(Self::LinearSum),
            "concat_mlp" => Ok(Self::ConcatMlp),
            other => Err(Error::Config(format!(
                "unsupported track conditioning_combine {other:?}"
            ))),
        }
    }
}

/// Whether predicted UV coordinates are offsets from source pixel `(u, v)` or absolute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackUvTarget {
    Offset,
    Absolute,
}

impl TrackUvTarget {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "offset" => Ok(Self::Offset),
            "absolute" => Ok(Self::Absolute),
            other => Err(Error::Config(format!("unsupported track uv_target {other:?}"))),
        }
    }
}

/// Architecture configuration for the 4D point-tracking decoder (`tracking/config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct TrackHeadConfig {
    pub head_channels: usize,
    pub frame_token: TrackFrameToken,
    pub conditioning_frames: TrackConditioningFrames,
    pub conditioning_combine: TrackConditioningCombine,
    pub uv_target: TrackUvTarget,
    pub uv_mean: [f32; 2],
    pub uv_std: [f32; 2],
    pub displacement_eps: f32,
    pub depth: Option<usize>,
}

impl Default for TrackHeadConfig {
    fn default() -> Self {
        Self {
            head_channels: 10,
            frame_token: TrackFrameToken::PatchMean,
            conditioning_frames: TrackConditioningFrames::SrcTgtCam,
            conditioning_combine: TrackConditioningCombine::ConcatMlp,
            uv_target: TrackUvTarget::Offset,
            uv_mean: [0.0, 0.0],
            uv_std: [1.0, 1.0],
            displacement_eps: 1e-4,
            depth: None,
        }
    }
}

impl TrackHeadConfig {
    pub fn from_json_str(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| Error::Config(format!("invalid tracking config.json: {e}")))?;
        let root = v
            .as_object()
            .ok_or_else(|| Error::Config("tracking config.json root must be an object".into()))?;
        let obj = match root.get("track_head").and_then(|x| x.as_object()) {
            Some(inner) => inner,
            None => root,
        };
        let def = Self::default();
        let get_str = |key: &str| -> Result<Option<&str>> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(val) => val
                    .as_str()
                    .map(Some)
                    .ok_or_else(|| Error::Config(format!("{key} must be a string"))),
            }
        };
        let get_pair = |key: &str, fallback: [f32; 2]| -> Result<[f32; 2]> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => {
                    let arr = val
                        .as_array()
                        .ok_or_else(|| Error::Config(format!("{key} must be a 2-element array")))?;
                    if arr.len() != 2 {
                        return Err(Error::Config(format!("{key} must have length 2")));
                    }
                    let mut out = [0.0f32; 2];
                    for (dst, item) in out.iter_mut().zip(arr.iter()) {
                        let n = item
                            .as_f64()
                            .map(|x| x as f32)
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| Error::Config(format!("{key} elements must be finite")))?;
                        *dst = n;
                    }
                    Ok(out)
                }
            }
        };

        let head_channels = match obj.get("head_channels") {
            None | Some(serde_json::Value::Null) => def.head_channels,
            Some(val) => val
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| Error::Config("head_channels must be a non-negative integer".into()))?,
        };
        let depth = match obj.get("depth") {
            None | Some(serde_json::Value::Null) => None,
            Some(val) => Some(
                val.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| Error::Config("depth must be a positive integer or null".into()))?,
            ),
        };
        let displacement_eps = match obj.get("displacement_eps") {
            None | Some(serde_json::Value::Null) => def.displacement_eps,
            Some(val) => val
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite())
                .ok_or_else(|| Error::Config("displacement_eps must be finite".into()))?,
        };

        let cfg = Self {
            head_channels,
            frame_token: match get_str("frame_token")? {
                Some(s) => TrackFrameToken::parse(s)?,
                None => def.frame_token,
            },
            conditioning_frames: match get_str("conditioning_frames")? {
                Some(s) => TrackConditioningFrames::parse(s)?,
                None => def.conditioning_frames,
            },
            conditioning_combine: match get_str("conditioning_combine")? {
                Some(s) => TrackConditioningCombine::parse(s)?,
                None => def.conditioning_combine,
            },
            uv_target: match get_str("uv_target")? {
                Some(s) => TrackUvTarget::parse(s)?,
                None => def.uv_target,
            },
            uv_mean: get_pair("uv_mean", def.uv_mean)?,
            uv_std: get_pair("uv_std", def.uv_std)?,
            displacement_eps,
            depth,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
        Self::from_json_str(&text)
    }

    pub fn validate(&self) -> Result<()> {
        if self.head_channels != 4 && self.head_channels != 10 {
            return Err(Error::Config(format!(
                "TrackHeadConfig.head_channels must be 4 or 10, got {}",
                self.head_channels
            )));
        }
        if !self.displacement_eps.is_finite() || self.displacement_eps <= 0.0 {
            return Err(Error::Config(format!(
                "displacement_eps must be finite and positive, got {}",
                self.displacement_eps
            )));
        }
        if let Some(d) = self.depth
            && d == 0
        {
            return Err(Error::Config("TrackHeadConfig.depth must be positive".into()));
        }
        for &v in self.uv_mean.iter().chain(self.uv_std.iter()) {
            if !v.is_finite() {
                return Err(Error::Config("uv_mean and uv_std must be finite".into()));
            }
        }
        Ok(())
    }

    pub fn has_auxiliary_outputs(&self) -> bool {
        self.head_channels == 10
    }

    pub fn resolved_depth(&self, model_cfg: &MemorConfig) -> usize {
        self.depth.unwrap_or(model_cfg.vct_depth)
    }
}

/// Camera coordinate frame selector for 4D point tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackCameraFrame {
    Source,
    Target,
    View(usize),
}

/// One sparse pixel query `(source_view, u, v)` in pixel coordinates (`u` along width, `v` along height).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackQuery {
    pub source_view: usize,
    pub u: f32,
    pub v: f32,
}

/// Options controlling `TrackingDecoder` decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackDecodeOptions {
    /// Target view indices to decode (`None` decodes all views `0..num_views`).
    pub target_views: Option<Vec<usize>>,
    /// Camera coordinate frame for `src_tgt_cam` heads (default `Source`).
    pub camera_view: TrackCameraFrame,
    /// Scale 3D points and 3D displacements to metric meters.
    pub metric: bool,
    /// Optional explicit metric scale override; when `None` and `metric == true`, uses
    /// `GeometryDecoderMlx::decode_scale(memory)`.
    pub scale: Option<f32>,
}

impl Default for TrackDecodeOptions {
    fn default() -> Self {
        Self {
            target_views: None,
            camera_view: TrackCameraFrame::Source,
            metric: true,
            scale: None,
        }
    }
}

/// Invert the 4D track head's radial-log 3D displacement into Euclidean 3D space:
/// `rho(d) = (d / ||d||) * log1p(||d|| / eps)` -> `d = (rho / ||rho||) * eps * expm1(||rho||)`.
pub fn invert_radial_log_displacement(rho: [f32; 3], eps: f32) -> [f32; 3] {
    let radius = (rho[0] * rho[0] + rho[1] * rho[1] + rho[2] * rho[2]).sqrt();
    let scale = if radius < 1e-4 {
        eps
    } else {
        let clamped = radius.min(20.0);
        eps * clamped.exp_m1() / clamped
    };
    [rho[0] * scale, rho[1] * scale, rho[2] * scale]
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Unpacked physical outputs from a raw 4-channel or 10-channel track head tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct UnpackedTracks {
    pub points: Vec<f32>,
    pub visibility: Vec<f32>,
    pub confidence: Option<Vec<f32>>,
    pub uv: Option<Vec<f32>>,
    pub displacement: Option<Vec<f32>>,
}

/// Unpack raw FP32 `[T, N, head_channels]` track head predictions into physical quantities,
/// refusing any non-finite input or output value.
pub fn unpack_track_channels(
    raw: &[f32],
    num_targets: usize,
    source_uv_per_slot: &[[f32; 2]],
    width: usize,
    height: usize,
    cfg: &TrackHeadConfig,
    effective_scale: Option<f32>,
) -> Result<UnpackedTracks> {
    cfg.validate()?;
    let ch = cfg.head_channels;
    let slots = source_uv_per_slot.len();
    let total_entries = num_targets
        .checked_mul(slots)
        .ok_or_else(|| Error::Input("track output size overflow".into()))?;
    let expected = total_entries
        .checked_mul(ch)
        .ok_or_else(|| Error::Input("track raw channel count overflow".into()))?;
    if raw.len() != expected {
        return Err(Error::Input(format!(
            "raw track buffer len {} != expected {expected} (T={num_targets}, N={slots}, C={ch})",
            raw.len()
        )));
    }
    if let Some(s) = effective_scale
        && !s.is_finite()
    {
        return Err(Error::Runtime(format!("non-finite metric scale: {s}")));
    }
    let scale_mul = effective_scale.unwrap_or(1.0);
    let w_f = width as f32;
    let h_f = height as f32;
    let aux = cfg.has_auxiliary_outputs();

    let mut points = Vec::with_capacity(total_entries * 3);
    let mut visibility = Vec::with_capacity(total_entries);
    let mut confidence = aux.then(|| Vec::with_capacity(total_entries));
    let mut uv = aux.then(|| Vec::with_capacity(total_entries * 2));
    let mut displacement = aux.then(|| Vec::with_capacity(total_entries * 3));

    for idx in 0..total_entries {
        let row = &raw[idx * ch..(idx + 1) * ch];
        for &val in row {
            if !val.is_finite() {
                return Err(Error::Runtime(format!(
                    "non-finite raw track output at entry {idx}: {val}"
                )));
            }
        }
        let px = row[0] * scale_mul;
        let py = row[1] * scale_mul;
        let pz = row[2] * scale_mul;
        if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
            return Err(Error::Runtime(format!("non-finite scaled track point at entry {idx}")));
        }
        points.push(px);
        points.push(py);
        points.push(pz);

        if aux {
            confidence.as_mut().unwrap().push(sigmoid_f32(row[3]));
            let mut u = (row[4] * cfg.uv_std[0] + cfg.uv_mean[0]) * w_f;
            let mut v = (row[5] * cfg.uv_std[1] + cfg.uv_mean[1]) * h_f;
            if cfg.uv_target == TrackUvTarget::Offset {
                let src = source_uv_per_slot[idx % slots];
                u += src[0];
                v += src[1];
            }
            if !u.is_finite() || !v.is_finite() {
                return Err(Error::Runtime(format!("non-finite track UV at entry {idx}")));
            }
            let uv_out = uv.as_mut().unwrap();
            uv_out.push(u);
            uv_out.push(v);

            visibility.push(sigmoid_f32(row[6]));

            let disp = invert_radial_log_displacement([row[7], row[8], row[9]], cfg.displacement_eps);
            let dx = disp[0] * scale_mul;
            let dy = disp[1] * scale_mul;
            let dz = disp[2] * scale_mul;
            if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
                return Err(Error::Runtime(format!("non-finite track displacement at entry {idx}")));
            }
            let disp_out = displacement.as_mut().unwrap();
            disp_out.push(dx);
            disp_out.push(dy);
            disp_out.push(dz);
        } else {
            visibility.push(sigmoid_f32(row[3]));
        }
    }

    Ok(UnpackedTracks {
        points,
        visibility,
        confidence,
        uv,
        displacement,
    })
}

/// Decoded 4D point tracks: sparse `(T, K, ...)` or dense `(T, H, W, ...)`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackPrediction {
    pub num_target_views: usize,
    pub height: usize,
    pub width: usize,
    /// `Some(K)` for sparse queries; `None` for dense `(T, H, W, ...)` predictions.
    pub num_queries: Option<usize>,
    /// Row-major `[T, K, 3]` (sparse) or `[T, H, W, 3]` (dense) 3D points.
    pub points: Vec<f32>,
    /// Row-major `[T, K]` or `[T, H, W]` sigmoid visibility probabilities in `[0, 1]`.
    pub visibility: Vec<f32>,
    /// Optional sigmoid confidence probabilities (present for 10-channel heads).
    pub confidence: Option<Vec<f32>>,
    /// Optional pixel-space `[..., 2]` `(u, v)` coordinates (present for 10-channel heads).
    pub uv: Option<Vec<f32>>,
    /// Optional radial-log-inverted Euclidean `[..., 3]` 3D displacements (10-channel heads).
    pub displacement: Option<Vec<f32>>,
    pub target_views: Vec<usize>,
    pub camera_view: TrackCameraFrame,
    pub source_view: Option<usize>,
    pub query_views: Option<Vec<usize>>,
    pub query_uv: Option<Vec<[f32; 2]>>,
    pub scale: Option<f32>,
    pub metric: bool,
}

impl TrackPrediction {
    pub fn is_dense(&self) -> bool {
        self.num_queries.is_none()
    }

    /// Boolean visibility mask (`visibility > 0.5`).
    pub fn visible_mask(&self) -> Vec<bool> {
        self.visibility.iter().map(|&p| p > 0.5).collect()
    }
}

impl GeometryPrediction {
    /// Convert this `GeometryPrediction` into Memor's internal metric coordinate frame
    /// (`metric = true, relative_to_first_view = false`), matching `GeometryPrediction.to_memor_coordinate`.
    pub fn to_memor_coordinate(&self, scale_override: Option<f32>) -> Result<Self> {
        let scale_factor = if self.metric {
            None
        } else {
            let s = scale_override.ok_or_else(|| {
                Error::Input(
                    "cannot convert up-to-scale (metric=false) GeometryPrediction to Memor \
                     metric coordinates without scale_override"
                        .into(),
                )
            })?;
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::Input(format!(
                    "scale_override must be finite and positive, got {s}"
                )));
            }
            Some(s)
        };
        let mut anchor = self.first_view_to_memor;
        if let Some(s) = scale_factor {
            anchor[0][3] *= s;
            anchor[1][3] *= s;
            anchor[2][3] *= s;
        }
        let mut c2w = self.camera_to_world.clone();
        let mut local_points = self.local_points.clone();
        let mut points = self.points.clone();
        if let Some(s) = scale_factor {
            for m in &mut c2w {
                m[0][3] *= s;
                m[1][3] *= s;
                m[2][3] *= s;
            }
            for v in &mut local_points {
                *v *= s;
            }
            for v in &mut points {
                *v *= s;
            }
        }
        if self.relative_to_first_view {
            for m in &mut c2w {
                *m = mat4_mul(anchor, *m);
            }
            for p in points.as_chunks_mut::<3>().0 {
                let (x, y, z) = (p[0], p[1], p[2]);
                p[0] = anchor[0][0] * x + anchor[0][1] * y + anchor[0][2] * z + anchor[0][3];
                p[1] = anchor[1][0] * x + anchor[1][1] * y + anchor[1][2] * z + anchor[1][3];
                p[2] = anchor[2][0] * x + anchor[2][1] * y + anchor[2][2] * z + anchor[2][3];
            }
        }
        let mut translation = Vec::with_capacity(c2w.len());
        let mut quaternion = Vec::with_capacity(c2w.len());
        for m in &c2w {
            translation.push([m[0][3], m[1][3], m[2][3]]);
            let rot = [
                [m[0][0], m[0][1], m[0][2]],
                [m[1][0], m[1][1], m[1][2]],
                [m[2][0], m[2][1], m[2][2]],
            ];
            quaternion.push(rotation_matrix_to_quaternion(rot));
        }
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Ok(Self {
            num_views: self.num_views,
            height: self.height,
            width: self.width,
            camera_to_world: c2w,
            translation,
            quaternion,
            local_points,
            points,
            mask: self.mask.clone(),
            scale: if self.metric { self.scale } else { scale_factor },
            metric: true,
            relative_to_first_view: false,
            first_view_to_memor: identity,
        })
    }
}

/// Convert a 4×4 OpenCV `c2w` matrix into canonical 7D `[tx, ty, tz, qx, qy, qz, qw]` (`w >= 0`).
pub fn pose_matrix_to_7d(c2w: [[f32; 4]; 4]) -> Result<[f32; 7]> {
    for row in &c2w {
        for &v in row {
            if !v.is_finite() {
                return Err(Error::Input("camera_pose matrix contains non-finite values".into()));
            }
        }
    }
    let rot = [
        [c2w[0][0], c2w[0][1], c2w[0][2]],
        [c2w[1][0], c2w[1][1], c2w[1][2]],
        [c2w[2][0], c2w[2][1], c2w[2][2]],
    ];
    let q = rotation_matrix_to_quaternion(rot);
    Ok([c2w[0][3], c2w[1][3], c2w[2][3], q[0], q[1], q[2], q[3]])
}

/// Canonicalize a 7D `[tx, ty, tz, qx, qy, qz, qw]` pose with unit quaternion (`w >= 0`).
pub fn standardize_pose_7d(pose: [f32; 7]) -> Result<[f32; 7]> {
    for &v in &pose {
        if !v.is_finite() {
            return Err(Error::Input("camera_pose contains non-finite values".into()));
        }
    }
    let norm = (pose[3] * pose[3] + pose[4] * pose[4] + pose[5] * pose[5] + pose[6] * pose[6]).sqrt();
    if norm < 1e-8 {
        return Err(Error::Input("camera_pose quaternion must be nonzero".into()));
    }
    let sign = if pose[6] < 0.0 { -1.0 } else { 1.0 };
    Ok([
        pose[0],
        pose[1],
        pose[2],
        sign * pose[3] / norm,
        sign * pose[4] / norm,
        sign * pose[5] / norm,
        sign * pose[6] / norm,
    ])
}

// ---------------------------------------------------------------------------
// Stage 3: 3D Referring Language Grounding config, WordPiece tokenizer, ALiBi
// ---------------------------------------------------------------------------

/// Safetensors metadata key carrying an embedded BERT `vocab.txt` inside `grounding/model.safetensors`.
pub const GROUNDING_VOCAB_METADATA_KEY: &str = "memor.grounding_vocab";

/// Camera conditioning mode for `GroundingDecoder`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraEncodingType {
    None,
    Rotation,
    RotationTranslation,
}

impl CameraEncodingType {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(Self::None),
            "rotation" => Ok(Self::Rotation),
            "rotation_translation" => Ok(Self::RotationTranslation),
            other => Err(Error::Config(format!(
                "unsupported grounding camera_encoding {other:?}"
            ))),
        }
    }
}

/// Architecture configuration for the 3D referring language grounding head (`grounding/config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct GroundingConfig {
    pub dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_hidden_dim: usize,
    pub qkv_bias: bool,
    pub layer_scale_init: f32,
    pub norm_eps: f32,
    pub qk_norm: bool,
    pub qk_norm_eps: f32,
    pub camera_encoding: CameraEncodingType,
    pub text_dim: usize,
    pub text_vocab_size: usize,
    pub text_type_vocab_size: usize,
    pub text_num_layers: usize,
    pub text_num_heads: usize,
    pub text_intermediate_size: usize,
    pub text_layer_norm_eps: f32,
    pub text_max_length: usize,
}

impl Default for GroundingConfig {
    fn default() -> Self {
        Self {
            dim: 4096,
            depth: 4,
            num_heads: 32,
            mlp_hidden_dim: 8192,
            qkv_bias: false,
            layer_scale_init: 1e-5,
            norm_eps: 1e-5,
            qk_norm: true,
            qk_norm_eps: 1e-6,
            camera_encoding: CameraEncodingType::RotationTranslation,
            text_dim: 768,
            text_vocab_size: 30528,
            text_type_vocab_size: 2,
            text_num_layers: 12,
            text_num_heads: 12,
            text_intermediate_size: 3072,
            text_layer_norm_eps: 1e-12,
            text_max_length: 512,
        }
    }
}

impl GroundingConfig {
    pub fn from_json_str(json: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| Error::Config(format!("invalid grounding config.json: {e}")))?;
        let root = v
            .as_object()
            .ok_or_else(|| Error::Config("grounding config.json root must be an object".into()))?;
        let obj = match root.get("grounding").and_then(|x| x.as_object()) {
            Some(inner) => inner,
            None => root,
        };
        let def = Self::default();
        let get_usize = |key: &str, fallback: usize| -> Result<usize> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => val
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| Error::Config(format!("{key} must be a non-negative integer"))),
            }
        };
        let get_f32 = |key: &str, fallback: f32| -> Result<f32> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => val
                    .as_f64()
                    .map(|x| x as f32)
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| Error::Config(format!("{key} must be finite"))),
            }
        };
        let get_bool = |key: &str, fallback: bool| -> Result<bool> {
            match obj.get(key) {
                None | Some(serde_json::Value::Null) => Ok(fallback),
                Some(val) => val
                    .as_bool()
                    .ok_or_else(|| Error::Config(format!("{key} must be a boolean"))),
            }
        };

        let dim = get_usize("dim", def.dim)?;
        let mlp_hidden_dim = match obj.get("mlp_hidden_dim") {
            None | Some(serde_json::Value::Null) => {
                let ratio = get_f32("mlp_ratio", 3.0)?;
                let base = ((((dim as f64) * (ratio as f64)) as usize) * 2) / 3;
                base.div_ceil(8) * 8
            }
            Some(_) => get_usize("mlp_hidden_dim", def.mlp_hidden_dim)?,
        };
        let camera_encoding = match obj.get("camera_encoding") {
            None | Some(serde_json::Value::Null) => def.camera_encoding,
            Some(val) => {
                let s = val
                    .as_str()
                    .ok_or_else(|| Error::Config("camera_encoding must be a string".into()))?;
                CameraEncodingType::parse(s)?
            }
        };

        let cfg = Self {
            dim,
            depth: get_usize("depth", def.depth)?,
            num_heads: get_usize("num_heads", def.num_heads)?,
            mlp_hidden_dim,
            qkv_bias: get_bool("qkv_bias", def.qkv_bias)?,
            layer_scale_init: get_f32("layer_scale_init", def.layer_scale_init)?,
            norm_eps: get_f32("norm_eps", def.norm_eps)?,
            qk_norm: get_bool("qk_norm", def.qk_norm)?,
            qk_norm_eps: get_f32("qk_norm_eps", def.qk_norm_eps)?,
            camera_encoding,
            text_dim: get_usize("text_dim", def.text_dim)?,
            text_vocab_size: get_usize("text_vocab_size", def.text_vocab_size)?,
            text_type_vocab_size: get_usize("text_type_vocab_size", def.text_type_vocab_size)?,
            text_num_layers: get_usize("text_num_layers", def.text_num_layers)?,
            text_num_heads: get_usize("text_num_heads", def.text_num_heads)?,
            text_intermediate_size: get_usize("text_intermediate_size", def.text_intermediate_size)?,
            text_layer_norm_eps: get_f32("text_layer_norm_eps", def.text_layer_norm_eps)?,
            text_max_length: get_usize("text_max_length", def.text_max_length)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
        Self::from_json_str(&text)
    }

    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 || self.num_heads == 0 || !self.dim.is_multiple_of(self.num_heads) {
            return Err(Error::Config(format!(
                "grounding.dim ({}) must be positive and divisible by num_heads ({})",
                self.dim, self.num_heads
            )));
        }
        if self.depth == 0 || self.mlp_hidden_dim == 0 {
            return Err(Error::Config(
                "grounding.depth and mlp_hidden_dim must be positive".into(),
            ));
        }
        if !self.norm_eps.is_finite()
            || self.norm_eps <= 0.0
            || !self.qk_norm_eps.is_finite()
            || self.qk_norm_eps <= 0.0
            || !self.text_layer_norm_eps.is_finite()
            || self.text_layer_norm_eps <= 0.0
        {
            return Err(Error::Config("grounding eps values must be finite and positive".into()));
        }
        if self.text_dim == 0 || self.text_num_heads == 0 || !self.text_dim.is_multiple_of(self.text_num_heads) {
            return Err(Error::Config(format!(
                "grounding.text_dim ({}) must be positive and divisible by text_num_heads ({})",
                self.text_dim, self.text_num_heads
            )));
        }
        if self.text_vocab_size == 0
            || self.text_num_layers == 0
            || self.text_intermediate_size == 0
            || self.text_max_length < 2
        {
            return Err(Error::Config("invalid grounding text-encoder dimensions".into()));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.num_heads
    }

    pub fn text_head_dim(&self) -> usize {
        self.text_dim / self.text_num_heads
    }
}

/// Compute exact ALiBi per-head slopes matching `memor/models/grounding_text.py::get_alibi_slopes`.
pub fn alibi_slopes(num_heads: usize) -> Result<Vec<f32>> {
    if num_heads == 0 {
        return Err(Error::Config("alibi_slopes requires num_heads > 0".into()));
    }
    fn slopes_pow2(n: usize) -> Vec<f64> {
        let log2_n = (n as f64).log2();
        let start = 2.0f64.powf(-(2.0f64.powf(-(log2_n - 3.0))));
        (0..n).map(|i| start * start.powi(i as i32)).collect()
    }
    fn slopes_f64(n: usize) -> Vec<f64> {
        if n.is_power_of_two() {
            slopes_pow2(n)
        } else {
            let closest = 1usize << ((usize::BITS - 1) - n.leading_zeros());
            let mut out = slopes_pow2(closest);
            let extra = slopes_f64(2 * closest);
            for val in extra.into_iter().step_by(2).take(n - closest) {
                out.push(val);
            }
            out
        }
    }
    Ok(slopes_f64(num_heads).into_iter().map(|x| x as f32).collect())
}

fn is_bert_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
        || matches!(c as u32, 0x00A0 | 0x1680 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000)
}

fn is_bert_control(c: char) -> bool {
    if matches!(c, '\t' | '\n' | '\r') {
        return false;
    }
    c.is_control()
        || matches!(
            c as u32,
            0x00AD | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
        )
}

fn is_bert_punctuation(c: char) -> bool {
    let cp = c as u32;
    if (33..=47).contains(&cp) || (58..=64).contains(&cp) || (91..=96).contains(&cp) || (123..=126).contains(&cp) {
        return true;
    }
    // Common Unicode punctuation blocks (General Punctuation, CJK Symbols/Punctuation, Latin-1 punct).
    matches!(
        cp,
        0x00A1
            | 0x00A7
            | 0x00AB
            | 0x00B6
            | 0x00B7
            | 0x00BB
            | 0x00BF
            | 0x2010..=0x2027
            | 0x2030..=0x205E
            | 0x3001..=0x3003
            | 0x3008..=0x3011
            | 0x3014..=0x301F
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
    )
}

fn is_chinese_char(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
}

/// Strip combining marks and Latin-1 / Latin Extended-A diacritics (uncased BERT NFD).
fn strip_accents_lowercase(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    for c in token.chars().flat_map(char::to_lowercase) {
        let cp = c as u32;
        if (0x0300..=0x036F).contains(&cp) {
            continue;
        }
        let base = match c {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
            'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
            'ď' => 'd',
            'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
            'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
            'ĥ' => 'h',
            'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' => 'i',
            'ĵ' => 'j',
            'ķ' => 'k',
            'ĺ' | 'ļ' | 'ľ' => 'l',
            'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' => 'o',
            'ŕ' | 'ŗ' | 'ř' => 'r',
            'ś' | 'ŝ' | 'ş' | 'š' => 's',
            'ţ' | 'ť' => 't',
            'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => 'u',
            'ŵ' => 'w',
            'ý' | 'ÿ' | 'ŷ' => 'y',
            'ź' | 'ż' | 'ž' => 'z',
            other => other,
        };
        out.push(base);
    }
    out
}

/// Standalone uncased BERT WordPiece tokenizer matching `memor/models/grounding_text.py`.
#[derive(Debug, Clone)]
pub struct BertWordPieceTokenizer {
    vocab: HashMap<String, i32>,
    special_tokens: HashSet<String>,
    pub pad_token_id: i32,
    pub unk_token_id: i32,
    pub cls_token_id: i32,
    pub sep_token_id: i32,
    max_input_chars_per_word: usize,
}

impl BertWordPieceTokenizer {
    pub fn from_vocab_text(text: &str) -> Result<Self> {
        let mut vocab = HashMap::new();
        for (idx, line) in text.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            vocab.insert(tok.to_string(), idx as i32);
        }
        if vocab.is_empty() {
            return Err(Error::Config("WordPiece vocabulary must not be empty".into()));
        }
        let need = |name: &str| -> Result<i32> {
            vocab
                .get(name)
                .copied()
                .ok_or_else(|| Error::Config(format!("WordPiece vocab missing required token {name:?}")))
        };
        let pad_token_id = need("[PAD]")?;
        let unk_token_id = need("[UNK]")?;
        let cls_token_id = need("[CLS]")?;
        let sep_token_id = need("[SEP]")?;
        let mut special_tokens = HashSet::new();
        for tok in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] {
            if vocab.contains_key(tok) {
                special_tokens.insert(tok.to_string());
            }
        }
        Ok(Self {
            vocab,
            special_tokens,
            pad_token_id,
            unk_token_id,
            cls_token_id,
            sep_token_id,
            max_input_chars_per_word: 100,
        })
    }

    pub fn from_vocab_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("read {}: {e}", path.display())))?;
        Self::from_vocab_text(&text)
    }

    /// Read embedded `memor.grounding_vocab` directly from a `.safetensors` file header
    /// without loading any tensor weights.
    pub fn from_safetensors_metadata(safetensors_path: &Path) -> Result<Option<Self>> {
        let mut file = std::fs::File::open(safetensors_path)
            .map_err(|e| Error::Io(format!("open {}: {e}", safetensors_path.display())))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| Error::Io(format!("read safetensors header length: {e}")))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            return Err(Error::Config(format!(
                "unexpected safetensors header length {header_len} in {}",
                safetensors_path.display()
            )));
        }
        let mut hdr_bytes = vec![0u8; header_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| Error::Io(format!("read safetensors header: {e}")))?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| Error::Config(format!("invalid safetensors header JSON: {e}")))?;
        let vocab_text = hdr
            .get("__metadata__")
            .and_then(|m| m.get(GROUNDING_VOCAB_METADATA_KEY))
            .and_then(|v| v.as_str());
        match vocab_text {
            Some(text) => Ok(Some(Self::from_vocab_text(text)?)),
            None => Ok(None),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn wordpiece_tokenize(&self, token: &str) -> Vec<String> {
        let chars: Vec<char> = token.chars().collect();
        if chars.len() > self.max_input_chars_per_word {
            return vec!["[UNK]".to_string()];
        }
        let mut sub_tokens = Vec::new();
        let mut start = 0usize;
        while start < chars.len() {
            let mut end = chars.len();
            let mut cur_substr: Option<String> = None;
            while start < end {
                let piece: String = chars[start..end].iter().collect();
                let candidate = if start > 0 { format!("##{piece}") } else { piece };
                if self.vocab.contains_key(&candidate) {
                    cur_substr = Some(candidate);
                    break;
                }
                end -= 1;
            }
            match cur_substr {
                Some(found) => {
                    sub_tokens.push(found);
                    start = end;
                }
                None => return vec!["[UNK]".to_string()],
            }
        }
        sub_tokens
    }

    /// Tokenize `text` into uncased WordPiece tokens (without `[CLS]`/`[SEP]`).
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut cleaned = String::with_capacity(text.len());
        for c in text.chars() {
            if c == '\0' || c == '\u{FFFD}' || is_bert_control(c) {
                continue;
            }
            if is_bert_whitespace(c) {
                cleaned.push(' ');
            } else if is_chinese_char(c) {
                cleaned.push(' ');
                cleaned.push(c);
                cleaned.push(' ');
            } else {
                cleaned.push(c);
            }
        }

        let mut tokens = Vec::new();
        for raw_token in cleaned.split_whitespace() {
            if self.special_tokens.contains(raw_token) {
                tokens.push(raw_token.to_string());
                continue;
            }
            let normalized = strip_accents_lowercase(raw_token);
            let mut current = String::new();
            for c in normalized.chars() {
                if is_bert_punctuation(c) {
                    if !current.is_empty() {
                        if self.special_tokens.contains(&current) {
                            tokens.push(std::mem::take(&mut current));
                        } else {
                            let word = std::mem::take(&mut current);
                            tokens.extend(self.wordpiece_tokenize(&word));
                        }
                    }
                    let mut p = String::new();
                    p.push(c);
                    if self.special_tokens.contains(&p) {
                        tokens.push(p);
                    } else {
                        tokens.extend(self.wordpiece_tokenize(&p));
                    }
                } else {
                    current.push(c);
                }
            }
            if !current.is_empty() {
                if self.special_tokens.contains(&current) {
                    tokens.push(current);
                } else {
                    tokens.extend(self.wordpiece_tokenize(&current));
                }
            }
        }
        tokens
    }

    /// Encode one prompt to `[CLS] ... [SEP]` token IDs truncated to `max_length`.
    pub fn encode(&self, text: &str, max_length: usize) -> Result<Vec<i32>> {
        if max_length < 2 {
            return Err(Error::Input(format!("max_length must be >= 2, got {max_length}")));
        }
        let pieces = self.tokenize(text);
        let limit = max_length - 2;
        let mut ids = Vec::with_capacity(pieces.len().min(limit) + 2);
        ids.push(self.cls_token_id);
        for piece in pieces.into_iter().take(limit) {
            ids.push(self.vocab.get(&piece).copied().unwrap_or(self.unk_token_id));
        }
        ids.push(self.sep_token_id);
        Ok(ids)
    }

    /// Encode a batch of prompts into padded row-major `(input_ids [Q * max_len], lengths, max_len)`.
    pub fn encode_batch(&self, texts: &[&str], max_length: usize) -> Result<(Vec<i32>, Vec<usize>, usize)> {
        if texts.is_empty() {
            return Err(Error::Input("provide at least one prompt to encode".into()));
        }
        let mut seqs = Vec::with_capacity(texts.len());
        let mut lengths = Vec::with_capacity(texts.len());
        let mut max_len = 0usize;
        for &t in texts {
            let trimmed = t.trim();
            if trimmed.is_empty() {
                return Err(Error::Input("provide at least one nonempty text prompt".into()));
            }
            let seq = self.encode(trimmed, max_length)?;
            max_len = max_len.max(seq.len());
            lengths.push(seq.len());
            seqs.push(seq);
        }
        let mut flat = vec![self.pad_token_id; texts.len() * max_len];
        for (row, seq) in seqs.iter().enumerate() {
            flat[row * max_len..row * max_len + seq.len()].copy_from_slice(seq);
        }
        Ok((flat, lengths, max_len))
    }
}

/// Options controlling `GroundingDecoder` scoring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundingDecodeOptions {
    /// When `false`, condition only on camera rotation (zero translation).
    pub use_translation: bool,
    /// Number of 3D query points scored per point-stream batch.
    pub point_batch_size: usize,
}

impl Default for GroundingDecodeOptions {
    fn default() -> Self {
        Self {
            use_translation: true,
            point_batch_size: 4096,
        }
    }
}

/// 3D referring language grounding scores over queried 3D points in Memor metric coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundingPrediction {
    pub prompts: Vec<String>,
    pub num_points: usize,
    /// Row-major `[num_points, prompts.len()]` FP32 logits (`NaN` where `valid_mask[p] == false`).
    pub logits: Vec<f32>,
    /// Row-major `[num_points, prompts.len()]` FP32 sigmoid scores in `[0, 1]` (`NaN` where invalid).
    pub scores: Vec<f32>,
    /// Per-point validity mask (`num_points` entries).
    pub valid_mask: Vec<bool>,
    /// Canonicalized `[Q][7]` native metric camera poses if camera conditioning was supplied.
    pub camera_pose: Option<Vec<[f32; 7]>>,
}
