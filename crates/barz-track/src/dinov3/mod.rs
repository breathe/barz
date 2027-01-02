//! DINOv3 ViT dense patch features, preprocessing, and fixed-basis projection.
//!
//! Architecture and preprocessing follow Hugging Face `transformers`' Apache-2.0
//! `DINOv3ViTModel` and `DINOv3ViTImageProcessor`. With the `mlx` feature on macOS,
//! [`mlx::Dinov3Mlx`] runs the encoder on MLX over safetensors weights.
//!
//! Model acknowledgement: validated against Meta AI's DINOv3 ViT-S/16 pretrained on
//! LVD-1689M (`facebook/dinov3-vits16-pretrain-lvd1689m`, licensed under the Meta DINOv3
//! License; weights are gated and never included in this repository). Built with DINO.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

use std::fmt;
use std::path::Path;

/// What went wrong loading, configuring, or running DINOv3.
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
            Error::Io(m) => write!(f, "dinov3 i/o: {m}"),
            Error::Config(m) => write!(f, "dinov3 config: {m}"),
            Error::Input(m) => write!(f, "dinov3 input: {m}"),
            Error::Runtime(m) => write!(f, "dinov3 runtime: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// An RGB8 image: `height` rows of `width` interleaved `(R, G, B)` bytes.
#[derive(Debug, Clone, Copy)]
pub struct Rgb8<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

/// Model dimensions and settings read from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub use_gated_mlp: bool,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_register_tokens: usize,
    pub patch_size: usize,
    pub image_size: usize,
    pub rope_theta: f32,
    pub layer_norm_eps: f32,
}

impl Config {
    /// Parses and validates `config.json`, refusing settings this implementation does not
    /// support instead of silently approximating them.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid config.json: {e}")))?;
        let str_field = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_str())
                .ok_or_else(|| Error::Config(format!("missing string field {k}")))
        };
        let usize_field = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_u64())
                .map(|n| n as usize)
                .ok_or_else(|| Error::Config(format!("missing integer field {k}")))
        };
        let f32_field = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| Error::Config(format!("missing number field {k}")))
        };
        let bool_field = |k: &str, default: bool| match v.get(k) {
            None | Some(serde_json::Value::Null) => Ok(default),
            Some(serde_json::Value::Bool(b)) => Ok(*b),
            Some(_) => Err(Error::Config(format!("field {k} is not a boolean"))),
        };

        if str_field("model_type")? != "dinov3_vit" {
            return Err(Error::Config(format!(
                "unsupported model_type {:?}",
                v.get("model_type")
            )));
        }
        let use_gated_mlp = bool_field("use_gated_mlp", false)?;
        let activation = str_field("hidden_act")?;
        if activation != if use_gated_mlp { "silu" } else { "gelu" } {
            return Err(Error::Config(format!(
                "unsupported hidden_act {activation:?} with use_gated_mlp={use_gated_mlp}"
            )));
        }
        if usize_field("num_channels")? != 3 {
            return Err(Error::Config("only 3-channel RGB models are supported".into()));
        }
        if bool_field("key_bias", false)? {
            return Err(Error::Config("key_bias=true is not implemented".into()));
        }
        for required_true in ["query_bias", "value_bias", "proj_bias", "mlp_bias"] {
            if !bool_field(required_true, true)? {
                return Err(Error::Config(format!("{required_true}=false is not implemented")));
            }
        }

        let hidden_size = usize_field("hidden_size")?;
        let intermediate_size = usize_field("intermediate_size")?;
        let num_hidden_layers = usize_field("num_hidden_layers")?;
        let num_attention_heads = usize_field("num_attention_heads")?;
        let num_register_tokens = usize_field("num_register_tokens")?;
        let patch_size = usize_field("patch_size")?;
        let image_size = usize_field("image_size")?;
        let rope_theta = f32_field("rope_theta")?;
        let layer_norm_eps = f32_field("layer_norm_eps")?;

        if hidden_size == 0 || num_attention_heads == 0 || !hidden_size.is_multiple_of(num_attention_heads) {
            return Err(Error::Config(format!(
                "hidden_size ({hidden_size}) must be a non-zero multiple of num_attention_heads ({num_attention_heads})"
            )));
        }
        let head_dim = hidden_size / num_attention_heads;
        if !head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "head_dim ({head_dim}) must be a multiple of 4 for 2D RoPE"
            )));
        }
        if patch_size == 0 || num_hidden_layers == 0 || intermediate_size == 0 {
            return Err(Error::Config(
                "patch_size, num_hidden_layers, and intermediate_size must be > 0".into(),
            ));
        }
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(Error::Config(format!("invalid rope_theta {rope_theta}")));
        }

        Ok(Config {
            hidden_size,
            intermediate_size,
            use_gated_mlp,
            num_hidden_layers,
            num_attention_heads,
            num_register_tokens,
            patch_size,
            image_size,
            rope_theta,
            layer_norm_eps,
        })
    }

    /// Reads `config.json` from a model directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&bytes)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn prefix_tokens(&self) -> usize {
        1 + self.num_register_tokens
    }
}

/// Image preprocessing settings read from `preprocessor_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessConfig {
    pub default_height: usize,
    pub default_width: usize,
    pub rescale_factor: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        PreprocessConfig {
            default_height: 224,
            default_width: 224,
            rescale_factor: 1.0 / 255.0,
            image_mean: [0.485, 0.456, 0.406],
            image_std: [0.229, 0.224, 0.225],
        }
    }
}

impl PreprocessConfig {
    /// Parses and validates `preprocessor_config.json`, refusing unsupported options.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|e| Error::Config(format!("invalid preprocessor_config.json: {e}")))?;
        let bool_opt = |k: &str, default: bool| match v.get(k) {
            None | Some(serde_json::Value::Null) => Ok(default),
            Some(serde_json::Value::Bool(b)) => Ok(*b),
            Some(_) => Err(Error::Config(format!("preprocessor field {k} is not a boolean"))),
        };
        if bool_opt("do_center_crop", false)? {
            return Err(Error::Config("do_center_crop=true is not implemented".into()));
        }
        if !bool_opt("do_rescale", true)? || !bool_opt("do_normalize", true)? || !bool_opt("do_resize", true)? {
            return Err(Error::Config(
                "do_rescale, do_resize, and do_normalize must all be true".into(),
            ));
        }
        if v.get("resample").and_then(|x| x.as_u64()) != Some(2) {
            return Err(Error::Config(format!(
                "unsupported resample {:?} (expected 2 / BILINEAR)",
                v.get("resample")
            )));
        }
        let size = v
            .get("size")
            .ok_or_else(|| Error::Config("missing preprocessor size".into()))?;
        let default_height = size
            .get("height")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| Error::Config("missing size.height".into()))? as usize;
        let default_width = size
            .get("width")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| Error::Config("missing size.width".into()))? as usize;
        let rescale_factor = v
            .get("rescale_factor")
            .and_then(|x| x.as_f64())
            .ok_or_else(|| Error::Config("missing rescale_factor".into()))? as f32;
        let triple = |k: &str| -> Result<[f32; 3]> {
            let arr = v
                .get(k)
                .and_then(|x| x.as_array())
                .ok_or_else(|| Error::Config(format!("missing {k}")))?;
            if arr.len() != 3 {
                return Err(Error::Config(format!("{k} must have 3 elements")));
            }
            let mut out = [0.0f32; 3];
            for (slot, val) in out.iter_mut().zip(arr) {
                *slot = val
                    .as_f64()
                    .ok_or_else(|| Error::Config(format!("{k} element is not a number")))?
                    as f32;
            }
            Ok(out)
        };
        let image_mean = triple("image_mean")?;
        let image_std = triple("image_std")?;
        if image_std.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(Error::Config(format!("invalid image_std {image_std:?}")));
        }
        Ok(PreprocessConfig {
            default_height,
            default_width,
            rescale_factor,
            image_mean,
            image_std,
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("preprocessor_config.json");
        let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&bytes)
    }
}

/// Tent (linear) kernel used by PyTorch's antialiased bilinear resize (`align_corners=False`).
fn tent(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 { 1.0 - a } else { 0.0 }
}

/// One output position's resampling taps for antialiased bilinear resize in float32.
struct FloatTaps {
    first: usize,
    weights: Vec<f32>,
}

fn bilinear_aa_taps(insize: usize, outsize: usize) -> Vec<FloatTaps> {
    let scale = insize as f64 / outsize as f64;
    let (support, invscale) = if scale >= 1.0 { (scale, 1.0 / scale) } else { (1.0, 1.0) };
    let mut all = Vec::with_capacity(outsize);
    for i in 0..outsize {
        let center = scale * (i as f64 + 0.5);
        let lo = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let hi = ((center + support + 0.5).floor() as isize).min(insize as isize) as usize;
        let mut w = Vec::with_capacity(hi.saturating_sub(lo));
        let mut total = 0.0f64;
        for k in lo..hi {
            let val = tent((k as f64 - center + 0.5) * invscale);
            w.push(val);
            total += val;
        }
        let weights = if total > 0.0 {
            w.into_iter().map(|x| (x / total) as f32).collect()
        } else {
            vec![1.0f32]
        };
        all.push(FloatTaps { first: lo, weights });
    }
    all
}

/// Resamples a single-channel `[height, width]` float32 plane along one axis.
fn resample_plane(plane: &[f32], height: usize, width: usize, to: usize, horizontal: bool) -> Vec<f32> {
    let (insize, outer) = if horizontal { (width, height) } else { (height, width) };
    let taps = bilinear_aa_taps(insize, to);
    let (out_h, out_w) = if horizontal { (height, to) } else { (to, width) };
    let mut out = vec![0.0f32; out_h * out_w];
    if horizontal {
        for y in 0..outer {
            let src_row = &plane[y * width..(y + 1) * width];
            let dst_row = &mut out[y * out_w..(y + 1) * out_w];
            for (x, tap) in taps.iter().enumerate() {
                let mut acc = 0.0f32;
                for (j, &w) in tap.weights.iter().enumerate() {
                    acc += src_row[tap.first + j] * w;
                }
                dst_row[x] = acc;
            }
        }
    } else {
        for (y, tap) in taps.iter().enumerate() {
            let dst_row = &mut out[y * out_w..(y + 1) * out_w];
            for (j, &w) in tap.weights.iter().enumerate() {
                let src_row = &plane[(tap.first + j) * width..(tap.first + j + 1) * width];
                for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                    *dst += src * w;
                }
            }
        }
    }
    out
}

/// Preprocesses `rgb` to NCHW `[3, height, width]` float32 `pixel_values`, following
/// `DINOv3ViTImageProcessor`'s overridden transform order:
/// `rescale (u8 * rescale_factor in f32) -> antialiased bilinear resize -> normalize`.
pub fn preprocess(rgb: Rgb8<'_>, height: usize, width: usize, cfg: &PreprocessConfig) -> Result<Vec<f32>> {
    if rgb.width == 0 || rgb.height == 0 {
        return Err(Error::Input("input image dimensions must be non-zero".into()));
    }
    let expected_bytes = rgb
        .width
        .checked_mul(rgb.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Input("input image dimensions overflow".into()))?;
    if rgb.pixels.len() != expected_bytes {
        return Err(Error::Input(format!(
            "expected {} RGB bytes for {}x{}, got {}",
            expected_bytes,
            rgb.height,
            rgb.width,
            rgb.pixels.len()
        )));
    }
    if height == 0 || width == 0 {
        return Err(Error::Input("target dimensions must be non-zero".into()));
    }

    let in_pixels = rgb.width * rgb.height;
    let out_pixels = width * height;
    let mut nchw = Vec::with_capacity(3 * out_pixels);
    let mut plane = vec![0.0f32; in_pixels];

    for c in 0..3 {
        // 1. Rescale uint8 -> float32 in [0, 1].
        for (dst, px) in plane.iter_mut().zip(rgb.pixels.as_chunks::<3>().0) {
            *dst = (px[c] as f32) * cfg.rescale_factor;
        }
        // 2. Antialiased bilinear resize in float32 (width then height, matching torchvision).
        let resized = if rgb.height == height && rgb.width == width {
            plane.clone()
        } else {
            let mut cur_w = rgb.width;
            let mut cur_h = rgb.height;
            let mut buf = if cur_w != width {
                let b = resample_plane(&plane, cur_h, cur_w, width, true);
                cur_w = width;
                b
            } else {
                plane.clone()
            };
            if cur_h != height {
                buf = resample_plane(&buf, cur_h, cur_w, height, false);
                cur_h = height;
            }
            debug_assert_eq!((cur_h, cur_w), (height, width));
            buf
        };
        // 3. Normalize per channel.
        let mean = cfg.image_mean[c];
        let inv_std = 1.0 / cfg.image_std[c];
        nchw.extend(resized.into_iter().map(|x| (x - mean) * inv_std));
    }

    Ok(nchw)
}

/// Packs NCHW `[3, height, width]` float32 pixels into `[Hp * Wp, 3 * P * P]` patch vectors
/// in `(channel, dy, dx)` order, matching `nn.Conv2d(3, hidden, kernel_size=P, stride=P)`.
pub fn pack_patches(nchw: &[f32], height: usize, width: usize, patch_size: usize) -> Result<Vec<f32>> {
    if patch_size == 0
        || height == 0
        || width == 0
        || !height.is_multiple_of(patch_size)
        || !width.is_multiple_of(patch_size)
    {
        return Err(Error::Input(format!(
            "target {height}x{width} must be non-zero multiples of patch_size {patch_size}"
        )));
    }
    let expected = 3 * height * width;
    if nchw.len() != expected {
        return Err(Error::Input(format!(
            "expected {expected} NCHW floats for 3x{height}x{width}, got {}",
            nchw.len()
        )));
    }
    let hp = height / patch_size;
    let wp = width / patch_size;
    let patch_dim = 3 * patch_size * patch_size;
    let mut out = vec![0.0f32; hp * wp * patch_dim];
    let plane_stride = height * width;
    for py in 0..hp {
        for px in 0..wp {
            let dst = &mut out[(py * wp + px) * patch_dim..(py * wp + px + 1) * patch_dim];
            let mut k = 0;
            for c in 0..3 {
                let c_off = c * plane_stride;
                for dy in 0..patch_size {
                    let row_off = c_off + (py * patch_size + dy) * width + px * patch_size;
                    dst[k..k + patch_size].copy_from_slice(&nchw[row_off..row_off + patch_size]);
                    k += patch_size;
                }
            }
        }
    }
    Ok(out)
}

/// Computes 2D RoPE `(cos, sin)` tables of length `height_patches * width_patches * head_dim`
/// matching `DINOv3ViTRopePositionEmbedding` at inference (`pos_embed_rescale` is training-only).
pub fn rope_tables(
    height_patches: usize,
    width_patches: usize,
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(head_dim > 0 && head_dim.is_multiple_of(4));
    let quarter = head_dim / 4;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / (rope_theta as f64).powf((4 * k) as f64 / head_dim as f64))
        .collect();
    let n = height_patches * width_patches;
    let mut cos = vec![0.0f32; n * head_dim];
    let mut sin = vec![0.0f32; n * head_dim];
    let two_pi = std::f64::consts::TAU;
    for py in 0..height_patches {
        let cy = 2.0 * ((py as f64 + 0.5) / height_patches as f64) - 1.0;
        for px in 0..width_patches {
            let cx = 2.0 * ((px as f64 + 0.5) / width_patches as f64) - 1.0;
            let row = (py * width_patches + px) * head_dim;
            for k in 0..quarter {
                let ay = two_pi * cy * inv_freq[k];
                let ax = two_pi * cx * inv_freq[k];
                let (sy, cy_v) = ay.sin_cos();
                let (sx, cx_v) = ax.sin_cos();
                // Flattened (2, quarter) -> half, then tiled x2 -> head_dim.
                cos[row + k] = cy_v as f32;
                cos[row + quarter + k] = cx_v as f32;
                cos[row + 2 * quarter + k] = cy_v as f32;
                cos[row + 3 * quarter + k] = cx_v as f32;
                sin[row + k] = sy as f32;
                sin[row + quarter + k] = sx as f32;
                sin[row + 2 * quarter + k] = sy as f32;
                sin[row + 3 * quarter + k] = sx as f32;
            }
        }
    }
    (cos, sin)
}

/// Output of DINOv3 after the final LayerNorm: CLS token, register tokens, and spatial patch
/// tokens in row-major `(height_patches, width_patches, width)` order.
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    pub height_patches: usize,
    pub width_patches: usize,
    pub width: usize,
    /// `[width]`
    pub cls: Vec<f32>,
    /// `[num_register_tokens * width]`
    pub registers: Vec<f32>,
    /// `[height_patches * width_patches * width]`
    pub patches: Vec<f32>,
}

/// Fraction of each patch covered by a full-frame instance mask, in row-major
/// patch order. Nonzero bytes are foreground. The mask and grid must describe
/// the same crop and orientation, with at least one pixel per patch per axis.
pub fn mask_coverage(
    mask: &[u8],
    width: usize,
    height: usize,
    width_patches: usize,
    height_patches: usize,
) -> Result<Vec<f32>> {
    let (cols, rows) = (width_patches, height_patches);
    if width.checked_mul(height) != Some(mask.len())
        || !(1..=width).contains(&cols)
        || !(1..=height).contains(&rows)
        || width.checked_mul(cols).is_none()
        || height.checked_mul(rows).is_none()
    {
        return Err(Error::Input("invalid mask dimensions, length or patch grid".into()));
    }
    // In units of 1/cols by 1/rows pixels, patch edges are integers and
    // every patch has area width * height, even for a non-divisible resize.
    let mut coverage = Vec::with_capacity(cols * rows);
    for py in 0..rows {
        let (top, bottom) = (py * height, (py + 1) * height);
        for px in 0..cols {
            let (left, right) = (px * width, (px + 1) * width);
            let mut area = 0;
            for y in top / rows..bottom.div_ceil(rows) {
                let dy = bottom.min((y + 1) * rows) - top.max(y * rows);
                for x in left / cols..right.div_ceil(cols) {
                    if mask[y * width + x] != 0 {
                        let dx = right.min((x + 1) * cols) - left.max(x * cols);
                        area += dx * dy;
                    }
                }
            }
            coverage.push(area as f32 / mask.len() as f32);
        }
    }
    Ok(coverage)
}

impl Features {
    pub fn num_patches(&self) -> usize {
        self.height_patches * self.width_patches
    }

    /// Feature vector for patch `(py, px)`.
    pub fn patch(&self, py: usize, px: usize) -> &[f32] {
        let i = (py * self.width_patches + px) * self.width;
        &self.patches[i..i + self.width]
    }

    /// Cosine similarity of every patch against `query` (length `self.width`), in row-major
    /// patch order.
    pub fn cosine_map(&self, query: &[f32]) -> Vec<f32> {
        assert_eq!(query.len(), self.width);
        let q_norm = query.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if q_norm == 0.0 {
            return vec![0.0; self.num_patches()];
        }
        self.patches
            .chunks_exact(self.width)
            .map(|p| {
                let mut dot = 0.0f64;
                let mut p_sq = 0.0f64;
                for (&a, &b) in p.iter().zip(query) {
                    dot += (a as f64) * (b as f64);
                    p_sq += (a as f64) * (a as f64);
                }
                if p_sq == 0.0 {
                    0.0
                } else {
                    (dot / (p_sq.sqrt() * q_norm)) as f32
                }
            })
            .collect()
    }

    /// Fits a deterministic 3-channel PCA projection basis on these patch features (mean +
    /// top-3 orthonormal eigenvectors via deflated power iteration, sign-fixed by largest
    /// magnitude entry, plus per-channel `[min, max]` range) so subsequent frames projected
    /// with the same basis keep stable semantic colors without frame-to-frame flips.
    pub fn fit_projection(&self) -> ProjectionBasis {
        let n = self.num_patches();
        let d = self.width;
        let mut mean = vec![0.0f64; d];
        for p in self.patches.chunks_exact(d) {
            for (m, &x) in mean.iter_mut().zip(p) {
                *m += x as f64;
            }
        }
        if n > 0 {
            for m in &mut mean {
                *m /= n as f64;
            }
        }
        // Centered matrix X: [n, d].
        let mut centered = vec![0.0f64; n * d];
        for (dst, src) in centered.chunks_exact_mut(d).zip(self.patches.chunks_exact(d)) {
            for ((y, &x), &m) in dst.iter_mut().zip(src).zip(&mean) {
                *y = x as f64 - m;
            }
        }

        // Top 3 eigenvectors of X^T X via deflated power iteration (deterministic seed vector).
        let mut axes: Vec<Vec<f64>> = Vec::with_capacity(3);
        for comp in 0..3 {
            let mut v: Vec<f64> = (0..d)
                .map(|i| (((i * 131 + comp * 997 + 17) % 1009) as f64 / 504.5) - 1.0)
                .collect();
            for prev in &axes {
                let proj: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                for (x, &p) in v.iter_mut().zip(prev) {
                    *x -= proj * p;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }

            let mut tmp = vec![0.0f64; n];
            let mut next = vec![0.0f64; d];
            for _ in 0..30 {
                // tmp = X v
                for (t, row) in tmp.iter_mut().zip(centered.chunks_exact(d)) {
                    *t = row.iter().zip(&v).map(|(a, b)| a * b).sum();
                }
                // next = X^T tmp
                next.fill(0.0);
                for (&t, row) in tmp.iter().zip(centered.chunks_exact(d)) {
                    for (acc, &r) in next.iter_mut().zip(row) {
                        *acc += t * r;
                    }
                }
                // Orthogonalize against previous axes.
                for prev in &axes {
                    let proj: f64 = next.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for (x, &p) in next.iter_mut().zip(prev) {
                        *x -= proj * p;
                    }
                }
                let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm < 1e-12 {
                    break;
                }
                for (dst, &src) in v.iter_mut().zip(&next) {
                    *dst = src / norm;
                }
            }
            // Deterministic sign convention: largest-magnitude coordinate is positive.
            if let Some((_, &peak)) = v
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                && peak < 0.0
            {
                for x in &mut v {
                    *x = -*x;
                }
            }
            axes.push(v);
        }

        // Pack matrix [d, 3] in row-major order and find per-channel display range.
        let mut matrix = vec![0.0f32; d * 3];
        for i in 0..d {
            for c in 0..3 {
                matrix[i * 3 + c] = axes[c][i] as f32;
            }
        }
        let mean_f32: Vec<f32> = mean.into_iter().map(|m| m as f32).collect();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in self.patches.chunks_exact(d) {
            for c in 0..3 {
                let mut val = 0.0f32;
                for i in 0..d {
                    val += (p[i] - mean_f32[i]) * matrix[i * 3 + c];
                }
                if val < min[c] {
                    min[c] = val;
                }
                if val > max[c] {
                    max[c] = val;
                }
            }
        }
        for c in 0..3 {
            if !min[c].is_finite() || !max[c].is_finite() || (max[c] - min[c]) < 1e-6 {
                min[c] = -1.0;
                max[c] = 1.0;
            }
        }
        ProjectionBasis {
            width: d,
            mean: mean_f32,
            matrix,
            min,
            max,
        }
    }
}

/// Fixed 3-channel linear projection basis for stable semantic RGB visualization across frames.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionBasis {
    pub width: usize,
    /// Per-feature mean `[width]`.
    pub mean: Vec<f32>,
    /// Row-major `[width, 3]` projection matrix.
    pub matrix: Vec<f32>,
    /// Per-channel lower/upper bounds from the reference frame.
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl ProjectionBasis {
    /// Projects `features` to `[height_patches * width_patches * 3]` RGB8 bytes on the CPU.
    pub fn project_rgb(&self, features: &Features) -> Vec<u8> {
        assert_eq!(features.width, self.width);
        let mut rgb = Vec::with_capacity(features.num_patches() * 3);
        for p in features.patches.chunks_exact(self.width) {
            for c in 0..3 {
                let mut val = 0.0f32;
                for (i, &pi) in p.iter().enumerate() {
                    val += (pi - self.mean[i]) * self.matrix[i * 3 + c];
                }
                let t = ((val - self.min[c]) / (self.max[c] - self.min[c])).clamp(0.0, 1.0);
                rgb.push((t * 255.0).round() as u8);
            }
        }
        rgb
    }

    /// Converts raw projected `[N, 3]` float32 values (e.g. read back from GPU matmul) to RGB8.
    pub fn projected_to_rgb(&self, projected: &[f32]) -> Vec<u8> {
        assert_eq!(projected.len() % 3, 0);
        let mut rgb = Vec::with_capacity(projected.len());
        for tri in projected.as_chunks::<3>().0 {
            for (c, &v) in tri.iter().enumerate() {
                let t = ((v - self.min[c]) / (self.max[c] - self.min[c])).clamp(0.0, 1.0);
                rgb.push((t * 255.0).round() as u8);
            }
        }
        rgb
    }
}

/// Elementwise maximum absolute difference between two equal-length float32 slices, refusing
/// any non-finite (`NaN` or infinite) value in either slice.
pub fn max_abs_diff(got: &[f32], expected: &[f32]) -> Result<f32> {
    if got.len() != expected.len() {
        return Err(Error::Input(format!(
            "length mismatch: got {}, expected {}",
            got.len(),
            expected.len()
        )));
    }
    let mut max_abs = 0.0f32;
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::Input(format!(
                "non-finite value at index {i}: got={a}, expected={b}"
            )));
        }
        let d = (a - b).abs();
        if !d.is_finite() {
            return Err(Error::Input(format!("non-finite difference at index {i}: {d}")));
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    Ok(max_abs)
}

/// Summary statistics comparing two `[tokens, width]` feature matrices token by token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenDiff {
    pub min_cos: f64,
    pub mean_cos: f64,
    pub max_abs: f32,
    pub mean_abs: f64,
}

/// Compares two `[tokens, width]` feature matrices, refusing any non-finite input or output,
/// any zero-norm token vector, or any non-finite cosine similarity.
pub fn compare_tokens(got: &[f32], expected: &[f32], width: usize) -> Result<TokenDiff> {
    if width == 0 || got.is_empty() || got.len() != expected.len() || !got.len().is_multiple_of(width) {
        return Err(Error::Input(format!(
            "invalid token shapes: got={}, expected={}, width={width}",
            got.len(),
            expected.len()
        )));
    }
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut min_cos = f64::INFINITY;
    let mut sum_cos = 0.0f64;
    let n_tok = got.len() / width;
    for (tok, (g, e)) in got.chunks_exact(width).zip(expected.chunks_exact(width)).enumerate() {
        let (mut dot, mut g2, mut e2) = (0.0f64, 0.0f64, 0.0f64);
        for (j, (&a, &b)) in g.iter().zip(e).enumerate() {
            if !a.is_finite() || !b.is_finite() {
                return Err(Error::Input(format!(
                    "non-finite value at token {tok}, dim {j}: got={a}, expected={b}"
                )));
            }
            let d = (a - b).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            g2 += af * af;
            e2 += bf * bf;
        }
        let denom = g2.sqrt() * e2.sqrt();
        if !denom.is_finite() || denom == 0.0 {
            return Err(Error::Input(format!(
                "zero or non-finite norm at token {tok}: got_norm2={g2}, expected_norm2={e2}"
            )));
        }
        let cos = dot / denom;
        if !cos.is_finite() {
            return Err(Error::Input(format!("non-finite cosine at token {tok}: {cos}")));
        }
        if cos < min_cos {
            min_cos = cos;
        }
        sum_cos += cos;
    }
    let mean_cos = sum_cos / n_tok as f64;
    let mean_abs = sum_abs / got.len() as f64;
    if !min_cos.is_finite() || !mean_cos.is_finite() || !max_abs.is_finite() || !mean_abs.is_finite() {
        return Err(Error::Input("non-finite summary statistic".into()));
    }
    Ok(TokenDiff {
        min_cos,
        mean_cos,
        max_abs,
        mean_abs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_coverage_splits_pixels_across_patch_edges() {
        let mut mask = [0; 15];
        mask[7] = 255; // The centre pixel of 5x3 straddles four patches.
        mask[14] = 1; // Bottom right, wholly inside the last patch.
        assert_eq!(
            mask_coverage(&mask, 5, 3, 2, 2).unwrap(),
            [1.0 / 15.0, 1.0 / 15.0, 1.0 / 15.0, 5.0 / 15.0]
        );
        assert_eq!(mask_coverage(&[1; 35], 7, 5, 3, 2).unwrap(), [1.0; 6]);
        assert_eq!(mask_coverage(&[0, 1, 0, 0], 2, 2, 2, 2).unwrap(), [0., 1., 0., 0.]);
    }

    #[test]
    fn mask_coverage_rejects_invalid_shapes() {
        for (w, h, cols, rows) in [
            (0, 0, 0, 0),
            (2, 3, 1, 1),
            (2, 2, 0, 1),
            (2, 2, 1, 3),
            (usize::MAX, 2, 1, 1),
        ] {
            assert!(mask_coverage(&[0; 4], w, h, cols, rows).is_err());
        }
    }

    fn vits16_config_json() -> &'static str {
        r#"{
            "model_type": "dinov3_vit",
            "hidden_act": "gelu",
            "hidden_size": 384,
            "image_size": 224,
            "intermediate_size": 1536,
            "key_bias": false,
            "layer_norm_eps": 1e-05,
            "mlp_bias": true,
            "num_attention_heads": 6,
            "num_channels": 3,
            "num_hidden_layers": 12,
            "num_register_tokens": 4,
            "patch_size": 16,
            "pos_embed_rescale": 2.0,
            "proj_bias": true,
            "query_bias": true,
            "rope_theta": 100.0,
            "use_gated_mlp": false,
            "value_bias": true
        }"#
    }

    #[test]
    fn config_parses_vits16_and_refuses_unsupported() {
        let cfg = Config::from_json(vits16_config_json().as_bytes()).unwrap();
        assert_eq!(cfg.hidden_size, 384);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.prefix_tokens(), 5);
        assert_eq!(cfg.num_hidden_layers, 12);
        assert_eq!(cfg.patch_size, 16);

        let gated = vits16_config_json().replace("\"use_gated_mlp\": false", "\"use_gated_mlp\": true");
        assert!(Config::from_json(gated.as_bytes()).is_err());

        let plus = gated.replace("gelu", "silu");
        assert!(Config::from_json(plus.as_bytes()).unwrap().use_gated_mlp);
        assert!(Config::from_json(vits16_config_json().replace("gelu", "silu").as_bytes()).is_err());
        let key_bias = vits16_config_json().replace("\"key_bias\": false", "\"key_bias\": true");
        assert!(Config::from_json(key_bias.as_bytes()).is_err());

        let bad_act = vits16_config_json().replace("\"gelu\"", "\"silu\"");
        assert!(Config::from_json(bad_act.as_bytes()).is_err());
    }

    #[test]
    fn preprocess_identity_size_rescales_and_normalizes_exact() {
        let cfg = PreprocessConfig::default();
        let pixels = vec![255, 0, 128, 0, 255, 64]; // 1x2 RGB
        let nchw = preprocess(
            Rgb8 {
                width: 2,
                height: 1,
                pixels: &pixels,
            },
            1,
            2,
            &cfg,
        )
        .unwrap();
        assert_eq!(nchw.len(), 6);
        let expect_r0 = (255.0 * cfg.rescale_factor - cfg.image_mean[0]) / cfg.image_std[0];
        let expect_g1 = (255.0 * cfg.rescale_factor - cfg.image_mean[1]) / cfg.image_std[1];
        let expect_b0 = (128.0 * cfg.rescale_factor - cfg.image_mean[2]) / cfg.image_std[2];
        assert!((nchw[0] - expect_r0).abs() < 1e-6);
        assert!((nchw[3] - expect_g1).abs() < 1e-6);
        assert!((nchw[4] - expect_b0).abs() < 1e-6);
    }

    #[test]
    fn preprocess_downscale_constant_image_is_exact() {
        let cfg = PreprocessConfig::default();
        let pixels: Vec<u8> = [100u8, 150, 200].into_iter().cycle().take(64 * 48 * 3).collect();
        let nchw = preprocess(
            Rgb8 {
                width: 64,
                height: 48,
                pixels: &pixels,
            },
            16,
            32,
            &cfg,
        )
        .unwrap();
        for c in 0..3 {
            let expected = ([100.0, 150.0, 200.0][c] * cfg.rescale_factor - cfg.image_mean[c]) / cfg.image_std[c];
            for &v in &nchw[c * 16 * 32..(c + 1) * 16 * 32] {
                assert!((v - expected).abs() < 1e-5, "channel {c}: got {v}, expected {expected}");
            }
        }
    }

    #[test]
    fn pack_patches_matches_conv2d_layout() {
        // 3 channels, 4x6 image, patch_size=2 -> 2x3 = 6 patches, each 3*2*2 = 12 floats.
        let (h, w, p) = (4, 6, 2);
        let nchw: Vec<f32> = (0..(3 * h * w)).map(|i| i as f32).collect();
        let packed = pack_patches(&nchw, h, w, p).unwrap();
        assert_eq!(packed.len(), 6 * 12);
        // Patch (py=1, px=2) = index 5: rows 2..4, cols 4..6, channel 1 starts at 24 + 12 + 4 = 40.
        let patch = &packed[5 * 12..6 * 12];
        assert_eq!(patch[4], 40.0); // c=1, dy=0, dx=0
        assert_eq!(patch[5], 41.0); // c=1, dy=0, dx=1
        assert_eq!(patch[6], 46.0); // c=1, dy=1, dx=0
        assert_eq!(patch[7], 47.0); // c=1, dy=1, dx=1
    }

    #[test]
    fn rope_tables_nonsquare_symmetry_and_tiling() {
        let (cos, sin) = rope_tables(30, 40, 64, 100.0);
        assert_eq!(cos.len(), 30 * 40 * 64);
        assert_eq!(sin.len(), 30 * 40 * 64);
        // Opposite corners (0,0) and (29,39) have negated (cy, cx) -> same cos, negated sin.
        let a = 0;
        let b = (29 * 40 + 39) * 64;
        for d in 0..64 {
            assert!((cos[a + d] - cos[b + d]).abs() < 1e-5);
            assert!((sin[a + d] + sin[b + d]).abs() < 1e-5);
        }
        // Tiling: first half equals second half.
        for d in 0..32 {
            assert_eq!(cos[a + d], cos[a + 32 + d]);
            assert_eq!(sin[a + d], sin[a + 32 + d]);
        }
    }

    #[test]
    fn projection_basis_is_deterministic_and_cosine_self_is_one() {
        let patches: Vec<f32> = (0..12 * 8)
            .map(|i| ((i as f32 * 0.37).sin()) + (i % 5) as f32 * 0.2)
            .collect();
        let f = Features {
            height_patches: 3,
            width_patches: 4,
            width: 8,
            cls: vec![0.0; 8],
            registers: vec![0.0; 32],
            patches,
        };
        let sim = f.cosine_map(f.patch(1, 2));
        assert!((sim[4 + 2] - 1.0).abs() < 1e-6);

        let b1 = f.fit_projection();
        let b2 = f.fit_projection();
        assert_eq!(b1, b2);
        let rgb = b1.project_rgb(&f);
        assert_eq!(rgb.len(), 12 * 3);
    }

    #[test]
    fn pack_patches_rejects_zero_dimensions() {
        assert!(pack_patches(&[], 0, 16, 16).is_err());
        assert!(pack_patches(&[], 16, 0, 16).is_err());
        assert!(pack_patches(&[], 0, 0, 16).is_err());
    }

    #[test]
    fn comparison_helpers_reject_planted_nan_inf_and_zero_vectors() {
        let good = [1.0f32, 2.0, -3.0, 4.0];
        assert_eq!(max_abs_diff(&good, &good).unwrap(), 0.0);
        let diff = compare_tokens(&good, &good, 2).unwrap();
        assert!((diff.min_cos - 1.0).abs() < 1e-12);
        assert_eq!(diff.max_abs, 0.0);

        // Planted NaN in got or expected must fail, never silently pass.
        let with_nan = [1.0f32, f32::NAN, -3.0, 4.0];
        assert!(max_abs_diff(&with_nan, &good).is_err());
        assert!(max_abs_diff(&good, &with_nan).is_err());
        assert!(compare_tokens(&with_nan, &good, 2).is_err());
        assert!(compare_tokens(&good, &with_nan, 2).is_err());

        // Planted Inf must fail.
        let with_inf = [1.0f32, f32::INFINITY, -3.0, 4.0];
        assert!(max_abs_diff(&with_inf, &good).is_err());
        assert!(compare_tokens(&with_inf, &good, 2).is_err());

        // Planted zero-norm token vector must fail.
        let with_zero = [0.0f32, 0.0, -3.0, 4.0];
        assert!(compare_tokens(&with_zero, &good, 2).is_err());
        assert!(compare_tokens(&good, &with_zero, 2).is_err());
    }
}
