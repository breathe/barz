//! DINOv3 `dino.txt` vision-language alignment (`dinov3_vitl16_dinotxt_tet1280d20h24l`).
//!
//! Separately licensed under Meta's DINOv3 License (see `LICENSE` and `NOTICE` in this crate;
//! companion OpenAI CLIP BPE vocabulary notice is MIT in `NOTICE`). Built with DINO.
//!
//! Without features, this crate provides pure-Rust configuration validation, OpenAI CLIP
//! byte-level BPE tokenization (`bpe_simple_vocab_16e6.txt.gz`), antialiased bilinear image
//! preprocessing, 2D RoPE math, CPU global-logit and derived patch-similarity scoring on
//! cached embeddings, and offline storage sizing estimates.
//!
//! Enabling `--features mlx` on macOS adds native MLX inference for the frozen `ViT-L/16`
//! backbone, 2-block SwiGLU alignment head, and 24-layer causal text encoder, keeping frame
//! and prompt encoding decoupled so new prompts can score cached aligned patch embeddings
//! without repeating the vision pass.

use std::fmt;
use std::path::Path;

pub mod tokenizer;

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

/// Errors returned by `barz-dinotxt`.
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
            Error::Io(m) => write!(f, "dinotxt i/o: {m}"),
            Error::Config(m) => write!(f, "dinotxt config: {m}"),
            Error::Input(m) => write!(f, "dinotxt input: {m}"),
            Error::Runtime(m) => write!(f, "dinotxt runtime: {m}"),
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

/// DINOv3 vision backbone dimensions (`ViT-L/16` in the official `dino.txt` release).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionBackboneConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_register_tokens: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    pub layer_norm_eps: f32,
}

impl VisionBackboneConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn prefix_tokens(&self) -> usize {
        1 + self.num_register_tokens
    }
}

/// Vision alignment head dimensions (`2` SwiGLU blocks without RoPE + `ln_final`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionHeadConfig {
    pub num_blocks: usize,
    pub num_attention_heads: usize,
    pub swiglu_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub use_class_token: bool,
    pub use_patch_tokens: bool,
    pub patch_tokens_pooler: String,
}

/// Causal CLIP-style text transformer dimensions (`tet1280d20h24l` in the official release).
#[derive(Debug, Clone, PartialEq)]
pub struct TextConfig {
    pub context_length: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub ffn_dim: usize,
    pub layer_norm_eps: f32,
    pub sot_token_id: i32,
    pub eot_token_id: i32,
    pub pad_token_id: i32,
}

impl TextConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// Image preprocessing settings (`rescale -> antialiased bilinear resize -> ImageNet normalize`).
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
        Self {
            default_height: 224,
            default_width: 224,
            rescale_factor: 1.0 / 255.0,
            image_mean: [0.485, 0.456, 0.406],
            image_std: [0.229, 0.224, 0.225],
        }
    }
}

/// Full `barz-dinotxt` model configuration loaded from converted `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub embed_dim: usize,
    pub vision_backbone: VisionBackboneConfig,
    pub vision_head: VisionHeadConfig,
    pub text: TextConfig,
    pub preprocess: PreprocessConfig,
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&bytes)
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid config.json: {e}")))?;

        let str_in = |obj: &serde_json::Value, k: &str| -> Result<String> {
            obj.get(k)
                .and_then(|x| x.as_str())
                .map(str::to_owned)
                .ok_or_else(|| Error::Config(format!("missing string field {k}")))
        };
        let usize_in = |obj: &serde_json::Value, k: &str| -> Result<usize> {
            obj.get(k)
                .and_then(|x| x.as_u64())
                .map(|n| n as usize)
                .ok_or_else(|| Error::Config(format!("missing integer field {k}")))
        };
        let i32_in = |obj: &serde_json::Value, k: &str| -> Result<i32> {
            obj.get(k)
                .and_then(|x| x.as_i64())
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| Error::Config(format!("missing i32 field {k}")))
        };
        let f32_in = |obj: &serde_json::Value, k: &str| -> Result<f32> {
            obj.get(k)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| Error::Config(format!("missing number field {k}")))
        };
        let bool_in = |obj: &serde_json::Value, k: &str| -> Result<bool> {
            obj.get(k)
                .and_then(|x| x.as_bool())
                .ok_or_else(|| Error::Config(format!("missing boolean field {k}")))
        };
        let triple_in = |obj: &serde_json::Value, k: &str| -> Result<[f32; 3]> {
            let arr = obj
                .get(k)
                .and_then(|x| x.as_array())
                .ok_or_else(|| Error::Config(format!("missing array field {k}")))?;
            if arr.len() != 3 {
                return Err(Error::Config(format!("{k} must have 3 elements")));
            }
            let mut out = [0.0f32; 3];
            for (dst, src) in out.iter_mut().zip(arr) {
                *dst = src
                    .as_f64()
                    .ok_or_else(|| Error::Config(format!("{k} contains non-number")))? as f32;
            }
            Ok(out)
        };

        if str_in(&v, "architecture")? != "dinov3_dinotxt" {
            return Err(Error::Config(format!(
                "unsupported architecture {:?}",
                v.get("architecture")
            )));
        }
        let embed_dim = usize_in(&v, "embed_dim")?;
        let vb = v
            .get("vision_backbone")
            .ok_or_else(|| Error::Config("missing vision_backbone".into()))?;
        let vh = v
            .get("vision_head")
            .ok_or_else(|| Error::Config("missing vision_head".into()))?;
        let tx = v.get("text").ok_or_else(|| Error::Config("missing text".into()))?;
        let pr = v
            .get("preprocess")
            .ok_or_else(|| Error::Config("missing preprocess".into()))?;

        let cfg = Config {
            embed_dim,
            vision_backbone: VisionBackboneConfig {
                hidden_size: usize_in(vb, "hidden_size")?,
                intermediate_size: usize_in(vb, "intermediate_size")?,
                num_hidden_layers: usize_in(vb, "num_hidden_layers")?,
                num_attention_heads: usize_in(vb, "num_attention_heads")?,
                num_register_tokens: usize_in(vb, "num_register_tokens")?,
                patch_size: usize_in(vb, "patch_size")?,
                rope_theta: f32_in(vb, "rope_theta")?,
                layer_norm_eps: f32_in(vb, "layer_norm_eps")?,
            },
            vision_head: VisionHeadConfig {
                num_blocks: usize_in(vh, "num_blocks")?,
                num_attention_heads: usize_in(vh, "num_attention_heads")?,
                swiglu_hidden_size: usize_in(vh, "swiglu_hidden_size")?,
                layer_norm_eps: f32_in(vh, "layer_norm_eps")?,
                use_class_token: bool_in(vh, "use_class_token")?,
                use_patch_tokens: bool_in(vh, "use_patch_tokens")?,
                patch_tokens_pooler: str_in(vh, "patch_tokens_pooler")?,
            },
            text: TextConfig {
                context_length: usize_in(tx, "context_length")?,
                vocab_size: usize_in(tx, "vocab_size")?,
                hidden_size: usize_in(tx, "hidden_size")?,
                num_attention_heads: usize_in(tx, "num_attention_heads")?,
                num_hidden_layers: usize_in(tx, "num_hidden_layers")?,
                ffn_dim: usize_in(tx, "ffn_dim")?,
                layer_norm_eps: f32_in(tx, "layer_norm_eps")?,
                sot_token_id: i32_in(tx, "sot_token_id")?,
                eot_token_id: i32_in(tx, "eot_token_id")?,
                pad_token_id: i32_in(tx, "pad_token_id")?,
            },
            preprocess: PreprocessConfig {
                default_height: usize_in(pr, "default_height")?,
                default_width: usize_in(pr, "default_width")?,
                rescale_factor: f32_in(pr, "rescale_factor")?,
                image_mean: triple_in(pr, "image_mean")?,
                image_std: triple_in(pr, "image_std")?,
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let vb = &self.vision_backbone;
        if vb.hidden_size == 0 || vb.num_attention_heads == 0 || !vb.hidden_size.is_multiple_of(vb.num_attention_heads)
        {
            return Err(Error::Config(
                "vision_backbone hidden_size must be a non-zero multiple of num_attention_heads".into(),
            ));
        }
        if !vb.head_dim().is_multiple_of(4) {
            return Err(Error::Config(
                "vision_backbone head_dim must be a multiple of 4 for 2D RoPE".into(),
            ));
        }
        if vb.patch_size == 0 || vb.num_hidden_layers == 0 || vb.intermediate_size == 0 {
            return Err(Error::Config(
                "vision_backbone patch_size, num_hidden_layers, and intermediate_size must be > 0".into(),
            ));
        }
        if !vb.rope_theta.is_finite()
            || vb.rope_theta <= 0.0
            || !vb.layer_norm_eps.is_finite()
            || vb.layer_norm_eps <= 0.0
        {
            return Err(Error::Config(
                "vision_backbone rope_theta and layer_norm_eps must be finite and positive".into(),
            ));
        }

        let vh = &self.vision_head;
        if vh.num_blocks == 0 || vh.num_attention_heads == 0 || vh.swiglu_hidden_size == 0 {
            return Err(Error::Config(
                "vision_head num_blocks, num_attention_heads, and swiglu_hidden_size must be > 0".into(),
            ));
        }
        if !vb.hidden_size.is_multiple_of(vh.num_attention_heads) {
            return Err(Error::Config(
                "vision_backbone hidden_size must divide vision_head num_attention_heads".into(),
            ));
        }
        if !vh.use_class_token || !vh.use_patch_tokens || vh.patch_tokens_pooler != "mean" {
            return Err(Error::Config(
                "only use_class_token=true, use_patch_tokens=true, patch_tokens_pooler=\"mean\" is implemented".into(),
            ));
        }
        if self.embed_dim != vb.hidden_size * 2 {
            return Err(Error::Config(format!(
                "embed_dim ({}) must equal 2 * vision_backbone.hidden_size ({})",
                self.embed_dim,
                vb.hidden_size * 2
            )));
        }

        let tx = &self.text;
        if tx.context_length < 2
            || tx.vocab_size == 0
            || tx.hidden_size == 0
            || tx.num_attention_heads == 0
            || !tx.hidden_size.is_multiple_of(tx.num_attention_heads)
            || tx.num_hidden_layers == 0
            || tx.ffn_dim == 0
        {
            return Err(Error::Config("invalid text transformer dimensions".into()));
        }
        for (name, id) in [
            ("sot_token_id", tx.sot_token_id),
            ("eot_token_id", tx.eot_token_id),
            ("pad_token_id", tx.pad_token_id),
        ] {
            if id < 0 || (id as usize) >= tx.vocab_size {
                return Err(Error::Config(format!(
                    "{name} ({id}) out of bounds for vocab_size {}",
                    tx.vocab_size
                )));
            }
        }
        if self.preprocess.default_height == 0
            || self.preprocess.default_width == 0
            || !self.preprocess.rescale_factor.is_finite()
            || self.preprocess.rescale_factor <= 0.0
            || self.preprocess.image_std.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(Error::Config("invalid preprocess settings".into()));
        }
        Ok(())
    }
}

/// CPU representation of one encoded frame's aligned embeddings (global + dense patches).
///
/// Can be cached and scored repeatedly against new text prompts via [`score_frame_cpu`] without
/// repeating the vision pass.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedFrame {
    pub grid_h: usize,
    pub grid_w: usize,
    pub embed_dim: usize,
    pub patch_dim: usize,
    /// Unnormalized `[embed_dim]` (`[cls_head || mean(patches_head)]`).
    pub global_raw: Vec<f32>,
    /// L2-normalized `[embed_dim]` global image embedding.
    pub global_norm: Vec<f32>,
    /// Unnormalized `[grid_h * grid_w * patch_dim]` dense aligned patch embeddings.
    pub patches_raw: Vec<f32>,
    /// L2-normalized `[grid_h * grid_w * patch_dim]` dense aligned patch embeddings.
    pub patches_norm: Vec<f32>,
}

impl AlignedFrame {
    /// Bytes required to store this frame's aligned patch embeddings in `float16`.
    pub fn patch_storage_bytes_f16(&self) -> usize {
        self.grid_h * self.grid_w * self.patch_dim * 2
    }

    /// Bytes required to store this frame's global + aligned patch embeddings in `float16`.
    pub fn total_storage_bytes_f16(&self) -> usize {
        (self.embed_dim + self.grid_h * self.grid_w * self.patch_dim) * 2
    }
}

/// Encoded text embeddings for one or more prompts, keeping the full `embed_dim` (`2048`-d)
/// global embedding separate from the L2-normalized patch-aligned second half (`1024`-d).
#[derive(Debug, Clone, PartialEq)]
pub struct TextEmbeddings {
    pub num_prompts: usize,
    pub embed_dim: usize,
    pub patch_dim: usize,
    /// Raw `[num_prompts * embed_dim]` output of `TextTower`.
    pub raw: Vec<f32>,
    /// L2-normalized `[num_prompts * embed_dim]` global text embeddings (matches `encode_text(normalize=True)`).
    pub global_norm: Vec<f32>,
    /// L2-normalized `[num_prompts * patch_dim]` second half (`raw[:, patch_dim..2*patch_dim]`),
    /// matching upstream `dinotxt_segmentation_inference.ipynb`.
    pub patch_half_norm: Vec<f32>,
    /// Raw learned `logit_scale` parameter (log scale).
    pub logit_scale: f32,
    /// `logit_scale.exp()` multiplier used for [`GlobalLogits`].
    pub logit_scale_exp: f32,
}

/// Upstream `DINOTxt.get_logits` global image–text scores (`logit_scale.exp() * cosine`).
///
/// Explicitly distinct from [`PatchSimilarityMaps`], which are unscaled patch-level cosine
/// similarities derived from the second half of the text embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalLogits {
    /// Scaled global logits: `logit_scale_exp * cosines[i]`.
    pub logits: Vec<f32>,
    /// Unscaled global cosine similarities (`dot(image_global_norm, text_global_norm)`).
    pub cosines: Vec<f32>,
    /// Exact `logit_scale.exp()` factor applied to `cosines` to obtain `logits`.
    pub logit_scale_exp: f32,
}

/// Derived dense patch–text cosine similarity maps matching upstream
/// `dinotxt_segmentation_inference.ipynb::predict_whole`.
///
/// Each entry `cosines[(p * grid_h + y) * grid_w + x]` is the unscaled cosine similarity
/// between L2-normalized aligned patch token `(y, x)` (`1024`-d) and the L2-normalized second
/// half of prompt `p`'s text embedding (`text[1024..2048]`). It is **not** multiplied by
/// `logit_scale.exp()` and is kept strictly separate from [`GlobalLogits`].
#[derive(Debug, Clone, PartialEq)]
pub struct PatchSimilarityMaps {
    pub num_prompts: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// Row-major `[num_prompts, grid_h, grid_w]` unscaled patch cosine similarities.
    pub cosines: Vec<f32>,
}

impl PatchSimilarityMaps {
    /// Slice of `[grid_h * grid_w]` patch cosine similarities for prompt `prompt_idx`.
    pub fn prompt_map(&self, prompt_idx: usize) -> Option<&[f32]> {
        if prompt_idx >= self.num_prompts {
            return None;
        }
        let n = self.grid_h.checked_mul(self.grid_w)?;
        let start = prompt_idx.checked_mul(n)?;
        self.cosines.get(start..start.checked_add(n)?)
    }
}

/// Score a cached [`AlignedFrame`] against cached [`TextEmbeddings`] on CPU without repeating
/// either the vision pass or the text pass.
pub fn score_frame_cpu(frame: &AlignedFrame, text: &TextEmbeddings) -> Result<(GlobalLogits, PatchSimilarityMaps)> {
    if frame.embed_dim != text.embed_dim || frame.patch_dim != text.patch_dim {
        return Err(Error::Input(format!(
            "dimension mismatch: frame ({}, {}) vs text ({}, {})",
            frame.embed_dim, frame.patch_dim, text.embed_dim, text.patch_dim
        )));
    }
    let n_prompts = text.num_prompts;
    let n_patches = frame
        .grid_h
        .checked_mul(frame.grid_w)
        .ok_or_else(|| Error::Input("patch grid overflow".into()))?;
    let ed = frame.embed_dim;
    let pd = frame.patch_dim;

    if ed == 0
        || pd == 0
        || n_patches == 0
        || n_prompts == 0
        || frame.global_norm.len() != ed
        || n_patches.checked_mul(pd) != Some(frame.patches_norm.len())
        || n_prompts.checked_mul(ed) != Some(text.global_norm.len())
        || n_prompts.checked_mul(pd) != Some(text.patch_half_norm.len())
    {
        return Err(Error::Input("invalid cached embedding shape".into()));
    }
    let map_len = n_prompts
        .checked_mul(n_patches)
        .ok_or_else(|| Error::Input("prompt map size overflow".into()))?;
    let mut cosines = Vec::with_capacity(n_prompts);
    let mut logits = Vec::with_capacity(n_prompts);
    for p in 0..n_prompts {
        let t_row = &text.global_norm[p * ed..(p + 1) * ed];
        let mut dot = 0.0f64;
        for (&a, &b) in frame.global_norm.iter().zip(t_row.iter()) {
            dot += (a as f64) * (b as f64);
        }
        let c = dot as f32;
        cosines.push(c);
        logits.push((dot * text.logit_scale_exp as f64) as f32);
    }

    let mut patch_cosines = vec![0.0f32; map_len];
    for p in 0..n_prompts {
        let t_half = &text.patch_half_norm[p * pd..(p + 1) * pd];
        let dst_prompt = &mut patch_cosines[p * n_patches..(p + 1) * n_patches];
        for (i, slot) in dst_prompt.iter_mut().enumerate() {
            let v_row = &frame.patches_norm[i * pd..(i + 1) * pd];
            let mut dot = 0.0f64;
            for (&a, &b) in v_row.iter().zip(t_half.iter()) {
                dot += (a as f64) * (b as f64);
            }
            *slot = dot as f32;
        }
    }

    Ok((
        GlobalLogits {
            logits,
            cosines,
            logit_scale_exp: text.logit_scale_exp,
        },
        PatchSimilarityMaps {
            num_prompts: n_prompts,
            grid_h: frame.grid_h,
            grid_w: frame.grid_w,
            cosines: patch_cosines,
        },
    ))
}

/// Offline storage comparison between keeping `f16` aligned patch embeddings (retargetable to
/// any future prompt) vs keeping `f16` precomputed similarity maps for `num_known_prompts`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StorageEstimate {
    pub grid_h: usize,
    pub grid_w: usize,
    pub patch_dim: usize,
    pub fps: f64,
    pub num_known_prompts: usize,
    pub embedding_bytes_per_frame_f16: usize,
    pub map_bytes_per_frame_f16: usize,
    pub embedding_bytes_per_minute_f16: u64,
    pub map_bytes_per_minute_f16: u64,
}

pub fn estimate_offline_storage(
    grid_h: usize,
    grid_w: usize,
    patch_dim: usize,
    fps: f64,
    num_known_prompts: usize,
) -> StorageEstimate {
    let patches = grid_h * grid_w;
    let embedding_bytes_per_frame_f16 = patches * patch_dim * 2;
    let map_bytes_per_frame_f16 = patches * num_known_prompts * 2;
    let frames_per_min = (fps * 60.0).round().max(0.0) as u64;
    StorageEstimate {
        grid_h,
        grid_w,
        patch_dim,
        fps,
        num_known_prompts,
        embedding_bytes_per_frame_f16,
        map_bytes_per_frame_f16,
        embedding_bytes_per_minute_f16: embedding_bytes_per_frame_f16 as u64 * frames_per_min,
        map_bytes_per_minute_f16: map_bytes_per_frame_f16 as u64 * frames_per_min,
    }
}

/// L2-normalizes `src` along its last dimension (`dim`) using `f64` norm accumulation.
pub fn l2_normalize_rows(src: &[f32], dim: usize) -> Vec<f32> {
    if dim == 0 || src.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0f32; src.len()];
    for (dst_row, src_row) in out.chunks_exact_mut(dim).zip(src.chunks_exact(dim)) {
        let norm_sq: f64 = src_row.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let inv = 1.0 / norm_sq.sqrt().max(1e-12);
        for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
            *d = (s as f64 * inv) as f32;
        }
    }
    out
}

fn tent(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 { 1.0 - a } else { 0.0 }
}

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

/// Preprocesses `rgb` to NCHW `[3, height, width]` float32 `pixel_values`:
/// `rescale -> antialiased bilinear resize (skipped if size matches) -> ImageNet normalize`.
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
            "expected {expected_bytes} RGB bytes for {}x{}, got {}",
            rgb.height,
            rgb.width,
            rgb.pixels.len()
        )));
    }
    if height == 0 || width == 0 {
        return Err(Error::Input("target dimensions must be non-zero".into()));
    }

    let in_pixels = rgb.width * rgb.height;
    let out_pixels = width
        .checked_mul(height)
        .filter(|&n| n <= isize::MAX as usize / 12)
        .ok_or_else(|| Error::Input("target dimensions overflow".into()))?;
    let mut nchw = Vec::with_capacity(3 * out_pixels);
    let mut plane = vec![0.0f32; in_pixels];

    for c in 0..3 {
        for (dst, px) in plane.iter_mut().zip(rgb.pixels.as_chunks::<3>().0) {
            *dst = (px[c] as f32) * cfg.rescale_factor;
        }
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
        let mean = cfg.image_mean[c];
        let inv_std = 1.0 / cfg.image_std[c];
        nchw.extend(resized.into_iter().map(|x| (x - mean) * inv_std));
    }

    Ok(nchw)
}

/// Packs NCHW `[3, height, width]` float32 pixels into `[Hp * Wp, 3 * P * P]` patch vectors
/// matching `nn.Conv2d(3, hidden, kernel_size=P, stride=P)`.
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
    let expected = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Input("patch dimensions overflow".into()))?;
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
/// matching `facebookresearch/dinov3`'s `RopePositionEmbedding(normalize_coords="separate")`
/// on both square and non-square patch grids.
pub fn rope_tables_2d(
    height_patches: usize,
    width_patches: usize,
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(head_dim > 0 && head_dim.is_multiple_of(4));
    let quarter = head_dim / 4;
    let half = head_dim / 2;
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
                cos[row + k] = cy_v as f32;
                cos[row + quarter + k] = cx_v as f32;
                cos[row + half + k] = cy_v as f32;
                cos[row + half + quarter + k] = cx_v as f32;
                sin[row + k] = sy as f32;
                sin[row + quarter + k] = sx as f32;
                sin[row + half + k] = sy as f32;
                sin[row + half + quarter + k] = sx as f32;
            }
        }
    }
    (cos, sin)
}
