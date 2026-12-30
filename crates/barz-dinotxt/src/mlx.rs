//! Native macOS MLX inference for Meta's DINOv3 `dino.txt` (`dinov3_vitl16_dinotxt_tet1280d20h24l`).
//!
//! Separately licensed under Meta's DINOv3 License (see `LICENSE` and `NOTICE` in this crate).
//! Built with DINO.
//!
//! Uses only operations already wrapped in `barz-mlx` (zero `barz-mlx` / `barz-mlx-sys` edits).
//! Frame encoding (`encode_image` / `encode_image_cached`) and prompt encoding
//! (`encode_text` / `encode_text_cached`) are decoupled so callers can score arbitrary new
//! prompts against cached aligned patch embeddings without repeating the vision pass.

use crate::tokenizer::ClipTokenizer;
use crate::{
    AlignedFrame, Config, Error, GlobalLogits, PatchSimilarityMaps, Result, Rgb8, TextEmbeddings, l2_normalize_rows,
    pack_patches, preprocess, rope_tables_2d,
};
use barz_mlx::{Array, Device, Function, Mask, Stream, dtype};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

/// Maximum number of `(grid_h, grid_w)` 2D RoPE tables kept cached per model instance.
const MAX_ROPE_CACHE: usize = 8;

/// Compute precision for MLX weights and activations.
/// L2 normalizations and 2D RoPE stay in `f32` to preserve cosine stability in reduced precision.
/// Note: `float16` overflows DINOv3 ViT-L/16 activations (`> 65,504`) to `NaN`, so only
/// `BFloat16` (matching upstream `torch.bfloat16`, recommended) and `Float32` are exposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Float32,
    BFloat16,
}

impl Dtype {
    fn mlx(self) -> barz_mlx::Dtype {
        match self {
            Dtype::Float32 => dtype::MLX_FLOAT32,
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

fn compile_silu(device: Device) -> Result<Function> {
    Function::compile(device, move |inputs| {
        let s = Stream::new(device);
        let x = &inputs[0];
        let sig = s.sigmoid(x)?;
        Ok(vec![s.multiply(x, &sig)?])
    })
    .map_err(runtime)
}

fn take_tensor(tensors: &mut BTreeMap<String, Array>, name: &str, expected: &[i32]) -> Result<Array> {
    let a = tensors
        .remove(name)
        .ok_or_else(|| Error::Config(format!("missing tensor {name:?}")))?;
    let shape = a.shape();
    if shape != expected {
        return Err(Error::Config(format!(
            "tensor {name:?} has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(a)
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

#[derive(Debug)]
struct BackboneBlock {
    norm1_w: Array,
    norm1_b: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    proj: Linear,
    ls1: Array,
    norm2_w: Array,
    norm2_b: Array,
    fc1: Linear,
    fc2: Linear,
    ls2: Array,
}

impl BackboneBlock {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![
            &self.norm1_w,
            &self.norm1_b,
            &self.ls1,
            &self.norm2_w,
            &self.norm2_b,
            &self.ls2,
        ];
        all.extend(self.q.arrays());
        all.extend(self.k.arrays());
        all.extend(self.v.arrays());
        all.extend(self.proj.arrays());
        all.extend(self.fc1.arrays());
        all.extend(self.fc2.arrays());
        all
    }
}

#[derive(Debug)]
struct VisionHeadBlock {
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

impl VisionHeadBlock {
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
struct TextBlock {
    norm1_w: Array,
    norm1_b: Array,
    qkv: Linear,
    proj: Linear,
    norm2_w: Array,
    norm2_b: Array,
    fc1: Linear,
    fc2: Linear,
}

impl TextBlock {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![&self.norm1_w, &self.norm1_b, &self.norm2_w, &self.norm2_b];
        all.extend(self.qkv.arrays());
        all.extend(self.proj.arrays());
        all.extend(self.fc1.arrays());
        all.extend(self.fc2.arrays());
        all
    }
}

/// GPU-resident encoded frame embeddings (global + dense aligned patches) for cheap repeated
/// prompt scoring without repeating the vision pass.
#[derive(Debug, Clone)]
pub struct CachedFrameMlx {
    pub grid_h: usize,
    pub grid_w: usize,
    pub embed_dim: usize,
    pub patch_dim: usize,
    /// `[1, embed_dim]` L2-normalized float32 global image embedding.
    pub(crate) global_norm: Array,
    /// `[grid_h * grid_w, patch_dim]` L2-normalized float32 aligned patch embeddings.
    pub(crate) patches_norm: Array,
    /// `[1, embed_dim]` unnormalized float32 global image embedding.
    pub(crate) global_raw: Array,
    /// `[grid_h * grid_w, patch_dim]` unnormalized float32 aligned patch embeddings.
    pub(crate) patches_raw: Array,
}

/// GPU-resident encoded text embeddings for cheap repeated frame scoring.
#[derive(Debug, Clone)]
pub struct CachedTextMlx {
    pub num_prompts: usize,
    pub embed_dim: usize,
    pub patch_dim: usize,
    /// `[num_prompts, embed_dim]` unnormalized float32 text embeddings.
    pub(crate) raw: Array,
    /// `[num_prompts, embed_dim]` L2-normalized float32 global text embeddings.
    pub(crate) global_norm: Array,
    /// `[num_prompts, patch_dim]` L2-normalized float32 patch-aligned second half (`[:, patch_dim..]`).
    pub(crate) patch_half_norm: Array,
    pub logit_scale: f32,
    pub logit_scale_exp: f32,
}

fn l2_normalize_mlx_f32(s: &Stream, x: &Array) -> Result<Array> {
    let xf = s.astype(x, dtype::MLX_FLOAT32).map_err(runtime)?;
    let sq = s.square(&xf).map_err(runtime)?;
    let sum = s.sum_axis(&sq, -1, true).map_err(runtime)?;
    let eps = Array::scalar(1e-24);
    let inv = s.rsqrt(&s.maximum(&sum, &eps).map_err(runtime)?).map_err(runtime)?;
    s.multiply(&xf, &inv).map_err(runtime)
}

fn apply_rope_patches(
    s: &Stream,
    x: &Array,
    prefix: i32,
    cos: &Array,
    sin: &Array,
    half: i32,
    head_dim: i32,
) -> Result<Array> {
    let dt = x.dtype();
    let shape = x.shape();
    let b = shape[0];
    let h = shape[1];
    let n = shape[2];

    let x_pre = s.slice(x, &[0, 0, 0, 0], &[b, h, prefix, head_dim]).map_err(runtime)?;
    let x_pat = s
        .astype(
            &s.slice(x, &[0, 0, prefix, 0], &[b, h, n, head_dim]).map_err(runtime)?,
            dtype::MLX_FLOAT32,
        )
        .map_err(runtime)?;

    let x1 = s
        .slice(&x_pat, &[0, 0, 0, 0], &[b, h, n - prefix, half])
        .map_err(runtime)?;
    let x2 = s
        .slice(&x_pat, &[0, 0, 0, half], &[b, h, n - prefix, head_dim])
        .map_err(runtime)?;
    let neg_x2 = s.negative(&x2).map_err(runtime)?;
    let rot = s.concatenate(&[&neg_x2, &x1], 3).map_err(runtime)?;

    let term1 = s.multiply(&x_pat, cos).map_err(runtime)?;
    let term2 = s.multiply(&rot, sin).map_err(runtime)?;
    let rotated = s
        .astype(&s.add(&term1, &term2).map_err(runtime)?, dt)
        .map_err(runtime)?;
    s.concatenate(&[&x_pre, &rotated], 2).map_err(runtime)
}

/// DINOv3 `dino.txt` vision-language alignment model running on macOS MLX.
#[derive(Debug)]
pub struct DinoTxtMlx {
    s: Stream,
    config: Config,
    dtype: Dtype,
    tokenizer: Option<ClipTokenizer>,
    gelu: Function,
    silu: Function,

    // Vision backbone (DINOv3 ViT-L/16)
    cls_token: Array,
    register_tokens: Array,
    patch_proj_w_t: Array,
    patch_proj_b: Array,
    bb_blocks: Vec<BackboneBlock>,
    bb_norm_w: Array,
    bb_norm_b: Array,
    rope_cache: VecDeque<((usize, usize), Array, Array)>,

    // Vision alignment head (2 SwiGLU blocks without RoPE)
    vh_blocks: Vec<VisionHeadBlock>,
    vh_ln_final_w: Array,
    vh_ln_final_b: Array,

    // Causal Text Transformer + projection
    text_tok_emb: Array,
    text_pos_emb: Array,
    text_blocks: Vec<TextBlock>,
    text_ln_final_w: Array,
    text_ln_final_b: Array,
    text_lin_proj: Linear,

    logit_scale: f32,
    logit_scale_exp: f32,
}

impl DinoTxtMlx {
    /// Load a user-supplied local converted model directory (`config.json`, `model.safetensors`,
    /// and optionally `bpe_simple_vocab_16e6.txt.gz` or explicit `vocab_path`).
    pub fn load(model_dir: &Path, vocab_path: Option<&Path>, device: Device, dtype: Dtype) -> Result<Self> {
        let config = Config::from_file(&model_dir.join("config.json"))?;
        let s = Stream::new(device);
        let tensors = s
            .load_safetensors(&model_dir.join("model.safetensors"))
            .map_err(runtime)?;
        let tokenizer = if let Some(vp) = vocab_path {
            Some(ClipTokenizer::from_file(vp, config.text.context_length)?)
        } else {
            let default_vp = model_dir.join("bpe_simple_vocab_16e6.txt.gz");
            if default_vp.is_file() {
                Some(ClipTokenizer::from_file(&default_vp, config.text.context_length)?)
            } else {
                None
            }
        };
        Self::from_tensors(config, tensors, tokenizer, device, dtype)
    }

    /// Construct directly from in-memory tensors (used by zero-file synthetic tests).
    pub fn from_tensors(
        config: Config,
        mut tensors: BTreeMap<String, Array>,
        tokenizer: Option<ClipTokenizer>,
        device: Device,
        dtype_enum: Dtype,
    ) -> Result<Self> {
        config.validate()?;
        let s = Stream::new(device);
        let dt = dtype_enum.mlx();
        let gelu = compile_exact_gelu(device)?;
        let silu = compile_silu(device)?;

        let vb = &config.vision_backbone;
        let d = vb.hidden_size;
        let p = vb.patch_size;
        let cls_token = s
            .astype(
                &take_tensor(&mut tensors, "vision.backbone.cls_token", &[1, 1, d as i32])?,
                dt,
            )
            .map_err(runtime)?;
        let register_tokens = s
            .astype(
                &take_tensor(
                    &mut tensors,
                    "vision.backbone.register_tokens",
                    &[1, vb.num_register_tokens as i32, d as i32],
                )?,
                dt,
            )
            .map_err(runtime)?;
        let patch_w = take_tensor(
            &mut tensors,
            "vision.backbone.patch_embed.weight",
            &[d as i32, 3, p as i32, p as i32],
        )?;
        let patch_w_flat = s.reshape(&patch_w, &[d as i32, (3 * p * p) as i32]).map_err(runtime)?;
        let patch_proj_w_t = s
            .astype(&s.transpose(&patch_w_flat, &[1, 0]).map_err(runtime)?, dt)
            .map_err(runtime)?;
        let patch_proj_b = s
            .astype(
                &take_tensor(&mut tensors, "vision.backbone.patch_embed.bias", &[d as i32])?,
                dt,
            )
            .map_err(runtime)?;

        let mut bb_blocks = Vec::with_capacity(vb.num_hidden_layers);
        for i in 0..vb.num_hidden_layers {
            let pfx = format!("vision.backbone.blocks.{i}");
            bb_blocks.push(BackboneBlock {
                norm1_w: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm1.weight"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm1_b: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm1.bias"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                q: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.q"), d, d, true, dt)?,
                k: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.k"), d, d, false, dt)?,
                v: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.v"), d, d, true, dt)?,
                proj: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.proj"), d, d, true, dt)?,
                ls1: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.ls1.gamma"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm2_w: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm2.weight"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm2_b: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm2.bias"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                fc1: Linear::load(
                    &s,
                    &mut tensors,
                    &format!("{pfx}.mlp.fc1"),
                    d,
                    vb.intermediate_size,
                    true,
                    dt,
                )?,
                fc2: Linear::load(
                    &s,
                    &mut tensors,
                    &format!("{pfx}.mlp.fc2"),
                    vb.intermediate_size,
                    d,
                    true,
                    dt,
                )?,
                ls2: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.ls2.gamma"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
            });
        }
        let bb_norm_w = s
            .astype(
                &take_tensor(&mut tensors, "vision.backbone.norm.weight", &[d as i32])?,
                dt,
            )
            .map_err(runtime)?;
        let bb_norm_b = s
            .astype(
                &take_tensor(&mut tensors, "vision.backbone.norm.bias", &[d as i32])?,
                dt,
            )
            .map_err(runtime)?;

        // Vision alignment head
        let vh = &config.vision_head;
        let sw = vh.swiglu_hidden_size;
        let mut vh_blocks = Vec::with_capacity(vh.num_blocks);
        for i in 0..vh.num_blocks {
            let pfx = format!("vision.head.blocks.{i}");
            vh_blocks.push(VisionHeadBlock {
                norm1_w: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm1.weight"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm1_b: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm1.bias"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                qkv: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.qkv"), d, d * 3, false, dt)?,
                proj: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.proj"), d, d, true, dt)?,
                ls1: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.ls1.gamma"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm2_w: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm2.weight"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm2_b: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm2.bias"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                w1: Linear::load(&s, &mut tensors, &format!("{pfx}.mlp.w1"), d, sw, true, dt)?,
                w2: Linear::load(&s, &mut tensors, &format!("{pfx}.mlp.w2"), d, sw, true, dt)?,
                w3: Linear::load(&s, &mut tensors, &format!("{pfx}.mlp.w3"), sw, d, true, dt)?,
                ls2: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.ls2.gamma"), &[d as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
            });
        }
        let vh_ln_final_w = s
            .astype(
                &take_tensor(&mut tensors, "vision.head.ln_final.weight", &[d as i32])?,
                dt,
            )
            .map_err(runtime)?;
        let vh_ln_final_b = s
            .astype(
                &take_tensor(&mut tensors, "vision.head.ln_final.bias", &[d as i32])?,
                dt,
            )
            .map_err(runtime)?;

        // Text transformer
        let tx = &config.text;
        let td = tx.hidden_size;
        let text_tok_emb = s
            .astype(
                &take_tensor(
                    &mut tensors,
                    "text.token_embedding.weight",
                    &[tx.vocab_size as i32, td as i32],
                )?,
                dt,
            )
            .map_err(runtime)?;
        let text_pos_emb = s
            .astype(
                &take_tensor(
                    &mut tensors,
                    "text.positional_embedding",
                    &[tx.context_length as i32, td as i32],
                )?,
                dt,
            )
            .map_err(runtime)?;

        let mut text_blocks = Vec::with_capacity(tx.num_hidden_layers);
        for i in 0..tx.num_hidden_layers {
            let pfx = format!("text.blocks.{i}");
            text_blocks.push(TextBlock {
                norm1_w: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm1.weight"), &[td as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm1_b: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm1.bias"), &[td as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                qkv: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.qkv"), td, td * 3, false, dt)?,
                proj: Linear::load(&s, &mut tensors, &format!("{pfx}.attn.proj"), td, td, true, dt)?,
                norm2_w: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm2.weight"), &[td as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                norm2_b: s
                    .astype(
                        &take_tensor(&mut tensors, &format!("{pfx}.norm2.bias"), &[td as i32])?,
                        dt,
                    )
                    .map_err(runtime)?,
                fc1: Linear::load(&s, &mut tensors, &format!("{pfx}.mlp.fc1"), td, tx.ffn_dim, true, dt)?,
                fc2: Linear::load(&s, &mut tensors, &format!("{pfx}.mlp.fc2"), tx.ffn_dim, td, true, dt)?,
            });
        }
        let text_ln_final_w = s
            .astype(&take_tensor(&mut tensors, "text.ln_final.weight", &[td as i32])?, dt)
            .map_err(runtime)?;
        let text_ln_final_b = s
            .astype(&take_tensor(&mut tensors, "text.ln_final.bias", &[td as i32])?, dt)
            .map_err(runtime)?;
        let text_lin_proj = Linear::load(
            &s,
            &mut tensors,
            "text.linear_projection",
            td,
            config.embed_dim,
            false,
            dt,
        )?;

        let ls_arr = take_tensor(&mut tensors, "logit_scale", &[1])?;
        let ls_vals = s.to_f32(&ls_arr).map_err(runtime)?;
        let logit_scale = ls_vals[0];
        let logit_scale_exp = (logit_scale as f64).exp() as f32;

        let model = Self {
            s,
            config,
            dtype: dtype_enum,
            tokenizer,
            gelu,
            silu,
            cls_token,
            register_tokens,
            patch_proj_w_t,
            patch_proj_b,
            bb_blocks,
            bb_norm_w,
            bb_norm_b,
            rope_cache: VecDeque::new(),
            vh_blocks,
            vh_ln_final_w,
            vh_ln_final_b,
            text_tok_emb,
            text_pos_emb,
            text_blocks,
            text_ln_final_w,
            text_ln_final_b,
            text_lin_proj,
            logit_scale,
            logit_scale_exp,
        };

        // Materialize all model weights on device once at load time.
        let mut all = vec![
            &model.cls_token,
            &model.register_tokens,
            &model.patch_proj_w_t,
            &model.patch_proj_b,
            &model.bb_norm_w,
            &model.bb_norm_b,
            &model.vh_ln_final_w,
            &model.vh_ln_final_b,
            &model.text_tok_emb,
            &model.text_pos_emb,
            &model.text_ln_final_w,
            &model.text_ln_final_b,
        ];
        for blk in &model.bb_blocks {
            all.extend(blk.arrays());
        }
        for blk in &model.vh_blocks {
            all.extend(blk.arrays());
        }
        for blk in &model.text_blocks {
            all.extend(blk.arrays());
        }
        all.extend(model.text_lin_proj.arrays());
        barz_mlx::eval(&all).map_err(runtime)?;

        Ok(model)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn tokenizer(&self) -> Option<&ClipTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn logit_scale(&self) -> f32 {
        self.logit_scale
    }

    pub fn logit_scale_exp(&self) -> f32 {
        self.logit_scale_exp
    }

    fn rope_for_grid(&mut self, hp: usize, wp: usize) -> Result<(Array, Array)> {
        if let Some((_, cos, sin)) = self.rope_cache.iter().find(|(k, _, _)| *k == (hp, wp)) {
            return Ok((cos.clone(), sin.clone()));
        }
        let hd = self.config.vision_backbone.head_dim();
        let (cos_v, sin_v) = rope_tables_2d(hp, wp, hd, self.config.vision_backbone.rope_theta);
        let n = (hp * wp) as i32;
        let cos = Array::from_f32(&cos_v, &[1, 1, n, hd as i32]);
        let sin = Array::from_f32(&sin_v, &[1, 1, n, hd as i32]);
        barz_mlx::eval(&[&cos, &sin]).map_err(runtime)?;
        if self.rope_cache.len() >= MAX_ROPE_CACHE {
            self.rope_cache.pop_front();
        }
        self.rope_cache.push_back(((hp, wp), cos.clone(), sin.clone()));
        Ok((cos, sin))
    }

    /// Run the frozen DINOv3 vision backbone on a batch of pre-packed patches `[B, N_p, 3*P*P]`
    /// and return the final LayerNormed token sequence `[B, 1 + R + N_p, D]`.
    fn run_backbone_batch(&mut self, packed: &[f32], batch: usize, hp: usize, wp: usize) -> Result<Array> {
        let (cos, sin) = self.rope_for_grid(hp, wp)?;
        let vb = &self.config.vision_backbone;
        let dt = self.dtype.mlx();
        let p = vb.patch_size;
        let d = vb.hidden_size as i32;
        let heads = vb.num_attention_heads as i32;
        let hd = vb.head_dim() as i32;
        let half = hd / 2;
        let prefix = vb.prefix_tokens() as i32;
        let scale = (hd as f32).powf(-0.5);
        let n_p = (hp * wp) as i32;
        let b = batch as i32;

        let patches_in = Array::from_f32(packed, &[b, n_p, (3 * p * p) as i32]);
        let patches_in = self.s.astype(&patches_in, dt).map_err(runtime)?;
        let patches_emb = self
            .s
            .add(
                &self.s.matmul(&patches_in, &self.patch_proj_w_t).map_err(runtime)?,
                &self.patch_proj_b,
            )
            .map_err(runtime)?;

        let cls = self.s.broadcast_to(&self.cls_token, &[b, 1, d]).map_err(runtime)?;
        let mut x = if vb.num_register_tokens > 0 {
            let reg = self
                .s
                .broadcast_to(&self.register_tokens, &[b, vb.num_register_tokens as i32, d])
                .map_err(runtime)?;
            self.s.concatenate(&[&cls, &reg, &patches_emb], 1).map_err(runtime)?
        } else {
            self.s.concatenate(&[&cls, &patches_emb], 1).map_err(runtime)?
        };

        let n = prefix + n_p;
        for blk in &self.bb_blocks {
            let h1 = self
                .s
                .layer_norm(&x, &blk.norm1_w, &blk.norm1_b, vb.layer_norm_eps)
                .map_err(runtime)?;
            let q = blk.q.run(&self.s, &h1)?;
            let k = blk.k.run(&self.s, &h1)?;
            let v = blk.v.run(&self.s, &h1)?;

            let q = self
                .s
                .transpose(&self.s.reshape(&q, &[b, n, heads, hd]).map_err(runtime)?, &[0, 2, 1, 3])
                .map_err(runtime)?;
            let k = self
                .s
                .transpose(&self.s.reshape(&k, &[b, n, heads, hd]).map_err(runtime)?, &[0, 2, 1, 3])
                .map_err(runtime)?;
            let v = self
                .s
                .transpose(&self.s.reshape(&v, &[b, n, heads, hd]).map_err(runtime)?, &[0, 2, 1, 3])
                .map_err(runtime)?;

            let q = apply_rope_patches(&self.s, &q, prefix, &cos, &sin, half, hd)?;
            let k = apply_rope_patches(&self.s, &k, prefix, &cos, &sin, half, hd)?;

            let attn = self.s.attention(&q, &k, &v, scale, Mask::All).map_err(runtime)?;
            let attn = self
                .s
                .reshape(&self.s.transpose(&attn, &[0, 2, 1, 3]).map_err(runtime)?, &[b, n, d])
                .map_err(runtime)?;
            let attn = blk.proj.run(&self.s, &attn)?;
            let attn = self.s.multiply(&attn, &blk.ls1).map_err(runtime)?;
            x = self.s.add(&x, &attn).map_err(runtime)?;

            let h2 = self
                .s
                .layer_norm(&x, &blk.norm2_w, &blk.norm2_b, vb.layer_norm_eps)
                .map_err(runtime)?;
            let ff = blk.fc1.run(&self.s, &h2)?;
            let ff = self.gelu.call(&[&ff]).map_err(runtime)?.pop().unwrap();
            let ff = blk.fc2.run(&self.s, &ff)?;
            let ff = self.s.multiply(&ff, &blk.ls2).map_err(runtime)?;
            x = self.s.add(&x, &ff).map_err(runtime)?;
        }

        self.s
            .layer_norm(&x, &self.bb_norm_w, &self.bb_norm_b, vb.layer_norm_eps)
            .map_err(runtime)
    }

    /// Run the 2-block SwiGLU `VisionHead` (no RoPE) on backbone tokens `[B, 1 + R + N_p, D]`,
    /// returning `(global_raw [B, 2D], patches_raw [B, N_p, D])`.
    fn run_vision_head(&self, tokens: &Array, batch: usize, n_p: usize) -> Result<(Array, Array)> {
        let vb = &self.config.vision_backbone;
        let vh = &self.config.vision_head;
        let b = batch as i32;
        let d = vb.hidden_size as i32;
        let heads = vh.num_attention_heads as i32;
        let hd = d / heads;
        let scale = (hd as f32).powf(-0.5);
        let prefix = vb.prefix_tokens() as i32;
        let n = prefix + n_p as i32;

        let mut x = tokens.clone();
        for blk in &self.vh_blocks {
            let h1 = self
                .s
                .layer_norm(&x, &blk.norm1_w, &blk.norm1_b, vh.layer_norm_eps)
                .map_err(runtime)?;
            let qkv = blk.qkv.run(&self.s, &h1)?;
            let qkv = self.s.reshape(&qkv, &[b, n, 3, heads, hd]).map_err(runtime)?;
            let q = self
                .s
                .transpose(
                    &self
                        .s
                        .reshape(
                            &self
                                .s
                                .slice(&qkv, &[0, 0, 0, 0, 0], &[b, n, 1, heads, hd])
                                .map_err(runtime)?,
                            &[b, n, heads, hd],
                        )
                        .map_err(runtime)?,
                    &[0, 2, 1, 3],
                )
                .map_err(runtime)?;
            let k = self
                .s
                .transpose(
                    &self
                        .s
                        .reshape(
                            &self
                                .s
                                .slice(&qkv, &[0, 0, 1, 0, 0], &[b, n, 2, heads, hd])
                                .map_err(runtime)?,
                            &[b, n, heads, hd],
                        )
                        .map_err(runtime)?,
                    &[0, 2, 1, 3],
                )
                .map_err(runtime)?;
            let v = self
                .s
                .transpose(
                    &self
                        .s
                        .reshape(
                            &self
                                .s
                                .slice(&qkv, &[0, 0, 2, 0, 0], &[b, n, 3, heads, hd])
                                .map_err(runtime)?,
                            &[b, n, heads, hd],
                        )
                        .map_err(runtime)?,
                    &[0, 2, 1, 3],
                )
                .map_err(runtime)?;

            let attn = self.s.attention(&q, &k, &v, scale, Mask::All).map_err(runtime)?;
            let attn = self
                .s
                .reshape(&self.s.transpose(&attn, &[0, 2, 1, 3]).map_err(runtime)?, &[b, n, d])
                .map_err(runtime)?;
            let attn = blk.proj.run(&self.s, &attn)?;
            let attn = self.s.multiply(&attn, &blk.ls1).map_err(runtime)?;
            x = self.s.add(&x, &attn).map_err(runtime)?;

            let h2 = self
                .s
                .layer_norm(&x, &blk.norm2_w, &blk.norm2_b, vh.layer_norm_eps)
                .map_err(runtime)?;
            let w1 = blk.w1.run(&self.s, &h2)?;
            let w2 = blk.w2.run(&self.s, &h2)?;
            let sw = self.silu.call(&[&w1]).map_err(runtime)?.pop().unwrap();
            let sw = self.s.multiply(&sw, &w2).map_err(runtime)?;
            let ff = blk.w3.run(&self.s, &sw)?;
            let ff = self.s.multiply(&ff, &blk.ls2).map_err(runtime)?;
            x = self.s.add(&x, &ff).map_err(runtime)?;
        }

        let normed = self
            .s
            .layer_norm(&x, &self.vh_ln_final_w, &self.vh_ln_final_b, vh.layer_norm_eps)
            .map_err(runtime)?;
        let cls_head = self
            .s
            .reshape(
                &self.s.slice(&normed, &[0, 0, 0], &[b, 1, d]).map_err(runtime)?,
                &[b, d],
            )
            .map_err(runtime)?;
        let patches_head = self.s.slice(&normed, &[0, prefix, 0], &[b, n, d]).map_err(runtime)?;
        let mean_patches = self.s.mean_axis(&patches_head, 1, false).map_err(runtime)?;
        let global_raw = self.s.concatenate(&[&cls_head, &mean_patches], 1).map_err(runtime)?;
        Ok((global_raw, patches_head))
    }

    /// Expose normalized backbone `(cls [D], registers [R*D], patches [N_p*D])` for isolated
    /// backbone verification against upstream `VisionTower.get_backbone_features`.
    pub fn debug_backbone_features(
        &mut self,
        rgb: Rgb8<'_>,
        target_hw: Option<(usize, usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let (th, tw) = target_hw.unwrap_or((
            self.config.preprocess.default_height,
            self.config.preprocess.default_width,
        ));
        let p = self.config.vision_backbone.patch_size;
        let nchw = preprocess(rgb, th, tw, &self.config.preprocess)?;
        let packed = pack_patches(&nchw, th, tw, p)?;
        let hp = th / p;
        let wp = tw / p;
        let out = self.run_backbone_batch(&packed, 1, hp, wp)?;
        let d = self.config.vision_backbone.hidden_size;
        let r = self.config.vision_backbone.num_register_tokens;
        let flat = self.s.to_f32(&out).map_err(runtime)?;
        let cls = flat[0..d].to_vec();
        let reg = flat[d..(1 + r) * d].to_vec();
        let patches = flat[(1 + r) * d..].to_vec();
        Ok((cls, reg, patches))
    }

    /// Encode one RGB image into GPU-resident [`CachedFrameMlx`] (global + aligned patch
    /// embeddings), supporting both square and non-square patch grids.
    pub fn encode_image_cached(&mut self, rgb: Rgb8<'_>, target_hw: Option<(usize, usize)>) -> Result<CachedFrameMlx> {
        let (th, tw) = target_hw.unwrap_or((
            self.config.preprocess.default_height,
            self.config.preprocess.default_width,
        ));
        let p = self.config.vision_backbone.patch_size;
        let nchw = preprocess(rgb, th, tw, &self.config.preprocess)?;
        let packed = pack_patches(&nchw, th, tw, p)?;
        let hp = th / p;
        let wp = tw / p;
        let n_p = hp * wp;

        let bb = self.run_backbone_batch(&packed, 1, hp, wp)?;
        let (global_raw, patches_raw_b) = self.run_vision_head(&bb, 1, n_p)?;
        let patches_raw = self
            .s
            .reshape(
                &patches_raw_b,
                &[n_p as i32, self.config.vision_backbone.hidden_size as i32],
            )
            .map_err(runtime)?;
        let global_raw_f32 = self.s.astype(&global_raw, dtype::MLX_FLOAT32).map_err(runtime)?;
        let patches_raw_f32 = self.s.astype(&patches_raw, dtype::MLX_FLOAT32).map_err(runtime)?;
        let global_norm = l2_normalize_mlx_f32(&self.s, &global_raw_f32)?;
        let patches_norm = l2_normalize_mlx_f32(&self.s, &patches_raw_f32)?;
        barz_mlx::eval(&[&global_raw_f32, &patches_raw_f32, &global_norm, &patches_norm]).map_err(runtime)?;

        Ok(CachedFrameMlx {
            grid_h: hp,
            grid_w: wp,
            embed_dim: self.config.embed_dim,
            patch_dim: self.config.vision_backbone.hidden_size,
            global_norm,
            patches_norm,
            global_raw: global_raw_f32,
            patches_raw: patches_raw_f32,
        })
    }

    /// Materialize a GPU-resident [`CachedFrameMlx`] into a CPU [`AlignedFrame`].
    pub fn frame_to_cpu(&self, cached: &CachedFrameMlx) -> Result<AlignedFrame> {
        Ok(AlignedFrame {
            grid_h: cached.grid_h,
            grid_w: cached.grid_w,
            embed_dim: cached.embed_dim,
            patch_dim: cached.patch_dim,
            global_raw: self.s.to_f32(&cached.global_raw).map_err(runtime)?,
            global_norm: self.s.to_f32(&cached.global_norm).map_err(runtime)?,
            patches_raw: self.s.to_f32(&cached.patches_raw).map_err(runtime)?,
            patches_norm: self.s.to_f32(&cached.patches_norm).map_err(runtime)?,
        })
    }

    /// Encode one RGB image and return CPU [`AlignedFrame`].
    pub fn encode_image(&mut self, rgb: Rgb8<'_>, target_hw: Option<(usize, usize)>) -> Result<AlignedFrame> {
        let cached = self.encode_image_cached(rgb, target_hw)?;
        self.frame_to_cpu(&cached)
    }

    /// Encode a batch of same-resolution RGB frames in one GPU pass (offline batch path).
    pub fn encode_images_batch(&mut self, rgbs: &[Rgb8<'_>], target_hw: (usize, usize)) -> Result<Vec<AlignedFrame>> {
        if rgbs.is_empty() {
            return Ok(Vec::new());
        }
        let (th, tw) = target_hw;
        let p = self.config.vision_backbone.patch_size;
        let hp = th / p;
        let wp = tw / p;
        let n_p = hp * wp;
        let per_frame = n_p * 3 * p * p;
        let mut packed = Vec::with_capacity(rgbs.len() * per_frame);
        for &rgb in rgbs {
            let nchw = preprocess(rgb, th, tw, &self.config.preprocess)?;
            let one = pack_patches(&nchw, th, tw, p)?;
            packed.extend_from_slice(&one);
        }

        let bb = self.run_backbone_batch(&packed, rgbs.len(), hp, wp)?;
        let (global_raw, patches_raw) = self.run_vision_head(&bb, rgbs.len(), n_p)?;
        let global_raw_f = self.s.to_f32(&global_raw).map_err(runtime)?;
        let patches_raw_f = self.s.to_f32(&patches_raw).map_err(runtime)?;

        let ed = self.config.embed_dim;
        let pd = self.config.vision_backbone.hidden_size;
        let mut out = Vec::with_capacity(rgbs.len());
        for i in 0..rgbs.len() {
            let gr = global_raw_f[i * ed..(i + 1) * ed].to_vec();
            let gn = l2_normalize_rows(&gr, ed);
            let pr = patches_raw_f[i * n_p * pd..(i + 1) * n_p * pd].to_vec();
            let pn = l2_normalize_rows(&pr, pd);
            out.push(AlignedFrame {
                grid_h: hp,
                grid_w: wp,
                embed_dim: ed,
                patch_dim: pd,
                global_raw: gr,
                global_norm: gn,
                patches_raw: pr,
                patches_norm: pn,
            });
        }
        Ok(out)
    }

    /// Encode pre-tokenized CLIP ID rows (`[P, context_length]`) into GPU-resident [`CachedTextMlx`].
    pub fn encode_tokens_cached(&self, token_rows: &[Vec<i32>]) -> Result<CachedTextMlx> {
        if token_rows.is_empty() {
            return Err(Error::Input("at least one prompt token row is required".into()));
        }
        let tx = &self.config.text;
        let seq_len = tx.context_length;
        let b = token_rows.len();
        let mut flat_ids = Vec::with_capacity(b * seq_len);
        let mut eot_positions = Vec::with_capacity(b);
        for (row_idx, row) in token_rows.iter().enumerate() {
            if row.len() != seq_len {
                return Err(Error::Input(format!(
                    "token row {row_idx} has len {}, expected context_length {seq_len}",
                    row.len()
                )));
            }
            let mut best_pos = 0usize;
            let mut best_val = i32::MIN;
            for (pos, &id) in row.iter().enumerate() {
                if id < 0 || (id as usize) >= tx.vocab_size {
                    return Err(Error::Input(format!(
                        "token id {id} at [{row_idx}, {pos}] out of bounds for vocab_size {}",
                        tx.vocab_size
                    )));
                }
                if id > best_val {
                    best_val = id;
                    best_pos = pos;
                }
                flat_ids.push(id);
            }
            eot_positions.push((row_idx * seq_len + best_pos) as i32);
        }

        let td = tx.hidden_size as i32;
        let heads = tx.num_attention_heads as i32;
        let hd = tx.head_dim() as i32;
        let scale = (hd as f32).powf(-0.5);
        let b_i32 = b as i32;
        let l_i32 = seq_len as i32;

        let ids_arr = Array::from_i32(&flat_ids, &[b_i32, l_i32]);
        let tok_emb = self.s.take(&self.text_tok_emb, &ids_arr, 0).map_err(runtime)?;
        let pos_b = self.s.expand_dims(&self.text_pos_emb, 0).map_err(runtime)?;
        let mut x = self.s.add(&tok_emb, &pos_b).map_err(runtime)?;

        for blk in &self.text_blocks {
            let h1 = self
                .s
                .layer_norm(&x, &blk.norm1_w, &blk.norm1_b, tx.layer_norm_eps)
                .map_err(runtime)?;
            let qkv = blk.qkv.run(&self.s, &h1)?;
            let qkv = self.s.reshape(&qkv, &[b_i32, l_i32, 3, heads, hd]).map_err(runtime)?;
            let q = self
                .s
                .transpose(
                    &self
                        .s
                        .reshape(
                            &self
                                .s
                                .slice(&qkv, &[0, 0, 0, 0, 0], &[b_i32, l_i32, 1, heads, hd])
                                .map_err(runtime)?,
                            &[b_i32, l_i32, heads, hd],
                        )
                        .map_err(runtime)?,
                    &[0, 2, 1, 3],
                )
                .map_err(runtime)?;
            let k = self
                .s
                .transpose(
                    &self
                        .s
                        .reshape(
                            &self
                                .s
                                .slice(&qkv, &[0, 0, 1, 0, 0], &[b_i32, l_i32, 2, heads, hd])
                                .map_err(runtime)?,
                            &[b_i32, l_i32, heads, hd],
                        )
                        .map_err(runtime)?,
                    &[0, 2, 1, 3],
                )
                .map_err(runtime)?;
            let v = self
                .s
                .transpose(
                    &self
                        .s
                        .reshape(
                            &self
                                .s
                                .slice(&qkv, &[0, 0, 2, 0, 0], &[b_i32, l_i32, 3, heads, hd])
                                .map_err(runtime)?,
                            &[b_i32, l_i32, heads, hd],
                        )
                        .map_err(runtime)?,
                    &[0, 2, 1, 3],
                )
                .map_err(runtime)?;

            let attn = self.s.attention(&q, &k, &v, scale, Mask::Causal).map_err(runtime)?;
            let attn = self
                .s
                .reshape(
                    &self.s.transpose(&attn, &[0, 2, 1, 3]).map_err(runtime)?,
                    &[b_i32, l_i32, td],
                )
                .map_err(runtime)?;
            let attn = blk.proj.run(&self.s, &attn)?;
            x = self.s.add(&x, &attn).map_err(runtime)?;

            let h2 = self
                .s
                .layer_norm(&x, &blk.norm2_w, &blk.norm2_b, tx.layer_norm_eps)
                .map_err(runtime)?;
            let ff = blk.fc1.run(&self.s, &h2)?;
            let ff = self.gelu.call(&[&ff]).map_err(runtime)?.pop().unwrap();
            let ff = blk.fc2.run(&self.s, &ff)?;
            x = self.s.add(&x, &ff).map_err(runtime)?;
        }

        let normed = self
            .s
            .layer_norm(&x, &self.text_ln_final_w, &self.text_ln_final_b, tx.layer_norm_eps)
            .map_err(runtime)?;
        let flat_normed = self.s.reshape(&normed, &[b_i32 * l_i32, td]).map_err(runtime)?;
        let eot_arr = Array::from_i32(&eot_positions, &[b_i32]);
        let pooled = self.s.take(&flat_normed, &eot_arr, 0).map_err(runtime)?;
        let raw = self.text_lin_proj.run(&self.s, &pooled)?; // [B, embed_dim]
        let raw_f32 = self.s.astype(&raw, dtype::MLX_FLOAT32).map_err(runtime)?;

        let pd = self.config.vision_backbone.hidden_size as i32;
        let ed = self.config.embed_dim as i32;
        let global_norm = l2_normalize_mlx_f32(&self.s, &raw_f32)?;
        // Second half `[:, patch_dim..2*patch_dim]` aligns with dense VisionHead patch tokens.
        let patch_half_raw = self.s.slice(&raw_f32, &[0, pd], &[b_i32, ed]).map_err(runtime)?;
        let patch_half_norm = l2_normalize_mlx_f32(&self.s, &patch_half_raw)?;
        barz_mlx::eval(&[&raw_f32, &global_norm, &patch_half_norm]).map_err(runtime)?;

        Ok(CachedTextMlx {
            num_prompts: b,
            embed_dim: self.config.embed_dim,
            patch_dim: self.config.vision_backbone.hidden_size,
            raw: raw_f32,
            global_norm,
            patch_half_norm,
            logit_scale: self.logit_scale,
            logit_scale_exp: self.logit_scale_exp,
        })
    }

    /// Tokenize and encode prompts into GPU-resident [`CachedTextMlx`].
    pub fn encode_text_cached(&self, prompts: &[&str]) -> Result<CachedTextMlx> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            Error::Config("no CLIP BPE tokenizer loaded; pass vocab_path or use encode_tokens*".into())
        })?;
        let rows = tok.tokenize(prompts);
        self.encode_tokens_cached(&rows)
    }

    /// Materialize a GPU-resident [`CachedTextMlx`] into CPU [`TextEmbeddings`].
    pub fn text_to_cpu(&self, cached: &CachedTextMlx) -> Result<TextEmbeddings> {
        Ok(TextEmbeddings {
            num_prompts: cached.num_prompts,
            embed_dim: cached.embed_dim,
            patch_dim: cached.patch_dim,
            raw: self.s.to_f32(&cached.raw).map_err(runtime)?,
            global_norm: self.s.to_f32(&cached.global_norm).map_err(runtime)?,
            patch_half_norm: self.s.to_f32(&cached.patch_half_norm).map_err(runtime)?,
            logit_scale: cached.logit_scale,
            logit_scale_exp: cached.logit_scale_exp,
        })
    }

    /// Encode pre-tokenized rows and return CPU [`TextEmbeddings`].
    pub fn encode_tokens(&self, token_rows: &[Vec<i32>]) -> Result<TextEmbeddings> {
        let cached = self.encode_tokens_cached(token_rows)?;
        self.text_to_cpu(&cached)
    }

    /// Tokenize and encode prompts and return CPU [`TextEmbeddings`].
    pub fn encode_text(&self, prompts: &[&str]) -> Result<TextEmbeddings> {
        let cached = self.encode_text_cached(prompts)?;
        self.text_to_cpu(&cached)
    }

    /// Score a GPU-cached [`CachedFrameMlx`] against GPU-cached [`CachedTextMlx`] without
    /// repeating either the vision pass or the text pass.
    ///
    /// Returns `(GlobalLogits, PatchSimilarityMaps)` explicitly separated:
    /// - `GlobalLogits`: `logit_scale.exp() * dot(img_global_norm, text_global_norm)`
    /// - `PatchSimilarityMaps`: unscaled `dot(img_patches_norm, text_patch_half_norm)`
    pub fn score_cached(
        &self,
        frame: &CachedFrameMlx,
        text: &CachedTextMlx,
    ) -> Result<(GlobalLogits, PatchSimilarityMaps)> {
        if frame.embed_dim != text.embed_dim || frame.patch_dim != text.patch_dim {
            return Err(Error::Input(
                "cached frame and text embedding dimensions disagree".into(),
            ));
        }
        let text_global_t = self.s.transpose(&text.global_norm, &[1, 0]).map_err(runtime)?;
        let global_cos_arr = self.s.matmul(&frame.global_norm, &text_global_t).map_err(runtime)?; // [1, P]
        let scale_arr = Array::scalar(text.logit_scale_exp);
        let global_logits_arr = self.s.multiply(&global_cos_arr, &scale_arr).map_err(runtime)?;

        let patches_t = self.s.transpose(&frame.patches_norm, &[1, 0]).map_err(runtime)?; // [pd, N_p]
        let patch_cos_arr = self.s.matmul(&text.patch_half_norm, &patches_t).map_err(runtime)?; // [P, N_p]

        barz_mlx::eval(&[&global_cos_arr, &global_logits_arr, &patch_cos_arr]).map_err(runtime)?;
        let cosines = self.s.to_f32(&global_cos_arr).map_err(runtime)?;
        let logits = self.s.to_f32(&global_logits_arr).map_err(runtime)?;
        let patch_cosines = self.s.to_f32(&patch_cos_arr).map_err(runtime)?;

        Ok((
            GlobalLogits {
                logits,
                cosines,
                logit_scale_exp: text.logit_scale_exp,
            },
            PatchSimilarityMaps {
                num_prompts: text.num_prompts,
                grid_h: frame.grid_h,
                grid_w: frame.grid_w,
                cosines: patch_cosines,
            },
        ))
    }
}

/// Deterministic synthetic weights matching `config` for zero-file unit tests.
pub fn synthetic_tensors(config: &Config, seed: u64) -> BTreeMap<String, Array> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
    let mut next_f32 = |scale: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let mut rand_arr = |shape: &[i32], scale: f32| -> Array {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..len).map(|_| next_f32(scale)).collect();
        Array::from_f32(&data, shape)
    };
    let ones = |n: usize| -> Array { Array::from_f32(&vec![1.0f32; n], &[n as i32]) };
    let zeros = |n: usize| -> Array { Array::from_f32(&vec![0.0f32; n], &[n as i32]) };

    let mut map = BTreeMap::new();
    let vb = &config.vision_backbone;
    let d = vb.hidden_size;
    let p = vb.patch_size;
    map.insert("vision.backbone.cls_token".into(), rand_arr(&[1, 1, d as i32], 0.05));
    map.insert(
        "vision.backbone.register_tokens".into(),
        rand_arr(&[1, vb.num_register_tokens as i32, d as i32], 0.05),
    );
    map.insert(
        "vision.backbone.patch_embed.weight".into(),
        rand_arr(&[d as i32, 3, p as i32, p as i32], 0.05),
    );
    map.insert("vision.backbone.patch_embed.bias".into(), zeros(d));
    for i in 0..vb.num_hidden_layers {
        let pfx = format!("vision.backbone.blocks.{i}");
        map.insert(format!("{pfx}.norm1.weight"), ones(d));
        map.insert(format!("{pfx}.norm1.bias"), zeros(d));
        for proj in ["q", "k", "v", "proj"] {
            map.insert(
                format!("{pfx}.attn.{proj}.weight"),
                rand_arr(&[d as i32, d as i32], 0.05),
            );
            if proj != "k" {
                map.insert(format!("{pfx}.attn.{proj}.bias"), rand_arr(&[d as i32], 0.01));
            }
        }
        map.insert(format!("{pfx}.ls1.gamma"), rand_arr(&[d as i32], 0.2));
        map.insert(format!("{pfx}.norm2.weight"), ones(d));
        map.insert(format!("{pfx}.norm2.bias"), zeros(d));
        map.insert(
            format!("{pfx}.mlp.fc1.weight"),
            rand_arr(&[vb.intermediate_size as i32, d as i32], 0.05),
        );
        map.insert(format!("{pfx}.mlp.fc1.bias"), zeros(vb.intermediate_size));
        map.insert(
            format!("{pfx}.mlp.fc2.weight"),
            rand_arr(&[d as i32, vb.intermediate_size as i32], 0.05),
        );
        map.insert(format!("{pfx}.mlp.fc2.bias"), zeros(d));
        map.insert(format!("{pfx}.ls2.gamma"), rand_arr(&[d as i32], 0.2));
    }
    map.insert("vision.backbone.norm.weight".into(), ones(d));
    map.insert("vision.backbone.norm.bias".into(), zeros(d));

    let vh = &config.vision_head;
    let sw = vh.swiglu_hidden_size;
    for i in 0..vh.num_blocks {
        let pfx = format!("vision.head.blocks.{i}");
        map.insert(format!("{pfx}.norm1.weight"), ones(d));
        map.insert(format!("{pfx}.norm1.bias"), zeros(d));
        map.insert(
            format!("{pfx}.attn.qkv.weight"),
            rand_arr(&[(3 * d) as i32, d as i32], 0.05),
        );
        map.insert(format!("{pfx}.attn.proj.weight"), rand_arr(&[d as i32, d as i32], 0.05));
        map.insert(format!("{pfx}.attn.proj.bias"), zeros(d));
        map.insert(format!("{pfx}.ls1.gamma"), rand_arr(&[d as i32], 0.2));
        map.insert(format!("{pfx}.norm2.weight"), ones(d));
        map.insert(format!("{pfx}.norm2.bias"), zeros(d));
        map.insert(format!("{pfx}.mlp.w1.weight"), rand_arr(&[sw as i32, d as i32], 0.05));
        map.insert(format!("{pfx}.mlp.w1.bias"), zeros(sw));
        map.insert(format!("{pfx}.mlp.w2.weight"), rand_arr(&[sw as i32, d as i32], 0.05));
        map.insert(format!("{pfx}.mlp.w2.bias"), zeros(sw));
        map.insert(format!("{pfx}.mlp.w3.weight"), rand_arr(&[d as i32, sw as i32], 0.05));
        map.insert(format!("{pfx}.mlp.w3.bias"), zeros(d));
        map.insert(format!("{pfx}.ls2.gamma"), rand_arr(&[d as i32], 0.2));
    }
    map.insert("vision.head.ln_final.weight".into(), ones(d));
    map.insert("vision.head.ln_final.bias".into(), zeros(d));

    let tx = &config.text;
    let td = tx.hidden_size;
    map.insert(
        "text.token_embedding.weight".into(),
        rand_arr(&[tx.vocab_size as i32, td as i32], 0.05),
    );
    map.insert(
        "text.positional_embedding".into(),
        rand_arr(&[tx.context_length as i32, td as i32], 0.02),
    );
    for i in 0..tx.num_hidden_layers {
        let pfx = format!("text.blocks.{i}");
        map.insert(format!("{pfx}.norm1.weight"), ones(td));
        map.insert(format!("{pfx}.norm1.bias"), zeros(td));
        map.insert(
            format!("{pfx}.attn.qkv.weight"),
            rand_arr(&[(3 * td) as i32, td as i32], 0.05),
        );
        map.insert(
            format!("{pfx}.attn.proj.weight"),
            rand_arr(&[td as i32, td as i32], 0.05),
        );
        map.insert(format!("{pfx}.attn.proj.bias"), zeros(td));
        map.insert(format!("{pfx}.norm2.weight"), ones(td));
        map.insert(format!("{pfx}.norm2.bias"), zeros(td));
        map.insert(
            format!("{pfx}.mlp.fc1.weight"),
            rand_arr(&[tx.ffn_dim as i32, td as i32], 0.05),
        );
        map.insert(format!("{pfx}.mlp.fc1.bias"), zeros(tx.ffn_dim));
        map.insert(
            format!("{pfx}.mlp.fc2.weight"),
            rand_arr(&[td as i32, tx.ffn_dim as i32], 0.05),
        );
        map.insert(format!("{pfx}.mlp.fc2.bias"), zeros(td));
    }
    map.insert("text.ln_final.weight".into(), ones(td));
    map.insert("text.ln_final.bias".into(), zeros(td));
    map.insert(
        "text.linear_projection.weight".into(),
        rand_arr(&[config.embed_dim as i32, td as i32], 0.05),
    );
    map.insert("logit_scale".into(), Array::from_f32(&[4.605_170_2], &[1]));
    map
}
