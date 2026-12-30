//! SAM 3 Promptable Concept Segmentation (image detector) on MLX (macOS only), following
//! Hugging Face `transformers`' Apache-2.0 `Sam3Model` and `CLIPTextModelWithProjection`.
//!
//! Weights for Meta's `facebook/sam3` are gated under the SAM License and are loaded from a
//! user-supplied local directory (`model.safetensors` or sharded `model.safetensors.index.json`);
//! no weights are stored in this repository.

use super::{
    ClipTokenizer, Config, DetrDecoderConfig, DetrEncoderConfig, Error, MaskDecoderConfig, PostprocessOptions,
    PreprocessConfig, Result, SegmentationResult, TextAct, TextConfig, VisionConfig, encode_boxes_sine,
    postprocess_instances, preprocess, sine_position_encoding_2d, vit_axial_rope,
};
use crate::dinov3::Rgb8;
use crate::dinov3::mlx::compile_exact_gelu;
use barz_mlx::{Array, Device, Function, Mask, Stream, dtype};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Precision in which SAM 3 weights and activations run on MLX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Float32,
    BFloat16,
    Float16,
}

impl Dtype {
    fn mlx(self) -> barz_mlx::Dtype {
        match self {
            Dtype::Float32 => dtype::MLX_FLOAT32,
            Dtype::BFloat16 => dtype::MLX_BFLOAT16,
            Dtype::Float16 => dtype::MLX_FLOAT16,
        }
    }
}

/// Convolution weight layout detected from the loaded safetensors checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvLayout {
    /// PyTorch layout: `Conv2d` `[O, I, kH, kW]`, `ConvTranspose2d` `[I, O, kH, kW]`.
    PyTorch,
    /// MLX channels-last layout: `[O, kH, kW, I]`.
    Mlx,
}

fn runtime(e: barz_mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

#[derive(Debug)]
struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.matmul(x, &self.weight_t)?;
        match &self.bias {
            Some(b) => s.add(&y, b),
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
struct LayerNorm {
    weight: Array,
    bias: Array,
    eps: f32,
}

impl LayerNorm {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        s.layer_norm(x, &self.weight, &self.bias, self.eps)
    }

    fn arrays(&self) -> [&Array; 2] {
        [&self.weight, &self.bias]
    }
}

#[derive(Debug)]
struct GroupNorm {
    weight: Array,
    bias: Array,
    num_groups: i32,
    eps: f32,
}

impl GroupNorm {
    /// GroupNorm over NHWC `[1, H, W, C]`, computing mean/variance in float32 per group.
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let dt = x.dtype();
        let shape = x.shape();
        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        let g = self.num_groups;
        let cg = c / g;
        let x32 = s.astype(x, dtype::MLX_FLOAT32)?;
        let xg = s.reshape(&x32, &[b, h * w, g, cg])?;
        let mean_hw = s.mean_axis(&xg, 1, true)?;
        let mean = s.mean_axis(&mean_hw, 3, true)?;
        let diff = s.subtract(&xg, &mean)?;
        let var_hw = s.mean_axis(&s.square(&diff)?, 1, true)?;
        let var = s.mean_axis(&var_hw, 3, true)?;
        let eps = Array::scalar(self.eps);
        let inv_std = s.rsqrt(&s.add(&var, &eps)?)?;
        let normed = s.reshape(&s.multiply(&diff, &inv_std)?, &[b, h, w, c])?;
        let normed = s.astype(&normed, dt)?;
        let scaled = s.multiply(&normed, &self.weight)?;
        s.add(&scaled, &self.bias)
    }

    fn arrays(&self) -> [&Array; 2] {
        [&self.weight, &self.bias]
    }
}

#[derive(Debug)]
struct Conv2d {
    /// `[out_channels, kH, kW, in_channels]` (MLX OHWI).
    weight: Array,
    bias: Option<Array>,
    stride: [i32; 2],
    padding: [i32; 2],
}

impl Conv2d {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.conv2d(x, &self.weight, self.stride, self.padding, [1, 1], 1)?;
        match &self.bias {
            Some(b) => s.add(&y, b),
            None => Ok(y),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        match &self.bias {
            Some(b) => vec![&self.weight, b],
            None => vec![&self.weight],
        }
    }
}

#[derive(Debug)]
struct ConvTranspose2d {
    /// `[out_channels, kH, kW, in_channels]` (MLX OHWI).
    weight: Array,
    bias: Option<Array>,
    stride: [i32; 2],
    padding: [i32; 2],
}

impl ConvTranspose2d {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.conv_transpose2d(x, &self.weight, self.stride, self.padding)?;
        match &self.bias {
            Some(b) => s.add(&y, b),
            None => Ok(y),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        match &self.bias {
            Some(b) => vec![&self.weight, b],
            None => vec![&self.weight],
        }
    }
}

#[derive(Debug)]
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl Attention {
    fn run(&self, s: &Stream, query: &Array, key: &Array, value: &Array, mask: Mask<'_>) -> barz_mlx::Result<Array> {
        let q_shape = query.shape();
        let k_shape = key.shape();
        let (b, q_len, d) = (q_shape[0], q_shape[1], q_shape[2]);
        let k_len = k_shape[1];
        let q = s.transpose(
            &s.reshape(&self.q.run(s, query)?, &[b, q_len, self.num_heads, self.head_dim])?,
            &[0, 2, 1, 3],
        )?;
        let k = s.transpose(
            &s.reshape(&self.k.run(s, key)?, &[b, k_len, self.num_heads, self.head_dim])?,
            &[0, 2, 1, 3],
        )?;
        let v = s.transpose(
            &s.reshape(&self.v.run(s, value)?, &[b, k_len, self.num_heads, self.head_dim])?,
            &[0, 2, 1, 3],
        )?;
        let out = s.attention(&q, &k, &v, self.scale, mask)?;
        let out = s.reshape(&s.transpose(&out, &[0, 2, 1, 3])?, &[b, q_len, d])?;
        self.o.run(s, &out)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.q.arrays();
        all.extend(self.k.arrays());
        all.extend(self.v.arrays());
        all.extend(self.o.arrays());
        all
    }
}

#[derive(Debug)]
struct Mlp {
    layers: Vec<Linear>,
}

impl Mlp {
    fn run_relu(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let zero = s.astype(&Array::scalar(0.0), x.dtype())?;
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.run(s, &h)?;
            if i + 1 < self.layers.len() {
                h = s.maximum(&h, &zero)?;
            }
        }
        Ok(h)
    }

    fn run_gelu(&self, s: &Stream, gelu: &Function, x: &Array) -> barz_mlx::Result<Array> {
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.run(s, &h)?;
            if i + 1 < self.layers.len() {
                h = gelu.call(&[&h])?.remove(0);
            }
        }
        Ok(h)
    }

    fn run_quick_gelu(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let k = s.astype(&Array::scalar(1.702), x.dtype())?;
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.run(s, &h)?;
            if i + 1 < self.layers.len() {
                let gate = s.sigmoid(&s.multiply(&h, &k)?)?;
                h = s.multiply(&h, &gate)?;
            }
        }
        Ok(h)
    }

    fn arrays(&self) -> Vec<&Array> {
        self.layers.iter().flat_map(|l| l.arrays()).collect()
    }
}

// --- CLIP Text Encoder ---

#[derive(Debug)]
struct ClipLayer {
    norm1: LayerNorm,
    attn: Attention,
    norm2: LayerNorm,
    mlp: Mlp,
}

#[derive(Debug)]
struct ClipTextEncoder {
    token_embedding: Array,
    position_embedding: Array,
    layers: Vec<ClipLayer>,
    final_norm: LayerNorm,
    text_projection: Linear,
    act: TextAct,
    max_position_embeddings: usize,
}

// --- Vision Backbone + FPN Neck ---

#[derive(Debug)]
struct ViTLayer {
    norm1: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm2: LayerNorm,
    mlp: Mlp,
    window_size: usize,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

#[derive(Debug)]
struct FpnLevel {
    up0: Option<ConvTranspose2d>,
    up1: Option<ConvTranspose2d>,
    proj1: Conv2d,
    proj2: Conv2d,
}

#[derive(Debug)]
struct VisionEncoder {
    patch_proj: Conv2d,
    /// Pre-tiled `[1, grid_h, grid_w, hidden_size]` position embeddings.
    tiled_pos_embed: Array,
    pre_norm: LayerNorm,
    layers: Vec<ViTLayer>,
    /// `(cos, sin)` in float32 of shape `[1, 1, window^2, head_dim]`.
    window_rope: (Array, Array),
    /// `(cos, sin)` in float32 of shape `[1, 1, grid_h * grid_w, head_dim]`.
    global_rope: (Array, Array),
    /// Levels 0 (`4.0`), 1 (`2.0`), 2 (`1.0`).
    fpn_levels: [FpnLevel; 3],
    /// Level-2 2D sine position encoding `[1, grid_h * grid_w, fpn_dim]`.
    level2_pos_enc: Array,
    grid_h: usize,
    grid_w: usize,
}

// --- DETR Encoder ---

#[derive(Debug)]
struct DetrEncoderLayer {
    norm1: LayerNorm,
    self_attn: Attention,
    norm2: LayerNorm,
    cross_attn: Attention,
    norm3: LayerNorm,
    mlp: Mlp,
}

// --- DETR Decoder ---

#[derive(Debug)]
struct DetrDecoderLayer {
    self_attn: Attention,
    self_attn_norm: LayerNorm,
    text_cross_attn: Attention,
    text_cross_attn_norm: LayerNorm,
    vision_cross_attn: Attention,
    vision_cross_attn_norm: LayerNorm,
    mlp: Mlp,
    mlp_norm: LayerNorm,
}

#[derive(Debug)]
struct DetrDecoder {
    layers: Vec<DetrDecoderLayer>,
    output_norm: LayerNorm,
    box_head: Mlp,
    /// `[1, num_queries, hidden_size]`
    query_embed: Array,
    /// `[1, num_queries, 4]` (already sigmoided initial reference boxes)
    initial_ref_boxes: Array,
    /// `[1, 1, hidden_size]`
    presence_token: Array,
    presence_head: Mlp,
    presence_norm: LayerNorm,
    ref_point_head: Mlp,
    box_rpb_embed_x: Mlp,
    box_rpb_embed_y: Mlp,
    /// `[1, 1, grid_h, 1]` normalized coordinates `0/H .. (H-1)/H`.
    coords_h: Array,
    /// `[1, 1, grid_w, 1]` normalized coordinates `0/W .. (W-1)/W`.
    coords_w: Array,
    num_heads: i32,
    hidden_size: usize,
}

// --- Dot-Product Scoring ---

#[derive(Debug)]
struct DotProductScoring {
    text_mlp: Mlp,
    text_mlp_out_norm: LayerNorm,
    text_proj: Linear,
    query_proj: Linear,
    scale: f32,
}

// --- Mask Decoder ---

#[derive(Debug)]
struct MaskDecoder {
    prompt_cross_attn: Attention,
    prompt_cross_attn_norm: LayerNorm,
    /// Two active FPN upsampling stages (level 2 -> level 1 -> level 0).
    pixel_convs: [Conv2d; 2],
    pixel_norms: [GroupNorm; 2],
    mask_embedder: Mlp,
    instance_projection: Conv2d,
    semantic_projection: Conv2d,
}

/// Cached vision encoder outputs for one frame, reusable across multiple text prompts.
#[derive(Debug, Clone)]
pub struct Sam3ImageFeatures {
    /// `[fpn0 (4x), fpn1 (2x), fpn2 (1x)]` in NHWC layout on the MLX device.
    fpn: [Array; 3],
    pub image_width: usize,
    pub image_height: usize,
    pub grid_h: usize,
    pub grid_w: usize,
}

/// Cached projected text features for one prompt, reusable across multiple video frames.
#[derive(Debug, Clone)]
pub struct Sam3TextFeatures {
    /// `[1, seq_len, fpn_hidden_size]`
    features: Array,
    /// Additive cross-attention mask `[1, 1, 1, seq_len]` (`0.0` valid, `-inf` pad).
    cross_attn_mask: Array,
    /// Valid-token weights `[1, seq_len, 1]` (`1.0` valid, `0.0` pad) in model dtype.
    valid_weights: Array,
    /// Scalar `max(num_valid, 1.0)` in model dtype.
    valid_count: Array,
    pub seq_len: usize,
    pub num_valid_tokens: usize,
}

/// Raw (pre-threshold) detector outputs matching `Sam3ImageSegmentationOutput`.
#[derive(Debug, Clone)]
pub struct RawSegmentation {
    /// Per-query classification logits `[num_queries]`.
    pub pred_logits: Vec<f32>,
    /// Global concept presence logit (clamped to `[-10, 10]`).
    pub presence_logit: f32,
    /// Normalized bounding boxes `[num_queries * 4]` in `(x0, y0, x1, y1)` order.
    pub pred_boxes_xyxy: Vec<f32>,
    /// Per-query mask logits `[num_queries * mask_height * mask_width]`.
    pub pred_masks: Vec<f32>,
    /// Semantic segmentation logits `[mask_height * mask_width]`.
    pub semantic_seg: Vec<f32>,
    pub mask_width: usize,
    pub mask_height: usize,
    pub image_width: usize,
    pub image_height: usize,
}

/// SAM 3 image detector running on MLX.
#[derive(Debug)]
pub struct Sam3Mlx {
    s: Stream,
    dtype: Dtype,
    config: Config,
    preprocess: PreprocessConfig,
    tokenizer: Option<ClipTokenizer>,
    gelu: Function,
    text_encoder: ClipTextEncoder,
    vision_encoder: VisionEncoder,
    detr_encoder_layers: Vec<DetrEncoderLayer>,
    detr_decoder: DetrDecoder,
    scoring: DotProductScoring,
    mask_decoder: MaskDecoder,
}

// --- Weight Loading Helpers ---

struct Loader<'a> {
    s: &'a Stream,
    mlx_dt: barz_mlx::Dtype,
    prefix: String,
    conv_layout: ConvLayout,
    tensors: &'a mut BTreeMap<String, Array>,
}

impl<'a> Loader<'a> {
    fn take_raw(&mut self, name: &str) -> Result<Array> {
        let full = if self.prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{}{name}", self.prefix)
        };
        self.tensors
            .remove(&full)
            .ok_or_else(|| Error::Config(format!("missing tensor {full:?} in safetensors")))
    }

    fn take(&mut self, name: &str, expected: &[i32]) -> Result<Array> {
        let a = self.take_raw(name)?;
        let shape = a.shape();
        if shape != expected {
            return Err(Error::Config(format!(
                "tensor {name:?} has shape {shape:?}, expected {expected:?}"
            )));
        }
        self.s.astype(&a, self.mlx_dt).map_err(runtime)
    }

    fn linear(&mut self, name: &str, in_f: i32, out_f: i32, has_bias: bool) -> Result<Linear> {
        let w = self.take(&format!("{name}.weight"), &[out_f, in_f])?;
        let weight_t = self.s.transpose(&w, &[1, 0]).map_err(runtime)?;
        let bias = if has_bias {
            Some(self.take(&format!("{name}.bias"), &[out_f])?)
        } else {
            None
        };
        Ok(Linear { weight_t, bias })
    }

    fn layer_norm(&mut self, name: &str, dim: i32, eps: f32) -> Result<LayerNorm> {
        let weight = self.take(&format!("{name}.weight"), &[dim])?;
        let bias = self.take(&format!("{name}.bias"), &[dim])?;
        Ok(LayerNorm { weight, bias, eps })
    }

    fn group_norm(&mut self, name: &str, num_groups: i32, channels: i32, eps: f32) -> Result<GroupNorm> {
        let weight = self.take(&format!("{name}.weight"), &[channels])?;
        let bias = self.take(&format!("{name}.bias"), &[channels])?;
        Ok(GroupNorm {
            weight,
            bias,
            num_groups,
            eps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d(
        &mut self,
        name: &str,
        in_c: i32,
        out_c: i32,
        kh: i32,
        kw: i32,
        stride: [i32; 2],
        padding: [i32; 2],
        has_bias: bool,
    ) -> Result<Conv2d> {
        let raw = self.take_raw(&format!("{name}.weight"))?;
        let shape = raw.shape();
        let weight = match self.conv_layout {
            ConvLayout::PyTorch => {
                if shape != [out_c, in_c, kh, kw] {
                    return Err(Error::Config(format!(
                        "conv2d {name}.weight has shape {shape:?}, expected [{out_c}, {in_c}, {kh}, {kw}]"
                    )));
                }
                let t = self.s.transpose(&raw, &[0, 2, 3, 1]).map_err(runtime)?;
                self.s.astype(&t, self.mlx_dt).map_err(runtime)?
            }
            ConvLayout::Mlx => {
                if shape != [out_c, kh, kw, in_c] {
                    return Err(Error::Config(format!(
                        "conv2d {name}.weight has shape {shape:?}, expected [{out_c}, {kh}, {kw}, {in_c}]"
                    )));
                }
                self.s.astype(&raw, self.mlx_dt).map_err(runtime)?
            }
        };
        let bias = if has_bias {
            Some(self.take(&format!("{name}.bias"), &[out_c])?)
        } else {
            None
        };
        Ok(Conv2d {
            weight,
            bias,
            stride,
            padding,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_transpose2d(
        &mut self,
        name: &str,
        in_c: i32,
        out_c: i32,
        kh: i32,
        kw: i32,
        stride: [i32; 2],
        padding: [i32; 2],
        has_bias: bool,
    ) -> Result<ConvTranspose2d> {
        let raw = self.take_raw(&format!("{name}.weight"))?;
        let shape = raw.shape();
        let weight = match self.conv_layout {
            ConvLayout::PyTorch => {
                if shape != [in_c, out_c, kh, kw] {
                    return Err(Error::Config(format!(
                        "conv_transpose2d {name}.weight has shape {shape:?}, expected [{in_c}, {out_c}, {kh}, {kw}]"
                    )));
                }
                let t = self.s.transpose(&raw, &[1, 2, 3, 0]).map_err(runtime)?;
                self.s.astype(&t, self.mlx_dt).map_err(runtime)?
            }
            ConvLayout::Mlx => {
                if shape != [out_c, kh, kw, in_c] {
                    return Err(Error::Config(format!(
                        "conv_transpose2d {name}.weight has shape {shape:?}, expected [{out_c}, {kh}, {kw}, {in_c}]"
                    )));
                }
                self.s.astype(&raw, self.mlx_dt).map_err(runtime)?
            }
        };
        let bias = if has_bias {
            Some(self.take(&format!("{name}.bias"), &[out_c])?)
        } else {
            None
        };
        Ok(ConvTranspose2d {
            weight,
            bias,
            stride,
            padding,
        })
    }

    fn attention(&mut self, name: &str, hidden: i32, num_heads: i32, out_proj_name: &str) -> Result<Attention> {
        let head_dim = hidden / num_heads;
        Ok(Attention {
            q: self.linear(&format!("{name}.q_proj"), hidden, hidden, true)?,
            k: self.linear(&format!("{name}.k_proj"), hidden, hidden, true)?,
            v: self.linear(&format!("{name}.v_proj"), hidden, hidden, true)?,
            o: self.linear(&format!("{name}.{out_proj_name}"), hidden, hidden, true)?,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    fn fc_mlp(&mut self, name: &str, hidden: i32, inter: i32) -> Result<Mlp> {
        Ok(Mlp {
            layers: vec![
                self.linear(&format!("{name}.fc1"), hidden, inter, true)?,
                self.linear(&format!("{name}.fc2"), inter, hidden, true)?,
            ],
        })
    }

    fn decoder_mlp(&mut self, name: &str, in_d: i32, hidden: i32, out_d: i32, num_layers: usize) -> Result<Mlp> {
        let layers = match num_layers {
            2 => vec![
                self.linear(&format!("{name}.layer1"), in_d, hidden, true)?,
                self.linear(&format!("{name}.layer2"), hidden, out_d, true)?,
            ],
            3 => vec![
                self.linear(&format!("{name}.layer1"), in_d, hidden, true)?,
                self.linear(&format!("{name}.layer2"), hidden, hidden, true)?,
                self.linear(&format!("{name}.layer3"), hidden, out_d, true)?,
            ],
            _ => return Err(Error::Config(format!("unsupported MLP depth {num_layers}"))),
        };
        Ok(Mlp { layers })
    }
}

fn load_safetensors_dir(s: &Stream, dir: &Path) -> Result<BTreeMap<String, Array>> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let bytes = std::fs::read(&index_path).map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("invalid {}: {e}", index_path.display())))?;
        let map = v
            .get("weight_map")
            .and_then(|x| x.as_object())
            .ok_or_else(|| Error::Config("model.safetensors.index.json missing weight_map".into()))?;
        let mut shards = BTreeSet::new();
        for fname in map.values() {
            if let Some(f) = fname.as_str() {
                shards.insert(f.to_owned());
            }
        }
        let mut all = BTreeMap::new();
        for shard in shards {
            let loaded = s.load_safetensors(&dir.join(&shard)).map_err(runtime)?;
            all.extend(loaded);
        }
        Ok(all)
    } else {
        s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)
    }
}

fn detect_prefix_and_layout(tensors: &BTreeMap<String, Array>, config: &Config) -> Result<(String, ConvLayout)> {
    const PROBE: &str = "vision_encoder.backbone.embeddings.patch_embeddings.projection.weight";
    let (prefix, arr) = if let Some(a) = tensors.get(PROBE) {
        (String::new(), a)
    } else if let Some(a) = tensors.get(&format!("detector_model.{PROBE}")) {
        ("detector_model.".to_owned(), a)
    } else {
        return Err(Error::Config(format!(
            "checkpoint missing {PROBE:?} (with or without \"detector_model.\" prefix)"
        )));
    };
    let h = config.vision.backbone.hidden_size as i32;
    let p = config.vision.backbone.patch_size as i32;
    let shape = arr.shape();
    let layout = if shape == [h, 3, p, p] {
        ConvLayout::PyTorch
    } else if shape == [h, p, p, 3] {
        ConvLayout::Mlx
    } else {
        return Err(Error::Config(format!(
            "unexpected patch projection shape {shape:?}; expected [{h}, 3, {p}, {p}] or [{h}, {p}, {p}, 3]"
        )));
    };
    Ok((prefix, layout))
}

fn build_text_encoder(loader: &mut Loader<'_>, cfg: &TextConfig, detr_dim: usize) -> Result<ClipTextEncoder> {
    let h = cfg.hidden_size as i32;
    let m = cfg.intermediate_size as i32;
    let heads = cfg.num_attention_heads as i32;
    let eps = cfg.layer_norm_eps;
    let token_embedding = loader.take(
        "text_encoder.text_model.embeddings.token_embedding.weight",
        &[cfg.vocab_size as i32, h],
    )?;
    let position_embedding = loader.take(
        "text_encoder.text_model.embeddings.position_embedding.weight",
        &[cfg.max_position_embeddings as i32, h],
    )?;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for i in 0..cfg.num_hidden_layers {
        let lp = format!("text_encoder.text_model.encoder.layers.{i}");
        layers.push(ClipLayer {
            norm1: loader.layer_norm(&format!("{lp}.layer_norm1"), h, eps)?,
            attn: loader.attention(&format!("{lp}.self_attn"), h, heads, "out_proj")?,
            norm2: loader.layer_norm(&format!("{lp}.layer_norm2"), h, eps)?,
            mlp: loader.fc_mlp(&format!("{lp}.mlp"), h, m)?,
        });
    }
    let final_norm = loader.layer_norm("text_encoder.text_model.final_layer_norm", h, eps)?;
    let text_projection = loader.linear("text_projection", h, detr_dim as i32, true)?;
    Ok(ClipTextEncoder {
        token_embedding,
        position_embedding,
        layers,
        final_norm,
        text_projection,
        act: cfg.hidden_act,
        max_position_embeddings: cfg.max_position_embeddings,
    })
}

fn tile_position_embeddings(
    s: &Stream,
    pos_embed: &Array,
    pretrain_grid: usize,
    grid_h: usize,
    grid_w: usize,
    hidden: i32,
) -> Result<Array> {
    let pg = pretrain_grid as i32;
    let gh = grid_h as i32;
    let gw = grid_w as i32;
    let grid = s.reshape(pos_embed, &[1, pg, pg, hidden]).map_err(runtime)?;
    if pretrain_grid == grid_h && pretrain_grid == grid_w {
        return Ok(grid);
    }
    let rep_h = grid_h / pretrain_grid + 1;
    let rep_w = grid_w / pretrain_grid + 1;
    let row_refs: Vec<&Array> = (0..rep_w).map(|_| &grid).collect();
    let wide = s.concatenate(&row_refs, 2).map_err(runtime)?;
    let col_refs: Vec<&Array> = (0..rep_h).map(|_| &wide).collect();
    let tiled = s.concatenate(&col_refs, 1).map_err(runtime)?;
    s.slice(&tiled, &[0, 0, 0, 0], &[1, gh, gw, hidden]).map_err(runtime)
}

fn build_vision_encoder(loader: &mut Loader<'_>, cfg: &VisionConfig) -> Result<VisionEncoder> {
    let bb = &cfg.backbone;
    let h = bb.hidden_size as i32;
    let m = bb.intermediate_size as i32;
    let p = bb.patch_size as i32;
    let heads = bb.num_attention_heads as i32;
    let head_dim = h / heads;
    let scale = (head_dim as f32).powf(-0.5);
    let grid_h = bb.image_size / bb.patch_size;
    let grid_w = grid_h;
    let pretrain_grid = bb.pretrain_image_size / bb.patch_size;

    let patch_proj = loader.conv2d(
        "vision_encoder.backbone.embeddings.patch_embeddings.projection",
        3,
        h,
        p,
        p,
        [p, p],
        [0, 0],
        false,
    )?;
    let pos_raw = loader.take(
        "vision_encoder.backbone.embeddings.position_embeddings",
        &[1, (pretrain_grid * pretrain_grid) as i32, h],
    )?;
    let tiled_pos_embed = tile_position_embeddings(loader.s, &pos_raw, pretrain_grid, grid_h, grid_w, h)?;
    let pre_norm = loader.layer_norm("vision_encoder.backbone.layer_norm", h, bb.layer_norm_eps)?;

    let mut layers = Vec::with_capacity(bb.num_hidden_layers);
    for i in 0..bb.num_hidden_layers {
        let lp = format!("vision_encoder.backbone.layers.{i}");
        let window_size = if bb.global_attn_indexes.contains(&i) {
            0
        } else {
            bb.window_size
        };
        layers.push(ViTLayer {
            norm1: loader.layer_norm(&format!("{lp}.layer_norm1"), h, bb.layer_norm_eps)?,
            q: loader.linear(&format!("{lp}.attention.q_proj"), h, h, true)?,
            k: loader.linear(&format!("{lp}.attention.k_proj"), h, h, true)?,
            v: loader.linear(&format!("{lp}.attention.v_proj"), h, h, true)?,
            o: loader.linear(&format!("{lp}.attention.o_proj"), h, h, true)?,
            norm2: loader.layer_norm(&format!("{lp}.layer_norm2"), h, bb.layer_norm_eps)?,
            mlp: loader.fc_mlp(&format!("{lp}.mlp"), h, m)?,
            window_size,
            num_heads: heads,
            head_dim,
            scale,
        });
    }

    let (w_cos_v, w_sin_v) = vit_axial_rope(
        bb.window_size,
        bb.window_size,
        bb.window_size,
        head_dim as usize,
        bb.rope_theta,
    );
    let win_n = (bb.window_size * bb.window_size) as i32;
    let window_rope = (
        Array::from_f32(&w_cos_v, &[1, 1, win_n, head_dim]),
        Array::from_f32(&w_sin_v, &[1, 1, win_n, head_dim]),
    );
    let (g_cos_v, g_sin_v) = vit_axial_rope(grid_h, grid_w, bb.window_size, head_dim as usize, bb.rope_theta);
    let glob_n = (grid_h * grid_w) as i32;
    let global_rope = (
        Array::from_f32(&g_cos_v, &[1, 1, glob_n, head_dim]),
        Array::from_f32(&g_sin_v, &[1, 1, glob_n, head_dim]),
    );

    let fpn_d = cfg.fpn_hidden_size as i32;
    let lvl0 = FpnLevel {
        up0: Some(loader.conv_transpose2d(
            "vision_encoder.neck.fpn_layers.0.scale_layers.0",
            h,
            h / 2,
            2,
            2,
            [2, 2],
            [0, 0],
            true,
        )?),
        up1: Some(loader.conv_transpose2d(
            "vision_encoder.neck.fpn_layers.0.scale_layers.2",
            h / 2,
            h / 4,
            2,
            2,
            [2, 2],
            [0, 0],
            true,
        )?),
        proj1: loader.conv2d(
            "vision_encoder.neck.fpn_layers.0.proj1",
            h / 4,
            fpn_d,
            1,
            1,
            [1, 1],
            [0, 0],
            true,
        )?,
        proj2: loader.conv2d(
            "vision_encoder.neck.fpn_layers.0.proj2",
            fpn_d,
            fpn_d,
            3,
            3,
            [1, 1],
            [1, 1],
            true,
        )?,
    };
    let lvl1 = FpnLevel {
        up0: Some(loader.conv_transpose2d(
            "vision_encoder.neck.fpn_layers.1.scale_layers.0",
            h,
            h / 2,
            2,
            2,
            [2, 2],
            [0, 0],
            true,
        )?),
        up1: None,
        proj1: loader.conv2d(
            "vision_encoder.neck.fpn_layers.1.proj1",
            h / 2,
            fpn_d,
            1,
            1,
            [1, 1],
            [0, 0],
            true,
        )?,
        proj2: loader.conv2d(
            "vision_encoder.neck.fpn_layers.1.proj2",
            fpn_d,
            fpn_d,
            3,
            3,
            [1, 1],
            [1, 1],
            true,
        )?,
    };
    let lvl2 = FpnLevel {
        up0: None,
        up1: None,
        proj1: loader.conv2d(
            "vision_encoder.neck.fpn_layers.2.proj1",
            h,
            fpn_d,
            1,
            1,
            [1, 1],
            [0, 0],
            true,
        )?,
        proj2: loader.conv2d(
            "vision_encoder.neck.fpn_layers.2.proj2",
            fpn_d,
            fpn_d,
            3,
            3,
            [1, 1],
            [1, 1],
            true,
        )?,
    };

    let pos_v = sine_position_encoding_2d(grid_h, grid_w, cfg.fpn_hidden_size / 2, true);
    let level2_pos_enc = loader
        .s
        .astype(&Array::from_f32(&pos_v, &[1, glob_n, fpn_d]), loader.mlx_dt)
        .map_err(runtime)?;

    Ok(VisionEncoder {
        patch_proj,
        tiled_pos_embed,
        pre_norm,
        layers,
        window_rope,
        global_rope,
        fpn_levels: [lvl0, lvl1, lvl2],
        level2_pos_enc,
        grid_h,
        grid_w,
    })
}

fn build_detr_encoder(loader: &mut Loader<'_>, cfg: &DetrEncoderConfig) -> Result<Vec<DetrEncoderLayer>> {
    let d = cfg.hidden_size as i32;
    let m = cfg.intermediate_size as i32;
    let heads = cfg.num_attention_heads as i32;
    let mut layers = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let lp = format!("detr_encoder.layers.{i}");
        layers.push(DetrEncoderLayer {
            norm1: loader.layer_norm(&format!("{lp}.layer_norm1"), d, 1e-5)?,
            self_attn: loader.attention(&format!("{lp}.self_attn"), d, heads, "o_proj")?,
            norm2: loader.layer_norm(&format!("{lp}.layer_norm2"), d, 1e-5)?,
            cross_attn: loader.attention(&format!("{lp}.cross_attn"), d, heads, "o_proj")?,
            norm3: loader.layer_norm(&format!("{lp}.layer_norm3"), d, 1e-5)?,
            mlp: loader.fc_mlp(&format!("{lp}.mlp"), d, m)?,
        });
    }
    Ok(layers)
}

fn build_detr_decoder(
    loader: &mut Loader<'_>,
    cfg: &DetrDecoderConfig,
    grid_h: usize,
    grid_w: usize,
) -> Result<DetrDecoder> {
    let d = cfg.hidden_size as i32;
    let m = cfg.intermediate_size as i32;
    let heads = cfg.num_attention_heads as i32;
    let q = cfg.num_queries as i32;
    let mut layers = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let lp = format!("detr_decoder.layers.{i}");
        layers.push(DetrDecoderLayer {
            self_attn: loader.attention(&format!("{lp}.self_attn"), d, heads, "o_proj")?,
            self_attn_norm: loader.layer_norm(&format!("{lp}.self_attn_layer_norm"), d, 1e-5)?,
            text_cross_attn: loader.attention(&format!("{lp}.text_cross_attn"), d, heads, "o_proj")?,
            text_cross_attn_norm: loader.layer_norm(&format!("{lp}.text_cross_attn_layer_norm"), d, 1e-5)?,
            vision_cross_attn: loader.attention(&format!("{lp}.vision_cross_attn"), d, heads, "o_proj")?,
            vision_cross_attn_norm: loader.layer_norm(&format!("{lp}.vision_cross_attn_layer_norm"), d, 1e-5)?,
            mlp: loader.fc_mlp(&format!("{lp}.mlp"), d, m)?,
            mlp_norm: loader.layer_norm(&format!("{lp}.mlp_layer_norm"), d, 1e-5)?,
        });
    }
    let output_norm = loader.layer_norm("detr_decoder.output_layer_norm", d, 1e-5)?;
    let box_head = loader.decoder_mlp("detr_decoder.box_head", d, d, 4, 3)?;
    let query_embed = loader
        .s
        .expand_dims(&loader.take("detr_decoder.query_embed.weight", &[q, d])?, 0)
        .map_err(runtime)?;
    let ref_raw = loader.take("detr_decoder.reference_points.weight", &[q, 4])?;
    let initial_ref_boxes = loader
        .s
        .sigmoid(&loader.s.expand_dims(&ref_raw, 0).map_err(runtime)?)
        .map_err(runtime)?;
    let presence_token = loader
        .s
        .expand_dims(&loader.take("detr_decoder.presence_token.weight", &[1, d])?, 0)
        .map_err(runtime)?;
    let presence_head = loader.decoder_mlp("detr_decoder.presence_head", d, d, 1, 3)?;
    let presence_norm = loader.layer_norm("detr_decoder.presence_layer_norm", d, 1e-5)?;
    let ref_point_head = loader.decoder_mlp("detr_decoder.ref_point_head", 2 * d, d, d, 2)?;
    let box_rpb_embed_x = loader.decoder_mlp("detr_decoder.box_rpb_embed_x", 2, d, heads, 2)?;
    let box_rpb_embed_y = loader.decoder_mlp("detr_decoder.box_rpb_embed_y", 2, d, heads, 2)?;

    let ch: Vec<f32> = (0..grid_h).map(|i| i as f32 / grid_h as f32).collect();
    let cw: Vec<f32> = (0..grid_w).map(|i| i as f32 / grid_w as f32).collect();
    let coords_h = loader
        .s
        .astype(&Array::from_f32(&ch, &[1, 1, grid_h as i32, 1]), loader.mlx_dt)
        .map_err(runtime)?;
    let coords_w = loader
        .s
        .astype(&Array::from_f32(&cw, &[1, 1, grid_w as i32, 1]), loader.mlx_dt)
        .map_err(runtime)?;

    Ok(DetrDecoder {
        layers,
        output_norm,
        box_head,
        query_embed,
        initial_ref_boxes,
        presence_token,
        presence_head,
        presence_norm,
        ref_point_head,
        box_rpb_embed_x,
        box_rpb_embed_y,
        coords_h,
        coords_w,
        num_heads: heads,
        hidden_size: cfg.hidden_size,
    })
}

fn build_scoring(loader: &mut Loader<'_>, cfg: &DetrDecoderConfig) -> Result<DotProductScoring> {
    let d = cfg.hidden_size as i32;
    let m = cfg.intermediate_size as i32;
    Ok(DotProductScoring {
        text_mlp: loader.decoder_mlp("dot_product_scoring.text_mlp", d, m, d, 2)?,
        text_mlp_out_norm: loader.layer_norm("dot_product_scoring.text_mlp_out_norm", d, 1e-5)?,
        text_proj: loader.linear("dot_product_scoring.text_proj", d, d, true)?,
        query_proj: loader.linear("dot_product_scoring.query_proj", d, d, true)?,
        scale: (d as f32).powf(-0.5),
    })
}

fn build_mask_decoder(loader: &mut Loader<'_>, cfg: &MaskDecoderConfig) -> Result<MaskDecoder> {
    let d = cfg.hidden_size as i32;
    let heads = cfg.num_attention_heads as i32;
    let prompt_cross_attn = loader.attention("mask_decoder.prompt_cross_attn", d, heads, "o_proj")?;
    let prompt_cross_attn_norm = loader.layer_norm("mask_decoder.prompt_cross_attn_norm", d, 1e-5)?;
    let conv0 = loader.conv2d(
        "mask_decoder.pixel_decoder.conv_layers.0",
        d,
        d,
        3,
        3,
        [1, 1],
        [1, 1],
        true,
    )?;
    let conv1 = loader.conv2d(
        "mask_decoder.pixel_decoder.conv_layers.1",
        d,
        d,
        3,
        3,
        [1, 1],
        [1, 1],
        true,
    )?;
    let norm0 = loader.group_norm("mask_decoder.pixel_decoder.norms.0", 8, d, 1e-5)?;
    let norm1 = loader.group_norm("mask_decoder.pixel_decoder.norms.1", 8, d, 1e-5)?;
    let mask_embedder = Mlp {
        layers: vec![
            loader.linear("mask_decoder.mask_embedder.layers.0", d, d, true)?,
            loader.linear("mask_decoder.mask_embedder.layers.1", d, d, true)?,
            loader.linear("mask_decoder.mask_embedder.layers.2", d, d, true)?,
        ],
    };
    let instance_projection = loader.conv2d("mask_decoder.instance_projection", d, d, 1, 1, [1, 1], [0, 0], true)?;
    let semantic_projection = loader.conv2d("mask_decoder.semantic_projection", d, 1, 1, 1, [1, 1], [0, 0], true)?;
    Ok(MaskDecoder {
        prompt_cross_attn,
        prompt_cross_attn_norm,
        pixel_convs: [conv0, conv1],
        pixel_norms: [norm0, norm1],
        mask_embedder,
        instance_projection,
        semantic_projection,
    })
}

impl Sam3Mlx {
    /// Loads a SAM 3 detector directory containing `config.json`, tokenizer files
    /// (`vocab.json` + `merges.txt` or `tokenizer.json`), optional `preprocessor_config.json`,
    /// and `model.safetensors` (or sharded `model.safetensors.index.json`).
    pub fn load(dir: &Path, device: Device, dt: Dtype) -> Result<Self> {
        let config = Config::from_dir(dir)?;
        let preprocess = PreprocessConfig::from_dir(dir, config.vision.backbone.image_size)?;
        let tokenizer = ClipTokenizer::from_dir(dir, &config.text)?;
        let s = Stream::new(device);
        let mut tensors = load_safetensors_dir(&s, dir)?;
        Self::from_tensors(config, preprocess, Some(tokenizer), &mut tensors, device, dt)
    }

    /// Builds a `Sam3Mlx` detector directly from an in-memory safetensors map (useful for
    /// tests and synthetic-weight parity checks).
    pub fn from_tensors(
        config: Config,
        preprocess: PreprocessConfig,
        tokenizer: Option<ClipTokenizer>,
        tensors: &mut BTreeMap<String, Array>,
        device: Device,
        dt: Dtype,
    ) -> Result<Self> {
        let img_sz = config.vision.backbone.image_size;
        if preprocess.width != img_sz || preprocess.height != img_sz {
            return Err(Error::Config(format!(
                "preprocessor size {}x{} does not match vision backbone image_size {}x{}",
                preprocess.width, preprocess.height, img_sz, img_sz
            )));
        }
        let (prefix, conv_layout) = detect_prefix_and_layout(tensors, &config)?;
        let s = Stream::new(device);
        let mlx_dt = dt.mlx();
        let mut loader = Loader {
            s: &s,
            mlx_dt,
            prefix,
            conv_layout,
            tensors,
        };
        let text_encoder = build_text_encoder(&mut loader, &config.text, config.detr_encoder.hidden_size)?;
        let vision_encoder = build_vision_encoder(&mut loader, &config.vision)?;
        let detr_encoder_layers = build_detr_encoder(&mut loader, &config.detr_encoder)?;
        let detr_decoder = build_detr_decoder(
            &mut loader,
            &config.detr_decoder,
            vision_encoder.grid_h,
            vision_encoder.grid_w,
        )?;
        let scoring = build_scoring(&mut loader, &config.detr_decoder)?;
        let mask_decoder = build_mask_decoder(&mut loader, &config.mask_decoder)?;
        let gelu = compile_exact_gelu(device).map_err(|e| Error::Runtime(e.to_string()))?;

        let model = Self {
            s,
            dtype: dt,
            config,
            preprocess,
            tokenizer,
            gelu,
            text_encoder,
            vision_encoder,
            detr_encoder_layers,
            detr_decoder,
            scoring,
            mask_decoder,
        };
        model.eval_weights()?;
        Ok(model)
    }

    fn eval_weights(&self) -> Result<()> {
        let mut evals: Vec<&Array> = Vec::new();
        evals.push(&self.text_encoder.token_embedding);
        evals.push(&self.text_encoder.position_embedding);
        for l in &self.text_encoder.layers {
            evals.extend(l.norm1.arrays());
            evals.extend(l.attn.arrays());
            evals.extend(l.norm2.arrays());
            evals.extend(l.mlp.arrays());
        }
        evals.extend(self.text_encoder.final_norm.arrays());
        evals.extend(self.text_encoder.text_projection.arrays());

        evals.extend(self.vision_encoder.patch_proj.arrays());
        evals.push(&self.vision_encoder.tiled_pos_embed);
        evals.extend(self.vision_encoder.pre_norm.arrays());
        for l in &self.vision_encoder.layers {
            evals.extend(l.norm1.arrays());
            evals.extend(l.q.arrays());
            evals.extend(l.k.arrays());
            evals.extend(l.v.arrays());
            evals.extend(l.o.arrays());
            evals.extend(l.norm2.arrays());
            evals.extend(l.mlp.arrays());
        }
        evals.push(&self.vision_encoder.window_rope.0);
        evals.push(&self.vision_encoder.window_rope.1);
        evals.push(&self.vision_encoder.global_rope.0);
        evals.push(&self.vision_encoder.global_rope.1);
        for lvl in &self.vision_encoder.fpn_levels {
            if let Some(u) = &lvl.up0 {
                evals.extend(u.arrays());
            }
            if let Some(u) = &lvl.up1 {
                evals.extend(u.arrays());
            }
            evals.extend(lvl.proj1.arrays());
            evals.extend(lvl.proj2.arrays());
        }
        evals.push(&self.vision_encoder.level2_pos_enc);

        for l in &self.detr_encoder_layers {
            evals.extend(l.norm1.arrays());
            evals.extend(l.self_attn.arrays());
            evals.extend(l.norm2.arrays());
            evals.extend(l.cross_attn.arrays());
            evals.extend(l.norm3.arrays());
            evals.extend(l.mlp.arrays());
        }

        for l in &self.detr_decoder.layers {
            evals.extend(l.self_attn.arrays());
            evals.extend(l.self_attn_norm.arrays());
            evals.extend(l.text_cross_attn.arrays());
            evals.extend(l.text_cross_attn_norm.arrays());
            evals.extend(l.vision_cross_attn.arrays());
            evals.extend(l.vision_cross_attn_norm.arrays());
            evals.extend(l.mlp.arrays());
            evals.extend(l.mlp_norm.arrays());
        }
        evals.extend(self.detr_decoder.output_norm.arrays());
        evals.extend(self.detr_decoder.box_head.arrays());
        evals.push(&self.detr_decoder.query_embed);
        evals.push(&self.detr_decoder.initial_ref_boxes);
        evals.push(&self.detr_decoder.presence_token);
        evals.extend(self.detr_decoder.presence_head.arrays());
        evals.extend(self.detr_decoder.presence_norm.arrays());
        evals.extend(self.detr_decoder.ref_point_head.arrays());
        evals.extend(self.detr_decoder.box_rpb_embed_x.arrays());
        evals.extend(self.detr_decoder.box_rpb_embed_y.arrays());
        evals.push(&self.detr_decoder.coords_h);
        evals.push(&self.detr_decoder.coords_w);

        evals.extend(self.scoring.text_mlp.arrays());
        evals.extend(self.scoring.text_mlp_out_norm.arrays());
        evals.extend(self.scoring.text_proj.arrays());
        evals.extend(self.scoring.query_proj.arrays());

        evals.extend(self.mask_decoder.prompt_cross_attn.arrays());
        evals.extend(self.mask_decoder.prompt_cross_attn_norm.arrays());
        for c in &self.mask_decoder.pixel_convs {
            evals.extend(c.arrays());
        }
        for n in &self.mask_decoder.pixel_norms {
            evals.extend(n.arrays());
        }
        evals.extend(self.mask_decoder.mask_embedder.arrays());
        evals.extend(self.mask_decoder.instance_projection.arrays());
        evals.extend(self.mask_decoder.semantic_projection.arrays());

        barz_mlx::eval(&evals).map_err(runtime)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn preprocess_config(&self) -> &PreprocessConfig {
        &self.preprocess
    }

    pub fn tokenizer(&self) -> Option<&ClipTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Encodes a text concept prompt (e.g. `"jacket"`, `"lamp"`) into reusable projected
    /// text features.
    pub fn encode_text(&self, prompt: &str) -> Result<Sam3TextFeatures> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Config("no ClipTokenizer loaded; use encode_text_tokens".into()))?;
        let encoded = tok.encode(prompt);
        self.encode_text_tokens(&encoded.input_ids, &encoded.attention_mask)
    }

    /// Encodes pre-tokenized CLIP `input_ids` and `attention_mask` (`true` = valid, `false` =
    /// right padding) into reusable projected text features.
    pub fn encode_text_tokens(&self, input_ids: &[i32], attention_mask: &[bool]) -> Result<Sam3TextFeatures> {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.text_encoder.max_position_embeddings {
            return Err(Error::Input(format!(
                "text sequence length {seq_len} out of range 1..={}",
                self.text_encoder.max_position_embeddings
            )));
        }
        if attention_mask.len() != seq_len {
            return Err(Error::Input("attention_mask length must match input_ids".into()));
        }
        if input_ids
            .iter()
            .any(|&id| id < 0 || id as usize >= self.config.text.vocab_size)
        {
            return Err(Error::Input("token ID outside the text vocabulary".into()));
        }
        let num_valid = attention_mask.iter().filter(|&&v| v).count();
        if num_valid == 0 {
            return Err(Error::Input("attention_mask must have at least one valid token".into()));
        }
        if !attention_mask[0] {
            return Err(Error::Input(
                "attention_mask[0] must be true for causal CLIP self-attention".into(),
            ));
        }

        let s = &self.s;
        let dt = self.dtype.mlx();
        let l = seq_len as i32;
        let h_t = self.config.text.hidden_size as i32;

        let ids = Array::from_i32(input_ids, &[1, l]);
        let tok_emb = s.take(&self.text_encoder.token_embedding, &ids, 0).map_err(runtime)?;
        let pos_emb = s
            .slice(&self.text_encoder.position_embedding, &[0, 0], &[l, h_t])
            .map_err(runtime)?;
        let mut h = s.add(&tok_emb, &pos_emb).map_err(runtime)?;

        // Causal + key-padding additive mask [1, 1, L, L].
        let mut causal_vals = vec![0.0f32; seq_len * seq_len];
        for q in 0..seq_len {
            for k in 0..seq_len {
                if k > q || !attention_mask[k] {
                    causal_vals[q * seq_len + k] = f32::NEG_INFINITY;
                }
            }
        }
        let causal_mask = s
            .astype(&Array::from_f32(&causal_vals, &[1, 1, l, l]), dt)
            .map_err(runtime)?;

        for layer in &self.text_encoder.layers {
            let residual = h.clone();
            let normed = layer.norm1.run(s, &h).map_err(runtime)?;
            let attn = layer
                .attn
                .run(s, &normed, &normed, &normed, Mask::Array(&causal_mask))
                .map_err(runtime)?;
            h = s.add(&residual, &attn).map_err(runtime)?;

            let residual = h.clone();
            let normed = layer.norm2.run(s, &h).map_err(runtime)?;
            let mlp_out = match self.text_encoder.act {
                TextAct::Gelu => layer.mlp.run_gelu(s, &self.gelu, &normed).map_err(runtime)?,
                TextAct::QuickGelu => layer.mlp.run_quick_gelu(s, &normed).map_err(runtime)?,
            };
            h = s.add(&residual, &mlp_out).map_err(runtime)?;
        }

        h = self.text_encoder.final_norm.run(s, &h).map_err(runtime)?;
        let features = self.text_encoder.text_projection.run(s, &h).map_err(runtime)?;

        // Cross-attention key mask [1, 1, 1, L] and valid pooling weights [1, L, 1].
        let cross_vals: Vec<f32> = attention_mask
            .iter()
            .map(|&v| if v { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        let cross_attn_mask = s
            .astype(&Array::from_f32(&cross_vals, &[1, 1, 1, l]), dt)
            .map_err(runtime)?;
        let valid_vals: Vec<f32> = attention_mask.iter().map(|&v| if v { 1.0 } else { 0.0 }).collect();
        let valid_weights = s
            .astype(&Array::from_f32(&valid_vals, &[1, l, 1]), dt)
            .map_err(runtime)?;
        let valid_count = s
            .astype(&Array::scalar((num_valid.max(1)) as f32), dt)
            .map_err(runtime)?;

        barz_mlx::eval(&[&features, &cross_attn_mask, &valid_weights, &valid_count]).map_err(runtime)?;

        Ok(Sam3TextFeatures {
            features,
            cross_attn_mask,
            valid_weights,
            valid_count,
            seq_len,
            num_valid_tokens: num_valid,
        })
    }

    /// Preprocesses and encodes an RGB8 frame through the ViT backbone and 3-level FPN neck.
    pub fn encode_image(&self, rgb: Rgb8<'_>) -> Result<Sam3ImageFeatures> {
        let nhwc = preprocess(rgb, &self.preprocess)?;
        self.encode_preprocessed_image(&nhwc, rgb.width, rgb.height)
    }

    /// Encodes a pre-normalized NHWC float32 image `[H_in * W_in * 3]` (matching
    /// [`preprocess`]) through the ViT backbone and 3-level FPN neck.
    pub fn encode_preprocessed_image(
        &self,
        nhwc: &[f32],
        orig_width: usize,
        orig_height: usize,
    ) -> Result<Sam3ImageFeatures> {
        let img_sz = self.config.vision.backbone.image_size;
        let expected = img_sz * img_sz * 3;
        if nhwc.len() != expected {
            return Err(Error::Input(format!(
                "expected {expected} preprocessed floats for {img_sz}x{img_sz}x3, got {}",
                nhwc.len()
            )));
        }
        if orig_width == 0 || orig_height == 0 {
            return Err(Error::Input("original image dimensions must be positive".into()));
        }

        let s = &self.s;
        let dt = self.dtype.mlx();
        let ve = &self.vision_encoder;
        let d_bb = self.config.vision.backbone.hidden_size as i32;
        let gh = ve.grid_h as i32;
        let gw = ve.grid_w as i32;

        let pixels = s
            .astype(&Array::from_f32(nhwc, &[1, img_sz as i32, img_sz as i32, 3]), dt)
            .map_err(runtime)?;
        let patches = ve.patch_proj.run(s, &pixels).map_err(runtime)?;
        let mut h = s.add(&patches, &ve.tiled_pos_embed).map_err(runtime)?;
        h = ve.pre_norm.run(s, &h).map_err(runtime)?;

        for layer in &ve.layers {
            let residual = h.clone();
            let normed = layer.norm1.run(s, &h).map_err(runtime)?;
            let attn_out = if layer.window_size > 0 {
                let win = layer.window_size as i32;
                let (windows, ph, pw) = window_partition(s, &normed, win).map_err(runtime)?;
                let out_w = vit_rope_attention(s, layer, &windows, &ve.window_rope).map_err(runtime)?;
                window_unpartition(s, &out_w, win, ph, pw, gh, gw).map_err(runtime)?
            } else {
                vit_rope_attention(s, layer, &normed, &ve.global_rope).map_err(runtime)?
            };
            h = s.add(&residual, &attn_out).map_err(runtime)?;

            let residual = h.clone();
            let normed = layer.norm2.run(s, &h).map_err(runtime)?;
            let mlp_out = layer.mlp.run_gelu(s, &self.gelu, &normed).map_err(runtime)?;
            h = s.add(&residual, &mlp_out).map_err(runtime)?;
        }

        debug_assert_eq!(h.shape(), vec![1, gh, gw, d_bb]);

        let fpn0 = run_fpn_level(s, &self.gelu, &ve.fpn_levels[0], &h).map_err(runtime)?;
        let fpn1 = run_fpn_level(s, &self.gelu, &ve.fpn_levels[1], &h).map_err(runtime)?;
        let fpn2 = run_fpn_level(s, &self.gelu, &ve.fpn_levels[2], &h).map_err(runtime)?;
        barz_mlx::eval(&[&fpn0, &fpn1, &fpn2]).map_err(runtime)?;

        Ok(Sam3ImageFeatures {
            fpn: [fpn0, fpn1, fpn2],
            image_width: orig_width,
            image_height: orig_height,
            grid_h: ve.grid_h,
            grid_w: ve.grid_w,
        })
    }

    /// Runs the DETR encoder, DETR decoder, dot-product scoring, and mask decoder on cached
    /// image and text features, returning raw logits, boxes, and masks.
    pub fn segment_raw(&self, image: &Sam3ImageFeatures, text: &Sam3TextFeatures) -> Result<RawSegmentation> {
        let s = &self.s;
        let dt = self.dtype.mlx();
        let d = self.config.detr_encoder.hidden_size as i32;
        let gh = image.grid_h as i32;
        let gw = image.grid_w as i32;
        let hw = gh * gw;
        let q_num = self.config.detr_decoder.num_queries as i32;

        // 1. DETR encoder on coarsest FPN level (fpn[2], 1.0x).
        let mut enc = s.reshape(&image.fpn[2], &[1, hw, d]).map_err(runtime)?;
        let pos_enc = &self.vision_encoder.level2_pos_enc;
        for layer in &self.detr_encoder_layers {
            let residual = enc.clone();
            let normed = layer.norm1.run(s, &enc).map_err(runtime)?;
            let with_pos = s.add(&normed, pos_enc).map_err(runtime)?;
            let sa = layer
                .self_attn
                .run(s, &with_pos, &with_pos, &normed, Mask::All)
                .map_err(runtime)?;
            enc = s.add(&residual, &sa).map_err(runtime)?;

            let residual = enc.clone();
            let normed = layer.norm2.run(s, &enc).map_err(runtime)?;
            let ca = layer
                .cross_attn
                .run(
                    s,
                    &normed,
                    &text.features,
                    &text.features,
                    Mask::Array(&text.cross_attn_mask),
                )
                .map_err(runtime)?;
            enc = s.add(&residual, &ca).map_err(runtime)?;

            let residual = enc.clone();
            let normed = layer.norm3.run(s, &enc).map_err(runtime)?;
            let mlp_out = layer.mlp.run_relu(s, &normed).map_err(runtime)?;
            enc = s.add(&residual, &mlp_out).map_err(runtime)?;
        }

        // 2. DETR decoder with iterative box refinement, BoxRPB, and presence token.
        let dec = &self.detr_decoder;
        let mut hidden = s
            .concatenate(&[&dec.presence_token, &dec.query_embed], 1)
            .map_err(runtime)?;
        let mut ref_boxes = dec.initial_ref_boxes.clone();
        let zero_qpos = s.zeros(&[1, 1, d], dt).map_err(runtime)?;
        let zero_rpb = s.zeros(&[1, dec.num_heads, 1, hw], dt).map_err(runtime)?;
        let vision_key_with_pos = s.add(&enc, pos_enc).map_err(runtime)?;

        let mut last_normed_queries: Option<Array> = None;
        for layer in &dec.layers {
            // Compute sine box encoding and exact inverse_sigmoid on CPU ([1, Q, 4] = 800 f32s).
            let ref_cpu = s.to_f32(&ref_boxes).map_err(runtime)?;
            let box_sine_cpu = encode_boxes_sine(&ref_cpu, dec.hidden_size / 2);
            let box_sine = s
                .astype(&Array::from_f32(&box_sine_cpu, &[1, q_num, 2 * d]), dt)
                .map_err(runtime)?;
            let query_pos_q = dec.ref_point_head.run_relu(s, &box_sine).map_err(runtime)?;
            let query_pos = s.concatenate(&[&zero_qpos, &query_pos_q], 1).map_err(runtime)?;

            // Box relative position bias [1, heads, Q+1, H*W].
            let rpb_q = compute_rpb_matrix(s, dec, &ref_boxes, gh, gw).map_err(runtime)?;
            let rpb = s.concatenate(&[&zero_rpb, &rpb_q], 2).map_err(runtime)?;

            // Self-attention (post-LN).
            let residual = hidden.clone();
            let q_pos = s.add(&hidden, &query_pos).map_err(runtime)?;
            let sa = layer
                .self_attn
                .run(s, &q_pos, &q_pos, &hidden, Mask::All)
                .map_err(runtime)?;
            hidden = layer
                .self_attn_norm
                .run(s, &s.add(&residual, &sa).map_err(runtime)?)
                .map_err(runtime)?;

            // Text cross-attention (post-LN).
            let residual = hidden.clone();
            let q_pos = s.add(&hidden, &query_pos).map_err(runtime)?;
            let tca = layer
                .text_cross_attn
                .run(
                    s,
                    &q_pos,
                    &text.features,
                    &text.features,
                    Mask::Array(&text.cross_attn_mask),
                )
                .map_err(runtime)?;
            hidden = layer
                .text_cross_attn_norm
                .run(s, &s.add(&residual, &tca).map_err(runtime)?)
                .map_err(runtime)?;

            // Vision cross-attention with BoxRPB (post-LN).
            let residual = hidden.clone();
            let q_pos = s.add(&hidden, &query_pos).map_err(runtime)?;
            let vca = layer
                .vision_cross_attn
                .run(s, &q_pos, &vision_key_with_pos, &enc, Mask::Array(&rpb))
                .map_err(runtime)?;
            hidden = layer
                .vision_cross_attn_norm
                .run(s, &s.add(&residual, &vca).map_err(runtime)?)
                .map_err(runtime)?;

            // MLP (post-LN).
            let residual = hidden.clone();
            let mlp_out = layer.mlp.run_relu(s, &hidden).map_err(runtime)?;
            hidden = layer
                .mlp_norm
                .run(s, &s.add(&residual, &mlp_out).map_err(runtime)?)
                .map_err(runtime)?;

            // Iterative box refinement (excluding presence token at index 0).
            let query_hidden = s.slice(&hidden, &[0, 1, 0], &[1, q_num + 1, d]).map_err(runtime)?;
            let normed_q = dec.output_norm.run(s, &query_hidden).map_err(runtime)?;
            let delta = dec.box_head.run_relu(s, &normed_q).map_err(runtime)?;
            let inv_sig_cpu: Vec<f32> = ref_cpu
                .iter()
                .map(|&v| {
                    let x = v.clamp(0.0, 1.0);
                    let x1 = x.max(1e-3);
                    let x2 = (1.0 - x).max(1e-3);
                    (x1 / x2).ln()
                })
                .collect();
            let inv_sig = s
                .astype(&Array::from_f32(&inv_sig_cpu, &[1, q_num, 4]), dt)
                .map_err(runtime)?;
            ref_boxes = s.sigmoid(&s.add(&delta, &inv_sig).map_err(runtime)?).map_err(runtime)?;
            last_normed_queries = Some(normed_q);
        }

        let last_queries =
            last_normed_queries.ok_or_else(|| Error::Config("detr_decoder must have at least one layer".into()))?;

        // Presence logit from last layer's presence token (clamped to [-10, 10]).
        let pres_hidden = s.slice(&hidden, &[0, 0, 0], &[1, 1, d]).map_err(runtime)?;
        let pres_normed = dec.presence_norm.run(s, &pres_hidden).map_err(runtime)?;
        let pres_raw = dec.presence_head.run_relu(s, &pres_normed).map_err(runtime)?;
        let pres_clamped = clamp_scalar(s, &pres_raw, -10.0, 10.0).map_err(runtime)?;

        // 3. Dot-product scoring on last decoder layer.
        let tf_mlp = self.scoring.text_mlp.run_relu(s, &text.features).map_err(runtime)?;
        let tf = self
            .scoring
            .text_mlp_out_norm
            .run(s, &s.add(&tf_mlp, &text.features).map_err(runtime)?)
            .map_err(runtime)?;
        let masked_tf = s.multiply(&tf, &text.valid_weights).map_err(runtime)?;
        let pooled_tf = s
            .divide(&s.sum_axis(&masked_tf, 1, false).map_err(runtime)?, &text.valid_count)
            .map_err(runtime)?;
        let proj_text = s
            .expand_dims(&self.scoring.text_proj.run(s, &pooled_tf).map_err(runtime)?, 2)
            .map_err(runtime)?;
        let proj_q = self.scoring.query_proj.run(s, &last_queries).map_err(runtime)?;
        let scale = s.astype(&Array::scalar(self.scoring.scale), dt).map_err(runtime)?;
        let scores = s
            .multiply(&s.matmul(&proj_q, &proj_text).map_err(runtime)?, &scale)
            .map_err(runtime)?;
        let pred_logits_arr =
            clamp_scalar(s, &s.reshape(&scores, &[q_num]).map_err(runtime)?, -12.0, 12.0).map_err(runtime)?;

        // 4. Mask decoder.
        let md = &self.mask_decoder;
        let md_norm = md.prompt_cross_attn_norm.run(s, &enc).map_err(runtime)?;
        let md_ca = md
            .prompt_cross_attn
            .run(
                s,
                &md_norm,
                &text.features,
                &text.features,
                Mask::Array(&text.cross_attn_mask),
            )
            .map_err(runtime)?;
        let enc_for_masks = s.add(&enc, &md_ca).map_err(runtime)?;

        // Pixel decoder FPN: start at level 2 (H2, W2), upsample 2x + skip level 1, then level 0.
        let zero = s.astype(&Array::scalar(0.0), dt).map_err(runtime)?;
        let mut prev = s.reshape(&enc_for_masks, &[1, gh, gw, d]).map_err(runtime)?;
        for (stage_idx, skip) in [(&image.fpn[1]), (&image.fpn[0])].into_iter().enumerate() {
            let up = nearest_upsample_2x(s, &prev).map_err(runtime)?;
            let fused = s.add(&up, skip).map_err(runtime)?;
            let conv = md.pixel_convs[stage_idx].run(s, &fused).map_err(runtime)?;
            let normed = md.pixel_norms[stage_idx].run(s, &conv).map_err(runtime)?;
            prev = s.maximum(&normed, &zero).map_err(runtime)?;
        }

        let inst_embeds = md.instance_projection.run(s, &prev).map_err(runtime)?;
        let mask_shape = inst_embeds.shape();
        let (mask_h, mask_w) = (mask_shape[1] as usize, mask_shape[2] as usize);
        let mask_embeds = md.mask_embedder.run_relu(s, &last_queries).map_err(runtime)?;
        let inst_flat = s
            .transpose(
                &s.reshape(&inst_embeds, &[1, (mask_h * mask_w) as i32, d])
                    .map_err(runtime)?,
                &[0, 2, 1],
            )
            .map_err(runtime)?;
        let pred_masks_arr = s.matmul(&mask_embeds, &inst_flat).map_err(runtime)?;
        let semantic_arr = md.semantic_projection.run(s, &prev).map_err(runtime)?;

        // Convert final ref_boxes (cx, cy, w, h) -> (x0, y0, x1, y1).
        let final_boxes_cxcywh = s.to_f32(&ref_boxes).map_err(runtime)?;
        let mut pred_boxes_xyxy = Vec::with_capacity(final_boxes_cxcywh.len());
        for c in final_boxes_cxcywh.as_chunks::<4>().0 {
            let (cx, cy, w, h) = (c[0], c[1], c[2], c[3]);
            pred_boxes_xyxy.push(cx - 0.5 * w);
            pred_boxes_xyxy.push(cy - 0.5 * h);
            pred_boxes_xyxy.push(cx + 0.5 * w);
            pred_boxes_xyxy.push(cy + 0.5 * h);
        }

        let pred_logits = s.to_f32(&pred_logits_arr).map_err(runtime)?;
        let presence_logit = s.to_f32(&pres_clamped).map_err(runtime)?[0];
        let pred_masks = s.to_f32(&pred_masks_arr).map_err(runtime)?;
        let semantic_seg = s.to_f32(&semantic_arr).map_err(runtime)?;

        Ok(RawSegmentation {
            pred_logits,
            presence_logit,
            pred_boxes_xyxy,
            pred_masks,
            semantic_seg,
            mask_width: mask_w,
            mask_height: mask_h,
            image_width: image.image_width,
            image_height: image.image_height,
        })
    }

    /// Runs detection and presence-gated postprocessing on cached image and text features.
    pub fn segment_features(
        &self,
        image: &Sam3ImageFeatures,
        text: &Sam3TextFeatures,
        options: PostprocessOptions,
    ) -> Result<SegmentationResult> {
        let raw = self.segment_raw(image, text)?;
        postprocess_instances(
            &raw.pred_logits,
            raw.presence_logit,
            &raw.pred_boxes_xyxy,
            &raw.pred_masks,
            raw.mask_width,
            raw.mask_height,
            raw.image_width,
            raw.image_height,
            options,
        )
    }

    /// End-to-end convenience call: encodes `rgb` and `prompt`, segments, and postprocesses.
    pub fn segment(&self, rgb: Rgb8<'_>, prompt: &str, options: PostprocessOptions) -> Result<SegmentationResult> {
        let img = self.encode_image(rgb)?;
        let txt = self.encode_text(prompt)?;
        self.segment_features(&img, &txt, options)
    }
}

// --- Pure MLX Tensor Helpers ---

fn clamp_scalar(s: &Stream, x: &Array, min_v: f32, max_v: f32) -> barz_mlx::Result<Array> {
    let dt = x.dtype();
    let lo = s.astype(&Array::scalar(min_v), dt)?;
    let hi = s.astype(&Array::scalar(max_v), dt)?;
    s.minimum(&s.maximum(x, &lo)?, &hi)
}

fn rotate_pairwise(s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
    let sh = x.shape();
    let (b, heads, seq, d) = (sh[0], sh[1], sh[2], sh[3]);
    let pairs = d / 2;
    let paired = s.reshape(x, &[b, heads, seq, pairs, 2])?;
    let x0 = s.slice(&paired, &[0, 0, 0, 0, 0], &[b, heads, seq, pairs, 1])?;
    let x1 = s.slice(&paired, &[0, 0, 0, 0, 1], &[b, heads, seq, pairs, 2])?;
    let neg_x1 = s.negative(&x1)?;
    let rot = s.concatenate(&[&neg_x1, &x0], 4)?;
    s.reshape(&rot, &[b, heads, seq, d])
}

fn apply_rope_2d_f32(s: &Stream, x: &Array, cos: &Array, sin: &Array) -> barz_mlx::Result<Array> {
    let dt = x.dtype();
    let xf = s.astype(x, dtype::MLX_FLOAT32)?;
    let rot = s.add(&s.multiply(&xf, cos)?, &s.multiply(&rotate_pairwise(s, &xf)?, sin)?)?;
    s.astype(&rot, dt)
}

fn vit_rope_attention(s: &Stream, layer: &ViTLayer, hidden: &Array, rope: &(Array, Array)) -> barz_mlx::Result<Array> {
    let sh = hidden.shape();
    let (b, h, w, d) = (sh[0], sh[1], sh[2], sh[3]);
    let seq = h * w;
    let flat = s.reshape(hidden, &[b, seq, d])?;
    let q = s.transpose(
        &s.reshape(&layer.q.run(s, &flat)?, &[b, seq, layer.num_heads, layer.head_dim])?,
        &[0, 2, 1, 3],
    )?;
    let k = s.transpose(
        &s.reshape(&layer.k.run(s, &flat)?, &[b, seq, layer.num_heads, layer.head_dim])?,
        &[0, 2, 1, 3],
    )?;
    let v = s.transpose(
        &s.reshape(&layer.v.run(s, &flat)?, &[b, seq, layer.num_heads, layer.head_dim])?,
        &[0, 2, 1, 3],
    )?;
    let q = apply_rope_2d_f32(s, &q, &rope.0, &rope.1)?;
    let k = apply_rope_2d_f32(s, &k, &rope.0, &rope.1)?;
    let attn = s.attention(&q, &k, &v, layer.scale, Mask::All)?;
    let attn = s.reshape(&s.transpose(&attn, &[0, 2, 1, 3])?, &[b, h, w, d])?;
    layer.o.run(s, &attn)
}

fn window_partition(s: &Stream, x: &Array, win: i32) -> barz_mlx::Result<(Array, i32, i32)> {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let pad_h = (win - h % win) % win;
    let pad_w = (win - w % win) % win;
    let ph = h + pad_h;
    let pw = w + pad_w;
    let padded = if pad_h > 0 || pad_w > 0 {
        let z = s.zeros(&[b, ph, pw, c], x.dtype())?;
        s.slice_update(z, x, &[0, 0, 0, 0], &[b, h, w, c])?
    } else {
        x.clone()
    };
    let nh = ph / win;
    let nw = pw / win;
    let r = s.reshape(&padded, &[b, nh, win, nw, win, c])?;
    let t = s.transpose(&r, &[0, 1, 3, 2, 4, 5])?;
    let windows = s.reshape(&t, &[b * nh * nw, win, win, c])?;
    Ok((windows, ph, pw))
}

fn window_unpartition(
    s: &Stream,
    windows: &Array,
    win: i32,
    ph: i32,
    pw: i32,
    h: i32,
    w: i32,
) -> barz_mlx::Result<Array> {
    let sh = windows.shape();
    let c = sh[3];
    let nh = ph / win;
    let nw = pw / win;
    let b = sh[0] / (nh * nw);
    let r = s.reshape(windows, &[b, nh, nw, win, win, c])?;
    let t = s.transpose(&r, &[0, 1, 3, 2, 4, 5])?;
    let full = s.reshape(&t, &[b, ph, pw, c])?;
    if ph == h && pw == w {
        Ok(full)
    } else {
        s.slice(&full, &[0, 0, 0, 0], &[b, h, w, c])
    }
}

fn run_fpn_level(s: &Stream, gelu: &Function, lvl: &FpnLevel, x: &Array) -> barz_mlx::Result<Array> {
    let mut h = x.clone();
    if let Some(up0) = &lvl.up0 {
        h = up0.run(s, &h)?;
    }
    if let Some(up1) = &lvl.up1 {
        h = gelu.call(&[&h])?.remove(0);
        h = up1.run(s, &h)?;
    }
    h = lvl.proj1.run(s, &h)?;
    lvl.proj2.run(s, &h)
}

fn nearest_upsample_2x(s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let exp = s.reshape(x, &[b, h, 1, w, 1, c])?;
    let bcast = s.broadcast_to(&exp, &[b, h, 2, w, 2, c])?;
    s.reshape(&bcast, &[b, h * 2, w * 2, c])
}

fn compute_rpb_matrix(
    s: &Stream,
    dec: &DetrDecoder,
    ref_boxes: &Array,
    grid_h: i32,
    grid_w: i32,
) -> barz_mlx::Result<Array> {
    let dt = ref_boxes.dtype();
    let sh = ref_boxes.shape();
    let (b, q) = (sh[0], sh[1]);
    let half = s.astype(&Array::scalar(0.5), dt)?;
    let cx = s.slice(ref_boxes, &[0, 0, 0], &[b, q, 1])?;
    let cy = s.slice(ref_boxes, &[0, 0, 1], &[b, q, 2])?;
    let bw = s.slice(ref_boxes, &[0, 0, 2], &[b, q, 3])?;
    let bh = s.slice(ref_boxes, &[0, 0, 3], &[b, q, 4])?;
    let hw = s.multiply(&half, &bw)?;
    let hh = s.multiply(&half, &bh)?;
    let x0 = s.subtract(&cx, &hw)?;
    let x1 = s.add(&cx, &hw)?;
    let y0 = s.subtract(&cy, &hh)?;
    let y1 = s.add(&cy, &hh)?;

    let bx = s.reshape(&s.concatenate(&[&x0, &x1], 2)?, &[b, q, 1, 2])?;
    let by = s.reshape(&s.concatenate(&[&y0, &y1], 2)?, &[b, q, 1, 2])?;

    let deltas_x = s.subtract(&dec.coords_w, &bx)?;
    let deltas_y = s.subtract(&dec.coords_h, &by)?;

    let eight = s.astype(&Array::scalar(8.0), dt)?;
    let inv_ln8 = s.astype(&Array::scalar(1.0 / 8.0f32.ln()), dt)?;

    let dx8 = s.multiply(&deltas_x, &eight)?;
    let dx_log = s.multiply(&s.multiply(&s.sign(&dx8)?, &s.log1p(&s.abs(&dx8)?)?)?, &inv_ln8)?;
    let dy8 = s.multiply(&deltas_y, &eight)?;
    let dy_log = s.multiply(&s.multiply(&s.sign(&dy8)?, &s.log1p(&s.abs(&dy8)?)?)?, &inv_ln8)?;

    let ex = dec.box_rpb_embed_x.run_relu(s, &dx_log)?; // [1, Q, W, heads]
    let ey = dec.box_rpb_embed_y.run_relu(s, &dy_log)?; // [1, Q, H, heads]

    let rpb = s.add(&s.expand_dims(&ey, 3)?, &s.expand_dims(&ex, 2)?)?; // [1, Q, H, W, heads]
    let rpb = s.reshape(&rpb, &[b, q, grid_h * grid_w, dec.num_heads])?;
    s.transpose(&rpb, &[0, 3, 1, 2])
}
