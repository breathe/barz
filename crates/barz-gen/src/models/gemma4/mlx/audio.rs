//! Gemma 4 audio encoders on MLX, dispatching by `audio_config.model_type`:
//! - `"gemma4_unified_audio"` (12B): raw 640-sample (40 ms) 16 kHz mono frames through
//!   `RMSNorm(eps=1e-6, with_scale=False) -> Linear(640 -> 3840, bias=False)`
//!   (`model.embed_audio.embedding_projection.weight`). Always runs in IEEE float32 on the
//!   CPU so MLX's default GPU TF32 matmul rounding cannot perturb the 4.9 MB projection.
//! - `"gemma4_audio"` (E2B): log-mel spectrogram (`models::gemma4::audio::mel_spectrogram`)
//!   through two stride-2 2-D subsampling convolutions, 12 chunked-causal USM Conformer
//!   layers (`chunk=12, left=13, right=0`, sinusoidal relative positions, clipped linears,
//!   causal depthwise 1-D conv `k=5`), `output_proj`, and `embed_audio`.
//!   Attention scores/softmax/per-dim scale, norms, and `embed_audio` run in float32
//!   (matching `transformers`' `modeling_gemma4.py`); Conformer convs and linears run in the
//!   requested [`Weights`] precision (`BF16` for `Stored`, `float32` for `Float32`).

use super::{Array, Device, Stream, Weights, config, invalid, runtime};
use crate::causal_lm::Result;
use crate::models::gemma4::audio::{
    self, AudioEncoder, Frames, MAX_TOKENS, MEL_BINS, MelSpectrogram, SAMPLES_PER_TOKEN,
};
use crate::models::gemma4::{AUDIO, BEGIN_AUDIO, END_AUDIO};
use barz_mlx::dtype;
use std::collections::BTreeMap;
use std::f64::consts::E;
use std::path::Path;
use std::sync::Arc;

const PROJECTION: &str = "model.embed_audio.embedding_projection.weight";
const TOWER: &str = "model.audio_tower";
const UNIFIED_TYPE: &str = "gemma4_unified_audio";
const CONFORMER_TYPE: &str = "gemma4_audio";

/// A bias-free linear layer whose input and output are clamped to trained scalar bounds
/// (`Gemma4ClippableLinear`).
#[derive(Debug)]
struct ClippedLinear {
    weight_t: Array,
    /// `[input_min, input_max, output_min, output_max]`.
    bounds: [Array; 4],
}

impl ClippedLinear {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let [in_min, in_max, out_min, out_max] = &self.bounds;
        let x = s.minimum(&s.maximum(x, in_min)?, in_max)?;
        let y = s.matmul(&x, &self.weight_t)?;
        s.minimum(&s.maximum(&y, out_min)?, out_max)
    }

    fn arrays(&self) -> impl Iterator<Item = &Array> {
        std::iter::once(&self.weight_t).chain(&self.bounds)
    }
}

#[derive(Debug)]
struct FeedForward {
    pre_norm: Array,
    layer1: ClippedLinear,
    layer2: ClippedLinear,
    post_norm: Array,
}

impl FeedForward {
    fn arrays(&self) -> Vec<&Array> {
        let mut v = vec![&self.pre_norm, &self.post_norm];
        v.extend(self.layer1.arrays());
        v.extend(self.layer2.arrays());
        v
    }
}

#[derive(Debug)]
struct ConformerAttention {
    q_proj: ClippedLinear,
    k_proj: ClippedLinear,
    v_proj: ClippedLinear,
    post: ClippedLinear,
    /// Precomputed `relative_k_proj(rel_pos_enc)` in float32, shaped `[heads, head_dim, pos_len]`.
    rel_k_t_f32: Array,
    /// Precomputed `(head_dim^-0.5 / ln(2)) * softplus(per_dim_scale)` in float32, `[1, 1, 1, head_dim]`.
    q_dim_scale_f32: Array,
}

impl ConformerAttention {
    fn arrays(&self) -> Vec<&Array> {
        let mut v = vec![&self.rel_k_t_f32, &self.q_dim_scale_f32];
        v.extend(self.q_proj.arrays());
        v.extend(self.k_proj.arrays());
        v.extend(self.v_proj.arrays());
        v.extend(self.post.arrays());
        v
    }
}

#[derive(Debug)]
struct LightConv1d {
    pre_norm: Array,
    linear_start: ClippedLinear,
    /// MLX channels-last depthwise conv1d weight `[hidden, kernel_size, 1]`.
    dw_weight: Array,
    conv_norm: Array,
    linear_end: ClippedLinear,
}

impl LightConv1d {
    fn arrays(&self) -> Vec<&Array> {
        let mut v = vec![&self.pre_norm, &self.dw_weight, &self.conv_norm];
        v.extend(self.linear_start.arrays());
        v.extend(self.linear_end.arrays());
        v
    }
}

#[derive(Debug)]
struct ConformerLayer {
    ff1: FeedForward,
    norm_pre_attn: Array,
    self_attn: ConformerAttention,
    norm_post_attn: Array,
    lconv1d: LightConv1d,
    ff2: FeedForward,
    norm_out: Array,
}

impl ConformerLayer {
    fn arrays(&self) -> Vec<&Array> {
        let mut v = vec![&self.norm_pre_attn, &self.norm_post_attn, &self.norm_out];
        v.extend(self.ff1.arrays());
        v.extend(self.self_attn.arrays());
        v.extend(self.lconv1d.arrays());
        v.extend(self.ff2.arrays());
        v
    }
}

#[derive(Debug)]
struct UnifiedAudio {
    s: Stream,
    /// Transposed projection weight `[640, hidden]` in float32.
    projection_t: Array,
    hidden: usize,
    eps: f32,
}

#[derive(Debug)]
struct ConformerAudio {
    s: Stream,
    dtype: barz_mlx::Dtype,
    // Subsampling conv projection (SSCP)
    conv0_w: Array,
    norm0_w: Array,
    norm0_b: Array,
    conv1_w: Array,
    norm1_w: Array,
    norm1_b: Array,
    input_proj_t: Array,
    // 12 Conformer layers
    layers: Vec<ConformerLayer>,
    // Output projection (`1024 -> 1536`, bias=True) and `embed_audio` (`1536 -> 1536`, f32)
    output_proj_t: Array,
    output_proj_b: Array,
    embed_proj_t_f32: Array,
    // Constants in working dtype and f32
    zero: Array,
    clip_neg: Array,
    clip_pos: Array,
    residual_weight: Array,
    k_scale_f32: Array,
    softcap_f32: Array,
    invalid_logit_f32: Array,
    hidden: i32,
    heads: i32,
    head_dim: i32,
    chunk_size: i32,
    past_horizon: i32,
    context_size: i32,
    conv_kernel: i32,
    output_proj_dims: i32,
    text_hidden: usize,
    eps: f32,
}

#[derive(Debug)]
enum Kind {
    Unified(UnifiedAudio),
    Conformer(Box<ConformerAudio>),
}

/// Intermediate float32 outputs from every stage of Gemma 4 E2B's audio Conformer, for
/// layer-by-layer reference verification.
#[derive(Debug, Clone)]
pub struct ConformerTrace {
    /// Post-SSCP sequence length (`T_enc`), including any masked tail frames.
    pub enc_frames: usize,
    /// Leading valid frames after SSCP (`== embeddings.len()`).
    pub enc_valid: usize,
    /// Validity mask after SSCP (`length == enc_frames`).
    pub enc_mask: Vec<bool>,
    /// Output of `subsample_conv_projection`, `[enc_frames * 1024]`.
    pub sscp: Vec<f32>,
    /// Output after each Conformer layer `0..12`, each `[enc_frames * 1024]`.
    pub layers: Vec<Vec<f32>>,
    /// Output of `output_proj` before padding strip, `[enc_frames * 1536]`.
    pub output_proj: Vec<f32>,
    /// Final causal soft-token embeddings after `embed_audio`, `[enc_valid][text_hidden]`.
    pub embeddings: Vec<Arc<[f32]>>,
}

/// Gemma 4 audio encoder on MLX (12B unified projection or E2B USM Conformer).
#[derive(Debug)]
pub struct Gemma4MlxAudio {
    kind: Kind,
}

/// Device and minimum valid 16 kHz sample count for a Gemma 4 MLX audio encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioSpec {
    pub device: Device,
    pub min_samples: usize,
}

/// Device and minimum sample count for the Gemma 4 MLX audio encoder in `dir`, or `Ok(None)`
/// when `audio_config` is absent/null or the audio weights were not bundled into
/// `model.safetensors`. Returns an error for any unknown `audio_config.model_type`.
pub fn spec(dir: &Path) -> Result<Option<AudioSpec>> {
    let config = config(dir)?;
    let audio = &config["audio_config"];
    if audio.is_null() {
        return Ok(None);
    }
    let model_type = audio["model_type"]
        .as_str()
        .ok_or_else(|| invalid("config.json: audio_config.model_type is not a string"))?;
    let s = Stream::new(Device::Cpu);
    let arrays = s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;
    match model_type {
        UNIFIED_TYPE => Ok(arrays.contains_key(PROJECTION).then_some(AudioSpec {
            device: Device::Cpu,
            min_samples: 1,
        })),
        CONFORMER_TYPE => {
            let has_proj = arrays.contains_key(PROJECTION);
            let has_tower = arrays.keys().any(|k| k.starts_with(TOWER));
            Ok((has_proj && has_tower).then_some(AudioSpec {
                device: Device::Gpu,
                min_samples: audio::MEL_MIN_SAMPLES,
            }))
        }
        other => Err(invalid(format!(
            "config.json: unsupported audio_config.model_type {other:?} (expected {UNIFIED_TYPE:?} or {CONFORMER_TYPE:?})"
        ))),
    }
}

/// Whether the model in `dir` has a supported Gemma 4 audio encoder and its weights.
///
/// Dispatches strictly on `audio_config.model_type`: returns `Ok(false)` only when
/// `audio_config` is absent/null or the audio weights were not bundled into
/// `model.safetensors`, and returns an error for any unknown `audio_config.model_type`.
pub fn present(dir: &Path) -> Result<bool> {
    Ok(spec(dir)?.is_some())
}

fn build_rel_pos_enc(hidden: usize, context_size: usize) -> Vec<f32> {
    let pos_len = context_size / 2 + 1;
    let half = hidden / 2;
    let log_inc = 10_000.0_f64.ln() / (half - 1).max(1) as f64;
    let inv_ts: Vec<f64> = (0..half).map(|i| (-(i as f64) * log_inc).exp()).collect();
    let mut out = vec![0.0f32; pos_len * hidden];
    for p in 0..pos_len {
        let pos_id = (context_size / 2 - p) as f64;
        let row = &mut out[p * hidden..(p + 1) * hidden];
        for (i, &inv) in inv_ts.iter().enumerate() {
            let angle = pos_id * inv;
            row[i] = angle.sin() as f32;
            row[half + i] = angle.cos() as f32;
        }
    }
    out
}

fn softplus_f64(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

impl Gemma4MlxAudio {
    /// Loads the audio encoder for `dir` with its production device and precision:
    /// - 12B (`gemma4_unified_audio`): IEEE float32 on CPU;
    /// - E2B (`gemma4_audio`): GPU with stored (`BF16`) Conformer weights and float32
    ///   attention/norms/`embed_audio`.
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with(dir, Device::Gpu, Weights::Stored)
    }

    /// Loads the audio encoder for `dir` with an explicit `device` and `weights` precision
    /// (for E2B: `Weights::Stored` = BF16 Conformer, `Weights::Float32` = full float32
    /// Conformer; 12B always runs its single 4.9 MB projection in IEEE float32 on CPU).
    pub fn load_with(dir: &Path, device: Device, weights: Weights) -> Result<Self> {
        let config = config(dir)?;
        let audio = &config["audio_config"];
        let text = &config["text_config"];
        let model_type = audio["model_type"]
            .as_str()
            .ok_or_else(|| invalid("config.json: audio_config.model_type is not a string"))?;

        let int = |obj: &serde_json::Value, name: &str| {
            obj[name]
                .as_i64()
                .ok_or_else(|| invalid(format!("config.json: {name} is not a number")))
        };
        let float = |obj: &serde_json::Value, name: &str| {
            obj[name]
                .as_f64()
                .ok_or_else(|| invalid(format!("config.json: {name} is not a number")))
        };

        let boa = int(&config, "boa_token_id")? as u32;
        let audio_id = int(&config, "audio_token_id")? as u32;
        let eoa = int(&config, "eoa_token_index")? as u32;
        if (boa, audio_id, eoa) != (BEGIN_AUDIO, AUDIO, END_AUDIO) {
            return Err(invalid(format!(
                "config.json: unexpected audio token ids ({boa}, {audio_id}, {eoa}); expected ({BEGIN_AUDIO}, {AUDIO}, {END_AUDIO})"
            )));
        }

        let text_hidden = int(text, "hidden_size")? as usize;
        let eps = float(audio, "rms_norm_eps")? as f32;

        match model_type {
            UNIFIED_TYPE => {
                let samples_per_token = int(audio, "audio_samples_per_token")? as usize;
                let output_proj_dims = int(audio, "output_proj_dims")? as usize;
                if samples_per_token != SAMPLES_PER_TOKEN || output_proj_dims != SAMPLES_PER_TOKEN {
                    return Err(invalid(format!(
                        "config.json: unsupported unified audio dims ({samples_per_token}, {output_proj_dims}); expected {SAMPLES_PER_TOKEN}"
                    )));
                }
                let s = Stream::new(Device::Cpu);
                let mut arrays: BTreeMap<String, Array> =
                    s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;
                let weight = arrays
                    .remove(PROJECTION)
                    .ok_or_else(|| invalid(format!("model.safetensors has no {PROJECTION}")))?;
                if weight.shape() != [text_hidden as i32, SAMPLES_PER_TOKEN as i32] {
                    return Err(invalid(format!(
                        "{PROJECTION}: expected shape [{text_hidden}, {SAMPLES_PER_TOKEN}], got {:?}",
                        weight.shape()
                    )));
                }
                let weight_f32 = s.astype(&weight, dtype::MLX_FLOAT32).map_err(runtime)?;
                let projection_t = s.transpose(&weight_f32, &[1, 0]).map_err(runtime)?;
                barz_mlx::eval(&[&projection_t]).map_err(runtime)?;
                Ok(Gemma4MlxAudio {
                    kind: Kind::Unified(UnifiedAudio {
                        s,
                        projection_t,
                        hidden: text_hidden,
                        eps,
                    }),
                })
            }
            CONFORMER_TYPE => {
                let work_dtype = match weights {
                    Weights::Stored => dtype::MLX_BFLOAT16,
                    Weights::Float32 => dtype::MLX_FLOAT32,
                    Weights::Quantized { .. } => return Err(invalid("Gemma 4 audio Conformer is not quantized")),
                };
                let hidden = int(audio, "hidden_size")? as i32;
                let num_layers = int(audio, "num_hidden_layers")? as usize;
                let heads = int(audio, "num_attention_heads")? as i32;
                let chunk_size = int(audio, "attention_chunk_size")? as i32;
                let context_left = int(audio, "attention_context_left")? as i32;
                let context_right = int(audio, "attention_context_right")? as i32;
                let conv_kernel = int(audio, "conv_kernel_size")? as i32;
                let output_proj_dims = int(audio, "output_proj_dims")? as i32;
                let residual_weight_val = float(audio, "residual_weight")? as f32;
                let logit_cap = float(audio, "attention_logit_cap")? as f32;
                let invalid_logit = float(audio, "attention_invalid_logits_value")? as f32;
                let grad_clip = float(audio, "gradient_clipping")? as f32;
                let use_clipped = audio["use_clipped_linears"].as_bool().unwrap_or(false);
                let act = audio["hidden_act"].as_str().unwrap_or("");
                let subs: Vec<i64> = audio["subsampling_conv_channels"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_i64()).collect())
                    .unwrap_or_default();

                if !use_clipped
                    || act != "silu"
                    || context_right != 0
                    || context_left < 1
                    || chunk_size < 1
                    || conv_kernel < 1
                    || hidden % heads != 0
                    || subs != [128, 32]
                {
                    return Err(invalid("config.json: unsupported Gemma 4 E2B audio_config"));
                }
                let head_dim = hidden / heads;
                let past_horizon = context_left - 1;
                let context_size = chunk_size + past_horizon + context_right;

                let s = Stream::new(device);
                let mut arrays: BTreeMap<String, Array> =
                    s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;

                let take = |arrays: &mut BTreeMap<String, Array>, name: &str, to: barz_mlx::Dtype| -> Result<Array> {
                    let a = arrays
                        .remove(name)
                        .ok_or_else(|| invalid(format!("model.safetensors has no {name}")))?;
                    s.astype(&a, to).map_err(runtime)
                };
                let scalar_w = |v: f32| s.astype(&Array::scalar(v), work_dtype).map_err(runtime);

                let load_clipped = |arrays: &mut BTreeMap<String, Array>, prefix: &str| -> Result<ClippedLinear> {
                    let w = take(arrays, &format!("{prefix}.linear.weight"), work_dtype)?;
                    let weight_t = s.transpose(&w, &[1, 0]).map_err(runtime)?;
                    let bounds = [
                        take(arrays, &format!("{prefix}.input_min"), work_dtype)?,
                        take(arrays, &format!("{prefix}.input_max"), work_dtype)?,
                        take(arrays, &format!("{prefix}.output_min"), work_dtype)?,
                        take(arrays, &format!("{prefix}.output_max"), work_dtype)?,
                    ];
                    Ok(ClippedLinear { weight_t, bounds })
                };

                // SSCP weights: PyTorch Conv2d [O, I, kH, kW] -> MLX [O, kH, kW, I].
                let conv0_pt = take(
                    &mut arrays,
                    &format!("{TOWER}.subsample_conv_projection.layer0.conv.weight"),
                    work_dtype,
                )?;
                let conv0_w = s.transpose(&conv0_pt, &[0, 2, 3, 1]).map_err(runtime)?;
                let norm0_w = take(
                    &mut arrays,
                    &format!("{TOWER}.subsample_conv_projection.layer0.norm.weight"),
                    work_dtype,
                )?;
                let norm0_b = s.zeros(&[128], work_dtype).map_err(runtime)?;

                let conv1_pt = take(
                    &mut arrays,
                    &format!("{TOWER}.subsample_conv_projection.layer1.conv.weight"),
                    work_dtype,
                )?;
                let conv1_w = s.transpose(&conv1_pt, &[0, 2, 3, 1]).map_err(runtime)?;
                let norm1_w = take(
                    &mut arrays,
                    &format!("{TOWER}.subsample_conv_projection.layer1.norm.weight"),
                    work_dtype,
                )?;
                let norm1_b = s.zeros(&[32], work_dtype).map_err(runtime)?;

                let input_proj_w = take(
                    &mut arrays,
                    &format!("{TOWER}.subsample_conv_projection.input_proj_linear.weight"),
                    work_dtype,
                )?;
                let input_proj_t = s.transpose(&input_proj_w, &[1, 0]).map_err(runtime)?;

                // Precompute sinusoidal relative positional encodings `[pos_len, hidden]`.
                let pos_len = (context_size / 2 + 1) as i32;
                let rel_pos_f32 = Array::from_f32(
                    &build_rel_pos_enc(hidden as usize, context_size as usize),
                    &[pos_len, hidden],
                );
                let rel_pos_work = s.astype(&rel_pos_f32, work_dtype).map_err(runtime)?;

                let q_base_scale = (head_dim as f64).powf(-0.5) / 2.0_f64.ln();
                let k_scale_val = ((1.0 + E).ln() / 2.0_f64.ln()) as f32;

                let mut layers = Vec::with_capacity(num_layers);
                for idx in 0..num_layers {
                    let lp = format!("{TOWER}.layers.{idx}");
                    let load_ff = |arrays: &mut BTreeMap<String, Array>, name: &str| -> Result<FeedForward> {
                        let fp = format!("{lp}.{name}");
                        let pre_norm = take(arrays, &format!("{fp}.pre_layer_norm.weight"), work_dtype)?;
                        let post_norm = take(arrays, &format!("{fp}.post_layer_norm.weight"), work_dtype)?;
                        let layer1 = load_clipped(arrays, &format!("{fp}.ffw_layer_1"))?;
                        let layer2 = load_clipped(arrays, &format!("{fp}.ffw_layer_2"))?;
                        Ok(FeedForward {
                            pre_norm,
                            layer1,
                            layer2,
                            post_norm,
                        })
                    };

                    let ff1 = load_ff(&mut arrays, "feed_forward1")?;
                    let norm_pre_attn = take(&mut arrays, &format!("{lp}.norm_pre_attn.weight"), work_dtype)?;

                    let ap = format!("{lp}.self_attn");
                    let q_proj = load_clipped(&mut arrays, &format!("{ap}.q_proj"))?;
                    let k_proj = load_clipped(&mut arrays, &format!("{ap}.k_proj"))?;
                    let v_proj = load_clipped(&mut arrays, &format!("{ap}.v_proj"))?;
                    let post = load_clipped(&mut arrays, &format!("{ap}.post"))?;

                    // `relative_k_proj(rel_pos_enc)` in working dtype then cast to f32, `[heads, head_dim, pos_len]`.
                    let rel_k_w = take(&mut arrays, &format!("{ap}.relative_k_proj.weight"), work_dtype)?;
                    let rel_k_wt = s.transpose(&rel_k_w, &[1, 0]).map_err(runtime)?;
                    let rel_k = s.matmul(&rel_pos_work, &rel_k_wt).map_err(runtime)?;
                    let rel_k = s.reshape(&rel_k, &[pos_len, heads, head_dim]).map_err(runtime)?;
                    let rel_k_f32 = s.astype(&rel_k, dtype::MLX_FLOAT32).map_err(runtime)?;
                    let rel_k_t_f32 = s.transpose(&rel_k_f32, &[1, 2, 0]).map_err(runtime)?;

                    // Precompute `q_scale * softplus(per_dim_scale)` in f32, shaped `[1, 1, 1, head_dim]`.
                    let pds_arr = take(&mut arrays, &format!("{ap}.per_dim_scale"), dtype::MLX_FLOAT32)?;
                    let pds_vals = s.to_f32(&pds_arr).map_err(runtime)?;
                    let q_dim_vals: Vec<f32> = pds_vals
                        .into_iter()
                        .map(|v| (q_base_scale * softplus_f64(v as f64)) as f32)
                        .collect();
                    let q_dim_scale_f32 = Array::from_f32(&q_dim_vals, &[1, 1, 1, head_dim]);

                    let norm_post_attn = take(&mut arrays, &format!("{lp}.norm_post_attn.weight"), work_dtype)?;

                    let cp = format!("{lp}.lconv1d");
                    let lc_pre_norm = take(&mut arrays, &format!("{cp}.pre_layer_norm.weight"), work_dtype)?;
                    let lc_start = load_clipped(&mut arrays, &format!("{cp}.linear_start"))?;
                    // PyTorch Conv1d [O, I/g, K] -> MLX [O, K, I/g].
                    let dw_pt = take(&mut arrays, &format!("{cp}.depthwise_conv1d.weight"), work_dtype)?;
                    let dw_weight = s.transpose(&dw_pt, &[0, 2, 1]).map_err(runtime)?;
                    let lc_conv_norm = take(&mut arrays, &format!("{cp}.conv_norm.weight"), work_dtype)?;
                    let lc_end = load_clipped(&mut arrays, &format!("{cp}.linear_end"))?;

                    let ff2 = load_ff(&mut arrays, "feed_forward2")?;
                    let norm_out = take(&mut arrays, &format!("{lp}.norm_out.weight"), work_dtype)?;

                    layers.push(ConformerLayer {
                        ff1,
                        norm_pre_attn,
                        self_attn: ConformerAttention {
                            q_proj,
                            k_proj,
                            v_proj,
                            post,
                            rel_k_t_f32,
                            q_dim_scale_f32,
                        },
                        norm_post_attn,
                        lconv1d: LightConv1d {
                            pre_norm: lc_pre_norm,
                            linear_start: lc_start,
                            dw_weight,
                            conv_norm: lc_conv_norm,
                            linear_end: lc_end,
                        },
                        ff2,
                        norm_out,
                    });
                }

                let output_proj_w = take(&mut arrays, &format!("{TOWER}.output_proj.weight"), work_dtype)?;
                let output_proj_t = s.transpose(&output_proj_w, &[1, 0]).map_err(runtime)?;
                let output_proj_b = take(&mut arrays, &format!("{TOWER}.output_proj.bias"), work_dtype)?;

                let embed_w_f32 = take(&mut arrays, PROJECTION, dtype::MLX_FLOAT32)?;
                if embed_w_f32.shape() != [text_hidden as i32, output_proj_dims] {
                    return Err(invalid(format!(
                        "{PROJECTION}: expected shape [{text_hidden}, {output_proj_dims}], got {:?}",
                        embed_w_f32.shape()
                    )));
                }
                let embed_proj_t_f32 = s.transpose(&embed_w_f32, &[1, 0]).map_err(runtime)?;

                let conformer = ConformerAudio {
                    zero: scalar_w(0.0)?,
                    clip_neg: scalar_w(-grad_clip)?,
                    clip_pos: scalar_w(grad_clip)?,
                    residual_weight: scalar_w(residual_weight_val)?,
                    k_scale_f32: Array::scalar(k_scale_val),
                    softcap_f32: Array::scalar(logit_cap),
                    invalid_logit_f32: Array::scalar(invalid_logit),
                    s,
                    dtype: work_dtype,
                    conv0_w,
                    norm0_w,
                    norm0_b,
                    conv1_w,
                    norm1_w,
                    norm1_b,
                    input_proj_t,
                    layers,
                    output_proj_t,
                    output_proj_b,
                    embed_proj_t_f32,
                    hidden,
                    heads,
                    head_dim,
                    chunk_size,
                    past_horizon,
                    context_size,
                    conv_kernel,
                    output_proj_dims,
                    text_hidden,
                    eps,
                };

                // Evaluate all weights and precomputed constants at load time.
                let mut evals: Vec<&Array> = vec![
                    &conformer.conv0_w,
                    &conformer.norm0_w,
                    &conformer.norm0_b,
                    &conformer.conv1_w,
                    &conformer.norm1_w,
                    &conformer.norm1_b,
                    &conformer.input_proj_t,
                    &conformer.output_proj_t,
                    &conformer.output_proj_b,
                    &conformer.embed_proj_t_f32,
                    &conformer.zero,
                    &conformer.clip_neg,
                    &conformer.clip_pos,
                    &conformer.residual_weight,
                    &conformer.k_scale_f32,
                    &conformer.softcap_f32,
                    &conformer.invalid_logit_f32,
                ];
                for layer in &conformer.layers {
                    evals.extend(layer.arrays());
                }
                barz_mlx::eval(&evals).map_err(runtime)?;

                Ok(Gemma4MlxAudio {
                    kind: Kind::Conformer(Box::new(conformer)),
                })
            }
            other => Err(invalid(format!(
                "config.json: unsupported audio_config.model_type {other:?} (expected {UNIFIED_TYPE:?} or {CONFORMER_TYPE:?})"
            ))),
        }
    }

    /// Embeds a precomputed E2B log-mel spectrogram into causal soft-token embeddings.
    pub fn embed_mel(&mut self, mel: &MelSpectrogram) -> Result<Vec<Arc<[f32]>>> {
        match &self.kind {
            Kind::Conformer(c) => c.run(mel, false).map(|t| t.embeddings),
            Kind::Unified(_) => Err(invalid(
                "Gemma 4 12B unified audio takes 640-sample frames, not mel spectrograms",
            )),
        }
    }

    /// Embeds a precomputed E2B log-mel spectrogram and returns intermediate float32 outputs
    /// after SSCP, every Conformer layer `0..12`, `output_proj`, and `embed_audio`.
    pub fn embed_mel_with_layers(&mut self, mel: &MelSpectrogram) -> Result<ConformerTrace> {
        match &self.kind {
            Kind::Conformer(c) => c.run(mel, true),
            Kind::Unified(_) => Err(invalid("Gemma 4 12B unified audio has no Conformer layers")),
        }
    }

    /// Runs each E2B Conformer stage (`sscp`, each layer `0..12`, `output_proj`, and
    /// `embed_audio`) in isolation, feeding each stage the reference's own input so rounding
    /// does not accumulate across layers.
    pub fn run_conformer_isolated(
        &mut self,
        ref_mel: &MelSpectrogram,
        ref_sscp: &[f32],
        ref_layers: &[&[f32]],
        ref_output_proj: &[f32],
    ) -> Result<ConformerTrace> {
        match &self.kind {
            Kind::Conformer(c) => c.run_isolated(ref_mel, ref_sscp, ref_layers, ref_output_proj),
            Kind::Unified(_) => Err(invalid("Gemma 4 12B unified audio has no Conformer layers")),
        }
    }
}

impl ConformerAudio {
    fn clamp_grad(&self, x: &Array) -> barz_mlx::Result<Array> {
        self.s.minimum(&self.s.maximum(x, &self.clip_neg)?, &self.clip_pos)
    }

    fn silu(&self, x: &Array) -> barz_mlx::Result<Array> {
        self.s.multiply(x, &self.s.sigmoid(x)?)
    }

    fn run_ff(&self, x: &Array, ff: &FeedForward) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let h = self.clamp_grad(x)?;
        let h = s.rms_norm(&h, Some(&ff.pre_norm), self.eps)?;
        let h = ff.layer1.run(s, &h)?;
        let h = self.silu(&h)?;
        let h = ff.layer2.run(s, &h)?;
        let h = self.clamp_grad(&h)?;
        let h = s.rms_norm(&h, Some(&ff.post_norm), self.eps)?;
        let h = s.multiply(&h, &self.residual_weight)?;
        s.add(x, &h)
    }

    fn run_attn(
        &self,
        x: &Array,
        attn: &ConformerAttention,
        seq_len: i32,
        num_blocks: i32,
        gather_idx: &Array,
        invalid_mask: &Array,
    ) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let chunk = self.chunk_size;
        let ctx = self.context_size;
        let h_dim = self.hidden;
        let heads = self.heads;
        let hd = self.head_dim;

        // Projections in working dtype, then float32 for attention scores and softmax (matching
        // `modeling_gemma4.py:Gemma4AudioAttention.forward`).
        let q = s.astype(&attn.q_proj.run(s, x)?, dtype::MLX_FLOAT32)?;
        let k = s.astype(&attn.k_proj.run(s, x)?, dtype::MLX_FLOAT32)?;
        let v = s.astype(&attn.v_proj.run(s, x)?, dtype::MLX_FLOAT32)?;

        let q = s.reshape(&q, &[1, seq_len, heads, hd])?;
        let k = s.reshape(&k, &[1, seq_len, heads, hd])?;
        let v = s.reshape(&v, &[1, seq_len, heads, hd])?;

        let q = s.multiply(&q, &attn.q_dim_scale_f32)?;
        let k = s.multiply(&k, &self.k_scale_f32)?;

        // Convert queries to non-overlapping blocks `[1, heads, num_blocks, chunk, hd]`.
        let padded_len = num_blocks * chunk;
        let pad_q = padded_len - seq_len;
        let q_padded = if pad_q > 0 {
            let z = s.zeros(&[1, pad_q, heads, hd], dtype::MLX_FLOAT32)?;
            s.concatenate(&[&q, &z], 1)?
        } else {
            q
        };
        let q_blocks = s.reshape(&q_padded, &[1, num_blocks, chunk, heads, hd])?;
        let queries = s.transpose(&q_blocks, &[0, 3, 1, 2, 4])?;

        // Extract overlapping KV windows `[1, num_blocks, ctx, heads, hd]` via single gather.
        let pad_left_arr = s.zeros(&[1, self.past_horizon, heads, hd], dtype::MLX_FLOAT32)?;
        let extract_kv = |t: &Array| -> barz_mlx::Result<Array> {
            let padded = if pad_q > 0 {
                let pad_right_arr = s.zeros(&[1, pad_q, heads, hd], dtype::MLX_FLOAT32)?;
                s.concatenate(&[&pad_left_arr, t, &pad_right_arr], 1)?
            } else {
                s.concatenate(&[&pad_left_arr, t], 1)?
            };
            let gathered = s.take(&padded, gather_idx, 1)?;
            s.reshape(&gathered, &[1, num_blocks, ctx, heads, hd])
        };
        let k_ctx = extract_kv(&k)?;
        let v_ctx = extract_kv(&v)?;

        // Content term `matrix_ac`: `[1, heads, num_blocks, chunk, ctx]`.
        let k_t = s.transpose(&k_ctx, &[0, 3, 1, 4, 2])?;
        let matrix_ac = s.matmul(&queries, &k_t)?;

        // Relative position term `matrix_bd` + `_rel_shift`.
        let pos_len = ctx / 2 + 1;
        let q_flat = s.reshape(&queries, &[1, heads, padded_len, hd])?;
        let bd = s.matmul(&q_flat, &attn.rel_k_t_f32)?;
        let bd = s.reshape(&bd, &[1, heads, num_blocks, chunk, pos_len])?;
        let pad_bd = s.zeros(&[1, heads, num_blocks, chunk, ctx + 1 - pos_len], dtype::MLX_FLOAT32)?;
        let bd = s.concatenate(&[&bd, &pad_bd], 4)?;
        let bd = s.reshape(&bd, &[1, heads, num_blocks, chunk * (ctx + 1)])?;
        let bd = s.slice(&bd, &[0, 0, 0, 0], &[1, heads, num_blocks, chunk * ctx])?;
        let matrix_bd = s.reshape(&bd, &[1, heads, num_blocks, chunk, ctx])?;

        // Softcap `50 * tanh(w / 50)`, mask invalid positions to `-1e9`, f32 softmax.
        let scores = s.add(&matrix_ac, &matrix_bd)?;
        let scores = s.multiply(&s.tanh(&s.divide(&scores, &self.softcap_f32)?)?, &self.softcap_f32)?;
        let scores = s.select(invalid_mask, &self.invalid_logit_f32, &scores)?;
        let weights = s.softmax(&scores, -1)?;

        // Attend over values, un-block, slice back to `seq_len`, project out in working dtype.
        let v_t = s.transpose(&v_ctx, &[0, 3, 1, 2, 4])?;
        let out = s.matmul(&weights, &v_t)?;
        let out = s.transpose(&out, &[0, 2, 3, 1, 4])?;
        let out = s.reshape(&out, &[1, padded_len, h_dim])?;
        let out = s.slice(&out, &[0, 0, 0], &[1, seq_len, h_dim])?;
        let out = s.astype(&out, self.dtype)?;
        attn.post.run(s, &out)
    }

    fn run_lconv1d(&self, x: &Array, lc: &LightConv1d, seq_len: i32) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let h_dim = self.hidden;
        let h = s.rms_norm(x, Some(&lc.pre_norm), self.eps)?;
        let h = lc.linear_start.run(s, &h)?;
        // GLU along last axis: `h[..., :h_dim] * sigmoid(h[..., h_dim:])`.
        let a = s.slice(&h, &[0, 0, 0], &[1, seq_len, h_dim])?;
        let b = s.slice(&h, &[0, 0, h_dim], &[1, seq_len, h_dim * 2])?;
        let h = s.multiply(&a, &s.sigmoid(&b)?)?;
        // Causal depthwise Conv1d: left-pad `kernel - 1` zeros, right-pad 0.
        let left_pad = self.conv_kernel - 1;
        let pad = s.zeros(&[1, left_pad, h_dim], self.dtype)?;
        let h = s.concatenate(&[&pad, &h], 1)?;
        let h = s.conv1d(&h, &lc.dw_weight, 1, 0, 1, h_dim)?;
        let h = self.clamp_grad(&h)?;
        let h = s.rms_norm(&h, Some(&lc.conv_norm), self.eps)?;
        let h = self.silu(&h)?;
        let h = lc.linear_end.run(s, &h)?;
        s.add(x, &h)
    }

    fn run_sscp(&self, mel: &MelSpectrogram) -> Result<(Array, Vec<bool>, usize)> {
        if mel.num_bins != MEL_BINS {
            return Err(invalid(format!(
                "mel spectrogram has {} bins; expected {MEL_BINS}",
                mel.num_bins
            )));
        }
        if mel.num_frames == 0 || mel.valid_frames == 0 || mel.num_tokens == 0 || mel.num_tokens > MAX_TOKENS {
            return Err(invalid(format!(
                "invalid mel dimensions: frames={}, valid={}, tokens={}",
                mel.num_frames, mel.valid_frames, mel.num_tokens
            )));
        }
        if mel.features.len() != mel.num_frames * MEL_BINS || mel.mask.len() != mel.num_frames {
            return Err(invalid("mel features or mask length mismatch"));
        }

        let s = &self.s;
        let t0 = mel.num_frames as i32;
        let x0 = s
            .astype(
                &Array::from_f32(&mel.features, &[1, t0, MEL_BINS as i32, 1]),
                self.dtype,
            )
            .map_err(runtime)?;

        // SSCP layer 0: mask -> Conv2d(k=3, s=2, p=1) -> LayerNorm(no bias) -> ReLU -> mask[::2].
        let mask0_i32: Vec<i32> = mel.mask.iter().map(|&m| i32::from(m)).collect();
        let mask0 = s
            .astype(&Array::from_i32(&mask0_i32, &[1, t0, 1, 1]), dtype::MLX_BOOL)
            .map_err(runtime)?;
        let x0 = s.select(&mask0, &x0, &self.zero).map_err(runtime)?;
        let h0 = s
            .conv2d(&x0, &self.conv0_w, [2, 2], [1, 1], [1, 1], 1)
            .map_err(runtime)?;
        let h0 = s
            .layer_norm(&h0, &self.norm0_w, &self.norm0_b, self.eps)
            .map_err(runtime)?;
        let h0 = s.maximum(&h0, &self.zero).map_err(runtime)?;

        let mask1_vec: Vec<bool> = mel.mask.iter().step_by(2).copied().collect();
        let t1 = mask1_vec.len() as i32;
        debug_assert_eq!(h0.shape()[1], t1);

        // SSCP layer 1: mask -> Conv2d(k=3, s=2, p=1) -> LayerNorm(no bias) -> ReLU -> mask[::2].
        let mask1_i32: Vec<i32> = mask1_vec.iter().map(|&m| i32::from(m)).collect();
        let mask1 = s
            .astype(&Array::from_i32(&mask1_i32, &[1, t1, 1, 1]), dtype::MLX_BOOL)
            .map_err(runtime)?;
        let h0 = s.select(&mask1, &h0, &self.zero).map_err(runtime)?;
        let h1 = s
            .conv2d(&h0, &self.conv1_w, [2, 2], [1, 1], [1, 1], 1)
            .map_err(runtime)?;
        let h1 = s
            .layer_norm(&h1, &self.norm1_w, &self.norm1_b, self.eps)
            .map_err(runtime)?;
        let h1 = s.maximum(&h1, &self.zero).map_err(runtime)?;

        let enc_mask: Vec<bool> = mask1_vec.iter().step_by(2).copied().collect();
        let seq_len = enc_mask.len() as i32;
        let enc_valid = enc_mask.iter().filter(|&&m| m).count();
        if enc_valid != mel.num_tokens {
            return Err(invalid(format!(
                "subsampled valid frames ({enc_valid}) != expected audio tokens ({})",
                mel.num_tokens
            )));
        }
        debug_assert_eq!(h1.shape(), [1, seq_len, 32, 32]);

        // MLX NHWC `[1, seq_len, F=32, C=32]` already matches PyTorch's `.permute(0, 2, 3, 1)`.
        let flat = s.reshape(&h1, &[1, seq_len, self.hidden]).map_err(runtime)?;
        let h = s.matmul(&flat, &self.input_proj_t).map_err(runtime)?;
        Ok((h, enc_mask, enc_valid))
    }

    fn build_attn_plan(&self, enc_mask: &[bool]) -> Result<(i32, Array, Array)> {
        let s = &self.s;
        let seq_len = enc_mask.len() as i32;
        let chunk = self.chunk_size;
        let ctx = self.context_size;
        let past = self.past_horizon;
        let num_blocks = (seq_len + chunk - 1) / chunk;
        let mut gather_vals = Vec::with_capacity((num_blocks * ctx) as usize);
        for b in 0..num_blocks {
            for c in 0..ctx {
                gather_vals.push(b * chunk + c);
            }
        }
        let gather_idx = Array::from_i32(&gather_vals, &[num_blocks * ctx]);
        let invalid_vals = conformer_invalid_mask(enc_mask, chunk as usize, past as usize, ctx as usize);
        let invalid_mask = s
            .astype(
                &Array::from_i32(&invalid_vals, &[1, 1, num_blocks, chunk, ctx]),
                dtype::MLX_BOOL,
            )
            .map_err(runtime)?;
        Ok((num_blocks, gather_idx, invalid_mask))
    }

    fn run_layer(
        &self,
        h: &Array,
        layer: &ConformerLayer,
        seq_len: i32,
        num_blocks: i32,
        gather_idx: &Array,
        invalid_mask: &Array,
    ) -> Result<Array> {
        let s = &self.s;
        let h = self.run_ff(h, &layer.ff1).map_err(runtime)?;
        let res = h.clone();
        let pre = self.clamp_grad(&h).map_err(runtime)?;
        let pre = s
            .rms_norm(&pre, Some(&layer.norm_pre_attn), self.eps)
            .map_err(runtime)?;
        let attn = self
            .run_attn(&pre, &layer.self_attn, seq_len, num_blocks, gather_idx, invalid_mask)
            .map_err(runtime)?;
        let attn = self.clamp_grad(&attn).map_err(runtime)?;
        let attn = s
            .rms_norm(&attn, Some(&layer.norm_post_attn), self.eps)
            .map_err(runtime)?;
        let h = s.add(&res, &attn).map_err(runtime)?;
        let h = self.run_lconv1d(&h, &layer.lconv1d, seq_len).map_err(runtime)?;
        let h = self.run_ff(&h, &layer.ff2).map_err(runtime)?;
        let out_c = self.clamp_grad(&h).map_err(runtime)?;
        s.rms_norm(&out_c, Some(&layer.norm_out), self.eps).map_err(runtime)
    }

    fn run_output_proj(&self, h: &Array) -> Result<Array> {
        let s = &self.s;
        s.add(&s.matmul(h, &self.output_proj_t).map_err(runtime)?, &self.output_proj_b)
            .map_err(runtime)
    }

    fn run_embed_audio(&self, proj: &Array, enc_mask: &[bool], enc_valid: usize) -> Result<Vec<Arc<[f32]>>> {
        let s = &self.s;
        debug_assert!(enc_mask[..enc_valid].iter().all(|&m| m));
        debug_assert!(enc_mask[enc_valid..].iter().all(|&m| !m));
        let valid_proj = s
            .slice(proj, &[0, 0, 0], &[1, enc_valid as i32, self.output_proj_dims])
            .map_err(runtime)?;
        let valid_proj = s
            .reshape(&valid_proj, &[enc_valid as i32, self.output_proj_dims])
            .map_err(runtime)?;
        let valid_f32 = s.astype(&valid_proj, dtype::MLX_FLOAT32).map_err(runtime)?;
        let normed = s.rms_norm(&valid_f32, None, self.eps).map_err(runtime)?;
        let embedded = s.matmul(&normed, &self.embed_proj_t_f32).map_err(runtime)?;
        let flat_emb = s.to_f32(&embedded).map_err(runtime)?;
        Ok(flat_emb.chunks_exact(self.text_hidden).map(Arc::from).collect())
    }

    fn run(&self, mel: &MelSpectrogram, capture_layers: bool) -> Result<ConformerTrace> {
        let (mut h, enc_mask, enc_valid) = self.run_sscp(mel)?;
        let seq_len = enc_mask.len() as i32;
        let sscp_arr = capture_layers.then(|| h.clone());
        let (num_blocks, gather_idx, invalid_mask) = self.build_attn_plan(&enc_mask)?;

        let mut layer_arrs = Vec::with_capacity(if capture_layers { self.layers.len() } else { 0 });
        for layer in &self.layers {
            h = self.run_layer(&h, layer, seq_len, num_blocks, &gather_idx, &invalid_mask)?;
            if capture_layers {
                layer_arrs.push(h.clone());
            }
        }

        let proj = self.run_output_proj(&h)?;
        let proj_arr = capture_layers.then(|| proj.clone());
        let embeddings = self.run_embed_audio(&proj, &enc_mask, enc_valid)?;

        let s = &self.s;
        let sscp = match sscp_arr {
            Some(a) => s.to_f32(&a).map_err(runtime)?,
            None => Vec::new(),
        };
        let mut layers_out = Vec::with_capacity(layer_arrs.len());
        for a in layer_arrs {
            layers_out.push(s.to_f32(&a).map_err(runtime)?);
        }
        let output_proj = match proj_arr {
            Some(a) => s.to_f32(&a).map_err(runtime)?,
            None => Vec::new(),
        };

        Ok(ConformerTrace {
            enc_frames: seq_len as usize,
            enc_valid,
            enc_mask,
            sscp,
            layers: layers_out,
            output_proj,
            embeddings,
        })
    }

    fn run_isolated(
        &self,
        ref_mel: &MelSpectrogram,
        ref_sscp: &[f32],
        ref_layers: &[&[f32]],
        ref_output_proj: &[f32],
    ) -> Result<ConformerTrace> {
        if ref_layers.len() != self.layers.len() {
            return Err(invalid(format!(
                "expected {} reference layers, got {}",
                self.layers.len(),
                ref_layers.len()
            )));
        }
        let s = &self.s;
        let (sscp_arr, enc_mask, enc_valid) = self.run_sscp(ref_mel)?;
        let seq_len = enc_mask.len() as i32;
        let (num_blocks, gather_idx, invalid_mask) = self.build_attn_plan(&enc_mask)?;

        let to_work = |vals: &[f32], cols: i32| -> Result<Array> {
            let expected = seq_len as usize * cols as usize;
            if vals.len() != expected {
                return Err(invalid(format!(
                    "isolated input length {} != expected {expected}",
                    vals.len()
                )));
            }
            s.astype(&Array::from_f32(vals, &[1, seq_len, cols]), self.dtype)
                .map_err(runtime)
        };

        let mut layers_out = Vec::with_capacity(self.layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            let inp_slice = if idx == 0 { ref_sscp } else { ref_layers[idx - 1] };
            let inp = to_work(inp_slice, self.hidden)?;
            let out = self.run_layer(&inp, layer, seq_len, num_blocks, &gather_idx, &invalid_mask)?;
            layers_out.push(s.to_f32(&out).map_err(runtime)?);
        }

        let last_ref = to_work(ref_layers[self.layers.len() - 1], self.hidden)?;
        let proj_arr = self.run_output_proj(&last_ref)?;
        let ref_proj_arr = to_work(ref_output_proj, self.output_proj_dims)?;
        let embeddings = self.run_embed_audio(&ref_proj_arr, &enc_mask, enc_valid)?;

        Ok(ConformerTrace {
            enc_frames: seq_len as usize,
            enc_valid,
            enc_mask,
            sscp: s.to_f32(&sscp_arr).map_err(runtime)?,
            layers: layers_out,
            output_proj: s.to_f32(&proj_arr).map_err(runtime)?,
            embeddings,
        })
    }
}

impl AudioEncoder for Gemma4MlxAudio {
    fn embed(&mut self, frames: &Frames) -> Result<Vec<Arc<[f32]>>> {
        match &self.kind {
            Kind::Unified(u) => {
                if frames.samples_per_token != SAMPLES_PER_TOKEN {
                    return Err(invalid(format!(
                        "audio frames have {} samples per token; expected {SAMPLES_PER_TOKEN}",
                        frames.samples_per_token
                    )));
                }
                if frames.num_tokens == 0 || frames.num_tokens > MAX_TOKENS {
                    return Err(invalid(format!(
                        "audio clip has {} tokens; expected 1..={MAX_TOKENS}",
                        frames.num_tokens
                    )));
                }
                if frames.frames.len() != frames.num_tokens * SAMPLES_PER_TOKEN {
                    return Err(invalid(format!(
                        "audio frames buffer has {} floats; expected {}",
                        frames.frames.len(),
                        frames.num_tokens * SAMPLES_PER_TOKEN
                    )));
                }
                let s = &u.s;
                let n = frames.num_tokens as i32;
                let x = Array::from_f32(&frames.frames, &[n, SAMPLES_PER_TOKEN as i32]);
                let normed = s.rms_norm(&x, None, u.eps).map_err(runtime)?;
                let out = s.matmul(&normed, &u.projection_t).map_err(runtime)?;
                let flat = s.to_f32(&out).map_err(runtime)?;
                Ok(flat.chunks_exact(u.hidden).map(Arc::from).collect())
            }
            Kind::Conformer(_) => Err(invalid(
                "Gemma 4 E2B Conformer audio takes raw samples via embed_samples or mel spectrograms via embed_mel",
            )),
        }
    }

    fn embed_samples(&mut self, samples: &[f32]) -> Result<Vec<Arc<[f32]>>> {
        match &self.kind {
            Kind::Unified(_) => {
                let frames = audio::frame(samples).map_err(|e| invalid(e.to_string()))?;
                self.embed(&frames)
            }
            Kind::Conformer(c) => {
                let mel = audio::mel_spectrogram(samples).map_err(|e| invalid(e.to_string()))?;
                c.run(&mel, false).map(|t| t.embeddings)
            }
        }
    }
}

/// Builds the 5-D blocked causal invalid-key mask (`1` = masked out with `-1e9`, `0` = valid)
/// matching `transformers`' `Gemma4AudioModel.forward` with
/// `sliding_window_mask_function((attention_context_left - 1, attention_context_right))`:
/// strict `(q - k) < past` and `k <= q`, plus `enc_mask[k]`.
fn conformer_invalid_mask(enc_mask: &[bool], chunk: usize, past: usize, ctx: usize) -> Vec<i32> {
    let seq_len = enc_mask.len() as i32;
    let chunk_i = chunk as i32;
    let past_i = past as i32;
    let ctx_i = ctx as i32;
    let num_blocks = (seq_len + chunk_i - 1) / chunk_i;
    let mut invalid_vals = Vec::with_capacity((num_blocks * chunk_i * ctx_i) as usize);
    for b in 0..num_blocks {
        for r in 0..chunk_i {
            let q = b * chunk_i + r;
            for c in 0..ctx_i {
                let k = b * chunk_i + c - past_i;
                let valid = q < seq_len && k >= 0 && k < seq_len && enc_mask[k as usize] && k <= q && (q - k) < past_i;
                invalid_vals.push(i32::from(!valid));
            }
        }
    }
    invalid_vals
}

#[cfg(test)]
mod tests {
    use super::conformer_invalid_mask;

    #[test]
    fn conformer_mask_uses_strict_left_window_at_chunk_boundary() {
        // E2B geometry: chunk=12, context_left=13 (past=12), context_right=0 (ctx=24).
        // 15 frames with the final frame masked out (`enc_mask[14] = false`).
        let mut enc_mask = vec![true; 15];
        enc_mask[14] = false;
        let chunk = 12;
        let past = 12;
        let ctx = 24;
        let invalid = conformer_invalid_mask(&enc_mask, chunk, past, ctx);

        let visible_keys = |q: usize| -> Vec<usize> {
            let b = q / chunk;
            let r = q % chunk;
            let base = (b * chunk + r) * ctx;
            (0..ctx)
                .filter(|&c| invalid[base + c] == 0)
                .map(|c| (b as i32 * chunk as i32 + c as i32 - past as i32) as usize)
                .collect()
        };

        // Block 0: causal from 0..=q (all distances <= 11 < 12).
        assert_eq!(visible_keys(0), vec![0]);
        assert_eq!(visible_keys(11), (0..=11).collect::<Vec<_>>());
        // Chunk boundary q = 12: strict `< 12` masks k = 0 (q - k == 12), leaving 1..=12.
        assert_eq!(visible_keys(12), (1..=12).collect::<Vec<_>>());
        assert_eq!(visible_keys(13), (2..=13).collect::<Vec<_>>());
        // Tail query q = 14: enc_mask[14] is false, so k = 14 is masked; sees 3..=13.
        assert_eq!(visible_keys(14), (3..=13).collect::<Vec<_>>());
        // Padded query q = 15 (past seq_len = 15): all keys masked.
        assert!(visible_keys(15).is_empty());
    }
}
