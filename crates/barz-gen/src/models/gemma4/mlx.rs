//! Gemma 4 on MLX: its text decoder here, its vision models in [`vision`]. Both are written out: MLX has no file of a compiled graph as a
//! LiteRT-LM bundle is, so the architecture is this code and the model is its weights, the
//! safetensors Google publishes. It follows `mlx-lm`'s `gemma4_text.py` and transformers'
//! `Gemma4TextModel`, for dense Gemma 4 models without experts: both per-layer-input models
//! with KV sharing (E2B, E4B) and unified models without per-layer inputs or KV sharing and
//! with `attention_k_eq_v` full-attention layers (12B).
//!
//! The decoder, for a run of new tokens at positions `P..`:
//!
//! - the tokens' embeddings, scaled by the root of the width;
//! - optionally (E2B, E4B), a second narrow embedding of each token for every layer (the
//!   per-layer inputs), added to a projection of the first and normalized;
//! - the layers. Each: attention, a gated feed-forward, optionally the layer's per-layer
//!   input gated in, each with a residual and RMS norms around it, and a learned scalar at the
//!   end. Full-attention layers attend to everything before (keys of 512, a quarter of them
//!   rotated by position; when `attention_k_eq_v` is set, their values are the un-normed
//!   `k_proj` output before `k_norm` and RoPE, with no separate `v_proj`); sliding layers
//!   attend to the last `sliding_window` positions;
//! - when `num_kv_shared_layers > 0` (E2B, E4B), only the first layers compute keys and
//!   values, and later layers read those of the last earlier layer of their own kind; when
//!   `num_kv_shared_layers == 0` (12B), every layer owns its own cache;
//! - the last position's output, normalized, against the token embeddings again (they are
//!   tied), and the logits capped softly at 30.
//!
//! The cache keeps every position's keys and values, whole: a sliding layer reads the last
//! `sliding_window` of them. Each layer's are in one buffer, grown 256 positions at a time,
//! and a token's are written into it in place. What is past the position is room, so the
//! cache is cut back to any position ([`CausalLm::truncate`]) by moving the position.

pub mod audio;
pub mod vision;

use crate::causal_lm::{CausalLm, Choice, Error, Input, Result, Saved};
use crate::models::mlx;
use crate::tokenizer::TokenId;
pub use barz_mlx::Device;
use barz_mlx::{Array, Function, Mask, Quantized, Stream, dtype};
use std::cell::RefCell;
use std::path::Path;

/// How the weights are held, which is what the arithmetic is done in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Weights {
    /// As the files hold them: 16-bit floats (bfloat16) as published, or the matrices
    /// `mlx-lm` rounded when it converted the model.
    Stored,
    /// Widened to 32-bit floats: what the float reference is computed in.
    Float32,
    /// The matrices rounded by MLX to `bits` bits in groups of `group_size`, as `mlx-lm`
    /// quantizes a model (it uses groups of 64); the rest as published.
    Quantized { bits: i32, group_size: i32 },
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub device: Device,
    pub weights: Weights,
    /// The positions the cache may hold.
    pub max_positions: usize,
}

fn runtime(error: barz_mlx::Error) -> Error {
    Error::Runtime(Box::new(error))
}

fn invalid(what: impl Into<String>) -> Error {
    Error::Invalid(what.into())
}

/// `config.json` of the model in `dir`.
fn config(dir: &Path) -> Result<serde_json::Value> {
    let bytes = std::fs::read(dir.join("config.json")).map_err(|e| invalid(format!("config.json: {e}")))?;
    serde_json::from_slice(&bytes).map_err(|e| invalid(format!("config.json: {e}")))
}

/// A matrix, `[out, in]`, as floats or quantized: a linear layer without a bias, or an
/// embedding whose rows are its outputs.
#[derive(Debug)]
enum Matrix {
    /// With its transpose, which a linear layer multiplies by.
    Dense {
        rows: Array,
        transposed: Array,
    },
    Quantized(Quantized),
}

impl Matrix {
    /// `x` through the linear layer this is the weight of.
    fn linear(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        match self {
            Matrix::Dense { transposed, .. } => s.matmul(x, transposed),
            Matrix::Quantized(q) => s.quantized_linear(x, q),
        }
    }

    /// The rows `ids` name: an embedding's lookup.
    fn rows(&self, s: &Stream, ids: &Array) -> barz_mlx::Result<Array> {
        match self {
            Matrix::Dense { rows, .. } => s.take(rows, ids, 0),
            Matrix::Quantized(q) => s.dequantize(&Quantized {
                weights: s.take(&q.weights, ids, 0)?,
                scales: s.take(&q.scales, ids, 0)?,
                biases: s.take(&q.biases, ids, 0)?,
                ..*q
            }),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        match self {
            Matrix::Dense { rows, .. } => vec![rows],
            Matrix::Quantized(q) => vec![&q.weights, &q.scales, &q.biases],
        }
    }
}

/// What a layer that computes keys and values does it with.
#[derive(Debug)]
struct KeysAndValues {
    k: Matrix,
    /// `None` when `attention_k_eq_v` is set on a full-attention layer (values come from raw
    /// `k_proj(x)` before `k_norm` and RoPE).
    v: Option<Matrix>,
    k_norm: Array,
}

/// Per-layer input projection weights for one layer (present on E2B/E4B, absent on 12B).
#[derive(Debug)]
struct LayerPerLayer {
    gate: Matrix,
    projection: Matrix,
    post_norm: Array,
}

#[derive(Debug)]
struct Layer {
    /// Attends to every earlier position, where the others attend to the last `window`.
    full: bool,
    head_dim: i32,
    kv_heads: i32,
    /// The layer whose keys and values this one reads: itself, if it computes them.
    source: usize,
    input_norm: Array,
    q: Matrix,
    q_norm: Array,
    own: Option<KeysAndValues>,
    o: Matrix,
    post_attention_norm: Array,
    pre_feedforward_norm: Array,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    post_feedforward_norm: Array,
    per_layer: Option<LayerPerLayer>,
    scalar: Array,
}

/// Model-wide per-layer input tables and scales (present when `hidden_size_per_layer_input > 0`).
#[derive(Debug)]
struct PerLayerInputs {
    width: i32,
    embedding: Matrix,
    model_projection: Matrix,
    projection_norm: Array,
    /// The root of the per-layer width, which scales the per-layer embeddings.
    embedding_scale: Array,
    /// One over the root of the width, which scales the embeddings' projection.
    projection_scale: Array,
    /// One over the root of two, which scales the sum of the two per-layer inputs.
    sum_scale: Array,
}

/// The decoder's runs of elementwise operations, each compiled by MLX into one kernel:
/// written out they are a dozen kernels, twice a layer, for every token.
#[derive(Debug)]
struct Fused {
    /// GELU (by its tanh approximation) of the first, times the second: the gate of the
    /// feed-forward, and of the per-layer input.
    gated: Function,
    /// The logits, capped softly: the cap times tanh of them over the cap.
    capped: Function,
}

/// GELU (by its tanh approximation) of the first input, times the second, in one kernel;
/// `number` makes a constant in the type of its inputs.
fn gated(device: Device, number: impl Fn(f32) -> Result<Array>) -> Result<Function> {
    let (cubic, root) = (number(0.044715)?, number((2.0 / std::f32::consts::PI).sqrt())?);
    let (half, one) = (number(0.5)?, number(1.0)?);
    Function::compile(device, move |inputs| {
        let s = Stream::new(device);
        let x = &inputs[0];
        let cube = s.multiply(&s.multiply(x, x)?, x)?;
        let inner = s.add(x, &s.multiply(&cubic, &cube)?)?;
        let tanh = s.tanh(&s.multiply(&root, &inner)?)?;
        let gelu = s.multiply(&s.multiply(&half, x)?, &s.add(&one, &tanh)?)?;
        Ok(vec![s.multiply(&gelu, &inputs[1])?])
    })
    .map_err(runtime)
}

impl Fused {
    fn new(device: Device, number: impl Fn(f32) -> Result<Array>, softcap: f32) -> Result<Fused> {
        let cap = number(softcap)?;
        let capped = Function::compile(device, move |inputs| {
            let s = Stream::new(device);
            Ok(vec![s.multiply(&s.tanh(&s.divide(&inputs[0], &cap)?)?, &cap)?])
        });
        Ok(Fused {
            gated: gated(device, number)?,
            capped: capped.map_err(runtime)?,
        })
    }
}

/// The one array a compiled function of ours returns.
fn one(mut outputs: Vec<Array>) -> barz_mlx::Result<Array> {
    outputs
        .pop()
        .ok_or_else(|| barz_mlx::Error("a compiled function returned nothing".into()))
}

/// A layer's keys and values, each `[1, kv_heads, room, head_dim]`: the sequence's up to the
/// position, and past it room, of zeros or of keys no longer read (cut back, or of a token
/// decoded ahead and not the next).
type Cached = (Array, Array);

/// A cache kept by [`CausalLm::save`]: the buffers themselves, not copies. MLX writes into a
/// buffer in place only while nothing else holds it, so what is decoded after goes into a
/// buffer of its own, and this one stays as it was.
struct SavedCache {
    cache: Vec<Option<Cached>>,
    position: usize,
    image_spans: Vec<(usize, usize)>,
}

/// The positions a cache's buffers grow by (as `mlx-lm`'s do).
const STEP: i32 = 256;

/// Gemma 4's text decoder on MLX, with one sequence's cache.
#[derive(Debug)]
pub struct Gemma4Mlx {
    s: Stream,
    /// The root of the width, which scales the token embeddings (in the model's compute dtype).
    embedding_scale: Array,
    fused: Fused,
    layers: Vec<Layer>,
    embedding: Matrix,
    per_layer: Option<PerLayerInputs>,
    norm: Array,
    /// The periods the full layers' keys and queries are rotated by.
    full_periods: Array,
    hidden: i32,
    heads: i32,
    vocabulary: usize,
    window: usize,
    sliding_base: f32,
    eps: f32,
    /// True when `text_config.use_bidirectional_attention == "vision"` (e.g. Gemma 4 12B).
    bidirectional_vision: bool,
    max_positions: usize,
    /// For each layer that computes them, its keys and values. None while the cache is
    /// empty.
    cache: Vec<Option<Cached>>,
    position: usize,
    /// Committed atomic bidirectional vision embedding spans `[start, end)` in `[0, position)`
    /// (populated only when `bidirectional_vision` is true; saved and restored with the cache).
    image_spans: Vec<(usize, usize)>,
    logits: Vec<f32>,
    /// A token decoded before it was asked for: the one this model chose last
    /// ([`CausalLm::decode_choosing`]), which is nearly always the one decoded next.
    ahead: Option<Ahead>,
}

/// `<pad>`.
const PAD: i32 = 0;

/// Inputs as the decoder reads them.
struct Read {
    /// The tokens, `[1, count]`.
    ids: Array,
    /// Where an embedding was given in a token's place (1, else 0: `[1, count, 1]`), and those
    /// embeddings (`[1, count, hidden]`), if any was.
    given: Option<(Array, Array)>,
    /// Contiguous `Input::Embedding` spans `[abs_start, abs_end)` inside this call (populated
    /// only when `bidirectional_vision` is true and at least one embedding is present).
    new_spans: Vec<(usize, usize)>,
}

/// Builds the exact transformers `Gemma4Unified` attention masks (`[count, total]` bool arrays,
/// `true` = attend) for a call at `[start .. start + count)` containing one or more bidirectional
/// vision spans `new_spans`:
/// - full layers: `(k <= q) || same_nonneg_block(q, k)`
/// - sliding layers (`total > window`): `((k <= q) && (k + window > q)) || same_nonneg_block(q, k)`
///
/// Text rows carry sentinel `-1` and are gated by `q_block >= 0`, so text tokens never attend
/// forward to future text tokens.
fn build_vision_masks(
    s: &Stream,
    start: usize,
    count: usize,
    window: usize,
    new_spans: &[(usize, usize)],
) -> barz_mlx::Result<(Array, Option<Array>)> {
    let total = start + count;
    let mut q_blocks = vec![-1i32; count];
    let mut k_blocks = vec![-1i32; total];
    for (idx, &(sp_s, sp_e)) in new_spans.iter().enumerate() {
        let block_id = idx as i32;
        q_blocks[sp_s - start..sp_e - start].fill(block_id);
        k_blocks[sp_s..sp_e].fill(block_id);
    }
    let q_b = Array::from_i32(&q_blocks, &[count as i32, 1]);
    let k_b = Array::from_i32(&k_blocks, &[1, total as i32]);
    let zero = Array::from_i32(&[0], &[1, 1]);
    let q_is_vis = s.greater_equal(&q_b, &zero)?;
    let eq_b = s.logical_and(&s.less_equal(&q_b, &k_b)?, &s.greater_equal(&q_b, &k_b)?)?;
    let same_block = s.logical_and(&q_is_vis, &eq_b)?;

    let query = s.expand_dims(&s.arange(start as i32, total as i32)?, 1)?;
    let key = s.expand_dims(&s.arange(0, total as i32)?, 0)?;
    let causal = s.greater_equal(&query, &key)?;
    // `select(a, a, b)` on bool arrays is `a || b`.
    let full_mask = s.select(&causal, &causal, &same_block)?;
    let sliding_mask = if total > window {
        let past = s.expand_dims(&s.arange(window as i32, (total + window) as i32)?, 0)?;
        let in_window = s.less(&query, &past)?;
        let sliding_causal = s.logical_and(&causal, &in_window)?;
        Some(s.select(&sliding_causal, &sliding_causal, &same_block)?)
    } else {
        None
    };
    Ok((full_mask, sliding_mask))
}

/// Whether `input` is a vision soft-token embedding (which attends bidirectionally inside its
/// image span on models with `use_bidirectional_attention == "vision"`).
fn is_vision_embedding(input: &Input) -> bool {
    match input {
        Input::Embedding(..) => true,
        Input::Token(_) | Input::CausalEmbedding(_) => false,
    }
}

/// Collects maximal contiguous runs of vision `Input::Embedding` in `inputs` as absolute
/// `[start, end)` spans starting at `offset`. Causal audio embeddings (`Input::CausalEmbedding`)
/// are deliberately excluded and attend strictly causally.
fn vision_spans(inputs: &[Input], offset: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i < inputs.len() {
        if is_vision_embedding(&inputs[i]) {
            let s = i;
            while i < inputs.len() && is_vision_embedding(&inputs[i]) {
                i += 1;
            }
            spans.push((offset + s, offset + i));
        } else {
            i += 1;
        }
    }
    spans
}

/// The decoder run over `token` at the position, started on the GPU and not waited for: the
/// logits after it. Its keys and values are in the cache already, past the position, where
/// another token's would be written over them.
#[derive(Debug)]
struct Ahead {
    token: TokenId,
    logits: Array,
}

impl Gemma4Mlx {
    /// The decoder of the model in `dir` (`config.json` and `model.safetensors`): as Google
    /// publishes it on Hugging Face, or as `mlx-lm` converts that, its matrices rounded
    /// already, which is then how they are held ([`Weights::Stored`]).
    pub fn load(dir: &Path, options: Options) -> Result<Self> {
        let config = config(dir)?;
        let text = &config["text_config"];
        let int = |name: &str| {
            text[name]
                .as_i64()
                .ok_or_else(|| invalid(format!("config.json: text_config.{name} is not a number")))
        };
        let float = |value: &serde_json::Value, name: &str| {
            value
                .as_f64()
                .ok_or_else(|| invalid(format!("config.json: {name} is not a number")))
        };
        if text["enable_moe_block"].as_bool() == Some(true) {
            return Err(invalid("a Gemma 4 with experts is not written here"));
        }
        let bidirectional_vision = match &text["use_bidirectional_attention"] {
            serde_json::Value::Null => false,
            serde_json::Value::String(s) if s == "vision" => true,
            other => {
                return Err(invalid(format!(
                    "config.json: unsupported text_config.use_bidirectional_attention {other}"
                )));
            }
        };
        let k_eq_v = text["attention_k_eq_v"].as_bool().unwrap_or(false);
        let hidden = int("hidden_size")? as i32;
        let per_layer_width = text["hidden_size_per_layer_input"].as_i64().unwrap_or(0) as i32;
        if per_layer_width < 0 {
            return Err(invalid("config.json: negative hidden_size_per_layer_input"));
        }
        let layer_count = int("num_hidden_layers")? as usize;
        let shared_layers = text["num_kv_shared_layers"].as_i64().unwrap_or(0);
        if shared_layers < 0 || shared_layers as usize >= layer_count {
            return Err(invalid("config.json: invalid num_kv_shared_layers"));
        }
        let first_shared = layer_count - shared_layers as usize;
        let heads = int("num_attention_heads")? as i32;
        let sliding_kv_heads = int("num_key_value_heads")? as i32;
        let full_kv_heads = match text["num_global_key_value_heads"].as_i64() {
            Some(n) if n > 0 && k_eq_v => n as i32,
            Some(n) if n <= 0 => return Err(invalid("config.json: invalid num_global_key_value_heads")),
            _ => sliding_kv_heads,
        };
        if sliding_kv_heads <= 0 || heads % sliding_kv_heads != 0 || heads % full_kv_heads != 0 {
            return Err(invalid(format!(
                "config.json: heads ({heads}) must be divisible by sliding ({sliding_kv_heads}) and global ({full_kv_heads}) KV heads"
            )));
        }
        let full_head_dim = int("global_head_dim")? as i32;
        let kinds: Vec<bool> = text["layer_types"]
            .as_array()
            .ok_or_else(|| invalid("config.json: text_config.layer_types"))?
            .iter()
            .map(|kind| kind.as_str() == Some("full_attention"))
            .collect();
        if kinds.len() != layer_count {
            return Err(invalid(
                "config.json: layer_types length does not match num_hidden_layers",
            ));
        }
        let rope = &text["rope_parameters"];
        let full_base = float(&rope["full_attention"]["rope_theta"], "the full layers' rope_theta")?;
        let rotated = (full_head_dim as f64
            * float(
                &rope["full_attention"]["partial_rotary_factor"],
                "partial_rotary_factor",
            )?) as i32;
        // The rotated dimensions' periods, then infinite ones: dimensions left as they are.
        let periods: Vec<f32> = (0..full_head_dim / 2)
            .map(|pair| {
                if 2 * pair < rotated {
                    full_base.powf(2.0 * pair as f64 / full_head_dim as f64) as f32
                } else {
                    f32::INFINITY
                }
            })
            .collect();

        let s = Stream::new(options.device);
        // A model `mlx-lm` / our conversion quantized says how it rounded its matrices, and
        // names its arrays its own way; one as published says nothing.
        let stored = &config["quantization"];
        let stored = match (stored["bits"].as_i64(), stored["group_size"].as_i64()) {
            (Some(bits), Some(group_size)) => Some((bits as i32, group_size as i32)),
            _ => None,
        };
        if stored.is_some() && options.weights != Weights::Stored {
            return Err(invalid(
                "the model's matrices are rounded already: they are taken as stored",
            ));
        }
        let arrays = RefCell::new(s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?);
        let prefix = if arrays.borrow().contains_key("language_model.model.embed_tokens.weight") {
            "language_model.model."
        } else {
            "model.language_model."
        };
        let float_type = match options.weights {
            Weights::Float32 => dtype::MLX_FLOAT32,
            Weights::Stored | Weights::Quantized { .. } => dtype::MLX_BFLOAT16,
        };
        let take = |name: &str| -> Result<Array> {
            arrays
                .borrow_mut()
                .remove(&format!("{prefix}{name}"))
                .ok_or_else(|| invalid(format!("model.safetensors has no {prefix}{name}")))
        };
        let vector = |name: &str| -> Result<Array> { s.astype(&take(name)?, float_type).map_err(runtime) };
        // The matrix `name`.weight.
        let matrix = |name: &str| -> Result<Matrix> {
            if let Some((bits, group_size)) = stored {
                return Ok(Matrix::Quantized(Quantized {
                    weights: take(&format!("{name}.weight"))?,
                    scales: take(&format!("{name}.scales"))?,
                    biases: take(&format!("{name}.biases"))?,
                    group_size,
                    bits,
                }));
            }
            let rows = vector(&format!("{name}.weight"))?;
            Ok(match options.weights {
                Weights::Quantized { bits, group_size } => {
                    Matrix::Quantized(s.quantize(&rows, group_size, bits).map_err(runtime)?)
                }
                _ => Matrix::Dense {
                    transposed: s.transpose(&rows, &[1, 0]).map_err(runtime)?,
                    rows,
                },
            })
        };
        let mut layers = Vec::with_capacity(layer_count);
        let mut last_of_kind = [0usize; 2];
        for (index, &full) in kinds.iter().enumerate() {
            let named = |name: &str| vector(&format!("layers.{index}.{name}"));
            let matrix = |name: &str| matrix(&format!("layers.{index}.{name}"));
            let kv_heads = if full { full_kv_heads } else { sliding_kv_heads };
            let own = if index < first_shared {
                last_of_kind[full as usize] = index;
                let v = if full && k_eq_v {
                    None
                } else {
                    Some(matrix("self_attn.v_proj")?)
                };
                Some(KeysAndValues {
                    k: matrix("self_attn.k_proj")?,
                    v,
                    k_norm: named("self_attn.k_norm.weight")?,
                })
            } else {
                None
            };
            let per_layer = if per_layer_width > 0 {
                Some(LayerPerLayer {
                    gate: matrix("per_layer_input_gate")?,
                    projection: matrix("per_layer_projection")?,
                    post_norm: named("post_per_layer_input_norm.weight")?,
                })
            } else {
                None
            };
            let q_norm = named("self_attn.q_norm.weight")?;
            layers.push(Layer {
                full,
                head_dim: q_norm.shape()[0],
                kv_heads,
                source: last_of_kind[full as usize],
                input_norm: named("input_layernorm.weight")?,
                q: matrix("self_attn.q_proj")?,
                q_norm,
                own,
                o: matrix("self_attn.o_proj")?,
                post_attention_norm: named("post_attention_layernorm.weight")?,
                pre_feedforward_norm: named("pre_feedforward_layernorm.weight")?,
                gate: matrix("mlp.gate_proj")?,
                up: matrix("mlp.up_proj")?,
                down: matrix("mlp.down_proj")?,
                post_feedforward_norm: named("post_feedforward_layernorm.weight")?,
                per_layer,
                scalar: named("layer_scalar")?,
            });
        }
        let number = |value: f32| s.astype(&Array::scalar(value), float_type).map_err(runtime);
        let embedding_scale = number((hidden as f32).sqrt())?;
        let per_layer = if per_layer_width > 0 {
            Some(PerLayerInputs {
                width: per_layer_width,
                embedding: matrix("embed_tokens_per_layer")?,
                model_projection: matrix("per_layer_model_projection")?,
                projection_norm: vector("per_layer_projection_norm.weight")?,
                embedding_scale: number((per_layer_width as f32).sqrt())?,
                projection_scale: number((hidden as f32).powf(-0.5))?,
                sum_scale: number(2f32.powf(-0.5))?,
            })
        } else {
            None
        };
        let fused = Fused::new(
            options.device,
            number,
            float(&text["final_logit_softcapping"], "final_logit_softcapping")? as f32,
        )?;
        let model = Gemma4Mlx {
            embedding_scale,
            fused,
            embedding: matrix("embed_tokens")?,
            per_layer,
            norm: vector("norm.weight")?,
            full_periods: Array::from_f32(&periods, &[periods.len() as i32]),
            hidden,
            heads,
            vocabulary: int("vocab_size")? as usize,
            window: int("sliding_window")? as usize,
            sliding_base: float(
                &rope["sliding_attention"]["rope_theta"],
                "the sliding layers' rope_theta",
            )? as f32,
            eps: float(&text["rms_norm_eps"], "rms_norm_eps")? as f32,
            bidirectional_vision,
            max_positions: options.max_positions,
            cache: (0..first_shared).map(|_| None).collect(),
            position: 0,
            image_spans: Vec::new(),
            logits: Vec::new(),
            ahead: None,
            layers,
            s,
        };
        // Read, converted and quantized now, not at the first token.
        barz_mlx::eval(&model.weights()).map_err(runtime)?;
        // What they were made from (the published floats of a quantized matrix, the file's
        // other models) is no longer named by anything; MLX keeps freed memory to use
        // again, which here would be most of the file.
        drop(arrays);
        barz_mlx::clear_cache();
        Ok(model)
    }

    /// Every array of the model's weights.
    fn weights(&self) -> Vec<&Array> {
        let mut all = vec![&self.norm, &self.full_periods, &self.embedding_scale];
        all.extend(self.embedding.arrays());
        if let Some(pl) = &self.per_layer {
            all.extend([
                &pl.projection_norm,
                &pl.embedding_scale,
                &pl.projection_scale,
                &pl.sum_scale,
            ]);
            all.extend(pl.embedding.arrays());
            all.extend(pl.model_projection.arrays());
        }
        for layer in &self.layers {
            all.extend([
                &layer.input_norm,
                &layer.q_norm,
                &layer.post_attention_norm,
                &layer.pre_feedforward_norm,
                &layer.post_feedforward_norm,
                &layer.scalar,
            ]);
            for matrix in [&layer.q, &layer.o, &layer.gate, &layer.up, &layer.down] {
                all.extend(matrix.arrays());
            }
            if let Some(pl) = &layer.per_layer {
                all.push(&pl.post_norm);
                all.extend(pl.gate.arrays());
                all.extend(pl.projection.arrays());
            }
            if let Some(own) = &layer.own {
                all.push(&own.k_norm);
                all.extend(own.k.arrays());
                if let Some(v) = &own.v {
                    all.extend(v.arrays());
                }
            }
        }
        all
    }

    /// `inputs` as the decoder reads them. At an embedding stands `<pad>` as the token, as
    /// transformers has it: the narrow per-layer embedding there is `<pad>`'s.
    ///
    /// When `bidirectional_vision` is true, validates that this call does not split a vision
    /// embedding run across separate calls (refusing a call starting with an embedding when the
    /// cache already ends on an embedding, and refusing `logits` ending on an embedding) before
    /// any cache mutation happens.
    fn read(&self, inputs: &[Input], start: usize, logits: bool) -> Result<Read> {
        let count = inputs.len() as i32;
        let ids: Vec<i32> = inputs.iter().map(|i| i.token().map_or(PAD, |t| t as i32)).collect();
        if let Some(token) = ids.iter().find(|&&t| t as usize >= self.vocabulary) {
            return Err(invalid(format!("token {token} is past the vocabulary")));
        }
        let mut given = None;
        let mut new_spans = Vec::new();
        if inputs.iter().any(|i| match i {
            Input::Token(_) => false,
            Input::Embedding(..) | Input::CausalEmbedding(_) => true,
        }) {
            if self.bidirectional_vision {
                if is_vision_embedding(&inputs[0]) && self.image_spans.last().is_some_and(|&(_, e)| e == start) {
                    return Err(invalid(
                        "cannot split a bidirectional vision image across separate calls: \
                         the cache already ends on an image embedding",
                    ));
                }
                if logits && inputs.last().is_some_and(is_vision_embedding) {
                    return Err(invalid(
                        "cannot compute next-token logits ending inside a bidirectional vision \
                         image embedding span",
                    ));
                }
                new_spans = vision_spans(inputs, start);
            }
            let width = self.hidden as usize;
            let mut rows = vec![0.0; inputs.len() * width];
            let mut there = vec![0; inputs.len()];
            for ((input, row), there) in inputs.iter().zip(rows.chunks_exact_mut(width)).zip(&mut there) {
                match input {
                    Input::Token(_) => {}
                    Input::Embedding(embedding, _) | Input::CausalEmbedding(embedding) => {
                        if embedding.len() != width {
                            return Err(invalid(format!(
                                "an embedding of {} numbers; the model's are {width}",
                                embedding.len()
                            )));
                        }
                        row.copy_from_slice(embedding);
                        *there = 1;
                    }
                }
            }
            given = Some((
                Array::from_i32(&there, &[1, count, 1]),
                Array::from_f32(&rows, &[1, count, self.hidden]),
            ));
        }
        Ok(Read {
            ids: Array::from_i32(&ids, &[1, count]),
            given,
            new_spans,
        })
    }

    /// Appends `inputs` to the cache; the logits after the last of them if `logits`.
    fn run(&mut self, inputs: &[Input], logits: bool) -> Result<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        let (start, count) = (self.position, inputs.len());
        if start + count > self.max_positions {
            return Err(Error::ContextFull {
                needed: start + count,
                max: self.max_positions,
            });
        }
        let read = self.read(inputs, start, logits)?;
        let last = match self.ahead.take() {
            Some(ahead) if logits && *inputs == [Input::Token(ahead.token)] => Some(ahead.logits),
            _ => {
                let (caches, last) = self.forward(&read, start, logits).map_err(runtime)?;
                self.cache = caches.into_iter().map(Some).collect();
                last
            }
        };
        if let Some(last) = last {
            self.logits = self.s.to_f32(&last).map_err(runtime)?;
        } else {
            // A prefill has nothing to read: its keys and values are what must be computed.
            let all: Vec<&Array> = self.cache.iter().flatten().flat_map(|(k, v)| [k, v]).collect();
            barz_mlx::eval(&all).map_err(runtime)?;
        }
        if !read.new_spans.is_empty() {
            self.image_spans.extend_from_slice(&read.new_spans);
        }
        self.position = start + count;
        Ok(())
    }

    /// `cached` with `new` (`[1, kv_heads, count, width]`) written at positions `start..`, grown
    /// first if there is not room. The cache it replaces must be let go before it is
    /// computed, for MLX to write into that and not copy it.
    fn written(&self, cached: Option<&Array>, new: &Array, start: i32) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let shape = new.shape();
        let (kv_heads, count, width) = (shape[1], shape[2], shape[3]);
        let total = start + count;
        let room = cached.map_or(0, |c| c.shape()[2]);
        let cached = if total > room {
            let grown = ((total + STEP - 1) / STEP * STEP)
                .min(self.max_positions as i32)
                .max(total);
            let zeros = s.zeros(&[1, kv_heads, grown - room, width], new.dtype())?;
            match cached {
                Some(cached) => s.concatenate(&[cached, &zeros], 2)?,
                None => zeros,
            }
        } else {
            cached.expect("there is room").clone()
        };
        s.slice_update(cached, new, &[0, 0, start, 0], &[1, kv_heads, total, width])
    }

    /// The decoder over `read` at positions `start..`: every caching layer's keys and values
    /// with these written in, and the last position's logits if asked.
    fn forward(&self, read: &Read, start: usize, logits: bool) -> barz_mlx::Result<(Vec<Cached>, Option<Array>)> {
        let s = &self.s;
        let ids = &read.ids;
        let count = ids.shape()[1];
        let total = start as i32 + count;
        let layer_count = self.layers.len() as i32;

        let mut h = s.multiply(&self.embedding.rows(s, ids)?, &self.embedding_scale)?;
        if let Some((there, rows)) = &read.given {
            // As they are: only a token's embedding is scaled.
            h = s.select(
                &s.astype(there, dtype::MLX_BOOL)?,
                &s.astype(rows, self.embedding_scale.dtype())?,
                &h,
            )?;
        }
        // Optional per-layer inputs (E2B, E4B): each token's own, and a projection of its embedding.
        let per_layer_inputs = if let Some(pl) = &self.per_layer {
            let split = [1, count, layer_count, pl.width];
            let own = s.multiply(&pl.embedding.rows(s, ids)?, &pl.embedding_scale)?;
            let projected = s.multiply(&pl.model_projection.linear(s, &h)?, &pl.projection_scale)?;
            let projected = s.rms_norm(&s.reshape(&projected, &split)?, Some(&pl.projection_norm), self.eps)?;
            Some(s.multiply(&s.add(&projected, &s.reshape(&own, &split)?)?, &pl.sum_scale)?)
        } else {
            None
        };

        // Masks:
        // - Text-only calls (and all E2B/E4B calls where `bidirectional_vision == false`) keep
        //   the exact existing causal / sliding-window fast path untouched.
        // - Calls containing one or more bidirectional vision spans build exact `[count, total]`
        //   full and (when `total > window`) sliding masks matching transformers'
        //   `or_masks(causal_or_sliding, blockwise_overlay)`.
        let window = self.window as i32;
        let vision_masks = if self.bidirectional_vision && !read.new_spans.is_empty() {
            Some(build_vision_masks(
                s,
                start,
                count as usize,
                self.window,
                &read.new_spans,
            )?)
        } else {
            None
        };
        let windowed = if vision_masks.is_none() && total > window && count > 1 {
            let query = s.expand_dims(&s.arange(start as i32, total)?, 1)?;
            let key = s.expand_dims(&s.arange(0, total)?, 0)?;
            let past = s.expand_dims(&s.arange(window, total + window)?, 0)?;
            Some(s.logical_and(&s.greater_equal(&query, &key)?, &s.less(&query, &past)?)?)
        } else {
            None
        };

        let mut caches: Vec<Cached> = Vec::with_capacity(self.cache.len());
        for (index, layer) in self.layers.iter().enumerate() {
            let heads =
                |x: &Array, heads: i32| -> barz_mlx::Result<Array> { s.reshape(x, &[1, count, heads, layer.head_dim]) };
            let by_head = |x: &Array| s.transpose(x, &[0, 2, 1, 3]);
            let rotate = |x: &Array| {
                if layer.full {
                    s.rope(x, layer.head_dim, None, start as i32, Some(&self.full_periods))
                } else {
                    s.rope(x, layer.head_dim, Some(self.sliding_base), start as i32, None)
                }
            };

            let x = s.rms_norm(&h, Some(&layer.input_norm), self.eps)?;
            let q = heads(&layer.q.linear(s, &x)?, self.heads)?;
            let q = rotate(&by_head(&s.rms_norm(&q, Some(&layer.q_norm), self.eps)?)?)?;
            if let Some(own) = &layer.own {
                let k_raw = heads(&own.k.linear(s, &x)?, layer.kv_heads)?;
                let k = rotate(&by_head(&s.rms_norm(&k_raw, Some(&own.k_norm), self.eps)?)?)?;
                let v_raw = match &own.v {
                    Some(v_proj) => heads(&v_proj.linear(s, &x)?, layer.kv_heads)?,
                    None => k_raw,
                };
                let v = by_head(&s.rms_norm(&v_raw, None, self.eps)?)?;
                let cached = self.cache[index].as_ref();
                caches.push((
                    self.written(cached.map(|(keys, _)| keys), &k, start as i32)?,
                    self.written(cached.map(|(_, values)| values), &v, start as i32)?,
                ));
            }
            let (keys, values) = &caches[layer.source];
            // The positions read: for one token in a sliding layer, the last window of them.
            let first = if vision_masks.is_none() && !layer.full && total > window && count == 1 {
                total - window
            } else {
                0
            };
            let read = |x: &Array| s.slice(x, &[0, 0, first, 0], &[1, layer.kv_heads, total, layer.head_dim]);
            let mask = match (&vision_masks, &windowed) {
                (Some((full_mask, sliding_mask)), _) => {
                    if !layer.full
                        && let Some(sm) = sliding_mask
                    {
                        Mask::Array(sm)
                    } else {
                        Mask::Array(full_mask)
                    }
                }
                (None, _) if first > 0 => Mask::All,
                (None, Some(mask)) if !layer.full => Mask::Array(mask),
                (None, _) if count > 1 => Mask::Causal,
                (None, _) => Mask::All,
            };
            let attended = s.attention(&q, &read(keys)?, &read(values)?, 1.0, mask)?;
            let attended = layer.o.linear(s, &s.reshape(&by_head(&attended)?, &[1, count, -1])?)?;
            h = s.add(&h, &s.rms_norm(&attended, Some(&layer.post_attention_norm), self.eps)?)?;

            let x = s.rms_norm(&h, Some(&layer.pre_feedforward_norm), self.eps)?;
            let gated = one(self
                .fused
                .gated
                .call(&[&layer.gate.linear(s, &x)?, &layer.up.linear(s, &x)?])?)?;
            let fed = layer.down.linear(s, &gated)?;
            h = s.add(&h, &s.rms_norm(&fed, Some(&layer.post_feedforward_norm), self.eps)?)?;

            if let (Some(per_layer_all), Some(pl_meta), Some(pl)) =
                (&per_layer_inputs, &self.per_layer, &layer.per_layer)
            {
                let input = s.reshape(
                    &s.slice(
                        per_layer_all,
                        &[0, 0, index as i32, 0],
                        &[1, count, index as i32 + 1, pl_meta.width],
                    )?,
                    &[1, count, pl_meta.width],
                )?;
                let gate = one(self.fused.gated.call(&[&pl.gate.linear(s, &h)?, &input])?)?;
                let gate = pl.projection.linear(s, &gate)?;
                h = s.add(&h, &s.rms_norm(&gate, Some(&pl.post_norm), self.eps)?)?;
            }
            h = s.multiply(&h, &layer.scalar)?;
        }

        let last = if logits {
            let last = s.slice(&h, &[0, count - 1, 0], &[1, count, self.hidden])?;
            let mut normed = s.rms_norm(&last, Some(&self.norm), self.eps)?;
            // Against a rounded embedding, in 32-bit floats from here: 16-bit logits of this
            // size are an eighth apart, and the likeliest tokens tie. (Against one of 16-bit
            // floats that would widen the whole embedding for every token.)
            if matches!(self.embedding, Matrix::Quantized(_)) {
                normed = s.astype(&normed, dtype::MLX_FLOAT32)?;
            }
            let out = self.embedding.linear(s, &normed)?;
            Some(one(self.fused.capped.call(&[&out])?)?)
        } else {
            None
        };
        Ok((caches, last))
    }
}

impl CausalLm for Gemma4Mlx {
    fn max_positions(&self) -> usize {
        self.max_positions
    }

    fn vocab_size(&self) -> usize {
        self.vocabulary
    }

    fn position(&self) -> usize {
        self.position
    }

    fn truncate(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(invalid(format!(
                "truncating to {position}, past the position {}",
                self.position
            )));
        }
        if self.bidirectional_vision
            && let Some(&(s, e)) = self.image_spans.iter().find(|&&(s, e)| s < position && position < e)
        {
            return Err(invalid(format!(
                "cannot truncate to {position}, inside bidirectional vision image span {s}..{e}"
            )));
        }
        self.ahead = None;
        self.position = position;
        self.image_spans.retain(|&(_, e)| e <= position);
        Ok(())
    }

    fn safe_prefix(&self, wanted: &[Input], keep: usize) -> usize {
        let keep = keep.min(self.position).min(wanted.len());
        if !self.bidirectional_vision || keep == 0 {
            return keep;
        }
        // Shorten `keep` to `s` if it falls strictly inside a committed image span `s..e`,
        // or if it lands right at `e` while `wanted[keep]` is still a vision embedding (longer
        // image sharing all leading rows with the cached image). Causal audio embeddings are
        // not in `image_spans` and are freely split or prefix-reused.
        if let Some(&(s, _)) = self.image_spans.iter().find(|&&(s, e)| s < keep && keep < e) {
            return s;
        }
        if keep < wanted.len()
            && is_vision_embedding(&wanted[keep])
            && let Some(&(s, _)) = self.image_spans.iter().find(|&&(_, e)| e == keep)
        {
            return s;
        }
        keep
    }

    fn save(&mut self) -> Result<Option<Saved>> {
        Ok(Some(Saved(Box::new(SavedCache {
            cache: self.cache.clone(),
            position: self.position,
            image_spans: self.image_spans.clone(),
        }))))
    }

    fn restore(&mut self, saved: &Saved) -> Result<()> {
        let saved = saved
            .0
            .downcast_ref::<SavedCache>()
            .filter(|s| s.cache.len() == self.cache.len())
            .ok_or_else(|| invalid("a saved cache that is not this model's"))?;
        self.cache = saved.cache.clone();
        self.position = saved.position;
        self.image_spans = saved.image_spans.clone();
        self.ahead = None;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        self.run(&Input::tokens(tokens), false)
    }

    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        self.decode_input(&Input::Token(token))
    }

    fn prefill_inputs(&mut self, inputs: &[Input]) -> Result<()> {
        self.run(inputs, false)
    }

    fn decode_input(&mut self, input: &Input) -> Result<&[f32]> {
        self.run(std::slice::from_ref(input), true)?;
        Ok(&self.logits)
    }

    /// The token after `token` chosen on the GPU, and the decoder started on it before it
    /// is read back: when it is the token decoded next, as in a generation it is, its
    /// computation has been running since.
    fn decode_choosing(&mut self, token: TokenId, choice: &Choice<'_>) -> Result<TokenId> {
        let start = self.position;
        if start + 1 > self.max_positions {
            return Err(Error::ContextFull {
                needed: start + 1,
                max: self.max_positions,
            });
        }
        if token as usize >= self.vocabulary {
            return Err(invalid(format!("token {token} is past the vocabulary")));
        }
        let logits = match self.ahead.take() {
            Some(ahead) if ahead.token == token => ahead.logits,
            _ => {
                let read = self.read(&[Input::Token(token)], start, true)?;
                let (caches, logits) = self.forward(&read, start, true).map_err(runtime)?;
                self.cache = caches.into_iter().map(Some).collect();
                logits.expect("asked for")
            }
        };
        // Chosen as uint32 before the decoder ahead is started: any operation made after
        // that would wait behind it.
        let next = mlx::chosen(&self.s, &logits, choice).map_err(runtime)?;
        self.position = start + 1;
        // The choice started by itself, before the decoder ahead is: started with it, it
        // is read back only when a good part of that has been handed to the GPU too.
        let mut started: Vec<&Array> = vec![&next];
        started.extend(self.cache.iter().flatten().flat_map(|(k, v)| [k, v]));
        barz_mlx::async_eval(&started).map_err(runtime)?;
        // The decoder over the token chosen, while there is room for it, its keys and values
        // in the cache from now: past the position, they are read only if it is the next.
        let ahead = if self.position < self.max_positions {
            let read = Read {
                ids: self.s.reshape(&next, &[1, 1]).map_err(runtime)?,
                given: None,
                new_spans: Vec::new(),
            };
            let (caches, logits) = self.forward(&read, self.position, true).map_err(runtime)?;
            self.cache = caches.into_iter().map(Some).collect();
            let logits = logits.expect("asked for");
            let mut started: Vec<&Array> = vec![&logits];
            started.extend(self.cache.iter().flatten().flat_map(|(k, v)| [k, v]));
            barz_mlx::async_eval(&started).map_err(runtime)?;
            Some(logits)
        } else {
            None
        };
        let next = next.item_u32().map_err(runtime)?;
        self.ahead = ahead.map(|logits| Ahead { token: next, logits });
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn scalar_oracle(
        start: usize,
        count: usize,
        window: usize,
        new_spans: &[(usize, usize)],
        sliding: bool,
    ) -> Vec<bool> {
        let total = start + count;
        let block_of = |pos: usize| -> i32 {
            for (idx, &(s, e)) in new_spans.iter().enumerate() {
                if pos >= s && pos < e {
                    return idx as i32;
                }
            }
            -1
        };
        let mut out = Vec::with_capacity(count * total);
        for qi in 0..count {
            let q = start + qi;
            let qb = block_of(q);
            for k in 0..total {
                let kb = block_of(k);
                let causal = k <= q;
                let base = if sliding { causal && (k + window > q) } else { causal };
                let same_block = qb >= 0 && qb == kb;
                out.push(base || same_block);
            }
        }
        out
    }

    fn read_bool_mask(s: &Stream, mask: &Array) -> Vec<bool> {
        let f = s.to_f32(&s.astype(mask, dtype::MLX_FLOAT32).unwrap()).unwrap();
        f.into_iter().map(|v| v > 0.5).collect()
    }

    #[test]
    fn vision_masks_match_scalar_oracle_across_nonzero_start_adjacent_images_and_window_boundaries() {
        let s = Stream::new(Device::Cpu);

        // 1. Nonzero start with two adjacent images (delimited by tokens), crossing sliding window 1024:
        //    start = 1018, count = 20 -> total = 1038 (> 1024).
        //    Span 0 = [1020, 1025) (5 rows), Span 1 = [1027, 1032) (5 rows), text at 1018..1020, 1025..1027, 1032..1038.
        let start = 1018usize;
        let count = 20usize;
        let window = 1024usize;
        let spans = vec![(1020, 1025), (1027, 1032)];
        let (full, sliding) = build_vision_masks(&s, start, count, window, &spans).unwrap();
        let sliding = sliding.expect("total > window must produce a sliding mask");

        let full_got = read_bool_mask(&s, &full);
        let full_want = scalar_oracle(start, count, window, &spans, false);
        assert_eq!(full_got, full_want, "full mask mismatch");

        let sliding_got = read_bool_mask(&s, &sliding);
        let sliding_want = scalar_oracle(start, count, window, &spans, true);
        assert_eq!(sliding_got, sliding_want, "sliding mask mismatch");

        let total = start + count;
        let at = |buf: &[bool], q: usize, k: usize| buf[(q - start) * total + k];

        // Exact q-1024 excluded, q-1023 included for a text query q = 1035:
        assert!(!at(&sliding_got, 1035, 1035 - 1024), "q-1024 must be masked out");
        assert!(at(&sliding_got, 1035, 1035 - 1023), "q-1023 must be visible");
        // Text rows (-1 sentinel) must NEVER see future text tokens!
        assert!(!at(&full_got, 1018, 1019), "text must stay strictly causal (full)");
        assert!(
            !at(&sliding_got, 1018, 1019),
            "text must stay strictly causal (sliding)"
        );
        assert!(
            !at(&full_got, 1025, 1026),
            "inter-image delimiter text must stay causal"
        );
        assert!(!at(&full_got, 1032, 1033), "post-image text must stay causal");
        // Bidirectional inside each image span, NEVER forward across two adjacent images:
        assert!(at(&full_got, 1020, 1024) && at(&sliding_got, 1020, 1024));
        assert!(at(&full_got, 1027, 1031) && at(&sliding_got, 1027, 1031));
        assert!(!at(&full_got, 1024, 1027), "image 0 must not see future image 1");
        assert!(at(&full_got, 1027, 1024), "image 1 sees past image 0 causally");
    }

    #[test]
    fn vision_mask_same_block_overrides_sliding_window_beyond_1024() {
        // Synthetic 1120-token image block (budget 1120 > sliding_window 1024) starting at
        // offset 10 (after 10 text tokens), with 4 trailing text tokens:
        // Transformers' `or_masks(sliding_window_causal, blockwise_overlay)` lets the image's
        // first token attend to its last token (distance 1119 >= 1024) and its last token attend
        // to its first token, while still evicting earlier text key k = 0 when q = 1024.
        let s = Stream::new(Device::Cpu);
        let start = 10usize;
        let img_len = 1120usize;
        let count = img_len + 4;
        let window = 1024usize;
        let spans = vec![(start, start + img_len)];
        let (full, sliding) = build_vision_masks(&s, start, count, window, &spans).unwrap();
        let sliding = sliding.expect("total > window");

        let full_got = read_bool_mask(&s, &full);
        let sliding_got = read_bool_mask(&s, &sliding);
        assert_eq!(full_got, scalar_oracle(start, count, window, &spans, false));
        assert_eq!(sliding_got, scalar_oracle(start, count, window, &spans, true));

        let total = start + count;
        let at = |buf: &[bool], q: usize, k: usize| buf[(q - start) * total + k];

        // Inside the 1120-token block: bidirectional across distance 1119 > 1024!
        assert!(at(&sliding_got, start, start + img_len - 1));
        assert!(at(&sliding_got, start + img_len - 1, start));
        // Earlier text key k = 0 is OUTSIDE the block -> evicted once q >= 1024!
        assert!(at(&sliding_got, 1023, 0), "k=0 in window at q=1023");
        assert!(!at(&sliding_got, 1024, 0), "k=0 evicted at q=1024 even for image query");
        // Trailing text token q = start + img_len = 1130 has block = -1 -> image's earliest
        // tokens k <= 1130 - 1024 = 106 are evicted on sliding layers, kept on full layers!
        let q_text = start + img_len;
        assert!(!at(&sliding_got, q_text, q_text - 1024));
        assert!(at(&sliding_got, q_text, q_text - 1023));
        assert!(at(&full_got, q_text, start));
    }

    #[test]
    fn vision_spans_ignores_causal_audio_embeddings_adjacent_to_image() {
        let vis = Input::Embedding(Arc::from([1.0f32]), None);
        let aud = Input::CausalEmbedding(Arc::from([2.0f32]));
        let mixed = vec![
            Input::Token(2),
            vis.clone(),
            vis.clone(),
            aud.clone(),
            aud.clone(),
            Input::Token(5),
            aud,
            vis,
        ];
        // Only vision `Input::Embedding` runs form spans; causal audio rows never merge with
        // an adjacent image or start a bidirectional span of their own.
        assert_eq!(vision_spans(&mixed, 10), vec![(11, 13), (17, 18)]);
    }
}
