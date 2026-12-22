//! Gemma 4 on MLX: its text decoder here, its vision models in [`vision`]. Both are written out: MLX has no file of a compiled graph as a
//! LiteRT-LM bundle is, so the architecture is this code and the model is its weights, the
//! safetensors Google publishes. It follows `mlx-lm`'s `gemma4_text.py` and transformers'
//! `Gemma4TextModel`, for the models with per-layer inputs and no experts (E2B, E4B).
//!
//! The decoder, for a run of new tokens at positions `P..`:
//!
//! - the tokens' embeddings, scaled by the root of the width;
//! - a second, narrow embedding of each token for every layer (the per-layer inputs), added
//!   to a projection of the first and normalized;
//! - the layers. Each: attention, a gated feed-forward, then the layer's per-layer input
//!   gated in, each with a residual and RMS norms around it, and a learned scalar at the
//!   end. Every fifth layer attends to everything before (keys of 512, a quarter of them
//!   rotated by position); the others to the last 512 positions;
//! - only the first layers compute keys and values (15 of E2B's 35). A later layer reads
//!   those of the last earlier layer of its own kind, so those are all the cache there is;
//! - the last position's output, normalized, against the token embeddings again (they are
//!   tied), and the logits capped softly at 30.
//!
//! The cache keeps every position's keys and values, whole: a sliding layer reads the last
//! 512 of them. Each layer's are in one buffer, grown 256 positions at a time, and a token's
//! are written into it in place. What is past the position is room, so the cache is cut back
//! to any position ([`CausalLm::truncate`]) by moving the position.

pub mod vision;

use crate::causal_lm::{CausalLm, Choice, Error, Input, Result, Saved};
use crate::constraint::Allowed;
use crate::sampler::Sampler;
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
    v: Matrix,
    k_norm: Array,
}

#[derive(Debug)]
struct Layer {
    /// Attends to every earlier position, where the others attend to the last `window`.
    full: bool,
    head_dim: i32,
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
    per_layer_gate: Matrix,
    per_layer_projection: Matrix,
    post_per_layer_norm: Array,
    scalar: Array,
}

/// The numbers the decoder multiplies by, each an array in the type the arithmetic is done
/// in (so that it widens nothing), made once: made where it is used, each would be an
/// operation of its own on the GPU for every token.
#[derive(Debug)]
struct Numbers {
    /// The root of the width, which scales the embeddings.
    embedding: Array,
    /// The root of the per-layer width, which scales the per-layer embeddings.
    per_layer_embedding: Array,
    /// One over the root of the width, which scales the embeddings' projection.
    projection: Array,
    /// One over the root of two, which scales the sum of the two per-layer inputs.
    per_layer_sum: Array,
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

/// A layer's keys and values, each `[1, 1, room, head_dim]`: the sequence's up to the
/// position, and past it room, of zeros or of keys no longer read (cut back, or of a token
/// decoded ahead and not the next).
type Cached = (Array, Array);

/// A cache kept by [`CausalLm::save`]: the buffers themselves, not copies. MLX writes into a
/// buffer in place only while nothing else holds it, so what is decoded after goes into a
/// buffer of its own, and this one stays as it was.
struct SavedCache {
    cache: Vec<Option<Cached>>,
    position: usize,
}

/// The positions a cache's buffers grow by (as `mlx-lm`'s do).
const STEP: i32 = 256;

/// Gemma 4's text decoder on MLX, with one sequence's cache.
#[derive(Debug)]
pub struct Gemma4Mlx {
    s: Stream,
    numbers: Numbers,
    fused: Fused,
    layers: Vec<Layer>,
    embedding: Matrix,
    per_layer_embedding: Matrix,
    per_layer_model_projection: Matrix,
    per_layer_projection_norm: Array,
    norm: Array,
    /// The periods the full layers' keys and queries are rotated by.
    full_periods: Array,
    hidden: i32,
    per_layer: i32,
    heads: i32,
    vocabulary: usize,
    window: usize,
    sliding_base: f32,
    eps: f32,
    max_positions: usize,
    /// For each layer that computes them, its keys and values. None while the cache is
    /// empty.
    cache: Vec<Option<Cached>>,
    position: usize,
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
        if text["enable_moe_block"].as_bool() == Some(true) || text["attention_k_eq_v"].as_bool() == Some(true) {
            return Err(invalid(
                "a Gemma 4 with experts or shared keys and values is not written here",
            ));
        }
        let hidden = int("hidden_size")? as i32;
        let per_layer = int("hidden_size_per_layer_input")? as i32;
        let layer_count = int("num_hidden_layers")? as usize;
        let first_shared = layer_count - int("num_kv_shared_layers")? as usize;
        let full_head_dim = int("global_head_dim")? as i32;
        let kinds: Vec<bool> = text["layer_types"]
            .as_array()
            .ok_or_else(|| invalid("config.json: text_config.layer_types"))?
            .iter()
            .map(|kind| kind.as_str() == Some("full_attention"))
            .collect();
        if kinds.len() != layer_count || per_layer == 0 || first_shared == 0 {
            return Err(invalid(
                "config.json: not a Gemma 4 with per-layer inputs and shared keys",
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
        // A model `mlx-lm` converted says how it rounded its matrices, and names its arrays
        // its own way; one as published says nothing.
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
        let prefix = if stored.is_some() {
            "language_model.model."
        } else {
            "model.language_model."
        };
        let arrays = RefCell::new(s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?);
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
            let own = if index < first_shared {
                last_of_kind[full as usize] = index;
                Some(KeysAndValues {
                    k: matrix("self_attn.k_proj")?,
                    v: matrix("self_attn.v_proj")?,
                    k_norm: named("self_attn.k_norm.weight")?,
                })
            } else {
                None
            };
            let q_norm = named("self_attn.q_norm.weight")?;
            layers.push(Layer {
                full,
                head_dim: q_norm.shape()[0],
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
                per_layer_gate: matrix("per_layer_input_gate")?,
                per_layer_projection: matrix("per_layer_projection")?,
                post_per_layer_norm: named("post_per_layer_input_norm.weight")?,
                scalar: named("layer_scalar")?,
            });
        }
        let number = |value: f32| s.astype(&Array::scalar(value), float_type).map_err(runtime);
        let numbers = Numbers {
            embedding: number((hidden as f32).sqrt())?,
            per_layer_embedding: number((per_layer as f32).sqrt())?,
            projection: number((hidden as f32).powf(-0.5))?,
            per_layer_sum: number(2f32.powf(-0.5))?,
        };
        let fused = Fused::new(
            options.device,
            number,
            float(&text["final_logit_softcapping"], "final_logit_softcapping")? as f32,
        )?;
        let model = Gemma4Mlx {
            numbers,
            fused,
            embedding: matrix("embed_tokens")?,
            per_layer_embedding: matrix("embed_tokens_per_layer")?,
            per_layer_model_projection: matrix("per_layer_model_projection")?,
            per_layer_projection_norm: vector("per_layer_projection_norm.weight")?,
            norm: vector("norm.weight")?,
            full_periods: Array::from_f32(&periods, &[periods.len() as i32]),
            hidden,
            per_layer,
            heads: int("num_attention_heads")? as i32,
            vocabulary: int("vocab_size")? as usize,
            window: int("sliding_window")? as usize,
            sliding_base: float(
                &rope["sliding_attention"]["rope_theta"],
                "the sliding layers' rope_theta",
            )? as f32,
            eps: float(&text["rms_norm_eps"], "rms_norm_eps")? as f32,
            max_positions: options.max_positions,
            cache: (0..first_shared).map(|_| None).collect(),
            position: 0,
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
        let n = &self.numbers;
        let mut all = vec![
            &self.per_layer_projection_norm,
            &self.norm,
            &self.full_periods,
            &n.embedding,
            &n.per_layer_embedding,
            &n.projection,
            &n.per_layer_sum,
        ];
        for matrix in [
            &self.embedding,
            &self.per_layer_embedding,
            &self.per_layer_model_projection,
        ] {
            all.extend(matrix.arrays());
        }
        for layer in &self.layers {
            all.extend([
                &layer.input_norm,
                &layer.q_norm,
                &layer.post_attention_norm,
                &layer.pre_feedforward_norm,
                &layer.post_feedforward_norm,
                &layer.post_per_layer_norm,
                &layer.scalar,
            ]);
            for matrix in [
                &layer.q,
                &layer.o,
                &layer.gate,
                &layer.up,
                &layer.down,
                &layer.per_layer_gate,
                &layer.per_layer_projection,
            ] {
                all.extend(matrix.arrays());
            }
            if let Some(own) = &layer.own {
                all.push(&own.k_norm);
                all.extend(own.k.arrays());
                all.extend(own.v.arrays());
            }
        }
        all
    }

    /// `inputs` as the decoder reads them. At an embedding stands `<pad>` as the token, as
    /// transformers has it: the narrow per-layer embedding there is `<pad>`'s.
    fn read(&self, inputs: &[Input]) -> Result<Read> {
        let count = inputs.len() as i32;
        let ids: Vec<i32> = inputs.iter().map(|i| i.token().map_or(PAD, |t| t as i32)).collect();
        if let Some(token) = ids.iter().find(|&&t| t as usize >= self.vocabulary) {
            return Err(invalid(format!("token {token} is past the vocabulary")));
        }
        let mut given = None;
        if inputs.iter().any(|i| i.token().is_none()) {
            let width = self.hidden as usize;
            let mut rows = vec![0.0; inputs.len() * width];
            let mut there = vec![0; inputs.len()];
            for ((input, row), there) in inputs.iter().zip(rows.chunks_exact_mut(width)).zip(&mut there) {
                if let Input::Embedding(embedding, _) = input {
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
            given = Some((
                Array::from_i32(&there, &[1, count, 1]),
                Array::from_f32(&rows, &[1, count, self.hidden]),
            ));
        }
        Ok(Read {
            ids: Array::from_i32(&ids, &[1, count]),
            given,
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
        let read = self.read(inputs)?;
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
        self.position = start + count;
        Ok(())
    }

    /// The token `choice` chooses from `logits` (`[1, 1, vocabulary]`), as an array not yet
    /// computed: `Choice::of` in MLX's operations, in 32-bit floats.
    fn chosen(&self, logits: &Array, choice: &Choice<'_>) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let logits = s.astype(&s.reshape(logits, &[-1])?, dtype::MLX_FLOAT32)?;
        let ids = |tokens: &[TokenId]| {
            // In id order, so equals resolve to the lowest id.
            let mut ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            ids.sort_unstable();
            Array::from_i32(&ids, &[ids.len() as i32])
        };
        match choice.allowed {
            Allowed::Any => self.picked(&logits, choice),
            Allowed::Only([only]) => Ok(Array::from_i32(&[*only as i32], &[])),
            Allowed::Only(allowed) => {
                let allowed = ids(allowed);
                let among = self.picked(&s.take(&logits, &allowed, 0)?, choice)?;
                s.take(&allowed, &among, 0)
            }
            Allowed::AllBut([]) => self.picked(&logits, choice),
            Allowed::AllBut(banned) => {
                let never = Array::from_f32(&vec![f32::NEG_INFINITY; banned.len()], &[banned.len() as i32]);
                self.picked(&s.put(&logits, &ids(banned), &never, 0)?, choice)
            }
        }
    }

    /// The index `choice`'s sampler picks among `logits`, a vector of 32-bit floats.
    fn picked(&self, logits: &Array, choice: &Choice<'_>) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let (temperature, top_k, top_p) = match *choice.sampler {
            Sampler::Random {
                temperature,
                top_k,
                top_p,
                ..
            } if temperature > 0.0 => (temperature, top_k, top_p),
            _ => return s.argmax(logits, 0),
        };
        // The `top_k` largest, if there are more than that, then all of them from the
        // largest down.
        let count = logits.shape()[0];
        let (among, logits) = if top_k > 0 && (top_k as i32) < count {
            let largest = s.argpartition(&s.negative(logits)?, top_k as i32 - 1, 0)?;
            let largest = s.slice(&largest, &[0], &[top_k as i32])?;
            let logits = s.take(logits, &largest, 0)?;
            (Some(largest), logits)
        } else {
            (None, logits.clone())
        };
        let order = s.argsort(&s.negative(&logits)?, 0)?;
        let sorted = s.take(&logits, &order, 0)?;
        let probabilities = s.softmax(&s.divide(&sorted, &Array::scalar(temperature))?, 0)?;
        // The fewest whose probability reaches `top_p`: those before which it had not.
        let reached = s.cumsum(&probabilities)?;
        let kept = s.less(&s.subtract(&reached, &probabilities)?, &Array::scalar(top_p))?;
        let zero = Array::scalar(0.0);
        let mass = s.sum(&s.select(&kept, &probabilities, &zero)?)?;
        // The first of them the draw, scaled to their probability, falls short of.
        let target = s.multiply(&Array::scalar(choice.draw as f32), &mass)?;
        let count_of = |condition: &Array| s.sum(&s.astype(condition, dtype::MLX_INT32)?);
        let passed = count_of(&s.logical_and(&kept, &s.less_equal(&reached, &target)?)?)?;
        let last = s.subtract(&count_of(&kept)?, &Array::from_i32(&[1], &[]))?;
        let position = s.take(&order, &s.minimum(&passed, &last)?, 0)?;
        match among {
            Some(among) => s.take(&among, &position, 0),
            None => Ok(position),
        }
    }

    /// `cached` with `new` (`[1, 1, count, width]`) written at positions `start..`, grown
    /// first if there is not room. The cache it replaces must be let go before it is
    /// computed, for MLX to write into that and not copy it.
    fn written(&self, cached: Option<&Array>, new: &Array, start: i32) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let shape = new.shape();
        let (count, width) = (shape[2], shape[3]);
        let total = start + count;
        let room = cached.map_or(0, |c| c.shape()[2]);
        let cached = if total > room {
            let grown = ((total + STEP - 1) / STEP * STEP)
                .min(self.max_positions as i32)
                .max(total);
            let zeros = s.zeros(&[1, 1, grown - room, width], new.dtype())?;
            match cached {
                Some(cached) => s.concatenate(&[cached, &zeros], 2)?,
                None => zeros,
            }
        } else {
            cached.expect("there is room").clone()
        };
        s.slice_update(cached, new, &[0, 0, start, 0], &[1, 1, total, width])
    }

    /// The decoder over `read` at positions `start..`: every caching layer's keys and values
    /// with these written in, and the last position's logits if asked.
    fn forward(&self, read: &Read, start: usize, logits: bool) -> barz_mlx::Result<(Vec<Cached>, Option<Array>)> {
        let s = &self.s;
        let ids = &read.ids;
        let count = ids.shape()[1];
        let total = start as i32 + count;
        let layer_count = self.layers.len() as i32;

        let mut h = s.multiply(&self.embedding.rows(s, ids)?, &self.numbers.embedding)?;
        if let Some((there, rows)) = &read.given {
            // As they are: only a token's embedding is scaled.
            h = s.select(
                &s.astype(there, dtype::MLX_BOOL)?,
                &s.astype(rows, self.numbers.embedding.dtype())?,
                &h,
            )?;
        }
        // The per-layer inputs: each token's own, and a projection of its embedding.
        let split = [1, count, layer_count, self.per_layer];
        let own = s.multiply(
            &self.per_layer_embedding.rows(s, ids)?,
            &self.numbers.per_layer_embedding,
        )?;
        let projected = s.multiply(
            &self.per_layer_model_projection.linear(s, &h)?,
            &self.numbers.projection,
        )?;
        let projected = s.rms_norm(
            &s.reshape(&projected, &split)?,
            Some(&self.per_layer_projection_norm),
            self.eps,
        )?;
        let per_layer = s.multiply(
            &s.add(&projected, &s.reshape(&own, &split)?)?,
            &self.numbers.per_layer_sum,
        )?;

        // What a sliding layer may read once there is more than a window: the last window
        // of positions for one new token, and for several a mask of each one's own window.
        let window = self.window as i32;
        let windowed = if total > window && count > 1 {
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
                let k = heads(&own.k.linear(s, &x)?, 1)?;
                let k = rotate(&by_head(&s.rms_norm(&k, Some(&own.k_norm), self.eps)?)?)?;
                let v = by_head(&s.rms_norm(&heads(&own.v.linear(s, &x)?, 1)?, None, self.eps)?)?;
                let cached = self.cache[index].as_ref();
                caches.push((
                    self.written(cached.map(|(keys, _)| keys), &k, start as i32)?,
                    self.written(cached.map(|(_, values)| values), &v, start as i32)?,
                ));
            }
            let (keys, values) = &caches[layer.source];
            // The positions read: for one token in a sliding layer, the last window of them.
            let first = if !layer.full && total > window && count == 1 {
                total - window
            } else {
                0
            };
            let read = |x: &Array| s.slice(x, &[0, 0, first, 0], &[1, 1, total, layer.head_dim]);
            let mask = match &windowed {
                _ if first > 0 => Mask::All,
                Some(mask) if !layer.full => Mask::Array(mask),
                _ if count > 1 => Mask::Causal,
                _ => Mask::All,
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

            let input = s.reshape(
                &s.slice(
                    &per_layer,
                    &[0, 0, index as i32, 0],
                    &[1, count, index as i32 + 1, self.per_layer],
                )?,
                &[1, count, self.per_layer],
            )?;
            let gate = one(self.fused.gated.call(&[&layer.per_layer_gate.linear(s, &h)?, &input])?)?;
            let gate = layer.per_layer_projection.linear(s, &gate)?;
            h = s.add(&h, &s.rms_norm(&gate, Some(&layer.post_per_layer_norm), self.eps)?)?;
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
        self.ahead = None;
        self.position = position;
        Ok(())
    }

    fn save(&mut self) -> Result<Option<Saved>> {
        Ok(Some(Saved(Box::new(SavedCache {
            cache: self.cache.clone(),
            position: self.position,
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
                let read = self.read(&[Input::Token(token)])?;
                let (caches, logits) = self.forward(&read, start, true).map_err(runtime)?;
                self.cache = caches.into_iter().map(Some).collect();
                logits.expect("asked for")
            }
        };
        // As the integers it is read back in, now: an operation made after the decoder
        // ahead is started would wait behind it.
        let next = self.chosen(&logits, choice).map_err(runtime)?;
        let next = self.s.astype(&next, dtype::MLX_UINT32).map_err(runtime)?;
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
