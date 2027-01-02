//! Qwen4 on MLX: its text decoder, written out over MLX's operations as Gemma 4's is
//! ([`crate::models::gemma4::mlx`]), from the weights Alibaba publishes. It follows
//! transformers' `Qwen4MoeTextModel` (transformers 5.27), which is what its float reference
//! is computed by (`nix/testdata/hf_qwen4_reference.py`).
//!
//! The decoder, for a run of new tokens at positions `P..`:
//!
//! - each token's embedding, repeated into four residual streams side by side (the
//!   hyper-connections: the decoder carries `4 × 2048` numbers a position, not 2048);
//! - the layers. Each mixes the streams into one input (weights computed from them, after a
//!   grouped RMS norm), runs its attention on it, and adds the output back into each stream
//!   by a weight of its own; then the same around a mixture of experts. Three layers in four
//!   attend linearly: a gated delta rule, whose state is a matrix a head, after a short
//!   causal convolution. Every fourth attends to the positions before it (keys of 256, a
//!   quarter rotated), its output gated;
//! - before the second layer, a per-layer embedding (PLE): each token's last two and three
//!   tokens hashed into sixteen rows of a table of 160 million, which gate a value into each
//!   stream, with a dilated causal convolution over them;
//! - the streams mixed one last time, and that against the output embedding.
//!
//! Each mixture of experts routes a token to 8 of 256 by a softmax, their weights
//! renormalized, beside an expert every token has, gated.
//!
//! The PLE's table (41 GB as published) is not put on the GPU: it is read where the file
//! lies, mapped into memory, only at the rows the tokens hash to.
//!
//! The full layers attend to the positions an indexer of their own selects. It takes the
//! positions in groups of 4, each with one compressed key (the mean of its positions' keys);
//! a token attends to the 512 complete groups that score highest against its queries, and to
//! its own unfinished group. Up to 2051 positions that is every position before.
//!
//! An image's embeddings ([`vision`]) stand where tokens would, and are rotated by their row
//! and column in it, not by their place in the sequence; what follows goes on from the
//! image's longer side. All else counts positions as they come: the cache, the groups, and
//! which of them are selected.
//!
//! The cache is each full layer's keys and values, with its indexer's compressed keys and the
//! keys of the group not finished; each linear layer's state and the last three positions
//! before its convolution; and the PLE's last positions and tokens. The
//! linear layers' state is overwritten by every token, so the cache is not cut back
//! ([`CausalLm::rewindable`]): it is saved whole and put back ([`CausalLm::save`]).

pub mod vision;

use crate::causal_lm::{CausalLm, Choice, Error, Input, Place, Result, Saved};
use crate::models::mlx;
use crate::tokenizer::TokenId;
pub use barz_mlx::Device;
use barz_mlx::{Array, Dtype, Kernel, Mask, Quantized, Stream, Template, dtype};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

/// How the weights are held, and what the arithmetic is done in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Weights {
    /// As published, 16-bit floats (bfloat16), and the arithmetic in them.
    Stored,
    /// As published, each widened to 32-bit floats where it is used, and the arithmetic in
    /// those: what the float reference computes (widened whole, the model would be 227 GB).
    /// On the M5 only with `MLX_ENABLE_TF32=0` set before MLX is first used: MLX otherwise
    /// multiplies matrices of 32-bit floats in fewer bits.
    Float32,
    /// The matrices rounded by MLX to `bits` bits in groups of `group_size`, the rest as
    /// published.
    Quantized { bits: i32, group_size: i32 },
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub device: Device,
    pub weights: Weights,
    /// The positions the cache may hold: at most those the model was made for
    /// (`max_position_embeddings`, 1,048,576).
    pub max_positions: usize,
}

/// The most tokens run at once: a longer prefill is run in parts, whose attention's masks
/// and scores, of a size of this times the positions held, stay small.
const RUN_AT_ONCE: usize = 2048;

/// The JSON file `name` of the model in `dir`.
fn json(dir: &Path, name: &str) -> Result<serde_json::Value> {
    let bytes = std::fs::read(dir.join(name)).map_err(|e| invalid(format!("{name}: {e}")))?;
    serde_json::from_slice(&bytes).map_err(|e| invalid(format!("{name}: {e}")))
}

fn runtime(error: barz_mlx::Error) -> Error {
    Error::Runtime(Box::new(error))
}

fn invalid(what: impl Into<String>) -> Error {
    Error::Invalid(what.into())
}

/// A matrix, `[out, in]`: a linear layer without a bias, or an embedding whose rows are its
/// outputs.
#[derive(Debug)]
enum Matrix {
    Dense(Array),
    Quantized(Quantized),
}

/// Several matrices of one shape, `[count, out, in]`: the experts' layers.
#[derive(Debug)]
enum Matrices {
    Dense(Array),
    Quantized(Quantized),
}

/// The type the arithmetic is done in, and whether weights are widened to it where used.
#[derive(Debug, Clone, Copy)]
struct Arithmetic {
    float: Dtype,
    widen: bool,
}

impl Arithmetic {
    /// `weight` in the type of the arithmetic.
    fn of(&self, s: &Stream, weight: &Array) -> barz_mlx::Result<Array> {
        if self.widen {
            s.astype(weight, self.float)
        } else {
            Ok(weight.clone())
        }
    }
}

impl Matrix {
    fn linear(&self, s: &Stream, a: Arithmetic, x: &Array) -> barz_mlx::Result<Array> {
        match self {
            Matrix::Dense(rows) => s.matmul(x, &s.transpose(&a.of(s, rows)?, &[1, 0])?),
            Matrix::Quantized(q) => s.quantized_linear(x, q),
        }
    }

    /// The rows `ids` name: an embedding's lookup.
    fn rows(&self, s: &Stream, a: Arithmetic, ids: &Array) -> barz_mlx::Result<Array> {
        match self {
            Matrix::Dense(rows) => a.of(s, &s.take(rows, ids, 0)?),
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
            Matrix::Dense(rows) => vec![rows],
            Matrix::Quantized(q) => vec![&q.weights, &q.scales, &q.biases],
        }
    }
}

impl Matrices {
    /// `x` (`[..., 1, 1, in]`) through the matrices `indices` (`[..., k]`) names, each a
    /// linear layer: `[..., k, 1, out]`.
    fn linear(&self, s: &Stream, a: Arithmetic, x: &Array, indices: &Array) -> barz_mlx::Result<Array> {
        match self {
            // Widened, the matrices chosen alone when they are fewer than all: all 256 of a
            // layer are 3 GB in 32-bit floats.
            Matrices::Dense(all) if a.widen && indices.shape().iter().product::<i32>() < all.shape()[0] => {
                let shape = indices.shape();
                let (count, k) = (shape[0], shape[1]);
                let chosen = a.of(s, &s.take(all, &s.reshape(indices, &[count * k])?, 0)?)?;
                let [_, out, inner] = <[i32; 3]>::try_from(chosen.shape()).expect("matrices");
                let chosen = s.reshape(&chosen, &[count, k, out, inner])?;
                s.matmul(x, &s.transpose(&chosen, &[0, 1, 3, 2])?)
            }
            Matrices::Dense(all) => s.gather_mm(x, &s.transpose(&a.of(s, all)?, &[0, 2, 1])?, indices, false),
            Matrices::Quantized(q) => s.gather_quantized_linear(x, q, indices, false),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        match self {
            Matrices::Dense(all) => vec![all],
            Matrices::Quantized(q) => vec![&q.weights, &q.scales, &q.biases],
        }
    }
}

/// The weights of a mixing of the residual streams into a layer's input (transformers'
/// `Qwen4MoeTextGatedResidual`).
#[derive(Debug)]
struct Mixing {
    /// One plus the grouped RMS norm's weight, `[streams, hidden]`.
    norm: Array,
    down: Matrix,
    up: Matrix,
    /// How the output is added back into each stream; none for the last mixing.
    inject: Option<Matrix>,
}

/// A layer that attends linearly (transformers' `Qwen4MoeTextGatedDeltaNet`).
#[derive(Debug)]
struct Linear {
    qkv: Matrix,
    z: Matrix,
    b: Matrix,
    a: Matrix,
    /// The convolution's weights, `[kernel, channels]`.
    conv: Array,
    /// `-exp(A_log)`, in 32-bit floats.
    decay: Array,
    dt_bias: Array,
    norm: Array,
    out: Matrix,
}

/// What selects the positions a full layer attends to (transformers'
/// `Qwen4MoeTextQSAIndexer`).
#[derive(Debug)]
struct Indexer {
    /// The queries' heads, then the one head of keys.
    qk: Matrix,
    q_norm: Array,
    k_norm: Array,
}

/// A layer that attends to the positions its indexer selects (transformers'
/// `Qwen4MoeTextAttention`).
#[derive(Debug)]
struct Full {
    indexer: Indexer,
    q: Matrix,
    q_norm: Array,
    k: Matrix,
    k_norm: Array,
    v: Matrix,
    o: Matrix,
}

#[derive(Debug)]
enum Attention {
    Linear(Linear),
    Full(Full),
}

#[derive(Debug)]
struct Experts {
    router: Matrix,
    /// `[experts, 2 × width, hidden]`: each expert's gate, then its up projection.
    gate_up: Matrices,
    down: Matrices,
    shared_gate: Matrix,
    shared_up: Matrix,
    shared_down: Matrix,
    shared_expert_gate: Matrix,
}

/// The per-layer embedding (transformers' `Qwen4MoeTextPLELayer`).
#[derive(Debug)]
struct Ple {
    table: Table,
    key: Matrix,
    value: Matrix,
    norm_key: Array,
    norm_query: Array,
    norm_conv: Array,
    /// The convolution's weights, `[kernel, channels]`.
    conv: Array,
}

#[derive(Debug)]
struct Layer {
    attention: Attention,
    experts: Experts,
    ple: Option<Ple>,
    attention_mixing: Mixing,
    experts_mixing: Mixing,
}

/// The PLE's table, read from the files it is in, mapped into memory: a row is read when a
/// token hashes to it.
#[derive(Debug)]
struct Table {
    /// Its parts in order (the checkpoint's `shard_0`, `shard_1`...), each a file mapped
    /// and where in it the part's rows start.
    parts: Vec<(std::sync::Arc<memmap2::Mmap>, usize)>,
    rows_per_part: usize,
    width: usize,
    /// The hashing's constants: a multiplier for each of the last tokens, and each head's
    /// number of rows and first row.
    multipliers: Vec<i64>,
    heads: Vec<(i64, i64)>,
    heads_per_ngram: usize,
    eos: i64,
}

impl Table {
    /// The rows of `tokens`, each with the two tokens before it (`before`, the last two
    /// before these, at first end-of-text), as transformers' `Qwen4MoeTextNGramEmbedding`
    /// hashes them: `[tokens, heads × width]` as 32-bit floats. A token's own run of tokens
    /// starts after an end-of-text: one before it counts as end-of-text too.
    fn rows(&self, before: [i64; 2], tokens: &[i64]) -> Vec<f32> {
        let mut out = Vec::with_capacity(tokens.len() * self.heads.len() * self.width);
        let [mut second, mut first] = before;
        for &token in tokens {
            // The tokens one and two back, end-of-text where the run of tokens breaks.
            let one = first;
            let two = if first == self.eos || second == self.eos {
                self.eos
            } else {
                second
            };
            let shifted = [token, one, two];
            for (head, &(size, offset)) in self.heads.iter().enumerate() {
                let n = head / self.heads_per_ngram + 2;
                let mut mixed = shifted[0].wrapping_mul(self.multipliers[0]);
                for (position, &t) in shifted.iter().enumerate().take(n).skip(1) {
                    mixed ^= t.wrapping_mul(self.multipliers[position]);
                }
                let row = (mixed.rem_euclid(size) + offset) as usize;
                self.row(row, &mut out);
            }
            second = first;
            first = token;
        }
        out
    }

    /// Row `row` appended to `out`, the bfloat16s widened.
    fn row(&self, row: usize, out: &mut Vec<f32>) {
        let (file, start) = &self.parts[row / self.rows_per_part];
        let at = start + (row % self.rows_per_part) * self.width * 2;
        let bytes = &file[at..at + self.width * 2];
        out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)),
        );
    }
}

/// A safetensors file's tensors, mapped: by name, the type, shape and the bytes' place.
struct Mapped {
    file: std::sync::Arc<memmap2::Mmap>,
    tensors: BTreeMap<String, Span>,
}

/// A tensor in a safetensors file: its type, its shape and where its bytes start and end.
type Span = (String, Vec<usize>, usize, usize);

fn mapped(path: &Path) -> Result<Mapped> {
    let failed = |e: &dyn std::fmt::Display| invalid(format!("{}: {e}", path.display()));
    let file = File::open(path).map_err(|e| failed(&e))?;
    // The file is the store's, which nothing writes.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| failed(&e))?;
    let size = map
        .get(..8)
        .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) as usize)
        .ok_or_else(|| failed(&"too short"))?;
    let header: serde_json::Value = map
        .get(8..8 + size)
        .and_then(|h| serde_json::from_slice(h).ok())
        .ok_or_else(|| failed(&"no header"))?;
    let mut tensors = BTreeMap::new();
    for (name, info) in header.as_object().ok_or_else(|| failed(&"a header not an object"))? {
        if name == "__metadata__" {
            continue;
        }
        let numbers = |key: &str| -> Option<Vec<usize>> {
            info[key]
                .as_array()?
                .iter()
                .map(|v| v.as_u64().map(|n| n as usize))
                .collect()
        };
        let (Some(shape), Some(offsets), Some(kind)) =
            (numbers("shape"), numbers("data_offsets"), info["dtype"].as_str())
        else {
            return Err(failed(&format!("{name}: not a tensor's entry")));
        };
        tensors.insert(
            name.clone(),
            (kind.to_string(), shape, 8 + size + offsets[0], 8 + size + offsets[1]),
        );
    }
    Ok(Mapped {
        file: std::sync::Arc::new(map),
        tensors,
    })
}

/// The linear layers' recurrence (the gated delta rule), one thread group for each of a
/// head's rows of 32 values: each of its 32 threads keeps `Dk / 32` of the row's state and
/// runs every position in turn. After `mlx-lm`'s `gated_delta.py` (MIT, Apple): the state is
/// `[heads, Dv, Dk]`, and `g` the decay as a factor, not its logarithm.
#[cfg(target_os = "macos")]
const DELTA_RULE: &str = r#"
    auto head = thread_position_in_grid.z;
    auto key_head = head / (Hv / Hk);
    constexpr int per_thread = Dk / 32;
    auto dk = thread_position_in_threadgroup.x;
    auto dv = thread_position_in_grid.y;
    const int steps = T;

    auto q_ = q + key_head * Dk;
    auto k_ = k + key_head * Dk;
    auto v_ = v + head * Dv;
    auto y_ = y + head * Dv;
    auto in_state = state_in + (head * Dv + dv) * Dk;
    auto out_state = state_out + (head * Dv + dv) * Dk;

    float state[per_thread];
    for (int i = 0; i < per_thread; ++i) {
      state[i] = static_cast<float>(in_state[per_thread * dk + i]);
    }
    auto g_ = g;
    auto beta_ = beta;
    for (int t = 0; t < steps; ++t) {
      float decay = static_cast<float>(g_[head]);
      float remembered = 0.0f;
      for (int i = 0; i < per_thread; ++i) {
        auto at = per_thread * dk + i;
        state[i] = state[i] * decay;
        remembered += state[i] * static_cast<float>(k_[at]);
      }
      remembered = simd_sum(remembered);
      float delta = (static_cast<float>(v_[dv]) - remembered) * static_cast<float>(beta_[head]);
      float out = 0.0f;
      for (int i = 0; i < per_thread; ++i) {
        auto at = per_thread * dk + i;
        state[i] = state[i] + static_cast<float>(k_[at]) * delta;
        out += state[i] * static_cast<float>(q_[at]);
      }
      out = simd_sum(out);
      if (thread_index_in_simdgroup == 0) {
        y_[dv] = static_cast<InT>(out);
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y_ += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
    for (int i = 0; i < per_thread; ++i) {
      out_state[per_thread * dk + i] = state[i];
    }
"#;

/// HIP equivalent of [`DELTA_RULE`] for AMD ROCm GPUs (32-lane sub-group shuffle reduction,
/// matching Metal's wave32 `simd_sum` on both wave32 and wave64 wavefronts).
#[cfg(not(target_os = "macos"))]
const DELTA_RULE: &str = r#"
    int head = blockIdx.z * blockDim.z + threadIdx.z;
    int dv = blockIdx.y * blockDim.y + threadIdx.y;
    if (head >= Hv || dv >= Dv) return;
    int key_head = head / (Hv / Hk);
    constexpr int per_thread = Dk / 32;
    int dk = threadIdx.x;
    const int steps = T[0];

    auto q_ = q + key_head * Dk;
    auto k_ = k + key_head * Dk;
    auto v_ = v + head * Dv;
    auto y_ = y + head * Dv;
    auto in_state = state_in + (head * Dv + dv) * Dk;
    auto out_state = state_out + (head * Dv + dv) * Dk;

    float state[per_thread];
    for (int i = 0; i < per_thread; ++i) {
      state[i] = static_cast<float>(in_state[per_thread * dk + i]);
    }
    auto g_ = g;
    auto beta_ = beta;
    for (int t = 0; t < steps; ++t) {
      float decay = static_cast<float>(g_[head]);
      float remembered = 0.0f;
      for (int i = 0; i < per_thread; ++i) {
        int at = per_thread * dk + i;
        state[i] = state[i] * decay;
        remembered += state[i] * static_cast<float>(k_[at]);
      }
      remembered += __shfl_xor(remembered, 16, 32);
      remembered += __shfl_xor(remembered, 8, 32);
      remembered += __shfl_xor(remembered, 4, 32);
      remembered += __shfl_xor(remembered, 2, 32);
      remembered += __shfl_xor(remembered, 1, 32);
      float delta = (static_cast<float>(v_[dv]) - remembered) * static_cast<float>(beta_[head]);
      float out = 0.0f;
      for (int i = 0; i < per_thread; ++i) {
        int at = per_thread * dk + i;
        state[i] = state[i] + static_cast<float>(k_[at]) * delta;
        out += state[i] * static_cast<float>(q_[at]);
      }
      out += __shfl_xor(out, 16, 32);
      out += __shfl_xor(out, 8, 32);
      out += __shfl_xor(out, 4, 32);
      out += __shfl_xor(out, 2, 32);
      out += __shfl_xor(out, 1, 32);
      if (dk == 0) {
        y_[dv] = static_cast<InT>(out);
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y_ += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
    }
    for (int i = 0; i < per_thread; ++i) {
      out_state[per_thread * dk + i] = state[i];
    }
"#;

/// What a layer keeps of the sequence.
#[derive(Debug, Clone)]
enum LayerCache {
    /// The last positions before the convolution, `[1, kernel - 1, channels]`, and the
    /// recurrence's state, `[1, heads, Dv, Dk]` in 32-bit floats.
    Linear { conv: Array, state: Array },
    /// Keys and values, each `[1, heads, positions, head_dim]`; and the indexer's: the
    /// complete groups' compressed keys, `[1, groups, index_dim]`, and the keys of the
    /// positions after them, fewer than a group, as projected.
    Full {
        keys: Array,
        values: Array,
        groups: Array,
        tail: Array,
    },
}

/// The cache: each layer's, and the PLE's last positions before its convolution and last
/// two tokens.
#[derive(Debug, Clone)]
struct Cache {
    layers: Vec<LayerCache>,
    ple_conv: Array,
    tokens: [i64; 2],
    position: usize,
    /// Where each position of the indexer's unfinished group is rotated, in three axes.
    tail: Vec<Turned>,
    /// Where the next token is rotated, and where the image last begun was.
    next: i32,
    image: i32,
}

/// Where a position is rotated, in time, height and width: a token by its place in the
/// sequence in all three, an image's embedding by its row and column.
type Turned = [i32; 3];

impl Cache {
    /// Where each of `inputs`, next in the sequence, is rotated, as transformers'
    /// `get_rope_index` has it. An image takes as many places in the sequence as its longer
    /// side has embeddings, not as many as it has.
    fn turned(&mut self, inputs: &[Input]) -> Vec<Turned> {
        inputs
            .iter()
            .map(|input| match input {
                Input::Embedding(_, Some(Place { row, column, .. })) => {
                    let (row, column) = (*row as i32, *column as i32);
                    if (row, column) == (0, 0) {
                        self.image = self.next;
                    }
                    self.next = self.next.max(self.image + row.max(column) + 1);
                    [self.image, self.image + row, self.image + column]
                }
                Input::Token(_) | Input::Embedding(_, None) | Input::CausalEmbedding(_) => {
                    self.next += 1;
                    [self.next - 1; 3]
                }
            })
            .collect()
    }
}

/// How a run of positions is rotated: MLX's own rotation, from a place on, or by the cosines
/// and sines of each position's angles, `[positions, rotated / 2]`.
#[derive(Debug)]
enum Rotation {
    From(i32),
    Each(Array, Array),
}

/// A run's rotations: of its positions, and of the indexer's groups it completes.
#[derive(Debug)]
struct Rotations {
    each: Rotation,
    groups: Rotation,
}

/// Qwen4's text decoder on MLX, with one sequence's cache.
#[derive(Debug)]
pub struct Qwen4Mlx {
    s: Stream,
    a: Arithmetic,
    delta_rule: Kernel,
    layers: Vec<Layer>,
    embedding: Matrix,
    output: Matrix,
    mixer: Mixing,
    hidden: i32,
    streams: i32,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    rotated: i32,
    rope_base: f32,
    /// Of each pair rotated, its frequency and the axis it turns by.
    turns: Vec<(f32, usize)>,
    index_heads: i32,
    index_dim: i32,
    /// The positions of a group, and the groups a token attends to.
    group: i32,
    group_budget: i32,
    /// The rotation's periods counted in groups: a group is rotated as its first position.
    group_periods: Array,
    linear_k_heads: i32,
    linear_v_heads: i32,
    linear_k_dim: i32,
    linear_v_dim: i32,
    linear_kernel: i32,
    ple_kernel: i32,
    ple_dilation: i32,
    top_k: i32,
    vocabulary: usize,
    eps: f32,
    max_positions: usize,
    cache: Option<Cache>,
    /// One cheap reference-counted checkpoint (at most one), restored and consumed by
    /// `truncate(checkpoint.position)` and cleared by `truncate(0)`.
    checkpoint: Option<Cache>,
    position: usize,
    logits: Vec<f32>,
}

/// What [`Qwen4Mlx::save`] holds: both the live cache and any checkpoint, so `Session::aside`
/// round-trips both without checkpoint bookkeeping of its own.
struct SavedQwen4 {
    cache: Option<Cache>,
    checkpoint: Option<Cache>,
}

impl Qwen4Mlx {
    /// The decoder of the model in `dir`, as Alibaba publishes it on Hugging Face
    /// (`config.json`, `model.safetensors.index.json` and the files it names). On the GPU
    /// only: its recurrence is a Metal kernel.
    pub fn load(dir: &Path, options: Options) -> Result<Self> {
        if options.device != Device::Gpu {
            return Err(invalid("Qwen4 on MLX runs on the GPU only"));
        }
        let config = json(dir, "config.json")?;
        if config["model_type"].as_str() != Some("qwen4_moe") {
            return Err(invalid("config.json: not Qwen4 (qwen4_moe)"));
        }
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
        let most = int("max_position_embeddings")? as usize;
        if options.max_positions > most {
            return Err(invalid(format!(
                "Qwen4 holds at most {most} positions, not {}",
                options.max_positions
            )));
        }
        let hidden = int("hidden_size")? as i32;
        let streams = int("hc_count")? as i32;
        let layer_count = int("num_hidden_layers")? as usize;
        let full: Vec<bool> = text["layer_types"]
            .as_array()
            .ok_or_else(|| invalid("config.json: text_config.layer_types"))?
            .iter()
            .map(|kind| kind.as_str() != Some("linear_attention"))
            .collect();
        let ple_layers: Vec<usize> = text["ple_layer_ids"]
            .as_array()
            .ok_or_else(|| invalid("config.json: text_config.ple_layer_ids"))?
            .iter()
            .filter_map(|id| id.as_u64().map(|id| id as usize))
            .collect();
        let rope = &text["rope_parameters"];
        let head_dim = int("head_dim")? as i32;
        let rotated = (head_dim as f64 * float(&rope["partial_rotary_factor"], "partial_rotary_factor")?) as i32;
        if full.len() != layer_count
            || text["norm_topk_prob"].as_bool() == Some(false)
            || text["output_gate_type"].as_str() != Some("sigmoid")
            || text["hidden_act"].as_str() != Some("silu")
            || int("linear_value_head_dim")? != 128
            || int("linear_key_head_dim")? != 128
            || ple_layers.len() > 1
            || int("indexer_kv_heads")? != 1
        {
            return Err(invalid("config.json: not the Qwen4 written here"));
        }
        let eos = int("eos_token_id")?;

        let s = Stream::new(options.device);
        let a = match options.weights {
            Weights::Float32 => Arithmetic {
                float: dtype::MLX_FLOAT32,
                widen: true,
            },
            Weights::Stored | Weights::Quantized { .. } => Arithmetic {
                float: dtype::MLX_BFLOAT16,
                widen: false,
            },
        };

        let index = json(dir, "model.safetensors.index.json")?;
        let weight_map = index["weight_map"]
            .as_object()
            .ok_or_else(|| invalid("model.safetensors.index.json: no weight_map"))?;
        let mut files: Vec<&str> = weight_map.values().filter_map(|f| f.as_str()).collect();
        files.sort_unstable();
        files.dedup();
        let mut arrays = BTreeMap::new();
        let mut maps = BTreeMap::new();
        for file in &files {
            arrays.extend(s.load_safetensors(&dir.join(file)).map_err(runtime)?);
            let map = mapped(&dir.join(file))?;
            for name in map.tensors.keys() {
                maps.insert(name.clone(), (map.file.clone(), map.tensors[name].clone()));
            }
        }
        let arrays = std::cell::RefCell::new(arrays);
        let prefix = "model.language_model.";
        let take = |name: &str| -> Result<Array> {
            arrays
                .borrow_mut()
                .remove(&format!("{prefix}{name}"))
                .ok_or_else(|| invalid(format!("the weights have no {prefix}{name}")))
        };
        // A vector, in the type of the arithmetic.
        let vector = |name: &str| -> Result<Array> { s.astype(&take(name)?, a.float).map_err(runtime) };
        // One plus a norm's weight, as transformers' RMS norms scale by.
        let norm = |name: &str| -> Result<Array> {
            let weight = s.astype(&take(name)?, dtype::MLX_FLOAT32).map_err(runtime)?;
            s.astype(&s.add(&weight, &Array::scalar(1.0)).map_err(runtime)?, a.float)
                .map_err(runtime)
        };
        let quantize = |weights: &Array| -> Result<Option<Quantized>> {
            match options.weights {
                Weights::Quantized { bits, group_size } => {
                    Ok(Some(s.quantize(weights, group_size, bits).map_err(runtime)?))
                }
                _ => Ok(None),
            }
        };
        let matrix = |name: &str| -> Result<Matrix> {
            let rows = take(&format!("{name}.weight"))?;
            Ok(match quantize(&rows)? {
                Some(q) => Matrix::Quantized(q),
                None => Matrix::Dense(rows),
            })
        };
        // A matrix too small or too sensitive to round: the routers, the gates, the indexers.
        let dense = |name: &str| -> Result<Matrix> { Ok(Matrix::Dense(take(&format!("{name}.weight"))?)) };
        let matrices = |name: &str| -> Result<Matrices> {
            let all = take(name)?;
            Ok(match quantize(&all)? {
                Some(q) => Matrices::Quantized(q),
                None => Matrices::Dense(all),
            })
        };
        // A convolution's weights, `[channels, 1, kernel]`, as `[kernel, channels]`.
        let conv = |name: &str| -> Result<Array> {
            let weight = take(name)?;
            let shape = weight.shape();
            let weight = s.reshape(&weight, &[shape[0], shape[2]]).map_err(runtime)?;
            s.astype(&s.transpose(&weight, &[1, 0]).map_err(runtime)?, a.float)
                .map_err(runtime)
        };
        let mixing = |name: &str, inject: bool| -> Result<Mixing> {
            Ok(Mixing {
                norm: s
                    .reshape(&norm(&format!("{name}.hc_norm.weight"))?, &[streams, hidden])
                    .map_err(runtime)?,
                down: dense(&format!("{name}.input_mix_weight_down"))?,
                up: dense(&format!("{name}.input_mix_weight_up"))?,
                inject: if inject {
                    Some(dense(&format!("{name}.block_inject_weight"))?)
                } else {
                    None
                },
            })
        };
        let host = |name: &str| -> Result<(std::sync::Arc<memmap2::Mmap>, Span)> {
            maps.get(&format!("{prefix}{name}"))
                .cloned()
                .ok_or_else(|| invalid(format!("the weights have no {prefix}{name}")))
        };
        let longs = |name: &str| -> Result<Vec<i64>> {
            let (file, (kind, _, start, end)) = host(name)?;
            if kind != "I64" {
                return Err(invalid(format!("{prefix}{name} is {kind}, not I64")));
            }
            Ok(file[start..end]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect())
        };

        let mut layers = Vec::with_capacity(layer_count);
        for (index, &is_full) in full.iter().enumerate() {
            let at = |name: &str| format!("layers.{index}.{name}");
            let attention = if is_full {
                Attention::Full(Full {
                    indexer: Indexer {
                        qk: dense(&at("self_attn.indexer.index_qk_proj"))?,
                        q_norm: norm(&at("self_attn.indexer.q_layernorm.weight"))?,
                        k_norm: norm(&at("self_attn.indexer.k_layernorm.weight"))?,
                    },
                    q: matrix(&at("self_attn.q_proj"))?,
                    q_norm: norm(&at("self_attn.q_norm.weight"))?,
                    k: matrix(&at("self_attn.k_proj"))?,
                    k_norm: norm(&at("self_attn.k_norm.weight"))?,
                    v: matrix(&at("self_attn.v_proj"))?,
                    o: matrix(&at("self_attn.o_proj"))?,
                })
            } else {
                let a_log = s
                    .astype(&take(&at("linear_attn.A_log"))?, dtype::MLX_FLOAT32)
                    .map_err(runtime)?;
                Attention::Linear(Linear {
                    qkv: matrix(&at("linear_attn.in_proj_qkv"))?,
                    z: matrix(&at("linear_attn.in_proj_z"))?,
                    b: dense(&at("linear_attn.in_proj_b"))?,
                    a: dense(&at("linear_attn.in_proj_a"))?,
                    conv: conv(&at("linear_attn.conv1d.weight"))?,
                    decay: s.negative(&s.exp(&a_log).map_err(runtime)?).map_err(runtime)?,
                    dt_bias: s
                        .astype(&take(&at("linear_attn.dt_bias"))?, dtype::MLX_FLOAT32)
                        .map_err(runtime)?,
                    norm: vector(&at("linear_attn.norm.weight"))?,
                    out: matrix(&at("linear_attn.out_proj"))?,
                })
            };
            let experts = Experts {
                router: dense(&at("mlp.gate"))?,
                gate_up: matrices(&at("mlp.experts.gate_up_proj"))?,
                down: matrices(&at("mlp.experts.down_proj"))?,
                shared_gate: matrix(&at("mlp.shared_expert.gate_proj"))?,
                shared_up: matrix(&at("mlp.shared_expert.up_proj"))?,
                shared_down: matrix(&at("mlp.shared_expert.down_proj"))?,
                shared_expert_gate: dense(&at("mlp.shared_expert_gate"))?,
            };
            // Layer `i`'s PLE is the config's layer `i + 1`'s.
            let ple = if ple_layers.contains(&(index + 1)) {
                let parts = int("split_ngram_parts")? as usize;
                let mut table_parts = Vec::with_capacity(parts);
                let mut shape = None;
                for part in 0..parts {
                    let name = at(&format!("ple.ple_embedding.ngram_embedding.shard_{part}.weight"));
                    let (file, (kind, part_shape, start, _)) = host(&name)?;
                    if kind != "BF16" || shape.get_or_insert(part_shape.clone()) != &part_shape {
                        return Err(invalid(format!(
                            "{prefix}{name}: not a part like the others, of bfloat16s"
                        )));
                    }
                    // Its MLX array is not used.
                    arrays.borrow_mut().remove(&format!("{prefix}{name}"));
                    table_parts.push((file, start));
                }
                let shape = shape.ok_or_else(|| invalid("a PLE table of no parts"))?;
                let sizes = longs(&at("ple.ple_embedding.ngram_heads_vocab_sizes"))?;
                let offsets = longs(&at("ple.ple_embedding.ngram_heads_offsets"))?;
                let heads_per_ngram = int("heads_per_ngram")? as usize;
                if sizes.len() != offsets.len() || sizes.len() != heads_per_ngram * (int("ngram_size")? as usize - 1) {
                    return Err(invalid("the PLE's heads are not the config's"));
                }
                for name in ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"] {
                    arrays
                        .borrow_mut()
                        .remove(&format!("{prefix}{}", at(&format!("ple.ple_embedding.{name}"))));
                }
                Some(Ple {
                    table: Table {
                        parts: table_parts,
                        rows_per_part: shape[0],
                        width: shape[1],
                        multipliers: longs(&at("ple.ple_embedding.layer_multipliers"))?,
                        heads: sizes.into_iter().zip(offsets).collect(),
                        heads_per_ngram,
                        eos,
                    },
                    key: matrix(&at("ple.key_proj"))?,
                    value: matrix(&at("ple.value_proj"))?,
                    norm_key: s
                        .reshape(&norm(&at("ple.norm_key.weight"))?, &[streams, hidden])
                        .map_err(runtime)?,
                    norm_query: s
                        .reshape(&norm(&at("ple.norm_query.weight"))?, &[streams, hidden])
                        .map_err(runtime)?,
                    norm_conv: s
                        .reshape(&norm(&at("ple.norm_conv.weight"))?, &[streams, hidden])
                        .map_err(runtime)?,
                    conv: conv(&at("ple.conv1d.weight"))?,
                })
            } else {
                None
            };
            layers.push(Layer {
                attention,
                experts,
                ple,
                attention_mixing: mixing(&at("attn_hyper_connection"), true)?,
                experts_mixing: mixing(&at("mlp_hyper_connection"), true)?,
            });
        }
        let embedding = matrix("embed_tokens")?;
        let mixer = mixing("hyper_connection_mixer", false)?;
        let output = {
            let rows = arrays
                .borrow_mut()
                .remove("lm_head.weight")
                .ok_or_else(|| invalid("the weights have no lm_head.weight"))?;
            match quantize(&rows)? {
                Some(q) => Matrix::Quantized(q),
                None => Matrix::Dense(rows),
            }
        };
        let delta_rule = Kernel::new(
            "barz_qwen4_delta_rule",
            &["q", "k", "v", "g", "beta", "state_in", "T"],
            &["y", "state_out"],
            DELTA_RULE,
        )
        .map_err(runtime)?;
        let rope_base = float(&rope["rope_theta"], "rope_theta")?;
        let group = int("indexer_compress_ratio")? as i32;
        let periods: Vec<f32> = (0..rotated / 2)
            .map(|i| (rope_base.powf(f64::from(2 * i) / f64::from(rotated)) / f64::from(group)) as f32)
            .collect();
        // Interleaved: time, height, width, time... while an axis has pairs left of its
        // section, and time from there on.
        let sections: Vec<i32> = rope["mrope_section"]
            .as_array()
            .map(|a| a.iter().filter_map(|n| n.as_i64().map(|n| n as i32)).collect())
            .unwrap_or_default();
        if sections.len() != 3 {
            return Err(invalid("config.json: text_config.rope_parameters.mrope_section"));
        }
        let turns = (0..rotated / 2)
            .map(|i| {
                let axis = (i % 3) as usize;
                let frequency = rope_base.powf(-f64::from(2 * i) / f64::from(rotated)) as f32;
                (frequency, if i / 3 < sections[axis] { axis } else { 0 })
            })
            .collect();
        let model = Qwen4Mlx {
            s,
            a,
            delta_rule,
            layers,
            embedding,
            output,
            mixer,
            hidden,
            streams,
            heads: int("num_attention_heads")? as i32,
            kv_heads: int("num_key_value_heads")? as i32,
            head_dim,
            rotated,
            rope_base: rope_base as f32,
            turns,
            index_heads: int("indexer_n_heads")? as i32,
            index_dim: int("indexer_head_dim")? as i32,
            group,
            group_budget: int("indexer_budget")? as i32 / group,
            group_periods: Array::from_f32(&periods, &[rotated / 2]),
            linear_k_heads: int("linear_num_key_heads")? as i32,
            linear_v_heads: int("linear_num_value_heads")? as i32,
            linear_k_dim: int("linear_key_head_dim")? as i32,
            linear_v_dim: int("linear_value_head_dim")? as i32,
            linear_kernel: int("linear_conv_kernel_dim")? as i32,
            ple_kernel: int("ple_conv_kernel_size")? as i32,
            ple_dilation: int("ngram_size")? as i32,
            top_k: int("num_experts_per_tok")? as i32,
            vocabulary: int("vocab_size")? as usize,
            eps: float(&text["rms_norm_eps"], "rms_norm_eps")? as f32,
            max_positions: options.max_positions,
            cache: None,
            checkpoint: None,
            position: 0,
            logits: Vec::new(),
        };
        // Read, converted and quantized now, not at the first token.
        barz_mlx::eval(&model.weights()).map_err(runtime)?;
        drop(arrays);
        barz_mlx::clear_cache();
        Ok(model)
    }

    /// Every array of the model's weights.
    fn weights(&self) -> Vec<&Array> {
        fn add_mixing(m: &Mixing) -> Vec<&Array> {
            let mut v = vec![&m.norm];
            v.extend(m.down.arrays());
            v.extend(m.up.arrays());
            if let Some(inject) = &m.inject {
                v.extend(inject.arrays());
            }
            v
        }
        let mut all: Vec<&Array> = Vec::new();
        all.extend(add_mixing(&self.mixer));
        all.extend(self.embedding.arrays());
        all.extend(self.output.arrays());
        for layer in &self.layers {
            all.extend(add_mixing(&layer.attention_mixing));
            all.extend(add_mixing(&layer.experts_mixing));
            match &layer.attention {
                Attention::Linear(l) => {
                    all.extend([&l.conv, &l.decay, &l.dt_bias, &l.norm]);
                    for m in [&l.qkv, &l.z, &l.b, &l.a, &l.out] {
                        all.extend(m.arrays());
                    }
                }
                Attention::Full(f) => {
                    all.extend([&f.q_norm, &f.k_norm, &f.indexer.q_norm, &f.indexer.k_norm]);
                    for m in [&f.q, &f.k, &f.v, &f.o, &f.indexer.qk] {
                        all.extend(m.arrays());
                    }
                }
            }
            let e = &layer.experts;
            all.extend(e.gate_up.arrays());
            all.extend(e.down.arrays());
            for m in [
                &e.router,
                &e.shared_gate,
                &e.shared_up,
                &e.shared_down,
                &e.shared_expert_gate,
            ] {
                all.extend(m.arrays());
            }
            if let Some(p) = &layer.ple {
                all.extend([&p.norm_key, &p.norm_query, &p.norm_conv, &p.conv]);
                all.extend(p.key.arrays());
                all.extend(p.value.arrays());
            }
        }
        all
    }

    /// An empty cache.
    fn empty(&self) -> barz_mlx::Result<Cache> {
        let s = &self.s;
        let conv_channels = 2 * self.linear_k_heads * self.linear_k_dim + self.linear_v_heads * self.linear_v_dim;
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                Ok(match layer.attention {
                    Attention::Linear(_) => LayerCache::Linear {
                        conv: s.zeros(&[1, self.linear_kernel - 1, conv_channels], self.a.float)?,
                        state: s.zeros(
                            &[1, self.linear_v_heads, self.linear_v_dim, self.linear_k_dim],
                            dtype::MLX_FLOAT32,
                        )?,
                    },
                    Attention::Full(_) => LayerCache::Full {
                        keys: s.zeros(&[1, self.kv_heads, 0, self.head_dim], self.a.float)?,
                        values: s.zeros(&[1, self.kv_heads, 0, self.head_dim], self.a.float)?,
                        groups: s.zeros(&[1, 0, self.index_dim], self.a.float)?,
                        tail: s.zeros(&[1, 0, self.index_dim], self.a.float)?,
                    },
                })
            })
            .collect::<barz_mlx::Result<_>>()?;
        let ple_history = (self.ple_kernel - 1) * self.ple_dilation;
        Ok(Cache {
            layers,
            ple_conv: s.zeros(&[1, ple_history, self.streams * self.hidden], self.a.float)?,
            tokens: [self.eos(), self.eos()],
            position: 0,
            tail: Vec::new(),
            next: 0,
            image: 0,
        })
    }

    /// How positions at `places` are rotated, `step` places of the sequence a position.
    fn rotation(&self, places: &[Turned], step: i32) -> barz_mlx::Result<Rotation> {
        let first = places.first().map_or(0, |p| p[0]);
        let in_line = |(i, place): (usize, &Turned)| *place == [first + i as i32 * step; 3];
        if first % step == 0 && places.iter().enumerate().all(in_line) {
            return Ok(Rotation::From(first / step));
        }
        let shape = [places.len() as i32, self.turns.len() as i32];
        let turned = |turn: fn(f32) -> f32| {
            let angles = places
                .iter()
                .flat_map(|place| self.turns.iter().map(|&(f, axis)| turn(place[axis] as f32 * f)));
            Array::from_f32(&angles.collect::<Vec<_>>(), &shape)
        };
        Ok(Rotation::Each(turned(f32::cos), turned(f32::sin)))
    }

    /// `x` (`[..., positions, width]`) rotated, by `periods` for MLX's own if they are not
    /// those of `rope_base`.
    fn rotate(&self, x: &Array, rotation: &Rotation, periods: Option<&Array>) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let (cos, sin) = match rotation {
            Rotation::From(at) => {
                let base = periods.is_none().then_some(self.rope_base);
                return s.rope(x, self.rotated, base, *at, periods);
            }
            Rotation::Each(cos, sin) => (cos, sin),
        };
        let shape = x.shape();
        let last = shape.len() - 1;
        let part = |from: i32, to: i32| {
            let (mut start, mut stop) = (vec![0; shape.len()], shape.clone());
            (start[last], stop[last]) = (from, to);
            s.slice(x, &start, &stop)
        };
        let half = self.rotated / 2;
        let wide = |x: Array| s.astype(&x, dtype::MLX_FLOAT32);
        let (a, b) = (wide(part(0, half)?)?, wide(part(half, self.rotated)?)?);
        let narrow = |x: Array| s.astype(&x, self.a.float);
        let turned_a = s.subtract(&s.multiply(&a, cos)?, &s.multiply(&b, sin)?)?;
        let turned_b = s.add(&s.multiply(&b, cos)?, &s.multiply(&a, sin)?)?;
        let rest = part(self.rotated, shape[last])?;
        s.concatenate(&[&narrow(turned_a)?, &narrow(turned_b)?, &rest], last as i32)
    }

    fn eos(&self) -> i64 {
        self.layers
            .iter()
            .find_map(|l| l.ple.as_ref().map(|p| p.table.eos))
            .unwrap_or(0)
    }

    /// `x` (`[1, count, streams × hidden]`), each stream RMS-normed and scaled by `weight`
    /// (`[streams, hidden]`): `[1, count, streams, hidden]`.
    fn grouped_norm(&self, x: &Array, weight: &Array) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let count = x.shape()[1];
        let x = s.reshape(x, &[1, count, self.streams, self.hidden])?;
        s.multiply(&s.rms_norm(&x, None, self.eps)?, weight)
    }

    fn silu(&self, x: &Array) -> barz_mlx::Result<Array> {
        self.s.multiply(x, &self.s.sigmoid(x)?)
    }

    /// The streams `x` mixed into one input (`[1, count, hidden]`), and the weights by which
    /// its output goes back into each stream (`[1, count, streams, 1]`).
    fn mixed(&self, mixing: &Mixing, x: &Array) -> barz_mlx::Result<(Array, Option<Array>)> {
        let (s, a) = (&self.s, self.a);
        let count = x.shape()[1];
        let normed = self.grouped_norm(x, &mixing.norm)?;
        let flat = s.reshape(&normed, &[1, count, self.streams * self.hidden])?;
        let streams = Array::scalar(self.streams as f32);
        let streams = s.astype(&streams, a.float)?;
        let low = self.silu(&s.divide(&mixing.down.linear(s, a, &flat)?, &streams)?)?;
        let weights = s.sigmoid(&mixing.up.linear(s, a, &low)?)?;
        let weights = s.reshape(&weights, &[1, count, self.streams, self.hidden])?;
        let input = s.mean_axis(&s.multiply(&weights, &normed)?, 2, false)?;
        let inject = match &mixing.inject {
            Some(inject) => {
                let w = s.sigmoid(&s.divide(&inject.linear(s, a, &flat)?, &streams)?)?;
                let two = s.astype(&Array::scalar(2.0), a.float)?;
                Some(s.expand_dims(&s.multiply(&w, &two)?, 3)?)
            }
            None => None,
        };
        Ok((input, inject))
    }

    /// The streams `x` with `output` (`[1, count, hidden]`) added into each by `inject`.
    fn injected(&self, x: &Array, output: &Array, inject: &Array) -> barz_mlx::Result<Array> {
        let s = &self.s;
        let count = x.shape()[1];
        let added = s.multiply(&s.expand_dims(output, 2)?, inject)?;
        s.add(x, &s.reshape(&added, &[1, count, self.streams * self.hidden])?)
    }

    /// A causal depthwise convolution of `x` (`[1, count, channels]`) by `weights`
    /// (`[kernel, channels]`), `dilation` positions apart, after `history` (the positions
    /// before, `[1, (kernel - 1) × dilation, channels]`), then SiLU: the output, and the
    /// history after `x`.
    fn convolved(
        &self,
        x: &Array,
        history: &Array,
        weights: &Array,
        dilation: i32,
    ) -> barz_mlx::Result<(Array, Array)> {
        let s = &self.s;
        let count = x.shape()[1];
        let channels = x.shape()[2];
        let kernel = weights.shape()[0];
        let before = history.shape()[1];
        let all = s.concatenate(&[history, x], 1)?;
        let mut sum: Option<Array> = None;
        for j in 0..kernel {
            // Tap j reads `(kernel - 1 - j) × dilation` positions back.
            let from = before - (kernel - 1 - j) * dilation;
            let tap = s.slice(&all, &[0, from, 0], &[1, from + count, channels])?;
            let w = s.slice(weights, &[j, 0], &[j + 1, channels])?;
            let term = s.multiply(&tap, &w)?;
            sum = Some(match sum {
                Some(sum) => s.add(&sum, &term)?,
                None => term,
            });
        }
        let total = before + count;
        let history = s.slice(&all, &[0, total - before, 0], &[1, total, channels])?;
        Ok((self.silu(&sum.expect("a kernel of taps"))?, history))
    }

    /// The PLE added to the streams `x`.
    fn ple(&self, ple: &Ple, x: &Array, tokens: &[i64], cache: &mut Cache) -> barz_mlx::Result<Array> {
        let (s, a) = (&self.s, self.a);
        let count = tokens.len() as i32;
        let rows = ple.table.rows(cache.tokens, tokens);
        let width = (rows.len() / tokens.len()) as i32;
        let embeddings = s.astype(&Array::from_f32(&rows, &[1, count, width]), a.float)?;
        if let [.., second, last] = tokens {
            cache.tokens = [*second, *last];
        } else if let [only] = tokens {
            cache.tokens = [cache.tokens[1], *only];
        }
        let keys = self.grouped_norm(&ple.key.linear(s, a, &embeddings)?, &ple.norm_key)?;
        let value = ple.value.linear(s, a, &embeddings)?;
        let query = self.grouped_norm(x, &ple.norm_query)?;
        let root = s.astype(&Array::scalar((self.hidden as f32).sqrt()), a.float)?;
        let gate = s.divide(&s.sum_axis(&s.multiply(&keys, &query)?, 3, true)?, &root)?;
        let floor = s.astype(&Array::scalar(1e-6), a.float)?;
        let gate = s.multiply(&s.sqrt(&s.maximum(&s.abs(&gate)?, &floor)?)?, &s.sign(&gate)?)?;
        let gated = s.multiply(&s.sigmoid(&gate)?, &s.expand_dims(&value, 2)?)?;
        let flat = s.reshape(&gated, &[1, count, self.streams * self.hidden])?;
        let normed = s.reshape(
            &self.grouped_norm(&flat, &ple.norm_conv)?,
            &[1, count, self.streams * self.hidden],
        )?;
        let (convolved, history) = self.convolved(&normed, &cache.ple_conv, &ple.conv, self.ple_dilation)?;
        cache.ple_conv = history;
        s.add(x, &s.add(&flat, &convolved)?)
    }

    /// A linear layer over `x` (`[1, count, hidden]`).
    fn linear(&self, layer: &Linear, x: &Array, cache: &mut LayerCache) -> barz_mlx::Result<Array> {
        let (s, a) = (&self.s, self.a);
        let LayerCache::Linear { conv, state } = cache else {
            unreachable!("a linear layer's cache")
        };
        let count = x.shape()[1];
        let (hk, hv, dk, dv) = (
            self.linear_k_heads,
            self.linear_v_heads,
            self.linear_k_dim,
            self.linear_v_dim,
        );
        let (mixed, history) = self.convolved(&layer.qkv.linear(s, a, x)?, conv, &layer.conv, 1)?;
        *conv = history;
        let part = |from: i32, to: i32, heads: i32, dim: i32| -> barz_mlx::Result<Array> {
            s.reshape(
                &s.slice(&mixed, &[0, 0, from], &[1, count, to])?,
                &[1, count, heads, dim],
            )
        };
        let (key_width, value_width) = (hk * dk, hv * dv);
        let q = part(0, key_width, hk, dk)?;
        let k = part(key_width, 2 * key_width, hk, dk)?;
        let v = part(2 * key_width, 2 * key_width + value_width, hv, dv)?;
        // L2-normalized, as RMS norms: one over the root of the width more, and the queries
        // that again, the attention's scale.
        let eps = 1e-6 / dk as f32;
        let root = s.astype(&Array::scalar((dk as f32).sqrt()), a.float)?;
        let width = s.astype(&Array::scalar(dk as f32), a.float)?;
        let q = s.divide(&s.rms_norm(&q, None, eps)?, &width)?;
        let k = s.divide(&s.rms_norm(&k, None, eps)?, &root)?;
        let beta = s.sigmoid(&layer.b.linear(s, a, x)?)?;
        // The decay, a factor: exp(-exp(A_log) × softplus(a + dt_bias)), in 32-bit floats.
        let shifted = s.add(
            &s.astype(&layer.a.linear(s, a, x)?, dtype::MLX_FLOAT32)?,
            &layer.dt_bias,
        )?;
        let softplus = s.select(
            &s.greater_equal(&shifted, &Array::scalar(20.0))?,
            &shifted,
            &s.log1p(&s.exp(&shifted)?)?,
        )?;
        let decay = s.exp(&s.multiply(&layer.decay, &softplus)?)?;
        let ran = self.delta_rule.apply(
            s,
            &[&q, &k, &v, &decay, &beta, state, &Array::scalar_i32(count)],
            &[
                ("InT", Template::Type(q.dtype())),
                ("Dk", Template::Int(dk)),
                ("Dv", Template::Int(dv)),
                ("Hk", Template::Int(hk)),
                ("Hv", Template::Int(hv)),
            ],
            [32, dv, hv],
            [32, 4, 1],
            &[(&[1, count, hv, dv], q.dtype()), (&[1, hv, dv, dk], dtype::MLX_FLOAT32)],
        )?;
        let [y, new_state] = <[Array; 2]>::try_from(ran)
            .map_err(|_| barz_mlx::Error("the delta rule did not return two arrays".into()))?;
        *state = new_state;
        // Each head RMS-normed by the norm's weight, then gated.
        let z = s.reshape(&layer.z.linear(s, a, x)?, &[1, count, hv, dv])?;
        let y = s.multiply(&s.rms_norm(&y, Some(&layer.norm), self.eps)?, &s.sigmoid(&z)?)?;
        layer.out.linear(s, a, &s.reshape(&y, &[1, count, hv * dv])?)
    }

    /// Which positions each of `x` (`[1, count, hidden]`, at positions `start..`) attends to,
    /// `[1, 1, count, positions]`; none while that is every one before it. Adds `x` to the
    /// indexer's part of the cache, `groups` and `tail`.
    fn selected(
        &self,
        indexer: &Indexer,
        x: &Array,
        start: i32,
        rotations: &Rotations,
        groups: &mut Array,
        tail: &mut Array,
    ) -> barz_mlx::Result<Option<Array>> {
        let (s, a) = (&self.s, self.a);
        let (count, d, heads, group) = (x.shape()[1], self.index_dim, self.index_heads, self.group);
        let qk = indexer.qk.linear(s, a, x)?;
        let k = s.slice(&qk, &[0, 0, heads * d], &[1, count, (heads + 1) * d])?;
        let ungrouped = s.concatenate(&[tail, &k], 1)?;
        let held = ungrouped.shape()[1];
        let made = held / group;
        if made > 0 {
            let whole = s.slice(&ungrouped, &[0, 0, 0], &[1, made * group, d])?;
            let whole = s.astype(&s.reshape(&whole, &[1, made, group, d])?, dtype::MLX_FLOAT32)?;
            let mean = s.astype(&s.mean_axis(&whole, 2, false)?, a.float)?;
            let compressed = s.rms_norm(&mean, Some(&indexer.k_norm), self.eps)?;
            let compressed = self.rotate(&compressed, &rotations.groups, Some(&self.group_periods))?;
            *groups = s.concatenate(&[groups, &compressed], 1)?;
        }
        *tail = s.slice(&ungrouped, &[0, made * group, 0], &[1, held, d])?;
        let (total, budget) = (groups.shape()[1], self.group_budget);
        if total <= budget {
            return Ok(None);
        }

        let q = s.reshape(
            &s.slice(&qk, &[0, 0, 0], &[1, count, heads * d])?,
            &[1, count, heads, d],
        )?;
        let q = s.transpose(&s.rms_norm(&q, Some(&indexer.q_norm), self.eps)?, &[0, 2, 1, 3])?;
        let q = self.rotate(&q, &rotations.each, None)?;
        // A group's score: its key by each head's query, what is above 0 added up.
        let keys = s.transpose(&s.expand_dims(groups, 1)?, &[0, 1, 3, 2])?;
        let scores = s.matmul(
            &s.astype(&q, dtype::MLX_FLOAT32)?,
            &s.astype(&keys, dtype::MLX_FLOAT32)?,
        )?;
        let scores = s.sum_axis(&s.maximum(&scores, &Array::scalar(0.0))?, 1, false)?;
        let scores = s.reshape(&scores, &[count, total])?;
        // The groups complete at each position, its own if it is its last.
        let last: Vec<i32> = (start..start + count).collect();
        let complete: Vec<i32> = last.iter().map(|p| (p + 1) / group).collect();
        let grouped: Vec<i32> = complete.iter().map(|c| c * group).collect();
        let column = |values: &[i32]| Array::from_i32(values, &[count, 1]);
        let is_complete = s.less(&s.arange(0, total)?, &column(&complete))?;
        let scores = s.select(&is_complete, &scores, &Array::scalar(-1.0))?;
        let best = s.argpartition(&s.negative(&scores)?, budget - 1, 1)?;
        let best = s.slice(&best, &[0, 0], &[count, budget])?;
        let yes = s.astype(&Array::scalar_i32(1), dtype::MLX_BOOL)?;
        let chosen = s.put(
            &s.zeros(&[count, total], dtype::MLX_BOOL)?,
            &best,
            &s.broadcast_to(&yes, &[count, budget])?,
            1,
        )?;
        let chosen = s.logical_and(&chosen, &is_complete)?;
        let chosen = s.broadcast_to(&s.expand_dims(&chosen, 2)?, &[count, total, group])?;
        let chosen = s.reshape(&chosen, &[count, total * group])?;
        let positions = start + count;
        let unfinished = s.zeros(&[count, positions - total * group], dtype::MLX_BOOL)?;
        let chosen = s.concatenate(&[&chosen, &unfinished], 1)?;
        let each = s.arange(0, positions)?;
        let own = s.logical_and(
            &s.greater_equal(&each, &column(&grouped))?,
            &s.less_equal(&each, &column(&last))?,
        )?;
        let selected = s.select(&own, &yes, &chosen)?;
        Ok(Some(s.reshape(&selected, &[1, 1, count, positions])?))
    }

    /// A full layer over `x` (`[1, count, hidden]`) at positions `start..`.
    fn full(
        &self,
        layer: &Full,
        x: &Array,
        start: i32,
        rotations: &Rotations,
        cache: &mut LayerCache,
    ) -> barz_mlx::Result<Array> {
        let (s, a) = (&self.s, self.a);
        let LayerCache::Full {
            keys,
            values,
            groups,
            tail,
        } = cache
        else {
            unreachable!("a full layer's cache")
        };
        let count = x.shape()[1];
        let d = self.head_dim;
        let by_head = |x: &Array| s.transpose(x, &[0, 2, 1, 3]);
        let rotate = |x: &Array| self.rotate(x, &rotations.each, None);
        let qg = s.reshape(&layer.q.linear(s, a, x)?, &[1, count, self.heads, 2 * d])?;
        let q = s.slice(&qg, &[0, 0, 0, 0], &[1, count, self.heads, d])?;
        let gate = s.reshape(
            &s.slice(&qg, &[0, 0, 0, d], &[1, count, self.heads, 2 * d])?,
            &[1, count, self.heads * d],
        )?;
        let q = rotate(&by_head(&s.rms_norm(&q, Some(&layer.q_norm), self.eps)?)?)?;
        let k = s.reshape(&layer.k.linear(s, a, x)?, &[1, count, self.kv_heads, d])?;
        let k = rotate(&by_head(&s.rms_norm(&k, Some(&layer.k_norm), self.eps)?)?)?;
        let v = by_head(&s.reshape(&layer.v.linear(s, a, x)?, &[1, count, self.kv_heads, d])?)?;
        *keys = s.concatenate(&[keys, &k], 2)?;
        *values = s.concatenate(&[values, &v], 2)?;
        let selected = self.selected(&layer.indexer, x, start, rotations, groups, tail)?;
        let mask = match &selected {
            Some(selected) => Mask::Array(selected),
            None if count > 1 => Mask::Causal,
            None => Mask::All,
        };
        let attended = s.attention(&q, keys, values, 1.0 / (d as f32).sqrt(), mask)?;
        let attended = s.reshape(&by_head(&attended)?, &[1, count, self.heads * d])?;
        layer.o.linear(s, a, &s.multiply(&attended, &s.sigmoid(&gate)?)?)
    }

    /// The mixture of experts over `x` (`[1, count, hidden]`).
    fn experts(&self, e: &Experts, x: &Array) -> barz_mlx::Result<Array> {
        let (s, a) = (&self.s, self.a);
        let count = x.shape()[1];
        let x = s.reshape(x, &[count, self.hidden])?;
        let scores = s.softmax(&s.astype(&e.router.linear(s, a, &x)?, dtype::MLX_FLOAT32)?, 1)?;
        let k = self.top_k;
        let chosen = s.slice(&s.argpartition(&s.negative(&scores)?, k - 1, 1)?, &[0, 0], &[count, k])?;
        let weights = s.take_along(&scores, &chosen, 1)?;
        let weights = s.divide(&weights, &s.sum_axis(&weights, 1, true)?)?;
        let weights = s.astype(&weights, a.float)?;
        let routed = s.reshape(&x, &[count, 1, 1, self.hidden])?;
        let gate_up = e.gate_up.linear(s, a, &routed, &chosen)?;
        let width = gate_up.shape()[3] / 2;
        let gate = s.slice(&gate_up, &[0, 0, 0, 0], &[count, k, 1, width])?;
        let up = s.slice(&gate_up, &[0, 0, 0, width], &[count, k, 1, 2 * width])?;
        let down = e.down.linear(s, a, &s.multiply(&self.silu(&gate)?, &up)?, &chosen)?;
        let down = s.reshape(&down, &[count, k, self.hidden])?;
        let routed = s.sum_axis(&s.multiply(&down, &s.expand_dims(&weights, 2)?)?, 1, false)?;
        let shared = e.shared_down.linear(
            s,
            a,
            &s.multiply(
                &self.silu(&e.shared_gate.linear(s, a, &x)?)?,
                &e.shared_up.linear(s, a, &x)?,
            )?,
        )?;
        let shared = s.multiply(&shared, &s.sigmoid(&e.shared_expert_gate.linear(s, a, &x)?)?)?;
        s.reshape(&s.add(&routed, &shared)?, &[1, count, self.hidden])
    }

    /// `inputs` as the decoder starts from them, `[count, hidden]`: each token's embedding,
    /// and those given.
    fn embedded(&self, inputs: &[Input], tokens: &[i64]) -> barz_mlx::Result<Array> {
        let (s, a) = (&self.s, self.a);
        let count = tokens.len() as i32;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let embedded = self.embedding.rows(s, a, &Array::from_i32(&ids, &[count]))?;
        if inputs.iter().all(|i| i.token().is_some()) {
            return Ok(embedded);
        }
        let width = self.hidden as usize;
        let mut rows = vec![0.0; inputs.len() * width];
        let mut given = vec![0; inputs.len()];
        for ((input, row), given) in inputs.iter().zip(rows.chunks_exact_mut(width)).zip(&mut given) {
            match input {
                Input::Token(_) | Input::CausalEmbedding(_) => {}
                Input::Embedding(embedding, _) => {
                    row.copy_from_slice(embedding);
                    *given = 1;
                }
            }
        }
        let rows = s.astype(&Array::from_f32(&rows, &[count, self.hidden]), a.float)?;
        let given = s.astype(&Array::from_i32(&given, &[count, 1]), dtype::MLX_BOOL)?;
        s.select(&given, &rows, &embedded)
    }

    /// The decoder over `inputs`, at the cache's position, which it takes: the cache after
    /// them, the streams after each layer if `layers`, and the last position's logits if
    /// asked.
    fn forward(
        &self,
        inputs: &[Input],
        mut cache: Cache,
        logits: bool,
        mut layers: Option<&mut Vec<Array>>,
    ) -> barz_mlx::Result<(Cache, Option<Array>)> {
        let (s, a) = (&self.s, self.a);
        // An embedding hashes into the PLE's table as the token it stands for.
        let tokens: Vec<i64> = inputs.iter().filter_map(standing).map(i64::from).collect();
        let count = tokens.len() as i32;
        let start = cache.position as i32;
        let places = cache.turned(inputs);
        let mut grouped = std::mem::take(&mut cache.tail);
        grouped.extend(&places);
        let whole = grouped.chunks_exact(self.group as usize);
        cache.tail = whole.remainder().to_vec();
        let firsts: Vec<Turned> = whole.map(|group| group[0]).collect();
        let rotations = Rotations {
            each: self.rotation(&places, 1)?,
            groups: self.rotation(&firsts, self.group)?,
        };
        let embedded = s.reshape(&self.embedded(inputs, &tokens)?, &[1, count, 1, self.hidden])?;
        let mut h = s.reshape(
            &s.broadcast_to(&embedded, &[1, count, self.streams, self.hidden])?,
            &[1, count, self.streams * self.hidden],
        )?;
        for (index, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                h = self.ple(ple, &h, &tokens, &mut cache)?;
            }
            let (input, inject) = self.mixed(&layer.attention_mixing, &h)?;
            let attended = match &layer.attention {
                Attention::Linear(l) => self.linear(l, &input, &mut cache.layers[index])?,
                Attention::Full(f) => self.full(f, &input, start, &rotations, &mut cache.layers[index])?,
            };
            h = self.injected(&h, &attended, &inject.expect("a layer's mixing injects"))?;
            let (input, inject) = self.mixed(&layer.experts_mixing, &h)?;
            let fed = self.experts(&layer.experts, &input)?;
            h = self.injected(&h, &fed, &inject.expect("a layer's mixing injects"))?;
            if let Some(layers) = layers.as_deref_mut() {
                layers.push(h.clone());
            }
        }
        cache.position += inputs.len();
        let last = if logits {
            let width = self.streams * self.hidden;
            let last = s.slice(&h, &[0, count - 1, 0], &[1, count, width])?;
            let (mixed, _) = self.mixed(&self.mixer, &last)?;
            // In 32-bit floats against a rounded output embedding: 16-bit logits of this
            // size are an eighth apart.
            let mixed = if matches!(self.output, Matrix::Quantized(_)) {
                s.astype(&mixed, dtype::MLX_FLOAT32)?
            } else {
                mixed
            };
            Some(self.output.linear(s, a, &mixed)?)
        } else {
            None
        };
        Ok((cache, last))
    }

    /// Whether `inputs` fit after `start` positions and are what the decoder takes: tokens of
    /// the vocabulary, and embeddings of its width that say their places.
    fn check(&self, start: usize, inputs: &[Input]) -> Result<()> {
        if start + inputs.len() > self.max_positions {
            return Err(Error::ContextFull {
                needed: start + inputs.len(),
                max: self.max_positions,
            });
        }
        for input in inputs {
            match input {
                Input::Token(token) => {
                    if *token as usize >= self.vocabulary {
                        return Err(invalid(format!("token {token} is past the vocabulary")));
                    }
                }
                Input::Embedding(embedding, place) => {
                    if embedding.len() != self.hidden as usize {
                        return Err(invalid(format!(
                            "an embedding of {} numbers; the model's are {}",
                            embedding.len(),
                            self.hidden
                        )));
                    }
                    match place {
                        None => return Err(invalid("Qwen4 takes an embedding with its place in its image")),
                        Some(p) if p.token as usize >= self.vocabulary => {
                            return Err(invalid(format!("token {} is past the vocabulary", p.token)));
                        }
                        Some(_) => {}
                    }
                }
                Input::CausalEmbedding(_) => {
                    return Err(invalid("Qwen4 does not take causal audio embeddings"));
                }
            }
        }
        Ok(())
    }

    /// Appends `inputs` to the cache; the logits after the last of them if `logits`.
    fn run(&mut self, inputs: &[Input], logits: bool) -> Result<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        self.check(self.position, inputs)?;
        // A copy of the arrays' references: what fails leaves the cache as it was.
        let mut cache = match &self.cache {
            Some(cache) => cache.clone(),
            None => self.empty().map_err(runtime)?,
        };
        let (before, last) = inputs.split_at((inputs.len() - 1) / RUN_AT_ONCE * RUN_AT_ONCE);
        for part in before.chunks(RUN_AT_ONCE) {
            cache = self.forward(part, cache, false, None).map_err(runtime)?.0;
            barz_mlx::eval(&cache.arrays()).map_err(runtime)?;
        }
        let (cache, last) = self.forward(last, cache, logits, None).map_err(runtime)?;
        match last {
            Some(last) => self.logits = self.s.to_f32(&last).map_err(runtime)?,
            None => barz_mlx::eval(&cache.arrays()).map_err(runtime)?,
        }
        self.position = cache.position;
        self.cache = Some(cache);
        Ok(())
    }

    /// The residual streams after each layer for `inputs` from an empty cache, as 32-bit
    /// floats, layer by layer then position by position: where this decoder parts from the
    /// reference. The cache is left as it was.
    pub fn layer_streams(&self, inputs: &[Input]) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Err(invalid("no inputs, no streams"));
        }
        self.check(0, inputs)?;
        let mut layers = Vec::new();
        self.forward(inputs, self.empty().map_err(runtime)?, false, Some(&mut layers))
            .map_err(runtime)?;
        layers.iter().map(|l| self.s.to_f32(l).map_err(runtime)).collect()
    }
}

impl Cache {
    fn arrays(&self) -> Vec<&Array> {
        let mut all = vec![&self.ple_conv];
        for layer in &self.layers {
            match layer {
                LayerCache::Linear { conv, state } => all.extend([conv, state]),
                LayerCache::Full {
                    keys,
                    values,
                    groups,
                    tail,
                } => all.extend([keys, values, groups, tail]),
            }
        }
        all
    }
}

impl CausalLm for Qwen4Mlx {
    fn max_positions(&self) -> usize {
        self.max_positions
    }

    fn vocab_size(&self) -> usize {
        self.vocabulary
    }

    fn position(&self) -> usize {
        self.position
    }

    /// To the start, to the saved checkpoint's position (consuming it), or where it is: the
    /// linear layers' state holds no other earlier position.
    fn truncate(&mut self, position: usize) -> Result<()> {
        if position == self.position {
            return Ok(());
        }
        if position == 0 {
            self.cache = None;
            self.checkpoint = None;
            self.position = 0;
            return Ok(());
        }
        if self.checkpoint.as_ref().is_some_and(|c| c.position == position) {
            let cp = self.checkpoint.take().expect("checked");
            self.cache = Some(cp);
            self.position = position;
            return Ok(());
        }
        Err(invalid(format!(
            "Qwen4's cache is cut back only to its start or its checkpoint, not to {position} of {}",
            self.position
        )))
    }

    fn rewindable(&self) -> bool {
        false
    }

    fn can_checkpoint(&self) -> bool {
        true
    }

    fn checkpoint(&mut self) -> Result<bool> {
        // Drop any earlier checkpoint first so two never coexist here.
        self.checkpoint = None;
        if let Some(cache) = &self.cache {
            barz_mlx::eval(&cache.arrays()).map_err(runtime)?;
            self.checkpoint = Some(cache.clone());
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn checkpoint_position(&self) -> Option<usize> {
        self.checkpoint.as_ref().map(|c| c.position)
    }

    /// The cache's arrays themselves, not copies: what is run after makes arrays of its
    /// own, and these stay as they are. Includes any checkpoint so `Session::aside`
    /// round-trips both.
    fn save(&mut self) -> Result<Option<Saved>> {
        Ok(Some(Saved(Box::new(SavedQwen4 {
            cache: self.cache.clone(),
            checkpoint: self.checkpoint.clone(),
        }))))
    }

    fn restore(&mut self, saved: &Saved) -> Result<()> {
        let saved = saved
            .0
            .downcast_ref::<SavedQwen4>()
            .ok_or_else(|| invalid("a saved cache that is not this model's"))?;
        self.cache = saved.cache.clone();
        self.checkpoint = saved.checkpoint.clone();
        self.position = saved.cache.as_ref().map_or(0, |c| c.position);
        Ok(())
    }

    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        self.run(&Input::tokens(tokens), false)
    }

    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        self.run(&[Input::Token(token)], true)?;
        Ok(&self.logits)
    }

    /// The token after `token` chosen on the GPU, sparing the logits' way back to the host.
    /// Does not decode ahead: the per-layer embedding hashes the chosen token id on the CPU,
    /// so starting the next pass still waits on reading it back.
    fn decode_choosing(&mut self, token: TokenId, choice: &Choice<'_>) -> Result<TokenId> {
        self.check(self.position, &[Input::Token(token)])?;
        let cache = match &self.cache {
            Some(cache) => cache.clone(),
            None => self.empty().map_err(runtime)?,
        };
        let (cache, logits) = self
            .forward(&[Input::Token(token)], cache, true, None)
            .map_err(runtime)?;
        let logits = logits.expect("asked for");
        let next = mlx::chosen(&self.s, &logits, choice).map_err(runtime)?;
        let mut evals = cache.arrays();
        evals.push(&next);
        barz_mlx::eval(&evals).map_err(runtime)?;
        let next = next.item_u32().map_err(runtime)?;
        self.position = cache.position;
        self.cache = Some(cache);
        Ok(next)
    }

    fn prefill_inputs(&mut self, inputs: &[Input]) -> Result<()> {
        self.run(inputs, false)
    }

    fn decode_input(&mut self, input: &Input) -> Result<&[f32]> {
        self.run(std::slice::from_ref(input), true)?;
        Ok(&self.logits)
    }
}

/// The token that stands where `input` does; none for an embedding that does not say.
fn standing(input: &Input) -> Option<TokenId> {
    match input {
        Input::Token(token) => Some(*token),
        Input::Embedding(_, place) => place.map(|p| p.token),
        Input::CausalEmbedding(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_rule_kernel_matches_scalar_reference_on_the_gpu() {
        let s = Stream::new(Device::Gpu);
        let kernel = Kernel::new(
            "barz_qwen4_delta_rule",
            &["q", "k", "v", "g", "beta", "state_in", "T"],
            &["y", "state_out"],
            DELTA_RULE,
        )
        .unwrap();

        let (count, hk, hv, dk, dv) = (16usize, 4usize, 8usize, 128usize, 128usize);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        };

        let q_vec: Vec<f32> = (0..count * hk * dk).map(|_| next_f32(0.2)).collect();
        let k_vec: Vec<f32> = (0..count * hk * dk).map(|_| next_f32(0.2)).collect();
        let v_vec: Vec<f32> = (0..count * hv * dv).map(|_| next_f32(0.5)).collect();
        let g_vec: Vec<f32> = (0..count * hv).map(|_| 0.8 + next_f32(0.15)).collect();
        let b_vec: Vec<f32> = (0..count * hv).map(|_| 0.5 + next_f32(0.3)).collect();
        let s0_vec: Vec<f32> = (0..hv * dv * dk).map(|_| next_f32(0.1)).collect();

        // Pure-Rust f64 reference.
        let mut state_ref: Vec<f64> = s0_vec.iter().map(|&x| x as f64).collect();
        let mut y_ref = vec![0.0f64; count * hv * dv];
        for t in 0..count {
            for h in 0..hv {
                let kh = h / (hv / hk);
                let g = g_vec[t * hv + h] as f64;
                let beta = b_vec[t * hv + h] as f64;
                for row in 0..dv {
                    let st_off = (h * dv + row) * dk;
                    let mut remembered = 0.0f64;
                    for col in 0..dk {
                        state_ref[st_off + col] *= g;
                        remembered += state_ref[st_off + col] * k_vec[(t * hk + kh) * dk + col] as f64;
                    }
                    let delta = (v_vec[(t * hv + h) * dv + row] as f64 - remembered) * beta;
                    let mut out = 0.0f64;
                    for col in 0..dk {
                        state_ref[st_off + col] += k_vec[(t * hk + kh) * dk + col] as f64 * delta;
                        out += state_ref[st_off + col] * q_vec[(t * hk + kh) * dk + col] as f64;
                    }
                    y_ref[(t * hv + h) * dv + row] = out;
                }
            }
        }

        let q = Array::from_f32(&q_vec, &[1, count as i32, hk as i32, dk as i32]);
        let k = Array::from_f32(&k_vec, &[1, count as i32, hk as i32, dk as i32]);
        let v = Array::from_f32(&v_vec, &[1, count as i32, hv as i32, dv as i32]);
        let g = Array::from_f32(&g_vec, &[1, count as i32, hv as i32]);
        let beta = Array::from_f32(&b_vec, &[1, count as i32, hv as i32]);
        let state = Array::from_f32(&s0_vec, &[1, hv as i32, dv as i32, dk as i32]);

        for (dt, tol_y, tol_s) in [
            (dtype::MLX_FLOAT32, 2e-5f64, 2e-5f64),
            (dtype::MLX_BFLOAT16, 2e-2, 2e-2),
        ] {
            let q_d = s.astype(&q, dt).unwrap();
            let k_d = s.astype(&k, dt).unwrap();
            let v_d = s.astype(&v, dt).unwrap();
            let b_d = s.astype(&beta, dt).unwrap();
            let ran = kernel
                .apply(
                    &s,
                    &[&q_d, &k_d, &v_d, &g, &b_d, &state, &Array::scalar_i32(count as i32)],
                    &[
                        ("InT", Template::Type(dt)),
                        ("Dk", Template::Int(dk as i32)),
                        ("Dv", Template::Int(dv as i32)),
                        ("Hk", Template::Int(hk as i32)),
                        ("Hv", Template::Int(hv as i32)),
                    ],
                    [32, dv as i32, hv as i32],
                    [32, 4, 1],
                    &[
                        (&[1, count as i32, hv as i32, dv as i32], dt),
                        (&[1, hv as i32, dv as i32, dk as i32], dtype::MLX_FLOAT32),
                    ],
                )
                .unwrap();
            let y_got = s.to_f32(&ran[0]).unwrap();
            let s_got = s.to_f32(&ran[1]).unwrap();
            let max_y = y_got
                .iter()
                .zip(&y_ref)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0f64, f64::max);
            let max_s = s_got
                .iter()
                .zip(&state_ref)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_y < tol_y, "dtype {dt}: y max_err {max_y:.3e} >= {tol_y:.3e}");
            assert!(max_s < tol_s, "dtype {dt}: state max_err {max_s:.3e} >= {tol_s:.3e}");
        }
    }
}
