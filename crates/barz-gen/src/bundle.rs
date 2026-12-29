//! A LiteRT-LM bundle's text models on LiteRT, as a [`CausalLm`]: Gemma 4's, Qwen4's, any
//! bundle laid out as LiteRT-LM lays them out.
//!
//! A bundle splits the model in three. The embedder maps a token to its embedding
//! (`[1, 1, 1536]` for Gemma 4 E2B), the per-layer embedder to its per-layer embeddings
//! (`[1, 1, 35, 256]`), and the decoder takes both, for a run of positions, and returns the
//! next token's logits. The decoder has signatures `prefill_{S}` (S rows) and `decode` (one
//! row, with logits), each with these inputs:
//!
//! - `embeddings`, `per_layer_embeddings`: the rows' embeddings; rows past the tokens given
//!   are padding;
//! - `input_pos[S]`: each row's absolute position;
//! - `mask[1, 1, S, C]` (booleans): row `q` attends to cache slot `k` when the row is a token
//!   and `k <= position + q`;
//! - `param_tensor[1, 1, 1, 7]`: `{start, end, end, 0, 0, 0, 0}`, the slots the run writes
//!   (read by the GPU's kernels);
//! - the cache, every tensor named `kv_cache_*`, each an output too.
//!
//! The cache is of two kinds ([`Cache`]). Keys and values (`kv_cache_k_{L}`,
//! `kv_cache_v_{L}`, of each layer that keeps them: 15 of Gemma 4 E2B's 35, 10 of Qwen4's
//! 40) are C slots long, V transposed, and the decoder writes the rows' into them in place:
//! one set of buffers serves every signature, passed as both input and output, indexed by
//! absolute position, and truncating is moving the position back, since the mask hides
//! every slot past it. Every other cache tensor is a state: of a fixed size, written whole
//! by each run (the running state of a layer that attends to no slots, as 30 of Qwen4's do,
//! or an index of the keys). A model with states cannot be cut back, only emptied
//! ([`CausalLm::rewindable`]), takes no padded prefill (a state takes every row), and runs
//! its layers by custom operations barz's LiteRT registers for it.
//!
//! C is a placeholder in the exported model, replaced when the model compiles by the context
//! length asked for (LiteRT's "magic numbers"): a prime (32771 in barz's conversion of Gemma
//! 4, 32003 in Google's published bundle; [`exported_cache_length`]), or, in Qwen4's, four
//! times a prime that is the length of an index of the cache by blocks.
//!
//! A per-layer embedder may read a token with those before it (Qwen4's reads three): its
//! input is then the tokens before, the nearest last, and -1 where there is none.
//!
//! On the GPU ([`Device::Gpu`]) the cache and `param_tensor` are the delegate's external
//! tensors ([`Options::gpu`]): the cache's buffers are bound as outputs only, the inputs
//! passing none, and the kernels write the slots `param_tensor` names. The embedders stay on
//! the CPU. A model with states is not yet run there.

use crate::causal_lm::{CausalLm, Error, Input, Result, Saved, Stages};
use crate::tokenizer::TokenId;
use barz_litert::{
    Accelerators, Bool, CompileOptions, CompiledModel, CpuOptions, ElementType, Environment, EnvironmentOptions,
    GpuOptions, GpuPrecision, MagicNumber, Signature, TensorBuffer, XnnpackFlags,
};
use barz_litertlm::Bundle;
use std::collections::HashMap;

const DECODER: &str = "tf_lite_prefill_decode";
const EMBEDDER: &str = "tf_lite_embedder";
const PER_LAYER_EMBEDDER: &str = "tf_lite_per_layer_embedder";

/// The cache length the bundle's decoder was exported with, a placeholder replaced when it
/// compiles: the length of its decode mask, read before compiling. LiteRT-LM's converter
/// uses a prime so that no other size equals it, and not always the same one (32771 in
/// barz's conversion, 32003 in Google's published bundle).
pub fn exported_cache_length(bundle: &Bundle, environment: &EnvironmentOptions) -> Result<i64> {
    let env = Environment::with_options(environment.clone()).map_err(runtime)?;
    let model = bundle.model(&env, DECODER).map_err(runtime)?;
    let signatures = model.signatures().map_err(runtime)?;
    signatures
        .iter()
        .find(|s| s.key == "decode")
        .and_then(|s| s.inputs.iter().find(|t| t.name == "mask"))
        .and_then(|t| t.ty.dims.last().copied())
        .map(i64::from)
        .ok_or_else(|| invalid("the decoder has no decode signature with a mask"))
}

/// The placeholder a bundle's context length hangs on, and how many of it the context is:
/// the cache length itself when that is the prime (once), or else the length of an index
/// of the cache by blocks (`kv_cache_idx_block_*`, as Qwen4's has), a prime the cache length
/// is a whole multiple of. The context asked for is then that multiple of what replaces it.
fn context_placeholder(bundle: &Bundle, environment: &EnvironmentOptions) -> Result<(i64, i64)> {
    let length = exported_cache_length(bundle, environment)?;
    if is_prime(length) {
        return Ok((length, 1));
    }
    let env = Environment::with_options(environment.clone()).map_err(runtime)?;
    let model = bundle.model(&env, DECODER).map_err(runtime)?;
    let signatures = model.signatures().map_err(runtime)?;
    signatures
        .iter()
        .filter(|s| s.key == "decode")
        .flat_map(|s| &s.inputs)
        .filter(|t| t.name.contains("idx_block"))
        .filter_map(|t| t.ty.dims.get(1).map(|&d| i64::from(d)))
        .find(|&blocks| is_prime(blocks) && length % blocks == 0)
        .map(|blocks| (blocks, length / blocks))
        .ok_or_else(|| {
            invalid(format!(
                "the decoder's cache is {length} long, which is no placeholder, and no index of it is one"
            ))
        })
}

/// Whether `n` is a prime above 10: what LiteRT-LM's converter writes for a size to be
/// replaced when the model compiles.
fn is_prime(n: i64) -> bool {
    n > 10 && n % 2 != 0 && (3..).step_by(2).take_while(|d| d * d <= n).all(|d| n % d != 0)
}

/// The threads a bundle runs on the CPU with by default (measured on Gemma 4), the decoder and the vision encoder
/// alike: one, the only count with which its outputs are exact everywhere. On more, XNNPACK's
/// outputs move: prefill and decoding each token part (by a KL of 0.03 at 4 threads), on the
/// Mac from 3 threads and on the A18 Pro from 2, and on the Mac from 3 they change from run to
/// run. Against the transformers reference 4 threads measure the same as 1. On the M5, 4
/// threads (Google's benchmarks' count) run prefill 2.7 and decode 1.8 times as fast as 1;
/// the GPU, the fast path, is faster still on every device measured.
pub const CPU_THREADS: u32 = 1;

/// How to load a bundle's text models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The positions the cache holds: the context length. Its memory grows with it (E2B's
    /// cache is 36 KiB a position in f32).
    pub max_positions: usize,
    /// The environment's options; the cache length is added to its magic numbers.
    pub environment: EnvironmentOptions,
    /// How the decoder runs on the CPU: by default on [`CPU_THREADS`] threads. Setting
    /// `xnnpack_weight_cache` to a file the app owns is worth it: XNNPACK then packs the
    /// weights once into that file and maps them (on the M5, 1.0 GB after loading instead of
    /// 2.8 GB, and faster loads). The default asks XNNPACK for consistent arithmetic:
    /// otherwise, on x86, it runs a prefill's rows with other kernels than a decode's single
    /// row, and a cache filled by prefill differs from one filled token by token (by a
    /// quarter of the largest logit, on Zen 5). A session's cache reuse rests on their
    /// being the same.
    pub cpu: CpuOptions,
    /// Where the decoder runs. The embedders run on the CPU either way: one token at a time,
    /// a table lookup.
    pub device: Device,
    /// How the decoder runs on the GPU, when it does. The default is LiteRT-LM's for Gemma 4:
    /// the cache and `param_tensor` external (shared by every signature through barz's
    /// buffers), fp32 (LiteRT-LM's GPU default for any model; LiteRT's own on Metal is
    /// fp16), weights converted on the GPU (the delegate takes mapped weights only so) and
    /// shared between signatures.
    pub gpu: GpuOptions,
    /// The most rows a prefill run may take: prefill signatures with more are not used. `None`
    /// is the device's default: 128 on the CPU, every signature on the GPU.
    ///
    /// On the CPU a prefill's working memory grows with its rows times the context length:
    /// with 4096 positions, running `prefill_1024` took the M5's footprint from 1.0 GB to
    /// 6.0 GB, and `prefill_128` alone to 1.5 GB, at the same prefill rate (198 tokens/s). On
    /// the GPU `prefill_1024` is faster (7,900 tokens/s against 5,100) for 0.3 GB more.
    pub max_prefill_rows: Option<usize>,
}

/// Where the decoder runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu,
}

impl Options {
    /// Keeps the programs the GPU delegate compiles for the decoder in `folder`, and loads
    /// them from there the next time (on the M5, Qwen4-35B-A3B opens in 4.8 s for 11.3). They
    /// are kept under a name of the bundle (its path, size and time of change) and of these
    /// GPU options, so other options or another bundle compile their own. Set it after the
    /// GPU options. The folder is the caller's to choose and to clear; a new LiteRT should
    /// start with an empty one. (Metal's own cache of compiled shaders is another matter: a
    /// process that cannot write it compiles every shader again at each load, some 280 s for
    /// Qwen4, and kept programs do not spare that.)
    pub fn keep_gpu_programs(&mut self, folder: &std::path::Path, bundle: &Bundle) -> std::io::Result<()> {
        std::fs::create_dir_all(folder)?;
        let path = bundle.path().canonicalize()?;
        let meta = path.metadata()?;
        let changed = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let name: String = path
            .to_string_lossy()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let options = GpuOptions {
            serialization_dir: None,
            model_cache_key: None,
            ..self.gpu.clone()
        };
        let digest = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            format!("{options:?}").hash(&mut hasher);
            hasher.finish()
        };
        self.gpu.serialization_dir = Some(folder.to_path_buf());
        self.gpu.model_cache_key = Some(format!("{name}_{}_{changed}_{digest:016x}", meta.len()));
        Ok(())
    }
}

impl Default for Options {
    fn default() -> Self {
        let state = || vec!["kv_cache_".to_string(), "param_tensor".to_string()];
        Options {
            max_positions: 4096,
            environment: EnvironmentOptions::default(),
            cpu: CpuOptions {
                xnnpack_flags: Some(XnnpackFlags::DEFAULT | XnnpackFlags::SLOW_CONSISTENT_ARITHMETIC),
                num_threads: Some(CPU_THREADS),
                xnnpack_weight_cache: None,
            },
            device: Device::Cpu,
            max_prefill_rows: None,
            gpu: GpuOptions {
                precision: Some(GpuPrecision::Fp32),
                external_tensor_patterns: state(),
                buffer_storage_tensor_patterns: state(),
                constant_tensors_sharing: Some(true),
                infinite_float_capping: Some(true),
                convert_weights_on_gpu: Some(true),
                allow_src_quantized_fc_conv_ops: Some(true),
                hint_fully_delegated_to_single_delegate: Some(true),
                use_metal_argument_buffers: cfg!(target_os = "macos").then_some(true),
                prefer_texture_weights: cfg!(target_os = "macos").then_some(false),
                serialization_dir: None,
                model_cache_key: None,
            },
        }
    }
}

/// The text models of a LiteRT-LM bundle, on LiteRT, with one sequence's cache.
#[derive(Debug)]
pub struct BundleLm {
    embedder: TokenModel,
    per_layer_embedder: TokenModel,
    decoder: CompiledModel,
    decode: Step,
    /// The prefill signatures, shortest first.
    prefills: Vec<Step>,
    cache: Cache,
    /// The per-layer embedding of `<pad>`, which embedding rows take.
    pad_per_layer: Vec<f32>,
    max_positions: usize,
    position: usize,
    /// The tokens just before `position`, the nearest last (the mark of none for a position
    /// given as an embedding): as many as the per-layer embedder reads before a token.
    recent: Vec<i32>,
    logits: Vec<f32>,
    timings: Timings,
    /// Whether the last input was given by a decode, whose buffers then hold its embeddings.
    decoded: bool,
    /// Whether a cache buffer or state may have been partly written by a failed run or restore.
    /// While set, every operation except `truncate(0)` (which resets the states) and a
    /// succeeding `restore` is refused.
    dirty: bool,
}

/// Where a [`BundleLm`]'s time has gone since it loaded: writing each run's inputs (the
/// embedders, once a token, and the mask and positions), running the decoder, and reading
/// its logits. A delegate may return from a run before the GPU has done it (LiteRT's
/// WebGPU one does), and the wait is then in the reading.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Timings {
    pub inputs: std::time::Duration,
    pub decoder: std::time::Duration,
    pub logits: std::time::Duration,
    /// Positions run, and decoder runs (a prefill of many positions is one).
    pub positions: usize,
    pub runs: usize,
}

/// A model that maps one token to one tensor: the embedder, the per-layer embedder.
#[derive(Debug)]
struct TokenModel {
    compiled: CompiledModel,
    input: TensorBuffer,
    output: TensorBuffer,
    /// Floats in the output.
    width: usize,
    /// Tokens in the input: one, or more for a model that reads a token with those before
    /// it (Qwen4's per-layer embedder reads three).
    window: usize,
}

/// What stands in a window of tokens where there is none: before the sequence's first, and
/// for a position given as an embedding.
const NO_TOKEN: i32 = -1;

impl TokenModel {
    fn load(bundle: &Bundle, env: &Environment, model_type: &str) -> Result<Self> {
        let model = bundle.model(env, model_type).map_err(runtime)?;
        let weights = bundle.external_weights(model_type);
        let compiled = CompiledModel::with_external_weights(model, Accelerators::CPU, &weights).map_err(runtime)?;
        let input = compiled.input_buffer(0, 0).map_err(runtime)?;
        let output = compiled.output_buffer(0, 0).map_err(runtime)?;
        let width = output.tensor_type().map_err(runtime)?.dims.iter().product::<i32>() as usize;
        let window = input.tensor_type().map_err(runtime)?.dims.iter().product::<i32>() as usize;
        Ok(TokenModel {
            compiled,
            input,
            output,
            width,
            window,
        })
    }

    /// Runs the model on `token` (or [`NO_TOKEN`], for a position that is not one), which
    /// follows `before` (the tokens before it, the nearest last, as many as are known), and
    /// copies its output into `out`.
    fn run(&mut self, before: &[i32], token: i32, out: &mut [f32]) -> Result<()> {
        {
            let mut ids = self.input.write::<i32>().map_err(runtime)?;
            let last = ids.len() - 1;
            ids[last] = token;
            // The tokens before it, right-aligned; where there are none, the mark of none.
            for back in 1..=last {
                ids[last - back] = before.len().checked_sub(back).map_or(NO_TOKEN, |i| before[i]);
            }
        }
        self.compiled
            .run(0, &[&self.input], &mut [&mut self.output])
            .map_err(runtime)?;
        out.copy_from_slice(&self.output.read::<f32>().map_err(runtime)?);
        Ok(())
    }
}

/// What a decoder signature's tensor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    Embeddings,
    PerLayerEmbeddings,
    Positions,
    Mask,
    Params,
    Logits,
    /// One of the cache's buffers, written in place.
    Cache(usize),
    /// One of the cache's states: read from one buffer and written whole to another.
    State(usize),
    /// An output this does not read, written to a buffer of its own.
    Unread(usize),
}

/// A decoder signature and the buffers of its own (all but the cache).
#[derive(Debug)]
struct Step {
    signature: usize,
    /// Rows: positions per run.
    rows: usize,
    inputs: Vec<Slot>,
    outputs: Vec<Slot>,
    embeddings: TensorBuffer,
    per_layer_embeddings: TensorBuffer,
    positions: TensorBuffer,
    mask: TensorBuffer,
    params: TensorBuffer,
    logits: Option<TensorBuffer>,
    unread: Vec<TensorBuffer>,
}

impl Step {
    /// Binds signature `index`'s tensors by name, making the cache's buffers when it is the
    /// first to name them.
    fn new(decoder: &CompiledModel, index: usize, sig: &Signature, cache: &mut Cache) -> Result<Self> {
        let mut own = HashMap::new();
        let mut inputs = Vec::new();
        for (i, t) in sig.inputs.iter().enumerate() {
            let slot = match t.name.as_str() {
                "embeddings" => Slot::Embeddings,
                "per_layer_embeddings" => Slot::PerLayerEmbeddings,
                "input_pos" => Slot::Positions,
                "mask" => Slot::Mask,
                "param_tensor" => Slot::Params,
                name if name.starts_with("kv_cache_") => cache.slot(decoder, index, sig, name)?,
                name => return Err(invalid(format!("decoder signature {:?}: an input {name:?}", sig.key))),
            };
            if !matches!(slot, Slot::Cache(_) | Slot::State(_)) {
                own.insert(slot_key(slot), decoder.input_buffer(index, i).map_err(runtime)?);
            }
            inputs.push(slot);
        }
        let mut outputs = Vec::new();
        let mut logits = None;
        let mut unread = Vec::new();
        for (i, t) in sig.outputs.iter().enumerate() {
            outputs.push(match t.name.as_str() {
                "logits" => {
                    logits = Some(decoder.output_buffer(index, i).map_err(runtime)?);
                    Slot::Logits
                }
                name if name.starts_with("kv_cache_") => cache.slot(decoder, index, sig, name)?,
                _ => {
                    unread.push(decoder.output_buffer(index, i).map_err(runtime)?);
                    Slot::Unread(unread.len() - 1)
                }
            });
        }
        let mut take = |slot: Slot| {
            own.remove(slot_key(slot))
                .ok_or_else(|| invalid(format!("decoder signature {:?} has no {slot:?} input", sig.key)))
        };
        let positions = take(Slot::Positions)?;
        let rows = positions.tensor_type().map_err(runtime)?.dims.iter().product::<i32>() as usize;
        Ok(Step {
            signature: index,
            rows,
            embeddings: take(Slot::Embeddings)?,
            per_layer_embeddings: take(Slot::PerLayerEmbeddings)?,
            positions,
            mask: take(Slot::Mask)?,
            params: take(Slot::Params)?,
            inputs,
            outputs,
            logits,
            unread,
        })
    }

    /// Writes this step's inputs for `inputs` at positions `position..`, the rows past them
    /// padding (zero embeddings, fully masked). A token's row is the embedders'; an
    /// embedding's is itself, with `pad_per_layer`, the per-layer embedding of `<pad>`, as
    /// transformers gives an image's soft tokens (or, of an embedder that reads a window of
    /// tokens, what it gives for no token there). `before` is the tokens before `position`,
    /// the nearest last, for an embedder that reads a token with those before it.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &mut self,
        embedder: &mut TokenModel,
        per_layer_embedder: &mut TokenModel,
        pad_per_layer: &[f32],
        before: &[i32],
        inputs: &[Input],
        position: usize,
        cache_length: usize,
    ) -> Result<()> {
        debug_assert!(inputs.len() <= self.rows && position + self.rows <= cache_length);
        {
            let mut rows = self.embeddings.write::<f32>().map_err(runtime)?;
            rows.fill(0.0);
            for (row, input) in rows.chunks_exact_mut(embedder.width).zip(inputs) {
                match input {
                    Input::Token(t) => embedder.run(&[], *t as i32, row)?,
                    Input::Embedding(e, _) | Input::CausalEmbedding(e) => row.copy_from_slice(e),
                }
            }
        }
        {
            let mut rows = self.per_layer_embeddings.write::<f32>().map_err(runtime)?;
            rows.fill(0.0);
            // The tokens so far, each row's own after those before it.
            let mut so_far = before.to_vec();
            for (row, input) in rows.chunks_exact_mut(per_layer_embedder.width).zip(inputs) {
                match input {
                    Input::Token(t) => per_layer_embedder.run(&so_far, *t as i32, row)?,
                    // An embedder that reads the tokens before is asked for this row too,
                    // as the position of no token it is, which is how LiteRT-LM asks it.
                    Input::Embedding(..) if per_layer_embedder.window > 1 => {
                        per_layer_embedder.run(&so_far, NO_TOKEN, row)?
                    }
                    Input::Embedding(..) | Input::CausalEmbedding(_) => {
                        debug_assert_eq!(per_layer_embedder.window, 1);
                        row.copy_from_slice(pad_per_layer);
                    }
                }
                so_far.push(input.token().map_or(NO_TOKEN, |t| t as i32));
            }
        }
        for (q, p) in self.positions.write::<i32>().map_err(runtime)?.iter_mut().enumerate() {
            *p = (position + q) as i32;
        }
        let mut mask = self.mask.write::<Bool>().map_err(runtime)?;
        for (q, row) in mask.chunks_exact_mut(cache_length).enumerate() {
            let attends = if q < inputs.len() { position + q + 1 } else { 0 };
            row[..attends].fill(Bool::TRUE);
            row[attends..].fill(Bool::FALSE);
        }
        let end = (position + inputs.len()) as i32;
        self.params
            .write::<i32>()
            .map_err(runtime)?
            .copy_from_slice(&[position as i32, end, end, 0, 0, 0, 0]);
        Ok(())
    }

    /// Runs this step, reading and updating `cache` in place.
    fn run(&self, decoder: &CompiledModel, cache: &Cache) -> Result<()> {
        let own = |slot: Slot, written: bool| -> &TensorBuffer {
            match slot {
                Slot::Embeddings => &self.embeddings,
                Slot::PerLayerEmbeddings => &self.per_layer_embeddings,
                Slot::Positions => &self.positions,
                Slot::Mask => &self.mask,
                Slot::Params => &self.params,
                Slot::Logits => self.logits.as_ref().expect("bound in new"),
                Slot::Cache(i) => &cache.buffers[i],
                Slot::State(i) if written => &cache.states[i].1,
                Slot::State(i) => &cache.states[i].0,
                Slot::Unread(i) => &self.unread[i],
            }
        };
        // A cache the device keeps is bound through the outputs alone.
        let inputs: Vec<_> = self
            .inputs
            .iter()
            .map(|&s| (!(cache.on_device && matches!(s, Slot::Cache(_)))).then(|| own(s, false)))
            .collect();
        let outputs: Vec<_> = self.outputs.iter().map(|&s| own(s, true)).collect();
        // Safety: no lock on any buffer is alive: `fill` and `logits` release theirs before
        // they return, and `&self` keeps them from being called during the run.
        unsafe { decoder.run_aliased(self.signature, &inputs, &outputs) }.map_err(runtime)
    }
}

/// The cache: what the decoder keeps of the positions it has run, shared by every
/// signature. Its tensors are all named `kv_cache_*`, and are of two kinds:
///
/// - keys and values (`kv_cache_k_*`, `kv_cache_v_*`): a slot a position, written in place,
///   so one buffer is both input and output, and a position is forgotten by masking it;
/// - states (every other: a layer's running state, an index of the keys): of a fixed size,
///   written whole by each run, so each has two buffers, the one a run reads and the one it
///   writes, exchanged after it. What a run wrote over cannot be had back.
#[derive(Debug)]
struct Cache {
    names: HashMap<String, usize>,
    buffers: Vec<TensorBuffer>,
    state_names: HashMap<String, usize>,
    /// Each state's buffers: read, written.
    states: Vec<(TensorBuffer, TensorBuffer)>,
    /// The states kept on the device, among `buffers`: each one buffer, updated in place.
    states_in_place: Vec<usize>,
    /// Whether the device keeps the cache (the GPU's external tensors): its buffers are then
    /// the outputs' and the inputs pass none. Otherwise (the CPU) they are the inputs', passed
    /// as both input and output.
    on_device: bool,
}

impl Cache {
    /// The slot of the cache tensor `name`, making its buffer (zeroed: a masked slot weighs
    /// nothing only if it holds no NaN) from signature `index` when it is the first to name it.
    fn slot(&mut self, decoder: &CompiledModel, index: usize, sig: &Signature, name: &str) -> Result<Slot> {
        if let Some(&slot) = self.names.get(name) {
            return Ok(Slot::Cache(slot));
        }
        if let Some(&state) = self.state_names.get(name) {
            return Ok(Slot::State(state));
        }
        let position = |tensors: &[barz_litert::TensorInfo]| {
            tensors.iter().position(|t| t.name == name).ok_or_else(|| {
                invalid(format!(
                    "decoder signature {:?}: {name:?} is not both input and output",
                    sig.key
                ))
            })
        };
        // On the device a state is kept as the keys and values are: one buffer, bound as an
        // output alone, which the delegate's kernels update where it is.
        if is_state(name) && !self.on_device {
            let mut read = decoder.input_buffer(index, position(&sig.inputs)?).map_err(runtime)?;
            let mut written = decoder.output_buffer(index, position(&sig.outputs)?).map_err(runtime)?;
            zero(&mut read, name)?;
            zero(&mut written, name)?;
            self.states.push((read, written));
            self.state_names.insert(name.to_string(), self.states.len() - 1);
            return Ok(Slot::State(self.states.len() - 1));
        }
        let mut buffer = if self.on_device {
            decoder.output_buffer(index, position(&sig.outputs)?)
        } else {
            decoder.input_buffer(index, position(&sig.inputs)?)
        }
        .map_err(runtime)?;
        zero(&mut buffer, name)?;
        self.buffers.push(buffer);
        if is_state(name) {
            self.states_in_place.push(self.buffers.len() - 1);
        }
        self.names.insert(name.to_string(), self.buffers.len() - 1);
        Ok(Slot::Cache(self.buffers.len() - 1))
    }

    /// After a run: what it wrote of each state is what the next reads.
    fn advance(&mut self) {
        for (read, written) in &mut self.states {
            std::mem::swap(read, written);
        }
    }

    /// Empties every state, as before the sequence's first position.
    fn reset_states(&mut self) -> Result<()> {
        for (read, _) in &mut self.states {
            zero(read, "a state")?;
        }
        for &state in &self.states_in_place {
            zero(&mut self.buffers[state], "a state")?;
        }
        Ok(())
    }

    /// Whether every position can be forgotten by masking: no state holds what it wrote over.
    fn rewindable(&self) -> bool {
        self.states.is_empty() && self.states_in_place.is_empty()
    }
}

/// A cache buffer's bytes, saved.
type Held = Vec<u8>;

/// A cache saved whole ([`CausalLm::save`]): every buffer's values, the position, and the
/// tokens before it. The keys' and values' buffers are saved at their whole length, which
/// grows with the context (Qwen4's are 0.5 MB a thousand positions a layer, int8; Gemma 4
/// E2B's, in barz's conversion, 36 KiB a position in all, f32: 147 MB at 4,096 positions,
/// held for as long as the question on the side takes).
struct SavedCache {
    position: usize,
    recent: Vec<i32>,
    buffers: Vec<Held>,
    states: Vec<Held>,
}

/// Whether the cache tensor `name` is a state: any of the cache but a layer's keys or values.
fn is_state(name: &str) -> bool {
    name.starts_with("kv_cache_") && !(name.starts_with("kv_cache_k_") || name.starts_with("kv_cache_v_"))
}

/// Fills a cache buffer with zeros, whatever it holds: f32 in barz's conversion of Gemma 4,
/// int8 in the bundles Google publishes, which quantize the cache, float16 in Qwen4's indexes.
fn zero(buffer: &mut TensorBuffer, _name: &str) -> Result<()> {
    // Every form a cache is kept in (float32, half floats, int8) is zero as zero bytes.
    buffer.bytes_mut().map_err(runtime)?.fill(0);
    Ok(())
}

/// The key a step's own input is kept under while binding.
fn slot_key(slot: Slot) -> &'static str {
    match slot {
        Slot::Embeddings => "embeddings",
        Slot::PerLayerEmbeddings => "per_layer_embeddings",
        Slot::Positions => "input_pos",
        Slot::Mask => "mask",
        Slot::Params => "param_tensor",
        _ => unreachable!("not an input of the step's own"),
    }
}

impl BundleLm {
    /// Compiles `bundle`'s embedder, per-layer embedder and decoder, their weights mapped
    /// from the bundle, with a cache of `options.max_positions`, emptied.
    pub fn load(bundle: &Bundle, options: Options) -> Result<Self> {
        let Options {
            max_positions,
            mut environment,
            cpu,
            device,
            gpu,
            max_prefill_rows,
        } = options;
        let on_gpu = device == Device::Gpu;
        let max_prefill_rows = max_prefill_rows.or((!on_gpu).then_some(128));
        let (exported, multiple) = context_placeholder(bundle, &environment)?;
        if max_positions == 0 || max_positions as i64 >= exported * multiple || max_positions as i64 % multiple != 0 {
            return Err(invalid(format!(
                "a context of {max_positions} positions; this bundle takes a multiple of {multiple} below {}",
                exported * multiple
            )));
        }
        environment.magic_numbers.push(MagicNumber {
            magic: exported,
            target: max_positions as i64 / multiple,
            signature_prefix: None,
        });
        let env = Environment::with_options(environment).map_err(runtime)?;
        let embedder = TokenModel::load(bundle, &env, EMBEDDER)?;
        let mut per_layer_embedder = TokenModel::load(bundle, &env, PER_LAYER_EMBEDDER)?;
        let model = bundle.model(&env, DECODER).map_err(runtime)?;
        let signatures = model.signatures().map_err(runtime)?;
        let weights = bundle.external_weights(DECODER);
        // A cache with states is that of layers LiteRT runs by custom operations.
        let has_states = signatures.iter().flat_map(|s| &s.inputs).any(|t| is_state(&t.name));
        let decoder = CompiledModel::with_options(
            model,
            &CompileOptions {
                accelerators: if on_gpu { Accelerators::GPU } else { Accelerators::CPU },
                external_weights: Some(&weights),
                gated_delta_net: has_states,
                cpu,
                gpu,
            },
        )
        .map_err(runtime)?;

        let mut cache = Cache {
            names: HashMap::new(),
            buffers: Vec::new(),
            state_names: HashMap::new(),
            states: Vec::new(),
            states_in_place: Vec::new(),
            on_device: on_gpu,
        };
        let mut decode = None;
        let mut prefills = Vec::new();
        for (index, sig) in signatures.iter().enumerate() {
            if sig.key == "decode" {
                decode = Some(Step::new(&decoder, index, sig, &mut cache)?);
            } else if sig.key.starts_with("prefill_") {
                let rows = sig.key["prefill_".len()..].parse::<usize>().unwrap_or(usize::MAX);
                if max_prefill_rows.is_some_and(|max| rows > max) {
                    continue;
                }
                prefills.push(Step::new(&decoder, index, sig, &mut cache)?);
            }
        }
        let decode = decode.ok_or_else(|| invalid("the decoder has no decode signature"))?;
        prefills.sort_by_key(|s| s.rows);
        if decode.rows != 1 || decode.logits.is_none() {
            return Err(invalid("the decode signature takes one row and returns logits"));
        }
        // The cache length the mask has after compiling: the magic number, replaced.
        let mask_dims = decode.mask.tensor_type().map_err(runtime)?.dims;
        if mask_dims.last().map(|&d| d as usize) != Some(max_positions) {
            return Err(invalid(format!(
                "the decode mask is {mask_dims:?} after compiling, not {max_positions} long: \
                 the magic number {exported} did not take"
            )));
        }
        let vocab_size = decode
            .logits
            .as_ref()
            .expect("checked")
            .tensor_type()
            .map_err(runtime)?
            .dims
            .iter()
            .product::<i32>() as usize;
        // The per-layer embedding of `<pad>` (id 0), for rows given as embeddings.
        let mut pad_per_layer = vec![0.0; per_layer_embedder.width];
        per_layer_embedder.run(&[], 0, &mut pad_per_layer)?;

        Ok(BundleLm {
            embedder,
            pad_per_layer,
            per_layer_embedder,
            decoder,
            decode,
            prefills,
            cache,
            max_positions,
            position: 0,
            recent: Vec::new(),
            logits: vec![0.0; vocab_size],
            timings: Timings::default(),
            decoded: false,
            dirty: false,
        })
    }

    /// One slot of a cache buffer: the values at index `slot` of the one axis that is the
    /// cache's length, in the order of the other axes (K is `[.., C, width]`, V transposed).
    fn cache_slot(&self, tensor: &str, slot: usize) -> Result<Vec<f32>> {
        let buffer = &self.cache.buffers[self.cache.names[tensor]];
        let ty = buffer.tensor_type().map_err(runtime)?;
        if ty.element != ElementType::Float32 {
            // Google's published bundle quantizes its cache to int8, with scales kept inside the
            // model: its values cannot be read back as the model's.
            return Err(invalid(format!(
                "{tensor} holds {:?}, not f32: its values are not comparable",
                ty.element
            )));
        }
        let dims: Vec<usize> = ty.dims.iter().map(|&d| d as usize).collect();
        let mut axes = (0..dims.len()).filter(|&a| dims[a] == self.max_positions);
        let (Some(axis), None) = (axes.next(), axes.next()) else {
            return Err(invalid(format!(
                "{tensor} is {dims:?}: which axis is the cache's {} positions cannot be told; \
                 load with another context length",
                self.max_positions
            )));
        };
        let data = buffer.read::<f32>().map_err(runtime)?;
        // Elements one apart along the axis are `stride` apart; those of one index along it
        // come in runs of `stride`, `stride * dims[axis]` apart.
        let stride: usize = dims[axis + 1..].iter().product();
        Ok(data
            .chunks_exact(stride * dims[axis])
            .flat_map(|outer| outer[slot * stride..(slot + 1) * stride].iter().copied())
            .collect())
    }

    /// Where this model's time has gone since it loaded.
    pub fn timings(&self) -> Timings {
        self.timings
    }

    fn check(&self, inputs: &[Input]) -> Result<()> {
        if self.dirty {
            return Err(invalid(
                "the cache was left partly updated after an error; truncate to 0 before running again",
            ));
        }
        if self.position + inputs.len() > self.max_positions {
            return Err(Error::ContextFull {
                needed: self.position + inputs.len(),
                max: self.max_positions,
            });
        }
        for input in inputs {
            match input {
                Input::Token(t) if *t as usize >= self.logits.len() => {
                    return Err(invalid(format!(
                        "token {t} is past the vocabulary of {}",
                        self.logits.len()
                    )));
                }
                Input::Token(_) => {}
                Input::Embedding(e, _) if e.len() != self.embedder.width => {
                    return Err(invalid(format!(
                        "an embedding of {} values; this model's are {}",
                        e.len(),
                        self.embedder.width
                    )));
                }
                Input::Embedding(..) => {}
                Input::CausalEmbedding(_) if self.per_layer_embedder.window > 1 || !self.cache.rewindable() => {
                    return Err(invalid("this LiteRT bundle does not take causal audio embeddings"));
                }
                Input::CausalEmbedding(e) if e.len() != self.embedder.width => {
                    return Err(invalid(format!(
                        "a causal audio embedding of {} values; this model's are {}",
                        e.len(),
                        self.embedder.width
                    )));
                }
                Input::CausalEmbedding(_) => {}
            }
        }
        Ok(())
    }

    /// After a run of `inputs`: the states it wrote are the next run's, and its tokens the
    /// ones before the next position.
    fn ran(&mut self, inputs: &[Input]) {
        self.cache.advance();
        let keep = self.per_layer_embedder.window - 1;
        self.recent
            .extend(inputs.iter().map(|i| i.token().map_or(NO_TOKEN, |t| t as i32)));
        self.recent.drain(..self.recent.len().saturating_sub(keep));
    }

    /// Runs `decode` on `input` at the current position, leaving its logits in its buffer.
    fn decode_step(&mut self, input: &Input) -> Result<()> {
        let (position, length) = (self.position, self.max_positions);
        let start = std::time::Instant::now();
        self.decoded = false;
        self.decode.fill(
            &mut self.embedder,
            &mut self.per_layer_embedder,
            &self.pad_per_layer,
            &self.recent,
            std::slice::from_ref(input),
            position,
            length,
        )?;
        let filled = std::time::Instant::now();
        self.dirty = true;
        self.decode.run(&self.decoder, &self.cache)?;
        self.ran(std::slice::from_ref(input));
        self.timings.inputs += filled - start;
        self.timings.decoder += filled.elapsed();
        self.timings.positions += 1;
        self.timings.runs += 1;
        self.position += 1;
        self.decoded = true;
        self.dirty = false;
        Ok(())
    }
}

/// The stages the bundle's models leave in barz's own buffers: what the embedders gave the
/// decoder for the token, and the keys and values each caching layer wrote for it. What the
/// decoder computes between them stays inside the compiled model.
impl Stages for BundleLm {
    fn stages(&self) -> Vec<String> {
        // A quantized cache (Google's published bundle: int8, scaled inside the model) shows
        // nothing comparable, so only the embeddings are offered then.
        let readable = self
            .cache
            .buffers
            .iter()
            .all(|b| b.tensor_type().is_ok_and(|t| t.element == ElementType::Float32));
        let mut layers: Vec<usize> = self
            .cache
            .names
            .keys()
            .filter(|_| readable)
            .filter_map(|name| name.strip_prefix("kv_cache_k_")?.parse().ok())
            .collect();
        layers.sort_unstable();
        ["embedding".to_string(), "per_layer_embedding".to_string()]
            .into_iter()
            .chain(
                layers
                    .into_iter()
                    .flat_map(|l| [format!("key.{l}"), format!("value.{l}")]),
            )
            .collect()
    }

    fn stage(&mut self, stage: &str) -> Result<Vec<f32>> {
        if !self.decoded {
            return Err(invalid(
                "stages are of the token last decoded, and the last input was not",
            ));
        }
        let cached = |kind: &str, layer: &str| {
            let tensor = format!("kv_cache_{kind}_{layer}");
            self.cache.names.contains_key(&tensor).then_some(tensor)
        };
        let tensor = match stage.split_once('.') {
            None if stage == "embedding" => {
                return Ok(self.decode.embeddings.read::<f32>().map_err(runtime)?.to_vec());
            }
            None if stage == "per_layer_embedding" => {
                return Ok(self
                    .decode
                    .per_layer_embeddings
                    .read::<f32>()
                    .map_err(runtime)?
                    .to_vec());
            }
            Some(("key", layer)) => cached("k", layer),
            Some(("value", layer)) => cached("v", layer),
            _ => None,
        };
        let tensor = tensor.ok_or_else(|| invalid(format!("a bundle on LiteRT shows no stage {stage:?}")))?;
        self.cache_slot(&tensor, self.position - 1)
    }
}

impl CausalLm for BundleLm {
    fn max_positions(&self) -> usize {
        self.max_positions
    }

    fn vocab_size(&self) -> usize {
        self.logits.len()
    }

    fn position(&self) -> usize {
        self.position
    }

    fn truncate(&mut self, position: usize) -> Result<()> {
        match truncate_action(position, self.position, self.dirty, self.cache.rewindable())? {
            TruncateAction::NoOp => return Ok(()),
            TruncateAction::ResetStates => {
                self.dirty = true;
                self.decoded = false;
                self.cache.reset_states()?;
            }
            TruncateAction::MoveOnly => {}
        }
        // The slots past it stay as they are, hidden by the mask until rewritten.
        self.position = position;
        self.recent.clear();
        self.decoded = false;
        self.dirty = false;
        Ok(())
    }

    fn rewindable(&self) -> bool {
        self.cache.rewindable()
    }

    fn save(&mut self) -> Result<Option<Saved>> {
        if self.dirty {
            return Err(invalid(
                "the cache was left partly updated after an error; truncate to 0 before saving",
            ));
        }
        // One that can be cut back is saved too: a question on the side shares nothing with
        // the conversation but its first token, and putting the cache back costs a copy
        // where running the conversation again costs the conversation.
        let keep = |buffer: &TensorBuffer| -> Result<Held> { Ok(buffer.bytes().map_err(runtime)?.to_vec()) };
        Ok(Some(Saved(Box::new(SavedCache {
            position: self.position,
            recent: self.recent.clone(),
            buffers: self.cache.buffers.iter().map(keep).collect::<Result<_>>()?,
            states: self
                .cache
                .states
                .iter()
                .map(|(read, _)| keep(read))
                .collect::<Result<_>>()?,
        }))))
    }

    fn restore(&mut self, saved: &Saved) -> Result<()> {
        let saved = saved
            .0
            .downcast_ref::<SavedCache>()
            .filter(|s| s.buffers.len() == self.cache.buffers.len() && s.states.len() == self.cache.states.len())
            .ok_or_else(|| invalid("a saved cache that is not this model's"))?;
        // Check every buffer's byte length before mutating any of them.
        for (held, buffer) in saved.buffers.iter().zip(&self.cache.buffers) {
            if buffer.size().map_err(runtime)? != held.len() {
                return Err(invalid("a saved cache of another size"));
            }
        }
        for (held, (read, _)) in saved.states.iter().zip(&self.cache.states) {
            if read.size().map_err(runtime)? != held.len() {
                return Err(invalid("a saved cache of another size"));
            }
        }
        let put = |held: &Held, buffer: &mut TensorBuffer| -> Result<()> {
            let mut into = buffer.bytes_mut().map_err(runtime)?;
            if into.len() != held.len() {
                return Err(invalid("a saved cache of another size"));
            }
            into.copy_from_slice(held);
            Ok(())
        };
        // A runtime failure partway through copying leaves earlier buffers overwritten even if
        // `self.position` is still 0, so mark dirty until every buffer and state is restored.
        self.dirty = true;
        self.decoded = false;
        for (held, buffer) in saved.buffers.iter().zip(&mut self.cache.buffers) {
            put(held, buffer)?;
        }
        for (held, (read, _)) in saved.states.iter().zip(&mut self.cache.states) {
            put(held, read)?;
        }
        self.position = saved.position;
        self.recent = saved.recent.clone();
        self.dirty = false;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        self.prefill_inputs(&Input::tokens(tokens))
    }

    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        self.decode_input(&Input::Token(token))
    }

    fn prefill_inputs(&mut self, inputs: &[Input]) -> Result<()> {
        self.check(inputs)?;
        let mut rest = inputs;
        while !rest.is_empty() {
            // The shortest prefill taking the rest at once, or else the longest; only those
            // whose padded rows stay inside the cache.
            let fits = |s: &&Step| self.position + s.rows <= self.max_positions;
            let pick = match self.cache.rewindable() {
                true => self
                    .prefills
                    .iter()
                    .position(|s| fits(&s) && s.rows >= rest.len())
                    .or_else(|| self.prefills.iter().rposition(|s| fits(&s))),
                // A state takes every row a run has, padding too: only runs the rest fills.
                // (LiteRT-LM pads the rest into its shortest prefill all the same; that is not
                // the same computation: docs/decisions.md, Qwen4.)
                false => self.prefills.iter().rposition(|s| fits(&s) && s.rows <= rest.len()),
            };
            let Some(i) = pick else {
                // Too near the cache's end for any prefill: one position at a time.
                self.decode_step(&rest[0])?;
                rest = &rest[1..];
                continue;
            };
            let (position, length) = (self.position, self.max_positions);
            let step = &mut self.prefills[i];
            let (now, later) = rest.split_at(rest.len().min(step.rows));
            let start = std::time::Instant::now();
            self.decoded = false;
            step.fill(
                &mut self.embedder,
                &mut self.per_layer_embedder,
                &self.pad_per_layer,
                &self.recent,
                now,
                position,
                length,
            )?;
            let filled = std::time::Instant::now();
            self.dirty = true;
            step.run(&self.decoder, &self.cache)?;
            self.ran(now);
            self.timings.inputs += filled - start;
            self.timings.decoder += filled.elapsed();
            self.timings.positions += now.len();
            self.timings.runs += 1;
            self.position += now.len();
            self.dirty = false;
            rest = later;
        }
        Ok(())
    }

    fn decode_input(&mut self, input: &Input) -> Result<&[f32]> {
        self.check(std::slice::from_ref(input))?;
        self.decode_step(input)?;
        let reading = std::time::Instant::now();
        let logits = self.decode.logits.as_ref().expect("checked in load");
        self.logits.copy_from_slice(&logits.read::<f32>().map_err(runtime)?);
        self.timings.logits += reading.elapsed();
        Ok(&self.logits)
    }
}

pub(crate) fn runtime(e: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::Runtime(Box::new(e))
}

pub(crate) fn invalid(what: impl Into<String>) -> Error {
    Error::Invalid(what.into())
}

/// How to load a bundle's vision models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionOptions {
    pub environment: EnvironmentOptions,
    /// Where the encoder runs. The adapter (one matrix) and whatever else there is run on
    /// the CPU, as LiteRT-LM runs them.
    pub accelerators: Accelerators,
    /// How the encoder runs on the GPU, when it does. The default is LiteRT-LM's vision
    /// executor's: fp32 (LiteRT's GPU default is fp16, too coarse for the encoder: its output
    /// differed from the CPU's almost entirely) and constants shared between signatures.
    pub gpu: GpuOptions,
    /// How the encoder runs on the CPU, when it does: by default on [`CPU_THREADS`]
    /// threads.
    pub cpu: CpuOptions,
}

impl Default for VisionOptions {
    fn default() -> Self {
        VisionOptions {
            environment: EnvironmentOptions::default(),
            accelerators: Accelerators::CPU,
            cpu: CpuOptions {
                num_threads: Some(CPU_THREADS),
                ..CpuOptions::default()
            },
            gpu: GpuOptions {
                precision: Some(GpuPrecision::Fp32),
                constant_tensors_sharing: Some(true),
                use_metal_argument_buffers: cfg!(target_os = "macos").then_some(true),
                prefer_texture_weights: cfg!(target_os = "macos").then_some(false),
                ..GpuOptions::default()
            },
        }
    }
}

/// What [`BundleLm::truncate`] must do with the cache buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TruncateAction {
    /// Clean cache already at `position`: nothing to touch.
    NoOp,
    /// Non-rewindable cache emptied (or dirty at position 0): zero every state buffer.
    ResetStates,
    /// Rewindable cache cut back (or emptied while dirty): move position and clear `dirty`.
    MoveOnly,
}

fn truncate_action(position: usize, current: usize, dirty: bool, rewindable: bool) -> Result<TruncateAction> {
    if position > current {
        return Err(invalid(format!("truncating to {position}, past the cache's {current}")));
    }
    if dirty && position != 0 {
        return Err(invalid(
            "the cache was left partly updated after an error; truncate to 0 to reset it",
        ));
    }
    if position == current && !dirty {
        return Ok(TruncateAction::NoOp);
    }
    if !rewindable {
        if position != 0 {
            return Err(invalid(format!(
                "truncating to {position}: this model's cache keeps states that cannot be cut back, \
                 only emptied"
            )));
        }
        return Ok(TruncateAction::ResetStates);
    }
    Ok(TruncateAction::MoveOnly)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_non_rewindable_cache_at_position_zero_still_resets_states() {
        // Clean truncate(0) at position 0 is a no-op.
        assert_eq!(truncate_action(0, 0, false, false).unwrap(), TruncateAction::NoOp);
        assert_eq!(truncate_action(0, 0, false, true).unwrap(), TruncateAction::NoOp);

        // After a failed run or partial restore while position is still 0, truncate(0) must
        // genuinely reset states on a non-rewindable cache rather than short-circuiting.
        assert_eq!(truncate_action(0, 0, true, false).unwrap(), TruncateAction::ResetStates);
        assert_eq!(truncate_action(0, 5, true, false).unwrap(), TruncateAction::ResetStates);

        // A dirty rewindable cache clears at 0, and refuses keeping a non-zero prefix.
        assert_eq!(truncate_action(0, 0, true, true).unwrap(), TruncateAction::MoveOnly);
        assert_eq!(truncate_action(0, 5, true, true).unwrap(), TruncateAction::MoveOnly);
        assert!(truncate_action(3, 5, true, true).is_err());
        assert!(truncate_action(5, 5, true, true).is_err());

        // Normal clean transitions stay unchanged.
        assert_eq!(truncate_action(3, 5, false, true).unwrap(), TruncateAction::MoveOnly);
        assert_eq!(truncate_action(5, 5, false, true).unwrap(), TruncateAction::NoOp);
        assert!(truncate_action(3, 5, false, false).is_err());
        assert!(truncate_action(6, 5, false, true).is_err());
    }
}
