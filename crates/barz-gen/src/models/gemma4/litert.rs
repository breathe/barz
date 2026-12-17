//! Gemma 4 on LiteRT: the text models of a LiteRT-LM bundle as a [`CausalLm`].
//!
//! A bundle splits the model in three. The embedder maps a token to its embedding
//! (`[1, 1, 1536]` for E2B), the per-layer embedder to its per-layer embeddings
//! (`[1, 1, 35, 256]`), and the decoder takes both, for a run of positions, and returns the
//! next token's logits. The decoder has signatures `prefill_{S}` (S rows, no logits) and
//! `decode` (one row, logits), each with these inputs:
//!
//! - `embeddings`, `per_layer_embeddings`: the rows' embeddings; rows past the tokens given
//!   are padding;
//! - `input_pos[S]`: each row's absolute position;
//! - `mask[1, 1, S, C]` (booleans): row `q` attends to cache slot `k` when the row is a token
//!   and `k <= position + q`;
//! - `param_tensor[1, 1, 1, 7]`: `{start, end, end, 0, 0, 0, 0}`, the slots the run writes
//!   (read by the GPU's kernels);
//! - `kv_cache_k_{L}`, `kv_cache_v_{L}`: the cache of each layer that keeps one (15 of
//!   E2B's 35; the rest reuse theirs), C slots long, V transposed. They are outputs too:
//!   the decoder writes the rows' keys and values into them in place.
//!
//! So one set of cache buffers serves every signature, passed as both input and output, and
//! the cache is indexed by absolute position: truncating is moving the position back, since
//! the mask hides every slot past it. C is a placeholder in the exported model (a prime: 32771
//! in barz's conversion, 32003 in Google's published bundle; [`exported_cache_length`]),
//! replaced when the model compiles by the context length asked for (LiteRT's "magic
//! numbers").
//!
//! On the GPU ([`Device::Gpu`]) the cache and `param_tensor` are the delegate's external
//! tensors ([`Options::gpu`]): the cache's buffers are bound as outputs only, the inputs
//! passing none, and the kernels write the slots `param_tensor` names. The embedders stay on
//! the CPU.

pub mod vision;

use crate::causal_lm::{CausalLm, Error, Input, Result, Stages};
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

/// The threads Gemma 4 runs on the CPU with by default, the decoder and the vision encoder
/// alike: one, the only count with which its outputs are exact everywhere. On more, XNNPACK's
/// outputs move: prefill and decoding each token part (by a KL of 0.03 at 4 threads), on the
/// Mac from 3 threads and on the A18 Pro from 2, and on the Mac from 3 they change from run to
/// run. Against the transformers reference 4 threads measure the same as 1. On the M5, 4
/// threads (Google's benchmarks' count) run prefill 2.7 and decode 1.8 times as fast as 1;
/// the GPU, the fast path, is faster still on every device measured.
pub const CPU_THREADS: u32 = 1;

/// How to load Gemma 4 from a bundle.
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

/// Where Gemma 4's decoder runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu,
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
            },
        }
    }
}

/// Gemma 4's text models from a LiteRT-LM bundle, on LiteRT, with one sequence's cache.
#[derive(Debug)]
pub struct Gemma4LiteRt {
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
    logits: Vec<f32>,
    timings: Timings,
    /// Whether the last input was given by a decode, whose buffers then hold its embeddings.
    decoded: bool,
}

/// Where a [`Gemma4LiteRt`]'s time has gone since it loaded: writing each run's inputs (the
/// embedders, once a token, and the mask and positions) and running the decoder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Timings {
    pub inputs: std::time::Duration,
    pub decoder: std::time::Duration,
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
}

impl TokenModel {
    fn load(bundle: &Bundle, env: &Environment, model_type: &str) -> Result<Self> {
        let model = bundle.model(env, model_type).map_err(runtime)?;
        let weights = bundle.external_weights(model_type);
        let compiled = CompiledModel::with_external_weights(model, Accelerators::CPU, &weights).map_err(runtime)?;
        let input = compiled.input_buffer(0, 0).map_err(runtime)?;
        let output = compiled.output_buffer(0, 0).map_err(runtime)?;
        let width = output.tensor_type().map_err(runtime)?.dims.iter().product::<i32>() as usize;
        Ok(TokenModel {
            compiled,
            input,
            output,
            width,
        })
    }

    /// Runs the model on `token` and copies its output into `out`.
    fn run(&mut self, token: TokenId, out: &mut [f32]) -> Result<()> {
        self.input.write::<i32>().map_err(runtime)?[0] = token as i32;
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
    /// One of the cache's buffers.
    Cache(usize),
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
                name if name.starts_with("kv_cache_") => Slot::Cache(cache.slot(decoder, index, sig, name)?),
                name => return Err(invalid(format!("decoder signature {:?}: an input {name:?}", sig.key))),
            };
            if !matches!(slot, Slot::Cache(_)) {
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
                name if name.starts_with("kv_cache_") => Slot::Cache(cache.slot(decoder, index, sig, name)?),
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
    /// transformers gives an image's soft tokens.
    fn fill(
        &mut self,
        embedder: &mut TokenModel,
        per_layer_embedder: &mut TokenModel,
        pad_per_layer: &[f32],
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
                    Input::Token(t) => embedder.run(*t, row)?,
                    Input::Embedding(e) => row.copy_from_slice(e),
                }
            }
        }
        {
            let mut rows = self.per_layer_embeddings.write::<f32>().map_err(runtime)?;
            rows.fill(0.0);
            for (row, input) in rows.chunks_exact_mut(per_layer_embedder.width).zip(inputs) {
                match input {
                    Input::Token(t) => per_layer_embedder.run(*t, row)?,
                    Input::Embedding(_) => row.copy_from_slice(pad_per_layer),
                }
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
        let own = |slot: Slot| -> &TensorBuffer {
            match slot {
                Slot::Embeddings => &self.embeddings,
                Slot::PerLayerEmbeddings => &self.per_layer_embeddings,
                Slot::Positions => &self.positions,
                Slot::Mask => &self.mask,
                Slot::Params => &self.params,
                Slot::Logits => self.logits.as_ref().expect("bound in new"),
                Slot::Cache(i) => &cache.buffers[i],
                Slot::Unread(i) => &self.unread[i],
            }
        };
        // A cache the device keeps is bound through the outputs alone.
        let inputs: Vec<_> = self
            .inputs
            .iter()
            .map(|&s| (!(cache.on_device && matches!(s, Slot::Cache(_)))).then(|| own(s)))
            .collect();
        let outputs: Vec<_> = self.outputs.iter().map(|&s| own(s)).collect();
        // Safety: no lock on any buffer is alive: `fill` and `logits` release theirs before
        // they return, and `&self` keeps them from being called during the run.
        unsafe { decoder.run_aliased(self.signature, &inputs, &outputs) }.map_err(runtime)
    }
}

/// The KV cache: one buffer per `kv_cache_*` tensor, shared by every signature.
#[derive(Debug)]
struct Cache {
    names: HashMap<String, usize>,
    buffers: Vec<TensorBuffer>,
    /// Whether the device keeps the cache (the GPU's external tensors): its buffers are then
    /// the outputs' and the inputs pass none. Otherwise (the CPU) they are the inputs', passed
    /// as both input and output.
    on_device: bool,
}

impl Cache {
    /// The slot of the cache tensor `name`, making its buffer (zeroed: a masked slot weighs
    /// nothing only if it holds no NaN) from signature `index` when it is the first to name it.
    fn slot(&mut self, decoder: &CompiledModel, index: usize, sig: &Signature, name: &str) -> Result<usize> {
        if let Some(&slot) = self.names.get(name) {
            return Ok(slot);
        }
        let position = |tensors: &[barz_litert::TensorInfo]| {
            tensors.iter().position(|t| t.name == name).ok_or_else(|| {
                invalid(format!(
                    "decoder signature {:?}: {name:?} is not both input and output",
                    sig.key
                ))
            })
        };
        let mut buffer = if self.on_device {
            decoder.output_buffer(index, position(&sig.outputs)?)
        } else {
            decoder.input_buffer(index, position(&sig.inputs)?)
        }
        .map_err(runtime)?;
        // f32 in barz's conversion; int8 in Google's published bundle, which quantizes it.
        match buffer.tensor_type().map_err(runtime)?.element {
            ElementType::Float32 => buffer.write::<f32>().map_err(runtime)?.fill(0.0),
            ElementType::Int8 => buffer.write::<i8>().map_err(runtime)?.fill(0),
            other => return Err(invalid(format!("a {name:?} cache of {other:?}"))),
        }
        self.buffers.push(buffer);
        self.names.insert(name.to_string(), self.buffers.len() - 1);
        Ok(self.buffers.len() - 1)
    }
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

impl Gemma4LiteRt {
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
        let exported = exported_cache_length(bundle, &environment)?;
        if max_positions == 0 || max_positions as i64 >= exported {
            return Err(invalid(format!(
                "a context of {max_positions} positions; this bundle takes 1 to {}",
                exported - 1
            )));
        }
        environment.magic_numbers.push(MagicNumber {
            magic: exported,
            target: max_positions as i64,
            signature_prefix: None,
        });
        let env = Environment::with_options(environment).map_err(runtime)?;
        let embedder = TokenModel::load(bundle, &env, EMBEDDER)?;
        let mut per_layer_embedder = TokenModel::load(bundle, &env, PER_LAYER_EMBEDDER)?;
        let model = bundle.model(&env, DECODER).map_err(runtime)?;
        let signatures = model.signatures().map_err(runtime)?;
        let weights = bundle.external_weights(DECODER);
        let decoder = CompiledModel::with_options(
            model,
            &CompileOptions {
                accelerators: if on_gpu { Accelerators::GPU } else { Accelerators::CPU },
                external_weights: Some(&weights),
                cpu,
                gpu,
            },
        )
        .map_err(runtime)?;

        let mut cache = Cache {
            names: HashMap::new(),
            buffers: Vec::new(),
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
        per_layer_embedder.run(0, &mut pad_per_layer)?;

        Ok(Gemma4LiteRt {
            embedder,
            pad_per_layer,
            per_layer_embedder,
            decoder,
            decode,
            prefills,
            cache,
            max_positions,
            position: 0,
            logits: vec![0.0; vocab_size],
            timings: Timings::default(),
            decoded: false,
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
                Input::Embedding(e) if e.len() != self.embedder.width => {
                    return Err(invalid(format!(
                        "an embedding of {} values; Gemma 4's are {}",
                        e.len(),
                        self.embedder.width
                    )));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Runs `decode` on `input` at the current position, leaving its logits in its buffer.
    fn decode_step(&mut self, input: &Input) -> Result<()> {
        let (position, length) = (self.position, self.max_positions);
        let start = std::time::Instant::now();
        self.decode.fill(
            &mut self.embedder,
            &mut self.per_layer_embedder,
            &self.pad_per_layer,
            std::slice::from_ref(input),
            position,
            length,
        )?;
        let filled = std::time::Instant::now();
        self.decode.run(&self.decoder, &self.cache)?;
        self.timings.inputs += filled - start;
        self.timings.decoder += filled.elapsed();
        self.timings.positions += 1;
        self.timings.runs += 1;
        self.position += 1;
        self.decoded = true;
        Ok(())
    }
}

/// The stages the bundle's models leave in barz's own buffers: what the embedders gave the
/// decoder for the token, and the keys and values each caching layer wrote for it. What the
/// decoder computes between them stays inside the compiled model.
impl Stages for Gemma4LiteRt {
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
        let tensor = tensor.ok_or_else(|| invalid(format!("Gemma 4 on LiteRT shows no stage {stage:?}")))?;
        self.cache_slot(&tensor, self.position - 1)
    }
}

impl CausalLm for Gemma4LiteRt {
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
        if position > self.position {
            return Err(invalid(format!(
                "truncating to {position}, past the cache's {}",
                self.position
            )));
        }
        // The slots past it stay as they are, hidden by the mask until rewritten.
        self.position = position;
        self.decoded = false;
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
            let pick = self
                .prefills
                .iter()
                .position(|s| fits(&s) && s.rows >= rest.len())
                .or_else(|| self.prefills.iter().rposition(|s| fits(&s)));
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
            step.fill(
                &mut self.embedder,
                &mut self.per_layer_embedder,
                &self.pad_per_layer,
                now,
                position,
                length,
            )?;
            let filled = std::time::Instant::now();
            step.run(&self.decoder, &self.cache)?;
            self.timings.inputs += filled - start;
            self.timings.decoder += filled.elapsed();
            self.timings.positions += now.len();
            self.timings.runs += 1;
            self.position += now.len();
            self.decoded = false;
            rest = later;
        }
        Ok(())
    }

    fn decode_input(&mut self, input: &Input) -> Result<&[f32]> {
        self.check(std::slice::from_ref(input))?;
        self.decode_step(input)?;
        let logits = self.decode.logits.as_ref().expect("checked in load");
        self.logits.copy_from_slice(&logits.read::<f32>().map_err(runtime)?);
        Ok(&self.logits)
    }
}

fn runtime(e: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::Runtime(Box::new(e))
}

fn invalid(what: impl Into<String>) -> Error {
    Error::Invalid(what.into())
}
