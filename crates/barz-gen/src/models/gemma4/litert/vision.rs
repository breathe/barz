//! Gemma 4's vision models from a LiteRT-LM bundle: an image's patches to the embeddings the
//! decoder takes in its place.
//!
//! The bundle has three. The encoder, one signature per soft-token budget N (`vision_N`),
//! takes `images [1, 9N, 768]` (16×16×3 pixel patches) and `positions_xy [1, 9N, 2]`, and
//! returns `features [1, N, 768]` with `mask [1, N]`, which soft tokens are the image's
//! (3×3 patches pool into one). The adapter (`vision_adapter_N`) maps the features to the
//! decoder's width, `mm_embedding [1, N, 1536]`. And `eoi` returns the embedding of the
//! end-of-image token.
//!
//! What patches and positions an image becomes, and where its embeddings go in a prompt, is
//! the model family's (`models::gemma4`); this runs the models.

use crate::bundle::{CPU_THREADS, invalid, runtime};
use crate::causal_lm::Result;
use barz_litert::{
    Accelerators, Bool, CompileOptions, CompiledModel, CpuOptions, Environment, EnvironmentOptions, GpuOptions,
    GpuPrecision, TensorBuffer,
};
use barz_litertlm::Bundle;

const ENCODER: &str = "tf_lite_vision_encoder";
const ADAPTER: &str = "tf_lite_vision_adapter";
const END_OF_VISION: &str = "tf_lite_end_of_vision";

/// Floats in a patch: 16×16 pixels, 3 channels.
pub const PATCH_FLOATS: usize = 16 * 16 * 3;
/// Patches that pool into one soft token: 3×3.
pub const PATCHES_PER_TOKEN: usize = 9;

/// How to load the vision models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionOptions {
    pub environment: EnvironmentOptions,
    /// Where the encoder runs. The adapter (one matrix) and the end-of-image embedding run on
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

/// An image encoded: one embedding of the decoder's width per soft token, and which of them
/// are the image's (the rest pad a small image to the budget).
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedImage {
    pub width: usize,
    /// `budget × width` floats.
    pub embeddings: Vec<f32>,
    pub valid: Vec<bool>,
}

impl EncodedImage {
    /// The embeddings of the image's own soft tokens, in order.
    pub fn valid_embeddings(&self) -> impl Iterator<Item = &[f32]> {
        self.embeddings
            .chunks_exact(self.width)
            .zip(&self.valid)
            .filter(|(_, v)| **v)
            .map(|(e, _)| e)
    }
}

/// One budget's signatures and buffers.
#[derive(Debug)]
struct Budget {
    tokens: usize,
    encoder: usize,
    adapter: usize,
    images: TensorBuffer,
    positions: TensorBuffer,
    features: TensorBuffer,
    mask: TensorBuffer,
    /// Whether `images` comes before `positions_xy` among the signature's inputs, and
    /// `features` before `mask` among its outputs: the run passes them in that order, which
    /// bundles differ in (Google's published one has them the other way round).
    images_first: bool,
    features_first: bool,
    soft_tokens: TensorBuffer,
    embeddings: TensorBuffer,
}

/// Gemma 4's vision encoder, adapter and end-of-image embedding, compiled.
#[derive(Debug)]
pub struct Gemma4Vision {
    encoder: CompiledModel,
    adapter: CompiledModel,
    /// Smallest first.
    budgets: Vec<Budget>,
    end_of_image: Vec<f32>,
    width: usize,
}

impl Gemma4Vision {
    /// Compiles the bundle's vision models, their weights mapped from it, with every soft-token
    /// budget the bundle exports.
    pub fn load(bundle: &Bundle, options: VisionOptions) -> Result<Self> {
        let env = Environment::with_options(options.environment).map_err(runtime)?;
        let compile = |model_type: &str, accelerators, cpu: CpuOptions, gpu: &GpuOptions| {
            let model = bundle.model(&env, model_type).map_err(runtime)?;
            let weights = bundle.external_weights(model_type);
            CompiledModel::with_options(
                model,
                &CompileOptions {
                    accelerators,
                    external_weights: Some(&weights),
                    gated_delta_net: false,
                    cpu,
                    gpu: gpu.clone(),
                },
            )
            .map_err(runtime)
        };
        let encoder = compile(ENCODER, options.accelerators, options.cpu, &options.gpu)?;
        let adapter = compile(
            ADAPTER,
            Accelerators::CPU,
            CpuOptions::default(),
            &GpuOptions::default(),
        )?;

        // The end-of-image embedding has no inputs: computed once, here, on the CPU.
        let eoi = compile(
            END_OF_VISION,
            Accelerators::CPU,
            CpuOptions::default(),
            &GpuOptions::default(),
        )?;
        let mut out = eoi.output_buffer(0, 0).map_err(runtime)?;
        eoi.run(0, &[], &mut [&mut out]).map_err(runtime)?;
        let end_of_image = out.read::<f32>().map_err(runtime)?.to_vec();
        let width = end_of_image.len();

        let encoder_signatures = encoder.model().signatures().map_err(runtime)?;
        let adapter_signatures = adapter.model().signatures().map_err(runtime)?;
        let mut budgets = Vec::new();
        for (e, sig) in encoder_signatures.iter().enumerate() {
            let Some(tokens) = sig.key.strip_prefix("vision_").and_then(|n| n.parse::<usize>().ok()) else {
                continue;
            };
            let a = adapter_signatures
                .iter()
                .position(|s| s.key == format!("vision_adapter_{tokens}"))
                .ok_or_else(|| invalid(format!("the vision adapter has no signature for {tokens} soft tokens")))?;
            let at = |tensors: &[barz_litert::TensorInfo], name: &str| {
                tensors
                    .iter()
                    .position(|t| t.name == name)
                    .ok_or_else(|| invalid(format!("{}: no tensor {name:?}", sig.key)))
            };
            let input = |name: &str| encoder.input_buffer(e, at(&sig.inputs, name)?).map_err(runtime);
            let output = |name: &str| encoder.output_buffer(e, at(&sig.outputs, name)?).map_err(runtime);
            budgets.push(Budget {
                tokens,
                encoder: e,
                adapter: a,
                images: input("images")?,
                positions: input("positions_xy")?,
                features: output("features")?,
                mask: output("mask")?,
                images_first: at(&sig.inputs, "images")? < at(&sig.inputs, "positions_xy")?,
                features_first: at(&sig.outputs, "features")? < at(&sig.outputs, "mask")?,
                soft_tokens: adapter.input_buffer(a, 0).map_err(runtime)?,
                embeddings: adapter.output_buffer(a, 0).map_err(runtime)?,
            });
        }
        if budgets.is_empty() {
            return Err(invalid("the vision encoder has no vision_N signature"));
        }
        budgets.sort_by_key(|b| b.tokens);
        Ok(Gemma4Vision {
            encoder,
            adapter,
            budgets,
            end_of_image,
            width,
        })
    }

    /// The soft-token budgets the bundle exports, smallest first.
    pub fn budgets(&self) -> Vec<usize> {
        self.budgets.iter().map(|b| b.tokens).collect()
    }

    /// The embedding of the end-of-image token.
    pub fn end_of_image(&self) -> &[f32] {
        &self.end_of_image
    }

    /// Encodes an image's `patches` (`9 × budget` of [`PATCH_FLOATS`] each) at their
    /// `positions` (an `[x, y]`-shaped pair per patch, as the encoder takes them) with the
    /// signature of `budget` soft tokens.
    pub fn encode(&mut self, budget: usize, patches: &[f32], positions: &[i32]) -> Result<EncodedImage> {
        let b = self
            .budgets
            .iter_mut()
            .find(|b| b.tokens == budget)
            .ok_or_else(|| invalid(format!("no vision signature for {budget} soft tokens")))?;
        let n = budget * PATCHES_PER_TOKEN;
        if patches.len() != n * PATCH_FLOATS || positions.len() != n * 2 {
            return Err(invalid(format!(
                "{budget} soft tokens take {n} patches of {PATCH_FLOATS} floats and {n} positions; given {} floats and {} positions",
                patches.len(),
                positions.len() / 2
            )));
        }
        b.images.write::<f32>().map_err(runtime)?.copy_from_slice(patches);
        b.positions.write::<i32>().map_err(runtime)?.copy_from_slice(positions);
        let inputs = if b.images_first {
            [&b.images, &b.positions]
        } else {
            [&b.positions, &b.images]
        };
        let mut outputs = if b.features_first {
            [&mut b.features, &mut b.mask]
        } else {
            [&mut b.mask, &mut b.features]
        };
        self.encoder.run(b.encoder, &inputs, &mut outputs).map_err(runtime)?;
        b.soft_tokens
            .write::<f32>()
            .map_err(runtime)?
            .copy_from_slice(&b.features.read::<f32>().map_err(runtime)?);
        self.adapter
            .run(b.adapter, &[&b.soft_tokens], &mut [&mut b.embeddings])
            .map_err(runtime)?;
        Ok(EncodedImage {
            width: self.width,
            embeddings: b.embeddings.read::<f32>().map_err(runtime)?.to_vec(),
            valid: b
                .mask
                .read::<Bool>()
                .map_err(runtime)?
                .iter()
                .map(|m| m.get())
                .collect(),
        })
    }
}
