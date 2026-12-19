//! Qwen4's vision models from its LiteRT-LM bundle: an image's squares to the embeddings the
//! decoder takes in its place.
//!
//! The bundle has two. The encoder, one signature (`vision_768`: a square image of 768
//! pixels a side fills it), takes `images [1, 576, 3072]` (32×32×3 pixel squares, each 2×2
//! of the model's patches), `positions_xy [1, 576, 2]`, and `images_t1`, shaped as
//! `images`: the model's patches span two frames of a video, and a still image is both. It
//! returns `features [1, 576, 4608]`, a row for each square, and no mask: an image's rows
//! are its squares', first. The adapter (`vision_adapter`) maps them to the decoder's
//! width, `mm_embedding [1, 576, 2048]`.
//!
//! What squares and positions an image becomes, and where its embeddings go in a prompt, is
//! the model family's (`models::qwen4`); this runs the models, as LiteRT-LM's vision
//! executor does: squares past the image's are zero, at position `[-1, -1]`.

use super::image::SQUARE_FLOATS;
use crate::bundle::{VisionOptions, invalid, runtime};
use crate::causal_lm::Result;
use barz_litert::{Accelerators, CompileOptions, CompiledModel, CpuOptions, Environment, GpuOptions, TensorBuffer};
use barz_litertlm::Bundle;
use std::sync::Arc;

const ENCODER: &str = "tf_lite_vision_encoder";
const ADAPTER: &str = "tf_lite_vision_adapter";

/// Whether `bundle` has vision models.
pub fn present(bundle: &Bundle) -> bool {
    bundle.sections.iter().any(|s| s.model_type() == Some(ENCODER))
}

/// Qwen4's vision encoder and adapter, compiled.
#[derive(Debug)]
pub struct Qwen4Vision {
    encoder: CompiledModel,
    adapter: CompiledModel,
    /// The encoder's inputs, in its signature's order, and which of them are what.
    inputs: Vec<TensorBuffer>,
    images: usize,
    second_frame: usize,
    positions: usize,
    features: TensorBuffer,
    soft_tokens: TensorBuffer,
    embeddings: TensorBuffer,
    /// The squares the encoder takes: the most tokens an image can be.
    capacity: usize,
    /// Floats in an embedding: the decoder's width.
    width: usize,
}

impl Qwen4Vision {
    /// Compiles the bundle's vision models, their weights mapped from it.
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

        let signatures = encoder.model().signatures().map_err(runtime)?;
        let [signature] = signatures.as_slice() else {
            return Err(invalid(format!(
                "the vision encoder has {} signatures; Qwen4's has one",
                signatures.len()
            )));
        };
        let at = |name: &str| {
            signature
                .inputs
                .iter()
                .position(|t| t.name == name)
                .ok_or_else(|| invalid(format!("{}: no input {name:?}", signature.key)))
        };
        let (images, second_frame, positions) = (at("images")?, at("images_t1")?, at("positions_xy")?);
        if signature.inputs.len() != 3 || signature.outputs.len() != 1 {
            return Err(invalid(format!(
                "{}: {} inputs and {} outputs; Qwen4's takes an image twice with its positions, and returns its features",
                signature.key,
                signature.inputs.len(),
                signature.outputs.len()
            )));
        }
        let inputs = (0..3)
            .map(|i| encoder.input_buffer(0, i).map_err(runtime))
            .collect::<Result<Vec<_>>>()?;
        let dims = &signature.inputs[images].ty.dims;
        let capacity = dims[1] as usize;
        if dims[2] as usize != SQUARE_FLOATS {
            return Err(invalid(format!(
                "{}: squares of {} floats; Qwen4's are {SQUARE_FLOATS}",
                signature.key, dims[2]
            )));
        }
        let features = encoder.output_buffer(0, 0).map_err(runtime)?;
        let soft_tokens = adapter.input_buffer(0, 0).map_err(runtime)?;
        let embeddings = adapter.output_buffer(0, 0).map_err(runtime)?;
        let rows = embeddings.tensor_type().map_err(runtime)?.dims;
        let width = *rows
            .last()
            .ok_or_else(|| invalid("the vision adapter's output has no shape"))? as usize;
        Ok(Qwen4Vision {
            encoder,
            adapter,
            inputs,
            images,
            second_frame,
            positions,
            features,
            soft_tokens,
            embeddings,
            capacity,
            width,
        })
    }

    /// The most tokens an image can be: the squares the encoder takes.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Encodes two `frames` of a video, or an image as both: each frame's squares
    /// ([`SQUARE_FLOATS`] each) at the `positions` they share (an `[x, y]` pair a square).
    /// An embedding of the decoder's width for each square, in order.
    pub fn encode(&mut self, frames: [&[f32]; 2], positions: &[i32]) -> Result<Vec<Arc<[f32]>>> {
        let n = positions.len() / 2;
        let [squares, second] = frames;
        if n == 0
            || n > self.capacity
            || squares.len() != n * SQUARE_FLOATS
            || second.len() != squares.len()
            || positions.len() != n * 2
        {
            return Err(invalid(format!(
                "frames of {} floats at {n} positions; the encoder takes 1 to {} squares of {SQUARE_FLOATS} floats, in each of two frames",
                squares.len(),
                self.capacity
            )));
        }
        for (frame, squares) in [(self.images, squares), (self.second_frame, second)] {
            let mut input = self.inputs[frame].write::<f32>().map_err(runtime)?;
            input[..squares.len()].copy_from_slice(squares);
            input[squares.len()..].fill(0.0);
        }
        {
            let mut input = self.inputs[self.positions].write::<i32>().map_err(runtime)?;
            input[..positions.len()].copy_from_slice(positions);
            input[positions.len()..].fill(-1);
        }
        let inputs: Vec<&TensorBuffer> = self.inputs.iter().collect();
        self.encoder
            .run(0, &inputs, &mut [&mut self.features])
            .map_err(runtime)?;
        {
            // The image's rows, and zeros past them.
            let features = self.features.read::<f32>().map_err(runtime)?;
            let mut soft_tokens = self.soft_tokens.write::<f32>().map_err(runtime)?;
            let own = n * (features.len() / self.capacity);
            soft_tokens[..own].copy_from_slice(&features[..own]);
            soft_tokens[own..].fill(0.0);
        }
        self.adapter
            .run(0, &[&self.soft_tokens], &mut [&mut self.embeddings])
            .map_err(runtime)?;
        let embeddings = self.embeddings.read::<f32>().map_err(runtime)?;
        Ok(embeddings.chunks_exact(self.width).take(n).map(Arc::from).collect())
    }
}
