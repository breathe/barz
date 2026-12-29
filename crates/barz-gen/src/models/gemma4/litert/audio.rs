//! Gemma 4 E2B's audio models from a LiteRT-LM bundle: log-mel spectrogram
//! ([`crate::models::gemma4::audio::mel_spectrogram`]) to the causal soft-token embeddings the
//! decoder takes in place of `<|audio|>`.
//!
//! The bundle holds three TFLite models:
//! - `tf_lite_audio_encoder_hw` (`audio_N`, e.g. `audio_750`): takes `src_inputs [1, 4N, 128]`
//!   (float32 log-mel frames) and `mask [1, 1, 4N]` (bool), returning `features [1, N, 1536]`
//!   and `mask [1, N]`.
//! - `tf_lite_audio_adapter` (`audio_adapter_N`): maps `features [1, N, 1536]` and
//!   `mask [1, N]` to decoder-width embeddings `features [1, N, 1536]` on the CPU.
//! - `tf_lite_end_of_audio` (`eoa`): returns `eoa_embedding [1, 1, 1536]` on the CPU.

pub use crate::bundle::VisionOptions as AudioOptions;
use crate::bundle::{invalid, runtime};
use crate::causal_lm::Result;
use crate::models::gemma4::audio::{self, AudioEncoder, Frames, MEL_BINS, MelSpectrogram};
use barz_litert::{
    Accelerators, Bool, CompileOptions, CompiledModel, CpuOptions, Environment, GpuOptions, TensorBuffer,
};
use barz_litertlm::{Bundle, SectionType};
use std::sync::Arc;

const ENCODER: &str = "tf_lite_audio_encoder_hw";
const ADAPTER: &str = "tf_lite_audio_adapter";
const END_OF_AUDIO: &str = "tf_lite_end_of_audio";
/// Mel frames consumed per output soft token (two stride-2 subsampling convolutions).
const MEL_FRAMES_PER_TOKEN: usize = 4;

/// Whether `bundle` carries Gemma 4's LiteRT audio encoder, adapter, and end-of-audio models.
pub fn present(bundle: &Bundle) -> bool {
    bundle.section(SectionType::TfliteModel, Some(ENCODER)).is_some()
        && bundle.section(SectionType::TfliteModel, Some(ADAPTER)).is_some()
        && bundle.section(SectionType::TfliteModel, Some(END_OF_AUDIO)).is_some()
}

/// LiteRT accelerator set for [`Gemma4Audio::load`]: on GPU, includes [`Accelerators::CPU`]
/// alongside [`Accelerators::GPU`] so the Conformer's per-channel-quantized `CONV_2D` and
/// `DEPTHWISE_CONV_2D` ops fall back to XNNPACK CPU while the attention and feed-forward
/// layers run on the GPU delegate.
pub fn accelerators(on_gpu: bool) -> Accelerators {
    if on_gpu {
        Accelerators::GPU | Accelerators::CPU
    } else {
        Accelerators::CPU
    }
}

/// An encoded audio clip: decoder-width embeddings and which token slots are valid.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedAudio {
    pub width: usize,
    /// `budget * width` floats.
    pub embeddings: Vec<f32>,
    /// `budget` booleans (`valid_count == mel.num_tokens`).
    pub valid: Vec<bool>,
}

impl EncodedAudio {
    /// The embeddings of the clip's own valid soft tokens, in order.
    pub fn valid_embeddings(&self) -> impl Iterator<Item = &[f32]> {
        self.embeddings
            .chunks_exact(self.width)
            .zip(&self.valid)
            .filter(|(_, v)| **v)
            .map(|(e, _)| e)
    }
}

/// One exported audio token budget's signatures and I/O buffers.
#[derive(Debug)]
struct Budget {
    tokens: usize,
    frames: usize,
    encoder: usize,
    adapter: usize,
    src_inputs: TensorBuffer,
    src_mask: TensorBuffer,
    enc_features: TensorBuffer,
    enc_mask: TensorBuffer,
    src_inputs_first: bool,
    enc_features_first: bool,
    adapter_features: TensorBuffer,
    adapter_mask: TensorBuffer,
    adapter_out: TensorBuffer,
    adapter_features_first: bool,
}

/// Gemma 4 E2B's audio encoder, adapter, and end-of-audio embedding on LiteRT.
#[derive(Debug)]
pub struct Gemma4Audio {
    encoder: CompiledModel,
    adapter: CompiledModel,
    /// Exported budgets sorted smallest first.
    budgets: Vec<Budget>,
    end_of_audio: Vec<f32>,
    width: usize,
}

impl Gemma4Audio {
    /// Compiles the bundle's audio models, mapping their weights from `bundle`, with every
    /// `audio_N` budget the bundle exports.
    pub fn load(bundle: &Bundle, options: AudioOptions) -> Result<Self> {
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
        let eoa = compile(
            END_OF_AUDIO,
            Accelerators::CPU,
            CpuOptions::default(),
            &GpuOptions::default(),
        )?;
        let mut out = eoa.output_buffer(0, 0).map_err(runtime)?;
        eoa.run(0, &[], &mut [&mut out]).map_err(runtime)?;
        let end_of_audio = out.read::<f32>().map_err(runtime)?.to_vec();
        let width = end_of_audio.len();

        let encoder_signatures = encoder.model().signatures().map_err(runtime)?;
        let adapter_signatures = adapter.model().signatures().map_err(runtime)?;
        let mut budgets = Vec::new();
        for (e, sig) in encoder_signatures.iter().enumerate() {
            let Some(tokens) = sig.key.strip_prefix("audio_").and_then(|n| n.parse::<usize>().ok()) else {
                continue;
            };
            let a = adapter_signatures
                .iter()
                .position(|s| s.key == format!("audio_adapter_{tokens}"))
                .ok_or_else(|| invalid(format!("the audio adapter has no signature for {tokens} tokens")))?;
            let asig = &adapter_signatures[a];
            let at = |tensors: &[barz_litert::TensorInfo], name: &str, key: &str| {
                tensors
                    .iter()
                    .position(|t| t.name == name)
                    .ok_or_else(|| invalid(format!("{key}: no tensor {name:?}")))
            };
            let in_src = at(&sig.inputs, "src_inputs", &sig.key)?;
            let in_mask = at(&sig.inputs, "mask", &sig.key)?;
            let out_feat = at(&sig.outputs, "features", &sig.key)?;
            let out_mask = at(&sig.outputs, "mask", &sig.key)?;
            let frames = tokens * MEL_FRAMES_PER_TOKEN;
            let expected_src = [1, frames as i32, MEL_BINS as i32];
            if sig.inputs[in_src].ty.dims != expected_src {
                return Err(invalid(format!(
                    "{}: expected src_inputs {expected_src:?}, got {:?}",
                    sig.key, sig.inputs[in_src].ty.dims
                )));
            }
            let expected_mask = [1, 1, frames as i32];
            if sig.inputs[in_mask].ty.dims != expected_mask {
                return Err(invalid(format!(
                    "{}: expected mask {expected_mask:?}, got {:?}",
                    sig.key, sig.inputs[in_mask].ty.dims
                )));
            }
            let a_feat = at(&asig.inputs, "features", &asig.key)?;
            let a_mask = at(&asig.inputs, "mask", &asig.key)?;
            budgets.push(Budget {
                tokens,
                frames,
                encoder: e,
                adapter: a,
                src_inputs: encoder.input_buffer(e, in_src).map_err(runtime)?,
                src_mask: encoder.input_buffer(e, in_mask).map_err(runtime)?,
                enc_features: encoder.output_buffer(e, out_feat).map_err(runtime)?,
                enc_mask: encoder.output_buffer(e, out_mask).map_err(runtime)?,
                src_inputs_first: in_src < in_mask,
                enc_features_first: out_feat < out_mask,
                adapter_features: adapter.input_buffer(a, a_feat).map_err(runtime)?,
                adapter_mask: adapter.input_buffer(a, a_mask).map_err(runtime)?,
                adapter_out: adapter.output_buffer(a, 0).map_err(runtime)?,
                adapter_features_first: a_feat < a_mask,
            });
        }
        if budgets.is_empty() {
            return Err(invalid("the audio encoder has no audio_N signature"));
        }
        budgets.sort_by_key(|b| b.tokens);
        Ok(Gemma4Audio {
            encoder,
            adapter,
            budgets,
            end_of_audio,
            width,
        })
    }

    /// Exported audio token budgets, smallest first (e.g. `[750]`).
    pub fn budgets(&self) -> Vec<usize> {
        self.budgets.iter().map(|b| b.tokens).collect()
    }

    /// The end-of-audio token embedding from `tf_lite_end_of_audio`.
    pub fn end_of_audio(&self) -> &[f32] {
        &self.end_of_audio
    }

    /// Encodes a precomputed [`MelSpectrogram`], routing strictly by `mel.valid_frames`
    /// (ignoring any multiple-of-128 right padding) and zero-padding to the chosen budget.
    pub fn encode_mel(&mut self, mel: &MelSpectrogram) -> Result<EncodedAudio> {
        if mel.num_bins != MEL_BINS {
            return Err(invalid(format!("expected {MEL_BINS} mel bins, got {}", mel.num_bins)));
        }
        if mel.valid_frames == 0 || mel.num_tokens == 0 {
            return Err(invalid("mel spectrogram has 0 valid frames"));
        }
        let idx = self
            .budgets
            .iter()
            .position(|b| b.frames >= mel.valid_frames && b.tokens >= mel.num_tokens)
            .ok_or_else(|| {
                invalid(format!(
                    "audio needs {} valid mel frames ({} tokens), exceeding largest budget {:?}",
                    mel.valid_frames,
                    mel.num_tokens,
                    self.budgets()
                ))
            })?;
        let b = &mut self.budgets[idx];
        // Copy only valid_frames (never multiple-of-128 overflow); zero-pad the tail.
        let valid_floats = mel.valid_frames * MEL_BINS;
        {
            let mut dst = b.src_inputs.write::<f32>().map_err(runtime)?;
            dst[..valid_floats].copy_from_slice(&mel.features[..valid_floats]);
            dst[valid_floats..].fill(0.0);
        }
        {
            let mut mask = b.src_mask.write::<Bool>().map_err(runtime)?;
            for (dst, &m) in mask[..mel.valid_frames].iter_mut().zip(&mel.mask[..mel.valid_frames]) {
                *dst = Bool::from(m);
            }
            mask[mel.valid_frames..].fill(Bool::FALSE);
        }

        let enc_inputs = if b.src_inputs_first {
            [&b.src_inputs, &b.src_mask]
        } else {
            [&b.src_mask, &b.src_inputs]
        };
        let mut enc_outputs = if b.enc_features_first {
            [&mut b.enc_features, &mut b.enc_mask]
        } else {
            [&mut b.enc_mask, &mut b.enc_features]
        };
        self.encoder
            .run(b.encoder, &enc_inputs, &mut enc_outputs)
            .map_err(runtime)?;

        b.adapter_features
            .write::<f32>()
            .map_err(runtime)?
            .copy_from_slice(&b.enc_features.read::<f32>().map_err(runtime)?);
        let valid: Vec<bool> = {
            let enc_mask = b.enc_mask.read::<Bool>().map_err(runtime)?;
            b.adapter_mask
                .write::<Bool>()
                .map_err(runtime)?
                .copy_from_slice(&enc_mask);
            enc_mask.iter().map(|m| m.get()).collect()
        };

        let adapter_inputs = if b.adapter_features_first {
            [&b.adapter_features, &b.adapter_mask]
        } else {
            [&b.adapter_mask, &b.adapter_features]
        };
        self.adapter
            .run(b.adapter, &adapter_inputs, &mut [&mut b.adapter_out])
            .map_err(runtime)?;

        let embeddings = b.adapter_out.read::<f32>().map_err(runtime)?.to_vec();
        // Confirm the encoder's output mask matches mel.num_tokens exactly (leading true, trailing false).
        let valid_ok = valid.len() == b.tokens
            && valid[..mel.num_tokens].iter().all(|&v| v)
            && valid[mel.num_tokens..].iter().all(|&v| !v);
        if !valid_ok {
            let count = valid.iter().filter(|&&v| v).count();
            return Err(invalid(format!(
                "audio encoder output mask had {count} valid tokens (expected leading {} of {})",
                mel.num_tokens, b.tokens
            )));
        }
        Ok(EncodedAudio {
            width: self.width,
            embeddings,
            valid,
        })
    }
}

impl AudioEncoder for Gemma4Audio {
    fn embed(&mut self, _frames: &Frames) -> Result<Vec<Arc<[f32]>>> {
        Err(invalid(
            "Gemma 4 E2B LiteRT audio takes raw 16 kHz mono samples via embed_samples",
        ))
    }

    fn embed_samples(&mut self, samples: &[f32]) -> Result<Vec<Arc<[f32]>>> {
        let mel = audio::mel_spectrogram(samples).map_err(|e| invalid(e.to_string()))?;
        let encoded = self.encode_mel(&mel)?;
        let rows: Vec<Arc<[f32]>> = encoded.valid_embeddings().map(Arc::from).collect();
        if rows.len() != mel.num_tokens {
            return Err(invalid(format!(
                "audio encoder returned {} rows, expected {}",
                rows.len(),
                mel.num_tokens
            )));
        }
        if rows.iter().any(|r| r.iter().any(|v| !v.is_finite())) {
            return Err(invalid("audio encoder produced non-finite embeddings"));
        }
        Ok(rows)
    }
}
