//! Gemma 4 12B (`gemma4_unified`) audio projection on MLX: projects raw 640-sample (40 ms)
//! 16 kHz mono frames directly into language model space through `RMSNorm(eps=1e-6,
//! with_scale=False) -> Linear(640 -> 3840, bias=False)` using
//! `model.embed_audio.embedding_projection.weight`.
//!
//! The single 4.9 MB BF16 projection weight is widened to float32 at load time and always
//! run on the CPU in IEEE float32 in every build (float32, BF16, and 8-bit): MLX's default
//! GPU float32 matmul rounds inputs to 10-bit TF32 (`4.3e-3` relative error here), whereas
//! the CPU runs exact IEEE float32 in milliseconds regardless of `MLX_ENABLE_TF32`, matching
//! transformers' float32 reference under one relative tolerance (`<= 1e-4`). The decoder then
//! casts the resulting causal embeddings to its own working type.

use super::{Array, Device, Stream, config, invalid, runtime};
use crate::causal_lm::Result;
use crate::models::gemma4::audio::{AudioEncoder, Frames, MAX_TOKENS, SAMPLES_PER_TOKEN};
use crate::models::gemma4::{AUDIO, BEGIN_AUDIO, END_AUDIO};
use barz_mlx::dtype;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const PROJECTION: &str = "model.embed_audio.embedding_projection.weight";

/// Gemma 4 12B unified audio projection on MLX, always evaluated in float32.
#[derive(Debug)]
pub struct Gemma4MlxAudio {
    s: Stream,
    /// Transposed projection weight `[640, hidden]` in float32.
    projection_t: Array,
    hidden: usize,
    eps: f32,
}

/// Whether the model in `dir` has Gemma 4 12B unified audio weights
/// (`audio_config.model_type == "gemma4_unified_audio"` and
/// `model.embed_audio.embedding_projection.weight` present in `model.safetensors`).
pub fn present(dir: &Path) -> Result<bool> {
    let config = config(dir)?;
    if config["audio_config"]["model_type"].as_str() != Some("gemma4_unified_audio") {
        return Ok(false);
    }
    let s = Stream::new(Device::Cpu);
    let arrays = s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;
    Ok(arrays.contains_key(PROJECTION))
}

impl Gemma4MlxAudio {
    /// Loads `model.embed_audio.embedding_projection.weight` from `dir`, widened to IEEE
    /// float32 on the CPU.
    pub fn load(dir: &Path) -> Result<Self> {
        let config = config(dir)?;
        let audio = &config["audio_config"];
        let text = &config["text_config"];
        if audio["model_type"].as_str() != Some("gemma4_unified_audio") {
            return Err(invalid(format!(
                "config.json: expected audio_config.model_type \"gemma4_unified_audio\", got {}",
                audio["model_type"]
            )));
        }
        let int = |obj: &serde_json::Value, name: &str| {
            obj[name]
                .as_i64()
                .ok_or_else(|| invalid(format!("config.json: {name} is not a number")))
        };
        let samples_per_token = int(audio, "audio_samples_per_token")? as usize;
        let output_proj_dims = int(audio, "output_proj_dims")? as usize;
        if samples_per_token != SAMPLES_PER_TOKEN || output_proj_dims != SAMPLES_PER_TOKEN {
            return Err(invalid(format!(
                "config.json: unsupported unified audio dims ({samples_per_token}, {output_proj_dims}); expected {SAMPLES_PER_TOKEN}"
            )));
        }
        let boa = int(&config, "boa_token_id")? as u32;
        let audio_id = int(&config, "audio_token_id")? as u32;
        let eoa = int(&config, "eoa_token_index")? as u32;
        if (boa, audio_id, eoa) != (BEGIN_AUDIO, AUDIO, END_AUDIO) {
            return Err(invalid(format!(
                "config.json: unexpected audio token ids ({boa}, {audio_id}, {eoa}); expected ({BEGIN_AUDIO}, {AUDIO}, {END_AUDIO})"
            )));
        }
        let hidden = int(text, "hidden_size")? as usize;
        let eps = audio["rms_norm_eps"]
            .as_f64()
            .ok_or_else(|| invalid("config.json: audio_config.rms_norm_eps is not a number"))? as f32;

        let s = Stream::new(Device::Cpu);
        let mut arrays: BTreeMap<String, Array> =
            s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)?;
        let weight = arrays
            .remove(PROJECTION)
            .ok_or_else(|| invalid(format!("model.safetensors has no {PROJECTION}")))?;
        if weight.shape() != [hidden as i32, SAMPLES_PER_TOKEN as i32] {
            return Err(invalid(format!(
                "{PROJECTION}: expected shape [{hidden}, {SAMPLES_PER_TOKEN}], got {:?}",
                weight.shape()
            )));
        }
        let weight_f32 = s.astype(&weight, dtype::MLX_FLOAT32).map_err(runtime)?;
        let projection_t = s.transpose(&weight_f32, &[1, 0]).map_err(runtime)?;
        barz_mlx::eval(&[&projection_t]).map_err(runtime)?;

        Ok(Gemma4MlxAudio {
            s,
            projection_t,
            hidden,
            eps,
        })
    }
}

impl AudioEncoder for Gemma4MlxAudio {
    fn embed(&mut self, frames: &Frames) -> Result<Vec<Arc<[f32]>>> {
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
        let s = &self.s;
        let n = frames.num_tokens as i32;
        let x = Array::from_f32(&frames.frames, &[n, SAMPLES_PER_TOKEN as i32]);
        let normed = s.rms_norm(&x, None, self.eps).map_err(runtime)?;
        let out = s.matmul(&normed, &self.projection_t).map_err(runtime)?;
        let flat = s.to_f32(&out).map_err(runtime)?;
        Ok(flat.chunks_exact(self.hidden).map(Arc::from).collect())
    }
}
