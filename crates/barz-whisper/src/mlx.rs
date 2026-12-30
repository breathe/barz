//! Whisper encoder-decoder inference on MLX (macOS only), following Hugging Face
//! `transformers`' Apache-2.0 `WhisperForConditionalGeneration`.

use crate::{
    Config, Error, GenerationConfig, PreprocessConfig, Result, TranscribeOptions, Transcript, WhisperTokenizer,
    log_mel_spectrogram,
};
use barz_mlx::{Array, Device, Function, Mask, Stream, dtype};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Precision in which Whisper weights and activations run on MLX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Float32,
    Float16,
    BFloat16,
}

impl Dtype {
    fn mlx(self) -> barz_mlx::Dtype {
        match self {
            Dtype::Float32 => dtype::MLX_FLOAT32,
            Dtype::Float16 => dtype::MLX_FLOAT16,
            Dtype::BFloat16 => dtype::MLX_BFLOAT16,
        }
    }
}

fn runtime(e: barz_mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

fn compile_exact_gelu(device: Device) -> Result<Function> {
    Function::compile(device, move |inputs| {
        let s = Stream::new(device);
        let x = &inputs[0];
        let dt = x.dtype();
        let half = s.astype(&Array::scalar(0.5), dt)?;
        let one = s.astype(&Array::scalar(1.0), dt)?;
        let inv_sqrt2 = s.astype(&Array::scalar(std::f32::consts::FRAC_1_SQRT_2), dt)?;
        let scaled = s.multiply(x, &inv_sqrt2)?;
        let erf = s.erf(&scaled)?;
        let gate = s.multiply(&half, &s.add(&one, &erf)?)?;
        Ok(vec![s.multiply(x, &gate)?])
    })
    .map_err(runtime)
}

#[derive(Debug)]
struct Linear {
    weight_t: Array,
    bias: Option<Array>,
}

impl Linear {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.matmul(x, &self.weight_t)?;
        match &self.bias {
            Some(b) => s.add(&y, b),
            None => Ok(y),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        match &self.bias {
            Some(b) => vec![&self.weight_t, b],
            None => vec![&self.weight_t],
        }
    }
}

#[derive(Debug)]
struct LayerNorm {
    weight: Array,
    bias: Array,
}

impl LayerNorm {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        s.layer_norm(x, &self.weight, &self.bias, 1e-5)
    }

    fn arrays(&self) -> [&Array; 2] {
        [&self.weight, &self.bias]
    }
}

#[derive(Debug)]
struct Conv1d {
    /// `[out_channels, kernel, in_channels]` (MLX OKI layout).
    weight: Array,
    bias: Array,
    stride: i32,
    padding: i32,
}

impl Conv1d {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.conv1d(x, &self.weight, self.stride, self.padding, 1, 1)?;
        s.add(&y, &self.bias)
    }

    fn arrays(&self) -> [&Array; 2] {
        [&self.weight, &self.bias]
    }
}

#[derive(Debug)]
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl Attention {
    fn project_q(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let sh = x.shape();
        let (b, seq) = (sh[0], sh[1]);
        let scale = s.astype(&Array::scalar(self.scale), x.dtype())?;
        let q = s.multiply(&self.q.run(s, x)?, &scale)?;
        s.transpose(&s.reshape(&q, &[b, seq, self.num_heads, self.head_dim])?, &[0, 2, 1, 3])
    }

    fn project_kv(&self, s: &Stream, x: &Array) -> barz_mlx::Result<(Array, Array)> {
        let sh = x.shape();
        let (b, seq) = (sh[0], sh[1]);
        let k = s.transpose(
            &s.reshape(&self.k.run(s, x)?, &[b, seq, self.num_heads, self.head_dim])?,
            &[0, 2, 1, 3],
        )?;
        let v = s.transpose(
            &s.reshape(&self.v.run(s, x)?, &[b, seq, self.num_heads, self.head_dim])?,
            &[0, 2, 1, 3],
        )?;
        Ok((k, v))
    }

    fn run_self(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let sh = x.shape();
        let (b, seq, d) = (sh[0], sh[1], sh[2]);
        let q = self.project_q(s, x)?;
        let (k, v) = self.project_kv(s, x)?;
        let out = s.attention(&q, &k, &v, 1.0, Mask::All)?;
        let out = s.reshape(&s.transpose(&out, &[0, 2, 1, 3])?, &[b, seq, d])?;
        self.o.run(s, &out)
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut all = self.q.arrays();
        all.extend(self.k.arrays());
        all.extend(self.v.arrays());
        all.extend(self.o.arrays());
        all
    }
}

#[derive(Debug)]
struct EncoderLayer {
    norm1: LayerNorm,
    self_attn: Attention,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

#[derive(Debug)]
struct DecoderLayer {
    self_norm: LayerNorm,
    self_attn: Attention,
    cross_norm: LayerNorm,
    cross_attn: Attention,
    ffn_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

/// Cached Whisper encoder output and precomputed decoder cross-attention K/V tensors for one
/// audio window, reusable across multiple prompts or decoding passes.
#[derive(Debug, Clone)]
pub struct EncoderOutput {
    hidden: Array,
    cross_kv: Vec<(Array, Array)>,
}

/// Whisper encoder-decoder model running on MLX.
#[derive(Debug)]
pub struct WhisperMlx {
    s: Stream,
    dtype: Dtype,
    config: Config,
    preprocess: PreprocessConfig,
    generation: GenerationConfig,
    tokenizer: Option<WhisperTokenizer>,
    gelu: Function,
    conv1: Conv1d,
    conv2: Conv1d,
    enc_positions: Array,
    enc_layers: Vec<EncoderLayer>,
    enc_norm: LayerNorm,
    embed_tokens: Array,
    /// `[d_model, vocab_size]` transposed output projection (tied to `embed_tokens` unless
    /// `proj_out.weight` is supplied separately).
    proj_out_t: Array,
    dec_positions: Array,
    dec_layers: Vec<DecoderLayer>,
    dec_norm: LayerNorm,
}

struct Loader<'a> {
    s: &'a Stream,
    mlx_dt: barz_mlx::Dtype,
    tensors: &'a mut BTreeMap<String, Array>,
}

impl<'a> Loader<'a> {
    fn take_raw(&mut self, name: &str) -> Result<Array> {
        self.tensors
            .remove(name)
            .ok_or_else(|| Error::Config(format!("missing tensor {name:?} in safetensors")))
    }

    fn take(&mut self, name: &str, expected: &[i32]) -> Result<Array> {
        let a = self.take_raw(name)?;
        let shape = a.shape();
        if shape != expected {
            return Err(Error::Config(format!(
                "tensor {name:?} has shape {shape:?}, expected {expected:?}"
            )));
        }
        self.s.astype(&a, self.mlx_dt).map_err(runtime)
    }

    fn linear(&mut self, name: &str, in_f: i32, out_f: i32, has_bias: bool) -> Result<Linear> {
        let w = self.take(&format!("{name}.weight"), &[out_f, in_f])?;
        let weight_t = self.s.transpose(&w, &[1, 0]).map_err(runtime)?;
        let bias = if has_bias {
            Some(self.take(&format!("{name}.bias"), &[out_f])?)
        } else {
            None
        };
        Ok(Linear { weight_t, bias })
    }

    fn layer_norm(&mut self, name: &str, dim: i32) -> Result<LayerNorm> {
        Ok(LayerNorm {
            weight: self.take(&format!("{name}.weight"), &[dim])?,
            bias: self.take(&format!("{name}.bias"), &[dim])?,
        })
    }

    fn conv1d(&mut self, name: &str, in_c: i32, out_c: i32, k: i32, stride: i32, padding: i32) -> Result<Conv1d> {
        let raw = self.take_raw(&format!("{name}.weight"))?;
        let shape = raw.shape();
        let weight = if shape == [out_c, in_c, k] {
            let t = self.s.transpose(&raw, &[0, 2, 1]).map_err(runtime)?;
            self.s.astype(&t, self.mlx_dt).map_err(runtime)?
        } else if shape == [out_c, k, in_c] {
            self.s.astype(&raw, self.mlx_dt).map_err(runtime)?
        } else {
            return Err(Error::Config(format!(
                "conv1d {name}.weight has shape {shape:?}, expected [{out_c}, {in_c}, {k}] or [{out_c}, {k}, {in_c}]"
            )));
        };
        let bias = self.take(&format!("{name}.bias"), &[out_c])?;
        Ok(Conv1d {
            weight,
            bias,
            stride,
            padding,
        })
    }

    fn attention(&mut self, name: &str, d: i32, heads: i32) -> Result<Attention> {
        let head_dim = d / heads;
        Ok(Attention {
            q: self.linear(&format!("{name}.q_proj"), d, d, true)?,
            k: self.linear(&format!("{name}.k_proj"), d, d, false)?,
            v: self.linear(&format!("{name}.v_proj"), d, d, true)?,
            o: self.linear(&format!("{name}.out_proj"), d, d, true)?,
            num_heads: heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }
}

fn load_safetensors_dir(s: &Stream, dir: &Path) -> Result<BTreeMap<String, Array>> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let bytes = std::fs::read(&index_path).map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Config(format!("invalid {}: {e}", index_path.display())))?;
        let map = v
            .get("weight_map")
            .and_then(|x| x.as_object())
            .ok_or_else(|| Error::Config("model.safetensors.index.json missing weight_map".into()))?;
        let mut shards = BTreeSet::new();
        for fname in map.values() {
            if let Some(f) = fname.as_str() {
                shards.insert(f.to_owned());
            }
        }
        let mut all = BTreeMap::new();
        for shard in shards {
            let loaded = s.load_safetensors(&dir.join(&shard)).map_err(runtime)?;
            all.extend(loaded);
        }
        Ok(all)
    } else {
        s.load_safetensors(&dir.join("model.safetensors")).map_err(runtime)
    }
}

impl WhisperMlx {
    /// Loads a Whisper checkpoint directory containing `config.json`, `preprocessor_config.json`,
    /// `generation_config.json`, tokenizer files, and `model.safetensors`.
    pub fn load(dir: &Path, device: Device, dt: Dtype) -> Result<Self> {
        let config = Config::from_dir(dir)?;
        let preprocess = PreprocessConfig::from_dir(dir, config.num_mel_bins)?;
        let generation = GenerationConfig::from_dir(dir, &config)?;
        let tokenizer = WhisperTokenizer::from_dir(dir)?;
        let s = Stream::new(device);
        let mut tensors = load_safetensors_dir(&s, dir)?;
        Self::from_tensors(
            config,
            preprocess,
            generation,
            Some(tokenizer),
            &mut tensors,
            device,
            dt,
        )
    }

    /// Builds a `WhisperMlx` instance directly from an in-memory safetensors map.
    pub fn from_tensors(
        config: Config,
        preprocess: PreprocessConfig,
        mut generation: GenerationConfig,
        tokenizer: Option<WhisperTokenizer>,
        tensors: &mut BTreeMap<String, Array>,
        device: Device,
        dt: Dtype,
    ) -> Result<Self> {
        if generation.no_speech_token_id.is_none() {
            generation.no_speech_token_id = tokenizer.as_ref().and_then(|t| t.token_id("<|nospeech|>"));
        }
        if preprocess.feature_size != config.num_mel_bins {
            return Err(Error::Config(format!(
                "preprocessor feature_size ({}) != config num_mel_bins ({})",
                preprocess.feature_size, config.num_mel_bins
            )));
        }
        let expected_frames = config.max_source_positions * 2;
        if preprocess.nb_max_frames != expected_frames {
            return Err(Error::Config(format!(
                "preprocessor nb_max_frames ({}) != 2 * max_source_positions ({expected_frames})",
                preprocess.nb_max_frames
            )));
        }

        let s = Stream::new(device);
        let mlx_dt = dt.mlx();
        let mut loader = Loader { s: &s, mlx_dt, tensors };

        let d = config.d_model as i32;
        let enc_ffn = config.encoder_ffn_dim as i32;
        let dec_ffn = config.decoder_ffn_dim as i32;
        let enc_heads = config.encoder_attention_heads as i32;
        let dec_heads = config.decoder_attention_heads as i32;
        let mels = config.num_mel_bins as i32;
        let src_pos = config.max_source_positions as i32;
        let tgt_pos = config.max_target_positions as i32;
        let vocab = config.vocab_size as i32;

        let conv1 = loader.conv1d("model.encoder.conv1", mels, d, 3, 1, 1)?;
        let conv2 = loader.conv1d("model.encoder.conv2", d, d, 3, 2, 1)?;
        let enc_positions = loader.take("model.encoder.embed_positions.weight", &[src_pos, d])?;

        let mut enc_layers = Vec::with_capacity(config.encoder_layers);
        for i in 0..config.encoder_layers {
            let lp = format!("model.encoder.layers.{i}");
            enc_layers.push(EncoderLayer {
                norm1: loader.layer_norm(&format!("{lp}.self_attn_layer_norm"), d)?,
                self_attn: loader.attention(&format!("{lp}.self_attn"), d, enc_heads)?,
                norm2: loader.layer_norm(&format!("{lp}.final_layer_norm"), d)?,
                fc1: loader.linear(&format!("{lp}.fc1"), d, enc_ffn, true)?,
                fc2: loader.linear(&format!("{lp}.fc2"), enc_ffn, d, true)?,
            });
        }
        let enc_norm = loader.layer_norm("model.encoder.layer_norm", d)?;

        let embed_tokens = loader.take("model.decoder.embed_tokens.weight", &[vocab, d])?;
        let proj_out_t = if loader.tensors.contains_key("proj_out.weight") {
            let w = loader.take("proj_out.weight", &[vocab, d])?;
            s.transpose(&w, &[1, 0]).map_err(runtime)?
        } else {
            s.transpose(&embed_tokens, &[1, 0]).map_err(runtime)?
        };
        let dec_positions = loader.take("model.decoder.embed_positions.weight", &[tgt_pos, d])?;

        let mut dec_layers = Vec::with_capacity(config.decoder_layers);
        for i in 0..config.decoder_layers {
            let lp = format!("model.decoder.layers.{i}");
            dec_layers.push(DecoderLayer {
                self_norm: loader.layer_norm(&format!("{lp}.self_attn_layer_norm"), d)?,
                self_attn: loader.attention(&format!("{lp}.self_attn"), d, dec_heads)?,
                cross_norm: loader.layer_norm(&format!("{lp}.encoder_attn_layer_norm"), d)?,
                cross_attn: loader.attention(&format!("{lp}.encoder_attn"), d, dec_heads)?,
                ffn_norm: loader.layer_norm(&format!("{lp}.final_layer_norm"), d)?,
                fc1: loader.linear(&format!("{lp}.fc1"), d, dec_ffn, true)?,
                fc2: loader.linear(&format!("{lp}.fc2"), dec_ffn, d, true)?,
            });
        }
        let dec_norm = loader.layer_norm("model.decoder.layer_norm", d)?;
        let gelu = compile_exact_gelu(device)?;

        let model = Self {
            s,
            dtype: dt,
            config,
            preprocess,
            generation,
            tokenizer,
            gelu,
            conv1,
            conv2,
            enc_positions,
            enc_layers,
            enc_norm,
            embed_tokens,
            proj_out_t,
            dec_positions,
            dec_layers,
            dec_norm,
        };
        model.eval_weights()?;
        Ok(model)
    }

    fn eval_weights(&self) -> Result<()> {
        let mut evals: Vec<&Array> = Vec::new();
        evals.extend(self.conv1.arrays());
        evals.extend(self.conv2.arrays());
        evals.push(&self.enc_positions);
        for l in &self.enc_layers {
            evals.extend(l.norm1.arrays());
            evals.extend(l.self_attn.arrays());
            evals.extend(l.norm2.arrays());
            evals.extend(l.fc1.arrays());
            evals.extend(l.fc2.arrays());
        }
        evals.extend(self.enc_norm.arrays());
        evals.push(&self.embed_tokens);
        evals.push(&self.proj_out_t);
        evals.push(&self.dec_positions);
        for l in &self.dec_layers {
            evals.extend(l.self_norm.arrays());
            evals.extend(l.self_attn.arrays());
            evals.extend(l.cross_norm.arrays());
            evals.extend(l.cross_attn.arrays());
            evals.extend(l.ffn_norm.arrays());
            evals.extend(l.fc1.arrays());
            evals.extend(l.fc2.arrays());
        }
        evals.extend(self.dec_norm.arrays());
        barz_mlx::eval(&evals).map_err(runtime)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn preprocess_config(&self) -> &PreprocessConfig {
        &self.preprocess
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        &self.generation
    }

    pub fn tokenizer(&self) -> Option<&WhisperTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Runs the Whisper audio encoder on time-major log-mel features `[nb_max_frames * num_mel_bins]`
    /// and precomputes cross-attention K/V projections for every decoder layer.
    pub fn encode_mel(&self, mel_time_major: &[f32]) -> Result<EncoderOutput> {
        let frames = self.preprocess.nb_max_frames;
        let mels = self.config.num_mel_bins;
        if mel_time_major.len() != frames * mels {
            return Err(Error::Input(format!(
                "expected {} mel floats for {frames}x{mels}, got {}",
                frames * mels,
                mel_time_major.len()
            )));
        }
        let s = &self.s;
        let dt = self.dtype.mlx();
        let x = s
            .astype(&Array::from_f32(mel_time_major, &[1, frames as i32, mels as i32]), dt)
            .map_err(runtime)?;
        let h = self.conv1.run(s, &x).map_err(runtime)?;
        let h = self.gelu.call(&[&h]).map_err(runtime)?.remove(0);
        let h = self.conv2.run(s, &h).map_err(runtime)?;
        let h = self.gelu.call(&[&h]).map_err(runtime)?.remove(0);
        let mut h = s.add(&h, &self.enc_positions).map_err(runtime)?;

        let f16_clamp = if self.dtype == Dtype::Float16 {
            let lo = s.astype(&Array::scalar(-64_504.0), dt).map_err(runtime)?;
            let hi = s.astype(&Array::scalar(64_504.0), dt).map_err(runtime)?;
            Some((lo, hi))
        } else {
            None
        };

        for layer in &self.enc_layers {
            let residual = h.clone();
            let normed = layer.norm1.run(s, &h).map_err(runtime)?;
            let attn = layer.self_attn.run_self(s, &normed).map_err(runtime)?;
            h = s.add(&residual, &attn).map_err(runtime)?;

            let residual = h.clone();
            let normed = layer.norm2.run(s, &h).map_err(runtime)?;
            let ff = layer.fc1.run(s, &normed).map_err(runtime)?;
            let ff = self.gelu.call(&[&ff]).map_err(runtime)?.remove(0);
            let ff = layer.fc2.run(s, &ff).map_err(runtime)?;
            h = s.add(&residual, &ff).map_err(runtime)?;

            if let Some((lo, hi)) = &f16_clamp {
                h = s.minimum(&s.maximum(&h, lo).map_err(runtime)?, hi).map_err(runtime)?;
            }
        }
        let hidden = self.enc_norm.run(s, &h).map_err(runtime)?;

        let mut cross_kv = Vec::with_capacity(self.dec_layers.len());
        for layer in &self.dec_layers {
            cross_kv.push(layer.cross_attn.project_kv(s, &hidden).map_err(runtime)?);
        }
        let mut evals: Vec<&Array> = vec![&hidden];
        for (k, v) in &cross_kv {
            evals.push(k);
            evals.push(v);
        }
        barz_mlx::eval(&evals).map_err(runtime)?;
        Ok(EncoderOutput { hidden, cross_kv })
    }

    /// Computes log-mel features and encodes 16 kHz mono float32 audio (refusing empty,
    /// non-finite, or `> 30 s` audio).
    pub fn encode_audio(&self, samples: &[f32]) -> Result<EncoderOutput> {
        let mel = log_mel_spectrogram(samples, &self.preprocess)?;
        self.encode_mel(&mel)
    }

    /// Reads the encoder's `[max_source_positions * d_model]` hidden states as float32 (for
    /// reference parity checks).
    pub fn encoder_hidden_f32(&self, enc: &EncoderOutput) -> Result<Vec<f32>> {
        self.s.to_f32(&enc.hidden).map_err(runtime)
    }

    /// Runs the decoder without caching over `decoder_input_ids` and returns `[seq_len * vocab_size]`
    /// float32 logits (for exact parity verification against PyTorch).
    pub fn decode_logits(&self, enc: &EncoderOutput, decoder_input_ids: &[i32]) -> Result<Vec<f32>> {
        let seq = decoder_input_ids.len();
        if seq == 0 || seq > self.config.max_target_positions {
            return Err(Error::Input(format!(
                "decoder_input_ids length {seq} out of range 1..={}",
                self.config.max_target_positions
            )));
        }
        let s = &self.s;
        let dt = self.dtype.mlx();
        let d = self.config.d_model as i32;
        let seq_i = seq as i32;
        let mut h = self.embed_decoder_tokens(decoder_input_ids, 0)?;

        for (idx, layer) in self.dec_layers.iter().enumerate() {
            let residual = h.clone();
            let normed = layer.self_norm.run(s, &h).map_err(runtime)?;
            let q = layer.self_attn.project_q(s, &normed).map_err(runtime)?;
            let (k, v) = layer.self_attn.project_kv(s, &normed).map_err(runtime)?;
            let mask = if seq > 1 { Mask::Causal } else { Mask::All };
            let sa = s.attention(&q, &k, &v, 1.0, mask).map_err(runtime)?;
            let sa = s
                .reshape(&s.transpose(&sa, &[0, 2, 1, 3]).map_err(runtime)?, &[1, seq_i, d])
                .map_err(runtime)?;
            h = s
                .add(&residual, &layer.self_attn.o.run(s, &sa).map_err(runtime)?)
                .map_err(runtime)?;

            let residual = h.clone();
            let normed = layer.cross_norm.run(s, &h).map_err(runtime)?;
            let cq = layer.cross_attn.project_q(s, &normed).map_err(runtime)?;
            let (ref ck, ref cv) = enc.cross_kv[idx];
            let ca = s.attention(&cq, ck, cv, 1.0, Mask::All).map_err(runtime)?;
            let ca = s
                .reshape(&s.transpose(&ca, &[0, 2, 1, 3]).map_err(runtime)?, &[1, seq_i, d])
                .map_err(runtime)?;
            h = s
                .add(&residual, &layer.cross_attn.o.run(s, &ca).map_err(runtime)?)
                .map_err(runtime)?;

            let residual = h.clone();
            let normed = layer.ffn_norm.run(s, &h).map_err(runtime)?;
            let ff = layer.fc1.run(s, &normed).map_err(runtime)?;
            let ff = self.gelu.call(&[&ff]).map_err(runtime)?.remove(0);
            let ff = layer.fc2.run(s, &ff).map_err(runtime)?;
            h = s.add(&residual, &ff).map_err(runtime)?;
        }
        let h = self.dec_norm.run(s, &h).map_err(runtime)?;
        let logits = s.matmul(&h, &self.proj_out_t).map_err(runtime)?;
        let _ = dt;
        s.to_f32(&logits).map_err(runtime)
    }

    fn embed_decoder_tokens(&self, ids: &[i32], offset: usize) -> Result<Array> {
        let s = &self.s;
        let len = ids.len() as i32;
        let d = self.config.d_model as i32;
        let vocab = self.config.vocab_size as i32;
        for &id in ids {
            if id < 0 || id >= vocab {
                return Err(Error::Input(format!("decoder token id {id} out of range 0..{vocab}")));
            }
        }
        let idx = Array::from_i32(ids, &[1, len]);
        let mut emb = s.take(&self.embed_tokens, &idx, 0).map_err(runtime)?;
        if self.config.scale_embedding {
            let scale = s
                .astype(&Array::scalar((self.config.d_model as f32).sqrt()), emb.dtype())
                .map_err(runtime)?;
            emb = s.multiply(&emb, &scale).map_err(runtime)?;
        }
        let off = offset as i32;
        let pos = s
            .slice(&self.dec_positions, &[off, 0], &[off + len, d])
            .map_err(runtime)?;
        s.add(&emb, &pos).map_err(runtime)
    }

    /// Runs one KV-cached decoder forward pass (prefill or single-token step) and returns the
    /// last-position `[vocab_size]` float32 logits plus optional unsuppressed logits at
    /// `extra_pos` (e.g. `<|startoftranscript|>` for `no_speech_prob`).
    fn decode_cached_step(
        &self,
        enc: &EncoderOutput,
        ids: &[i32],
        offset: usize,
        kv_cache: &mut [(Array, Array)],
        extra_pos: Option<usize>,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let s = &self.s;
        let seq = ids.len() as i32;
        let d = self.config.d_model as i32;
        let off = offset as i32;
        let end = off + seq;
        let mut h = self.embed_decoder_tokens(ids, offset)?;

        for (idx, layer) in self.dec_layers.iter().enumerate() {
            let heads = layer.self_attn.num_heads;
            let hd = layer.self_attn.head_dim;

            let residual = h.clone();
            let normed = layer.self_norm.run(s, &h).map_err(runtime)?;
            let q = layer.self_attn.project_q(s, &normed).map_err(runtime)?;
            let (new_k, new_v) = layer.self_attn.project_kv(s, &normed).map_err(runtime)?;

            let (cache_k, cache_v) = &mut kv_cache[idx];
            let prev_k = std::mem::replace(cache_k, Array::scalar(0.0));
            let prev_v = std::mem::replace(cache_v, Array::scalar(0.0));
            *cache_k = s
                .slice_update(prev_k, &new_k, &[0, 0, off, 0], &[1, heads, end, hd])
                .map_err(runtime)?;
            *cache_v = s
                .slice_update(prev_v, &new_v, &[0, 0, off, 0], &[1, heads, end, hd])
                .map_err(runtime)?;

            let k_view = s.slice(cache_k, &[0, 0, 0, 0], &[1, heads, end, hd]).map_err(runtime)?;
            let v_view = s.slice(cache_v, &[0, 0, 0, 0], &[1, heads, end, hd]).map_err(runtime)?;
            let mask = if seq > 1 { Mask::Causal } else { Mask::All };
            let sa = s.attention(&q, &k_view, &v_view, 1.0, mask).map_err(runtime)?;
            let sa = s
                .reshape(&s.transpose(&sa, &[0, 2, 1, 3]).map_err(runtime)?, &[1, seq, d])
                .map_err(runtime)?;
            h = s
                .add(&residual, &layer.self_attn.o.run(s, &sa).map_err(runtime)?)
                .map_err(runtime)?;

            let residual = h.clone();
            let normed = layer.cross_norm.run(s, &h).map_err(runtime)?;
            let cq = layer.cross_attn.project_q(s, &normed).map_err(runtime)?;
            let (ref ck, ref cv) = enc.cross_kv[idx];
            let ca = s.attention(&cq, ck, cv, 1.0, Mask::All).map_err(runtime)?;
            let ca = s
                .reshape(&s.transpose(&ca, &[0, 2, 1, 3]).map_err(runtime)?, &[1, seq, d])
                .map_err(runtime)?;
            h = s
                .add(&residual, &layer.cross_attn.o.run(s, &ca).map_err(runtime)?)
                .map_err(runtime)?;

            let residual = h.clone();
            let normed = layer.ffn_norm.run(s, &h).map_err(runtime)?;
            let ff = layer.fc1.run(s, &normed).map_err(runtime)?;
            let ff = self.gelu.call(&[&ff]).map_err(runtime)?.remove(0);
            let ff = layer.fc2.run(s, &ff).map_err(runtime)?;
            h = s.add(&residual, &ff).map_err(runtime)?;
        }

        let seq_usize = ids.len();
        match extra_pos {
            Some(pos) if pos + 1 < seq_usize => {
                let p = pos as i32;
                let extra_h = s.slice(&h, &[0, p, 0], &[1, p + 1, d]).map_err(runtime)?;
                let last_h = s.slice(&h, &[0, seq - 1, 0], &[1, seq, d]).map_err(runtime)?;
                let pair = s.concatenate(&[&extra_h, &last_h], 1).map_err(runtime)?;
                let normed = self.dec_norm.run(s, &pair).map_err(runtime)?;
                let logits = s.matmul(&normed, &self.proj_out_t).map_err(runtime)?;
                let mut all = s.to_f32(&logits).map_err(runtime)?;
                let last_logits = all.split_off(self.config.vocab_size);
                Ok((last_logits, Some(all)))
            }
            Some(pos) if pos + 1 == seq_usize => {
                let last = if seq > 1 {
                    s.slice(&h, &[0, seq - 1, 0], &[1, seq, d]).map_err(runtime)?
                } else {
                    h
                };
                let normed = self.dec_norm.run(s, &last).map_err(runtime)?;
                let logits = s.matmul(&normed, &self.proj_out_t).map_err(runtime)?;
                let last_logits = s.to_f32(&logits).map_err(runtime)?;
                let extra = last_logits.clone();
                Ok((last_logits, Some(extra)))
            }
            _ => {
                let last = if seq > 1 {
                    s.slice(&h, &[0, seq - 1, 0], &[1, seq, d]).map_err(runtime)?
                } else {
                    h
                };
                let normed = self.dec_norm.run(s, &last).map_err(runtime)?;
                let logits = s.matmul(&normed, &self.proj_out_t).map_err(runtime)?;
                Ok((s.to_f32(&logits).map_err(runtime)?, None))
            }
        }
    }

    /// Builds the Whisper decoder prefix tokens for `options`.
    pub fn build_prefix(&self, options: &TranscribeOptions) -> Result<Vec<i32>> {
        let mut prefix = Vec::new();
        if let Some(prompt) = &options.initial_prompt {
            let trimmed = prompt.trim();
            if !trimmed.is_empty() {
                let tok = self
                    .tokenizer
                    .as_ref()
                    .ok_or_else(|| Error::Config("no WhisperTokenizer loaded for initial_prompt".into()))?;
                let max_prompt = self.config.max_target_positions / 2;
                let prompt_ids = tok.encode_prompt(trimmed, self.generation.prev_sot_token_id, max_prompt)?;
                prefix.extend(prompt_ids);
            }
        }
        prefix.push(self.generation.decoder_start_token_id);
        if let Some(lang) = &options.language {
            prefix.push(self.generation.language_token_id(lang)?);
        }
        if !options.task.is_empty() && !self.generation.task_to_id.is_empty() {
            prefix.push(self.generation.task_token_id(&options.task)?);
        }
        prefix.push(self.generation.no_timestamps_token_id);
        if prefix.len() >= self.config.max_target_positions {
            return Err(Error::Input(format!(
                "decoder prefix length {} leaves no room under max_target_positions {}",
                prefix.len(),
                self.config.max_target_positions
            )));
        }
        Ok(prefix)
    }

    /// Greedily decodes from cached [`EncoderOutput`] with explicit decoder prefix IDs.
    pub fn decode_with_prefix(
        &self,
        enc: &EncoderOutput,
        prefix_ids: &[i32],
        max_new_tokens: Option<usize>,
        apply_suppression: bool,
    ) -> Result<Transcript> {
        let max_total = self.config.max_target_positions.min(self.generation.max_length);
        if prefix_ids.is_empty() || prefix_ids.len() >= max_total {
            return Err(Error::Input(format!(
                "prefix length {} must be in 1..{max_total}",
                prefix_ids.len()
            )));
        }
        let budget = max_total - prefix_ids.len();
        let max_gen = max_new_tokens.map_or(budget, |m| m.min(budget));

        let dt = self.dtype.mlx();
        let heads = self.config.decoder_attention_heads as i32;
        let hd = (self.config.d_model / self.config.decoder_attention_heads) as i32;
        let max_pos = self.config.max_target_positions as i32;

        let mut kv_cache = Vec::with_capacity(self.dec_layers.len());
        for _ in 0..self.dec_layers.len() {
            let k = self.s.zeros(&[1, heads, max_pos, hd], dt).map_err(runtime)?;
            let v = self.s.zeros(&[1, heads, max_pos, hd], dt).map_err(runtime)?;
            kv_cache.push((k, v));
        }

        let mut generated = Vec::new();
        let mut token_logprobs = Vec::new();
        let mut sum_logprobs = 0.0f64;
        let mut scored_steps = 0usize;
        let mut offset = 0usize;
        let mut hit_max_tokens = max_gen == 0;

        let valid_no_speech = self
            .generation
            .no_speech_token_id
            .and_then(|id| usize::try_from(id).ok())
            .filter(|&u| u < self.config.vocab_size);
        let sot_pos = valid_no_speech.and_then(|_| {
            prefix_ids
                .iter()
                .rposition(|&t| t == self.generation.decoder_start_token_id)
        });

        let (mut logits, sot_logits) = self.decode_cached_step(enc, prefix_ids, offset, &mut kv_cache, sot_pos)?;
        offset += prefix_ids.len();

        let no_speech_prob = match (valid_no_speech, sot_logits.as_deref()) {
            (Some(ns_idx), Some(raw_sot)) => Some(softmax_prob_f32(raw_sot, ns_idx)?),
            _ => None,
        };

        for step in 0..max_gen {
            if apply_suppression {
                for &tid in &self.generation.suppress_tokens {
                    if let Some(slot) = usize::try_from(tid).ok().and_then(|u| logits.get_mut(u)) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                if step == 0 {
                    for &tid in &self.generation.begin_suppress_tokens {
                        if let Some(slot) = usize::try_from(tid).ok().and_then(|u| logits.get_mut(u)) {
                            *slot = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            let (next_id, lp) = argmax_and_logprob_f32(&logits)?;
            sum_logprobs += lp;
            scored_steps += 1;
            if next_id == self.generation.eos_token_id {
                break;
            }
            generated.push(next_id);
            token_logprobs.push(lp as f32);
            if generated.len() >= max_gen {
                hit_max_tokens = true;
                break;
            }
            logits = self.decode_cached_step(enc, &[next_id], offset, &mut kv_cache, None)?.0;
            offset += 1;
        }

        let avg_logprob = (scored_steps > 0).then_some((sum_logprobs / scored_steps as f64) as f32);
        let text = match &self.tokenizer {
            Some(tok) => tok.decode(&generated, true).trim().to_owned(),
            None => String::new(),
        };
        Ok(Transcript {
            text,
            token_ids: generated,
            token_logprobs,
            avg_logprob,
            no_speech_prob,
            prefix_ids: prefix_ids.to_vec(),
            hit_max_tokens,
        })
    }

    /// Transcribes pre-encoded [`EncoderOutput`] using `options`.
    pub fn transcribe_encoded(&self, enc: &EncoderOutput, options: &TranscribeOptions) -> Result<Transcript> {
        let prefix = self.build_prefix(options)?;
        self.decode_with_prefix(enc, &prefix, options.max_new_tokens, options.suppress_tokens)
    }

    /// End-to-end transcription of up to 30 s (480,000 samples) of 16 kHz mono float32 audio.
    pub fn transcribe(&self, samples: &[f32], options: &TranscribeOptions) -> Result<Transcript> {
        let enc = self.encode_audio(samples)?;
        self.transcribe_encoded(&enc, options)
    }
}

fn argmax_and_logprob_f32(logits: &[f32]) -> Result<(i32, f64)> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(Error::Runtime(format!("NaN logit at vocab index {i}")));
        }
        if v > best_val {
            best_val = v;
            best_idx = Some(i);
        }
    }
    let idx = best_idx.ok_or_else(|| Error::Runtime("no selectable decoder token".into()))?;
    if !best_val.is_finite() {
        return Err(Error::Runtime(format!(
            "non-finite max logit {best_val} at index {idx}"
        )));
    }
    let max_f64 = f64::from(best_val);
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += (f64::from(v) - max_f64).exp();
        }
    }
    let logprob = -sum_exp.ln();
    Ok((idx as i32, logprob))
}

fn softmax_prob_f32(logits: &[f32], target_idx: usize) -> Result<f32> {
    let mut max_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(Error::Runtime(format!("NaN logit at vocab index {i}")));
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Err(Error::Runtime("no finite logit for softmax".into()));
    }
    let target = *logits
        .get(target_idx)
        .ok_or_else(|| Error::Runtime(format!("softmax target {target_idx} out of bounds")))?;
    if !target.is_finite() {
        return Ok(0.0);
    }
    let max_f64 = f64::from(max_val);
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += (f64::from(v) - max_f64).exp();
        }
    }
    Ok((((f64::from(target) - max_f64).exp()) / sum_exp) as f32)
}
