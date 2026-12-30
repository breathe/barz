//! Whisper speech transcription (`openai/whisper-large-v3-turbo` and compatible Whisper
//! encoder-decoder checkpoints): pure-Rust configuration parsing, exact Slaney log-mel feature
//! extraction, GPT-2 byte-level BPE tokenization with `initial_prompt` biasing, and (on macOS
//! with the opt-in `mlx` feature) [`mlx::WhisperMlx`] inference.
//!
//! Architecture, preprocessing, and tokenization follow Hugging Face `transformers`'
//! Apache-2.0 `WhisperForConditionalGeneration`, `WhisperFeatureExtractor`, and
//! `WhisperTokenizer`. Model weights are loaded from a user-supplied local directory and are
//! never stored in this repository.

pub mod mel;
#[cfg(all(feature = "mlx", target_os = "macos"))]
pub mod mlx;
pub mod tokenizer;

pub use mel::log_mel_spectrogram;
pub use tokenizer::WhisperTokenizer;

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

/// What went wrong loading, configuring, or running Whisper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Io(String),
    Config(String),
    Input(String),
    Runtime(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(m) => write!(f, "whisper i/o: {m}"),
            Error::Config(m) => write!(f, "whisper config: {m}"),
            Error::Input(m) => write!(f, "whisper input: {m}"),
            Error::Runtime(m) => write!(f, "whisper runtime: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Whisper model dimensions parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub decoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub vocab_size: usize,
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    pub decoder_start_token_id: i32,
    pub scale_embedding: bool,
}

fn req_usize(v: &serde_json::Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .ok_or_else(|| Error::Config(format!("missing integer field {key}")))
}

fn opt_usize(v: &serde_json::Value, key: &str, default: usize) -> Result<usize> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(x) => x
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| Error::Config(format!("field {key} is not a non-negative integer"))),
    }
}

fn opt_i32(v: &serde_json::Value, key: &str, default: i32) -> Result<i32> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(x) => x
            .as_i64()
            .map(|n| n as i32)
            .ok_or_else(|| Error::Config(format!("field {key} is not an integer"))),
    }
}

fn opt_bool(v: &serde_json::Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(x) => x
            .as_bool()
            .ok_or_else(|| Error::Config(format!("field {key} is not a boolean"))),
    }
}

impl Config {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid config.json: {e}")))?;
        if let Some(mt) = v.get("model_type").and_then(|x| x.as_str())
            && mt != "whisper"
        {
            return Err(Error::Config(format!("unsupported model_type {mt:?}")));
        }
        let act = v.get("activation_function").and_then(|x| x.as_str()).unwrap_or("gelu");
        if act != "gelu" {
            return Err(Error::Config(format!("unsupported activation_function {act:?}")));
        }

        let cfg = Config {
            d_model: req_usize(&v, "d_model")?,
            encoder_layers: req_usize(&v, "encoder_layers")?,
            encoder_attention_heads: req_usize(&v, "encoder_attention_heads")?,
            encoder_ffn_dim: req_usize(&v, "encoder_ffn_dim")?,
            decoder_layers: req_usize(&v, "decoder_layers")?,
            decoder_attention_heads: req_usize(&v, "decoder_attention_heads")?,
            decoder_ffn_dim: req_usize(&v, "decoder_ffn_dim")?,
            num_mel_bins: opt_usize(&v, "num_mel_bins", 128)?,
            max_source_positions: opt_usize(&v, "max_source_positions", 1500)?,
            max_target_positions: opt_usize(&v, "max_target_positions", 448)?,
            vocab_size: req_usize(&v, "vocab_size")?,
            bos_token_id: opt_i32(&v, "bos_token_id", 50257)?,
            eos_token_id: opt_i32(&v, "eos_token_id", 50257)?,
            pad_token_id: opt_i32(&v, "pad_token_id", 50257)?,
            decoder_start_token_id: opt_i32(&v, "decoder_start_token_id", 50258)?,
            scale_embedding: opt_bool(&v, "scale_embedding", false)?,
        };
        if cfg.d_model == 0
            || cfg.encoder_attention_heads == 0
            || cfg.decoder_attention_heads == 0
            || !cfg.d_model.is_multiple_of(cfg.encoder_attention_heads)
            || !cfg.d_model.is_multiple_of(cfg.decoder_attention_heads)
        {
            return Err(Error::Config(
                "d_model must be a positive multiple of encoder and decoder attention heads".into(),
            ));
        }
        if cfg.encoder_layers == 0
            || cfg.decoder_layers == 0
            || cfg.num_mel_bins == 0
            || cfg.max_source_positions == 0
            || cfg.max_target_positions < 8
            || cfg.vocab_size == 0
        {
            return Err(Error::Config("Whisper dimensions must be positive".into()));
        }
        Ok(cfg)
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&bytes)
    }
}

/// Audio front-end settings parsed from `preprocessor_config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreprocessConfig {
    pub feature_size: usize,
    pub sampling_rate: usize,
    pub hop_length: usize,
    pub n_fft: usize,
    pub chunk_length: usize,
    pub n_samples: usize,
    pub nb_max_frames: usize,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            feature_size: 128,
            sampling_rate: 16_000,
            hop_length: 160,
            n_fft: 400,
            chunk_length: 30,
            n_samples: 480_000,
            nb_max_frames: 3_000,
        }
    }
}

impl PreprocessConfig {
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|e| Error::Config(format!("invalid preprocessor_config.json: {e}")))?;
        let sampling_rate = opt_usize(&v, "sampling_rate", 16_000)?;
        let hop_length = opt_usize(&v, "hop_length", 160)?;
        let n_fft = opt_usize(&v, "n_fft", 400)?;
        let chunk_length = opt_usize(&v, "chunk_length", 30)?;
        let n_samples = opt_usize(&v, "n_samples", chunk_length * sampling_rate)?;
        let nb_max_frames = opt_usize(&v, "nb_max_frames", n_samples / hop_length.max(1))?;
        let feature_size = opt_usize(&v, "feature_size", 128)?;

        if sampling_rate == 0 || hop_length == 0 || n_fft < 2 || !n_fft.is_multiple_of(2) || feature_size == 0 {
            return Err(Error::Config("invalid Whisper STFT/mel parameters".into()));
        }
        if n_samples == 0 || !n_samples.is_multiple_of(hop_length) || nb_max_frames != n_samples / hop_length {
            return Err(Error::Config(format!(
                "n_samples ({n_samples}), hop_length ({hop_length}), and nb_max_frames ({nb_max_frames}) are inconsistent"
            )));
        }
        if n_samples <= n_fft / 2 {
            return Err(Error::Config(
                "n_samples must exceed n_fft / 2 for reflect padding".into(),
            ));
        }
        Ok(Self {
            feature_size,
            sampling_rate,
            hop_length,
            n_fft,
            chunk_length,
            n_samples,
            nb_max_frames,
        })
    }

    pub fn from_dir(dir: &Path, fallback_mel_bins: usize) -> Result<Self> {
        let path = dir.join("preprocessor_config.json");
        if path.exists() {
            let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
            Self::from_json(&bytes)
        } else {
            Ok(Self {
                feature_size: fallback_mel_bins,
                ..Self::default()
            })
        }
    }
}

/// Decoding and token-suppression settings parsed from `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationConfig {
    pub decoder_start_token_id: i32,
    pub eos_token_id: i32,
    pub prev_sot_token_id: i32,
    pub no_timestamps_token_id: i32,
    /// Optional `<|nospeech|>` token ID read from `generation_config.json` or the tokenizer.
    pub no_speech_token_id: Option<i32>,
    pub max_length: usize,
    pub suppress_tokens: Vec<i32>,
    pub begin_suppress_tokens: Vec<i32>,
    /// Map from language token (e.g. `"<|en|>"`) to token ID.
    pub lang_to_id: BTreeMap<String, i32>,
    /// Map from task name (e.g. `"transcribe"`, `"translate"`) to token ID.
    pub task_to_id: BTreeMap<String, i32>,
}

fn opt_some_i32(v: &serde_json::Value, key: &str) -> Result<Option<i32>> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(x) => x
            .as_i64()
            .map(|n| Some(n as i32))
            .ok_or_else(|| Error::Config(format!("field {key} is not an integer"))),
    }
}

fn opt_i32_vec(v: &serde_json::Value, key: &str) -> Result<Vec<i32>> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(Vec::new()),
        Some(arr) => arr
            .as_array()
            .ok_or_else(|| Error::Config(format!("{key} must be an array")))?
            .iter()
            .map(|x| {
                x.as_i64()
                    .map(|n| n as i32)
                    .ok_or_else(|| Error::Config(format!("{key} entries must be integers")))
            })
            .collect(),
    }
}

fn opt_str_i32_map(v: &serde_json::Value, key: &str) -> Result<BTreeMap<String, i32>> {
    let mut out = BTreeMap::new();
    if let Some(obj) = v.get(key).and_then(|x| x.as_object()) {
        for (k, val) in obj {
            let id = val
                .as_i64()
                .ok_or_else(|| Error::Config(format!("{key}[{k:?}] must be an integer")))? as i32;
            out.insert(k.clone(), id);
        }
    }
    Ok(out)
}

impl GenerationConfig {
    pub fn from_json(bytes: &[u8], model: &Config) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid generation_config.json: {e}")))?;
        Ok(Self {
            decoder_start_token_id: opt_i32(&v, "decoder_start_token_id", model.decoder_start_token_id)?,
            eos_token_id: opt_i32(&v, "eos_token_id", model.eos_token_id)?,
            prev_sot_token_id: opt_i32(&v, "prev_sot_token_id", 50362)?,
            no_timestamps_token_id: opt_i32(&v, "no_timestamps_token_id", 50364)?,
            no_speech_token_id: opt_some_i32(&v, "no_speech_token_id")?,
            max_length: opt_usize(&v, "max_length", model.max_target_positions)?,
            suppress_tokens: opt_i32_vec(&v, "suppress_tokens")?,
            begin_suppress_tokens: opt_i32_vec(&v, "begin_suppress_tokens")?,
            lang_to_id: opt_str_i32_map(&v, "lang_to_id")?,
            task_to_id: opt_str_i32_map(&v, "task_to_id")?,
        })
    }

    pub fn from_dir(dir: &Path, model: &Config) -> Result<Self> {
        let path = dir.join("generation_config.json");
        if path.exists() {
            let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
            Self::from_json(&bytes, model)
        } else {
            Ok(Self {
                decoder_start_token_id: model.decoder_start_token_id,
                eos_token_id: model.eos_token_id,
                prev_sot_token_id: 50362,
                no_timestamps_token_id: 50364,
                no_speech_token_id: None,
                max_length: model.max_target_positions,
                suppress_tokens: Vec::new(),
                begin_suppress_tokens: Vec::new(),
                lang_to_id: BTreeMap::new(),
                task_to_id: BTreeMap::new(),
            })
        }
    }

    /// Resolves a language tag (`"en"` or `"<|en|>"`) to its token ID.
    pub fn language_token_id(&self, language: &str) -> Result<i32> {
        let key = if language.starts_with("<|") && language.ends_with("|>") {
            language.to_owned()
        } else {
            format!("<|{language}|>")
        };
        self.lang_to_id
            .get(&key)
            .copied()
            .ok_or_else(|| Error::Input(format!("unknown Whisper language {language:?}")))
    }

    /// Resolves `"transcribe"` or `"translate"` to its token ID.
    pub fn task_token_id(&self, task: &str) -> Result<i32> {
        self.task_to_id
            .get(task)
            .copied()
            .ok_or_else(|| Error::Input(format!("unknown Whisper task {task:?}")))
    }
}

/// Options controlling one Whisper transcription call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscribeOptions {
    /// Language code (e.g. `Some("en")`) or `None` to omit the forced language token.
    pub language: Option<String>,
    /// Task name (`"transcribe"` or `"translate"`).
    pub task: String,
    /// Optional vocabulary/context biasing prompt prepended with `<|startofprev|>`.
    pub initial_prompt: Option<String>,
    /// Optional cap on generated tokens (excluding the decoder prefix and EOS).
    pub max_new_tokens: Option<usize>,
    /// Whether to apply `suppress_tokens` and `begin_suppress_tokens` from `generation_config.json`.
    pub suppress_tokens: bool,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: Some("en".to_owned()),
            task: "transcribe".to_owned(),
            initial_prompt: None,
            max_new_tokens: None,
            suppress_tokens: true,
        }
    }
}

/// Result of transcribing one audio window (up to 30 s / 480,000 samples).
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// Decoded UTF-8 transcript (special tokens stripped, trimmed).
    pub text: String,
    /// Generated token IDs (excluding prefix and terminal EOS).
    pub token_ids: Vec<i32>,
    /// Log-probability (`log_softmax(logits)[tok]` after suppression, when enabled) for each
    /// emitted token in [`Self::token_ids`] (excluding terminal EOS).
    pub token_logprobs: Vec<f32>,
    /// Mean token log-probability across all decoded steps including terminal EOS (matching
    /// Hugging Face `transformers`' `_retrieve_avg_logprobs` and OpenAI Whisper), or `None` if
    /// zero tokens were decoded (`max_new_tokens == Some(0)`).
    pub avg_logprob: Option<f32>,
    /// Unsuppressed `<|nospeech|>` softmax probability at `<|startoftranscript|>` in
    /// [`Self::prefix_ids`] (matching Hugging Face `transformers`' `WhisperNoSpeechDetection`
    /// and OpenAI Whisper), or `None` if the model has no `<|nospeech|>` token or the prefix
    /// omits `decoder_start_token_id`.
    ///
    /// Note: `openai/whisper-large-v3-turbo` was distilled without `<|nospeech|>` supervision
    /// and emits `no_speech_prob ≈ 0.0` even on pure silence; callers on `large-v3-turbo`
    /// should gate silence/music hallucinations with [`Self::avg_logprob`],
    /// [`Self::token_logprobs`], and energy/VAD rather than `no_speech_prob` alone.
    pub no_speech_prob: Option<f32>,
    /// Full decoder prefix passed to the model (including any `<|startofprev|>` prompt).
    pub prefix_ids: Vec<i32>,
    /// `true` if decoding stopped because the token budget ran out instead of emitting EOS.
    pub hit_max_tokens: bool,
}

/// Returns `true` if `text` contains a run of at least `min_run` consecutive punctuation
/// characters (ignoring intervening whitespace), catching degenerate repeated-punctuation loops
/// observed in some half-precision Whisper runs.
pub fn has_repeated_punctuation(text: &str, min_run: usize) -> bool {
    if min_run == 0 {
        return false;
    }
    let mut run = 0usize;
    for ch in text.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if ch.is_ascii_punctuation() || matches!(ch, '…' | '—' | '–') {
            run += 1;
            if run >= min_run {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}
