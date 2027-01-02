//! SAM 3 Promptable Concept Segmentation (image detector): config parsing, CLIP byte-level
//! BPE tokenizer, image preprocessing, positional encodings, and presence-gated instance
//! postprocessing.
//!
//! Architecture and postprocessing follow Hugging Face `transformers`' Apache-2.0 `Sam3Model`,
//! `Sam3ImageProcessor`, and `CLIPTextModelWithProjection`. With the `mlx` feature on macOS,
//! [`mlx::Sam3Mlx`] runs the image detector on MLX over local safetensors weights.
//!
//! Weights for Meta's `facebook/sam3` are gated under the SAM License and are never included
//! in this repository or required by default checks.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

use crate::dinov3::Rgb8;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

/// What went wrong loading, configuring, or running SAM 3.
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
            Error::Io(m) => write!(f, "sam3 i/o: {m}"),
            Error::Config(m) => write!(f, "sam3 config: {m}"),
            Error::Input(m) => write!(f, "sam3 input: {m}"),
            Error::Runtime(m) => write!(f, "sam3 runtime: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// ViT vision backbone settings (`vision_config.backbone_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct ViTConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub pretrain_image_size: usize,
    pub window_size: usize,
    pub global_attn_indexes: Vec<usize>,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
}

/// Vision encoder (ViT + FPN neck) settings (`vision_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub backbone: ViTConfig,
    pub fpn_hidden_size: usize,
    pub scale_factors: Vec<f32>,
}

/// CLIP text encoder settings (`text_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub hidden_act: TextAct,
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
}

/// Supported activations for the CLIP text encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextAct {
    Gelu,
    QuickGelu,
}

/// DETR encoder settings (`detr_encoder_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct DetrEncoderConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
}

/// DETR decoder settings (`detr_decoder_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct DetrDecoderConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_queries: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
}

/// Mask decoder settings (`mask_decoder_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct MaskDecoderConfig {
    pub hidden_size: usize,
    pub num_upsampling_stages: usize,
    pub num_attention_heads: usize,
}

/// Complete SAM 3 image-detector configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub vision: VisionConfig,
    pub text: TextConfig,
    pub detr_encoder: DetrEncoderConfig,
    pub detr_decoder: DetrDecoderConfig,
    pub mask_decoder: MaskDecoderConfig,
}

/// Image preprocessing settings parsed from `preprocessor_config.json` (or defaults matching
/// `Sam3ImageProcessor`).
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessConfig {
    pub width: usize,
    pub height: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            width: 1008,
            height: 1008,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }
}

impl PreprocessConfig {
    /// Parses `preprocessor_config.json` or `processor_config.json` (unwrapping `image_processor`
    /// when present, matching `facebook/sam3`), falling back to `Sam3ImageProcessor` defaults
    /// when a field is omitted.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|e| Error::Config(format!("invalid preprocessor config json: {e}")))?;
        let v = match root.get("image_processor") {
            Some(ip) if ip.is_object() => ip,
            _ => &root,
        };
        let mut cfg = Self::default();
        if let Some(size) = v.get("size").and_then(|s| s.as_object()) {
            if let Some(h) = size.get("height").and_then(|x| x.as_u64()) {
                cfg.height = h as usize;
            }
            if let Some(w) = size.get("width").and_then(|x| x.as_u64()) {
                cfg.width = w as usize;
            }
        }
        if let Some(arr) = v.get("image_mean").and_then(|x| x.as_array()) {
            cfg.mean = parse_rgb_triple(arr, "image_mean")?;
        }
        if let Some(arr) = v.get("image_std").and_then(|x| x.as_array()) {
            cfg.std = parse_rgb_triple(arr, "image_std")?;
        }
        if cfg.width == 0 || cfg.height == 0 {
            return Err(Error::Config("preprocessor image dimensions must be positive".into()));
        }
        if cfg.std.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
            return Err(Error::Config(
                "preprocessor image_std must be positive and finite".into(),
            ));
        }
        Ok(cfg)
    }

    pub fn from_dir(dir: &Path, fallback_image_size: usize) -> Result<Self> {
        for name in ["preprocessor_config.json", "processor_config.json"] {
            let path = dir.join(name);
            if path.exists() {
                let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
                return Self::from_json(&bytes);
            }
        }
        Ok(Self {
            width: fallback_image_size,
            height: fallback_image_size,
            ..Self::default()
        })
    }
}

fn parse_rgb_triple(arr: &[serde_json::Value], name: &str) -> Result<[f32; 3]> {
    if arr.len() != 3 {
        return Err(Error::Config(format!("{name} must have 3 elements")));
    }
    let mut out = [0.0f32; 3];
    for (i, v) in arr.iter().enumerate() {
        out[i] = v
            .as_f64()
            .ok_or_else(|| Error::Config(format!("{name}[{i}] is not a number")))? as f32;
    }
    Ok(out)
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

fn opt_f32(v: &serde_json::Value, key: &str, default: f32) -> Result<f32> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(x) => x
            .as_f64()
            .map(|n| n as f32)
            .ok_or_else(|| Error::Config(format!("field {key} is not a number"))),
    }
}

fn opt_square_size(v: &serde_json::Value, key: &str, default: usize) -> Result<usize> {
    match v.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(x) if x.is_u64() => Ok(x.as_u64().unwrap() as usize),
        Some(x) if x.is_array() => {
            let arr = x.as_array().unwrap();
            if arr.len() == 2 && arr[0] == arr[1] {
                arr[0]
                    .as_u64()
                    .map(|n| n as usize)
                    .ok_or_else(|| Error::Config(format!("{key} entries must be integers")))
            } else {
                Err(Error::Config(format!("non-square {key} is not supported")))
            }
        }
        Some(_) => Err(Error::Config(format!("unsupported {key} value"))),
    }
}

impl Config {
    /// Parses `config.json` from either a standalone `sam3` image-detector config or a combined
    /// `sam3_video` config (unwrapping `detector_config`, matching `Sam3Model.__init__`).
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid config.json: {e}")))?;
        let det = match root.get("detector_config") {
            Some(v) if v.is_object() => v,
            _ => &root,
        };
        if let Some(mt) = det.get("model_type").and_then(|x| x.as_str())
            && mt != "sam3"
            && mt != "sam3_video"
        {
            return Err(Error::Config(format!("unsupported model_type {mt:?}")));
        }

        let vision_v = det
            .get("vision_config")
            .ok_or_else(|| Error::Config("missing vision_config".into()))?;
        let bb_v = vision_v
            .get("backbone_config")
            .ok_or_else(|| Error::Config("missing vision_config.backbone_config".into()))?;
        let text_v = det
            .get("text_config")
            .ok_or_else(|| Error::Config("missing text_config".into()))?;
        let enc_v = det
            .get("detr_encoder_config")
            .ok_or_else(|| Error::Config("missing detr_encoder_config".into()))?;
        let dec_v = det
            .get("detr_decoder_config")
            .ok_or_else(|| Error::Config("missing detr_decoder_config".into()))?;
        let mask_v = det
            .get("mask_decoder_config")
            .ok_or_else(|| Error::Config("missing mask_decoder_config".into()))?;

        // Vision backbone (Sam3ViTConfig).
        let bb_act = bb_v.get("hidden_act").and_then(|x| x.as_str()).unwrap_or("gelu");
        if bb_act != "gelu" {
            return Err(Error::Config(format!("unsupported backbone hidden_act {bb_act:?}")));
        }
        if let Some(ch) = bb_v.get("num_channels").and_then(|x| x.as_u64())
            && ch != 3
        {
            return Err(Error::Config("only 3-channel RGB images are supported".into()));
        }
        if bb_v.get("layer_scale_init_value").is_some_and(|x| !x.is_null()) {
            return Err(Error::Config(
                "backbone layer_scale_init_value is not implemented".into(),
            ));
        }
        let global_attn_indexes = match bb_v.get("global_attn_indexes") {
            None | Some(serde_json::Value::Null) => vec![7, 15, 23, 31],
            Some(arr) => arr
                .as_array()
                .ok_or_else(|| Error::Config("global_attn_indexes must be an array".into()))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| Error::Config("global_attn_indexes entry must be integer".into()))
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let rope_theta = match bb_v.get("rope_parameters") {
            Some(rp) if rp.is_object() => {
                let rtype = rp.get("rope_type").and_then(|x| x.as_str()).unwrap_or("axial");
                if rtype != "axial" {
                    return Err(Error::Config(format!("unsupported rope_type {rtype:?}")));
                }
                opt_f32(rp, "rope_theta", 10_000.0)?
            }
            _ => opt_f32(bb_v, "rope_theta", 10_000.0)?,
        };
        let backbone = ViTConfig {
            hidden_size: opt_usize(bb_v, "hidden_size", 1024)?,
            intermediate_size: opt_usize(bb_v, "intermediate_size", 4736)?,
            num_hidden_layers: opt_usize(bb_v, "num_hidden_layers", 32)?,
            num_attention_heads: opt_usize(bb_v, "num_attention_heads", 16)?,
            image_size: opt_square_size(bb_v, "image_size", 1008)?,
            patch_size: opt_square_size(bb_v, "patch_size", 14)?,
            pretrain_image_size: opt_square_size(bb_v, "pretrain_image_size", 336)?,
            window_size: opt_usize(bb_v, "window_size", 24)?,
            global_attn_indexes,
            layer_norm_eps: opt_f32(bb_v, "layer_norm_eps", 1e-6)?,
            rope_theta,
        };
        if backbone.hidden_size == 0
            || backbone.num_attention_heads == 0
            || !backbone.hidden_size.is_multiple_of(backbone.num_attention_heads)
        {
            return Err(Error::Config(
                "invalid backbone hidden_size / num_attention_heads".into(),
            ));
        }
        let bb_head_dim = backbone.hidden_size / backbone.num_attention_heads;
        if !bb_head_dim.is_multiple_of(4) {
            return Err(Error::Config("backbone head_dim must be a multiple of 4".into()));
        }
        if backbone.patch_size == 0
            || !backbone.image_size.is_multiple_of(backbone.patch_size)
            || !backbone.pretrain_image_size.is_multiple_of(backbone.patch_size)
        {
            return Err(Error::Config("image sizes must be multiples of patch_size".into()));
        }

        let scale_factors = match vision_v.get("scale_factors") {
            None | Some(serde_json::Value::Null) => vec![4.0, 2.0, 1.0, 0.5],
            Some(arr) => arr
                .as_array()
                .ok_or_else(|| Error::Config("scale_factors must be an array".into()))?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .map(|n| n as f32)
                        .ok_or_else(|| Error::Config("scale_factors entry must be number".into()))
                })
                .collect::<Result<Vec<_>>>()?,
        };
        if scale_factors.len() < 4 || scale_factors[0] != 4.0 || scale_factors[1] != 2.0 || scale_factors[2] != 1.0 {
            return Err(Error::Config(format!(
                "unsupported vision scale_factors {scale_factors:?}; expected [4.0, 2.0, 1.0, ...]"
            )));
        }
        if !backbone.hidden_size.is_multiple_of(4) {
            return Err(Error::Config(
                "backbone hidden_size must be divisible by 4 for FPN".into(),
            ));
        }
        let vision = VisionConfig {
            backbone,
            fpn_hidden_size: opt_usize(vision_v, "fpn_hidden_size", 256)?,
            scale_factors,
        };

        // Text encoder (CLIPTextConfig).
        let text_act = match text_v.get("hidden_act").and_then(|x| x.as_str()).unwrap_or("gelu") {
            "gelu" => TextAct::Gelu,
            "quick_gelu" => TextAct::QuickGelu,
            other => return Err(Error::Config(format!("unsupported text hidden_act {other:?}"))),
        };
        let text = TextConfig {
            vocab_size: opt_usize(text_v, "vocab_size", 49408)?,
            hidden_size: opt_usize(text_v, "hidden_size", 1024)?,
            intermediate_size: opt_usize(text_v, "intermediate_size", 4096)?,
            num_hidden_layers: opt_usize(text_v, "num_hidden_layers", 24)?,
            num_attention_heads: opt_usize(text_v, "num_attention_heads", 16)?,
            max_position_embeddings: opt_usize(text_v, "max_position_embeddings", 32)?,
            layer_norm_eps: opt_f32(text_v, "layer_norm_eps", 1e-5)?,
            hidden_act: text_act,
            bos_token_id: opt_i32(text_v, "bos_token_id", 49406)?,
            eos_token_id: opt_i32(text_v, "eos_token_id", 49407)?,
            pad_token_id: opt_i32(text_v, "pad_token_id", 49407)?,
        };
        if text.hidden_size == 0
            || text.num_attention_heads == 0
            || !text.hidden_size.is_multiple_of(text.num_attention_heads)
        {
            return Err(Error::Config("invalid text hidden_size / num_attention_heads".into()));
        }

        // DETR encoder & decoder + mask decoder.
        for (name, v) in [("detr_encoder", enc_v), ("detr_decoder", dec_v)] {
            let act = v.get("hidden_act").and_then(|x| x.as_str()).unwrap_or("relu");
            if act != "relu" {
                return Err(Error::Config(format!("unsupported {name} hidden_act {act:?}")));
            }
        }
        let detr_encoder = DetrEncoderConfig {
            hidden_size: opt_usize(enc_v, "hidden_size", 256)?,
            num_layers: opt_usize(enc_v, "num_layers", 6)?,
            num_attention_heads: opt_usize(enc_v, "num_attention_heads", 8)?,
            intermediate_size: opt_usize(enc_v, "intermediate_size", 2048)?,
        };
        let detr_decoder = DetrDecoderConfig {
            hidden_size: opt_usize(dec_v, "hidden_size", 256)?,
            num_layers: opt_usize(dec_v, "num_layers", 6)?,
            num_queries: opt_usize(dec_v, "num_queries", 200)?,
            num_attention_heads: opt_usize(dec_v, "num_attention_heads", 8)?,
            intermediate_size: opt_usize(dec_v, "intermediate_size", 2048)?,
        };
        let mask_decoder = MaskDecoderConfig {
            hidden_size: opt_usize(mask_v, "hidden_size", 256)?,
            num_upsampling_stages: opt_usize(mask_v, "num_upsampling_stages", 3)?,
            num_attention_heads: opt_usize(mask_v, "num_attention_heads", 8)?,
        };

        let d = vision.fpn_hidden_size;
        if detr_encoder.hidden_size != d || detr_decoder.hidden_size != d || mask_decoder.hidden_size != d {
            return Err(Error::Config(format!(
                "FPN ({d}), DETR encoder ({}), DETR decoder ({}), and mask decoder ({}) hidden_size must match",
                detr_encoder.hidden_size, detr_decoder.hidden_size, mask_decoder.hidden_size
            )));
        }
        if !d.is_multiple_of(8)
            || !d.is_multiple_of(detr_encoder.num_attention_heads)
            || !d.is_multiple_of(detr_decoder.num_attention_heads)
            || !d.is_multiple_of(mask_decoder.num_attention_heads)
        {
            return Err(Error::Config(
                "DETR/mask hidden_size must divide 8 and attention heads".into(),
            ));
        }

        Ok(Config {
            vision,
            text,
            detr_encoder,
            detr_decoder,
            mask_decoder,
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        Self::from_json(&bytes)
    }
}

/// Tokenized text prompt padded to `max_length`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedText {
    pub input_ids: Vec<i32>,
    /// `true` for valid tokens (including BOS/EOS), `false` for right padding.
    pub attention_mask: Vec<bool>,
}

/// Pure-Rust OpenAI CLIP byte-level BPE tokenizer matching Hugging Face `CLIPTokenizer`
/// (`lowercase` + whitespace collapse + `</w>` word end + `<|startoftext|>`/`<|endoftext|>`).
#[derive(Debug, Clone)]
pub struct ClipTokenizer {
    encoder: HashMap<String, i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    bos_token_id: i32,
    eos_token_id: i32,
    pad_token_id: i32,
    max_length: usize,
}

impl ClipTokenizer {
    /// Loads from a model directory containing either `vocab.json` + `merges.txt` or Hugging
    /// Face `tokenizer.json`, honoring `tokenizer_config.json`'s `pad_token` when present.
    pub fn from_dir(dir: &Path, text: &TextConfig) -> Result<Self> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let mut tok = if vocab_path.exists() && merges_path.exists() {
            let vocab_bytes =
                std::fs::read(&vocab_path).map_err(|e| Error::Io(format!("{}: {e}", vocab_path.display())))?;
            let merges_str = std::fs::read_to_string(&merges_path)
                .map_err(|e| Error::Io(format!("{}: {e}", merges_path.display())))?;
            Self::from_vocab_and_merges(&vocab_bytes, &merges_str, text)?
        } else {
            let tok_path = dir.join("tokenizer.json");
            let bytes = std::fs::read(&tok_path)
                .map_err(|e| Error::Io(format!("no vocab.json+merges.txt or {}: {e}", tok_path.display())))?;
            Self::from_tokenizer_json(&bytes, text)?
        };
        let tok_cfg_path = dir.join("tokenizer_config.json");
        if tok_cfg_path.exists() {
            let bytes =
                std::fs::read(&tok_cfg_path).map_err(|e| Error::Io(format!("{}: {e}", tok_cfg_path.display())))?;
            let v: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|e| Error::Config(format!("invalid tokenizer_config.json: {e}")))?;
            if let Some(s) = v.get("pad_token").and_then(|x| x.as_str())
                && let Some(&id) = tok.encoder.get(s)
            {
                tok.pad_token_id = id;
            }
            if let Some(s) = v.get("bos_token").and_then(|x| x.as_str())
                && let Some(&id) = tok.encoder.get(s)
            {
                tok.bos_token_id = id;
            }
            if let Some(s) = v.get("eos_token").and_then(|x| x.as_str())
                && let Some(&id) = tok.encoder.get(s)
            {
                tok.eos_token_id = id;
            }
        }
        Ok(tok)
    }

    pub fn from_vocab_and_merges(vocab_json: &[u8], merges_txt: &str, text: &TextConfig) -> Result<Self> {
        let raw: HashMap<String, i32> =
            serde_json::from_slice(vocab_json).map_err(|e| Error::Config(format!("invalid vocab.json: {e}")))?;
        let mut bpe_ranks = HashMap::new();
        for (idx, line) in merges_txt.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            let mut parts = line.split_whitespace();
            if let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) {
                bpe_ranks.insert((a.to_owned(), b.to_owned()), idx);
            }
        }
        Ok(Self::build(raw, bpe_ranks, text))
    }

    pub fn from_tokenizer_json(bytes: &[u8], text: &TextConfig) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid tokenizer.json: {e}")))?;
        let model = v
            .get("model")
            .ok_or_else(|| Error::Config("tokenizer.json missing model".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|x| x.as_object())
            .ok_or_else(|| Error::Config("tokenizer.json missing model.vocab".into()))?;
        let mut encoder = HashMap::with_capacity(vocab_obj.len());
        for (k, id) in vocab_obj {
            let id = id
                .as_i64()
                .ok_or_else(|| Error::Config(format!("non-integer vocab id for {k:?}")))? as i32;
            encoder.insert(k.clone(), id);
        }
        let merges_arr = model
            .get("merges")
            .and_then(|x| x.as_array())
            .ok_or_else(|| Error::Config("tokenizer.json missing model.merges".into()))?;
        let mut bpe_ranks = HashMap::with_capacity(merges_arr.len());
        for (idx, entry) in merges_arr.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                let mut parts = s.split_whitespace();
                if let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) {
                    bpe_ranks.insert((a.to_owned(), b.to_owned()), idx);
                }
            } else if let Some(pair) = entry.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                bpe_ranks.insert((a.to_owned(), b.to_owned()), idx);
            }
        }
        Ok(Self::build(encoder, bpe_ranks, text))
    }

    fn build(encoder: HashMap<String, i32>, bpe_ranks: HashMap<(String, String), usize>, text: &TextConfig) -> Self {
        let bos = encoder.get("<|startoftext|>").copied().unwrap_or(text.bos_token_id);
        let eos = encoder.get("<|endoftext|>").copied().unwrap_or(text.eos_token_id);
        Self {
            encoder,
            bpe_ranks,
            byte_encoder: clip_bytes_to_unicode(),
            bos_token_id: bos,
            eos_token_id: eos,
            pad_token_id: text.pad_token_id,
            max_length: text.max_position_embeddings,
        }
    }

    /// Encodes `prompt` into fixed-length `max_length` CLIP token ids and attention mask.
    pub fn encode(&self, prompt: &str) -> TokenizedText {
        let cleaned = prompt.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let mut ids = Vec::with_capacity(self.max_length);
        ids.push(self.bos_token_id);
        for token in clip_pretokenize(&cleaned) {
            let encoded: String = token
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize])
                .collect();
            for piece in self.bpe(&encoded) {
                if let Some(&id) = self.encoder.get(&piece) {
                    if ids.len() + 1 >= self.max_length {
                        break;
                    }
                    ids.push(id);
                }
            }
            if ids.len() + 1 >= self.max_length {
                break;
            }
        }
        if ids.len() < self.max_length {
            ids.push(self.eos_token_id);
        } else if let Some(last) = ids.last_mut() {
            *last = self.eos_token_id;
        }
        let valid_len = ids.len();
        let mut mask = vec![true; valid_len];
        while ids.len() < self.max_length {
            ids.push(self.pad_token_id);
            mask.push(false);
        }
        TokenizedText {
            input_ids: ids,
            attention_mask: mask,
        }
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = chars[..chars.len() - 1].iter().map(|c| c.to_string()).collect();
        word.push(format!("{}</w>", chars[chars.len() - 1]));

        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for pair in word.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&key)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some(key);
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    next.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    next.push(word[i].clone());
                    i += 1;
                }
            }
            word = next;
        }
        word
    }
}

/// GPT-2 / CLIP byte-to-unicode table (printable ASCII + Latin-1, remapping control/space bytes).
fn clip_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut used = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        table[b as usize] = b as char;
        used[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0..=255usize {
        if !used[b] {
            table[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

/// CLIP regex pre-tokenization: contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`),
/// letter runs, single digits, or non-whitespace/letter/digit punctuation runs.
fn clip_pretokenize(text: &str) -> Vec<&str> {
    const CONTRACTIONS: [&str; 7] = ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"];
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if let Some(c) = CONTRACTIONS.iter().find(|&&c| text[i..].starts_with(c)) {
            out.push(&text[i..i + c.len()]);
            i += c.len();
            continue;
        }
        if ch.is_alphabetic() {
            let start = i;
            i += ch.len_utf8();
            while i < bytes.len() {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_alphabetic() {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[start..i]);
        } else if ch.is_numeric() {
            out.push(&text[i..i + ch.len_utf8()]);
            i += ch.len_utf8();
        } else {
            let start = i;
            i += ch.len_utf8();
            while i < bytes.len() {
                let c2 = text[i..].chars().next().unwrap();
                if !c2.is_whitespace() && !c2.is_alphabetic() && !c2.is_numeric() {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[start..i]);
        }
    }
    out
}

/// Resizes an RGB8 frame to `config.width × config.height` with bilinear interpolation
/// (`align_corners = false`), rescales to `[0, 1]`, and normalizes by `mean`/`std` into
/// NHWC float32 layout (`height * width * 3`).
pub fn preprocess(rgb: Rgb8<'_>, config: &PreprocessConfig) -> Result<Vec<f32>> {
    if rgb.width == 0 || rgb.height == 0 {
        return Err(Error::Input("input image dimensions must be positive".into()));
    }
    let expected = rgb
        .width
        .checked_mul(rgb.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Input("input image size overflow".into()))?;
    if rgb.pixels.len() != expected {
        return Err(Error::Input(format!(
            "expected {} RGB bytes for {}x{}, got {}",
            expected,
            rgb.width,
            rgb.height,
            rgb.pixels.len()
        )));
    }
    let (src_w, src_h) = (rgb.width, rgb.height);
    let (dst_w, dst_h) = (config.width, config.height);
    let inv_scale = 1.0f32 / 255.0;
    let mut out = vec![0.0f32; dst_h * dst_w * 3];

    // Precompute horizontal bilinear coordinates (matching PyTorch align_corners=False).
    let mut x0s = Vec::with_capacity(dst_w);
    let mut x1s = Vec::with_capacity(dst_w);
    let mut xws = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let sx = ((dx as f32 + 0.5) * (src_w as f32 / dst_w as f32) - 0.5).clamp(0.0, (src_w - 1) as f32);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        x0s.push(x0);
        x1s.push(x1);
        xws.push(sx - x0 as f32);
    }

    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * (src_h as f32 / dst_h as f32) - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - y0 as f32;
        let wy0 = 1.0 - wy;
        let row0 = y0 * src_w * 3;
        let row1 = y1 * src_w * 3;
        let out_row = dy * dst_w * 3;
        for dx in 0..dst_w {
            let x0 = x0s[dx] * 3;
            let x1 = x1s[dx] * 3;
            let wx = xws[dx];
            let wx0 = 1.0 - wx;
            for c in 0..3 {
                let top = rgb.pixels[row0 + x0 + c] as f32 * wx0 + rgb.pixels[row0 + x1 + c] as f32 * wx;
                let bot = rgb.pixels[row1 + x0 + c] as f32 * wx0 + rgb.pixels[row1 + x1 + c] as f32 * wx;
                let val = (top * wy0 + bot * wy) * inv_scale;
                out[out_row + dx * 3 + c] = (val - config.mean[c]) / config.std[c];
            }
        }
    }
    Ok(out)
}

/// Computes SAM 3 ViT axial 2D RoPE `(cos, sin)` tables of shape `[grid_h * grid_w, head_dim]`,
/// matching `Sam3ViTLayer.precompute_positions` + `Sam3ViTRotaryEmbedding.forward` (column 0 = x,
/// column 1 = y, scaled by `window_size / grid_w`, `repeat_interleave(2)` for pairwise rotation).
pub fn vit_axial_rope(
    grid_h: usize,
    grid_w: usize,
    window_size: usize,
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let spatial_dim = head_dim / 2;
    let half = spatial_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(1.0f32 / rope_theta.powf((2 * i) as f32 / spatial_dim as f32));
    }
    let scale = window_size as f32 / grid_w as f32;
    let n = grid_h * grid_w;
    let mut cos = Vec::with_capacity(n * head_dim);
    let mut sin = Vec::with_capacity(n * head_dim);
    for h in 0..grid_h {
        let fy = h as f32 * scale;
        for w in 0..grid_w {
            let fx = w as f32 * scale;
            // position_ids = [wpos, hpos]; recomposition cats [freq[:, 0], freq[:, 1]] then repeats each ×2.
            for &inv in &inv_freq {
                let a = fx * inv;
                let (s, c) = a.sin_cos();
                cos.push(c);
                cos.push(c);
                sin.push(s);
                sin.push(s);
            }
            for &inv in &inv_freq {
                let a = fy * inv;
                let (s, c) = a.sin_cos();
                cos.push(c);
                cos.push(c);
                sin.push(s);
                sin.push(s);
            }
        }
    }
    (cos, sin)
}

/// Computes `Sam3SinePositionEmbedding` 2D position embeddings of shape
/// `[height * width, 2 * num_pos_feats]` (`[pos_y, pos_x]` channel order, matching PyTorch).
pub fn sine_position_encoding_2d(height: usize, width: usize, num_pos_feats: usize, normalize: bool) -> Vec<f32> {
    let scale = std::f32::consts::TAU;
    let eps = 1e-6f32;
    let temp = 10_000.0f32;
    let mut dim_t = Vec::with_capacity(num_pos_feats);
    for i in 0..num_pos_feats {
        dim_t.push(temp.powf((2 * (i / 2)) as f32 / num_pos_feats as f32));
    }
    let mut out = Vec::with_capacity(height * width * 2 * num_pos_feats);
    for y in 0..height {
        let mut ye = (y + 1) as f32;
        if normalize {
            ye = ye / (height as f32 + eps) * scale;
        }
        for x in 0..width {
            let mut xe = (x + 1) as f32;
            if normalize {
                xe = xe / (width as f32 + eps) * scale;
            }
            for i in (0..num_pos_feats).step_by(2) {
                out.push((ye / dim_t[i]).sin());
                out.push((ye / dim_t[i + 1]).cos());
            }
            for i in (0..num_pos_feats).step_by(2) {
                out.push((xe / dim_t[i]).sin());
                out.push((xe / dim_t[i + 1]).cos());
            }
        }
    }
    out
}

/// Computes `Sam3SinePositionEmbedding.encode_boxes` for `[num_queries, 4]` `(cx, cy, w, h)`
/// boxes into `[num_queries, 4 * num_pos_feats]` (`[pos_y, pos_x, pos_w, pos_h]` order).
pub fn encode_boxes_sine(boxes_cxcywh: &[f32], num_pos_feats: usize) -> Vec<f32> {
    let num_queries = boxes_cxcywh.len() / 4;
    let scale = std::f32::consts::TAU;
    let temp = 10_000.0f32;
    let mut dim_t = Vec::with_capacity(num_pos_feats);
    for i in 0..num_pos_feats {
        dim_t.push(temp.powf((2 * (i / 2)) as f32 / num_pos_feats as f32));
    }
    let mut out = Vec::with_capacity(num_queries * 4 * num_pos_feats);
    for q in 0..num_queries {
        let b = &boxes_cxcywh[q * 4..q * 4 + 4];
        let coords = [b[1] * scale, b[0] * scale, b[2] * scale, b[3] * scale]; // y, x, w, h
        for val in coords {
            for i in (0..num_pos_feats).step_by(2) {
                out.push((val / dim_t[i]).sin());
                out.push((val / dim_t[i + 1]).cos());
            }
        }
    }
    out
}

/// Thresholds controlling instance filtering and mask binarization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostprocessOptions {
    /// Minimum combined confidence `sigmoid(query_logit) * sigmoid(presence_logit)`.
    pub score_threshold: f32,
    /// Minimum bilinear-upsampled mask probability to mark a pixel foreground.
    pub mask_threshold: f32,
}

impl Default for PostprocessOptions {
    fn default() -> Self {
        Self {
            score_threshold: 0.3,
            mask_threshold: 0.5,
        }
    }
}

/// One detected object instance for a text concept prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    /// Combined score `query_score * presence_score` (matching `Sam3ImageProcessor`).
    pub score: f32,
    /// Raw per-query confidence `sigmoid(pred_logits[i])`.
    pub query_score: f32,
    /// Normalized bounding box `[x0, y0, x1, y1]` in `[0, 1]`.
    pub box_norm: [f32; 4],
    /// Pixel bounding box `[x0, y0, x1, y1]` in the original input image's coordinates.
    pub box_px: [f32; 4],
    /// Binary mask (`0` background, `1` foreground) of length `image_width * image_height`.
    pub mask: Vec<u8>,
}

/// Full postprocessed segmentation result for one image and one text prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentationResult {
    pub image_width: usize,
    pub image_height: usize,
    /// Global concept presence probability `sigmoid(presence_logit)`.
    pub presence_score: f32,
    /// Surviving instances sorted descending by `score` (empty when the concept is absent).
    pub instances: Vec<Instance>,
}

fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Bilinearly resizes a single-channel `src_w × src_h` float map to `dst_w × dst_h` with
/// `align_corners = false`, matching `torch.nn.functional.interpolate(..., mode="bilinear",
/// align_corners=False)`.
pub fn resize_bilinear_f32(src: &[f32], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let mut x0s = Vec::with_capacity(dst_w);
    let mut x1s = Vec::with_capacity(dst_w);
    let mut xws = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let sx = ((dx as f32 + 0.5) * (src_w as f32 / dst_w as f32) - 0.5).clamp(0.0, (src_w - 1) as f32);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        x0s.push(x0);
        x1s.push(x1);
        xws.push(sx - x0 as f32);
    }
    let mut out = vec![0.0f32; dst_w * dst_h];
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * (src_h as f32 / dst_h as f32) - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - y0 as f32;
        let wy0 = 1.0 - wy;
        let r0 = y0 * src_w;
        let r1 = y1 * src_w;
        let out_row = dy * dst_w;
        for dx in 0..dst_w {
            let wx = xws[dx];
            let wx0 = 1.0 - wx;
            let top = src[r0 + x0s[dx]] * wx0 + src[r0 + x1s[dx]] * wx;
            let bot = src[r1 + x0s[dx]] * wx0 + src[r1 + x1s[dx]] * wx;
            out[out_row + dx] = top * wy0 + bot * wy;
        }
    }
    out
}

/// Converts raw SAM 3 detector logits, normalized xyxy boxes, and `[Q, mask_h, mask_w]` mask
/// logits into presence-gated instances at `(image_width, image_height)`, matching
/// `Sam3ImageProcessor.post_process_instance_segmentation`.
#[allow(clippy::too_many_arguments)]
pub fn postprocess_instances(
    pred_logits: &[f32],
    presence_logit: f32,
    pred_boxes_xyxy: &[f32],
    pred_masks: &[f32],
    mask_width: usize,
    mask_height: usize,
    image_width: usize,
    image_height: usize,
    options: PostprocessOptions,
) -> Result<SegmentationResult> {
    let q = pred_logits.len();
    if pred_boxes_xyxy.len() != q * 4 {
        return Err(Error::Input("pred_boxes length must be 4 * num_queries".into()));
    }
    let mask_plane = mask_width * mask_height;
    if pred_masks.len() != q * mask_plane {
        return Err(Error::Input("pred_masks length mismatch".into()));
    }
    if image_width == 0 || image_height == 0 || mask_width == 0 || mask_height == 0 {
        return Err(Error::Input("image and mask dimensions must be positive".into()));
    }

    let presence_score = sigmoid_f32(presence_logit);
    let mut kept: Vec<(usize, f32, f32)> = Vec::new();
    for (i, &logit) in pred_logits.iter().enumerate() {
        let query_score = sigmoid_f32(logit);
        let score = query_score * presence_score;
        if score > options.score_threshold {
            kept.push((i, score, query_score));
        }
    }
    kept.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut instances = Vec::with_capacity(kept.len());
    let mut prob_plane = vec![0.0f32; mask_plane];
    for (idx, score, query_score) in kept {
        let b = &pred_boxes_xyxy[idx * 4..idx * 4 + 4];
        let box_norm = [b[0], b[1], b[2], b[3]];
        let box_px = [
            b[0] * image_width as f32,
            b[1] * image_height as f32,
            b[2] * image_width as f32,
            b[3] * image_height as f32,
        ];
        let raw_mask = &pred_masks[idx * mask_plane..(idx + 1) * mask_plane];
        for (dst, &logit) in prob_plane.iter_mut().zip(raw_mask) {
            *dst = sigmoid_f32(logit);
        }
        let resized = if mask_width == image_width && mask_height == image_height {
            prob_plane.clone()
        } else {
            resize_bilinear_f32(&prob_plane, mask_width, mask_height, image_width, image_height)
        };
        let mask = resized
            .into_iter()
            .map(|p| u8::from(p > options.mask_threshold))
            .collect();
        instances.push(Instance {
            score,
            query_score,
            box_norm,
            box_px,
            mask,
        });
    }

    Ok(SegmentationResult {
        image_width,
        image_height,
        presence_score,
        instances,
    })
}
