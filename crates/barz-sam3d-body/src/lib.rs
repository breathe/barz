//! Opt-in SAM 3D Body (`facebook/sam-3d-body-dinov3`) 3D human mesh recovery on macOS MLX,
//! separately licensed under Meta's SAM License (see `LICENSE` and `NOTICE` in this crate).
//!
//! Without features, this crate provides pure-Rust configuration parsing, image crop and
//! affine preprocessing, camera-ray Fourier encoding, MHR parameter decoding/fusion, and
//! `.obj` mesh export on all platforms. Enabling the `mlx` feature on macOS adds native
//! MLX GPU/CPU inference with zero runtime Python and zero TorchScript, pairing the
//! user-supplied local SAM 3D Body checkpoint with official Apache-2.0 MHR per-LOD `.npz`
//! assets via [`barz_body::MhrModel`].

use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub mod mhr_params;
pub mod preprocess;

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

/// Errors returned by `barz-sam3d-body`.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Config(String),
    Input(String),
    Body(barz_body::Error),
    Runtime(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "IO error: {e}"),
            Error::Config(msg) => write!(f, "SAM 3D Body config error: {msg}"),
            Error::Input(msg) => write!(f, "SAM 3D Body input error: {msg}"),
            Error::Body(e) => write!(f, "MHR body error: {e}"),
            Error::Runtime(msg) => write!(f, "SAM 3D Body runtime error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Body(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<barz_body::Error> for Error {
    fn from(e: barz_body::Error) -> Self {
        Error::Body(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Axis-aligned person bounding box in original image pixels `(x1, y1, x2, y2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Result<Self> {
        let bbox = Self { x1, y1, x2, y2 };
        bbox.validate()?;
        Ok(bbox)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.x1.is_finite() || !self.y1.is_finite() || !self.x2.is_finite() || !self.y2.is_finite() {
            return Err(Error::Input("bounding box coordinates must be finite".into()));
        }
        if self.x2 <= self.x1 || self.y2 <= self.y1 {
            return Err(Error::Input(format!(
                "bounding box must have x2 > x1 and y2 > y1, got ({}, {}, {}, {})",
                self.x1, self.y1, self.x2, self.y2
            )));
        }
        Ok(())
    }
}

/// Pinhole camera intrinsics for the full input image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraIntrinsics {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

impl CameraIntrinsics {
    /// SAM 3D Body's default intrinsics when none are supplied by the caller:
    /// `fx = fy = hypot(width, height)`, `cx = width / 2`, `cy = height / 2`.
    pub fn default_for_image(width: usize, height: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::Input("image dimensions must be non-zero".into()));
        }
        let w = width as f32;
        let h = height as f32;
        let f = w.hypot(h);
        Ok(Self {
            fx: f,
            fy: f,
            cx: w * 0.5,
            cy: h * 0.5,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if !self.fx.is_finite() || !self.fy.is_finite() || !self.cx.is_finite() || !self.cy.is_finite() {
            return Err(Error::Input("camera intrinsics must be finite".into()));
        }
        if self.fx <= 0.0 || self.fy <= 0.0 {
            return Err(Error::Input(format!(
                "focal lengths must be positive, got fx={}, fy={}",
                self.fx, self.fy
            )));
        }
        Ok(())
    }
}

/// Inference pipeline mode controlling crop count and hand refinement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceMode {
    /// Single body crop (1 backbone pass + 1 body decoder pass).
    BodyOnly,
    /// Full body + left/right hand crops (3 backbone passes + body decoder + 2 hand decoders
    /// + optional keypoint-prompted body refinement + wrist IK fusion).
    Full,
}

/// DINOv3 ViT backbone configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct BackboneConfig {
    pub kind: String,
    pub embed_dim: usize,
    pub patch_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_hidden_dim: usize,
    pub num_storage_tokens: usize,
    pub layer_norm_eps: f32,
}

/// Promptable transformer decoder configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mlp_dim: usize,
    pub layer_norm_eps: f32,
    pub repeat_pe: bool,
    pub use_intrin_center: bool,
    pub do_interm_preds: bool,
    pub do_hand_detect_tokens: bool,
    pub do_keypoint_tokens: bool,
    pub do_keypoint3d_tokens: bool,
}

/// Prompt encoder configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptEncoderConfig {
    pub num_body_joints: usize,
    pub mask_embed_type: String,
}

/// Perspective camera head configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraHeadConfig {
    pub default_scale_factor_body: f32,
    pub default_scale_factor_hand: f32,
}

/// Complete SAM 3D Body model configuration loaded from a converted `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub image_size: [usize; 2],
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub backbone: BackboneConfig,
    pub decoder: DecoderConfig,
    pub prompt_encoder: PromptEncoderConfig,
    pub camera_head: CameraHeadConfig,
    pub enable_body: bool,
    pub enable_hand: bool,
}

impl Config {
    /// Load and validate a `config.json` written by `crates/barz-sam3d-body/tools/convert_sam3d_body.py`.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text)
    }

    /// Parse and validate a `config.json` string.
    pub fn from_json(text: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("invalid JSON: {e}")))?;

        let arch = req_str(&v, "architecture")?;
        if arch != "sam_3d_body" {
            return Err(Error::Config(format!(
                "unsupported architecture {arch:?}, expected \"sam_3d_body\""
            )));
        }

        let image_size = req_usize_array::<2>(&v, "image_size")?;
        let image_mean = req_f32_array::<3>(&v, "image_mean")?;
        let image_std = req_f32_array::<3>(&v, "image_std")?;

        let bb = req_obj(&v, "backbone")?;
        let backbone = BackboneConfig {
            kind: req_str(bb, "type")?.to_string(),
            embed_dim: req_usize(bb, "embed_dim")?,
            patch_size: req_usize(bb, "patch_size")?,
            depth: req_usize(bb, "depth")?,
            num_heads: req_usize(bb, "num_heads")?,
            mlp_hidden_dim: req_usize(bb, "mlp_hidden_dim")?,
            num_storage_tokens: req_usize(bb, "num_storage_tokens")?,
            layer_norm_eps: req_f32(bb, "layer_norm_eps")?,
        };

        let dec = req_obj(&v, "decoder")?;
        let decoder = DecoderConfig {
            dim: req_usize(dec, "dim")?,
            depth: req_usize(dec, "depth")?,
            heads: req_usize(dec, "heads")?,
            head_dim: req_usize(dec, "head_dim")?,
            mlp_dim: req_usize(dec, "mlp_dim")?,
            layer_norm_eps: req_f32(dec, "layer_norm_eps")?,
            repeat_pe: req_bool(dec, "repeat_pe")?,
            use_intrin_center: req_bool(dec, "use_intrin_center")?,
            do_interm_preds: req_bool(dec, "do_interm_preds")?,
            do_hand_detect_tokens: req_bool(dec, "do_hand_detect_tokens")?,
            do_keypoint_tokens: req_bool(dec, "do_keypoint_tokens")?,
            do_keypoint3d_tokens: req_bool(dec, "do_keypoint3d_tokens")?,
        };

        let pe = req_obj(&v, "prompt_encoder")?;
        let prompt_encoder = PromptEncoderConfig {
            num_body_joints: req_usize(pe, "num_body_joints")?,
            mask_embed_type: req_str(pe, "mask_embed_type")?.to_string(),
        };

        let ch = req_obj(&v, "camera_head")?;
        let camera_head = CameraHeadConfig {
            default_scale_factor_body: req_f32(ch, "default_scale_factor_body")?,
            default_scale_factor_hand: req_f32(ch, "default_scale_factor_hand")?,
        };

        let cfg = Config {
            image_size,
            image_mean,
            image_std,
            backbone,
            decoder,
            prompt_encoder,
            camera_head,
            enable_body: req_bool(&v, "enable_body")?,
            enable_hand: req_bool(&v, "enable_hand")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.image_size[0] == 0 || self.image_size[1] == 0 {
            return Err(Error::Config("image_size dimensions must be > 0".into()));
        }
        if self.backbone.patch_size == 0 {
            return Err(Error::Config("backbone.patch_size must be > 0".into()));
        }
        if !self.image_size[0].is_multiple_of(self.backbone.patch_size)
            || !self.image_size[1].is_multiple_of(self.backbone.patch_size)
        {
            return Err(Error::Config(format!(
                "image_size {:?} must be divisible by patch_size {}",
                self.image_size, self.backbone.patch_size
            )));
        }
        for (i, &s) in self.image_std.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::Config(format!(
                    "image_std[{i}] must be positive and finite, got {s}"
                )));
            }
        }
        for (i, &m) in self.image_mean.iter().enumerate() {
            if !m.is_finite() {
                return Err(Error::Config(format!("image_mean[{i}] must be finite, got {m}")));
            }
        }
        if self.backbone.embed_dim == 0
            || self.backbone.depth == 0
            || self.backbone.num_heads == 0
            || self.backbone.mlp_hidden_dim == 0
        {
            return Err(Error::Config("backbone dimensions must be > 0".into()));
        }
        if !self.backbone.embed_dim.is_multiple_of(self.backbone.num_heads) {
            return Err(Error::Config(format!(
                "backbone.embed_dim ({}) not divisible by num_heads ({})",
                self.backbone.embed_dim, self.backbone.num_heads
            )));
        }
        let head_dim = self.backbone.embed_dim / self.backbone.num_heads;
        if !head_dim.is_multiple_of(4) {
            return Err(Error::Config(format!(
                "backbone head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
            )));
        }
        if !self.backbone.layer_norm_eps.is_finite() || self.backbone.layer_norm_eps <= 0.0 {
            return Err(Error::Config(
                "backbone.layer_norm_eps must be positive and finite".into(),
            ));
        }
        if self.decoder.dim == 0
            || self.decoder.depth == 0
            || self.decoder.heads == 0
            || self.decoder.head_dim == 0
            || self.decoder.mlp_dim == 0
        {
            return Err(Error::Config("decoder dimensions must be > 0".into()));
        }
        if !self.decoder.layer_norm_eps.is_finite() || self.decoder.layer_norm_eps <= 0.0 {
            return Err(Error::Config(
                "decoder.layer_norm_eps must be positive and finite".into(),
            ));
        }
        if self.prompt_encoder.num_body_joints != 70 {
            return Err(Error::Config(format!(
                "expected 70 MHR body joints in prompt_encoder, got {}",
                self.prompt_encoder.num_body_joints
            )));
        }
        if !self.camera_head.default_scale_factor_body.is_finite()
            || self.camera_head.default_scale_factor_body <= 0.0
            || !self.camera_head.default_scale_factor_hand.is_finite()
            || self.camera_head.default_scale_factor_hand <= 0.0
        {
            return Err(Error::Config(
                "camera_head default_scale_factor values must be positive and finite".into(),
            ));
        }
        Ok(())
    }

    pub fn grid_size(&self) -> (usize, usize) {
        (
            self.image_size[1] / self.backbone.patch_size,
            self.image_size[0] / self.backbone.patch_size,
        )
    }
}

/// 3D human mesh and rig estimate returned by SAM 3D Body.
#[derive(Debug, Clone)]
pub struct BodyEstimate {
    /// Posed mesh vertices in meters (SAM 3D Body camera-aligned coordinates: `[y, z]` negated
    /// relative to MHR's internal Y-up centimeter frame). Add `pred_cam_t` to place in full
    /// camera coordinates.
    pub vertices: Vec<[f32; 3]>,
    /// Triangle face indices matching the chosen MHR output LOD.
    pub faces: Vec<[u32; 3]>,
    /// 70 regressed MHR 3D keypoints in meters (same frame as `vertices`).
    pub keypoints_3d: Vec<[f32; 3]>,
    /// 70 projected 2D keypoints in original image pixel coordinates `(x, y)`.
    pub keypoints_2d: Vec<[f32; 2]>,
    /// 127 MHR skeleton joint positions in meters (same frame as `vertices`).
    pub joint_coords: Vec<[f32; 3]>,
    /// Raw predicted weak-perspective camera `[s, tx, ty]`.
    pub pred_cam: [f32; 3],
    /// Perspective camera translation `[tx, ty, tz]` in meters.
    pub pred_cam_t: [f32; 3],
    /// Camera focal length `fx` used for projection.
    pub focal_length: f32,
    /// Full 204-element MHR model parameter vector (usable directly with [`barz_body::MhrModel`]).
    pub mhr_model_params: Vec<f32>,
    /// 45 MHR identity shape coefficients (usable directly with [`barz_body::MhrModel`]).
    pub shape_params: Vec<f32>,
    /// Predicted left (`[0]`) and right (`[1]`) hand boxes in `[0, 1]` crop coordinates `[cx, cy, w, h]`.
    pub hand_boxes: [[f32; 4]; 2],
    /// Predicted left (`[0]`) and right (`[1]`) hand presence logits.
    pub hand_logits: [[f32; 2]; 2],
}

/// Write a posed mesh (`vertices` and 0-indexed `faces`) to a Wavefront `.obj` file.
/// If `cam_t` is `Some([tx, ty, tz])`, each vertex is translated into full camera coordinates.
pub fn write_obj(path: &Path, vertices: &[[f32; 3]], faces: &[[u32; 3]], cam_t: Option<[f32; 3]>) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    let [tx, ty, tz] = cam_t.unwrap_or([0.0, 0.0, 0.0]);
    for v in vertices {
        writeln!(w, "v {:.6} {:.6} {:.6}", v[0] + tx, v[1] + ty, v[2] + tz)?;
    }
    for f in faces {
        writeln!(w, "f {} {} {}", f[0] + 1, f[1] + 1, f[2] + 1)?;
    }
    w.flush()?;
    Ok(())
}

fn req_obj<'a>(v: &'a serde_json::Value, key: &str) -> Result<&'a serde_json::Value> {
    v.get(key)
        .filter(|x| x.is_object())
        .ok_or_else(|| Error::Config(format!("missing object field {key:?}")))
}

fn req_str<'a>(v: &'a serde_json::Value, key: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(|x| x.as_str())
        .ok_or_else(|| Error::Config(format!("missing string field {key:?}")))
}

fn req_usize(v: &serde_json::Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| Error::Config(format!("missing unsigned integer field {key:?}")))
}

fn req_f32(v: &serde_json::Value, key: &str) -> Result<f32> {
    let x = v
        .get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| Error::Config(format!("missing numeric field {key:?}")))?;
    Ok(x as f32)
}

fn req_bool(v: &serde_json::Value, key: &str) -> Result<bool> {
    v.get(key)
        .and_then(|x| x.as_bool())
        .ok_or_else(|| Error::Config(format!("missing bool field {key:?}")))
}

fn req_usize_array<const N: usize>(v: &serde_json::Value, key: &str) -> Result<[usize; N]> {
    let arr = v
        .get(key)
        .and_then(|x| x.as_array())
        .ok_or_else(|| Error::Config(format!("missing array field {key:?}")))?;
    if arr.len() != N {
        return Err(Error::Config(format!(
            "field {key:?} expected {N} elements, got {}",
            arr.len()
        )));
    }
    let mut out = [0usize; N];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| Error::Config(format!("field {key:?}[{i}] must be a non-negative integer")))?;
    }
    Ok(out)
}

fn req_f32_array<const N: usize>(v: &serde_json::Value, key: &str) -> Result<[f32; N]> {
    let arr = v
        .get(key)
        .and_then(|x| x.as_array())
        .ok_or_else(|| Error::Config(format!("missing array field {key:?}")))?;
    if arr.len() != N {
        return Err(Error::Config(format!(
            "field {key:?} expected {N} elements, got {}",
            arr.len()
        )));
    }
    let mut out = [0.0f32; N];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item
            .as_f64()
            .ok_or_else(|| Error::Config(format!("field {key:?}[{i}] must be numeric")))? as f32;
    }
    Ok(out)
}
