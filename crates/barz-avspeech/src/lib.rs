//! Incremental audiovisual speech primitives for `barz`.
//!
//! Without features, this crate provides pure-Rust configuration validation, timestamped
//! per-track 88x88 grayscale mouth-frame buffering (with bounded memory, gap/overlap/track
//! reset semantics, two-frame lookahead flush with no double-emission, and distinct-frame
//! coverage diagnostics), a 16 kHz mono log-mel audio frontend stacked to 25 Hz, and a
//! model-specific token vocabulary helper.
//!
//! Enabling `--features mlx` on macOS adds native MLX inference for the 5-frame spatiotemporal
//! visual frontend (lowered to `barz-mlx` `conv2d` + 2D ResNet-18 with per-track visual
//! feature caching), a bidirectional audiovisual Transformer encoder, and teacher-forced
//! candidate transcript scoring across `aligned`, `audio_only`, `shifted_video`, and optional
//! `video_only` controls.
//!
//! This crate returns diagnostic scores only and never authorizes commands. It carries no
//! research-only or restricted checkpoints.

use std::fmt;
use std::path::Path;

pub mod audio;
pub mod stream;
pub mod vocab;

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod mlx;

/// Expected mouth crop width and height in pixels.
pub const MOUTH_CROP_SIZE: usize = 88;
/// Number of grayscale pixels in one 88x88 mouth frame.
pub const MOUTH_CROP_PIXELS: usize = MOUTH_CROP_SIZE * MOUTH_CROP_SIZE;
/// Temporal receptive field width (frames) of the spatiotemporal visual stem (`[-2..=+2]`).
pub const VISUAL_TEMPORAL_KERNEL: usize = 5;
/// Lookahead frames required to settle an interior visual frame without right zero-padding.
pub const VISUAL_LOOKAHEAD_FRAMES: usize = 2;

/// Unique caller-assigned speaker/face track identifier.
pub type TrackId = u64;

/// Errors returned by `barz-avspeech`.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Config(String),
    Input(String),
    Window(String),
    Runtime(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "IO error: {e}"),
            Error::Config(msg) => write!(f, "avspeech config error: {msg}"),
            Error::Input(msg) => write!(f, "avspeech input error: {msg}"),
            Error::Window(msg) => write!(f, "avspeech window rejected: {msg}"),
            Error::Runtime(msg) => write!(f, "avspeech runtime error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// One timestamped 88x88 grayscale mouth crop for a single tracked face.
#[derive(Debug, Clone, Copy)]
pub struct MouthFrame<'a> {
    pub track_id: TrackId,
    /// Monotonic frame timestamp in seconds (same clock domain as audio timestamps).
    pub timestamp_s: f64,
    /// Detected lip/mouth width in source pixels (used to reject tiny/far faces).
    pub mouth_width_px: f32,
    /// Row-major 88x88 8-bit grayscale mouth patch.
    pub gray_88x88: &'a [u8; MOUTH_CROP_PIXELS],
}

/// Action taken when ingesting a mouth frame into a track ring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IngestAction {
    /// Started a fresh track segment (first frame, or first frame after reset/flush).
    StartedNewSegment,
    /// Appended continuously onto the active track segment.
    Appended,
    /// Track segment was reset because `timestamp_s - prev_timestamp_s > max_frame_gap_s`.
    ResetGap { prev_timestamp_s: f64, gap_s: f64 },
    /// Track segment was reset because `timestamp_s <= prev_timestamp_s` (overlap/regression).
    ResetOverlap { prev_timestamp_s: f64, timestamp_s: f64 },
}

/// Outcome of pushing one mouth frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngestResult {
    pub action: IngestAction,
    /// Number of newly settled visual frames computed and cached by this call.
    pub newly_settled: usize,
    /// Number of trailing frames still awaiting the 2-frame lookahead (or `flush_track`).
    pub pending_tail: usize,
    /// Total settled visual frames currently retained in this track's bounded cache.
    pub cached_frames: usize,
}

/// Outcome of explicitly flushing a track's trailing lookahead frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlushResult {
    /// Trailing frames emitted with right zero-padding (0 if already flushed or empty).
    pub newly_settled: usize,
    /// Total settled visual frames currently retained in this track's bounded cache.
    pub cached_frames: usize,
}

/// Explicit direction and magnitude of the shifted-video control (in 25 Hz video frames).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoShift {
    /// Delay video by `k` frames: output time `t` sees visual frame `(t - k) mod T`
    /// (matches circular `roll(+k, dim=0)`).
    DelayFrames(usize),
    /// Advance video by `k` frames: output time `t` sees visual frame `(t + k) mod T`
    /// (matches circular `roll(-k, dim=0)`).
    AdvanceFrames(usize),
}

impl VideoShift {
    /// Build a shift from a signed frame offset: positive delays video, negative advances video.
    /// Zero is rejected because a control shift must be non-zero.
    pub fn from_signed_frames(delta_frames: isize) -> Result<Self> {
        if delta_frames == 0 {
            return Err(Error::Input("video control shift must be non-zero frames".into()));
        }
        if delta_frames > 0 {
            Ok(VideoShift::DelayFrames(delta_frames as usize))
        } else {
            Ok(VideoShift::AdvanceFrames(delta_frames.unsigned_abs()))
        }
    }

    /// Build a shift from a signed millisecond offset at `fps` (e.g. `+480.0` ms at 25 Hz -> `DelayFrames(12)`).
    pub fn from_signed_ms(delta_ms: f64, fps: f64) -> Result<Self> {
        if !delta_ms.is_finite() || !fps.is_finite() || fps <= 0.0 {
            return Err(Error::Input(
                "shift milliseconds and fps must be finite and positive".into(),
            ));
        }
        let frames = (delta_ms * 1e-3 * fps).round() as isize;
        Self::from_signed_frames(frames)
    }

    /// Signed frame offset (`+k` for delay, `-k` for advance).
    pub fn signed_frames(self) -> isize {
        match self {
            VideoShift::DelayFrames(k) => k as isize,
            VideoShift::AdvanceFrames(k) => -(k as isize),
        }
    }

    /// Validate that the shift is non-zero and strictly smaller than `window_frames`.
    pub fn validate_for_window(self, window_frames: usize) -> Result<()> {
        let k = match self {
            VideoShift::DelayFrames(k) | VideoShift::AdvanceFrames(k) => k,
        };
        if k == 0 || k >= window_frames {
            return Err(Error::Input(format!(
                "video shift {self:?} must satisfy 0 < |shift| < window_frames ({window_frames})"
            )));
        }
        Ok(())
    }

    /// Source index mapped to output slot `t` under circular shift on length `len`.
    #[inline]
    pub fn source_index(self, t: usize, len: usize) -> usize {
        match self {
            VideoShift::DelayFrames(k) => (t + len - (k % len)) % len,
            VideoShift::AdvanceFrames(k) => (t + (k % len)) % len,
        }
    }
}

/// How the two left-edge and two right-edge frames of a scored window are padded for the
/// 5-frame spatiotemporal stem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeMode {
    /// Zero-pad BOTH the 2 left-edge and 2 right-edge frames of the scored window, reusing all
    /// `T - 4` interior cached frames. Matches fresh isolated-window recomputation bit-for-bit.
    WindowZeroPadded,
    /// Use real prior track context on the left edge when present in the ring; zero-pad only
    /// segment starts and open right edges. Matches full-track continuous streaming.
    ContinuousTrack,
}

/// Streaming ring, alignment, and quality-gate configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowConfig {
    pub sample_rate_hz: usize,
    pub video_fps: f64,
    pub max_window_s: f64,
    pub max_tracks: usize,
    pub max_cached_frames_per_track: usize,
    pub max_frame_gap_s: f64,
    pub max_align_error_s: f64,
    pub min_coverage: f32,
    pub min_distinct_frame_ratio: f32,
    pub min_median_mouth_width_px: f32,
    pub default_video_shift: VideoShift,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            video_fps: 25.0,
            max_window_s: 6.0,
            max_tracks: 8,
            max_cached_frames_per_track: 200,
            max_frame_gap_s: 0.25,
            max_align_error_s: 0.08,
            min_coverage: 0.90,
            min_distinct_frame_ratio: 0.80,
            min_median_mouth_width_px: 32.0,
            default_video_shift: VideoShift::DelayFrames(12),
        }
    }
}

impl WindowConfig {
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate_hz == 0 {
            return Err(Error::Config("sample_rate_hz must be > 0".into()));
        }
        if !self.video_fps.is_finite() || self.video_fps <= 0.0 {
            return Err(Error::Config("video_fps must be positive and finite".into()));
        }
        if !self.max_window_s.is_finite() || self.max_window_s <= 0.0 {
            return Err(Error::Config("max_window_s must be positive and finite".into()));
        }
        if self.max_tracks == 0 {
            return Err(Error::Config("max_tracks must be > 0".into()));
        }
        let min_ring = (self.max_window_s * self.video_fps).ceil() as usize;
        if self.max_cached_frames_per_track < min_ring {
            return Err(Error::Config(format!(
                "max_cached_frames_per_track ({}) must be >= max_window_s * video_fps ({min_ring})",
                self.max_cached_frames_per_track
            )));
        }
        if !self.max_frame_gap_s.is_finite() || self.max_frame_gap_s <= 0.0 {
            return Err(Error::Config("max_frame_gap_s must be positive and finite".into()));
        }
        if !self.max_align_error_s.is_finite() || self.max_align_error_s <= 0.0 {
            return Err(Error::Config("max_align_error_s must be positive and finite".into()));
        }
        if !self.min_coverage.is_finite() || !(0.0..=1.0).contains(&self.min_coverage) {
            return Err(Error::Config("min_coverage must be in [0, 1]".into()));
        }
        if !self.min_distinct_frame_ratio.is_finite() || !(0.0..=1.0).contains(&self.min_distinct_frame_ratio) {
            return Err(Error::Config("min_distinct_frame_ratio must be in [0, 1]".into()));
        }
        if !self.min_median_mouth_width_px.is_finite() || self.min_median_mouth_width_px < 0.0 {
            return Err(Error::Config(
                "min_median_mouth_width_px must be non-negative and finite".into(),
            ));
        }
        Ok(())
    }
}

/// Alignment, coverage, distinct-frame rate, and cache-reuse diagnostics for a scored window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowDiagnostics {
    /// Number of 25 Hz time steps in the scored window.
    pub window_frames: usize,
    /// Number of target 25 Hz slots whose nearest frame was within `max_align_error_s`.
    pub covered_slots: usize,
    /// `covered_slots / window_frames`.
    pub coverage_ratio: f32,
    /// Count of distinct raw source frames mapped onto the `window_frames` slots.
    pub distinct_source_frames: usize,
    /// `distinct_source_frames / window_frames` (distinguishes 15 Hz from 25 Hz).
    pub distinct_frame_ratio: f32,
    /// `distinct_source_frames / duration_s`.
    pub effective_fps: f64,
    /// Maximum absolute timestamp error across all target 25 Hz slots (seconds).
    pub max_align_error_s: f64,
    /// Median `mouth_width_px` across mapped slots.
    pub median_mouth_width_px: f32,
    /// Visual feature frames reused directly from the per-track settled cache.
    pub reused_visual_frames: usize,
    /// Visual feature frames evaluated ephemerally for window edges or non-contiguous slots.
    pub computed_visual_frames: usize,
    /// Exact video shift applied to the `shifted_video` control.
    pub video_shift: VideoShift,
    /// Edge padding policy used for the visual window.
    pub edge_mode: EdgeMode,
}

/// Teacher-forced log-probability score for one candidate under one modality control.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlScore {
    pub total_logprob: f32,
    pub mean_logprob: f32,
    pub token_logprobs: Vec<f32>,
}

/// Diagnostic control comparison for one candidate token sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateComparison {
    pub candidate_tokens: Vec<u32>,
    pub aligned: ControlScore,
    pub audio_only: ControlScore,
    pub shifted_video: ControlScore,
    pub video_only: Option<ControlScore>,
    /// `aligned.mean_logprob - audio_only.mean_logprob`.
    pub delta_vs_audio_only: f32,
    /// `aligned.mean_logprob - shifted_video.mean_logprob`.
    pub delta_vs_shifted_video: f32,
}

/// Full diagnostic result returned by `score_candidates`.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowScoreReport {
    pub diagnostics: WindowDiagnostics,
    pub comparisons: Vec<CandidateComparison>,
}

/// Visual frontend configuration (`5x7x7` stem + 4-stage 2D ResNet).
#[derive(Debug, Clone, PartialEq)]
pub struct VisualConfig {
    pub input_size: usize,
    pub stem_channels: usize,
    pub stage_channels: [usize; 4],
    pub stage_blocks: [usize; 4],
    pub feature_dim: usize,
    pub pixel_mean: f32,
    pub pixel_std: f32,
}

/// Audio log-mel frontend configuration (stacked to match 25 Hz video rate).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioConfig {
    pub sample_rate_hz: usize,
    pub num_mel_bins: usize,
    pub stack_factor: usize,
    pub window_ms: f32,
    pub hop_ms: f32,
    pub layer_norm_eps: f32,
}

impl AudioConfig {
    pub fn feature_dim(&self) -> usize {
        self.num_mel_bins * self.stack_factor
    }
}

/// Bidirectional audiovisual Transformer encoder configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub ffn_dim: usize,
    pub layer_norm_eps: f32,
}

/// Autoregressive / teacher-forced Transformer decoder configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub max_target_positions: usize,
    pub layer_norm_eps: f32,
}

/// Complete audiovisual speech model configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub visual: VisualConfig,
    pub audio: AudioConfig,
    pub encoder: EncoderConfig,
    pub decoder: DecoderConfig,
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("invalid JSON: {e}")))?;
        let arch = req_str(&v, "architecture")?;
        if arch != "av_speech" {
            return Err(Error::Config(format!(
                "unsupported architecture {arch:?}, expected \"av_speech\""
            )));
        }

        let vis = req_obj(&v, "visual")?;
        let visual = VisualConfig {
            input_size: req_usize(vis, "input_size")?,
            stem_channels: req_usize(vis, "stem_channels")?,
            stage_channels: req_usize_array::<4>(vis, "stage_channels")?,
            stage_blocks: req_usize_array::<4>(vis, "stage_blocks")?,
            feature_dim: req_usize(vis, "feature_dim")?,
            pixel_mean: req_f32(vis, "pixel_mean")?,
            pixel_std: req_f32(vis, "pixel_std")?,
        };

        let aud = req_obj(&v, "audio")?;
        let audio = AudioConfig {
            sample_rate_hz: req_usize(aud, "sample_rate_hz")?,
            num_mel_bins: req_usize(aud, "num_mel_bins")?,
            stack_factor: req_usize(aud, "stack_factor")?,
            window_ms: req_f32(aud, "window_ms")?,
            hop_ms: req_f32(aud, "hop_ms")?,
            layer_norm_eps: req_f32(aud, "layer_norm_eps")?,
        };

        let enc = req_obj(&v, "encoder")?;
        let encoder = EncoderConfig {
            dim: req_usize(enc, "dim")?,
            depth: req_usize(enc, "depth")?,
            num_heads: req_usize(enc, "num_heads")?,
            ffn_dim: req_usize(enc, "ffn_dim")?,
            layer_norm_eps: req_f32(enc, "layer_norm_eps")?,
        };

        let dec = req_obj(&v, "decoder")?;
        let decoder = DecoderConfig {
            dim: req_usize(dec, "dim")?,
            depth: req_usize(dec, "depth")?,
            num_heads: req_usize(dec, "num_heads")?,
            ffn_dim: req_usize(dec, "ffn_dim")?,
            vocab_size: req_usize(dec, "vocab_size")?,
            bos_token_id: req_u32(dec, "bos_token_id")?,
            eos_token_id: req_u32(dec, "eos_token_id")?,
            pad_token_id: req_u32(dec, "pad_token_id")?,
            max_target_positions: req_usize(dec, "max_target_positions")?,
            layer_norm_eps: req_f32(dec, "layer_norm_eps")?,
        };

        let cfg = Self {
            visual,
            audio,
            encoder,
            decoder,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.visual.input_size != MOUTH_CROP_SIZE {
            return Err(Error::Config(format!(
                "visual.input_size must be {MOUTH_CROP_SIZE}, got {}",
                self.visual.input_size
            )));
        }
        if self.visual.stem_channels == 0
            || self.visual.stage_channels.contains(&0)
            || self.visual.stage_blocks.contains(&0)
        {
            return Err(Error::Config("visual channels and block counts must be > 0".into()));
        }
        if self.visual.feature_dim != self.visual.stage_channels[3] {
            return Err(Error::Config(format!(
                "visual.feature_dim ({}) must equal stage_channels[3] ({})",
                self.visual.feature_dim, self.visual.stage_channels[3]
            )));
        }
        if !self.visual.pixel_mean.is_finite() || !self.visual.pixel_std.is_finite() || self.visual.pixel_std <= 0.0 {
            return Err(Error::Config(
                "visual pixel_mean/pixel_std must be finite with pixel_std > 0".into(),
            ));
        }
        if self.audio.sample_rate_hz == 0
            || self.audio.num_mel_bins == 0
            || self.audio.stack_factor == 0
            || !self.audio.window_ms.is_finite()
            || self.audio.window_ms <= 0.0
            || !self.audio.hop_ms.is_finite()
            || self.audio.hop_ms <= 0.0
            || !self.audio.layer_norm_eps.is_finite()
            || self.audio.layer_norm_eps <= 0.0
        {
            return Err(Error::Config("invalid audio frontend parameters".into()));
        }
        if self.encoder.dim == 0
            || self.encoder.depth == 0
            || self.encoder.num_heads == 0
            || self.encoder.ffn_dim == 0
            || !self.encoder.dim.is_multiple_of(self.encoder.num_heads)
            || !self.encoder.layer_norm_eps.is_finite()
            || self.encoder.layer_norm_eps <= 0.0
        {
            return Err(Error::Config("invalid encoder parameters".into()));
        }
        if self.decoder.dim == 0
            || self.decoder.depth == 0
            || self.decoder.num_heads == 0
            || self.decoder.ffn_dim == 0
            || !self.decoder.dim.is_multiple_of(self.decoder.num_heads)
            || self.decoder.vocab_size == 0
            || self.decoder.max_target_positions == 0
            || (self.decoder.bos_token_id as usize) >= self.decoder.vocab_size
            || (self.decoder.eos_token_id as usize) >= self.decoder.vocab_size
            || (self.decoder.pad_token_id as usize) >= self.decoder.vocab_size
            || !self.decoder.layer_norm_eps.is_finite()
            || self.decoder.layer_norm_eps <= 0.0
        {
            return Err(Error::Config("invalid decoder parameters".into()));
        }
        Ok(())
    }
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

fn req_u32(v: &serde_json::Value, key: &str) -> Result<u32> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| Error::Config(format!("missing u32 field {key:?}")))
}

fn req_f32(v: &serde_json::Value, key: &str) -> Result<f32> {
    let x = v
        .get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| Error::Config(format!("missing numeric field {key:?}")))?;
    Ok(x as f32)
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
