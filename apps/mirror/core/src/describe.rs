//! Click-grounded image description (`"What's this?"`) for Barz Mirror
//! (`apps/mirror/core/src/describe.rs`).
//!
//! Pure-Rust model enum, pinned still type, source-UV click marker drawing, and question/context
//! bounds compile and test on every platform (macOS, Linux, iOS, Android). The macOS-only
//! [`MirrorDescriber`] wraps `Qwen4Mlx` (4-bit) + `Qwen4MlxVision` directly (no general backend
//! trait; Commit D adds Gemma 4 12B 8-bit as a second enum variant) on its own dedicated OS
//! thread separate from DINOv3, LiftFeat, and E2B chat.
//!
//! Safety and lifecycle invariants:
//! - Off by default (`DescribeModelKind::Off`); nothing loads until the user explicitly chooses
//!   a model and triggers a description.
//! - Each description runs on a fresh, stateless Qwen4 conversation (`lm.truncate(0)` before and
//!   immediately after every turn) so no image embeddings or KV state linger across requests.
//! - Cancellation checks an atomic high-water mark (`cancelled_up_to >= request_id`) before
//!   vision encoding, after vision encoding, before prefill (and between chunks if chunked),
//!   and on every decode token. Cancelling a request discards only that request and keeps the
//!   loaded model weights resident for the next click.
//! - Dropping [`MirrorDescriber`] explicitly releases every MLX array BEFORE calling
//!   `barz_mlx::clear_cache()` so GPU memory returns promptly on Unload, model switch, Off, or
//!   window close.

use std::fmt;

/// Context window allocated for single-turn click descriptions.
/// Budget: ~90 system/template + <=280 image + <=300 question + <=192 answer << 2,048.
pub const DESCRIBE_MAX_POSITIONS: usize = 2048;

/// Maximum image tokens encoded by Qwen4's vision encoder (matches 21/24 strict and 5/6
/// moved-marker pairs at DINOv3 input resolution ~688×384 without upscaling).
pub const DESCRIBE_IMAGE_TOKENS: usize = 256;

/// Maximum user question length in Unicode scalar values.
pub const DESCRIBE_MAX_QUESTION_CHARS: usize = 600;

/// Maximum tokens generated for one description answer.
pub const DESCRIBE_MAX_ANSWER_TOKENS: usize = 192;

/// Default prompt used by the direct "What's this?" button.
pub const DEFAULT_DESCRIBE_QUESTION: &str =
    "What specific object or part is directly under the green crosshair? Answer concisely in 1 to 2 sentences.";

/// System instruction grounding Qwen4 on the bright green crosshair drawn on the unmirrored still.
pub const DESCRIBE_SYSTEM_PROMPT: &str = "\
You answer questions about the specific object or part directly under the bright green \
circle-and-crosshair in the image. Focus on the exact marked spot rather than the whole scene. \
Answer directly and concisely in plain language.";

/// Concrete describer model choice offered in the mirror panel (no general backend trait).
/// Commit D adds Gemma 4 12B 8-bit as variant `2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum DescribeModelKind {
    #[default]
    Off = 0,
    Qwen4Mlx4Bit = 1,
}

impl DescribeModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DescribeModelKind::Off => "off",
            DescribeModelKind::Qwen4Mlx4Bit => "qwen4_mlx_4bit",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            DescribeModelKind::Off => "Off",
            DescribeModelKind::Qwen4Mlx4Bit => "Qwen4 4-bit",
        }
    }

    pub fn estimated_memory_gb(self) -> u32 {
        match self {
            DescribeModelKind::Off => 0,
            DescribeModelKind::Qwen4Mlx4Bit => 22,
        }
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(DescribeModelKind::Off),
            1 => Some(DescribeModelKind::Qwen4Mlx4Bit),
            _ => None,
        }
    }
}

/// Unmirrored RGB8 source still pinned at the exact clicked frame (`expected_frame_id` from
/// `MirrorEngine`'s 4-frame feature ring) together with its source-space normalized UV and
/// monotonic `click_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct PinnedClickStill {
    pub click_id: u64,
    pub frame_id: u64,
    pub u: f32,
    pub v: f32,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Output of one completed click description, with phase timings for presentation-gap analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct DescribeOutput {
    pub model: DescribeModelKind,
    pub answer: String,
    pub truncated: bool,
    pub vision_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub image_tokens: usize,
    pub answer_tokens: usize,
}

/// Failure or cancellation returned by a description request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DescribeError {
    Cancelled,
    QuestionTooLong(String),
    InvalidInput(String),
    Model(String),
    Format(String),
}

impl fmt::Display for DescribeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DescribeError::Cancelled => write!(f, "description cancelled"),
            DescribeError::QuestionTooLong(m) => write!(f, "question too long: {m}"),
            DescribeError::InvalidInput(m) => write!(f, "invalid description input: {m}"),
            DescribeError::Model(m) => write!(f, "describer model error: {m}"),
            DescribeError::Format(m) => write!(f, "describer format error: {m}"),
        }
    }
}

impl std::error::Error for DescribeError {}

/// Validates and normalizes the user's question text before tokenization.
/// Empty or whitespace-only questions fall back to [`DEFAULT_DESCRIBE_QUESTION`].
pub fn normalize_describe_question(question: &str) -> Result<String, DescribeError> {
    let trimmed = question.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_DESCRIBE_QUESTION.to_string());
    }
    let chars = trimmed.chars().count();
    if chars > DESCRIBE_MAX_QUESTION_CHARS {
        return Err(DescribeError::QuestionTooLong(format!(
            "{chars} characters exceeds the {DESCRIBE_MAX_QUESTION_CHARS}-character limit; please ask a shorter question"
        )));
    }
    Ok(trimmed.to_string())
}

/// Draws a bright green circle + crosshair (`[40, 255, 80]`) at normalized unmirrored source
/// coordinates `(u, v)` in `[0, 1]^2` onto a copy of `rgb` (`width × height × 3`).
///
/// The source image is kept unmirrored so text on objects stays readable; `(u, v)` is the
/// exact source-space UV produced by `DisplayTransform::view_to_uv` and stored with
/// [`PinnedClickStill`].
pub fn draw_click_marker(rgb: &[u8], width: usize, height: usize, u: f32, v: f32) -> Result<Vec<u8>, DescribeError> {
    if width == 0 || height == 0 {
        return Err(DescribeError::InvalidInput(format!(
            "invalid image dimensions {width}x{height}"
        )));
    }
    let expected_len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| DescribeError::InvalidInput("image byte size overflow".into()))?;
    if rgb.len() != expected_len {
        return Err(DescribeError::InvalidInput(format!(
            "expected {expected_len} RGB bytes for {width}x{height}, got {}",
            rgb.len()
        )));
    }
    if !u.is_finite() || !v.is_finite() {
        return Err(DescribeError::InvalidInput(format!("non-finite click UV ({u}, {v})")));
    }

    let u = u.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let mut out = rgb.to_vec();
    let cx = (u * width as f32).round().clamp(0.0, (width - 1) as f32) as isize;
    let cy = (v * height as f32).round().clamp(0.0, (height - 1) as f32) as isize;
    let radius = (width.min(height) as f32 * 0.045).clamp(8.0, 28.0) as isize;

    let mut paint = |x: isize, y: isize, col: [u8; 3]| {
        if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
            let i = ((y as usize) * width + (x as usize)) * 3;
            out[i] = col[0];
            out[i + 1] = col[1];
            out[i + 2] = col[2];
        }
    };

    for dy in -(radius + 3)..=(radius + 3) {
        for dx in -(radius + 3)..=(radius + 3) {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            let on_ring = (d - radius as f32).abs() <= 1.8;
            let on_cross = (dx.abs() <= 1 && dy.abs() <= radius + 2 && dy.abs() >= 3)
                || (dy.abs() <= 1 && dx.abs() <= radius + 2 && dx.abs() >= 3);
            if on_ring || on_cross {
                paint(cx + dx, cy + dy, [40, 255, 80]);
            }
        }
    }
    Ok(out)
}

#[cfg(target_os = "macos")]
mod macos_describer {
    use super::*;
    use barz_gen::causal_lm::{CausalLm, Choice};
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::constraint::Allowed;
    use barz_gen::image::Rgb8;
    use barz_gen::models::qwen4::image::{SIDE, Vision};
    use barz_gen::models::qwen4::mlx::vision::Qwen4MlxVision;
    use barz_gen::models::qwen4::mlx::{Device, Options, Qwen4Mlx, Weights};
    use barz_gen::models::qwen4::{self, ImageRows};
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::tokenizer::{TokenId, Tokenizer};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    #[derive(Debug)]
    struct LoadedQwen4 {
        lm: Qwen4Mlx,
        vision: Qwen4MlxVision,
        tokenizer: Tokenizer,
        stop_tokens: Vec<TokenId>,
    }

    /// Concrete macOS MLX click describer wrapping Qwen4 35B-A3B 4-bit (`Qwen4Mlx` +
    /// `Qwen4MlxVision`) on a dedicated OS thread (`org.barz.mirror.describe`).
    #[derive(Debug)]
    pub struct MirrorDescriber {
        model: DescribeModelKind,
        loaded: Option<LoadedQwen4>,
        image_tokens: usize,
        prefill_chunk: Option<usize>,
    }

    impl Drop for MirrorDescriber {
        fn drop(&mut self) {
            // Explicitly drop every MLX array BEFORE clearing MLX's buffer cache so GPU memory
            // is reclaimed on Unload, model switch, Off, or window close.
            self.loaded = None;
            barz_mlx::clear_cache();
        }
    }

    impl MirrorDescriber {
        /// Opens Qwen4 35B-A3B 4-bit + vision encoder from `weights_dir` on the Mac GPU.
        pub fn open_qwen4(weights_dir: &Path) -> Result<Self, String> {
            let tok_candidates = [
                weights_dir.join("tokenizer.json"),
                weights_dir.join("tokenizer-compat/tokenizer.json"),
            ];
            let tok_path = tok_candidates
                .iter()
                .find(|p| p.is_file())
                .unwrap_or(&tok_candidates[0]);
            let tok_bytes = std::fs::read(tok_path).map_err(|e| format!("{}: {e}", tok_path.display()))?;
            let tokenizer = Tokenizer::from_hf_json(&tok_bytes).map_err(|e| format!("{}: {e}", tok_path.display()))?;
            let stop_tokens: Vec<TokenId> = qwen4::STOP
                .iter()
                .map(|piece| {
                    tokenizer
                        .piece_to_id(piece)
                        .ok_or_else(|| format!("tokenizer lacks Qwen4 stop token {piece}"))
                })
                .collect::<Result<_, _>>()?;

            let lm = Qwen4Mlx::load(
                weights_dir,
                Options {
                    device: Device::Gpu,
                    weights: Weights::Quantized {
                        bits: 4,
                        group_size: 64,
                    },
                    max_positions: DESCRIBE_MAX_POSITIONS,
                },
            )
            .map_err(|e| format!("{}: decoder: {e}", weights_dir.display()))?;
            let vision =
                Qwen4MlxVision::load(weights_dir).map_err(|e| format!("{}: vision: {e}", weights_dir.display()))?;

            Ok(Self {
                model: DescribeModelKind::Qwen4Mlx4Bit,
                loaded: Some(LoadedQwen4 {
                    lm,
                    vision,
                    tokenizer,
                    stop_tokens,
                }),
                image_tokens: DESCRIBE_IMAGE_TOKENS,
                prefill_chunk: None,
            })
        }

        pub fn model_kind(&self) -> DescribeModelKind {
            self.model
        }

        pub fn set_image_tokens(&mut self, image_tokens: usize) {
            self.image_tokens = image_tokens.clamp(16, 1024);
        }

        pub fn set_prefill_chunk(&mut self, chunk: Option<usize>) {
            self.prefill_chunk = chunk.filter(|&c| c > 0);
        }

        /// Runs one stateless, click-grounded description on `still_rgb` (`width × height`)
        /// marked at unmirrored source coordinates `(u, v)`, checking `cancelled_up_to >= request_id`
        /// at every stage. Always truncates the KV/linear cache back to 0 before returning so no
        /// image or conversation state lingers, while keeping the model weights loaded even on
        /// cancellation.
        #[allow(clippy::too_many_arguments)]
        pub fn describe_click(
            &mut self,
            request_id: u64,
            still_rgb: &[u8],
            width: usize,
            height: usize,
            u: f32,
            v: f32,
            question: &str,
            use_system_prompt: bool,
            max_answer_tokens: usize,
            cancelled_up_to: &AtomicU64,
        ) -> Result<DescribeOutput, DescribeError> {
            let is_cancelled = || cancelled_up_to.load(Ordering::Acquire) >= request_id;
            if is_cancelled() {
                return Err(DescribeError::Cancelled);
            }
            let question = normalize_describe_question(question)?;
            let max_answer_tokens = max_answer_tokens.clamp(1, DESCRIBE_MAX_ANSWER_TOKENS);
            let marked = draw_click_marker(still_rgb, width, height, u, v)?;

            let loaded = self
                .loaded
                .as_mut()
                .ok_or_else(|| DescribeError::Model("describer is not loaded".into()))?;

            let t_total = Instant::now();

            // 1. Vision preprocessing + encoder pass.
            let t_vision = Instant::now();
            let squares = qwen4::image::preprocess(
                Rgb8 {
                    width,
                    height,
                    pixels: &marked,
                },
                self.image_tokens,
            )
            .map_err(|e| DescribeError::Format(e.to_string()))?;
            let n_image_tokens = squares.tokens();
            if is_cancelled() {
                return Err(DescribeError::Cancelled);
            }
            let embeddings = loaded
                .vision
                .encode([&squares.squares, &squares.squares], &squares.positions)
                .map_err(|e| DescribeError::Model(e.to_string()))?;
            let rows = ImageRows {
                embeddings,
                across: squares.width / SIDE,
            };
            let vision_ms = t_vision.elapsed().as_secs_f64() * 1e3;

            if is_cancelled() {
                return Err(DescribeError::Cancelled);
            }

            // 2. Render fresh single-turn conversation (no history, thinking off).
            let mut messages = Vec::new();
            if use_system_prompt {
                messages.push(Message::text(Role::System, DESCRIBE_SYSTEM_PROMPT));
            }
            let mut user_msg = Message::text(Role::User, &question);
            user_msg.content = Content::Parts(vec![Part::Image, Part::Text(question)]);
            messages.push(user_msg);
            let conv = Conversation {
                messages,
                add_generation_prompt: true,
                enable_thinking: false,
                ..Conversation::default()
            };
            let inputs = qwen4::prompt_with_images(&conv, &loaded.tokenizer, &[rows], &[])
                .map_err(|e| DescribeError::Format(e.to_string()))?;

            let max_prompt = DESCRIBE_MAX_POSITIONS.saturating_sub(max_answer_tokens + 8);
            if inputs.len() > max_prompt {
                return Err(DescribeError::QuestionTooLong(format!(
                    "prompt takes {} tokens (limit {max_prompt}); please ask a shorter question",
                    inputs.len()
                )));
            }
            if inputs.is_empty() {
                return Err(DescribeError::Format("empty prompt".into()));
            }

            // 3. Stateless prefill + greedy decode, always resetting cache to 0 on exit.
            let run_result = (|| -> Result<(Vec<TokenId>, bool, f64, f64), DescribeError> {
                loaded.lm.truncate(0).map_err(|e| DescribeError::Model(e.to_string()))?;

                let t_prefill = Instant::now();
                let last_idx = inputs.len() - 1;
                if last_idx > 0 {
                    let prefix = &inputs[..last_idx];
                    if let Some(chunk) = self.prefill_chunk {
                        for part in prefix.chunks(chunk) {
                            if is_cancelled() {
                                return Err(DescribeError::Cancelled);
                            }
                            loaded
                                .lm
                                .prefill_inputs(part)
                                .map_err(|e| DescribeError::Model(e.to_string()))?;
                        }
                    } else {
                        loaded
                            .lm
                            .prefill_inputs(prefix)
                            .map_err(|e| DescribeError::Model(e.to_string()))?;
                    }
                }
                if is_cancelled() {
                    return Err(DescribeError::Cancelled);
                }
                let logits = loaded
                    .lm
                    .decode_input(&inputs[last_idx])
                    .map_err(|e| DescribeError::Model(e.to_string()))?
                    .to_vec();
                let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

                if is_cancelled() {
                    return Err(DescribeError::Cancelled);
                }

                let t_decode = Instant::now();
                let mut sampler = SamplerState::new(Sampler::Greedy);
                let settings = sampler.sampler().clone();
                let mut token = Choice {
                    sampler: &settings,
                    draw: sampler.draw(),
                    allowed: Allowed::Any,
                }
                .of(&logits);
                let mut out_tokens = Vec::with_capacity(max_answer_tokens);
                let mut truncated = false;

                loop {
                    out_tokens.push(token);
                    if loaded.stop_tokens.contains(&token) {
                        break;
                    }
                    if is_cancelled() {
                        return Err(DescribeError::Cancelled);
                    }
                    if out_tokens.len() == max_answer_tokens {
                        truncated = true;
                        break;
                    }
                    let choice = Choice {
                        sampler: &settings,
                        draw: sampler.draw(),
                        allowed: Allowed::Any,
                    };
                    token = loaded
                        .lm
                        .decode_choosing(token, &choice)
                        .map_err(|e| DescribeError::Model(e.to_string()))?;
                }
                let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
                Ok((out_tokens, truncated, prefill_ms, decode_ms))
            })();

            // Always truncate cache immediately after the turn so KV/linear state is freed
            // even on error or cancellation, while keeping weights loaded.
            let _ = loaded.lm.truncate(0);

            let (out_tokens, truncated, prefill_ms, decode_ms) = run_result?;
            let raw = loaded
                .tokenizer
                .decode(&out_tokens)
                .map_err(|e| DescribeError::Format(e.to_string()))?;
            let parsed = qwen4::parse_response(&raw, &[], false).map_err(|e| DescribeError::Format(e.to_string()))?;
            Ok(DescribeOutput {
                model: self.model,
                answer: parsed.content,
                truncated,
                vision_ms,
                prefill_ms,
                decode_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                image_tokens: n_image_tokens,
                answer_tokens: out_tokens.len(),
            })
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_describer::MirrorDescriber;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{DisplayTransform, FitMode};

    fn marker_centroid(marked: &[u8], w: usize, h: usize) -> (f32, f32, usize) {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut n = 0usize;
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                if marked[i] == 40 && marked[i + 1] == 255 && marked[i + 2] == 80 {
                    sx += x as f64;
                    sy += y as f64;
                    n += 1;
                }
            }
        }
        ((sx / n.max(1) as f64) as f32, (sy / n.max(1) as f64) as f32, n)
    }

    #[test]
    fn marker_draws_at_mirrored_asymmetric_source_uv_and_portrait() {
        // Mirrored 16:9 landscape view: clicking visual RIGHT (x = 0.80 * view_w) must map to
        // unmirrored source LEFT (u = 0.20), so the green crosshair lands on the left side of
        // the unmirrored source image.
        let (w, h) = (688usize, 384usize);
        let t = DisplayTransform {
            view_width: 1280.0,
            view_height: 720.0,
            img_width: 1280.0,
            img_height: 720.0,
            mirrored: true,
            fit_mode: FitMode::Fit,
        };
        let (u, v) = t.view_to_uv(1280.0 * 0.80, 720.0 * 0.30).expect("in bounds");
        assert!((u - 0.20).abs() < 1e-4, "expected mirrored u=0.20, got {u}");
        assert!((v - 0.30).abs() < 1e-4, "expected v=0.30, got {v}");

        let base = vec![20u8; w * h * 3];
        let marked = draw_click_marker(&base, w, h, u, v).unwrap();
        let (cx, cy, count) = marker_centroid(&marked, w, h);
        assert!(count > 100, "expected visible marker pixels, got {count}");
        assert!(
            (cx - 0.20 * w as f32).abs() <= 1.5 && (cy - 0.30 * h as f32).abs() <= 1.5,
            "marker centroid ({cx}, {cy}) missed mirrored source point ({}, {})",
            0.20 * w as f32,
            0.30 * h as f32
        );

        // Portrait image (384x688) near bottom-right corner clamps cleanly without panic.
        let (pw, ph) = (384usize, 688usize);
        let pbase = vec![10u8; pw * ph * 3];
        let pmarked = draw_click_marker(&pbase, pw, ph, 0.99, 0.99).unwrap();
        let (pcx, pcy, pcount) = marker_centroid(&pmarked, pw, ph);
        assert!(pcount > 20, "expected partial corner marker, got {pcount}");
        assert!(pcx > 0.90 * pw as f32 && pcy > 0.90 * ph as f32);
    }

    #[test]
    fn question_normalization_handles_default_and_length_cap() {
        assert_eq!(
            normalize_describe_question("   \n\t ").unwrap(),
            DEFAULT_DESCRIBE_QUESTION
        );
        assert_eq!(
            normalize_describe_question("  What brand is this mug?  ").unwrap(),
            "What brand is this mug?"
        );
        let ok_max = "a".repeat(DESCRIBE_MAX_QUESTION_CHARS);
        assert_eq!(
            normalize_describe_question(&ok_max).unwrap().len(),
            DESCRIBE_MAX_QUESTION_CHARS
        );
        let too_long = "a".repeat(DESCRIBE_MAX_QUESTION_CHARS + 1);
        assert!(matches!(
            normalize_describe_question(&too_long),
            Err(DescribeError::QuestionTooLong(_))
        ));
    }

    #[test]
    fn describe_model_kind_round_trips() {
        assert_eq!(DescribeModelKind::default(), DescribeModelKind::Off);
        assert_eq!(DescribeModelKind::from_u32(0), Some(DescribeModelKind::Off));
        assert_eq!(DescribeModelKind::from_u32(1), Some(DescribeModelKind::Qwen4Mlx4Bit));
        assert_eq!(DescribeModelKind::from_u32(99), None);
        assert_eq!(DescribeModelKind::Qwen4Mlx4Bit.estimated_memory_gb(), 22);
    }

    /// Manual GPU evaluation on the frozen 24-click set comparing full source resolution
    /// (`854×480`..`1152×480`) vs DINOv3 input resolution (`target_pixel_size`, ~`688×384`)
    /// at 280 and 256 image tokens, using the exact frozen rubric in `click_qa_cases.json`.
    ///
    /// Requires explicit `BARZ_QWEN4_HF` and `BARZ_CLICK_QA_DIR` environment variables so it
    /// never widens flake `testVariables`. Run under the Mac GPU lock:
    /// ```sh
    /// BARZ_QWEN4_HF=/nix/store/...-qwen4-35b-a3b \
    /// BARZ_CLICK_QA_DIR=/path/to/mirror-chat-probe \
    /// /usr/bin/lockf -k ~/.local/state/barz/mac-gpu.lock \
    ///   cargo nextest run -p barz-mirror --lib check_24_click_resolution_on_the_gpu -- --ignored --nocapture
    /// ```
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore]
    fn check_24_click_resolution_on_the_gpu() {
        use crate::memory;
        use crate::state::{PATCH_SIZE, TARGET_PATCHES, target_pixel_size};
        use barz_gen::image::{Rgb8, resize};
        use serde_json::Value;
        use std::collections::HashMap;
        use std::fs::File;
        use std::path::PathBuf;
        use std::sync::atomic::AtomicU64;

        let qwen_dir = PathBuf::from(std::env::var("BARZ_QWEN4_HF").expect("set BARZ_QWEN4_HF"));
        let probe_dir = PathBuf::from(std::env::var("BARZ_CLICK_QA_DIR").expect("set BARZ_CLICK_QA_DIR"));
        let cases_path = probe_dir.join("click_qa_cases.json");
        let frames_dir = probe_dir.join("click_qa_frames");

        let spec: Value =
            serde_json::from_str(&std::fs::read_to_string(&cases_path).expect("read click_qa_cases.json"))
                .expect("parse click_qa_cases.json");
        let prompt = spec["prompt"].as_str().expect("prompt");
        let clicks = spec["clicks"].as_array().expect("clicks");
        let pairs = spec["paired_stills"].as_array().expect("paired_stills");

        let load_png = |path: &std::path::Path| -> (Vec<u8>, usize, usize) {
            let mut dec = png::Decoder::new(std::io::BufReader::new(File::open(path).expect("open png")));
            dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            let mut reader = dec.read_info().expect("png info");
            let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
            let info = reader.next_frame(&mut buf).expect("next frame");
            let w = info.width as usize;
            let h = info.height as usize;
            let rgb = match info.color_type {
                png::ColorType::Rgb => buf[..w * h * 3].to_vec(),
                png::ColorType::Rgba => buf[..w * h * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2]])
                    .collect(),
                other => panic!("unsupported png color type {other:?}"),
            };
            (rgb, w, h)
        };

        let contains_term = |haystack: &str, needle: &str| -> bool {
            let h = haystack.to_lowercase();
            let n = needle.to_lowercase();
            let h_bytes = h.as_bytes();
            let n_bytes = n.as_bytes();
            if n_bytes.is_empty() || n_bytes.len() > h_bytes.len() {
                return false;
            }
            for i in 0..=(h_bytes.len() - n_bytes.len()) {
                if &h_bytes[i..i + n_bytes.len()] == n_bytes {
                    let left_ok = i == 0 || !h_bytes[i - 1].is_ascii_alphanumeric();
                    let right_ok =
                        i + n_bytes.len() == h_bytes.len() || !h_bytes[i + n_bytes.len()].is_ascii_alphanumeric();
                    if left_ok && right_ok {
                        return true;
                    }
                }
            }
            false
        };

        let eval_ans = |ans: &str, cs: &Value| -> bool {
            let acc = cs["accepted_names"]
                .as_array()
                .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(|t| contains_term(ans, t)));
            let wrg = cs["wrong_names"]
                .as_array()
                .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(|t| contains_term(ans, t)));
            acc && !wrg
        };

        let mem_before = memory::current_bytes() as f64 / 1048576.0;
        let t_load = std::time::Instant::now();
        let mut describer = MirrorDescriber::open_qwen4(&qwen_dir).expect("open qwen4");
        let load_s = t_load.elapsed().as_secs_f64();
        let mem_after_load = memory::current_bytes() as f64 / 1048576.0;
        println!("Loaded Qwen4 4-bit in {load_s:.2}s | phys_footprint: {mem_before:.1} -> {mem_after_load:.1} MiB");

        let cancel = AtomicU64::new(0);
        let arms: [(&str, bool, usize); 3] = [
            ("full_src_280tok", false, 280),
            ("dinov3_input_280tok", true, 280),
            ("dinov3_input_256tok", true, 256),
        ];

        for (arm_name, resize_to_dino, img_toks) in arms {
            describer.set_image_tokens(img_toks);
            let mut strict_pass = 0usize;
            let mut pass_by_id: HashMap<String, bool> = HashMap::new();
            let mut vision_ms_sum = 0.0;
            let mut prefill_ms_sum = 0.0;
            let mut decode_ms_sum = 0.0;
            let mut misses = Vec::new();

            for (idx, c) in clicks.iter().enumerate() {
                let id = c["id"].as_str().unwrap();
                let img_rel = c["image"].as_str().unwrap();
                let uv = c["click_uv"].as_array().unwrap();
                let u = uv[0].as_f64().unwrap() as f32;
                let v = uv[1].as_f64().unwrap() as f32;
                let (src_rgb, src_w, src_h) = load_png(&frames_dir.join(img_rel));
                let (rgb, w, h) = if resize_to_dino {
                    let (th, tw) = target_pixel_size(src_h, src_w, PATCH_SIZE, TARGET_PATCHES);
                    let shrunk = resize(
                        Rgb8 {
                            width: src_w,
                            height: src_h,
                            pixels: &src_rgb,
                        },
                        th,
                        tw,
                    );
                    (shrunk, tw, th)
                } else {
                    (src_rgb, src_w, src_h)
                };

                let out = describer
                    .describe_click((idx + 1) as u64, &rgb, w, h, u, v, prompt, false, 32, &cancel)
                    .expect("describe_click");
                let ok = eval_ans(&out.answer, c);
                if ok {
                    strict_pass += 1;
                } else {
                    misses.push(format!("{id}={:?}", out.answer));
                }
                pass_by_id.insert(id.to_string(), ok);
                vision_ms_sum += out.vision_ms;
                prefill_ms_sum += out.prefill_ms;
                decode_ms_sum += out.decode_ms;
            }

            let pairs_both = pairs
                .iter()
                .filter(|p| {
                    let a = p["click_a"].as_str().unwrap();
                    let b = p["click_b"].as_str().unwrap();
                    *pass_by_id.get(a).unwrap_or(&false) && *pass_by_id.get(b).unwrap_or(&false)
                })
                .count();
            let n = clicks.len() as f64;
            println!(
                "[{arm_name}] strict={strict_pass}/{} pairs={pairs_both}/{} | mean vision={:.1}ms prefill={:.1}ms decode={:.1}ms | misses={misses:?}",
                clicks.len(),
                pairs.len(),
                vision_ms_sum / n,
                prefill_ms_sum / n,
                decode_ms_sum / n,
            );
        }

        let mem_peak = memory::current_bytes() as f64 / 1048576.0;
        let mlx_active_before = barz_mlx::active_memory() as f64 / 1048576.0;
        let mlx_cache_before = barz_mlx::kept_memory() as f64 / 1048576.0;
        drop(describer);
        let mem_after_unload = memory::current_bytes() as f64 / 1048576.0;
        let mlx_active_after = barz_mlx::active_memory() as f64 / 1048576.0;
        let mlx_cache_after = barz_mlx::kept_memory() as f64 / 1048576.0;
        println!(
            "Unload phys_footprint: {mem_peak:.1} -> {mem_after_unload:.1} MiB | MLX active: {mlx_active_before:.1} -> {mlx_active_after:.1} MiB | MLX cache: {mlx_cache_before:.1} -> {mlx_cache_after:.1} MiB"
        );
    }
}
