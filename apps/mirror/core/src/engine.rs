//! MLX-backed DINOv3 mirror engine (macOS only).
//!
//! Strictly owned by one dedicated OS thread. Retains a fixed 4-frame ring (~6 MiB GPU total)
//! of L2-normalized spatial patch arrays (`[hp * wp, hidden]`, prefix tokens already stripped)
//! so a click on the frame currently displayed on screen selects from that exact frame's
//! features even when the worker is 1–3 frames ahead, applying the query immediately to the
//! newest overlay, while clicks older than the ring are explicitly refused as stale.

use crate::describe::PinnedClickStill;
use crate::program::{
    ChatAction, CoalesceField, EditOrigin, MAX_UNDO_HISTORY, ProgramError, ProgramUndoEntry, TargetKind, VisualProgram,
    VisualProgramPatch,
};
use crate::state::{
    EmaBuffer, FEATURE_CHANGE_TARGET_GAP_NS, MAX_FEATURE_CHANGE_GAP_NS, Overlay, SelectOutcome, TARGET_PATCHES,
    feature_change_map_to_u8, has_usable_basis_variance, patch_center_uv, project_to_rgb_with_ema,
    similarity_map_to_u8, target_pixel_size, uv_to_patch,
};
use barz_mlx::{Array, Device, Stream, dtype};
use barz_track::dinov3::mlx::{Dinov3Mlx, Dtype, GpuBasis};
use barz_track::dinov3::{Error, Features, Result, Rgb8, pack_patches, preprocess};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Process-wide monotonic chat request ID counter shared across all `MirrorEngine` lifetimes.
/// Keeping the counter outside `MirrorEngine` ensures closing and reopening the window (or
/// switching DINOv3 folders) never resets IDs below an existing `BarzMirrorChatCancel`
/// high-water mark, and prevents a late commit from a closed engine from matching a new
/// engine's request ID.
static NEXT_CHAT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

/// Process-wide monotonic click ID counter pinned alongside every accepted click still so
/// describe requests, E2B routing, Clear Click, New Chat, and Undo can verify exact click
/// identity without ever reusing an ID across clicks or reopened windows.
static NEXT_CLICK_ID: AtomicU64 = AtomicU64::new(1);

/// Bounded GPU feature ring capacity (4 frames × ~1,032 × 384 × 4 B ≈ 6.3 MiB total).
pub const FEATURE_RING_CAPACITY: usize = 4;

/// Time window within which repeated edits to the same single scalar control (such as dragging
/// Blend or adjusting Decay from the keyboard) coalesce into one Undo entry.
pub const UNDO_COALESCE_WINDOW: Duration = Duration::from_secs(1);

fn runtime(e: barz_mlx::Error) -> Error {
    Error::Runtime(e.to_string())
}

/// GPU-resident spatial patch grid for the single most recently processed overlay.
#[derive(Debug)]
struct CachedGrid {
    frame_id: u64,
    capture_ns: u64,
    src_width: usize,
    src_height: usize,
    height_patches: usize,
    width_patches: usize,
    mirrored: bool,
    /// `[height_patches * width_patches, hidden_size]` in float32, L2-normalized per patch
    /// (CLS + register prefix tokens already stripped).
    patches_unit: Array,
    /// Last rendered semantic RGB bytes so `select` / `clear_selection` can immediately return
    /// an updated overlay for the displayed frame without re-running DINOv3.
    rgb: Vec<u8>,
    /// Bounded unmirrored RGB8 input still at DINOv3 input size (`target_w × target_h`, ~792 KB
    /// for 16:9), evicted automatically with this 4-frame ring entry (~3.1 MiB total) and
    /// cloned into `pinned_click_still` ONLY when `select` matches this exact `frame_id`.
    input_width: usize,
    input_height: usize,
    input_rgb: Vec<u8>,
    basis_ready: bool,
    model_ms: f64,
}

/// Snapshot returned by [`MirrorEngine::begin_chat_request`] on the engine worker when a chat
/// turn starts, pinning both the monotonic `request_id` and the submit-time `control_revision`
/// along with the applied program state shown to the chat model (image-free).
#[derive(Debug, Clone)]
pub struct ChatRequestSnapshot {
    pub request_id: u64,
    pub submit_revision: u64,
    pub active_click_id: u64,
    pub program: VisualProgram,
    pub has_active_click: bool,
    pub can_undo: bool,
    pub reduce_motion: bool,
}

/// Single-threaded DINOv3 MLX mirror engine.
#[derive(Debug)]
pub struct MirrorEngine {
    encoder: Dinov3Mlx,
    stream: Stream,
    basis: Option<GpuBasis>,
    /// L2-normalized `[hidden_size, 1]` float32 query vector on GPU, set by `select`.
    query: Option<Array>,
    selected_patch: Option<(usize, usize)>,
    selected_uv: Option<(f32, f32)>,
    active_click_id: u64,
    pinned_click_still: Option<PinnedClickStill>,
    color_ema: EmaBuffer,
    sim_ema: EmaBuffer,
    program: VisualProgram,
    reduce_motion: bool,
    effect_generation: u64,
    control_revision: u64,
    active_chat_request_id: u64,
    undo_stack: Vec<ProgramUndoEntry<Array>>,
    last_coalesce: Option<(CoalesceField, Instant)>,
    ring: VecDeque<CachedGrid>,
    last_overlay: Option<Overlay>,
    target_patches: usize,
    #[cfg(test)]
    fail_next_overlay_rebuild: std::cell::Cell<bool>,
}

impl MirrorEngine {
    /// Opens DINOv3 ViT-S/16 on the Mac GPU from a local weights directory.
    pub fn open(weights_dir: &Path, use_fp16: bool) -> Result<Self> {
        let dt = if use_fp16 { Dtype::Float16 } else { Dtype::Float32 };
        let encoder = Dinov3Mlx::load(weights_dir, Device::Gpu, dt)?;
        Ok(Self::from_encoder(encoder, TARGET_PATCHES))
    }

    /// Wraps an already-loaded [`Dinov3Mlx`] encoder (used by [`open`](Self::open) and tests).
    pub fn from_encoder(encoder: Dinov3Mlx, target_patches: usize) -> Self {
        MirrorEngine {
            encoder,
            stream: Stream::new(Device::Gpu),
            basis: None,
            query: None,
            selected_patch: None,
            selected_uv: None,
            active_click_id: 0,
            pinned_click_still: None,
            color_ema: EmaBuffer::new(),
            sim_ema: EmaBuffer::new(),
            program: VisualProgram::default(),
            reduce_motion: false,
            effect_generation: 1,
            control_revision: 1,
            active_chat_request_id: 0,
            undo_stack: Vec::with_capacity(MAX_UNDO_HISTORY),
            last_coalesce: None,
            ring: VecDeque::with_capacity(FEATURE_RING_CAPACITY),
            last_overlay: None,
            target_patches,
            #[cfg(test)]
            fail_next_overlay_rebuild: std::cell::Cell::new(false),
        }
    }

    pub fn patch_size(&self) -> usize {
        self.encoder.config().patch_size
    }

    pub fn target_size(&self, src_height: usize, src_width: usize) -> (usize, usize) {
        target_pixel_size(src_height, src_width, self.patch_size(), self.target_patches)
    }

    pub fn last_overlay(&self) -> Option<&Overlay> {
        self.last_overlay.as_ref()
    }

    pub fn program(&self) -> &VisualProgram {
        &self.program
    }

    pub fn control_revision(&self) -> u64 {
        self.control_revision
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn reduce_motion(&self) -> bool {
        self.reduce_motion
    }

    pub fn has_query(&self) -> bool {
        self.query.is_some()
    }

    pub fn active_click_id(&self) -> u64 {
        self.active_click_id
    }

    /// Returns the unmirrored source still pinned at the exact clicked frame (`expected_frame_id`),
    /// if the active click still has one. Cleared on Clear Click, Reset, target-clearing patch,
    /// or Undo that changes the click; never fabricated from a newer frame.
    pub fn pinned_click_still(&self) -> Option<&PinnedClickStill> {
        self.pinned_click_still.as_ref()
    }

    pub fn active_chat_request_id(&self) -> u64 {
        self.active_chat_request_id
    }

    /// Starts a new chat request on the engine worker, superseding any earlier in-flight
    /// request even when `control_revision` has not changed, and returns the exact applied
    /// state snapshot to pass to the image-free chat model.
    pub fn begin_chat_request(&mut self) -> ChatRequestSnapshot {
        let id = NEXT_CHAT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        self.active_chat_request_id = id;
        ChatRequestSnapshot {
            request_id: id,
            submit_revision: self.control_revision,
            active_click_id: self.active_click_id,
            program: self.program.clone(),
            has_active_click: self.query.is_some(),
            can_undo: self.can_undo(),
            reduce_motion: self.reduce_motion,
        }
    }

    /// Marks `request_id` cancelled on the engine worker so any late finish from `chatWorker`
    /// is guaranteed to be rejected as [`ProgramError::SupersededRequest`]. Passing `0` cancels
    /// whichever request is currently active.
    pub fn cancel_chat_request(&mut self, request_id: u64) {
        if request_id == 0 || self.active_chat_request_id == request_id {
            self.active_chat_request_id = 0;
        }
    }

    /// Validates BOTH `active_chat_request_id == request_id` and
    /// `control_revision == submit_revision` immediately before mutating anything on the engine
    /// worker, then applies `action` atomically as a discrete [`EditOrigin::Chat`] command.
    ///
    /// Returns `Ok((applied_revision, updated_overlay))` so the caller uses `applied_revision`
    /// for display (a successful patch bumps `control_revision` itself and must not look stale).
    pub fn commit_chat_action(
        &mut self,
        request_id: u64,
        submit_revision: u64,
        action: &ChatAction,
    ) -> std::result::Result<(u64, Option<Overlay>), ProgramError> {
        self.commit_chat_action_at(request_id, submit_revision, action, Instant::now())
    }

    fn commit_chat_action_at(
        &mut self,
        request_id: u64,
        submit_revision: u64,
        action: &ChatAction,
        now: Instant,
    ) -> std::result::Result<(u64, Option<Overlay>), ProgramError> {
        if request_id == 0 || self.active_chat_request_id != request_id {
            return Err(ProgramError::SupersededRequest {
                request_id,
                active_request_id: self.active_chat_request_id,
            });
        }
        if self.control_revision != submit_revision {
            self.active_chat_request_id = 0;
            return Err(ProgramError::StaleControlRevision {
                expected: submit_revision,
                current: self.control_revision,
            });
        }
        let outcome = match action {
            ChatAction::None | ChatAction::DescribeClick => Ok((self.control_revision, None)),
            ChatAction::SetProgram(patch) => self.apply_program_patch_at(patch, true, EditOrigin::Chat, now),
            ChatAction::Undo => match self.undo_program() {
                Ok(Some((rev, ov))) => Ok((rev, ov)),
                Ok(None) => Ok((self.control_revision, None)),
                Err(e) => Err(ProgramError::Runtime(e.to_string())),
            },
            ChatAction::Reset => self.reset_program().map_err(|e| ProgramError::Runtime(e.to_string())),
        };
        // Consume this active request ID whether the commit succeeds or fails so it can never
        // be replayed a second time.
        self.active_chat_request_id = 0;
        outcome
    }

    /// Suppresses unselected `1 - cos` GPU feature-change computation while macOS Reduce Motion
    /// is active, without mutating `self.program.trails_enabled`.
    pub fn set_reduce_motion(&mut self, reduce_motion: bool) {
        self.reduce_motion = reduce_motion;
    }

    fn push_undo_snapshot(&mut self) {
        if self.undo_stack.len() == MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(ProgramUndoEntry {
            program: self.program.clone(),
            query: self.query.clone(),
            selected_patch: self.selected_patch,
            selected_uv: self.selected_uv,
            click_id: self.active_click_id,
        });
    }

    /// Clears the locked semantic colour basis, resets colour EMA history, and bumps
    /// `effect_generation` and `control_revision` so the renderer clears trail/particle history
    /// atomically when the next frame with the new palette is published.
    pub fn reset_basis(&mut self) {
        self.basis = None;
        self.color_ema.clear();
        self.last_coalesce = None;
        self.effect_generation = self.effect_generation.wrapping_add(1).max(1);
        self.control_revision = self.control_revision.wrapping_add(1).max(1);
    }

    /// Runs one frame through DINOv3, updating the cached GPU patch grid and returning the
    /// rendered overlay.
    ///
    /// `width` × `height` is the pixel size of `rgb` (which may already be pre-shrunk by the
    /// caller to [`target_size`](Self::target_size) to skip CPU resize); `src_width` ×
    /// `src_height` is the original camera/source frame size used to compute the aspect-
    /// preserving target patch grid.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        frame_id: u64,
        capture_ns: u64,
        rgb: &[u8],
        width: usize,
        height: usize,
        src_width: usize,
        src_height: usize,
        mirrored: bool,
    ) -> Result<&Overlay> {
        let t0 = Instant::now();
        let p = self.patch_size();
        let (target_h, target_w) = self.target_size(src_height, src_width);
        let (hp, wp) = (target_h / p, target_w / p);
        let n_patches = hp * wp;
        let h_dim = self.encoder.config().hidden_size;
        let prefix = self.encoder.config().prefix_tokens();

        let input = Rgb8 {
            width,
            height,
            pixels: rgb,
        };
        let nchw = preprocess(input, target_h, target_w, self.encoder.preprocess_config())?;
        let packed = pack_patches(&nchw, target_h, target_w, p)?;
        let hidden = self.encoder.forward_packed_array(&packed, hp, wp)?;

        // Explicitly strip CLS + register prefix tokens before indexing or normalizing patches.
        let s = &self.stream;
        let patches_raw = s
            .slice(
                &hidden,
                &[0, prefix as i32, 0],
                &[1, (prefix + n_patches) as i32, h_dim as i32],
            )
            .map_err(runtime)?;
        let patches = s
            .reshape(&patches_raw, &[n_patches as i32, h_dim as i32])
            .map_err(runtime)?;
        let patches_f32 = s.astype(&patches, dtype::MLX_FLOAT32).map_err(runtime)?;
        let sq = s.square(&patches_f32).map_err(runtime)?;
        let sum_sq = s.sum_axis(&sq, 1, true).map_err(runtime)?;
        let clamped = s.maximum(&sum_sq, &Array::scalar(1e-12)).map_err(runtime)?;
        let inv_norm = s.rsqrt(&clamped).map_err(runtime)?;
        let patches_unit = s.multiply(&patches_f32, &inv_norm).map_err(runtime)?;

        // Fit and lock the 3-channel colour basis on the first non-degenerate frame.
        if self.basis.is_none() {
            let host_patches = self.encoder.read_f32(&patches_f32)?;
            if has_usable_basis_variance(&host_patches, h_dim) {
                let feat = Features {
                    height_patches: hp,
                    width_patches: wp,
                    width: h_dim,
                    cls: vec![0.0; h_dim],
                    registers: vec![0.0; prefix.saturating_sub(1) * h_dim],
                    patches: host_patches,
                };
                let basis = self.encoder.upload_basis(feat.fit_projection())?;
                self.basis = Some(basis);
                self.color_ema.clear();
            }
        }

        // Feature-change (`1 - cos`) is computed ONLY when trails are enabled, no click query
        // is active, and a contiguous suffix of prior ring frames shares `(hp, wp)` within
        // `MAX_FEATURE_CHANGE_GAP_NS`. Picks the ring entry closest to ~100 ms back (about 3
        // frames at 30 Hz) so ordinary slow movement clears the 0.10 sensor-noise floor without
        // lowering the floor, while stopping at any grid/transpose change or >500 ms pause.
        let prev_for_change = if self.program.trails_enabled && !self.reduce_motion && self.query.is_none() {
            self.ring
                .iter()
                .rev()
                .take_while(|prev| {
                    let same_grid = prev.height_patches == hp && prev.width_patches == wp;
                    let short_gap =
                        capture_ns >= prev.capture_ns && (capture_ns - prev.capture_ns) <= MAX_FEATURE_CHANGE_GAP_NS;
                    same_grid && short_gap
                })
                .min_by_key(|prev| (capture_ns - prev.capture_ns).abs_diff(FEATURE_CHANGE_TARGET_GAP_NS))
                .map(|prev| &prev.patches_unit)
        } else {
            None
        };

        // Single GPU eval + compact readback: `[N, 3]` projected colours + optional 4th channel
        // (`[N, 1]` cosine similarity when selected, or `[N, 1]` feature change `1 - cos` when
        // trails are enabled and unselected). Never downloads `[N, 384]` in steady state.
        let shape = (hp, wp);
        let (out_rgb, out_sim, peak_patch, peak_sim, out_change, has_change, basis_ready) =
            match (&self.basis, &self.query, prev_for_change) {
                (Some(basis), Some(query), _) => {
                    let proj = self.encoder.project_patches_array(&hidden, hp, wp, basis)?;
                    let proj_f32 = s.astype(&proj, dtype::MLX_FLOAT32).map_err(runtime)?;
                    let sim = s.matmul(&patches_unit, query).map_err(runtime)?;
                    let combined = s.concatenate(&[&proj_f32, &sim], 1).map_err(runtime)?;
                    barz_mlx::eval(&[&combined, &patches_unit]).map_err(runtime)?;
                    let flat = self.encoder.read_f32(&combined)?;
                    let mut proj_vals = Vec::with_capacity(n_patches * 3);
                    let mut sim_vals = Vec::with_capacity(n_patches);
                    for row in flat.as_chunks::<4>().0 {
                        proj_vals.extend_from_slice(&row[..3]);
                        sim_vals.push(row[3]);
                    }
                    let rgb_bytes = project_to_rgb_with_ema(basis.cpu(), &proj_vals, shape, &mut self.color_ema);
                    let smoothed_sim = self.sim_ema.apply(&sim_vals, shape);
                    let (sim_bytes, peak, psim) = similarity_map_to_u8(&smoothed_sim, hp, wp);
                    (rgb_bytes, sim_bytes, peak, psim, Vec::new(), false, true)
                }
                (Some(basis), None, Some(prev_unit)) => {
                    let proj = self.encoder.project_patches_array(&hidden, hp, wp, basis)?;
                    let proj_f32 = s.astype(&proj, dtype::MLX_FLOAT32).map_err(runtime)?;
                    let prod = s.multiply(&patches_unit, prev_unit).map_err(runtime)?;
                    let dot = s.sum_axis(&prod, 1, true).map_err(runtime)?;
                    let change = s.subtract(&Array::scalar(1.0), &dot).map_err(runtime)?;
                    let combined = s.concatenate(&[&proj_f32, &change], 1).map_err(runtime)?;
                    barz_mlx::eval(&[&combined, &patches_unit]).map_err(runtime)?;
                    let flat = self.encoder.read_f32(&combined)?;
                    let mut proj_vals = Vec::with_capacity(n_patches * 3);
                    let mut change_vals = Vec::with_capacity(n_patches);
                    for row in flat.as_chunks::<4>().0 {
                        proj_vals.extend_from_slice(&row[..3]);
                        change_vals.push(row[3]);
                    }
                    let rgb_bytes = project_to_rgb_with_ema(basis.cpu(), &proj_vals, shape, &mut self.color_ema);
                    let change_bytes = feature_change_map_to_u8(&change_vals);
                    (rgb_bytes, Vec::new(), None, 0.0, change_bytes, true, true)
                }
                (Some(basis), None, None) => {
                    let proj = self.encoder.project_patches_array(&hidden, hp, wp, basis)?;
                    barz_mlx::eval(&[&proj, &patches_unit]).map_err(runtime)?;
                    let proj_vals = self.encoder.read_f32(&proj)?;
                    let rgb_bytes = project_to_rgb_with_ema(basis.cpu(), &proj_vals, shape, &mut self.color_ema);
                    (rgb_bytes, Vec::new(), None, 0.0, Vec::new(), false, true)
                }
                (None, Some(query), _) => {
                    let sim = s.matmul(&patches_unit, query).map_err(runtime)?;
                    barz_mlx::eval(&[&sim, &patches_unit]).map_err(runtime)?;
                    let sim_vals = self.encoder.read_f32(&sim)?;
                    let smoothed_sim = self.sim_ema.apply(&sim_vals, shape);
                    let (sim_bytes, peak, psim) = similarity_map_to_u8(&smoothed_sim, hp, wp);
                    (
                        vec![128u8; n_patches * 3],
                        sim_bytes,
                        peak,
                        psim,
                        Vec::new(),
                        false,
                        false,
                    )
                }
                (None, None, Some(prev_unit)) => {
                    let prod = s.multiply(&patches_unit, prev_unit).map_err(runtime)?;
                    let dot = s.sum_axis(&prod, 1, true).map_err(runtime)?;
                    let change = s.subtract(&Array::scalar(1.0), &dot).map_err(runtime)?;
                    barz_mlx::eval(&[&change, &patches_unit]).map_err(runtime)?;
                    let change_vals = self.encoder.read_f32(&change)?;
                    let change_bytes = feature_change_map_to_u8(&change_vals);
                    (
                        vec![128u8; n_patches * 3],
                        Vec::new(),
                        None,
                        0.0,
                        change_bytes,
                        true,
                        false,
                    )
                }
                (None, None, None) => {
                    patches_unit.eval().map_err(runtime)?;
                    (
                        vec![128u8; n_patches * 3],
                        Vec::new(),
                        None,
                        0.0,
                        Vec::new(),
                        false,
                        false,
                    )
                }
            };

        let model_ms = t0.elapsed().as_secs_f64() * 1e3;
        // Retain a bounded unmirrored RGB8 copy at DINOv3 input size (`target_w × target_h`,
        // ~792 KB for 16:9). On the fast path where the caller already pre-shrunk via vImage,
        // this is a plain byte copy with zero extra resize cost.
        let (ring_w, ring_h, ring_rgb) = if width == target_w && height == target_h {
            (width, height, rgb.to_vec())
        } else {
            let shrunk = barz_gen::image::resize(
                barz_gen::image::Rgb8 {
                    width,
                    height,
                    pixels: rgb,
                },
                target_h,
                target_w,
            );
            (target_w, target_h, shrunk)
        };
        if self.ring.len() == FEATURE_RING_CAPACITY {
            self.ring.pop_front();
        }
        self.ring.push_back(CachedGrid {
            frame_id,
            capture_ns,
            src_width,
            src_height,
            height_patches: hp,
            width_patches: wp,
            mirrored,
            patches_unit,
            rgb: out_rgb.clone(),
            input_width: ring_w,
            input_height: ring_h,
            input_rgb: ring_rgb,
            basis_ready,
            model_ms,
        });

        let overlay = Overlay {
            frame_id,
            capture_ns,
            effect_generation: self.effect_generation,
            src_width,
            src_height,
            height_patches: hp,
            width_patches: wp,
            mirrored,
            basis_ready,
            has_query: self.query.is_some(),
            has_feature_change: has_change,
            selected_patch: self.selected_patch,
            selected_uv: self.selected_uv,
            peak_patch,
            peak_sim,
            model_ms,
            rgb: out_rgb,
            similarity: out_sim,
            feature_change: out_change,
        };
        self.last_overlay = Some(overlay);
        Ok(self.last_overlay.as_ref().expect("set above"))
    }

    /// Selects the patch at normalized source-image coordinates `(u, v)` in `[0, 1]^2` from
    /// the displayed overlay identified by `expected_frame_id` in the bounded 4-frame feature
    /// ring, then applies the new query immediately to the newest overlay in the ring.
    ///
    /// Explicitly refuses with [`SelectOutcome::StaleFrame`] if `expected_frame_id` has already
    /// been evicted from the ring so a long-delayed click is never applied to the wrong frame.
    pub fn select(&mut self, expected_frame_id: u64, u: f32, v: f32) -> Result<SelectOutcome> {
        let Some(latest) = self.ring.back() else {
            return Ok(SelectOutcome::NoFrame);
        };
        let Some(clicked) = self.ring.iter().rev().find(|g| g.frame_id == expected_frame_id) else {
            return Ok(SelectOutcome::StaleFrame {
                requested: expected_frame_id,
                current: latest.frame_id,
            });
        };
        let Some((py, px)) = uv_to_patch(u, v, clicked.height_patches, clicked.width_patches) else {
            return Ok(SelectOutcome::OutOfBounds);
        };
        let idx = (py * clicked.width_patches + px) as i32;
        let h_dim = self.encoder.config().hidden_size as i32;
        let s = &self.stream;
        let row = s
            .slice(&clicked.patches_unit, &[idx, 0], &[idx + 1, h_dim])
            .map_err(runtime)?;
        let query = s.transpose(&row, &[1, 0]).map_err(runtime)?;
        // Apply the query extracted from the clicked frame onto the newest frame's overlay.
        let sim = s.matmul(&latest.patches_unit, &query).map_err(runtime)?;
        barz_mlx::eval(&[&query, &sim]).map_err(runtime)?;
        let sim_vals = self.encoder.read_f32(&sim)?;

        let selected_uv = patch_center_uv(py, px, clicked.height_patches, clicked.width_patches);
        // Pin the exact clicked frame's unmirrored RGB still (by `expected_frame_id`, NEVER
        // `latest.frame_id`) together with the exact clamped click UV so "What's this?" marks
        // the exact pixels shown when the user clicked.
        let click_id = NEXT_CLICK_ID.fetch_add(1, Ordering::Relaxed);
        let pinned_still = PinnedClickStill {
            click_id,
            frame_id: clicked.frame_id,
            u: u.clamp(0.0, 1.0),
            v: v.clamp(0.0, 1.0),
            width: clicked.input_width,
            height: clicked.input_height,
            rgb: clicked.input_rgb.clone(),
        };
        let latest_frame_id = latest.frame_id;
        let latest_capture_ns = latest.capture_ns;
        let latest_src_width = latest.src_width;
        let latest_src_height = latest.src_height;
        let latest_hp = latest.height_patches;
        let latest_wp = latest.width_patches;
        let latest_mirrored = latest.mirrored;
        let latest_basis_ready = latest.basis_ready;
        let latest_model_ms = latest.model_ms;
        let latest_rgb = latest.rgb.clone();

        self.push_undo_snapshot();
        self.last_coalesce = None;
        self.query = Some(query);
        self.selected_patch = Some((py, px));
        // Compute normalized UV from the *clicked* grid's dimensions so the fading ring stays
        // accurately positioned and in-bounds even if `latest` has a different grid shape.
        self.selected_uv = Some(selected_uv);
        self.active_click_id = click_id;
        self.pinned_click_still = Some(pinned_still);
        // A new query always restarts similarity smoothing and effect history atomically.
        self.sim_ema.clear();
        self.effect_generation = self.effect_generation.wrapping_add(1).max(1);
        self.control_revision = self.control_revision.wrapping_add(1).max(1);
        self.program.target_kind = TargetKind::CurrentClick;
        let smoothed = self.sim_ema.apply(&sim_vals, (latest_hp, latest_wp));
        let (sim_bytes, peak_patch, peak_sim) = similarity_map_to_u8(&smoothed, latest_hp, latest_wp);

        let overlay = Overlay {
            frame_id: latest_frame_id,
            capture_ns: latest_capture_ns,
            effect_generation: self.effect_generation,
            src_width: latest_src_width,
            src_height: latest_src_height,
            height_patches: latest_hp,
            width_patches: latest_wp,
            mirrored: latest_mirrored,
            basis_ready: latest_basis_ready,
            has_query: true,
            has_feature_change: false,
            selected_patch: self.selected_patch,
            selected_uv: self.selected_uv,
            peak_patch,
            peak_sim,
            model_ms: latest_model_ms,
            rgb: latest_rgb,
            similarity: sim_bytes,
            feature_change: Vec::new(),
        };
        self.last_overlay = Some(overlay.clone());
        Ok(SelectOutcome::Applied(overlay))
    }

    /// Clears any active click selection, resets similarity EMA history, and bumps
    /// `effect_generation` and `control_revision` so the renderer clears effect history
    /// atomically on this overlay. Records an undo snapshot so Clear Click can be undone,
    /// while leaving `particles_enabled` intact so a subsequent click resumes particles.
    pub fn clear_selection(&mut self) -> Option<&Overlay> {
        if self.query.is_none() && self.program.target_kind == TargetKind::None {
            return self.last_overlay.as_ref();
        }
        self.push_undo_snapshot();
        self.last_coalesce = None;
        self.query = None;
        self.selected_patch = None;
        self.selected_uv = None;
        self.active_click_id = 0;
        self.pinned_click_still = None;
        self.sim_ema.clear();
        self.effect_generation = self.effect_generation.wrapping_add(1).max(1);
        self.control_revision = self.control_revision.wrapping_add(1).max(1);
        self.program.target_kind = TargetKind::None;
        let latest = self.ring.back()?;
        let overlay = Overlay {
            frame_id: latest.frame_id,
            capture_ns: latest.capture_ns,
            effect_generation: self.effect_generation,
            src_width: latest.src_width,
            src_height: latest.src_height,
            height_patches: latest.height_patches,
            width_patches: latest.width_patches,
            mirrored: latest.mirrored,
            basis_ready: latest.basis_ready,
            has_query: false,
            has_feature_change: false,
            selected_patch: None,
            selected_uv: None,
            peak_patch: None,
            peak_sim: 0.0,
            model_ms: latest.model_ms,
            rgb: latest.rgb.clone(),
            similarity: Vec::new(),
            feature_change: Vec::new(),
        };
        self.last_overlay = Some(overlay);
        self.last_overlay.as_ref()
    }

    /// Compares DINOv3 patch features from a caller-shrunk RGB8 image (`target_w` × `target_h`)
    /// against exact CPU `dinov3::preprocess` resize from `full_rgb` (`src_w` × `src_h`).
    /// Does not touch basis, query, EMA, or cached overlay state.
    pub fn compare_resized(
        &mut self,
        full_rgb: &[u8],
        src_width: usize,
        src_height: usize,
        shrunk_rgb: &[u8],
        target_width: usize,
        target_height: usize,
    ) -> Result<(f64, f64, f64)> {
        let t0 = Instant::now();
        let nchw_cpu = preprocess(
            Rgb8 {
                width: src_width,
                height: src_height,
                pixels: full_rgb,
            },
            target_height,
            target_width,
            self.encoder.preprocess_config(),
        )?;
        let cpu_pre_ms = t0.elapsed().as_secs_f64() * 1e3;

        let nchw_fast = preprocess(
            Rgb8 {
                width: target_width,
                height: target_height,
                pixels: shrunk_rgb,
            },
            target_height,
            target_width,
            self.encoder.preprocess_config(),
        )?;

        let f_cpu = self.encoder.forward_nchw(&nchw_cpu, target_height, target_width)?;
        let f_fast = self.encoder.forward_nchw(&nchw_fast, target_height, target_width)?;
        let cmp = barz_track::dinov3::compare_tokens(&f_cpu.patches, &f_fast.patches, f_cpu.width)?;
        Ok((cmp.mean_cos, cmp.min_cos, cpu_pre_ms))
    }

    /// Atomically validates and applies `patch` onto the engine's [`VisualProgram`], bumping
    /// `control_revision` and returning `(applied_revision, updated_overlay)`.
    ///
    /// When `record_undo` is `true`, the prior `(program, query, selected_patch, selected_uv)`
    /// is pushed onto the bounded undo stack before committing. Consecutive edits to the same
    /// single continuous scalar control within [`UNDO_COALESCE_WINDOW`] (with no other commit
    /// in between) coalesce into one undo entry so dragging or keyboard-nudging a slider undoes
    /// back to the pre-adjustment value in one step. On any validation or overlay rebuild error,
    /// all engine state (including the undo stack) is left completely untouched.
    pub fn apply_program_patch(
        &mut self,
        patch: &VisualProgramPatch,
        record_undo: bool,
    ) -> std::result::Result<(u64, Option<Overlay>), ProgramError> {
        self.apply_program_patch_at(patch, record_undo, EditOrigin::Hand, Instant::now())
    }

    pub fn apply_program_patch_with_origin(
        &mut self,
        patch: &VisualProgramPatch,
        record_undo: bool,
        origin: EditOrigin,
    ) -> std::result::Result<(u64, Option<Overlay>), ProgramError> {
        self.apply_program_patch_at(patch, record_undo, origin, Instant::now())
    }

    fn apply_program_patch_at(
        &mut self,
        patch: &VisualProgramPatch,
        record_undo: bool,
        origin: EditOrigin,
        now: Instant,
    ) -> std::result::Result<(u64, Option<Overlay>), ProgramError> {
        let mut next_program = self.program.clone();
        let _filled = next_program.apply_patch(patch, self.query.is_some(), false)?;
        if next_program == self.program {
            return Ok((self.control_revision, None));
        }

        let (next_query, next_patch, next_uv) = match next_program.target_kind {
            TargetKind::None => (None, None, None),
            TargetKind::CurrentClick | TargetKind::Detected => {
                (self.query.clone(), self.selected_patch, self.selected_uv)
            }
        };
        let query_changed = next_query.is_some() != self.query.is_some();
        let effects_toggled = next_program.trails_enabled != self.program.trails_enabled
            || next_program.particles_enabled != self.program.particles_enabled;
        let smoothing_changed = next_program.smoothing != self.program.smoothing;
        let next_effect_gen = if query_changed || effects_toggled {
            self.effect_generation.wrapping_add(1).max(1)
        } else {
            self.effect_generation
        };

        let needs_overlay_rebuild = query_changed || effects_toggled || smoothing_changed;
        let rebuilt = if needs_overlay_rebuild {
            Some(
                self.build_candidate_overlay(
                    next_query.as_ref(),
                    next_program.smoothing,
                    next_patch,
                    next_uv,
                    next_effect_gen,
                )
                .map_err(|e| ProgramError::Runtime(e.to_string()))?,
            )
        } else {
            None
        };

        // All fallible work succeeded: commit atomically.
        // Only hand slider edits coalesce within UNDO_COALESCE_WINDOW; discrete chat commands
        // always get their own undo entry and clear `last_coalesce` so a subsequent hand slider
        // edit within 1 s cannot absorb the chat edit either.
        let scalar_field = patch.single_scalar_field();
        if record_undo {
            let should_coalesce = origin == EditOrigin::Hand
                && matches!(
                    (scalar_field, self.last_coalesce),
                    (Some(f), Some((prev_f, prev_at)))
                        if f == prev_f
                            && !self.undo_stack.is_empty()
                            && now.saturating_duration_since(prev_at) <= UNDO_COALESCE_WINDOW
                );
            if !should_coalesce {
                self.push_undo_snapshot();
            }
            self.last_coalesce = if origin == EditOrigin::Hand {
                scalar_field.map(|f| (f, now))
            } else {
                None
            };
        } else {
            self.last_coalesce = None;
        }
        self.program = next_program;
        self.query = next_query;
        self.selected_patch = next_patch;
        self.selected_uv = next_uv;
        if self.query.is_none() {
            self.active_click_id = 0;
            self.pinned_click_still = None;
        }
        if smoothing_changed {
            self.color_ema.set_enabled(self.program.smoothing);
        }
        self.effect_generation = next_effect_gen;
        self.control_revision = self.control_revision.wrapping_add(1).max(1);
        let out_overlay = if let Some((candidate_overlay, candidate_sim_ema)) = rebuilt {
            self.sim_ema = candidate_sim_ema;
            if let Some(ov) = candidate_overlay {
                self.last_overlay = Some(ov.clone());
                Some(ov)
            } else {
                None
            }
        } else {
            None
        };
        Ok((self.control_revision, out_overlay))
    }

    /// Undoes the last committed program or selection change atomically, restoring both the
    /// prior [`VisualProgram`] and the exact prior DINOv3 query vector and click UV.
    ///
    /// Returns `Ok(None)` when the undo stack is empty, or `Ok(Some((applied_revision, overlay)))`
    /// on success. On any rebuild error, nothing is mutated and the top undo entry stays on the
    /// stack.
    pub fn undo_program(&mut self) -> Result<Option<(u64, Option<Overlay>)>> {
        let Some(prev) = self.undo_stack.last() else {
            return Ok(None);
        };
        let next_effect_gen = self.effect_generation.wrapping_add(1).max(1);
        let (candidate_overlay, candidate_sim_ema) = self.build_candidate_overlay(
            prev.query.as_ref(),
            prev.program.smoothing,
            prev.selected_patch,
            prev.selected_uv,
            next_effect_gen,
        )?;
        let prev = self.undo_stack.pop().expect("checked above");
        let click_changed = prev.click_id != self.active_click_id || prev.query.is_none();
        self.last_coalesce = None;
        self.program = prev.program;
        self.query = prev.query;
        self.selected_patch = prev.selected_patch;
        self.selected_uv = prev.selected_uv;
        self.active_click_id = prev.click_id;
        // Preserve the pinned still across unrelated Undo steps (e.g. undoing Blend or Trails),
        // but clear it whenever Undo clears or switches the click so "What's this?" never marks
        // an old point on a newer frame and honestly asks for a fresh click instead.
        if click_changed {
            self.pinned_click_still = None;
        }
        self.color_ema.set_enabled(self.program.smoothing);
        self.sim_ema = candidate_sim_ema;
        self.effect_generation = next_effect_gen;
        self.control_revision = self.control_revision.wrapping_add(1).max(1);
        let out_overlay = if let Some(ov) = candidate_overlay {
            self.last_overlay = Some(ov.clone());
            Some(ov)
        } else {
            None
        };
        Ok(Some((self.control_revision, out_overlay)))
    }

    /// Resets the visualization program back to [`VisualProgram::default`] and clears any active
    /// query atomically, pushing the prior state onto `undo_stack` so Reset itself can be undone.
    /// Returns `(applied_revision, updated_overlay)`.
    pub fn reset_program(&mut self) -> Result<(u64, Option<Overlay>)> {
        let next_program = VisualProgram::default();
        if self.program == next_program && self.query.is_none() {
            return Ok((self.control_revision, None));
        }
        let next_effect_gen = self.effect_generation.wrapping_add(1).max(1);
        let (candidate_overlay, candidate_sim_ema) =
            self.build_candidate_overlay(None, next_program.smoothing, None, None, next_effect_gen)?;
        self.push_undo_snapshot();
        self.last_coalesce = None;
        self.program = next_program;
        self.query = None;
        self.selected_patch = None;
        self.selected_uv = None;
        self.active_click_id = 0;
        self.pinned_click_still = None;
        self.color_ema.set_enabled(self.program.smoothing);
        self.sim_ema = candidate_sim_ema;
        self.effect_generation = next_effect_gen;
        self.control_revision = self.control_revision.wrapping_add(1).max(1);
        let out_overlay = if let Some(ov) = candidate_overlay {
            self.last_overlay = Some(ov.clone());
            Some(ov)
        } else {
            None
        };
        Ok((self.control_revision, out_overlay))
    }

    /// Computes a candidate overlay for the newest cached frame using a fresh similarity EMA
    /// without mutating any field on `self`.
    fn build_candidate_overlay(
        &self,
        next_query: Option<&Array>,
        next_smoothing: bool,
        next_selected_patch: Option<(usize, usize)>,
        next_selected_uv: Option<(f32, f32)>,
        next_effect_gen: u64,
    ) -> Result<(Option<Overlay>, EmaBuffer)> {
        #[cfg(test)]
        if self.fail_next_overlay_rebuild.replace(false) {
            return Err(Error::Runtime("injected overlay rebuild failure".into()));
        }
        let mut next_sim_ema = EmaBuffer::new();
        next_sim_ema.set_enabled(next_smoothing);
        let Some(latest) = self.ring.back() else {
            return Ok((None, next_sim_ema));
        };
        let (sim_bytes, peak_patch, peak_sim) = if let Some(query) = next_query {
            let sim = self.stream.matmul(&latest.patches_unit, query).map_err(runtime)?;
            sim.eval().map_err(runtime)?;
            let sim_vals = self.encoder.read_f32(&sim)?;
            let smoothed = next_sim_ema.apply(&sim_vals, (latest.height_patches, latest.width_patches));
            similarity_map_to_u8(&smoothed, latest.height_patches, latest.width_patches)
        } else {
            (Vec::new(), None, 0.0)
        };
        let overlay = Overlay {
            frame_id: latest.frame_id,
            capture_ns: latest.capture_ns,
            effect_generation: next_effect_gen,
            src_width: latest.src_width,
            src_height: latest.src_height,
            height_patches: latest.height_patches,
            width_patches: latest.width_patches,
            mirrored: latest.mirrored,
            basis_ready: latest.basis_ready,
            has_query: next_query.is_some(),
            has_feature_change: false,
            selected_patch: next_selected_patch,
            selected_uv: next_selected_uv,
            peak_patch,
            peak_sim,
            model_ms: latest.model_ms,
            rgb: latest.rgb.clone(),
            similarity: sim_bytes,
            feature_change: Vec::new(),
        };
        Ok((Some(overlay), next_sim_ema))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let u = (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32(scale)).collect()
        }
    }

    /// Writes a minimal valid 1-layer synthetic DINOv3 model (`patch_size=16`, `hidden=16`,
    /// `heads=2`, `registers=4`, `prefix_tokens=5`) to a temporary directory so the real
    /// `Dinov3Mlx::load` and `MirrorEngine` MLX GPU paths run with zero gated weights.
    fn write_synthetic_model_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("barz-mirror-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (h, p, mlp, regs) = (16usize, 16usize, 32usize, 4usize);
        let config = format!(
            r#"{{
                "model_type": "dinov3_vit",
                "image_size": 224,
                "hidden_size": {h},
                "intermediate_size": {mlp},
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "patch_size": {p},
                "num_channels": 3,
                "num_register_tokens": {regs},
                "hidden_act": "gelu",
                "layer_norm_eps": 1e-5,
                "rope_theta": 100.0,
                "use_gated_mlp": false,
                "query_bias": true,
                "key_bias": false,
                "value_bias": true,
                "proj_bias": true,
                "mlp_bias": true
            }}"#
        );
        let pre = r#"{
            "do_resize": true,
            "resample": 2,
            "size": { "height": 224, "width": 224 },
            "do_rescale": true,
            "rescale_factor": 0.00392156862745098,
            "do_normalize": true,
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225]
        }"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("preprocessor_config.json"), pre).unwrap();

        let mut rng = Rng(0x00C0_FFEE_CAFE);
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        let mut add = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
            tensors.insert(name.to_string(), (shape, data));
        };
        add("embeddings.cls_token", vec![1, 1, h], rng.vec(h, 0.2));
        add("embeddings.register_tokens", vec![1, regs, h], rng.vec(regs * h, 0.2));
        add(
            "embeddings.patch_embeddings.weight",
            vec![h, 3, p, p],
            rng.vec(h * 3 * p * p, 0.15),
        );
        add("embeddings.patch_embeddings.bias", vec![h], rng.vec(h, 0.05));
        add("norm.weight", vec![h], vec![1.0; h]);
        add("norm.bias", vec![h], vec![0.0; h]);

        let l = "layer.0";
        add(&format!("{l}.norm1.weight"), vec![h], vec![1.0; h]);
        add(&format!("{l}.norm1.bias"), vec![h], vec![0.0; h]);
        add(&format!("{l}.attention.q_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.q_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.attention.k_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.v_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.v_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.attention.o_proj.weight"), vec![h, h], rng.vec(h * h, 0.2));
        add(&format!("{l}.attention.o_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.layer_scale1.lambda1"), vec![h], vec![0.5; h]);
        add(&format!("{l}.norm2.weight"), vec![h], vec![1.0; h]);
        add(&format!("{l}.norm2.bias"), vec![h], vec![0.0; h]);
        add(&format!("{l}.mlp.up_proj.weight"), vec![mlp, h], rng.vec(mlp * h, 0.2));
        add(&format!("{l}.mlp.up_proj.bias"), vec![mlp], rng.vec(mlp, 0.05));
        add(
            &format!("{l}.mlp.down_proj.weight"),
            vec![h, mlp],
            rng.vec(h * mlp, 0.2),
        );
        add(&format!("{l}.mlp.down_proj.bias"), vec![h], rng.vec(h, 0.05));
        add(&format!("{l}.layer_scale2.lambda1"), vec![h], vec![0.5; h]);

        // Write standard safetensors binary (u64 header_len + JSON header + raw LE f32 payload).
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        for (name, (shape, data)) in &tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_str = shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let mut file_bytes = Vec::with_capacity(8 + header.len() + payload.len());
        file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
        dir
    }

    fn textured_rgb(height: usize, width: usize, seed: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; height * width * 3];
        for y in 0..height {
            for x in 0..width {
                let i = (y * width + x) * 3;
                rgb[i] = ((x * 7 + y * 3 + seed * 29) % 256) as u8;
                rgb[i + 1] = (((x * 5) ^ (y * 11 + seed * 17)) % 256) as u8;
                rgb[i + 2] = ((y * 13 + (x / 16) * 41 + seed * 13) % 256) as u8;
            }
        }
        rgb
    }

    #[test]
    fn mirror_gpu_step_select_stale_click_and_prefix_stripping() {
        let dir = write_synthetic_model_dir();
        for dt in [Dtype::Float32, Dtype::Float16] {
            let enc = Dinov3Mlx::load(&dir, Device::Gpu, dt).unwrap();
            // Small synthetic grid: 48x64 -> 3x4 = 12 patches, with 5 prefix tokens (1 CLS + 4 reg).
            let mut engine = MirrorEngine::from_encoder(enc, 12);

            let frame1 = textured_rgb(48, 64, 1);
            let ov1 = engine.step(10, 1_000_000, &frame1, 64, 48, 64, 48, true).unwrap();
            assert_eq!(ov1.frame_id, 10);
            assert_eq!(ov1.capture_ns, 1_000_000);
            assert_eq!((ov1.height_patches, ov1.width_patches), (3, 4));
            assert!(ov1.basis_ready, "textured frame should lock the colour basis ({dt:?})");
            assert_eq!(ov1.rgb.len(), 3 * 4 * 3);
            assert!(!ov1.has_query);

            // Click patch (py=2, px=3) on displayed frame 10: self-similarity at (2, 3) must be
            // maximal (255, cosine ≈ 1.0), verifying prefix tokens were stripped before indexing.
            let sel = engine.select(10, 0.9, 0.9).unwrap();
            let SelectOutcome::Applied(ov_sel) = sel else {
                panic!("expected Applied, got {sel:?}");
            };
            assert_eq!(ov_sel.selected_patch, Some((2, 3)));
            assert_eq!(ov_sel.similarity.len(), 12);
            assert_eq!(
                ov_sel.similarity[2 * 4 + 3],
                255,
                "clicked patch self-similarity must saturate to 255: {:?}",
                ov_sel.similarity
            );

            // Worker advances 1 frame ahead (frame 11) and 2 frames ahead (frame 12): clicks on
            // frame 10 MUST still succeed (selecting from frame 10's features inside the 4-frame
            // ring and applying the query to the newest frame's overlay).
            let frame2 = textured_rgb(48, 64, 2);
            let ov2 = engine.step(11, 2_000_000, &frame2, 64, 48, 64, 48, true).unwrap();
            assert_eq!(ov2.frame_id, 11);
            assert!(ov2.has_query);
            assert_eq!(ov2.similarity.len(), 12);

            let SelectOutcome::Applied(ov_behind1) = engine.select(10, 0.1, 0.1).unwrap() else {
                panic!("click 1 frame behind should succeed inside 4-frame ring");
            };
            assert_eq!(ov_behind1.frame_id, 11);
            assert_eq!(ov_behind1.selected_patch, Some((0, 0)));

            let frame3 = textured_rgb(48, 64, 3);
            let _ = engine.step(12, 3_000_000, &frame3, 64, 48, 64, 48, true).unwrap();
            let SelectOutcome::Applied(ov_behind2) = engine.select(10, 0.5, 0.5).unwrap() else {
                panic!("click 2 frames behind should succeed inside 4-frame ring");
            };
            assert_eq!(ov_behind2.frame_id, 12);
            assert_eq!(ov_behind2.selected_patch, Some((1, 2)));

            // Worker advances past the 4-frame ring (frames 13, 14): frame 10 is evicted -> refused!
            let frame4 = textured_rgb(48, 64, 4);
            let _ = engine.step(13, 4_000_000, &frame4, 64, 48, 64, 48, true).unwrap();
            let frame5 = textured_rgb(48, 64, 5);
            let _ = engine.step(14, 5_000_000, &frame5, 64, 48, 64, 48, true).unwrap();
            assert_eq!(engine.ring.len(), FEATURE_RING_CAPACITY);

            let stale = engine.select(10, 0.1, 0.1).unwrap();
            assert_eq!(
                stale,
                SelectOutcome::StaleFrame {
                    requested: 10,
                    current: 14
                }
            );

            // Turning smoothing on + resetting basis + clearing selection bump effect_generation.
            let gen_before = engine.last_overlay().unwrap().effect_generation;
            engine
                .apply_program_patch(
                    &VisualProgramPatch {
                        smoothing: Some(true),
                        ..Default::default()
                    },
                    false,
                )
                .unwrap();
            engine.reset_basis();
            let gen_after_reset = engine.effect_generation;
            assert!(gen_after_reset > gen_before);
            let cleared = engine.clear_selection().unwrap();
            assert!(!cleared.has_query);
            assert!(cleared.selected_uv.is_none());
            assert!(cleared.similarity.is_empty());
            assert!(cleared.effect_generation > gen_after_reset);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mirror_gpu_mixed_grid_edge_click_keeps_normalized_uv_in_bounds() {
        let dir = write_synthetic_model_dir();
        let enc = Dinov3Mlx::load(&dir, Device::Gpu, Dtype::Float16).unwrap();
        // target_patches = 15:
        // - wide 48x80 (5:3) -> (3, 5) patches (rightmost px = 4)
        // - square 48x48 (1:1) -> (4, 4) or tall 80x48 (3:5) -> (5, 3) patches (width = 3 < 4!)
        let mut engine = MirrorEngine::from_encoder(enc, 15);

        let wide = textured_rgb(48, 80, 1);
        let ov_wide = engine.step(1, 1_000_000, &wide, 80, 48, 80, 48, false).unwrap();
        assert_eq!((ov_wide.height_patches, ov_wide.width_patches), (3, 5));

        // Worker advances to a narrower 3-column grid (80x48 -> 5x3 patches).
        let narrow = textured_rgb(80, 48, 2);
        let ov_narrow = engine.step(2, 2_000_000, &narrow, 48, 80, 48, 80, false).unwrap();
        assert_eq!((ov_narrow.height_patches, ov_narrow.width_patches), (5, 3));

        // Click the far right edge of frame 1 (px = 4 on 5 columns, which exceeds frame 2's
        // 3 columns!). Normalized `selected_uv` must come from frame 1's 3x5 grid -> (0.9, 5/6)
        // strictly inside [0, 1]^2, NOT (4.5 / 3.0) = 1.5 offscreen.
        let SelectOutcome::Applied(ov_sel) = engine.select(1, 0.99, 0.99).unwrap() else {
            panic!("mixed-grid click on ring frame 1 should succeed");
        };
        assert_eq!(ov_sel.frame_id, 2);
        assert_eq!((ov_sel.height_patches, ov_sel.width_patches), (5, 3));
        assert_eq!(ov_sel.selected_patch, Some((2, 4)));
        let (u, v) = ov_sel.selected_uv.expect("selected_uv present");
        assert!((u - 0.9).abs() < 1e-5, "expected u=0.9 from 5-col grid, got {u}");
        assert!(
            (v - (2.5 / 3.0)).abs() < 1e-5,
            "expected v=2.5/3 from 3-row grid, got {v}"
        );
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));

        // Subsequent step on the narrower grid preserves the normalized UV in bounds.
        let ov_next = engine.step(3, 3_000_000, &narrow, 48, 80, 48, 80, false).unwrap();
        assert_eq!(ov_next.selected_uv, Some((u, v)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mirror_gpu_feature_change_suppression_exposure_and_transpose() {
        let dir = write_synthetic_model_dir();
        let enc = Dinov3Mlx::load(&dir, Device::Gpu, Dtype::Float16).unwrap();
        // target_patches = 15: 48x80 -> (3, 5), 80x48 -> (5, 3) (same product 15!).
        let mut engine = MirrorEngine::from_encoder(enc, 15);

        let wide_a = textured_rgb(48, 80, 1);
        // Trails OFF by default -> never computes feature_change.
        let ov0 = engine.step(1, 100_000_000, &wide_a, 80, 48, 80, 48, false).unwrap();
        assert!(!ov0.has_feature_change && ov0.feature_change.is_empty());
        let ov1 = engine.step(2, 133_000_000, &wide_a, 80, 48, 80, 48, false).unwrap();
        assert!(!ov1.has_feature_change && ov1.feature_change.is_empty());

        // Turn trails ON -> identical frame produces all-zero feature_change (clamped floor).
        engine
            .apply_program_patch(
                &VisualProgramPatch {
                    trails_enabled: Some(true),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
        let ov_same = engine.step(3, 166_000_000, &wide_a, 80, 48, 80, 48, false).unwrap();
        assert!(ov_same.has_feature_change);
        assert_eq!(ov_same.feature_change.len(), 15);
        assert!(
            ov_same.feature_change.iter().all(|&b| b == 0),
            "identical frames must yield zero feature_change: {:?}",
            ov_same.feature_change
        );

        // Mild uniform exposure shift (+10 brightness) produces much less change than a new scene.
        let wide_bright: Vec<u8> = wide_a.iter().map(|&v| v.saturating_add(10)).collect();
        let ov_exp = engine
            .step(4, 199_000_000, &wide_bright, 80, 48, 80, 48, false)
            .unwrap();
        assert!(ov_exp.has_feature_change);
        let exp_sum: usize = ov_exp.feature_change.iter().map(|&b| b as usize).sum();

        // Distinct spatial scene -> strong non-zero feature change.
        let wide_b = textured_rgb(48, 80, 99);
        let ov_diff = engine.step(5, 232_000_000, &wide_b, 80, 48, 80, 48, false).unwrap();
        assert!(ov_diff.has_feature_change);
        let diff_sum: usize = ov_diff.feature_change.iter().map(|&b| b as usize).sum();
        assert!(diff_sum > 0, "changed scene should produce non-zero feature_change");
        assert!(
            diff_sum > exp_sum,
            "scene change ({diff_sum}) should exceed mild exposure shift ({exp_sum})"
        );

        // Long capture gap (> 500 ms) suppresses feature_change.
        let ov_gap = engine
            .step(
                6,
                232_000_000 + MAX_FEATURE_CHANGE_GAP_NS + 1_000_000,
                &wide_a,
                80,
                48,
                80,
                48,
                false,
            )
            .unwrap();
        assert!(!ov_gap.has_feature_change && ov_gap.feature_change.is_empty());

        // Exact-product 90° transpose (3, 5) -> (5, 3) suppresses feature_change AND resets EMA.
        engine
            .apply_program_patch(
                &VisualProgramPatch {
                    smoothing: Some(true),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
        let _ = engine.step(7, 800_000_000, &wide_a, 80, 48, 80, 48, false).unwrap();
        let tall = textured_rgb(80, 48, 7);
        let ov_trans = engine.step(8, 833_000_000, &tall, 48, 80, 48, 80, false).unwrap();
        assert_eq!((ov_trans.height_patches, ov_trans.width_patches), (5, 3));
        assert!(
            !ov_trans.has_feature_change && ov_trans.feature_change.is_empty(),
            "90° transpose must suppress feature_change"
        );
        // Verify EMA reset on transpose: next step with smoothing OFF on the same tall frame must
        // match `ov_trans.rgb` exactly (proving `ov_trans` had zero stale blend from the wide frame).
        let rgb_trans = ov_trans.rgb.clone();
        engine
            .apply_program_patch(
                &VisualProgramPatch {
                    smoothing: Some(false),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
        let ov_tall_raw = engine.step(9, 866_000_000, &tall, 48, 80, 48, 80, false).unwrap();
        assert_eq!(rgb_trans, ov_tall_raw.rgb, "transpose must reset color EMA history");

        // Fresh engine with trails ON suppresses on the very first frame.
        let enc2 = Dinov3Mlx::load(&dir, Device::Gpu, Dtype::Float16).unwrap();
        let mut fresh = MirrorEngine::from_encoder(enc2, 15);
        fresh
            .apply_program_patch(
                &VisualProgramPatch {
                    trails_enabled: Some(true),
                    ..Default::default()
                },
                false,
            )
            .unwrap();
        let ov_first = fresh.step(1, 100_000_000, &wide_a, 80, 48, 80, 48, false).unwrap();
        assert!(!ov_first.has_feature_change && ov_first.feature_change.is_empty());

        // Reduce Motion suppresses unselected feature_change even when program.trails_enabled is true.
        fresh.set_reduce_motion(true);
        let ov_rm = fresh.step(2, 133_000_000, &wide_b, 80, 48, 80, 48, false).unwrap();
        assert!(
            !ov_rm.has_feature_change && ov_rm.feature_change.is_empty(),
            "Reduce Motion must suppress GPU feature_change computation"
        );
        assert!(fresh.program().trails_enabled);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mirror_gpu_program_patch_undo_reset_and_rebuild_failure_atomicity() {
        use crate::program::{TintKind, ViewMode};

        let dir = write_synthetic_model_dir();
        let enc = Dinov3Mlx::load(&dir, Device::Gpu, Dtype::Float16).unwrap();
        let mut engine = MirrorEngine::from_encoder(enc, 12);

        let frame1 = textured_rgb(48, 64, 17);
        let ov1 = engine.step(1, 1_000_000, &frame1, 64, 48, 64, 48, false).unwrap();
        let fid1 = ov1.frame_id;
        assert_eq!(engine.control_revision(), 1);
        assert!(!engine.can_undo());

        // 1. Click top-left patch -> pushes undo, bumps revision, sets target_kind = CurrentClick.
        let SelectOutcome::Applied(ov_click) = engine.select(fid1, 0.1, 0.1).unwrap() else {
            panic!("click must apply");
        };
        let rev_after_click = engine.control_revision();
        let sim_click = ov_click.similarity.clone();
        assert!(rev_after_click > 1);
        assert_eq!(engine.program().target_kind, TargetKind::CurrentClick);
        assert!(engine.can_undo());

        // 2. Hand patch: gold trails + longer half-life + lower blend -> returns applied revision.
        let (rev_gold, ov_gold) = engine
            .apply_program_patch(
                &VisualProgramPatch {
                    blend: Some(0.25),
                    trails_tint: Some(TintKind::Gold),
                    trails_half_life_s: Some(1.2),
                    ..Default::default()
                },
                true,
            )
            .unwrap();
        assert_eq!(rev_gold, engine.control_revision());
        assert!(rev_gold > rev_after_click);
        assert!(ov_gold.is_some());
        assert!(engine.program().trails_enabled);
        assert_eq!(engine.program().trails_tint, TintKind::Gold);
        assert!((engine.program().blend - 0.25).abs() < 1e-6);

        // 3. Injected rebuild failure during apply_program_patch (clearing target) leaves EVERYTHING untouched.
        let prog_before_fail = engine.program().clone();
        let rev_before_fail = engine.control_revision();
        let depth_before_fail = engine.undo_depth();
        engine.fail_next_overlay_rebuild.set(true);
        let err = engine
            .apply_program_patch(
                &VisualProgramPatch {
                    target_kind: Some(TargetKind::None),
                    ..Default::default()
                },
                true,
            )
            .unwrap_err();
        assert!(matches!(err, ProgramError::Runtime(_)));
        assert_eq!(engine.program(), &prog_before_fail);
        assert_eq!(engine.control_revision(), rev_before_fail);
        assert_eq!(engine.undo_depth(), depth_before_fail);

        // 4. Reset program clears target & restores defaults, and is itself undoable.
        let (rev_reset, ov_reset) = engine.reset_program().unwrap();
        assert_eq!(rev_reset, engine.control_revision());
        assert!(rev_reset > rev_before_fail);
        assert_eq!(engine.program(), &VisualProgram::default());
        assert!(!ov_reset.unwrap().has_query);

        // Injected rebuild failure during undo leaves reset state & undo stack untouched.
        let depth_pre_undo_fail = engine.undo_depth();
        engine.fail_next_overlay_rebuild.set(true);
        assert!(engine.undo_program().is_err());
        assert_eq!(engine.program(), &VisualProgram::default());
        assert_eq!(engine.undo_depth(), depth_pre_undo_fail);

        // 5. Undo after reset restores BOTH the gold-trails program AND the exact prior query!
        let (rev_undo1, ov_undo1) = engine.undo_program().unwrap().expect("undo must succeed");
        assert_eq!(rev_undo1, engine.control_revision());
        assert_eq!(engine.program(), &prog_before_fail);
        let ov_undo1 = ov_undo1.expect("overlay rebuilt");
        assert!(ov_undo1.has_query);
        assert_eq!(ov_undo1.similarity, sim_click);

        // 6. Second undo reverts gold-trails patch back to plain click state.
        let (rev_undo2, _) = engine.undo_program().unwrap().expect("second undo");
        assert!(rev_undo2 > rev_undo1);
        assert!(!engine.program().trails_enabled);
        assert_eq!(engine.program().view_mode, ViewMode::Overlay);
        assert_eq!(engine.program().target_kind, TargetKind::CurrentClick);

        // 7. Third undo reverts the initial click back to unselected default.
        let (_, ov_undo3) = engine.undo_program().unwrap().expect("third undo");
        assert_eq!(engine.program(), &VisualProgram::default());
        assert!(!ov_undo3.unwrap().has_query);
        assert!(!engine.can_undo());

        // 8. Particles armed before click -> tint -> smooth -> click -> Esc (clear_selection)
        //    keeps Particles armed -> new click brings particles right back!
        engine
            .apply_program_patch(
                &VisualProgramPatch {
                    particles_enabled: Some(true),
                    ..Default::default()
                },
                true,
            )
            .unwrap();
        engine
            .apply_program_patch(
                &VisualProgramPatch {
                    particles_tint: Some(TintKind::Cyan),
                    ..Default::default()
                },
                true,
            )
            .unwrap();
        engine
            .apply_program_patch(
                &VisualProgramPatch {
                    smoothing: Some(true),
                    ..Default::default()
                },
                true,
            )
            .unwrap();
        assert!(engine.program().particles_enabled);
        assert_eq!(engine.program().particles_tint, TintKind::Cyan);
        assert!(engine.program().smoothing);
        let SelectOutcome::Applied(ov_c1) = engine.select(fid1, 0.2, 0.2).unwrap() else {
            panic!("click after arming particles must apply");
        };
        assert!(ov_c1.has_query && engine.program().particles_enabled);
        let ov_cleared = engine.clear_selection().expect("clear_selection overlay");
        assert!(!ov_cleared.has_query);
        assert_eq!(engine.program().target_kind, TargetKind::None);
        assert!(
            engine.program().particles_enabled,
            "Esc / clear_selection must keep particles_enabled ticked"
        );
        let SelectOutcome::Applied(ov_c2) = engine.select(fid1, 0.8, 0.8).unwrap() else {
            panic!("new click after Esc must apply");
        };
        assert!(ov_c2.has_query && engine.program().particles_enabled);

        // 9. Rust-side slider undo coalescing: no-op first value + rapid moves within 1 s coalesce
        //    to one undo entry; pause > 1 s or interleaved edit creates a separate undo entry.
        engine.reset_program().unwrap();
        let depth0 = engine.undo_depth();
        let t0 = Instant::now();
        // First value equals current default (0.55) -> no-op, must not spend or break coalescing!
        engine
            .apply_program_patch_at(
                &VisualProgramPatch {
                    blend: Some(0.55),
                    ..Default::default()
                },
                true,
                EditOrigin::Hand,
                t0,
            )
            .unwrap();
        assert_eq!(engine.undo_depth(), depth0);
        // Rapid drag / keyboard nudges within 1 s -> 1 undo entry capturing 0.55.
        for (i, b) in [0.50f32, 0.42, 0.30, 0.20].into_iter().enumerate() {
            engine
                .apply_program_patch_at(
                    &VisualProgramPatch {
                        blend: Some(b),
                        ..Default::default()
                    },
                    true,
                    EditOrigin::Hand,
                    t0 + Duration::from_millis(100 * (i as u64 + 1)),
                )
                .unwrap();
        }
        assert_eq!(engine.undo_depth(), depth0 + 1);
        assert!((engine.program().blend - 0.20).abs() < 1e-6);
        // Pause > 1 s -> next Blend edit pushes a second undo entry capturing 0.20.
        engine
            .apply_program_patch_at(
                &VisualProgramPatch {
                    blend: Some(0.85),
                    ..Default::default()
                },
                true,
                EditOrigin::Hand,
                t0 + Duration::from_secs(2),
            )
            .unwrap();
        assert_eq!(engine.undo_depth(), depth0 + 2);
        // First undo restores 0.20; second undo restores original 0.55!
        engine.undo_program().unwrap();
        assert!((engine.program().blend - 0.20).abs() < 1e-6);
        engine.undo_program().unwrap();
        assert!((engine.program().blend - 0.55).abs() < 1e-6);

        // 10. Hand <-> Chat undo coalescing isolation (both directions within 100 ms):
        //     a chat edit must never absorb a prior hand edit, and a hand edit must never absorb
        //     a prior chat edit.
        let t1 = t0 + Duration::from_secs(10);
        let d_base = engine.undo_depth();
        // Direction A: Hand slider (0.20) -> Chat command (0.80) within 100 ms.
        engine
            .apply_program_patch_at(
                &VisualProgramPatch {
                    blend: Some(0.20),
                    ..Default::default()
                },
                true,
                EditOrigin::Hand,
                t1,
            )
            .unwrap();
        let req_hc = engine.begin_chat_request();
        engine
            .commit_chat_action_at(
                req_hc.request_id,
                req_hc.submit_revision,
                &ChatAction::SetProgram(VisualProgramPatch {
                    blend: Some(0.80),
                    ..Default::default()
                }),
                t1 + Duration::from_millis(100),
            )
            .unwrap();
        assert_eq!(
            engine.undo_depth(),
            d_base + 2,
            "chat edit within 1 s must not coalesce into prior hand slider edit"
        );
        engine.undo_program().unwrap();
        assert!((engine.program().blend - 0.20).abs() < 1e-6);
        engine.undo_program().unwrap();
        assert!((engine.program().blend - 0.55).abs() < 1e-6);

        // Direction B: Chat command (0.80) -> Hand slider (0.20) within 100 ms.
        let t2 = t1 + Duration::from_secs(5);
        let d_base2 = engine.undo_depth();
        let req_ch = engine.begin_chat_request();
        engine
            .commit_chat_action_at(
                req_ch.request_id,
                req_ch.submit_revision,
                &ChatAction::SetProgram(VisualProgramPatch {
                    blend: Some(0.80),
                    ..Default::default()
                }),
                t2,
            )
            .unwrap();
        engine
            .apply_program_patch_at(
                &VisualProgramPatch {
                    blend: Some(0.20),
                    ..Default::default()
                },
                true,
                EditOrigin::Hand,
                t2 + Duration::from_millis(100),
            )
            .unwrap();
        assert_eq!(
            engine.undo_depth(),
            d_base2 + 2,
            "hand slider edit within 1 s must not coalesce into prior chat edit"
        );
        engine.undo_program().unwrap();
        assert!((engine.program().blend - 0.80).abs() < 1e-6);
        engine.undo_program().unwrap();
        assert!((engine.program().blend - 0.55).abs() < 1e-6);

        // 11. Request-ID + submit-revision validation:
        //     - Late A after B submitted at the SAME control_revision -> SupersededRequest
        //     - B commits and returns applied_revision == submit_revision + 1
        //     - Cancelled request -> SupersededRequest
        //     - Hand edit during in-flight request -> StaleControlRevision
        let snap_a = engine.begin_chat_request();
        let snap_b = engine.begin_chat_request();
        assert_eq!(snap_a.submit_revision, snap_b.submit_revision);
        assert_ne!(snap_a.request_id, snap_b.request_id);
        let err_a = engine
            .commit_chat_action(
                snap_a.request_id,
                snap_a.submit_revision,
                &ChatAction::SetProgram(VisualProgramPatch {
                    trails_tint: Some(TintKind::Magenta),
                    ..Default::default()
                }),
            )
            .unwrap_err();
        assert!(matches!(err_a, ProgramError::SupersededRequest { .. }));
        assert!(!engine.program().trails_enabled);

        let (applied_rev_b, _) = engine
            .commit_chat_action(
                snap_b.request_id,
                snap_b.submit_revision,
                &ChatAction::SetProgram(VisualProgramPatch {
                    trails_tint: Some(TintKind::Gold),
                    ..Default::default()
                }),
            )
            .unwrap();
        assert_eq!(applied_rev_b, snap_b.submit_revision + 1);
        assert_eq!(applied_rev_b, engine.control_revision());
        assert!(engine.program().trails_enabled);
        assert_eq!(engine.program().trails_tint, TintKind::Gold);

        // Cancel during in-flight request rejects commit.
        let snap_c = engine.begin_chat_request();
        engine.cancel_chat_request(snap_c.request_id);
        let err_c = engine
            .commit_chat_action(snap_c.request_id, snap_c.submit_revision, &ChatAction::Reset)
            .unwrap_err();
        assert!(matches!(err_c, ProgramError::SupersededRequest { .. }));
        assert_eq!(engine.program().trails_tint, TintKind::Gold);

        // Hand edit during in-flight request rejects commit with StaleControlRevision.
        let snap_d = engine.begin_chat_request();
        engine
            .apply_program_patch(
                &VisualProgramPatch {
                    blend: Some(0.35),
                    ..Default::default()
                },
                true,
            )
            .unwrap();
        let err_d = engine
            .commit_chat_action(snap_d.request_id, snap_d.submit_revision, &ChatAction::Reset)
            .unwrap_err();
        assert!(matches!(err_d, ProgramError::StaleControlRevision { .. }));
        assert!((engine.program().blend - 0.35).abs() < 1e-6);

        // 12. Closing and reopening MirrorEngine allocates strictly higher request IDs so an
        //     existing cancellation watermark never rejects the reopened engine's requests, and
        //     a late commit from the old engine cannot match the new engine's request ID.
        let prev_high_id = snap_d.request_id;
        drop(engine);
        let mut reopened = MirrorEngine::open(&dir, false).unwrap();
        let snap_e = reopened.begin_chat_request();
        assert!(
            snap_e.request_id > prev_high_id,
            "reopened engine must allocate request_id > prior high mark ({} <= {})",
            snap_e.request_id,
            prev_high_id
        );
        // Late commit from the closed engine is rejected by the reopened engine.
        let err_old = reopened
            .commit_chat_action(snap_d.request_id, 1, &ChatAction::Reset)
            .unwrap_err();
        assert!(matches!(err_old, ProgramError::SupersededRequest { .. }));
        // The reopened engine's own request commits cleanly.
        let (rev_e, _) = reopened
            .commit_chat_action(
                snap_e.request_id,
                snap_e.submit_revision,
                &ChatAction::SetProgram(VisualProgramPatch {
                    trails_tint: Some(TintKind::Cyan),
                    ..Default::default()
                }),
            )
            .unwrap();
        assert_eq!(rev_e, snap_e.submit_revision + 1);
        assert_eq!(reopened.program().trails_tint, TintKind::Cyan);

        // 13. Pinned click still identity across overlay N, camera N+1, latest N+2, stale refusal
        //     preserving prior selection, unrelated patch + Undo preserving still, and
        //     click-changing Undo / Clear / Reset clearing the still.
        let make_solid = |r: u8, g: u8, b: u8| -> Vec<u8> {
            let mut v = Vec::with_capacity(64 * 64 * 3);
            for _ in 0..(64 * 64) {
                v.extend_from_slice(&[r, g, b]);
            }
            v
        };
        let frame_100 = make_solid(210, 40, 30); // N
        let frame_101 = make_solid(30, 210, 40); // N+1
        let frame_102 = make_solid(30, 40, 210); // N+2 (latest)
        reopened
            .step(100, 100_000_000, &frame_100, 64, 64, 64, 64, true)
            .unwrap();
        reopened
            .step(101, 133_000_000, &frame_101, 64, 64, 64, 64, true)
            .unwrap();
        reopened
            .step(102, 166_000_000, &frame_102, 64, 64, 64, 64, true)
            .unwrap();
        assert!(reopened.pinned_click_still().is_none());

        // Click on displayed overlay N=100 while latest is N+2=102: returned overlay has
        // frame_id=102, but pinned still MUST be frame 100's exact RGB (red), NOT frame 102!
        let out_100 = reopened.select(100, 0.25, 0.75).unwrap();
        match out_100 {
            SelectOutcome::Applied(ov) => assert_eq!(ov.frame_id, 102),
            other => panic!("expected Applied for ring frame 100, got {other:?}"),
        }
        let still_100 = reopened.pinned_click_still().expect("still pinned").clone();
        assert_eq!(still_100.frame_id, 100);
        assert!(still_100.click_id > 0);
        assert!((still_100.u - 0.25).abs() < 1e-5 && (still_100.v - 0.75).abs() < 1e-5);
        assert_eq!(
            &still_100.rgb[0..3],
            &[210, 40, 30],
            "must pin frame N=100 pixels, not N+2"
        );

        // Stale refusal on evicted frame 1 must preserve the prior selection and pinned still.
        let stale = reopened.select(1, 0.5, 0.5).unwrap();
        assert!(matches!(
            stale,
            SelectOutcome::StaleFrame {
                requested: 1,
                current: 102
            }
        ));
        assert_eq!(reopened.pinned_click_still(), Some(&still_100));

        // Unrelated patch (blend) and undoing it must preserve the pinned still and click_id.
        reopened
            .apply_program_patch(
                &VisualProgramPatch {
                    blend: Some(0.25),
                    ..Default::default()
                },
                true,
            )
            .unwrap();
        assert_eq!(reopened.pinned_click_still(), Some(&still_100));
        assert!(reopened.undo_program().unwrap().is_some());
        assert_eq!(reopened.pinned_click_still(), Some(&still_100));

        // Second click on N+1=101 updates pinned still to green with a higher click_id;
        // undoing back to the earlier click clears pinned_click_still (never fabricates/re-marks).
        let out_101 = reopened.select(101, 0.60, 0.40).unwrap();
        assert!(matches!(out_101, SelectOutcome::Applied(_)));
        let still_101 = reopened.pinned_click_still().expect("still 101").clone();
        assert_eq!(still_101.frame_id, 101);
        assert!(still_101.click_id > still_100.click_id);
        assert_eq!(&still_101.rgb[0..3], &[30, 210, 40]);

        assert!(reopened.undo_program().unwrap().is_some());
        assert!(reopened.has_query(), "undo restored click 100's DINOv3 query");
        assert!(
            reopened.pinned_click_still().is_none(),
            "click-changing undo must clear pinned still so describer asks for a fresh click"
        );

        // Re-click and verify clear_selection and reset_program clear pinned_click_still.
        assert!(matches!(
            reopened.select(102, 0.5, 0.5).unwrap(),
            SelectOutcome::Applied(_)
        ));
        assert_eq!(reopened.pinned_click_still().unwrap().frame_id, 102);
        reopened.clear_selection();
        assert!(reopened.pinned_click_still().is_none());

        assert!(matches!(
            reopened.select(102, 0.5, 0.5).unwrap(),
            SelectOutcome::Applied(_)
        ));
        assert!(reopened.pinned_click_still().is_some());
        reopened.reset_program().unwrap();
        assert!(reopened.pinned_click_still().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
