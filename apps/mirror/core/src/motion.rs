//! LiftFeat-driven in-region particle motion carry (`apps/mirror/core/src/motion.rs`).
//!
//! Pure-Rust [`MotionTracker`] compiles and tests on every platform with zero LiteRT or MLX
//! dependencies. Given consecutive LiftFeat keypoint sets (`Features`) plus timestamp-matched
//! DINOv3 similarity masks, it computes a robust, isotropic source-pixel translation delta
//! strictly for the clicked object and maintains a composable cumulative displacement
//! `(motion_seq, cum_du, cum_dv)` per `(epoch, effect_generation)`:
//!
//! - **Per-endpoint region filtering:** checks `prev_pt` against the reference frame's own
//!   timestamp-matched DINOv3 similarity mask (`>= MOTION_SIM_THRESH`, skew `<= 250 ms`), and
//!   also checks `cur_pt` against `cur_mask` whenever DINOv3 has caught up to `cur`
//!   (`cur_mask.capture_ns + 15 ms >= cur_capture_ns`). When LiftFeat finishes before DINOv3
//!   (overlay 1 frame behind), relying on `prev_mask` at `prev_pt` prevents stranding a narrow
//!   fast-moving object.
//! - **Consistent step limit:** both per-match acceptance and fitted-step acceptance share the
//!   exact same `MOTION_MAX_STEP_UV` bound (no half-clamped fast steps).
//! - **Isotropic source-pixel consensus fit:** matches are unmapped from LiftFeat's `640×480`
//!   network frame via `Lie` into source pixels, fitted by deterministic consensus + median
//!   inlier translation (`>= MOTION_MIN_INLIERS`), and converted back to source UV `(du, dv)`.
//!   Pure centered rotation or zoom yields zero net translation (no false drift).
//! - **Slow-movement accumulation over dead-band:** when RMS inlier displacement is below
//!   `MOTION_DEADBAND_NORM`, the earlier reference frame is retained (up to `MOTION_MAX_GAP_S`)
//!   so slow steady motion accumulates across frames while still-scene sensor noise stays zero.
//! - **Composable cumulative state:** every accepted displacement advances `motion_seq` and
//!   adds to `(cum_du, cum_dv)`, so a renderer that misses intermediate display ticks applies
//!   the exact composed sum `cum(latest) - cum(last_applied)` once without losing distance or
//!   double-counting on 60 Hz repeated draws.

use barz_track::{Features, matches};

/// LiftFeat network dimensions matching `barz_track::liftfeat::{NET_WIDTH, NET_HEIGHT}`.
pub const LIFTFEAT_NET_WIDTH: usize = 640;
pub const LIFTFEAT_NET_HEIGHT: usize = 480;

/// Minimum cosine similarity for mutual nearest-neighbour LiftFeat descriptor matches.
pub const MOTION_MIN_MATCH_SIM: f64 = 0.80;

/// Minimum DINOv3 similarity (normalized `[0, 1]`, corresponding to raw cosine `>= 0.725`)
/// for a match endpoint to count as in-region. Chosen from DAVIS 8-clip validation to keep
/// textured background leaks (e.g. trees behind a small subject) out of consensus.
pub const MOTION_SIM_THRESH: f32 = 0.55;

/// Minimum agreeing in-region inliers required to emit a non-zero motion displacement.
pub const MOTION_MIN_INLIERS: usize = 6;

/// Maximum UV displacement accepted per step (used consistently for both match filtering and
/// fitted step acceptance so fast jumps are either followed completely or rejected cleanly).
pub const MOTION_MAX_STEP_UV: f64 = 0.14;

/// Dead-band threshold in normalized `min(src_w, src_h)` units (~1.3 px on 640 px).
/// Below this, the reference frame is kept (within `MOTION_MAX_GAP_S`) so slow steady motion
/// adds up across frames while still-scene jitter stays strictly zero.
pub const MOTION_DEADBAND_NORM: f64 = 0.002;

/// Maximum capture gap (seconds) between reference and current LiftFeat frames.
pub const MOTION_MAX_GAP_S: f64 = 0.25;

/// Maximum capture-timestamp skew (seconds) allowed between a LiftFeat frame and its DINOv3
/// similarity mask.
pub const MOTION_MAX_MASK_SKEW_S: f64 = 0.25;

/// Margin (nanoseconds) deciding whether `cur_mask` has caught up to `cur_capture_ns` so the
/// destination endpoint `cur_pt` should also be masked against `cur_mask`.
const CUR_MASK_FRESH_MARGIN_NS: u64 = 15_000_000;

/// Borrowed DINOv3 similarity grid (`0..=255`) paired with its capture timestamp and
/// `effect_generation`.
#[derive(Debug, Clone, Copy)]
pub struct SimMaskRef<'a> {
    pub width_patches: usize,
    pub height_patches: usize,
    pub capture_ns: u64,
    pub effect_generation: u64,
    pub similarity: &'a [u8],
}

impl<'a> SimMaskRef<'a> {
    pub fn is_valid(&self) -> bool {
        self.width_patches > 0
            && self.height_patches > 0
            && self.similarity.len() == self.width_patches * self.height_patches
    }

    /// Bilinearly samples the `[0, 255]` similarity grid at source UV `(u, v)` -> `[0.0, 1.0]`.
    pub fn sample_uv(&self, u: f64, v: f64) -> f32 {
        sample_grid_bilinear(self.similarity, self.width_patches, self.height_patches, u, v)
    }

    fn to_owned(self) -> OwnedSimMask {
        OwnedSimMask {
            width_patches: self.width_patches,
            height_patches: self.height_patches,
            capture_ns: self.capture_ns,
            effect_generation: self.effect_generation,
            similarity: self.similarity.to_vec(),
        }
    }
}

#[derive(Debug, Clone)]
struct OwnedSimMask {
    width_patches: usize,
    height_patches: usize,
    capture_ns: u64,
    effect_generation: u64,
    similarity: Vec<u8>,
}

impl OwnedSimMask {
    fn as_ref(&self) -> SimMaskRef<'_> {
        SimMaskRef {
            width_patches: self.width_patches,
            height_patches: self.height_patches,
            capture_ns: self.capture_ns,
            effect_generation: self.effect_generation,
            similarity: &self.similarity,
        }
    }
}

fn sample_grid_bilinear(grid: &[u8], w: usize, h: usize, u: f64, v: f64) -> f32 {
    if w == 0 || h == 0 || grid.len() != w * h || !u.is_finite() || !v.is_finite() {
        return 0.0;
    }
    let fx = (u.clamp(0.0, 1.0) * w as f64 - 0.5).clamp(0.0, (w - 1) as f64);
    let fy = (v.clamp(0.0, 1.0) * h as f64 - 0.5).clamp(0.0, (h - 1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (fx - x0 as f64) as f32;
    let ty = (fy - y0 as f64) as f32;
    let s00 = grid[y0 * w + x0] as f32;
    let s10 = grid[y0 * w + x1] as f32;
    let s01 = grid[y1 * w + x0] as f32;
    let s11 = grid[y1 * w + x1] as f32;
    let top = s00 + (s10 - s00) * tx;
    let bot = s01 + (s11 - s01) * tx;
    (top + (bot - top) * ty) / 255.0
}

/// Converts a LiftFeat network-frame pixel `(nx, ny)` into unmirrored source-image UV `[0, 1]^2`,
/// accounting for portrait transpose (`transposed == (src_height > src_width)`).
#[inline]
pub fn net_to_source_uv(nx: f64, ny: f64, transposed: bool) -> (f64, f64) {
    let x = nx / (LIFTFEAT_NET_WIDTH - 1) as f64;
    let y = ny / (LIFTFEAT_NET_HEIGHT - 1) as f64;
    if transposed { (y, x) } else { (x, y) }
}

/// Output of one [`MotionTracker::update`] call, carrying both the step delta and the
/// composable cumulative UV displacement for the current `(epoch, effect_generation)`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MotionStepOutput {
    pub frame_id: u64,
    pub prev_capture_ns: u64,
    pub capture_ns: u64,
    pub effect_generation: u64,
    /// Discontinuity identity bumped on every `reset()`, `effect_generation` change, capture
    /// gap (`> MOTION_MAX_GAP_S`), non-monotonic timestamp, or geometry/orientation change.
    /// Allows the renderer to start a fresh cumulative baseline across discontinuities instead
    /// of merging a missed pre-gap displacement with a post-gap step.
    pub track_id: u64,
    /// Strictly monotonic sequence number incremented whenever a non-zero displacement is
    /// emitted (reset to 0 on every discontinuity).
    pub motion_seq: u64,
    /// Step UV displacement emitted on this frame (`0.0` when rejected or below dead-band).
    pub step_du: f32,
    pub step_dv: f32,
    /// Composable cumulative UV displacement since the last reset / `effect_generation` change.
    pub cum_du: f64,
    pub cum_dv: f64,
    /// Number of agreeing in-region inliers on this frame (`0` when reset or rejected).
    pub inliers: u32,
    /// Total in-region candidate matches before consensus filtering.
    pub region_matches: u32,
    /// `true` iff a non-zero displacement was emitted and added to `(cum_du, cum_dv)`.
    pub emitted: bool,
}

#[derive(Debug, Clone)]
struct RefState {
    features: Features,
    transposed: bool,
    src_width: usize,
    src_height: usize,
    capture_ns: u64,
    effect_generation: u64,
    mask: Option<OwnedSimMask>,
}

/// Platform-independent in-region LiftFeat motion tracker producing composable cumulative
/// source-UV displacements.
#[derive(Debug)]
pub struct MotionTracker {
    ref_state: Option<RefState>,
    track_id: u64,
    motion_seq: u64,
    cum_du: f64,
    cum_dv: f64,
    active_effect_generation: u64,
    reset_count: u64,
    sim_thresh: f32,
    min_weight_share: f64,
}

impl Default for MotionTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MotionTracker {
    pub fn new() -> Self {
        Self::with_sim_thresh(MOTION_SIM_THRESH)
    }

    pub fn with_sim_thresh(sim_thresh: f32) -> Self {
        Self {
            ref_state: None,
            track_id: 1,
            motion_seq: 0,
            cum_du: 0.0,
            cum_dv: 0.0,
            active_effect_generation: 0,
            reset_count: 0,
            sim_thresh,
            min_weight_share: 0.0,
        }
    }

    pub fn set_min_weight_share(&mut self, share: f64) {
        self.min_weight_share = share.clamp(0.0, 1.0);
    }

    fn start_new_track(&mut self) {
        self.track_id = self.track_id.wrapping_add(1).max(1);
        self.motion_seq = 0;
        self.cum_du = 0.0;
        self.cum_dv = 0.0;
        self.reset_count = self.reset_count.saturating_add(1);
    }

    /// Resets reference features and cumulative displacement state (call on Motion `0 → on`,
    /// Clear Click, Reset, camera switch, or toggle off/on).
    pub fn reset(&mut self) {
        self.ref_state = None;
        self.active_effect_generation = 0;
        self.start_new_track();
    }

    pub fn track_id(&self) -> u64 {
        self.track_id
    }

    pub fn reset_count(&self) -> u64 {
        self.reset_count
    }

    pub fn cumulative(&self) -> (u64, f64, f64) {
        (self.motion_seq, self.cum_du, self.cum_dv)
    }

    /// Processes one LiftFeat feature set captured at `capture_ns` for a frame of
    /// `src_width × src_height` pixels (`transposed = src_height > src_width`), filtering matches
    /// against timestamp-matched DINOv3 similarity masks (`prev_mask` / `cur_mask`) for
    /// `effect_generation`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        frame_id: u64,
        capture_ns: u64,
        src_width: usize,
        src_height: usize,
        effect_generation: u64,
        features: Features,
        prev_mask: Option<SimMaskRef<'_>>,
        cur_mask: Option<SimMaskRef<'_>>,
    ) -> MotionStepOutput {
        let transposed = src_height > src_width;
        let max_skew_ns = (MOTION_MAX_MASK_SKEW_S * 1e9) as u64;
        let valid_cur_mask = cur_mask.filter(|m| {
            m.is_valid() && m.effect_generation == effect_generation && m.capture_ns.abs_diff(capture_ns) <= max_skew_ns
        });

        // Effect-generation change (new click, clear, reset, toggle) resets cumulative state
        // cleanly so pre-reset deltas can never carry over.
        if effect_generation != self.active_effect_generation {
            self.start_new_track();
            self.active_effect_generation = effect_generation;
            self.ref_state = Some(RefState {
                features,
                transposed,
                src_width,
                src_height,
                capture_ns,
                effect_generation,
                mask: valid_cur_mask.map(SimMaskRef::to_owned),
            });
            return MotionStepOutput {
                frame_id,
                prev_capture_ns: capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                ..Default::default()
            };
        }

        let Some(ref_st) = self.ref_state.as_ref() else {
            self.ref_state = Some(RefState {
                features,
                transposed,
                src_width,
                src_height,
                capture_ns,
                effect_generation,
                mask: valid_cur_mask.map(SimMaskRef::to_owned),
            });
            return MotionStepOutput {
                frame_id,
                prev_capture_ns: capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                ..Default::default()
            };
        };

        let gap_ok =
            capture_ns > ref_st.capture_ns && ((capture_ns - ref_st.capture_ns) as f64 * 1e-9) <= MOTION_MAX_GAP_S;
        let geom_ok = ref_st.src_width == src_width
            && ref_st.src_height == src_height
            && ref_st.transposed == transposed
            && ref_st.effect_generation == effect_generation;

        if !gap_ok || !geom_ok || src_width == 0 || src_height == 0 {
            // Discontinuity (capture gap > 250 ms, non-monotonic timestamp, or geometry change):
            // bump `track_id` and restart `(motion_seq, cum_du, cum_dv)` from 0 so the renderer
            // never merges a missed pre-gap displacement with the first post-gap step.
            self.start_new_track();
            self.ref_state = Some(RefState {
                features,
                transposed,
                src_width,
                src_height,
                capture_ns,
                effect_generation,
                mask: valid_cur_mask.map(SimMaskRef::to_owned),
            });
            return MotionStepOutput {
                frame_id,
                prev_capture_ns: capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                ..Default::default()
            };
        }

        let prev_capture_ns = ref_st.capture_ns;

        // Pick the closest valid similarity mask for the reference endpoint (within 250 ms).
        let stored_ref_mask = ref_st.mask.as_ref().map(OwnedSimMask::as_ref).filter(|m| {
            m.is_valid()
                && m.effect_generation == effect_generation
                && m.capture_ns.abs_diff(prev_capture_ns) <= max_skew_ns
        });
        let caller_prev_mask = prev_mask.filter(|m| {
            m.is_valid()
                && m.effect_generation == effect_generation
                && m.capture_ns.abs_diff(prev_capture_ns) <= max_skew_ns
        });
        let mask_prev = match (caller_prev_mask, stored_ref_mask) {
            (Some(a), Some(b)) => {
                if a.capture_ns.abs_diff(prev_capture_ns) <= b.capture_ns.abs_diff(prev_capture_ns) {
                    Some(a)
                } else {
                    Some(b)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        // Without a valid mask for the reference frame, never guess motion from the whole scene.
        let Some(m_prev) = mask_prev else {
            self.ref_state = Some(RefState {
                features,
                transposed,
                src_width,
                src_height,
                capture_ns,
                effect_generation,
                mask: valid_cur_mask.map(SimMaskRef::to_owned),
            });
            return MotionStepOutput {
                frame_id,
                prev_capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                ..Default::default()
            };
        };

        // Only require `cur_pt` to pass `cur_mask` when DINOv3 has caught up to `cur_capture_ns`
        // (within 15 ms). When LiftFeat finishes first (overlay 1 frame behind), checking only
        // `m_prev` at `prev_pt` avoids stranding a narrow fast-moving object.
        let m_cur_fresh =
            valid_cur_mask.filter(|m| m.capture_ns.saturating_add(CUR_MASK_FRESH_MARGIN_NS) >= capture_ns);

        // Pre-filter reference keypoints to the clicked region before mutual-NN matching:
        // keeping all `cur` keypoints preserves exact nearest-neighbour competition against
        // background points while cutting matching work by ~5–8× when the region is small.
        let thresh = self.sim_thresh;
        let ref_in_region = ref_st.features.retain(|p| {
            let (u0, v0) = net_to_source_uv(p.x, p.y, transposed);
            m_prev.sample_uv(u0, v0) >= thresh
        });
        let pairs = if ref_in_region.points.len() >= MOTION_MIN_INLIERS && !features.points.is_empty() {
            matches(
                ref_in_region.descriptors(),
                features.descriptors(),
                features.channels(),
                MOTION_MIN_MATCH_SIM,
            )
        } else {
            Vec::new()
        };
        let w_f = src_width as f64;
        let h_f = src_height as f64;
        let mut region_deltas_px: Vec<(f64, f64, f64)> = Vec::new();
        for (i0, i1) in pairs {
            let p0 = ref_in_region.points[i0];
            let p1 = features.points[i1];
            let (u0, v0) = net_to_source_uv(p0.x, p0.y, transposed);
            let (u1, v1) = net_to_source_uv(p1.x, p1.y, transposed);
            let s0 = m_prev.sample_uv(u0, v0);
            if s0 < thresh {
                continue;
            }
            if let Some(mc) = m_cur_fresh
                && mc.sample_uv(u1, v1) < thresh
            {
                continue;
            }
            let du = u1 - u0;
            let dv = v1 - v0;
            if du.hypot(dv) > MOTION_MAX_STEP_UV {
                continue;
            }
            // Weight each in-region vote by `s0^2` so high-similarity core matches outweigh weak
            // edge/background-leak matches near `thresh`.
            let w = (s0 as f64) * (s0 as f64);
            region_deltas_px.push((du * w_f, dv * h_f, w));
        }

        let region_matches = region_deltas_px.len() as u32;
        let min_dim = w_f.min(h_f);
        let tol_px = (0.012 * min_dim).max(6.0);
        let fit = fit_robust_translation_px_weighted(&region_deltas_px, tol_px, self.min_weight_share);

        let Some((tx_px, ty_px, inlier_count, rms_inlier_px)) = fit else {
            // Fewer than MOTION_MIN_INLIERS agreeing matches: emit zero and advance reference so
            // a blurry/occluded reference never sticks permanently.
            self.ref_state = Some(RefState {
                features,
                transposed,
                src_width,
                src_height,
                capture_ns,
                effect_generation,
                mask: valid_cur_mask.map(SimMaskRef::to_owned),
            });
            return MotionStepOutput {
                frame_id,
                prev_capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                inliers: 0,
                region_matches,
                emitted: false,
                ..Default::default()
            };
        };

        let du = tx_px / w_f;
        let dv = ty_px / h_f;
        if !du.is_finite() || !dv.is_finite() || du.hypot(dv) > MOTION_MAX_STEP_UV {
            self.ref_state = Some(RefState {
                features,
                transposed,
                src_width,
                src_height,
                capture_ns,
                effect_generation,
                mask: valid_cur_mask.map(SimMaskRef::to_owned),
            });
            return MotionStepOutput {
                frame_id,
                prev_capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                inliers: inlier_count as u32,
                region_matches,
                emitted: false,
                ..Default::default()
            };
        }

        let rms_norm = rms_inlier_px / min_dim;
        let trans_norm = tx_px.hypot(ty_px) / min_dim;

        // Slow-movement accumulation: if movement is below the dead-band, KEEP the earlier
        // reference frame (within MOTION_MAX_GAP_S) so slow steady motion adds up over multiple
        // frames while still-scene jitter stays strictly zero.
        if rms_norm < MOTION_DEADBAND_NORM && trans_norm < MOTION_DEADBAND_NORM {
            return MotionStepOutput {
                frame_id,
                prev_capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                inliers: inlier_count as u32,
                region_matches,
                emitted: false,
                ..Default::default()
            };
        }

        // Advance reference frame whenever movement exceeded dead-band (including pure centered
        // rotation/zoom where RMS > dead-band but net translation ~ 0).
        self.ref_state = Some(RefState {
            features,
            transposed,
            src_width,
            src_height,
            capture_ns,
            effect_generation,
            mask: valid_cur_mask.map(SimMaskRef::to_owned),
        });

        if trans_norm < MOTION_DEADBAND_NORM {
            return MotionStepOutput {
                frame_id,
                prev_capture_ns,
                capture_ns,
                effect_generation,
                track_id: self.track_id,
                motion_seq: self.motion_seq,
                cum_du: self.cum_du,
                cum_dv: self.cum_dv,
                inliers: inlier_count as u32,
                region_matches,
                emitted: false,
                ..Default::default()
            };
        }

        self.motion_seq = self.motion_seq.saturating_add(1);
        self.cum_du += du;
        self.cum_dv += dv;
        MotionStepOutput {
            frame_id,
            prev_capture_ns,
            capture_ns,
            effect_generation,
            track_id: self.track_id,
            motion_seq: self.motion_seq,
            step_du: du as f32,
            step_dv: dv as f32,
            cum_du: self.cum_du,
            cum_dv: self.cum_dv,
            inliers: inlier_count as u32,
            region_matches,
            emitted: true,
        }
    }
}

/// Deterministic similarity-weighted consensus translation fit in isotropic source pixels.
/// Returns `Some((tx_px, ty_px, inlier_count, rms_inlier_px))` when at least
/// `MOTION_MIN_INLIERS` matches agree within `tol_px`, else `None`.
pub fn fit_robust_translation_px(deltas: &[(f64, f64, f64)], tol_px: f64) -> Option<(f64, f64, usize, f64)> {
    fit_robust_translation_px_weighted(deltas, tol_px, 0.0)
}

/// Same as [`fit_robust_translation_px`], optionally requiring the winning consensus group to
/// hold at least `min_weight_share` of total in-region match weight.
pub fn fit_robust_translation_px_weighted(
    deltas: &[(f64, f64, f64)],
    tol_px: f64,
    min_weight_share: f64,
) -> Option<(f64, f64, usize, f64)> {
    if deltas.len() < MOTION_MIN_INLIERS {
        return None;
    }
    let total_weight: f64 = deltas.iter().map(|&(_, _, w)| w).sum();
    let tol2 = tol_px * tol_px;
    let max_cands = 96usize;
    let stride = (deltas.len() / max_cands).max(1);

    let mut best_weight = 0.0f64;
    let mut best_count = 0usize;
    let mut best_err = f64::INFINITY;
    let mut best_idx = 0usize;

    for i in (0..deltas.len()).step_by(stride) {
        let (cx, cy, _) = deltas[i];
        let mut w_sum = 0.0f64;
        let mut count = 0usize;
        let mut err = 0.0f64;
        for &(dx, dy, w) in deltas {
            let ex = dx - cx;
            let ey = dy - cy;
            let d2 = ex * ex + ey * ey;
            if d2 <= tol2 {
                w_sum += w;
                count += 1;
                err += w * d2;
            }
        }
        if count >= MOTION_MIN_INLIERS
            && (w_sum > best_weight + 1e-9 || ((w_sum - best_weight).abs() <= 1e-9 && err < best_err))
        {
            best_weight = w_sum;
            best_count = count;
            best_err = err;
            best_idx = i;
        }
    }

    if best_count < MOTION_MIN_INLIERS {
        return None;
    }
    if min_weight_share > 0.0 && total_weight > 0.0 && best_weight < min_weight_share * total_weight {
        return None;
    }

    let (cx, cy, _) = deltas[best_idx];
    let mut inlier_x = Vec::with_capacity(best_count);
    let mut inlier_y = Vec::with_capacity(best_count);
    let mut sum_sq = 0.0f64;
    for &(dx, dy, _) in deltas {
        let ex = dx - cx;
        let ey = dy - cy;
        if ex * ex + ey * ey <= tol2 {
            inlier_x.push(dx);
            inlier_y.push(dy);
            sum_sq += dx * dx + dy * dy;
        }
    }
    inlier_x.sort_by(|a, b| a.total_cmp(b));
    inlier_y.sort_by(|a, b| a.total_cmp(b));
    let tx = median_sorted(&inlier_x);
    let ty = median_sorted(&inlier_y);
    let rms = (sum_sq / inlier_x.len() as f64).sqrt();
    Some((tx, ty, inlier_x.len(), rms))
}

fn median_sorted(s: &[f64]) -> f64 {
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barz_track::Point;

    fn make_features(pts_uv: &[(f64, f64)], transposed: bool, id_offset: usize) -> Features {
        let channels = 64usize;
        let mut points = Vec::with_capacity(pts_uv.len());
        let mut descriptors = vec![0.0f64; pts_uv.len() * channels];
        for (idx, &(u, v)) in pts_uv.iter().enumerate() {
            let (nx, ny) = if transposed {
                (
                    v * (LIFTFEAT_NET_WIDTH - 1) as f64,
                    u * (LIFTFEAT_NET_HEIGHT - 1) as f64,
                )
            } else {
                (
                    u * (LIFTFEAT_NET_WIDTH - 1) as f64,
                    v * (LIFTFEAT_NET_HEIGHT - 1) as f64,
                )
            };
            points.push(Point { x: nx, y: ny });
            // Assign an orthogonal unit descriptor per unique point ID so mutual NN matching
            // pairs each point deterministically.
            let slot = (idx + id_offset) % channels;
            descriptors[idx * channels + slot] = 1.0;
        }
        Features::from_points(points, descriptors, channels)
    }

    fn make_rect_mask(w: usize, h: usize, u0: f64, v0: f64, u1: f64, v1: f64) -> Vec<u8> {
        let mut g = vec![0u8; w * h];
        for py in 0..h {
            let v = (py as f64 + 0.5) / h as f64;
            for px in 0..w {
                let u = (px as f64 + 0.5) / w as f64;
                if u >= u0 && u <= u1 && v >= v0 && v <= v1 {
                    g[py * w + px] = 240;
                }
            }
        }
        g
    }

    #[test]
    fn rejects_counter_moving_background_and_outliers() {
        let mut tracker = MotionTracker::new();
        // 10 in-region points (u in [0.40, 0.55], v in [0.40, 0.55]) shifting +0.05 in u,
        // plus 20 background points (u in [0.05, 0.25]) shifting -0.06 in u,
        // plus 2 gross outlier points inside the region shifting -0.09 in v.
        let mut pts0 = Vec::new();
        let mut pts1 = Vec::new();
        for i in 0..10 {
            let u = 0.42 + (i % 5) as f64 * 0.025;
            let v = 0.42 + (i / 5) as f64 * 0.06;
            pts0.push((u, v));
            pts1.push((u + 0.05, v));
        }
        for i in 0..20 {
            let u = 0.08 + (i % 5) as f64 * 0.03;
            let v = 0.10 + (i / 5) as f64 * 0.15;
            pts0.push((u, v));
            pts1.push((u - 0.06, v));
        }
        for i in 0..2 {
            let u = 0.44 + i as f64 * 0.04;
            let v = 0.48;
            pts0.push((u, v));
            pts1.push((u, v - 0.09));
        }

        let mask0_data = make_rect_mask(43, 24, 0.38, 0.38, 0.58, 0.58);
        let mask1_data = make_rect_mask(43, 24, 0.43, 0.38, 0.63, 0.58);
        let m0 = SimMaskRef {
            width_patches: 43,
            height_patches: 24,
            capture_ns: 100_000_000,
            effect_generation: 1,
            similarity: &mask0_data,
        };
        let m1 = SimMaskRef {
            width_patches: 43,
            height_patches: 24,
            capture_ns: 133_333_333,
            effect_generation: 1,
            similarity: &mask1_data,
        };

        let out0 = tracker.update(
            1,
            100_000_000,
            1280,
            720,
            1,
            make_features(&pts0, false, 0),
            None,
            Some(m0),
        );
        assert!(!out0.emitted);
        let out1 = tracker.update(
            2,
            133_333_333,
            1280,
            720,
            1,
            make_features(&pts1, false, 0),
            Some(m0),
            Some(m1),
        );
        assert!(out1.emitted);
        assert_eq!(out1.inliers, 10);
        assert!((out1.step_du - 0.05).abs() < 1e-3, "got du={}", out1.step_du);
        assert!(out1.step_dv.abs() < 1e-3, "got dv={}", out1.step_dv);
    }

    #[test]
    fn narrow_fast_patch_tracks_when_overlay_is_one_frame_behind() {
        let mut tracker = MotionTracker::new();
        // Narrow patch [0.30, 0.36] shifts +0.08 to [0.38, 0.44] (zero overlap with old mask!),
        // while background moves -0.05 and DINOv3 overlay is still 1 frame behind (m0 only).
        let mut pts0 = Vec::new();
        let mut pts1 = Vec::new();
        for i in 0..8 {
            let u = 0.31 + (i % 4) as f64 * 0.012;
            let v = 0.44 + (i / 4) as f64 * 0.06;
            pts0.push((u, v));
            pts1.push((u + 0.08, v));
        }
        for i in 0..16 {
            let u = 0.65 + (i % 4) as f64 * 0.05;
            let v = 0.20 + (i / 4) as f64 * 0.15;
            pts0.push((u, v));
            pts1.push((u - 0.05, v));
        }
        let mask0_data = make_rect_mask(43, 24, 0.29, 0.40, 0.37, 0.56);
        let m0 = SimMaskRef {
            width_patches: 43,
            height_patches: 24,
            capture_ns: 100_000_000,
            effect_generation: 2,
            similarity: &mask0_data,
        };
        let _ = tracker.update(
            1,
            100_000_000,
            1280,
            720,
            2,
            make_features(&pts0, false, 0),
            None,
            Some(m0),
        );
        // Frame 2 arrives 33 ms later while newest DINOv3 overlay is still m0 (from 100 ms)!
        let out1 = tracker.update(
            2,
            133_333_333,
            1280,
            720,
            2,
            make_features(&pts1, false, 0),
            Some(m0),
            Some(m0),
        );
        assert!(
            out1.emitted,
            "narrow patch must not be stranded when overlay lags 1 frame"
        );
        assert!((out1.step_du - 0.08).abs() < 1e-3, "got du={}", out1.step_du);
    }

    #[test]
    fn slow_steady_motion_accumulates_while_still_jitter_stays_zero() {
        let mut tracker = MotionTracker::new();
        let base: Vec<(f64, f64)> = (0..10)
            .map(|i| (0.40 + (i % 5) as f64 * 0.03, 0.40 + (i / 5) as f64 * 0.05))
            .collect();
        let mask_data = make_rect_mask(43, 24, 0.35, 0.35, 0.65, 0.65);

        // 1. Still random jitter well below dead-band -> strictly zero cumulative displacement.
        let mut t = 100_000_000u64;
        for step in 0..8 {
            let jitter = if step % 2 == 0 { 0.0004 } else { -0.0004 };
            let pts: Vec<(f64, f64)> = base.iter().map(|&(u, v)| (u + jitter, v - jitter)).collect();
            let m = SimMaskRef {
                width_patches: 43,
                height_patches: 24,
                capture_ns: t,
                effect_generation: 1,
                similarity: &mask_data,
            };
            let out = tracker.update(
                step + 1,
                t,
                1280,
                720,
                1,
                make_features(&pts, false, 0),
                Some(m),
                Some(m),
            );
            assert!(!out.emitted, "still jitter must not emit at step {step}");
            t += 33_333_333;
        }
        assert_eq!(tracker.cumulative(), (0, 0.0, 0.0));

        // 2. Slow steady movement: +0.0007 UV per frame (~0.9 px on 1280 px, below dead-band each
        //    frame) over 6 frames = +0.0042 UV total -> reference frame is held so movement adds
        //    up and emits!
        tracker.reset();
        t = 500_000_000;
        let mut total_emitted = 0.0f64;
        for step in 0..7 {
            let shift = step as f64 * 0.0007;
            let pts: Vec<(f64, f64)> = base.iter().map(|&(u, v)| (u + shift, v)).collect();
            let m = SimMaskRef {
                width_patches: 43,
                height_patches: 24,
                capture_ns: t,
                effect_generation: 3,
                similarity: &mask_data,
            };
            let out = tracker.update(
                step + 1,
                t,
                1280,
                720,
                3,
                make_features(&pts, false, 0),
                Some(m),
                Some(m),
            );
            if out.emitted {
                total_emitted += out.step_du as f64;
            }
            t += 33_333_333;
        }
        assert!(
            (total_emitted - 0.0042).abs() < 0.001,
            "slow steady motion was swallowed by dead-band: total_emitted={total_emitted}"
        );
    }

    #[test]
    fn pure_centered_rotation_and_zoom_cause_no_false_drift_landscape_and_portrait() {
        for (w, h) in [(1280usize, 720usize), (720usize, 1280usize)] {
            let transposed = h > w;
            let mut tracker = MotionTracker::new();
            // Symmetric ring of 12 points around (0.5, 0.5) in isotropic pixel space.
            let r_px = 60.0f64;
            let mut pts_base = Vec::new();
            let mut pts_rot = Vec::new();
            let mut pts_zoom = Vec::new();
            let theta = 8.0f64.to_radians();
            for i in 0..12 {
                let a = (i as f64) * std::f64::consts::TAU / 12.0;
                let dx = r_px * a.cos();
                let dy = r_px * a.sin();
                pts_base.push((0.5 + dx / w as f64, 0.5 + dy / h as f64));
                let rx = dx * theta.cos() - dy * theta.sin();
                let ry = dx * theta.sin() + dy * theta.cos();
                pts_rot.push((0.5 + rx / w as f64, 0.5 + ry / h as f64));
                pts_zoom.push((0.5 + dx * 1.06 / w as f64, 0.5 + dy * 1.06 / h as f64));
            }
            let mask_data = make_rect_mask(32, 32, 0.25, 0.25, 0.75, 0.75);
            let m0 = SimMaskRef {
                width_patches: 32,
                height_patches: 32,
                capture_ns: 100_000_000,
                effect_generation: 1,
                similarity: &mask_data,
            };
            let m1 = SimMaskRef {
                capture_ns: 133_333_333,
                ..m0
            };
            let m2 = SimMaskRef {
                capture_ns: 166_666_666,
                ..m0
            };
            let _ = tracker.update(
                1,
                100_000_000,
                w,
                h,
                1,
                make_features(&pts_base, transposed, 0),
                None,
                Some(m0),
            );
            let out_rot = tracker.update(
                2,
                133_333_333,
                w,
                h,
                1,
                make_features(&pts_rot, transposed, 0),
                Some(m0),
                Some(m1),
            );
            assert!(
                out_rot.step_du.abs() < 1e-3 && out_rot.step_dv.abs() < 1e-3,
                "pure rotation ({w}x{h}) caused drift ({}, {})",
                out_rot.step_du,
                out_rot.step_dv
            );
            let out_zoom = tracker.update(
                3,
                166_666_666,
                w,
                h,
                1,
                make_features(&pts_zoom, transposed, 0),
                Some(m1),
                Some(m2),
            );
            assert!(
                out_zoom.step_du.abs() < 1e-3 && out_zoom.step_dv.abs() < 1e-3,
                "pure zoom ({w}x{h}) caused drift ({}, {})",
                out_zoom.step_du,
                out_zoom.step_dv
            );
        }
    }

    #[test]
    fn too_few_inliers_gaps_stale_masks_and_cumulative_composition() {
        let mut tracker = MotionTracker::new();
        let mask_data = make_rect_mask(43, 24, 0.30, 0.30, 0.70, 0.70);
        let mk_mask = |t: u64, effect_gen: u64| SimMaskRef {
            width_patches: 43,
            height_patches: 24,
            capture_ns: t,
            effect_generation: effect_gen,
            similarity: &mask_data,
        };

        // Only 4 matches (< MOTION_MIN_INLIERS = 6) -> zero.
        let pts4_a: Vec<(f64, f64)> = (0..4).map(|i| (0.40 + i as f64 * 0.03, 0.50)).collect();
        let pts4_b: Vec<(f64, f64)> = pts4_a.iter().map(|&(u, v)| (u + 0.04, v)).collect();
        let _ = tracker.update(
            1,
            100_000_000,
            1280,
            720,
            1,
            make_features(&pts4_a, false, 0),
            None,
            Some(mk_mask(100_000_000, 1)),
        );
        let out_few = tracker.update(
            2,
            133_000_000,
            1280,
            720,
            1,
            make_features(&pts4_b, false, 0),
            Some(mk_mask(100_000_000, 1)),
            Some(mk_mask(133_000_000, 1)),
        );
        assert!(!out_few.emitted);

        // Cumulative composition across frames 10 -> 11 -> 12 (+0.03 then +0.04 = +0.07 total).
        let pts8: Vec<(f64, f64)> = (0..8)
            .map(|i| (0.40 + (i % 4) as f64 * 0.03, 0.45 + (i / 4) as f64 * 0.05))
            .collect();
        let pts8_11: Vec<(f64, f64)> = pts8.iter().map(|&(u, v)| (u + 0.03, v)).collect();
        let pts8_12: Vec<(f64, f64)> = pts8.iter().map(|&(u, v)| (u + 0.07, v + 0.02)).collect();
        let _ = tracker.update(
            10,
            200_000_000,
            1280,
            720,
            2,
            make_features(&pts8, false, 0),
            None,
            Some(mk_mask(200_000_000, 2)),
        );
        let o11 = tracker.update(
            11,
            233_000_000,
            1280,
            720,
            2,
            make_features(&pts8_11, false, 0),
            Some(mk_mask(200_000_000, 2)),
            Some(mk_mask(233_000_000, 2)),
        );
        let o12 = tracker.update(
            12,
            266_000_000,
            1280,
            720,
            2,
            make_features(&pts8_12, false, 0),
            Some(mk_mask(233_000_000, 2)),
            Some(mk_mask(266_000_000, 2)),
        );
        assert!(o11.emitted && o12.emitted);
        assert_eq!(o12.motion_seq, 2);
        assert!((o12.cum_du - 0.07).abs() < 1e-3 && (o12.cum_dv - 0.02).abs() < 1e-3);

        // Gap > 250 ms starts a new discontinuity track (`track_id` bumped, `motion_seq = 0`,
        // `cum_du = 0.0`) so a missed pre-gap +0.05 step is never merged with a post-gap +0.01
        // step on the renderer.
        let track_before_gap = o12.track_id;
        let pts8_13: Vec<(f64, f64)> = pts8_12.iter().map(|&(u, v)| (u + 0.05, v)).collect();
        let o13 = tracker.update(
            13,
            600_000_000,
            1280,
            720,
            2,
            make_features(&pts8_13, false, 0),
            Some(mk_mask(266_000_000, 2)),
            Some(mk_mask(600_000_000, 2)),
        );
        assert!(!o13.emitted);
        assert!(o13.track_id > track_before_gap);
        assert_eq!(o13.motion_seq, 0);
        assert_eq!(o13.cum_du, 0.0);
        assert_eq!(o13.cum_dv, 0.0);

        // Fresh +0.01 step after the 300 ms gap emits ONLY +0.01 on the new track!
        let pts8_14: Vec<(f64, f64)> = pts8_13.iter().map(|&(u, v)| (u + 0.01, v)).collect();
        let o14 = tracker.update(
            14,
            633_000_000,
            1280,
            720,
            2,
            make_features(&pts8_14, false, 0),
            Some(mk_mask(600_000_000, 2)),
            Some(mk_mask(633_000_000, 2)),
        );
        assert!(o14.emitted);
        assert_eq!(o14.track_id, o13.track_id);
        assert_eq!(o14.motion_seq, 1);
        assert!((o14.cum_du - 0.01).abs() < 1e-3 && o14.cum_dv.abs() < 1e-3);

        // Stale mask (> 250 ms skew) emits zero.
        let _ = tracker.update(
            20,
            900_000_000,
            1280,
            720,
            3,
            make_features(&pts8, false, 0),
            None,
            Some(mk_mask(100_000_000, 3)),
        );
        let o21 = tracker.update(
            21,
            933_000_000,
            1280,
            720,
            3,
            make_features(&pts8_11, false, 0),
            Some(mk_mask(100_000_000, 3)),
            Some(mk_mask(100_000_000, 3)),
        );
        assert!(!o21.emitted);
        assert_eq!(o21.motion_seq, 0);
    }
}
