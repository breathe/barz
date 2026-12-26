//! LiftFeat-driven fine-detail attraction field for mirror particles (`apps/mirror/core`).
//!
//! Pure-Rust [`DetailFieldSmoother`] compiles and tests on every platform with zero LiteRT or
//! MLX dependencies. Given an `8×8`-pooled LiftFeat keypoint heatmap in source-image
//! orientation (`80×60` landscape, `60×80` portrait), it applies:
//! 1. spatial `3×3` Gaussian blur,
//! 2. capture-time-based motion-adaptive exponential smoothing (`tau_still = 0.11 s` down to
//!    `tau_move = 0.020 s` as local change exceeds the sensor-noise band `0.08..0.35 * p95`)
//!    with automatic state reset on capture gaps (`> 0.25 s`), size/orientation changes, or
//!    explicit `reset()`,
//! 3. smooth border taper (`0` over the outer border margin) so picture/letterbox edges never
//!    pull particles outward, and
//! 4. aspect-ratio-isotropic central-difference gradients converted back into source-image UV
//!    pull vectors `(du, dv)` bounded strictly in `[-1, 1]`.
//!
//! On macOS, [`LiftFeatDetailEngine`] wraps `barz_track::liftfeat::LiftFeat` (LiteRT Metal GPU
//! FP32) using `pooled_heatmap` so keypoint NMS and descriptor extraction are skipped.

#[cfg(target_os = "macos")]
use crate::motion::{MotionStepOutput, MotionTracker, SimMaskRef};
#[cfg(target_os = "macos")]
use barz_track::liftfeat::{Lie, LiftFeat};
#[cfg(target_os = "macos")]
use std::path::Path;
#[cfg(target_os = "macos")]
use std::time::Instant;

/// Exponential smoothing time constant (seconds) on still / low-change regions.
pub const DETAIL_TAU_STILL_S: f32 = 0.11;
/// Exponential smoothing time constant (seconds) when local detail peaks move rapidly.
pub const DETAIL_TAU_MOVE_S: f32 = 0.020;
/// Normalized change band (`|cur - prev| / p95`) transitioning from still to moving `tau`.
pub const DETAIL_ADAPT_LOW: f32 = 0.08;
pub const DETAIL_ADAPT_HIGH: f32 = 0.35;
/// Capture gap (seconds) above which temporal smoothing resets to the fresh frame.
pub const DETAIL_MAX_GAP_S: f64 = 0.25;
/// Soft-saturation scale for dimensionless pixel-isotropic gradients.
const GRAD_SAT_SCALE: f32 = 4.0;

/// Borrowed output of one processed detail field, aligned to source-image UV `[0, 1]^2`.
#[derive(Debug, Clone, Copy)]
pub struct DetailFieldRef<'a> {
    pub frame_id: u64,
    pub capture_ns: u64,
    pub src_width: usize,
    pub src_height: usize,
    pub field_w: usize,
    pub field_h: usize,
    pub model_ms: f64,
    /// Interleaved `(du, dv)` UV-space pull vectors (`field_w * field_h * 2` floats).
    pub grad_xy: &'a [f32],
}

/// Platform-independent spatial+temporal smoother and aspect-corrected UV gradient builder.
#[derive(Debug, Default)]
pub struct DetailFieldSmoother {
    ema: Vec<f32>,
    blurred: Vec<f32>,
    grad_xy: Vec<f32>,
    field_w: usize,
    field_h: usize,
    src_width: usize,
    src_height: usize,
    last_capture_ns: Option<u64>,
    reset_count: u64,
}

impl DetailFieldSmoother {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets all temporal smoothing state (call on camera switch, rotation, toggle off/on,
    /// or selection clear).
    pub fn reset(&mut self) {
        self.ema.clear();
        self.last_capture_ns = None;
        self.field_w = 0;
        self.field_h = 0;
        self.src_width = 0;
        self.src_height = 0;
        self.reset_count = self.reset_count.saturating_add(1);
    }

    pub fn reset_count(&self) -> u64 {
        self.reset_count
    }

    pub fn smoothed_heatmap(&self) -> &[f32] {
        &self.ema
    }

    /// Updates temporal smoothing with `pooled` (`field_w * field_h` floats in source-image
    /// orientation) captured at monotonic `capture_ns` for an image of `src_width × src_height`
    /// pixels, and returns the resulting interleaved `(du, dv)` UV gradient slice.
    pub fn update(
        &mut self,
        pooled: &[f32],
        field_w: usize,
        field_h: usize,
        src_width: usize,
        src_height: usize,
        capture_ns: u64,
    ) -> Result<&[f32], String> {
        if field_w < 3 || field_h < 3 || src_width == 0 || src_height == 0 {
            return Err(format!(
                "invalid detail field dimensions field={field_w}x{field_h} src={src_width}x{src_height}"
            ));
        }
        if pooled.len() != field_w * field_h {
            return Err(format!(
                "pooled heatmap length {} does not match {field_w}x{field_h}",
                pooled.len()
            ));
        }

        blur_3x3_into(pooled, field_w, field_h, &mut self.blurred);

        let geometry_changed = self.ema.len() != pooled.len()
            || self.field_w != field_w
            || self.field_h != field_h
            || self.src_width != src_width
            || self.src_height != src_height;
        let dt_opt = self.last_capture_ns.and_then(|prev| {
            if capture_ns <= prev {
                None
            } else {
                let dt = (capture_ns - prev) as f64 * 1e-9;
                (dt <= DETAIL_MAX_GAP_S).then_some(dt as f32)
            }
        });

        if geometry_changed || dt_opt.is_none() {
            self.ema.clear();
            self.ema.extend_from_slice(&self.blurred);
            if !geometry_changed || self.last_capture_ns.is_some() {
                self.reset_count = self.reset_count.saturating_add(1);
            }
        } else if let Some(dt) = dt_opt {
            let p95 = percentile_95(&self.blurred).max(1e-4);
            let inv_band = 1.0 / (DETAIL_ADAPT_HIGH - DETAIL_ADAPT_LOW);
            for (prev, &cur) in self.ema.iter_mut().zip(self.blurred.iter()) {
                let rel = (cur - *prev).abs() / p95;
                let t = ((rel - DETAIL_ADAPT_LOW) * inv_band).clamp(0.0, 1.0);
                let mv = t * t * (3.0 - 2.0 * t);
                let tau = DETAIL_TAU_STILL_S + (DETAIL_TAU_MOVE_S - DETAIL_TAU_STILL_S) * mv;
                let alpha = 1.0 - (-dt / tau).exp();
                *prev = alpha * cur + (1.0 - alpha) * *prev;
            }
        }

        self.field_w = field_w;
        self.field_h = field_h;
        self.src_width = src_width;
        self.src_height = src_height;
        self.last_capture_ns = Some(capture_ns);

        self.compute_uv_gradients();
        Ok(&self.grad_xy)
    }

    fn compute_uv_gradients(&mut self) {
        let fw = self.field_w;
        let fh = self.field_h;
        self.grad_xy.resize(fw * fh * 2, 0.0);

        // Estimate signal scale strictly from interior cells so edge artifacts cannot inflate it.
        let p95 = interior_percentile_95(&self.ema, fw, fh);
        if !p95.is_finite() || p95 < 1e-5 {
            self.grad_xy.fill(0.0);
            return;
        }

        let w_px = self.src_width as f32;
        let h_px = self.src_height as f32;
        let ref_dim = w_px.min(h_px);
        let scale_x_px = (fw as f32 * ref_dim) / w_px;
        let scale_y_px = (fh as f32 * ref_dim) / h_px;
        let uv_scale_x = ref_dim / w_px;
        let uv_scale_y = ref_dim / h_px;
        let inv_2p95 = 0.5 / p95;

        for y in 0..fh {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(fh - 1);
            let edge_y = y.min(fh - 1 - y) as f32;
            for x in 0..fw {
                let edge_x = x.min(fw - 1 - x) as f32;
                let edge = edge_x.min(edge_y);
                // Strictly 0.0 over the outer 3 cells (edge <= 2, ~3.75% margin), smoothly
                // reaching 1.0 by cell 6. Prevents LiftFeat's border convolutions or picture
                // edges from attracting particles toward the edge of the frame.
                let t_edge = ((edge - 2.5) / 3.0).clamp(0.0, 1.0);
                let w_border = t_edge * t_edge * (3.0 - 2.0 * t_edge);
                let out_idx = (y * fw + x) * 2;
                if w_border <= 0.0 {
                    self.grad_xy[out_idx] = 0.0;
                    self.grad_xy[out_idx + 1] = 0.0;
                    continue;
                }

                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(fw - 1);
                let dx = self.ema[y * fw + xp] - self.ema[y * fw + xm];
                let dy = self.ema[yp * fw + x] - self.ema[ym * fw + x];

                // Dimensionless pixel-space gradient so diagonal ridges pull perpendicular to the
                // ridge on screen regardless of aspect ratio (16:9, 4:3, portrait 9:16).
                let gx_px = dx * inv_2p95 * scale_x_px;
                let gy_px = dy * inv_2p95 * scale_y_px;
                let mag = (gx_px * gx_px + gy_px * gy_px).sqrt();
                if mag > 1e-6 && mag.is_finite() {
                    let sat = (mag / (mag + GRAD_SAT_SCALE)) * w_border;
                    let dir_x_px = (gx_px / mag) * sat;
                    let dir_y_px = (gy_px / mag) * sat;
                    self.grad_xy[out_idx] = (dir_x_px * uv_scale_x).clamp(-1.0, 1.0);
                    self.grad_xy[out_idx + 1] = (dir_y_px * uv_scale_y).clamp(-1.0, 1.0);
                } else {
                    self.grad_xy[out_idx] = 0.0;
                    self.grad_xy[out_idx + 1] = 0.0;
                }
            }
        }
    }
}

fn blur_3x3_into(src: &[f32], w: usize, h: usize, dst: &mut Vec<f32>) {
    dst.resize(w * h, 0.0);
    // Clamp the outer 2 cells (where LiftFeat's zero-padded convolutions can create artificial
    // edge responses) to the nearest interior cell before blurring, so border spikes neither
    // bleed inward nor create an artificial cliff when an object sits near the edge.
    let bx = if w > 4 { 2 } else { 0 };
    let by = if h > 4 { 2 } else { 0 };
    let sample = |x: usize, y: usize| -> f32 {
        let cx = x.clamp(bx, w - 1 - bx);
        let cy = y.clamp(by, h - 1 - by);
        src[cy * w + cx]
    };
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let s = sample(xm, ym)
                + 2.0 * sample(x, ym)
                + sample(xp, ym)
                + 2.0 * sample(xm, y)
                + 4.0 * sample(x, y)
                + 2.0 * sample(xp, y)
                + sample(xm, yp)
                + 2.0 * sample(x, yp)
                + sample(xp, yp);
            dst[y * w + x] = s * (1.0 / 16.0);
        }
    }
}

fn percentile_95(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s: Vec<f32> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if s.is_empty() {
        return 0.0;
    }
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f32 * 0.95) as usize).min(s.len() - 1);
    s[idx]
}

fn interior_percentile_95(vals: &[f32], w: usize, h: usize) -> f32 {
    let mx = if w > 6 { 3 } else { 0 };
    let my = if h > 6 { 3 } else { 0 };
    let mut s = Vec::with_capacity((w - 2 * mx) * (h - 2 * my));
    for y in my..(h - my) {
        for x in mx..(w - mx) {
            let v = vals[y * w + x];
            if v.is_finite() {
                s.push(v);
            }
        }
    }
    if s.is_empty() {
        return 0.0;
    }
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f32 * 0.95) as usize).min(s.len() - 1);
    s[idx]
}

#[cfg(target_os = "macos")]
#[derive(Debug)]
struct PendingMotionRaw {
    frame_id: u64,
    capture_ns: u64,
    src_width: usize,
    src_height: usize,
    heat: Vec<f32>,
    grid: Vec<f32>,
}

/// Dedicated macOS LiftFeat worker state feeding both Detail and Motion from one LiftFeat pass
/// per frame (single-threaded per handle).
#[cfg(target_os = "macos")]
#[derive(Debug)]
pub struct LiftFeatDetailEngine {
    lf: LiftFeat,
    smoother: DetailFieldSmoother,
    motion: MotionTracker,
    pending_motion: Option<PendingMotionRaw>,
}

#[cfg(target_os = "macos")]
impl LiftFeatDetailEngine {
    /// Loads the converted `liftfeat_480x640.tflite` model on LiteRT Metal GPU (FP32).
    pub fn open(model_path: &Path) -> Result<Self, String> {
        let lf = LiftFeat::load(model_path, true)?;
        Ok(Self {
            lf,
            smoother: DetailFieldSmoother::new(),
            motion: MotionTracker::new(),
            pending_motion: None,
        })
    }

    /// Resets both Detail smoothing and Motion tracking state (call on disable/re-enable,
    /// camera switch, rotation, or stop).
    pub fn reset(&mut self) {
        self.smoother.reset();
        self.motion.reset();
        self.pending_motion = None;
    }

    /// Resets only Detail smoothing state (leaves Motion untouched).
    pub fn reset_detail(&mut self) {
        self.smoother.reset();
    }

    /// Resets only Motion tracking & cumulative displacement state (call on Motion `0 -> on`
    /// while Detail keeps the worker alive).
    pub fn reset_motion(&mut self) {
        self.motion.reset();
        self.pending_motion = None;
    }

    /// Configures an optional minimum inlier weight share for Motion consensus (benchmarking).
    pub fn set_motion_min_weight_share(&mut self, share: f64) {
        self.motion.set_min_weight_share(share);
    }

    /// Runs LiftFeat **once** on `rgb` (`width × height`):
    /// - When `want_detail` is `true`, updates the capture-time-smoothed Detail UV gradient
    ///   field immediately and returns it so the caller can publish Detail BEFORE running
    ///   Motion matching.
    /// - When `want_motion` is `true`, retains the raw `(heat, grid)` tensors from this same
    ///   inference pass for the immediately following [`Self::compute_motion`] call.
    /// - When `want_detail == true && want_motion == false`, skips `Features::of` and raw-tensor
    ///   copies completely (identical fast path to Detail-only).
    #[allow(clippy::too_many_arguments)]
    pub fn step_frame(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        src_width: usize,
        src_height: usize,
        frame_id: u64,
        capture_ns: u64,
        want_detail: bool,
        want_motion: bool,
    ) -> Result<(Option<DetailFieldRef<'_>>, f64), String> {
        self.pending_motion = None;
        let lie = Lie::of(width, height);
        let raw = self
            .lf
            .run_for_mirror(rgb, width, height, lie, want_detail, want_motion)?;
        let model_ms = raw.network_ms;
        if let Some((heat, grid)) = raw.raw_for_features {
            self.pending_motion = Some(PendingMotionRaw {
                frame_id,
                capture_ns,
                src_width,
                src_height,
                heat,
                grid,
            });
        }
        let detail = if let Some((pooled, field_w, field_h)) = raw.pooled_heatmap {
            let grad_xy = self
                .smoother
                .update(&pooled, field_w, field_h, src_width, src_height, capture_ns)?;
            Some(DetailFieldRef {
                frame_id,
                capture_ns,
                src_width,
                src_height,
                field_w,
                field_h,
                model_ms,
                grad_xy,
            })
        } else {
            None
        };
        Ok((detail, model_ms))
    }

    /// Runs `Features::of` and consecutive-frame in-region [`MotionTracker`] matching on the
    /// raw outputs stashed by the preceding [`Self::step_frame`] call (zero second GPU pass).
    /// Returns `(output, motion_cpu_ms)`.
    pub fn compute_motion(
        &mut self,
        effect_generation: u64,
        prev_mask: Option<SimMaskRef<'_>>,
        cur_mask: Option<SimMaskRef<'_>>,
    ) -> Result<(MotionStepOutput, f64), String> {
        let Some(pending) = self.pending_motion.take() else {
            return Err("compute_motion called without pending LiftFeat frame".into());
        };
        let t0 = Instant::now();
        let features = self.lf.features_from_raw(&pending.heat, &pending.grid);
        let out = self.motion.update(
            pending.frame_id,
            pending.capture_ns,
            pending.src_width,
            pending.src_height,
            effect_generation,
            features,
            prev_mask,
            cur_mask,
        );
        let motion_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((out, motion_ms))
    }

    /// Convenience Detail-only wrapper (identical to `step_frame(..., want_detail=true, want_motion=false)`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_rgb(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        src_width: usize,
        src_height: usize,
        frame_id: u64,
        capture_ns: u64,
    ) -> Result<DetailFieldRef<'_>, String> {
        let (detail, _) = self.step_frame(
            rgb, width, height, src_width, src_height, frame_id, capture_ns, true, false,
        )?;
        detail.ok_or_else(|| "missing detail field".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_grad(grad: &[f32], fw: usize, fh: usize, u: f32, v: f32) -> (f32, f32) {
        let x = ((u * fw as f32 - 0.5).round() as isize).clamp(0, fw as isize - 1) as usize;
        let y = ((v * fh as f32 - 0.5).round() as isize).clamp(0, fh as isize - 1) as usize;
        let i = (y * fw + x) * 2;
        (grad[i], grad[i + 1])
    }

    /// Builds a Gaussian ridge along a 45-degree pixel-space diagonal (`x_px - y_px = c`) and
    /// verifies that the resulting UV gradient maps back to an exact 45-degree perpendicular pull
    /// in screen pixel space for 16:9 landscape, 4:3 landscape, and 9:16 portrait.
    #[test]
    fn diagonal_ridge_pull_is_screen_isotropic_across_aspect_ratios_and_portrait() {
        for (src_w, src_h, fw, fh) in [
            (1280usize, 720usize, 80usize, 60usize), // 16:9 landscape
            (640, 480, 80, 60),                      // 4:3 landscape
            (720, 1280, 60, 80),                     // 9:16 portrait (un-transposed Lie)
        ] {
            let mut pooled = vec![0.0f32; fw * fh];
            let cx = src_w as f32 * 0.5;
            let cy = src_h as f32 * 0.5;
            let sigma_px = src_w.min(src_h) as f32 * 0.08;
            for y in 0..fh {
                let py = (y as f32 + 0.5) / fh as f32 * src_h as f32;
                for x in 0..fw {
                    let px = (x as f32 + 0.5) / fw as f32 * src_w as f32;
                    // Ridge along (px - cx) == (py - cy); signed distance along (+1, -1)/sqrt(2).
                    let d = ((px - cx) - (py - cy)) * std::f32::consts::FRAC_1_SQRT_2;
                    pooled[y * fw + x] = (-0.5 * (d / sigma_px).powi(2)).exp();
                }
            }
            let mut sm = DetailFieldSmoother::new();
            let grad = sm.update(&pooled, fw, fh, src_w, src_h, 1_000_000_000).unwrap();

            // Sample slightly to the lower-left of the ridge in pixel space: px = cx - 36, py = cy + 36.
            // Steepest ascent toward the ridge is (+1, -1) in screen pixels.
            let probe_u = (cx - 36.0) / src_w as f32;
            let probe_v = (cy + 36.0) / src_h as f32;
            let (du, dv) = sample_grad(grad, fw, fh, probe_u, probe_v);
            let dx_px = du * src_w as f32;
            let dy_px = dv * src_h as f32;
            assert!(
                dx_px > 0.0 && dy_px < 0.0,
                "{src_w}x{src_h}: expected (+dx, -dy) toward ridge, got ({dx_px:.3}, {dy_px:.3})"
            );
            let ratio = dx_px.abs() / dy_px.abs().max(1e-6);
            assert!(
                (ratio - 1.0).abs() < 0.15,
                "{src_w}x{src_h}: pixel pull should be ~45 deg (|dx/dy|≈1), got {ratio:.3}"
            );
        }
    }

    /// Strong contrast right on the image border / letterbox margin must produce strictly zero
    /// pull so particles are never drawn toward the picture's edge.
    #[test]
    fn border_taper_eliminates_edge_and_letterbox_pull() {
        let (fw, fh) = (80, 60);
        let mut pooled = vec![0.02f32; fw * fh];
        // Huge fake spike along top/bottom/left/right border cells (e.g. letterbox edge).
        for y in 0..fh {
            for x in 0..fw {
                if x <= 1 || x >= fw - 2 || y <= 1 || y >= fh - 2 {
                    pooled[y * fw + x] = 1.0;
                }
            }
        }
        let mut sm = DetailFieldSmoother::new();
        let grad = sm.update(&pooled, fw, fh, 1280, 720, 1_000_000_000).unwrap();
        // Outer 3 cells must be strictly zero; no cell anywhere may pull outward toward the border.
        for y in 0..fh {
            for x in 0..fw {
                let i = (y * fw + x) * 2;
                if x <= 2 || x >= fw - 3 || y <= 2 || y >= fh - 3 {
                    assert_eq!(grad[i], 0.0);
                    assert_eq!(grad[i + 1], 0.0);
                } else {
                    assert!(
                        grad[i].abs() < 1e-5 && grad[i + 1].abs() < 1e-5,
                        "cell ({x},{y}) pulled ({:.4}, {:.4}) toward border spike",
                        grad[i],
                        grad[i + 1]
                    );
                }
            }
        }
    }

    /// Capture-time smoothing must produce matching step responses at 15 Hz and 30 Hz after the
    /// same wall-clock elapsed duration, and must reset cleanly on capture gaps > 250 ms.
    #[test]
    fn capture_time_smoothing_matches_across_15_and_30_hz_and_resets_on_gap() {
        let (fw, fh) = (80, 60);
        let base = vec![0.05f32; fw * fh];
        let mut step = base.clone();
        // Small step below adaptive threshold so both run at tau_still = 0.11s.
        step[30 * fw + 40] = 0.055;

        let mut sm30 = DetailFieldSmoother::new();
        let mut sm15 = DetailFieldSmoother::new();
        sm30.update(&base, fw, fh, 640, 480, 0).unwrap();
        sm15.update(&base, fw, fh, 640, 480, 0).unwrap();

        // Advance both to t = 200 ms: 6 frames at 30 Hz (33.33 ms) vs 3 frames at 15 Hz (66.67 ms).
        for k in 1..=6u64 {
            let t_ns = k * 33_333_333;
            sm30.update(&step, fw, fh, 640, 480, t_ns).unwrap();
        }
        for k in 1..=3u64 {
            let t_ns = k * 66_666_667;
            sm15.update(&step, fw, fh, 640, 480, t_ns).unwrap();
        }
        let v30 = sm30.smoothed_heatmap()[30 * fw + 40];
        let v15 = sm15.smoothed_heatmap()[30 * fw + 40];
        assert!(
            (v30 - v15).abs() < 1e-4,
            "15 Hz ({v15:.6}) and 30 Hz ({v30:.6}) must match at equal wall-clock time"
        );

        // Now jump by 400 ms (> DETAIL_MAX_GAP_S = 0.25 s): EMA must reset immediately to the new frame.
        let mut jumped = vec![0.01f32; fw * fh];
        jumped[15 * fw + 20] = 0.9;
        let resets_before = sm30.reset_count();
        sm30.update(&jumped, fw, fh, 640, 480, 600_000_000).unwrap();
        assert_eq!(sm30.reset_count(), resets_before + 1);
        assert!(
            sm30.smoothed_heatmap()[15 * fw + 20] > 0.20,
            "after gap reset, peak must jump immediately without stale drag"
        );
    }

    /// Adaptive smoothing must track a moving ridge with tightly bounded lag (unlike fixed slow EMA).
    #[test]
    fn moving_ridge_tracks_with_small_lag_at_30hz_and_15hz() {
        let (fw, fh) = (80, 60);
        let make_ridge = |cx: f32| -> Vec<f32> {
            let mut g = vec![0.02f32; fw * fh];
            for y in 12..(fh - 12) {
                for x in 0..fw {
                    let dx = x as f32 - cx;
                    g[y * fw + x] += (-0.5 * (dx / 2.5).powi(2)).exp();
                }
            }
            g
        };

        for (rate_hz, frames) in [(30.0f64, 15usize), (15.0f64, 8usize)] {
            let mut sm = DetailFieldSmoother::new();
            let mut last_cx = 20.0f32;
            for k in 0..frames {
                let t_s = k as f64 / rate_hz;
                // Move 30 cells/sec across the frame.
                let cx = 20.0 + (30.0 * t_s) as f32;
                last_cx = cx;
                let frame = make_ridge(cx);
                sm.update(&frame, fw, fh, 640, 480, (t_s * 1e9) as u64).unwrap();
            }
            let row = &sm.smoothed_heatmap()[30 * fw..(30 * fw + fw)];
            let (peak_x, _) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            let lag_cells = (last_cx - peak_x as f32).abs();
            assert!(
                lag_cells <= 2.5,
                "{rate_hz}Hz moving ridge lag too large: peak at {peak_x}, true {last_cx:.1} (lag {lag_cells:.2} cells)"
            );
        }
    }
}
