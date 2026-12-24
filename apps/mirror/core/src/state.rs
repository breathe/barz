//! Pure-Rust mirror state, geometry, basis gating, similarity mapping, and temporal EMA.
//!
//! Compiles and tests on every platform with zero MLX or camera dependency.

use barz_track::dinov3::ProjectionBasis;

/// Target patch count per frame (~1,024 patches, preserving the camera's aspect ratio).
pub const TARGET_PATCHES: usize = 1024;

/// Default DINOv3 ViT-S/16 patch size in pixels.
pub const PATCH_SIZE: usize = 16;

/// Temporal EMA smoothing factor when the user turns smoothing on (off by default).
pub const EMA_ALPHA: f32 = 0.4;

/// Minimum patch-feature variance required to lock the semantic colour basis (skips dark or
/// uniform startup frames during camera auto-exposure).
pub const MIN_BASIS_VARIANCE: f64 = 1e-4;

/// Cosine similarity window mapped to `[0, 255]` for the click-highlight overlay.
pub const SIM_LOW: f32 = 0.45;
pub const SIM_HIGH: f32 = 0.95;

/// Center of the soft peak cosine similarity gate (`smoothstep(0.58, 0.70, peak_sim)`) below
/// which the clicked region is treated as absent so region-attracted particles disperse and
/// dim rather than settling on a weak noise peak.
pub const PARTICLE_PEAK_SIM_FLOOR: f32 = 0.62;

/// Feature-change (`1 - cos`) soft-knee window mapped to `[0, 255]` for unselected trails.
/// Values at or below `FEATURE_CHANGE_FLOOR` map strictly to `0` so live camera sensor noise
/// on a still room never shimmers.
pub const FEATURE_CHANGE_FLOOR: f32 = 0.10;
pub const FEATURE_CHANGE_HIGH: f32 = 0.45;

/// Target lookback (~100 ms, about 3 frames at 30 Hz) inside the feature ring when computing
/// unselected feature change (`1 - cos`). Comparing across ~100 ms lets ordinary slow movement
/// clear the `0.10` noise floor cleanly without lowering the floor against live sensor noise.
pub const FEATURE_CHANGE_TARGET_GAP_NS: u64 = 100_000_000;

/// Maximum capture-timestamp gap (500 ms) between consecutive frames for computing feature
/// change; longer pauses or stalled capture suppress feature change cleanly.
pub const MAX_FEATURE_CHANGE_GAP_NS: u64 = 500_000_000;

/// Aspect-preserving `(height_patches, width_patches)` grid near `target_patches` for a frame
/// of `src_height` × `src_width`. Always at least `(1, 1)`.
///
/// Examples at `target_patches = 1024`:
/// - `16:9` (`720×1280` or `1080×1920`) -> `(24, 43)` patches = `384×688` pixels (`1,032` patches)
/// - `4:3` (`480×640`) -> `(28, 37)` patches = `448×592` pixels (`1,036` patches)
/// - `1:1` (`512×512`) -> `(32, 32)` patches = `512×512` pixels (`1,024` patches)
pub fn target_grid(src_height: usize, src_width: usize, target_patches: usize) -> (usize, usize) {
    if src_height == 0 || src_width == 0 || target_patches == 0 {
        return (1, 1);
    }
    let aspect = src_width as f64 / src_height as f64;
    let target = target_patches as f64;
    let ideal_hp = (target / aspect).sqrt();
    let base_hp = (ideal_hp.round() as isize).max(1);
    let mut best = (1usize, 1usize);
    let mut best_cost = f64::INFINITY;
    for dhp in -1..=1 {
        let hp = (base_hp + dhp).max(1) as usize;
        let ideal_wp = (hp as f64 * aspect).round() as isize;
        for dwp in -1..=1 {
            let wp = (ideal_wp + dwp).max(1) as usize;
            let count_err = ((hp * wp) as f64 - target).abs() / target;
            let aspect_err = ((wp as f64 / hp as f64) - aspect).abs() / aspect;
            // Weight aspect fidelity slightly higher than exact patch count so shapes stay true.
            let cost = 2.0 * aspect_err + count_err;
            if cost < best_cost {
                best_cost = cost;
                best = (hp, wp);
            }
        }
    }
    best
}

/// Target `(height_px, width_px)` in pixels for `src_height` × `src_width`.
pub fn target_pixel_size(
    src_height: usize,
    src_width: usize,
    patch_size: usize,
    target_patches: usize,
) -> (usize, usize) {
    let (hp, wp) = target_grid(src_height, src_width, target_patches);
    (hp * patch_size, wp * patch_size)
}

/// How the source image is placed into the display view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    /// Entire image visible with optional letterbox/pillarbox bars.
    Fit,
    /// View filled completely, cropping overhanging edges symmetrically.
    Fill,
}

/// Exact mapping between display view coordinates (top-left origin) and normalized source-image
/// coordinates `(u, v)` in `[0, 1]^2`, accounting for aspect fit/fill and horizontal mirroring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayTransform {
    pub view_width: f64,
    pub view_height: f64,
    pub img_width: f64,
    pub img_height: f64,
    pub mirrored: bool,
    pub fit_mode: FitMode,
}

impl DisplayTransform {
    /// Maps a point `(x, y)` in view coordinates (top-left origin) to normalized source-image
    /// coordinates `(u, v)` in `[0, 1]^2`. Returns `None` if dimensions are invalid or if the
    /// point falls outside the displayed image (e.g. inside letterbox/pillarbox bars).
    pub fn view_to_uv(&self, x: f64, y: f64) -> Option<(f32, f32)> {
        if self.view_width <= 0.0
            || self.view_height <= 0.0
            || self.img_width <= 0.0
            || self.img_height <= 0.0
            || !x.is_finite()
            || !y.is_finite()
        {
            return None;
        }
        let sx = self.view_width / self.img_width;
        let sy = self.view_height / self.img_height;
        let scale = match self.fit_mode {
            FitMode::Fit => sx.min(sy),
            FitMode::Fill => sx.max(sy),
        };
        let drawn_w = self.img_width * scale;
        let drawn_h = self.img_height * scale;
        let origin_x = (self.view_width - drawn_w) * 0.5;
        let origin_y = (self.view_height - drawn_h) * 0.5;

        let u_disp = (x - origin_x) / drawn_w;
        let v = (y - origin_y) / drawn_h;
        if !(0.0..=1.0).contains(&u_disp) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        let u = if self.mirrored { 1.0 - u_disp } else { u_disp };
        Some((u as f32, v as f32))
    }
}

/// Maps normalized source-image coordinates `(u, v)` in `[0, 1]^2` to patch `(py, px)`.
pub fn uv_to_patch(u: f32, v: f32, height_patches: usize, width_patches: usize) -> Option<(usize, usize)> {
    if height_patches == 0
        || width_patches == 0
        || !u.is_finite()
        || !v.is_finite()
        || !(0.0..=1.0).contains(&u)
        || !(0.0..=1.0).contains(&v)
    {
        return None;
    }
    let px = ((u as f64) * (width_patches as f64)).floor() as usize;
    let py = ((v as f64) * (height_patches as f64)).floor() as usize;
    Some((py.min(height_patches - 1), px.min(width_patches - 1)))
}

/// Normalized `(u, v)` in `(0, 1)^2` for the center of patch `(py, px)` on a grid of
/// `height_patches` × `width_patches`. Kept independent of later frames' grid dimensions so a
/// fading click ring stays in bounds even if a subsequent frame has a different aspect ratio.
pub fn patch_center_uv(py: usize, px: usize, height_patches: usize, width_patches: usize) -> (f32, f32) {
    let u = ((px.min(width_patches.saturating_sub(1)) as f32) + 0.5) / (width_patches.max(1) as f32);
    let v = ((py.min(height_patches.saturating_sub(1)) as f32) + 0.5) / (height_patches.max(1) as f32);
    (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0))
}

/// Returns true if spatial patch features `[n_patches * width]` have enough non-degenerate
/// variance to lock a meaningful 3-channel PCA colour basis.
pub fn has_usable_basis_variance(patches: &[f32], width: usize) -> bool {
    if width == 0 || patches.len() < 2 * width || !patches.len().is_multiple_of(width) {
        return false;
    }
    let n = patches.len() / width;
    let mut mean = vec![0.0f64; width];
    for p in patches.chunks_exact(width) {
        for (m, &v) in mean.iter_mut().zip(p) {
            if !v.is_finite() {
                return false;
            }
            *m += v as f64;
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let mut var_sum = 0.0f64;
    for p in patches.chunks_exact(width) {
        for (&m, &v) in mean.iter().zip(p) {
            let d = v as f64 - m;
            var_sum += d * d;
        }
    }
    let mean_var = var_sum / (patches.len() as f64);
    mean_var.is_finite() && mean_var >= MIN_BASIS_VARIANCE
}

/// Maps a cosine similarity value in `[-1, 1]` to a `[0, 255]` heatmap byte.
pub fn similarity_to_u8(cos: f32) -> u8 {
    if !cos.is_finite() {
        return 0;
    }
    let t = ((cos - SIM_LOW) / (SIM_HIGH - SIM_LOW)).clamp(0.0, 1.0);
    (t * 255.0).round() as u8
}

/// Converts a `[hp * wp]` cosine similarity slice to `u8` heatmap bytes and returns
/// `(bytes, peak_patch, peak_sim)` where `peak_sim` is the raw maximum finite cosine similarity
/// (`0.0` if empty or all non-finite).
pub fn similarity_map_to_u8(sims: &[f32], hp: usize, wp: usize) -> (Vec<u8>, Option<(usize, usize)>, f32) {
    if sims.is_empty() || sims.len() != hp * wp {
        return (Vec::new(), None, 0.0);
    }
    let mut out = Vec::with_capacity(sims.len());
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &s) in sims.iter().enumerate() {
        if s.is_finite() && s > best_val {
            best_val = s;
            best_idx = i;
        }
        out.push(similarity_to_u8(s));
    }
    if best_val.is_finite() {
        (out, Some((best_idx / wp, best_idx % wp)), best_val)
    } else {
        (out, None, 0.0)
    }
}

/// Maps a clamped patch feature change `delta = clamp(1 - cos, 0, 2)` to `[0, 255]` using a
/// cubic smoothstep soft knee above [`FEATURE_CHANGE_FLOOR`]. Values `<= FEATURE_CHANGE_FLOOR`
/// or non-finite map strictly to `0` so camera sensor noise on a still scene produces no trail.
pub fn feature_change_to_u8(delta: f32) -> u8 {
    if !delta.is_finite() || delta <= FEATURE_CHANGE_FLOOR {
        return 0;
    }
    let t = ((delta - FEATURE_CHANGE_FLOOR) / (FEATURE_CHANGE_HIGH - FEATURE_CHANGE_FLOOR)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    (smooth * 255.0).round() as u8
}

/// Converts a `[hp * wp]` slice of `1 - cos` values into clamped, noise-floored `u8` bytes.
pub fn feature_change_map_to_u8(deltas: &[f32]) -> Vec<u8> {
    deltas
        .iter()
        .map(|&d| feature_change_to_u8(d.clamp(0.0, 2.0)))
        .collect()
}

/// Temporal EMA smoother over flat float buffers (`[N, 3]` projected colours or `[N]` cosines).
///
/// Off by default (`alpha = None`). Turning smoothing on, turning it off, resetting the colour
/// basis, changing the click query, or changing patch grid `(height_patches, width_patches)`
/// (including an exact-product 90° transpose such as `24×43 → 43×24`) always clears history so
/// stale state never bleeds across transitions.
#[derive(Debug, Clone, Default)]
pub struct EmaBuffer {
    alpha: Option<f32>,
    shape: Option<(usize, usize)>,
    prev: Vec<f32>,
}

impl EmaBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables (`Some(EMA_ALPHA)`) or disables (`None`) smoothing, always clearing history.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.alpha = enabled.then_some(EMA_ALPHA);
        self.clear();
    }

    pub fn is_enabled(&self) -> bool {
        self.alpha.is_some()
    }

    /// Clears accumulated history (called on basis reset, query change, or shape change).
    pub fn clear(&mut self) {
        self.shape = None;
        self.prev.clear();
    }

    /// Applies EMA in-place if enabled; on the first frame after empty history, a `(hp, wp)`
    /// shape change (including transpose), or a length change, seeds directly from `values`
    /// with zero blend lag.
    pub fn apply(&mut self, values: &[f32], shape: (usize, usize)) -> Vec<f32> {
        let Some(alpha) = self.alpha else {
            return values.to_vec();
        };
        if self.shape != Some(shape) || self.prev.len() != values.len() {
            self.shape = Some(shape);
            self.prev = values.to_vec();
            return self.prev.clone();
        }
        let one_minus = 1.0 - alpha;
        for (p, &v) in self.prev.iter_mut().zip(values) {
            *p = alpha * v + one_minus * *p;
        }
        self.prev.clone()
    }
}

/// Converts raw projected `[N, 3]` floats to RGB8 using `basis`, optionally applying temporal
/// EMA keyed on `(hp, wp)` before quantizing to `u8`.
pub fn project_to_rgb_with_ema(
    basis: &ProjectionBasis,
    projected: &[f32],
    shape: (usize, usize),
    ema: &mut EmaBuffer,
) -> Vec<u8> {
    let smoothed = ema.apply(projected, shape);
    basis.projected_to_rgb(&smoothed)
}

/// Output of one processed frame or click-selection update.
#[derive(Debug, Clone, PartialEq)]
pub struct Overlay {
    pub frame_id: u64,
    pub capture_ns: u64,
    /// Monotonically incremented on the worker whenever effect history must reset (new click
    /// selection, clear selection, or colour-basis reset). Carried on the immutable overlay so
    /// the renderer resets atomically when it first draws the new generation without racing.
    pub effect_generation: u64,
    pub src_width: usize,
    pub src_height: usize,
    pub height_patches: usize,
    pub width_patches: usize,
    pub mirrored: bool,
    pub basis_ready: bool,
    pub has_query: bool,
    /// True when `feature_change` holds a valid `[height_patches * width_patches]` `1 - cos`
    /// change map (only computed when trails are enabled, no click query is active, a prior
    /// frame of identical `(hp, wp)` exists, and the capture gap is within
    /// [`MAX_FEATURE_CHANGE_GAP_NS`]).
    pub has_feature_change: bool,
    pub selected_patch: Option<(usize, usize)>,
    /// Normalized `(u, v)` in `[0, 1]^2` of the clicked patch center on its source grid, so
    /// display rings remain in-bounds even when applied to a newer frame with another grid size.
    pub selected_uv: Option<(f32, f32)>,
    pub peak_patch: Option<(usize, usize)>,
    /// Maximum finite cosine similarity in `similarity` after optional EMA smoothing (`0.0` when
    /// `has_query` is false), fed into the particles' soft presence gate (`0.58..0.70`).
    pub peak_sim: f32,
    pub model_ms: f64,
    pub rgb: Vec<u8>,
    pub similarity: Vec<u8>,
    pub feature_change: Vec<u8>,
}

/// Outcome of a click-selection request against a displayed overlay frame ID.
#[derive(Debug, Clone, PartialEq)]
pub enum SelectOutcome {
    /// Click matched the currently displayed overlay; returns the updated overlay immediately.
    Applied(Overlay),
    /// Worker already moved past `requested`; click is explicitly refused.
    StaleFrame { requested: u64, current: u64 },
    /// No frame has been processed yet.
    NoFrame,
    /// Coordinates were outside `[0, 1]^2`.
    OutOfBounds,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_grid_preserves_aspect_ratios_near_1024_patches() {
        // 16:9 -> 24x43 = 384x688 (1,032 patches).
        assert_eq!(target_grid(720, 1280, TARGET_PATCHES), (24, 43));
        assert_eq!(target_grid(1080, 1920, TARGET_PATCHES), (24, 43));
        assert_eq!(target_pixel_size(720, 1280, PATCH_SIZE, TARGET_PATCHES), (384, 688));
        // 4:3 -> 28x37 = 448x592 (1,036 patches).
        assert_eq!(target_grid(480, 640, TARGET_PATCHES), (28, 37));
        assert_eq!(target_pixel_size(480, 640, PATCH_SIZE, TARGET_PATCHES), (448, 592));
        // 1:1 -> 32x32 = 512x512 (1,024 patches).
        assert_eq!(target_grid(512, 512, TARGET_PATCHES), (32, 32));
        // Portrait 9:16 -> 43x24.
        assert_eq!(target_grid(1280, 720, TARGET_PATCHES), (43, 24));
    }

    #[test]
    fn display_transform_handles_asymmetric_corners_mirroring_and_letterbox() {
        // 16:9 image (1280x720) fitted inside a square 1000x1000 view -> drawn rect is
        // 1000 x 562.5 centered vertically: y in [218.75, 781.25].
        let fit_mirrored = DisplayTransform {
            view_width: 1000.0,
            view_height: 1000.0,
            img_width: 1280.0,
            img_height: 720.0,
            mirrored: true,
            fit_mode: FitMode::Fit,
        };
        // Top & bottom letterbox bars are rejected.
        assert_eq!(fit_mirrored.view_to_uv(500.0, 100.0), None);
        assert_eq!(fit_mirrored.view_to_uv(500.0, 900.0), None);
        // Top-left of displayed image -> mirrored source top-right (u ≈ 1.0, v ≈ 0.0).
        let (u, v) = fit_mirrored.view_to_uv(0.0, 218.75).unwrap();
        assert!((u - 1.0).abs() < 1e-5 && v.abs() < 1e-5, "got ({u}, {v})");
        assert_eq!(uv_to_patch(u, v, 24, 43), Some((0, 42)));
        // Bottom-right of displayed image -> mirrored source bottom-left (u ≈ 0.0, v ≈ 1.0).
        let (u, v) = fit_mirrored.view_to_uv(1000.0, 781.25).unwrap();
        assert!(u.abs() < 1e-5 && (v - 1.0).abs() < 1e-5, "got ({u}, {v})");
        assert_eq!(uv_to_patch(u, v, 24, 43), Some((23, 0)));

        // Unmirrored asymmetric corner (top-left stays (0, 0)).
        let unmirrored = DisplayTransform {
            mirrored: false,
            ..fit_mirrored
        };
        let (u, v) = unmirrored.view_to_uv(1.0, 219.0).unwrap();
        assert_eq!(uv_to_patch(u, v, 24, 43), Some((0, 0)));

        // Fill mode on a wide 1200x400 view showing 4:3 image (640x480): image fills width
        // (1200 x 900), cropping 250px top and 250px bottom. Center maps to (0.5, 0.5).
        let fill = DisplayTransform {
            view_width: 1200.0,
            view_height: 400.0,
            img_width: 640.0,
            img_height: 480.0,
            mirrored: true,
            fit_mode: FitMode::Fill,
        };
        let (u, v) = fill.view_to_uv(600.0, 200.0).unwrap();
        assert!((u - 0.5).abs() < 1e-5 && (v - 0.5).abs() < 1e-5);
        // Top edge of view (y = 0) lands at v = 250 / 900 inside the image, not 0.
        let (_, v_top) = fill.view_to_uv(600.0, 0.0).unwrap();
        assert!((v_top - (250.0 / 900.0) as f32).abs() < 1e-5);
    }

    #[test]
    fn basis_gate_rejects_flat_or_nonfinite_frames_and_accepts_textured_ones() {
        // Constant black/grey frame -> rejected.
        assert!(!has_usable_basis_variance(&vec![0.0; 16 * 8], 8));
        assert!(!has_usable_basis_variance(&vec![1.25; 16 * 8], 8));
        // Non-finite -> rejected.
        let mut bad = vec![0.0f32; 16 * 8];
        bad[3] = f32::NAN;
        assert!(!has_usable_basis_variance(&bad, 8));
        // Distinct non-zero features -> accepted.
        let good: Vec<f32> = (0..16 * 8).map(|i| (i as f32 * 0.31).sin()).collect();
        assert!(has_usable_basis_variance(&good, 8));
    }

    #[test]
    fn ema_buffer_defaults_off_and_clears_history_on_toggle_reset_and_transpose() {
        let mut ema = EmaBuffer::new();
        assert!(!ema.is_enabled());
        assert_eq!(ema.apply(&[1.0, 2.0], (1, 2)), vec![1.0, 2.0]);
        assert_eq!(ema.apply(&[3.0, 4.0], (1, 2)), vec![3.0, 4.0]);

        // Enabling starts from empty history -> first frame passes through unblended.
        ema.set_enabled(true);
        assert!(ema.is_enabled());
        assert_eq!(ema.apply(&[10.0, 20.0], (1, 2)), vec![10.0, 20.0]);
        // Second frame with identical (hp, wp) blends at alpha = 0.4.
        let blended = ema.apply(&[20.0, 10.0], (1, 2));
        assert!((blended[0] - 14.0).abs() < 1e-5 && (blended[1] - 16.0).abs() < 1e-5);

        // Exact-product 90° transpose (2, 1) after (1, 2) MUST reset history (zero bleed).
        assert_eq!(ema.apply(&[50.0, 60.0], (2, 1)), vec![50.0, 60.0]);
        // Same check at realistic 16:9 <-> 9:16 transpose (24, 43) -> (43, 24) (1,032 patches).
        let a = vec![1.0f32; 24 * 43];
        let b = vec![9.0f32; 43 * 24];
        assert_eq!(ema.apply(&a, (24, 43)), a);
        assert_eq!(ema.apply(&b, (43, 24)), b);

        // Explicit clear (basis reset or new query) restarts from empty history.
        ema.clear();
        assert_eq!(ema.apply(&[100.0, 0.0], (1, 2)), vec![100.0, 0.0]);

        // Shape change with different length restarts cleanly without panicking.
        assert_eq!(ema.apply(&[5.0, 6.0, 7.0], (1, 3)), vec![5.0, 6.0, 7.0]);

        // Toggling off and back on restarts from empty history.
        ema.set_enabled(false);
        assert_eq!(ema.apply(&[1.0, 2.0, 3.0], (1, 3)), vec![1.0, 2.0, 3.0]);
        ema.set_enabled(true);
        assert_eq!(ema.apply(&[9.0, 8.0, 7.0], (1, 3)), vec![9.0, 8.0, 7.0]);
    }

    #[test]
    fn feature_change_soft_knee_suppresses_noise_floor_and_rises_monotonically() {
        assert_eq!(feature_change_to_u8(f32::NAN), 0);
        assert_eq!(feature_change_to_u8(-0.05), 0);
        assert_eq!(feature_change_to_u8(0.0), 0);
        assert_eq!(feature_change_to_u8(FEATURE_CHANGE_FLOOR), 0);
        let mid = feature_change_to_u8(0.5 * (FEATURE_CHANGE_FLOOR + FEATURE_CHANGE_HIGH));
        assert!(
            mid > 100 && mid < 155,
            "expected smoothstep midpoint near 128, got {mid}"
        );
        assert_eq!(feature_change_to_u8(FEATURE_CHANGE_HIGH), 255);
        assert_eq!(feature_change_to_u8(1.5), 255);
        let mapped = feature_change_map_to_u8(&[-1e-5, 0.05, 0.20, 0.35, 0.80]);
        assert_eq!(mapped[0], 0);
        assert_eq!(mapped[1], 0);
        assert!(mapped[2] > 0 && mapped[2] < mapped[3] && mapped[3] < mapped[4]);
        assert_eq!(mapped[4], 255);
    }

    #[test]
    fn patch_center_uv_stays_in_bounds_for_edge_clicks() {
        // Right-bottom edge of a 24x43 (16:9) grid stays strictly inside (0, 1)^2 even when
        // later displayed over a narrower 28x37 (4:3) grid.
        let (u, v) = patch_center_uv(23, 42, 24, 43);
        assert!((u - (42.5 / 43.0)).abs() < 1e-6);
        assert!((v - (23.5 / 24.0)).abs() < 1e-6);
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
    }

    #[test]
    fn similarity_map_reports_exact_peak_sim_and_handles_nonfinite() {
        let (bytes, peak, peak_sim) = similarity_map_to_u8(&[0.2, 0.72, 0.50, 0.91, 0.45, 0.60], 2, 3);
        assert_eq!(bytes.len(), 6);
        assert_eq!(peak, Some((1, 0)));
        assert!((peak_sim - 0.91).abs() < 1e-6);

        let (nan_bytes, nan_peak, nan_sim) = similarity_map_to_u8(&[f32::NAN, f32::INFINITY], 1, 2);
        assert_eq!(nan_bytes, vec![0, 0]);
        assert_eq!(nan_peak, None);
        assert_eq!(nan_sim, 0.0);

        let (empty_bytes, empty_peak, empty_sim) = similarity_map_to_u8(&[], 0, 0);
        assert!(empty_bytes.is_empty());
        assert_eq!(empty_peak, None);
        assert_eq!(empty_sim, 0.0);
    }
}
