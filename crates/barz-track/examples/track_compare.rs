//! Controlled comparison of LiftFeat (LiteRT GPU FP32) and DINOv3 ViT-S/16 (MLX GPU FP16)
//! on local recorded video clips (DAVIS 2017 trainval 480p + TAP-Vid-DAVIS) plus deterministic
//! synthetic sanity controls.
//!
//! Step 1 (fixed frame-0 / first-visible comparison only — no template renewal, no sub-cell
//! refinement, no hybrid):
//! - Box tracking: `SimCeiling` (similarity-transform oracle), `NoMotion`, production
//!   `LiftFeat-Ref` (plus `OwnOnly`), and fixed `DINOv3-Ref` using the exact same
//!   `barz_track::Tracker::follow` similarity RANSAC (plus `OwnOnly`).
//! - Point correspondence (TAP-Vid `first` mode, excluding query frame and earlier frames):
//!   `NoMotion-Pt`, `LiftFeat-Pt-Raw`, and `DINOv3-Pt-Raw`.
//!
//! Modes:
//! - `--self-check` (CPU only, no dataset): verifies TAP-Vid `first`-mode scorer parity
//!   against the official `google-deepmind/tapnet` golden fixture, `sim_ceiling_iou`,
//!   `Letterbox` round-trip, moving-foreground `By::Own` vs `By::Whole`, and bootstrap CIs.
//! - `--synthetic-gpu <liftfeat.tflite> <dinov3_dir> <image.png>` (`litert,mlx`, macOS):
//!   verifies bit-identical parity with `ImageTracker::follow` on landscape and portrait
//!   (`Lie::transposed`) clips plus synthetic pan+scale and moving-cutout controls.
//! - `--record <prepared_dir> <split> <liftfeat.tflite> <dinov3_dir> <out.jsonl> [opts]`
//!   (`litert,mlx`, macOS): extracts each model's features once per frame, runs all arms,
//!   and records predictions + metadata/hashes to JSONL (`--sweep-train` allowed on
//!   `train_tune` only).
//! - `--score <predictions.jsonl>` (CPU only): deterministic offline scorer printing box
//!   and point tables, paired per-video deltas with 95% bootstrap CIs, and GT-derived strata.
//!
//! Model/dataset notes: DINOv3 ViT-S/16 (`facebook/dinov3-vits16-pretrain-lvd1689m`, Meta
//! DINOv3 License; Built with DINO). Local DAVIS 2017 clips (CC BY-NC 4.0) and TAP-Vid
//! annotations (CC BY 4.0) stay strictly outside Git, Nix checks, and the binary cache.

use barz_track::{By, Features, Point, Rect, Settings, Tracker};
use serde_json::Value;
#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Frozen Step-1 DINOv3-Ref RANSAC defaults (chosen on `train_tune` only before the first
/// `val` run: `min_sim=0.60, inlier_px=32.0, min_inliers=3` reached `meanIoU=0.5600` on the
/// 6 train clips, tied with `min_sim=0.50` and preferred as the stricter similarity cutoff;
/// both `inlier_px=32` and `min_inliers=3` were at the edge of the 3×3×3 grid; not retuned
/// after the first `val` run).
#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
const DEFAULT_DINO_MIN_SIM: f64 = 0.60;
#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
const DEFAULT_DINO_INLIER_PX: f64 = 32.0;
#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
const DEFAULT_DINO_MIN_INLIERS: usize = 3;

/// Frozen Step-1 LiftFeat-Tuned RANSAC defaults (added after the first `val` run and chosen
/// on the same 6 `train_tune` clips only, with letterbox content filtering, before the second
/// `val` run: `min_sim=0.60, inlier_px=32.0, min_inliers=3` reached `meanIoU=0.4942` on both
/// the matched 27-point grid and the 90-point widened edge-check, where `inlier_px=24.0` gave
/// `0.4910` and `48.0` gave `0.4893` — interior in `inlier_px`, tied with `min_sim=0.40/0.50`
/// and chosen as strictest, at the 3-inlier consensus floor).
#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
const DEFAULT_LF_TUNED_MIN_SIM: f64 = 0.60;
#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
const DEFAULT_LF_TUNED_INLIER_PX: f64 = 32.0;
#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
const DEFAULT_LF_TUNED_MIN_INLIERS: usize = 3;

/// Number of sequence-level bootstrap resamples for 95% confidence intervals.
const BOOTSTRAP_ROUNDS: usize = 10_000;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Letterbox {
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    scaled_w: usize,
    scaled_h: usize,
    pad_x: usize,
    pad_y: usize,
}

impl Letterbox {
    fn from_json(v: &Value) -> Result<Self, String> {
        let get = |k: &str| {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| format!("missing letterbox.{k}"))
        };
        Ok(Letterbox {
            src_w: get("src_w")?,
            src_h: get("src_h")?,
            dst_w: get("dst_w")?,
            dst_h: get("dst_h")?,
            scaled_w: get("scaled_w")?,
            scaled_h: get("scaled_h")?,
            pad_x: get("pad_x")?,
            pad_y: get("pad_y")?,
        })
    }

    #[cfg(all(
        feature = "litert",
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    fn to_json(self) -> Value {
        json!({
            "src_w": self.src_w,
            "src_h": self.src_h,
            "dst_w": self.dst_w,
            "dst_h": self.dst_h,
            "scaled_w": self.scaled_w,
            "scaled_h": self.scaled_h,
            "pad_x": self.pad_x,
            "pad_y": self.pad_y,
        })
    }

    /// Original normalized `[0, 1]^2` -> letterboxed canvas pixel coordinates.
    fn orig_norm_to_dst_px(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.pad_x as f64 + x * self.scaled_w as f64,
            self.pad_y as f64 + y * self.scaled_h as f64,
        )
    }

    /// Letterboxed canvas pixel coordinates -> original normalized `[0, 1]^2`.
    fn dst_px_to_orig_norm(self, x: f64, y: f64) -> (f64, f64) {
        (
            (x - self.pad_x as f64) / self.scaled_w as f64,
            (y - self.pad_y as f64) / self.scaled_h as f64,
        )
    }

    /// Original normalized `[0, 1]^2` -> letterboxed canvas normalized `[0, 1]^2`.
    fn orig_norm_to_dst_norm(self, x: f64, y: f64) -> (f64, f64) {
        let (px, py) = self.orig_norm_to_dst_px(x, y);
        (px / self.dst_w as f64, py / self.dst_h as f64)
    }

    /// Letterboxed canvas normalized `[0, 1]^2` -> original normalized `[0, 1]^2`.
    fn dst_norm_to_orig_norm(self, x: f64, y: f64) -> (f64, f64) {
        self.dst_px_to_orig_norm(x * self.dst_w as f64, y * self.dst_h as f64)
    }

    fn orig_rect_to_dst_px(self, r: Rect) -> Rect {
        let (x0, y0) = self.orig_norm_to_dst_px(r.x0, r.y0);
        let (x1, y1) = self.orig_norm_to_dst_px(r.x1, r.y1);
        Rect { x0, y0, x1, y1 }
    }

    fn dst_px_rect_to_orig_norm(self, r: Rect) -> Rect {
        let (x0, y0) = self.dst_px_to_orig_norm(r.x0, r.y0);
        let (x1, y1) = self.dst_px_to_orig_norm(r.x1, r.y1);
        Rect {
            x0: x0.min(x1).clamp(0.0, 1.0),
            y0: y0.min(y1).clamp(0.0, 1.0),
            x1: x0.max(x1).clamp(0.0, 1.0),
            y1: y0.max(y1).clamp(0.0, 1.0),
        }
    }

    /// True if canvas pixel `(x, y)` lies inside the unpadded content region `[pad, pad + scaled)`.
    fn in_content_px(self, x: f64, y: f64) -> bool {
        let x0 = self.pad_x as f64;
        let y0 = self.pad_y as f64;
        let x1 = (self.pad_x + self.scaled_w) as f64;
        let y1 = (self.pad_y + self.scaled_h) as f64;
        x >= x0 && x < x1 && y >= y0 && y < y1
    }

    /// True if canvas pixel `(x, y)` is inside content but within `margin` px of a non-zero
    /// letterbox border seam.
    #[cfg(all(
        feature = "litert",
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    ))]
    fn near_letterbox_seam_px(self, x: f64, y: f64, margin: f64) -> bool {
        if !self.in_content_px(x, y) {
            return false;
        }
        let near_x =
            self.pad_x > 0 && (x < self.pad_x as f64 + margin || x >= (self.pad_x + self.scaled_w) as f64 - margin);
        let near_y =
            self.pad_y > 0 && (y < self.pad_y as f64 + margin || y >= (self.pad_y + self.scaled_h) as f64 - margin);
        near_x || near_y
    }
}

fn rect_iou(a: Rect, b: Rect) -> f64 {
    let ix0 = a.x0.max(b.x0);
    let iy0 = a.y0.max(b.y0);
    let ix1 = a.x1.min(b.x1);
    let iy1 = a.y1.min(b.y1);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    let area_a = (a.x1 - a.x0).max(0.0) * (a.y1 - a.y0).max(0.0);
    let area_b = (b.x1 - b.x0).max(0.0) * (b.y1 - b.y0).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-12 { 0.0 } else { inter / union }
}

/// Center distance between two normalized rects divided by original image pixel diagonal.
fn rect_center_err_diag(a: Rect, b: Rect, src_w: usize, src_h: usize) -> f64 {
    let dx = ((a.x0 + a.x1) - (b.x0 + b.x1)) * 0.5 * src_w as f64;
    let dy = ((a.y0 + a.y1) - (b.y0 + b.y1)) * 0.5 * src_h as f64;
    let diag = (src_w as f64).hypot(src_h as f64).max(1.0);
    dx.hypot(dy) / diag
}

/// Exact oracle ceiling: maximum IoU achievable by ANY similarity transform (scale, rotation
/// and translation) of frame-0 box `b0` whose 4 rotated corners' axis-aligned bounding box
/// (`Followed.rect`) approximates ground-truth tight box `gt` in pixel space.
fn sim_ceiling_iou(b0: Rect, gt: Rect, src_w: usize, src_h: usize) -> f64 {
    let w0 = (b0.x1 - b0.x0).max(0.0) * src_w as f64;
    let h0 = (b0.y1 - b0.y0).max(0.0) * src_h as f64;
    let w_gt = (gt.x1 - gt.x0).max(0.0) * src_w as f64;
    let h_gt = (gt.y1 - gt.y0).max(0.0) * src_h as f64;
    if w0 <= 1e-9 || h0 <= 1e-9 || w_gt <= 1e-9 || h_gt <= 1e-9 {
        return 0.0;
    }
    let r_gt = w_gt / h_gt;
    let mut best = 0.0f64;
    // Scan rotation angle in 1-degree increments over [0, 90] (covers all AABB aspect ratios).
    for deg in 0..=90 {
        let th = (deg as f64).to_radians();
        let c = th.cos().abs();
        let s = th.sin().abs();
        let wr = w0 * c + h0 * s;
        let hr = w0 * s + h0 * c;
        let r_rot = wr / hr;
        // Centered on GT with optimal area-matching scale s* = sqrt(A_gt / A_rot),
        // IoU = k / (2 - k) where k = sqrt(min(r_rot / r_gt, r_gt / r_rot)).
        let k = (r_rot / r_gt).min(r_gt / r_rot).sqrt();
        let iou = k / (2.0 - k);
        if iou > best {
            best = iou;
        }
    }
    best
}

#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn rect_to_json(r: Rect) -> Value {
    json!([r.x0, r.y0, r.x1, r.y1])
}

fn rect_from_json(v: &Value) -> Option<Rect> {
    let arr = v.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    Some(Rect {
        x0: arr[0].as_f64()?,
        y0: arr[1].as_f64()?,
        x1: arr[2].as_f64()?,
        y1: arr[3].as_f64()?,
    })
}

/// Raw nearest-neighbour point match (argmax cosine over valid descriptors; no refinement).
#[cfg_attr(
    not(all(
        feature = "litert",
        feature = "mlx",
        any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
    )),
    allow(dead_code)
)]
fn match_point_raw(query: &[f64], live_points: &[Point], live_descs: &[f64], channels: usize) -> Point {
    let mut best_i = 0usize;
    let mut best_s = f64::NEG_INFINITY;
    for (i, d) in live_descs.chunks_exact(channels).enumerate() {
        let mut s = 0.0f64;
        for (&a, &b) in query.iter().zip(d) {
            s += a * b;
        }
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }
    live_points[best_i]
}

/// Official TAP-Vid `first`-mode point metrics on one video (verbatim logic of
/// `google-deepmind/tapnet@ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b`
/// `tapnet/tapvid/evaluation_datasets.py::compute_tapvid_metrics(query_mode='first')`),
/// plus actual letterboxed input-pixel error thresholds (`<=16 px`, `<=32 px`) and
/// frame-to-frame error jitter scaled by `(pixel_w, pixel_h) = (scaled_w, scaled_h)`
/// (letterbox padding cancels on coordinate differences).
///
/// All coordinates are normalized in `[0, 1]^2` of the original frame; TAP-Vid thresholds
/// `[1, 2, 4, 8, 16]` are evaluated in `256×256` raster coordinates with strict `<`, excluding
/// `t <= first_visible` and occluded frames.
#[derive(Debug, Clone, Copy, Default)]
struct TapVidVideoScore {
    eval_visible: usize,
    pts_within: [f64; 5], // 1, 2, 4, 8, 16 px at 256x256
    delta_avg: f64,
    within_16_input_px: f64,
    within_32_input_px: f64,
    jitter_p95_px: f64,
}

fn score_tapvid_first_video(
    query_frames: &[usize],
    gt_occluded: &[Vec<bool>],
    gt_tracks_norm: &[Vec<[f64; 2]>],
    pred_tracks_norm: &[Vec<[f64; 2]>],
    mask_tracks: Option<&[bool]>,
    pixel_w: f64,
    pixel_h: f64,
) -> TapVidVideoScore {
    const THRESH_256: [f64; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];
    let mut denom = 0usize;
    let mut hits = [0usize; 5];
    let mut hits_16_in = 0usize;
    let mut hits_32_in = 0usize;
    let mut jitters = Vec::new();

    for i in 0..query_frames.len() {
        if let Some(m) = mask_tracks
            && !m[i]
        {
            continue;
        }
        let qf = query_frames[i];
        let t_len = gt_occluded[i].len();
        let mut prev_err_vec: Option<(f64, f64)> = None;
        for t in (qf + 1)..t_len {
            if gt_occluded[i][t] {
                prev_err_vec = None;
                continue;
            }
            denom += 1;
            let gx = gt_tracks_norm[i][t][0];
            let gy = gt_tracks_norm[i][t][1];
            let px = pred_tracks_norm[i][t][0];
            let py = pred_tracks_norm[i][t][1];

            let dx256 = (px - gx) * 256.0;
            let dy256 = (py - gy) * 256.0;
            let d2_256 = dx256 * dx256 + dy256 * dy256;
            for (k, &th) in THRESH_256.iter().enumerate() {
                if d2_256 < th * th {
                    hits[k] += 1;
                }
            }

            let dx_in = (px - gx) * pixel_w;
            let dy_in = (py - gy) * pixel_h;
            let d_in = dx_in.hypot(dy_in);
            if d_in <= 16.0 {
                hits_16_in += 1;
            }
            if d_in <= 32.0 {
                hits_32_in += 1;
            }
            if let Some((pex, pey)) = prev_err_vec {
                jitters.push((dx_in - pex).hypot(dy_in - pey));
            }
            prev_err_vec = Some((dx_in, dy_in));
        }
    }

    if denom == 0 {
        return TapVidVideoScore::default();
    }
    let mut pts_within = [0.0f64; 5];
    let mut sum_f = 0.0;
    for k in 0..5 {
        pts_within[k] = hits[k] as f64 / denom as f64;
        sum_f += pts_within[k];
    }
    let jitter_p95_px = percentile(&mut jitters, 0.95);
    TapVidVideoScore {
        eval_visible: denom,
        pts_within,
        delta_avg: sum_f / 5.0,
        within_16_input_px: hits_16_in as f64 / denom as f64,
        within_32_input_px: hits_32_in as f64 / denom as f64,
        jitter_p95_px,
    }
}

fn percentile(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(vals.len() - 1);
    vals[idx]
}

fn median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

/// Deterministic Xorshift64 bootstrap 95% CI for the mean of per-sequence values.
fn bootstrap_mean_ci(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let mut rng: u64 = 0x5EED_CAFE_BEEF_1234;
    let mut means = Vec::with_capacity(BOOTSTRAP_ROUNDS);
    for _ in 0..BOOTSTRAP_ROUNDS {
        let mut s = 0.0;
        for _ in 0..n {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let idx = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % n;
            s += values[idx];
        }
        means.push(s / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let lo = means[(BOOTSTRAP_ROUNDS as f64 * 0.025) as usize];
    let hi = means[(BOOTSTRAP_ROUNDS as f64 * 0.975) as usize];
    (mean, lo, hi)
}

#[derive(Debug, Clone)]
struct BoxPred {
    rect: Option<Rect>,
    by: Option<String>, // "own" or "whole"
}

impl BoxPred {
    fn from_json(v: &Value) -> Self {
        if v.is_null() {
            return BoxPred { rect: None, by: None };
        }
        let rect = v.get("rect").and_then(rect_from_json);
        let by = v.get("by").and_then(Value::as_str).map(String::from);
        BoxPred { rect, by }
    }
}

#[derive(Debug, Clone, Default)]
struct BoxVideoMetrics {
    mean_iou: f64,
    success_50: f64,
    coverage: f64,
    center_errs: Vec<f64>,
    occ_reentries: usize,
    occ_recovered: usize,
    occ_frames: usize,
    occ_false_locks: usize,
    vis_frames: usize,
    own_frames: usize,
    whole_frames: usize,
}

fn score_box_video(
    gt_objects: &[Vec<Option<Rect>>],
    preds_by_obj: &[Vec<BoxPred>],
    own_only: bool,
    src_w: usize,
    src_h: usize,
) -> BoxVideoMetrics {
    let mut obj_ious = Vec::new();
    let mut obj_s50 = Vec::new();
    let mut obj_cov = Vec::new();
    let mut out = BoxVideoMetrics::default();

    for (gt_seq, pred_seq) in gt_objects.iter().zip(preds_by_obj.iter()) {
        let mut vis = 0usize;
        let mut iou_sum = 0.0;
        let mut s50_sum = 0usize;
        let mut cov_sum = 0usize;
        let mut was_occ = false;
        let mut reentry_window = 0usize;
        let mut reentry_hit = false;

        for t in 1..gt_seq.len() {
            let pred = &pred_seq[t];
            let active_rect = match (own_only, pred.by.as_deref()) {
                (true, Some("whole")) => None,
                _ => pred.rect,
            };
            if let Some(gt) = gt_seq[t] {
                vis += 1;
                out.vis_frames += 1;
                if was_occ {
                    was_occ = false;
                    out.occ_reentries += 1;
                    reentry_window = 3;
                    reentry_hit = false;
                }
                let iou = match active_rect {
                    Some(pr) => {
                        cov_sum += 1;
                        if pred.by.as_deref() == Some("own") {
                            out.own_frames += 1;
                        } else if pred.by.as_deref() == Some("whole") {
                            out.whole_frames += 1;
                        }
                        out.center_errs.push(rect_center_err_diag(pr, gt, src_w, src_h));
                        rect_iou(pr, gt)
                    }
                    // Visible frame abstention counts as 0 IoU and a miss.
                    None => 0.0,
                };
                iou_sum += iou;
                if iou >= 0.50 {
                    s50_sum += 1;
                }
                if reentry_window > 0 {
                    if iou >= 0.50 && !reentry_hit {
                        reentry_hit = true;
                        out.occ_recovered += 1;
                    }
                    reentry_window -= 1;
                }
            } else {
                was_occ = true;
                reentry_window = 0;
                out.occ_frames += 1;
                if active_rect.is_some() {
                    out.occ_false_locks += 1;
                }
            }
        }
        if vis > 0 {
            obj_ious.push(iou_sum / vis as f64);
            obj_s50.push(s50_sum as f64 / vis as f64);
            obj_cov.push(cov_sum as f64 / vis as f64);
        }
    }
    if !obj_ious.is_empty() {
        out.mean_iou = obj_ious.iter().sum::<f64>() / obj_ious.len() as f64;
        out.success_50 = obj_s50.iter().sum::<f64>() / obj_s50.len() as f64;
        out.coverage = obj_cov.iter().sum::<f64>() / obj_cov.len() as f64;
    }
    out
}

/// Frozen deterministic GT-derived descriptive regime for a sequence (never uses model scores).
fn gt_regime(gt_objects: &[Vec<Option<Rect>>], area_f0s: &[f64], sim_ceil_iou: f64) -> &'static str {
    let has_occ = gt_objects.iter().any(|seq| {
        let mut seen_none = false;
        for b in seq.iter().skip(1) {
            if b.is_none() {
                seen_none = true;
            } else if seen_none {
                return true;
            }
        }
        false
    });
    if has_occ {
        return "has_occlusion";
    }
    if sim_ceil_iou < 0.78 {
        return "deforming_or_turning";
    }
    let min_area = area_f0s.iter().copied().fold(f64::INFINITY, f64::min);
    if min_area < 0.05 {
        return "small_object";
    }
    "rigid_large"
}

fn score_jsonl(path: &Path) -> Result<(), String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(f);
    let mut header: Option<Value> = None;
    let mut seqs: Vec<Value> = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read line {idx}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).map_err(|e| format!("parse line {idx}: {e}"))?;
        if v.get("kind").and_then(Value::as_str) == Some("header") {
            header = Some(v);
        } else if v.get("kind").and_then(Value::as_str) == Some("sequence") {
            seqs.push(v);
        }
    }
    let header = header.ok_or("missing header record in JSONL")?;
    if seqs.is_empty() {
        return Err("no sequence records in JSONL".into());
    }

    println!("=== Track Compare Offline Score: {} ===", path.display());
    println!(
        "split={} sequences={} davis_sha256={} tapvid_sha256={}",
        header["split"].as_str().unwrap_or("?"),
        seqs.len(),
        header["davis_zip_sha256"].as_str().unwrap_or("?"),
        header["tapvid_zip_sha256"].as_str().unwrap_or("?"),
    );
    println!("settings={}", header["settings"]);

    // Timing summary (exact scopes: LiftFeat includes net_input + model.run + Features::of +
    // raw grid copy, plus model.run alone; DINOv3 covers preprocess + forward_nchw before
    // CPU descriptor normalization and Features construction).
    let mut lf_total_ms = Vec::new();
    let mut lf_run_ms = Vec::new();
    let mut dv_ms = Vec::new();
    let mut lf_kp_total = 0u64;
    let mut lf_kp_outside = 0u64;
    let mut lf_kp_seam8 = 0u64;
    for s in &seqs {
        if let Some(arr) = s["timings_ms"]["liftfeat_total"].as_array() {
            lf_total_ms.extend(arr.iter().filter_map(Value::as_f64));
        }
        if let Some(arr) = s["timings_ms"]["liftfeat_run"]
            .as_array()
            .or_else(|| s["timings_ms"]["liftfeat"].as_array())
        {
            lf_run_ms.extend(arr.iter().filter_map(Value::as_f64));
        }
        if let Some(arr) = s["timings_ms"]["dinov3"].as_array() {
            dv_ms.extend(arr.iter().filter_map(Value::as_f64));
        }
        if let Some(kp) = s.get("liftfeat_keypoints") {
            lf_kp_total += kp["total"].as_u64().unwrap_or(0);
            lf_kp_outside += kp["outside_content"].as_u64().unwrap_or(0);
            lf_kp_seam8 += kp["near_seam_8px"].as_u64().unwrap_or(0);
        }
    }
    if !lf_total_ms.is_empty() && !dv_ms.is_empty() {
        println!(
            "timing (ms/frame, distinct post-processing scopes): LiftFeat (net_input+run+Features::of+grid_copy) p50={:.2} p95={:.2} (model.run p50={:.2} p95={:.2}, n={}) | DINOv3 (preproc+forward_nchw, pre-norm/Features) p50={:.2} p95={:.2} (n={})",
            median(&mut lf_total_ms),
            percentile(&mut lf_total_ms, 0.95),
            median(&mut lf_run_ms),
            percentile(&mut lf_run_ms, 0.95),
            lf_total_ms.len(),
            median(&mut dv_ms),
            percentile(&mut dv_ms, 0.95),
            dv_ms.len(),
        );
    } else if !lf_run_ms.is_empty() && !dv_ms.is_empty() {
        println!(
            "timing (ms/frame, distinct scopes): LiftFeat (model.run) p50={:.2} p95={:.2} (n={}) | DINOv3 (preproc+forward_nchw, pre-norm/Features) p50={:.2} p95={:.2} (n={})",
            median(&mut lf_run_ms),
            percentile(&mut lf_run_ms, 0.95),
            lf_run_ms.len(),
            median(&mut dv_ms),
            percentile(&mut dv_ms, 0.95),
            dv_ms.len(),
        );
    }
    if lf_kp_total > 0 {
        println!(
            "LiftFeat keypoints: total={} | outside_content={} ({:.2}%) | inside_near_seam_8px={} ({:.2}%)",
            lf_kp_total,
            lf_kp_outside,
            100.0 * lf_kp_outside as f64 / lf_kp_total as f64,
            lf_kp_seam8,
            100.0 * lf_kp_seam8 as f64 / lf_kp_total as f64,
        );
    }

    // Box arms: (label, json_key, own_only); include optional cropped/tuned LiftFeat arms when present.
    let has_lf_cropped = seqs.iter().all(|s| !s["box_preds"]["liftfeat_ref_cropped"].is_null());
    let has_lf_tuned = seqs.iter().all(|s| !s["box_preds"]["liftfeat_tuned"].is_null());
    let mut box_arms: Vec<(&str, &str, bool)> = vec![
        ("SimCeiling", "sim_ceiling", false),
        ("NoMotion", "no_motion", false),
        ("LiftFeat-Ref", "liftfeat_ref", false),
        ("LiftFeat-OwnOnly", "liftfeat_ref", true),
    ];
    if has_lf_cropped {
        box_arms.push(("LF-Ref-Cropped", "liftfeat_ref_cropped", false));
    }
    if has_lf_tuned {
        box_arms.push(("LiftFeat-Tuned", "liftfeat_tuned", false));
        box_arms.push(("LF-Tuned-OwnOnly", "liftfeat_tuned", true));
    }
    box_arms.push(("DINOv3-Ref", "dinov3_ref", false));
    box_arms.push(("DINOv3-OwnOnly", "dinov3_ref", true));

    let mut per_arm_video_iou: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut per_arm_video_s50: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut per_arm_video_cov: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut per_arm_errs: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut per_arm_occ_rec: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut per_arm_occ_fl: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut per_arm_occ_clips: BTreeMap<&str, Vec<(String, usize, usize)>> = BTreeMap::new();
    let mut per_arm_by: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
    let mut strata_ious: BTreeMap<&str, BTreeMap<&str, Vec<f64>>> = BTreeMap::new();
    let mut seq_regimes: Vec<(String, &'static str)> = Vec::new();
    let mut absent_objs_total = 0usize;
    let mut absent_clips_total = 0usize;

    for s in &seqs {
        let name = s["name"].as_str().unwrap_or("?").to_string();
        let lb = Letterbox::from_json(&s["letterbox"])?;
        let gt_objs: Vec<Vec<Option<Rect>>> = s["gt_boxes"]
            .as_array()
            .ok_or("missing gt_boxes")?
            .iter()
            .map(|o| o.as_array().unwrap().iter().map(rect_from_json).collect())
            .collect();
        let area_f0s: Vec<f64> = s["area_f0s"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_f64)
            .collect();

        // Compute oracle ceiling mean IoU for this sequence first (used for GT regime too).
        let ceil_iou = {
            let mut obj_c = Vec::new();
            for gt_seq in &gt_objs {
                let Some(b0) = gt_seq[0] else { continue };
                let mut sum = 0.0;
                let mut n = 0usize;
                for gt in gt_seq.iter().skip(1).flatten() {
                    sum += sim_ceiling_iou(b0, *gt, lb.src_w, lb.src_h);
                    n += 1;
                }
                if n > 0 {
                    obj_c.push(sum / n as f64);
                }
            }
            if obj_c.is_empty() {
                0.0
            } else {
                obj_c.iter().sum::<f64>() / obj_c.len() as f64
            }
        };
        let regime = gt_regime(&gt_objs, &area_f0s, ceil_iou);
        seq_regimes.push((name.clone(), regime));
        let seq_absent_objs = gt_objs.iter().filter(|o| o.iter().skip(1).any(Option::is_none)).count();
        if seq_absent_objs > 0 {
            absent_objs_total += seq_absent_objs;
            absent_clips_total += 1;
        }

        for &(label, key, own_only) in &box_arms {
            if key == "sim_ceiling" {
                per_arm_video_iou.entry(label).or_default().push(ceil_iou);
                per_arm_video_s50
                    .entry(label)
                    .or_default()
                    .push(if ceil_iou >= 0.50 { 1.0 } else { 0.0 });
                per_arm_video_cov.entry(label).or_default().push(1.0);
                strata_ious
                    .entry(regime)
                    .or_default()
                    .entry(label)
                    .or_default()
                    .push(ceil_iou);
                continue;
            }
            let preds_by_obj: Vec<Vec<BoxPred>> = s["box_preds"][key]
                .as_array()
                .ok_or_else(|| format!("missing box_preds.{key}"))?
                .iter()
                .map(|o| o.as_array().unwrap().iter().map(BoxPred::from_json).collect())
                .collect();
            let m = score_box_video(&gt_objs, &preds_by_obj, own_only, lb.src_w, lb.src_h);
            per_arm_video_iou.entry(label).or_default().push(m.mean_iou);
            per_arm_video_s50.entry(label).or_default().push(m.success_50);
            per_arm_video_cov.entry(label).or_default().push(m.coverage);
            per_arm_errs.entry(label).or_default().extend(m.center_errs);
            let e = per_arm_occ_rec.entry(label).or_default();
            e.0 += m.occ_recovered;
            e.1 += m.occ_reentries;
            let fl = per_arm_occ_fl.entry(label).or_default();
            fl.0 += m.occ_false_locks;
            fl.1 += m.occ_frames;
            if m.occ_frames > 0 {
                per_arm_occ_clips
                    .entry(label)
                    .or_default()
                    .push((name.clone(), m.occ_false_locks, m.occ_frames));
            }
            let by = per_arm_by.entry(label).or_default();
            by.0 += m.own_frames;
            by.1 += m.whole_frames;
            by.2 += m.vis_frames;
            strata_ious
                .entry(regime)
                .or_default()
                .entry(label)
                .or_default()
                .push(m.mean_iou);
        }
    }

    println!(
        "\n== Box Tracking (equal weight across {} videos; abstention = 0 IoU; absent frames span {} objects in {} clips) ==",
        seqs.len(),
        absent_objs_total,
        absent_clips_total,
    );
    println!(
        "| {:16} | {:>8} | {:>8} | {:>7} | {:>13} | {:>11} | {:>14} | {:>13} |",
        "arm", "meanIoU", "Succ@0.5", "cov", "err med/p95", "occ_recov", "absent_flsLk", "Own/Whole %"
    );
    for &(label, _, _) in &box_arms {
        let ious = &per_arm_video_iou[label];
        let s50s = &per_arm_video_s50[label];
        let covs = &per_arm_video_cov[label];
        let mean_iou = ious.iter().sum::<f64>() / ious.len() as f64;
        let mean_s50 = s50s.iter().sum::<f64>() / s50s.len() as f64;
        let mean_cov = covs.iter().sum::<f64>() / covs.len() as f64;
        let mut errs = per_arm_errs.get(label).cloned().unwrap_or_default();
        let e_med = median(&mut errs);
        let e_p95 = percentile(&mut errs, 0.95);
        let (rec_n, rec_d) = per_arm_occ_rec.get(label).copied().unwrap_or((0, 0));
        let (fl_n, fl_d) = per_arm_occ_fl.get(label).copied().unwrap_or((0, 0));
        let (own_n, wh_n, vis_n) = per_arm_by.get(label).copied().unwrap_or((0, 0, 0));
        let rec_s = if rec_d > 0 {
            format!("{}/{} ({:.0}%)", rec_n, rec_d, 100.0 * rec_n as f64 / rec_d as f64)
        } else {
            "-".into()
        };
        let fl_s = if fl_d > 0 {
            format!("{}/{} ({:.1}%)", fl_n, fl_d, 100.0 * fl_n as f64 / fl_d as f64)
        } else {
            "-".into()
        };
        let by_s = if vis_n > 0 {
            format!(
                "{:.0}%/{:.0}%",
                100.0 * own_n as f64 / vis_n as f64,
                100.0 * wh_n as f64 / vis_n as f64
            )
        } else {
            "-".into()
        };
        println!(
            "| {:16} | {:8.4} | {:7.1}% | {:6.1}% | {:.3} / {:.3} | {:>11} | {:>14} | {:>13} |",
            label,
            mean_iou,
            100.0 * mean_s50,
            100.0 * mean_cov,
            e_med,
            e_p95,
            rec_s,
            fl_s,
            by_s
        );
    }
    if absent_clips_total > 0 {
        println!(
            "  absent-object per-clip false locks (OwnOnly arms; {} objects across {} clips):",
            absent_objs_total, absent_clips_total
        );
        for &label in &["LiftFeat-OwnOnly", "LF-Tuned-OwnOnly", "DINOv3-OwnOnly"] {
            if let Some(clips) = per_arm_occ_clips.get(label) {
                let parts: Vec<String> = clips.iter().map(|(n, fl, tot)| format!("{n} {fl}/{tot}")).collect();
                println!("    {:16}: {}", label, parts.join(", "));
            }
        }
    }

    println!("\n== Paired Per-Video Box Deltas (95% bootstrap CI, B={BOOTSTRAP_ROUNDS}) ==");
    let mut pairs: Vec<(&str, &str)> = vec![("DINOv3-Ref", "LiftFeat-Ref"), ("DINOv3-OwnOnly", "LiftFeat-OwnOnly")];
    if has_lf_tuned {
        pairs.push(("DINOv3-Ref", "LiftFeat-Tuned"));
        pairs.push(("DINOv3-OwnOnly", "LF-Tuned-OwnOnly"));
        pairs.push(("LiftFeat-Tuned", "LiftFeat-Ref"));
        pairs.push(("LiftFeat-Tuned", "NoMotion"));
    }
    if has_lf_cropped {
        pairs.push(("LF-Ref-Cropped", "LiftFeat-Ref"));
    }
    pairs.push(("DINOv3-Ref", "NoMotion"));
    pairs.push(("LiftFeat-Ref", "NoMotion"));
    for (a, b) in pairs {
        let diou: Vec<f64> = per_arm_video_iou[a]
            .iter()
            .zip(&per_arm_video_iou[b])
            .map(|(x, y)| x - y)
            .collect();
        let ds50: Vec<f64> = per_arm_video_s50[a]
            .iter()
            .zip(&per_arm_video_s50[b])
            .map(|(x, y)| x - y)
            .collect();
        let (mi, loi, hii) = bootstrap_mean_ci(&diou);
        let (ms, los, his) = bootstrap_mean_ci(&ds50);
        let verdict = if loi > 0.0 || hii < 0.0 {
            "CI excludes 0"
        } else {
            "NOT SHOWN (CI includes 0)"
        };
        let wins = diou.iter().filter(|&&d| d > 0.0).count();
        println!(
            "  {a} - {b}: dIoU = {:+.4} [{:+.4}, {:+.4}] ({verdict}, {wins}/{}) | dSucc@0.5 = {:+.1} pp [{:+.1}, {:+.1}]",
            mi,
            loi,
            hii,
            diou.len(),
            100.0 * ms,
            100.0 * los,
            100.0 * his
        );
    }

    println!("\n== Descriptive GT-Derived Regime Strata (meanIoU; small n, descriptive only) ==");
    for (regime, arm_map) in &strata_ious {
        let n = arm_map["LiftFeat-Ref"].len();
        let mean_of = |k: &str| {
            let v = &arm_map[k];
            v.iter().sum::<f64>() / v.len().max(1) as f64
        };
        let lf_tuned_s = if has_lf_tuned {
            format!(" LF-Tuned={:.3}", mean_of("LiftFeat-Tuned"))
        } else {
            String::new()
        };
        println!(
            "  {:22} (n={:2}): Ceil={:.3} NoMot={:.3} LF={:.3}{lf_tuned_s} DINO={:.3}",
            regime,
            n,
            mean_of("SimCeiling"),
            mean_of("NoMotion"),
            mean_of("LiftFeat-Ref"),
            mean_of("DINOv3-Ref"),
        );
    }

    // Point correspondence scoring (TAP-Vid `first` mode), when present.
    let has_points = seqs.iter().all(|s| !s["point_tracks"].is_null());
    if has_points {
        let pt_arms = [
            ("NoMotion-Pt", "no_motion_pt"),
            ("LiftFeat-Pt-Raw", "liftfeat_pt_raw"),
            ("DINOv3-Pt-Raw", "dinov3_pt_raw"),
        ];
        // Subsets named for what they actually select:
        // - `fg_displaced`: foreground tracks with image-plane displacement > 5% of diagonal
        //   (includes camera motion).
        // - `fg_low_disp`: foreground tracks with image-plane displacement <= 5% of diagonal.
        // - `background`: non-foreground tracks (`!is_fg`, may still move under camera motion).
        let subsets = ["all", "fg_displaced", "fg_low_disp", "background"];

        for subset in subsets {
            let mut per_arm_davg: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_w1_256: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_w2_256: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_w4_256: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_w8_256: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_w16_256: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_w16_in: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_w32_in: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut per_arm_jit: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
            let mut total_eval_pts = 0usize;

            for s in &seqs {
                let lb = Letterbox::from_json(&s["letterbox"])?;
                let tracks = s["point_tracks"].as_array().unwrap();
                let mut qfs = Vec::with_capacity(tracks.len());
                let mut occs = Vec::with_capacity(tracks.len());
                let mut gts = Vec::with_capacity(tracks.len());
                let mut mask = Vec::with_capacity(tracks.len());

                for tr in tracks {
                    let qf = tr["first_visible"].as_u64().unwrap() as usize;
                    let is_fg = tr["is_foreground"].as_bool().unwrap();
                    let occ: Vec<bool> = tr["occluded"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|b| b.as_bool().unwrap())
                        .collect();
                    let pts: Vec<[f64; 2]> = tr["points"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
                        .collect();
                    // Max visible image-plane displacement from query point (includes camera motion).
                    let qx = pts[qf][0];
                    let gy = pts[qf][1];
                    let mut max_disp = 0.0f64;
                    for t in (qf + 1)..pts.len() {
                        if !occ[t] {
                            let d = (pts[t][0] - qx).hypot(pts[t][1] - gy) / 2.0f64.sqrt();
                            if d > max_disp {
                                max_disp = d;
                            }
                        }
                    }
                    let keep = match subset {
                        "all" => true,
                        "fg_displaced" => is_fg && max_disp > 0.05,
                        "fg_low_disp" => is_fg && max_disp <= 0.05,
                        "background" => !is_fg,
                        _ => false,
                    };
                    qfs.push(qf);
                    occs.push(occ);
                    gts.push(pts);
                    mask.push(keep);
                }

                for &(label, key) in &pt_arms {
                    let preds: Vec<Vec<[f64; 2]>> = s["point_preds"][key]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|tr| {
                            tr.as_array()
                                .unwrap()
                                .iter()
                                .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
                                .collect()
                        })
                        .collect();
                    let sc = score_tapvid_first_video(
                        &qfs,
                        &occs,
                        &gts,
                        &preds,
                        Some(&mask),
                        lb.scaled_w as f64,
                        lb.scaled_h as f64,
                    );
                    if sc.eval_visible > 0 {
                        if label == "DINOv3-Pt-Raw" {
                            total_eval_pts += sc.eval_visible;
                        }
                        per_arm_davg.entry(label).or_default().push(sc.delta_avg);
                        per_arm_w1_256.entry(label).or_default().push(sc.pts_within[0]);
                        per_arm_w2_256.entry(label).or_default().push(sc.pts_within[1]);
                        per_arm_w4_256.entry(label).or_default().push(sc.pts_within[2]);
                        per_arm_w8_256.entry(label).or_default().push(sc.pts_within[3]);
                        per_arm_w16_256.entry(label).or_default().push(sc.pts_within[4]);
                        per_arm_w16_in.entry(label).or_default().push(sc.within_16_input_px);
                        per_arm_w32_in.entry(label).or_default().push(sc.within_32_input_px);
                        per_arm_jit.entry(label).or_default().push(sc.jitter_p95_px);
                    }
                }
            }

            let nv = per_arm_davg.get("DINOv3-Pt-Raw").map_or(0, Vec::len);
            println!(
                "\n== Point Correspondence [subset={subset}] (TAP-Vid first mode + letterboxed input px, {nv} videos, {total_eval_pts} eval pts) =="
            );
            println!(
                "| {:16} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>9} | {:>9} | {:>9} |",
                "arm", "d_avg%", "<1%", "<2%", "<4%", "<8%", "<16@256", "<=16inpx", "<=32inpx", "jit_p95px"
            );
            for &(label, _) in &pt_arms {
                let mean_of = |m: &BTreeMap<&str, Vec<f64>>| {
                    let v = m.get(label).map(Vec::as_slice).unwrap_or(&[]);
                    if v.is_empty() {
                        0.0
                    } else {
                        v.iter().sum::<f64>() / v.len() as f64
                    }
                };
                println!(
                    "| {:16} | {:6.2}% | {:5.2}% | {:5.2}% | {:5.2}% | {:5.2}% | {:6.2}% | {:8.2}% | {:8.2}% | {:9.2} |",
                    label,
                    100.0 * mean_of(&per_arm_davg),
                    100.0 * mean_of(&per_arm_w1_256),
                    100.0 * mean_of(&per_arm_w2_256),
                    100.0 * mean_of(&per_arm_w4_256),
                    100.0 * mean_of(&per_arm_w8_256),
                    100.0 * mean_of(&per_arm_w16_256),
                    100.0 * mean_of(&per_arm_w16_in),
                    100.0 * mean_of(&per_arm_w32_in),
                    mean_of(&per_arm_jit),
                );
            }
            if nv > 0 {
                let d_avg: Vec<f64> = per_arm_davg["DINOv3-Pt-Raw"]
                    .iter()
                    .zip(&per_arm_davg["LiftFeat-Pt-Raw"])
                    .map(|(x, y)| x - y)
                    .collect();
                let d_16: Vec<f64> = per_arm_w16_in["DINOv3-Pt-Raw"]
                    .iter()
                    .zip(&per_arm_w16_in["LiftFeat-Pt-Raw"])
                    .map(|(x, y)| x - y)
                    .collect();
                let d_32: Vec<f64> = per_arm_w32_in["DINOv3-Pt-Raw"]
                    .iter()
                    .zip(&per_arm_w32_in["LiftFeat-Pt-Raw"])
                    .map(|(x, y)| x - y)
                    .collect();
                let (ma, loa, hia) = bootstrap_mean_ci(&d_avg);
                let (m16, lo16, hi16) = bootstrap_mean_ci(&d_16);
                let (m32, lo32, hi32) = bootstrap_mean_ci(&d_32);
                let verdict = |lo: f64, hi: f64| {
                    if lo > 0.0 || hi < 0.0 {
                        "CI excludes 0"
                    } else {
                        "NOT SHOWN (CI includes 0)"
                    }
                };
                println!(
                    "  paired DINOv3-Pt-Raw - LiftFeat-Pt-Raw: d_avg = {:+.2} pp [{:+.2}, {:+.2}] ({}) | <=16inpx = {:+.2} pp [{:+.2}, {:+.2}] ({}) | <=32inpx = {:+.2} pp [{:+.2}, {:+.2}] ({})",
                    100.0 * ma,
                    100.0 * loa,
                    100.0 * hia,
                    verdict(loa, hia),
                    100.0 * m16,
                    100.0 * lo16,
                    100.0 * hi16,
                    verdict(lo16, hi16),
                    100.0 * m32,
                    100.0 * lo32,
                    100.0 * hi32,
                    verdict(lo32, hi32),
                );
            }
        }
    }
    Ok(())
}

/// Pure-CPU deterministic self-checks (no GPU, no downloaded dataset).
fn run_self_check() -> Result<(), String> {
    // 1. Official TAP-Vid `first`-mode golden fixture parity check
    //    (verified against google-deepmind/tapnet@ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b).
    let qf = vec![0usize, 2usize];
    let gt_occ = vec![
        vec![false, false, false, true, false],
        vec![true, true, false, false, false],
    ];
    let p256 = |x: f64, y: f64| [x / 256.0, y / 256.0];
    let gt = vec![vec![p256(100.0, 100.0); 5], vec![p256(50.0, 50.0); 5]];
    let pred = vec![
        vec![
            p256(200.0, 200.0), // t=0 query frame: huge error MUST be excluded
            p256(100.5, 100.0), // t=1 err=0.5 (<1,2,4,8,16)
            p256(103.0, 100.0), // t=2 err=3.0 (<4,8,16)
            p256(100.0, 100.0), // t=3 occluded: excluded
            p256(110.0, 100.0), // t=4 err=10.0 (<16)
        ],
        vec![
            p256(0.0, 0.0),     // t=0 before query: excluded
            p256(0.0, 0.0),     // t=1 before query: excluded
            p256(200.0, 200.0), // t=2 query frame: huge error MUST be excluded
            p256(51.0, 50.0),   // t=3 err=1.0 EXACT -> NOT < 1, IS < 2,4,8,16
            p256(70.0, 50.0),   // t=4 err=20.0 -> miss all
        ],
    ];
    let sc = score_tapvid_first_video(&qf, &gt_occ, &gt, &pred, None, 256.0, 256.0);
    let want = [0.2, 0.4, 0.6, 0.6, 0.8];
    assert_eq!(sc.eval_visible, 5, "expected 5 evaluated visible points");
    for (k, &w) in want.iter().enumerate() {
        assert!(
            (sc.pts_within[k] - w).abs() < 1e-12,
            "TAP-Vid pts_within[{k}] mismatch: got {} want {w}",
            sc.pts_within[k],
        );
    }
    assert!(
        (sc.delta_avg - 0.52).abs() < 1e-12,
        "TAP-Vid delta_avg mismatch: got {} want 0.52",
        sc.delta_avg
    );

    // 1b. Non-square letterboxed input pixel scaling (`scaled_w=640, scaled_h=360`):
    // a vertical error of dy = 15/360 = 0.04167 is 15 px in actual input pixels (<= 16),
    // whereas a stretched 480-px height would wrongly score it as 20 px (> 16).
    let lb_qf = vec![0usize];
    let lb_occ = vec![vec![false, false, false]];
    let lb_gt = vec![vec![[0.5, 0.5]; 3]];
    let lb_pred = vec![vec![[0.5, 0.5], [0.5, 0.5 + 15.0 / 360.0], [0.5, 0.5]]];
    let lb_sc = score_tapvid_first_video(&lb_qf, &lb_occ, &lb_gt, &lb_pred, None, 640.0, 360.0);
    assert!((lb_sc.within_16_input_px - 1.0).abs() < 1e-12);
    assert!((lb_sc.jitter_p95_px - 15.0).abs() < 1e-9);

    // 2. Similarity-transform ceiling sanity checks.
    let sq = Rect {
        x0: 0.2,
        y0: 0.2,
        x1: 0.4,
        y1: 0.4,
    };
    assert!((sim_ceiling_iou(sq, sq, 640, 640) - 1.0).abs() < 1e-12);
    // Aspect ratio 1:1 -> 4:1: k = sqrt(1/4) = 0.5 -> optimal IoU = 0.5 / 1.5 = 1/3.
    let wide = Rect {
        x0: 0.1,
        y0: 0.2,
        x1: 0.9,
        y1: 0.4,
    };
    let c_wide = sim_ceiling_iou(sq, wide, 640, 640);
    assert!(
        (c_wide - (1.0 / 3.0)).abs() < 1e-6,
        "expected sim_ceiling_iou=1/3, got {c_wide}"
    );

    // 3. Letterbox round-trip across all three DAVIS aspect ratios.
    for (sw, sh) in [(854usize, 480usize), (910, 480), (1152, 480)] {
        let scale = (640.0 / sw as f64).min(480.0 / sh as f64);
        let scaled_w = (sw as f64 * scale).round() as usize;
        let scaled_h = (sh as f64 * scale).round() as usize;
        let lb = Letterbox {
            src_w: sw,
            src_h: sh,
            dst_w: 640,
            dst_h: 480,
            scaled_w,
            scaled_h,
            pad_x: (640 - scaled_w) / 2,
            pad_y: (480 - scaled_h) / 2,
        };
        let (dx, dy) = lb.orig_norm_to_dst_px(0.37, 0.61);
        assert!(lb.in_content_px(dx, dy));
        assert!(!lb.in_content_px(320.0, 2.0)); // top black bar excluded
        let (ox, oy) = lb.dst_px_to_orig_norm(dx, dy);
        assert!((ox - 0.37).abs() < 1e-12 && (oy - 0.61).abs() < 1e-12);
        let (dnx, dny) = lb.orig_norm_to_dst_norm(0.37, 0.61);
        let (onx, ony) = lb.dst_norm_to_orig_norm(dnx, dny);
        assert!((onx - 0.37).abs() < 1e-12 && (ony - 0.61).abs() < 1e-12);
        let r0 = Rect {
            x0: 0.2,
            y0: 0.3,
            x1: 0.7,
            y1: 0.8,
        };
        let r_rt = lb.dst_px_rect_to_orig_norm(lb.orig_rect_to_dst_px(r0));
        assert!((rect_iou(r0, r_rt) - 1.0).abs() < 1e-12);
    }

    // 4. Synthetic moving foreground over static background: proves By::Own tracks the moving
    //    box while By::Whole stays on the static background, and abstention scores 0 IoU.
    let mut ref_pts = Vec::new();
    let mut ref_descs = Vec::new();
    let mut live_pts = Vec::new();
    let mut live_descs = Vec::new();
    let ch = 8usize;
    let make_desc = |id: usize| -> Vec<f64> {
        let mut v: Vec<f64> = (0..ch).map(|c| ((id * 17 + c * 31) as f64 * 0.37).sin()).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-9);
        for x in &mut v {
            *x /= norm;
        }
        v
    };
    // 20 static background points outside [100..200, 100..200].
    for k in 0..20 {
        let x = 20.0 + (k % 5) as f64 * 120.0;
        let y = 300.0 + (k / 5) as f64 * 35.0;
        let d = make_desc(k + 1);
        ref_pts.push(Point { x, y });
        live_pts.push(Point { x, y });
        ref_descs.extend_from_slice(&d);
        live_descs.extend_from_slice(&d);
    }
    // 10 foreground points inside [100..200, 100..200] that move by (+150, +40).
    for k in 0..10 {
        let x = 110.0 + (k % 5) as f64 * 18.0;
        let y = 120.0 + (k / 5) as f64 * 40.0;
        let d = make_desc(100 + k);
        ref_pts.push(Point { x, y });
        live_pts.push(Point {
            x: x + 150.0,
            y: y + 40.0,
        });
        ref_descs.extend_from_slice(&d);
        live_descs.extend_from_slice(&d);
    }
    let rf = Features::from_points(ref_pts, ref_descs, ch);
    let lf = Features::from_points(live_pts, live_descs, ch);
    let tracker = Tracker::new(rf, Settings::default());
    let b0 = Rect {
        x0: 100.0,
        y0: 100.0,
        x1: 200.0,
        y1: 200.0,
    };
    let followed = tracker.follow(&lf, &[b0])[0].clone().expect("box followed");
    assert_eq!(followed.by, By::Own);
    let want_box = Rect {
        x0: 250.0,
        y0: 140.0,
        x1: 350.0,
        y1: 240.0,
    };
    assert!((rect_iou(followed.rect, want_box) - 1.0).abs() < 1e-6);

    // 5. Bootstrap CI sanity check.
    let (m0, lo0, hi0) = bootstrap_mean_ci(&[0.0; 10]);
    assert_eq!((m0, lo0, hi0), (0.0, 0.0, 0.0));
    let (m1, lo1, hi1) = bootstrap_mean_ci(&[0.1; 10]);
    assert!((m1 - 0.1).abs() < 1e-12 && (lo1 - 0.1).abs() < 1e-12 && (hi1 - 0.1).abs() < 1e-12);

    println!("track_compare --self-check: ALL CHECKS PASSED.");
    Ok(())
}

#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
mod gpu {
    use super::*;
    use barz_mlx::Device;
    use barz_track::dinov3::mlx::{Dinov3Mlx, Dtype};
    use barz_track::dinov3::{Rgb8, preprocess};
    use barz_track::liftfeat::{ImageTracker, Lie, LiftFeat, NET_CHANNELS, NET_HEIGHT, NET_WIDTH};
    use std::io::{BufWriter, Write};
    use std::time::Instant;

    fn load_png_rgb(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut decoder = png::Decoder::new(BufReader::new(f));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder
            .read_info()
            .map_err(|e| format!("png info {}: {e}", path.display()))?;
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("png decode {}: {e}", path.display()))?;
        let bytes = &buf[..info.buffer_size()];
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect(),
            png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
            png::ColorType::GrayscaleAlpha => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[0], p[0]])
                .collect(),
            other => return Err(format!("unsupported PNG color type {other:?}")),
        };
        Ok((rgb, info.width as usize, info.height as usize))
    }

    /// Runs `Tracker::follow` on cached LiftFeat features + `Lie` mapping (identical to
    /// `ImageTracker::follow` without re-running the network).
    fn follow_liftfeat_cached(
        tracker: &Tracker,
        live: &Features,
        lie: Lie,
        boxes_dst_norm: &[Rect],
    ) -> Vec<Option<barz_track::Followed>> {
        let rects: Vec<Rect> = boxes_dst_norm
            .iter()
            .map(|b| {
                let ((xa, ya), (xb, yb)) = (lie.to_net(b.x0, b.y0), lie.to_net(b.x1, b.y1));
                Rect {
                    x0: xa.min(xb),
                    y0: ya.min(yb),
                    x1: xa.max(xb),
                    y1: ya.max(yb),
                }
            })
            .collect();
        let point = |p: Point| {
            let (x, y) = lie.out_of_net(p.x, p.y);
            Point { x, y }
        };
        tracker
            .follow(live, &rects)
            .into_iter()
            .map(|found| {
                found.map(|found| {
                    let (a, b) = (
                        point(Point {
                            x: found.rect.x0,
                            y: found.rect.y0,
                        }),
                        point(Point {
                            x: found.rect.x1,
                            y: found.rect.y1,
                        }),
                    );
                    barz_track::Followed {
                        rect: Rect {
                            x0: a.x.min(b.x),
                            y0: a.y.min(b.y),
                            x1: a.x.max(b.x),
                            y1: a.y.max(b.y),
                        },
                        corners: found.corners.map(point),
                        by: found.by,
                        agreed: found.agreed,
                    }
                })
            })
            .collect()
    }

    struct DinoFrame {
        features: Features,
        points: Vec<Point>,
        descs: Vec<f64>,
        channels: usize,
        ms: f64,
    }

    /// Extracts unit-length DINOv3 patch descriptors and canvas-pixel centers for non-padding
    /// patches inside `lb` (for `480×640`, `30×40` patches at stride 16).
    fn dinov3_frame_features(
        dino: &mut Dinov3Mlx,
        rgb: &[u8],
        width: usize,
        height: usize,
        lb: Letterbox,
    ) -> Result<DinoFrame, String> {
        let t0 = Instant::now();
        let nchw = preprocess(
            Rgb8 {
                width,
                height,
                pixels: rgb,
            },
            height,
            width,
            dino.preprocess_config(),
        )
        .map_err(|e| e.to_string())?;
        let feat = dino.forward_nchw(&nchw, height, width).map_err(|e| e.to_string())?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let p = dino.config().patch_size as f64;
        let ch = feat.width;
        let mut pts = Vec::with_capacity(feat.height_patches * feat.width_patches);
        let mut descs = Vec::with_capacity(feat.height_patches * feat.width_patches * ch);
        for py in 0..feat.height_patches {
            let cy = (py as f64 + 0.5) * p;
            for px in 0..feat.width_patches {
                let cx = (px as f64 + 0.5) * p;
                if !lb.in_content_px(cx, cy) {
                    continue;
                }
                let idx = (py * feat.width_patches + px) * ch;
                let row = &feat.patches[idx..idx + ch];
                let norm = row
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                pts.push(Point { x: cx, y: cy });
                for &v in row {
                    descs.push(v as f64 / norm);
                }
            }
        }
        let features = Features::from_points(pts.clone(), descs.clone(), ch);
        Ok(DinoFrame {
            features,
            points: pts,
            descs,
            channels: ch,
            ms,
        })
    }

    /// Builds valid (non-letterbox) LiftFeat `60×80` descriptor grid points & unit-length
    /// descriptors for raw point correspondence.
    fn liftfeat_valid_grid(grid: &[f32], lb: Letterbox) -> (Vec<Point>, Vec<f64>) {
        let gh = NET_HEIGHT / barz_track::CELL;
        let gw = NET_WIDTH / barz_track::CELL;
        let mut pts = Vec::with_capacity(gh * gw);
        let mut descs = Vec::with_capacity(gh * gw * NET_CHANNELS);
        for cy in 0..gh {
            let y = (cy as f64 + 0.5) * barz_track::CELL as f64;
            for cx in 0..gw {
                let x = (cx as f64 + 0.5) * barz_track::CELL as f64;
                if !lb.in_content_px(x, y) {
                    continue;
                }
                let mut sq = 0.0f64;
                let start = descs.len();
                for c in 0..NET_CHANNELS {
                    let v = f64::from(grid[(c * gh + cy) * gw + cx]);
                    sq += v * v;
                    descs.push(v);
                }
                let norm = sq.sqrt().max(1e-12);
                for v in &mut descs[start..] {
                    *v /= norm;
                }
                pts.push(Point { x, y });
            }
        }
        (pts, descs)
    }

    /// Nearest-grid-point descriptor lookup for a query coordinate in canvas pixel space.
    fn nearest_descriptor(qx: f64, qy: f64, pts: &[Point], descs: &[f64], ch: usize) -> Vec<f64> {
        let mut best_i = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (i, p) in pts.iter().enumerate() {
            let d2 = (p.x - qx).powi(2) + (p.y - qy).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = i;
            }
        }
        descs[best_i * ch..(best_i + 1) * ch].to_vec()
    }

    /// Translates an RGB image by `(dx, dy)` pixels (clamping at borders) for synthetic controls.
    fn shift_rgb(rgb: &[u8], w: usize, h: usize, dx: isize, dy: isize) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        for y in 0..h {
            let sy = (y as isize - dy).clamp(0, h as isize - 1) as usize;
            for x in 0..w {
                let sx = (x as isize - dx).clamp(0, w as isize - 1) as usize;
                let di = (y * w + x) * 3;
                let si = (sy * w + sx) * 3;
                out[di..di + 3].copy_from_slice(&rgb[si..si + 3]);
            }
        }
        out
    }

    /// Resizes an RGB image via nearest-neighbor to `(dst_w, dst_h)` for synthetic controls.
    fn resize_nn(rgb: &[u8], w: usize, h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
        let mut out = vec![0u8; dst_w * dst_h * 3];
        for y in 0..dst_h {
            let sy = (y * h / dst_h).min(h - 1);
            for x in 0..dst_w {
                let sx = (x * w / dst_w).min(w - 1);
                let di = (y * dst_w + x) * 3;
                let si = (sy * w + sx) * 3;
                out[di..di + 3].copy_from_slice(&rgb[si..si + 3]);
            }
        }
        out
    }

    pub fn run_synthetic_gpu(liftfeat_path: &Path, dinov3_dir: &Path, image_path: &Path) -> Result<(), String> {
        let (src_rgb, src_w, src_h) = load_png_rgb(image_path)?;
        let mut lf = LiftFeat::load(liftfeat_path, true)?;
        let mut img_tracker = ImageTracker::load(liftfeat_path, true)?;
        let mut dino = Dinov3Mlx::load(dinov3_dir, Device::Gpu, Dtype::Float16).map_err(|e| e.to_string())?;

        // 1. Parity with `ImageTracker::follow` on BOTH landscape (640x480, Lie=false)
        //    and portrait (480x640, Lie=true)!
        for (w, h, label) in [(640usize, 480usize, "landscape"), (480usize, 640usize, "portrait")] {
            let f0 = resize_nn(&src_rgb, src_w, src_h, w, h);
            let f1 = shift_rgb(&f0, w, h, 32, -24);
            let test_box = Rect {
                x0: 0.25,
                y0: 0.25,
                x1: 0.70,
                y1: 0.70,
            };
            img_tracker.reference(&f0, w, h)?;
            let expected = img_tracker.follow(&f1, w, h, &[test_box])?;

            let lie = Lie::of(w, h);
            assert_eq!(lie.transposed, h > w);
            let (feat0, _, _) = lf.features_with_grid(&f0, w, h, lie)?;
            let (feat1, _, _) = lf.features_with_grid(&f1, w, h, lie)?;
            let tracker = Tracker::new(feat0, Settings::default());
            let got = follow_liftfeat_cached(&tracker, &feat1, lie, &[test_box]);
            assert_eq!(
                got, expected.boxes,
                "cached LiftFeat path must match ImageTracker::follow bit-for-bit on {label}"
            );
            let f_box = got[0].as_ref().expect("synthetic shift box found");
            let want_shifted = Rect {
                x0: 0.25 + 32.0 / w as f64,
                y0: 0.25 - 24.0 / h as f64,
                x1: 0.70 + 32.0 / w as f64,
                y1: 0.70 - 24.0 / h as f64,
            };
            let iou = rect_iou(f_box.rect, want_shifted);
            assert!(iou > 0.90, "{label} LiftFeat synthetic shift IoU too low: {iou}");
            println!(
                "  synthetic parity [{label}, transposed={}]: EXACT MATCH with ImageTracker::follow (IoU={iou:.4}, by={:?}, agreed={})",
                lie.transposed, f_box.by, f_box.agreed
            );
        }

        // 2. DINOv3-Ref sanity check on the same 480x640 shift (+32, -24).
        let f0 = resize_nn(&src_rgb, src_w, src_h, 640, 480);
        let f1 = shift_rgb(&f0, 640, 480, 32, -24);
        let lb = Letterbox {
            src_w: 640,
            src_h: 480,
            dst_w: 640,
            dst_h: 480,
            scaled_w: 640,
            scaled_h: 480,
            pad_x: 0,
            pad_y: 0,
        };
        let df0 = dinov3_frame_features(&mut dino, &f0, 640, 480, lb)?;
        let df1 = dinov3_frame_features(&mut dino, &f1, 640, 480, lb)?;
        let dino_settings = Settings {
            min_similarity: DEFAULT_DINO_MIN_SIM,
            inlier_pixels: DEFAULT_DINO_INLIER_PX,
            min_inliers: DEFAULT_DINO_MIN_INLIERS,
            ..Settings::default()
        };
        let dino_tracker = Tracker::new(df0.features, dino_settings);
        let b0_px = Rect {
            x0: 0.25 * 640.0,
            y0: 0.25 * 480.0,
            x1: 0.70 * 640.0,
            y1: 0.70 * 480.0,
        };
        let followed = dino_tracker.follow(&df1.features, &[b0_px])[0]
            .clone()
            .expect("DINOv3 synthetic shift box found");
        let got_norm = lb.dst_px_rect_to_orig_norm(followed.rect);
        let want_shifted = Rect {
            x0: 0.25 + 32.0 / 640.0,
            y0: 0.25 - 24.0 / 480.0,
            x1: 0.70 + 32.0 / 640.0,
            y1: 0.70 - 24.0 / 480.0,
        };
        let iou = rect_iou(got_norm, want_shifted);
        assert!(iou > 0.90, "DINOv3 synthetic shift IoU too low: {iou}");
        println!(
            "  synthetic DINOv3-Ref [480x640 shift (+32,-24)]: IoU={iou:.4}, by={:?}, agreed={} (f0={:.2}ms f1={:.2}ms)",
            followed.by, followed.agreed, df0.ms, df1.ms
        );
        println!("track_compare --synthetic-gpu: ALL CHECKS PASSED.");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_record(
        prepared_dir: &Path,
        split: &str,
        liftfeat_path: &Path,
        dinov3_dir: &Path,
        out_path: &Path,
        limit: Option<usize>,
        dino_min_sim: f64,
        dino_inlier_px: f64,
        dino_min_inliers: usize,
        lf_min_sim: f64,
        lf_inlier_px: f64,
        lf_min_inliers: usize,
        sweep_train: bool,
    ) -> Result<(), String> {
        if sweep_train && split != "train_tune" {
            return Err("--sweep-train is only permitted on split=train_tune (never tune on val)".into());
        }
        let manifest_path = prepared_dir.join("manifest.json");
        let manifest: Value = serde_json::from_reader(BufReader::new(
            File::open(&manifest_path).map_err(|e| format!("open {}: {e}", manifest_path.display()))?,
        ))
        .map_err(|e| format!("parse manifest: {e}"))?;

        let seq_list = manifest[split]["sequences"]
            .as_array()
            .ok_or_else(|| format!("split '{split}' not found in manifest"))?;
        let seq_count = limit.map_or(seq_list.len(), |l| l.min(seq_list.len()));

        let mut lf = LiftFeat::load(liftfeat_path, true)?;
        let mut img_tracker = ImageTracker::load(liftfeat_path, true)?;
        let mut dino = Dinov3Mlx::load(dinov3_dir, Device::Gpu, Dtype::Float16).map_err(|e| e.to_string())?;

        // Warm up both models once on the first frame of the first sequence so timings reflect steady state.
        {
            let f0_rel = seq_list[0]["frames"][0].as_str().ok_or("missing frame 0")?;
            let (rgb, w, h) = load_png_rgb(&prepared_dir.join(f0_rel))?;
            let lb = Letterbox::from_json(&seq_list[0]["letterbox"])?;
            let _ = lf.features_with_grid(&rgb, w, h, Lie::of(w, h))?;
            let _ = dinov3_frame_features(&mut dino, &rgb, w, h, lb)?;
        }

        let dino_settings = Settings {
            min_similarity: dino_min_sim,
            inlier_pixels: dino_inlier_px,
            min_inliers: dino_min_inliers,
            ..Settings::default()
        };
        let lf_tuned_settings = Settings {
            min_similarity: lf_min_sim,
            inlier_pixels: lf_inlier_px,
            min_inliers: lf_min_inliers,
            ..Settings::default()
        };

        let mut writer =
            BufWriter::new(File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?);
        let header = json!({
            "kind": "header",
            "split": split,
            "davis_zip_sha256": manifest["davis_zip_sha256"],
            "tapvid_zip_sha256": manifest["tapvid_zip_sha256"],
            "davis_license": manifest["davis_license"],
            "tapvid_annotations_license": manifest["tapvid_annotations_license"],
            "models": {
                "liftfeat": { "path": liftfeat_path.display().to_string(), "runtime": "litert-gpu-fp32", "size": "480x640" },
                "dinov3": { "path": dinov3_dir.display().to_string(), "runtime": "mlx-gpu-fp16", "size": "480x640", "patches": "30x40" },
            },
            "settings": {
                "liftfeat": { "min_similarity": Settings::default().min_similarity, "inlier_pixels": Settings::default().inlier_pixels, "min_inliers": Settings::default().min_inliers },
                "liftfeat_tuned": { "min_similarity": lf_min_sim, "inlier_pixels": lf_inlier_px, "min_inliers": lf_min_inliers, "content_filtered": true },
                "dinov3": { "min_similarity": dino_min_sim, "inlier_pixels": dino_inlier_px, "min_inliers": dino_min_inliers, "content_filtered": true },
            },
        });
        writeln!(writer, "{header}").map_err(|e| e.to_string())?;

        // For --sweep-train, accumulate LiftFeat (content-filtered) per-sequence IoU across the
        // 6 train clips over both a matched 27-point grid and a widened edge-check grid.
        // DINOv3 is NOT re-swept once frozen.
        let lf_sweep_27: Vec<(f64, f64, usize)> = if sweep_train {
            let mut g = Vec::new();
            for &sim in &[0.60, 0.70, 0.80] {
                for &px in &[6.0, 16.0, 32.0] {
                    for &min_in in &[3usize, 4, 6] {
                        g.push((sim, px, min_in));
                    }
                }
            }
            g
        } else {
            Vec::new()
        };
        let lf_sweep_wide: Vec<(f64, f64, usize)> = if sweep_train {
            let mut g = Vec::new();
            for &sim in &[0.40, 0.50, 0.60, 0.70, 0.80] {
                for &px in &[6.0, 12.0, 16.0, 24.0, 32.0, 48.0] {
                    for &min_in in &[3usize, 4, 6] {
                        g.push((sim, px, min_in));
                    }
                }
            }
            g
        } else {
            Vec::new()
        };
        let mut lf_scores_wide: Vec<Vec<f64>> = vec![Vec::new(); lf_sweep_wide.len()];
        let mut parity_checked = false;

        let wall_start = Instant::now();
        for (seq_idx, seq) in seq_list.iter().take(seq_count).enumerate() {
            let seq_t0 = Instant::now();
            let name = seq["name"].as_str().ok_or("missing seq name")?;
            let lb = Letterbox::from_json(&seq["letterbox"])?;
            let frame_rels = seq["frames"].as_array().ok_or("missing frames")?;
            let n_frames = frame_rels.len();
            let lie = Lie::of(lb.dst_w, lb.dst_h);

            // Extract LiftFeat and DINOv3 features ONCE per frame for this sequence.
            let mut lf_feats = Vec::with_capacity(n_frames);
            let mut lf_feats_cropped = Vec::with_capacity(n_frames);
            let mut lf_grids = Vec::with_capacity(n_frames);
            let mut lf_total_ms = Vec::with_capacity(n_frames);
            let mut lf_run_ms = Vec::with_capacity(n_frames);
            let mut lf_kp_total = 0u64;
            let mut lf_kp_outside = 0u64;
            let mut lf_kp_seam8 = 0u64;
            let mut dv_feats = Vec::with_capacity(n_frames);
            let mut dv_pts_all = Vec::with_capacity(n_frames);
            let mut dv_descs_all = Vec::with_capacity(n_frames);
            let mut dv_ch = 0usize;
            let mut dv_ms = Vec::with_capacity(n_frames);
            let mut frame0_rgb_opt: Option<Vec<u8>> = None;
            let mut frame1_rgb_opt: Option<Vec<u8>> = None;

            for (t, rel) in frame_rels.iter().enumerate() {
                let p = prepared_dir.join(rel.as_str().ok_or("frame str")?);
                let (rgb, w, h) = load_png_rgb(&p)?;
                assert_eq!((w, h), (lb.dst_w, lb.dst_h));
                if !parity_checked && t == 0 {
                    frame0_rgb_opt = Some(rgb.clone());
                } else if !parity_checked && t == 1 {
                    frame1_rgb_opt = Some(rgb.clone());
                }
                let lf_t0 = Instant::now();
                let (feat, grid, ms_run) = lf.features_with_grid(&rgb, w, h, lie)?;
                let ms_total = lf_t0.elapsed().as_secs_f64() * 1e3;
                for &pt in &feat.points {
                    lf_kp_total += 1;
                    if !lb.in_content_px(pt.x, pt.y) {
                        lf_kp_outside += 1;
                    } else if lb.near_letterbox_seam_px(pt.x, pt.y, 8.0) {
                        lf_kp_seam8 += 1;
                    }
                }
                let cropped = feat.retain(|pt| lb.in_content_px(pt.x, pt.y));
                lf_feats.push(feat);
                lf_feats_cropped.push(cropped);
                lf_grids.push(grid);
                lf_total_ms.push(ms_total);
                lf_run_ms.push(ms_run);

                let df = dinov3_frame_features(&mut dino, &rgb, w, h, lb)?;
                dv_ch = df.channels;
                dv_feats.push(df.features);
                dv_pts_all.push(df.points);
                dv_descs_all.push(df.descs);
                dv_ms.push(df.ms);
            }

            // Parse GT boxes.
            let objects = seq["objects"].as_array().ok_or("missing objects")?;
            let mut gt_boxes_per_obj: Vec<Vec<Option<Rect>>> = Vec::with_capacity(objects.len());
            let mut area_f0s: Vec<f64> = Vec::with_capacity(objects.len());
            let mut f0_dst_norm: Vec<Rect> = Vec::with_capacity(objects.len());
            let mut f0_dst_px: Vec<Rect> = Vec::with_capacity(objects.len());
            for obj in objects {
                area_f0s.push(obj["area_f0"].as_f64().unwrap_or(0.0));
                let boxes: Vec<Option<Rect>> = obj["boxes"].as_array().unwrap().iter().map(rect_from_json).collect();
                let b0 = boxes[0].ok_or_else(|| format!("object missing frame 0 in {name}"))?;
                let (x0, y0) = lb.orig_norm_to_dst_norm(b0.x0, b0.y0);
                let (x1, y1) = lb.orig_norm_to_dst_norm(b0.x1, b0.y1);
                f0_dst_norm.push(Rect { x0, y0, x1, y1 });
                f0_dst_px.push(lb.orig_rect_to_dst_px(b0));
                gt_boxes_per_obj.push(boxes);
            }

            // Parity check against `ImageTracker::follow` on frame 0 -> 1 of the first sequence!
            if !parity_checked && let (Some(f0_rgb), Some(f1_rgb)) = (frame0_rgb_opt, frame1_rgb_opt) {
                img_tracker.reference(&f0_rgb, lb.dst_w, lb.dst_h)?;
                let direct = img_tracker.follow(&f1_rgb, lb.dst_w, lb.dst_h, &f0_dst_norm)?;
                let cached_tracker = Tracker::new(lf_feats[0].clone(), Settings::default());
                let cached = follow_liftfeat_cached(&cached_tracker, &lf_feats[1], lie, &f0_dst_norm);
                assert_eq!(
                    cached, direct.boxes,
                    "cached LiftFeat path diverged from ImageTracker::follow on {name} frame 1"
                );
                parity_checked = true;
            }

            // Run box tracking arms (frame 0 reference).
            let lf_tracker = Tracker::new(lf_feats[0].clone(), Settings::default());
            let lf_crop_tracker = Tracker::new(lf_feats_cropped[0].clone(), Settings::default());
            let lf_tuned_tracker = Tracker::new(lf_feats_cropped[0].clone(), lf_tuned_settings);
            let dv_tracker = Tracker::new(dv_feats[0].clone(), dino_settings);
            let n_objs = gt_boxes_per_obj.len();
            let mut nm_preds: Vec<Vec<Value>> = vec![Vec::with_capacity(n_frames); n_objs];
            let mut lf_preds: Vec<Vec<Value>> = vec![Vec::with_capacity(n_frames); n_objs];
            let mut lf_crop_preds: Vec<Vec<Value>> = vec![Vec::with_capacity(n_frames); n_objs];
            let mut lf_tuned_preds: Vec<Vec<Value>> = vec![Vec::with_capacity(n_frames); n_objs];
            let mut dv_preds: Vec<Vec<Value>> = vec![Vec::with_capacity(n_frames); n_objs];

            let push_lf = |out: &mut Vec<Value>, step: &Option<barz_track::Followed>| match step {
                Some(f) => {
                    let (ox0, oy0) = lb.dst_norm_to_orig_norm(f.rect.x0, f.rect.y0);
                    let (ox1, oy1) = lb.dst_norm_to_orig_norm(f.rect.x1, f.rect.y1);
                    let r = Rect {
                        x0: ox0.min(ox1).clamp(0.0, 1.0),
                        y0: oy0.min(oy1).clamp(0.0, 1.0),
                        x1: ox0.max(ox1).clamp(0.0, 1.0),
                        y1: oy0.max(oy1).clamp(0.0, 1.0),
                    };
                    out.push(json!({ "rect": rect_to_json(r), "by": f.by.name() }));
                }
                None => out.push(Value::Null),
            };

            for t in 0..n_frames {
                let lf_step = if t == 0 {
                    vec![None; n_objs]
                } else {
                    follow_liftfeat_cached(&lf_tracker, &lf_feats[t], lie, &f0_dst_norm)
                };
                let lf_crop_step = if t == 0 {
                    vec![None; n_objs]
                } else {
                    follow_liftfeat_cached(&lf_crop_tracker, &lf_feats_cropped[t], lie, &f0_dst_norm)
                };
                let lf_tuned_step = if t == 0 {
                    vec![None; n_objs]
                } else {
                    follow_liftfeat_cached(&lf_tuned_tracker, &lf_feats_cropped[t], lie, &f0_dst_norm)
                };
                let dv_step = if t == 0 {
                    vec![None; n_objs]
                } else {
                    dv_tracker.follow(&dv_feats[t], &f0_dst_px)
                };
                for oi in 0..n_objs {
                    let b0 = gt_boxes_per_obj[oi][0].unwrap();
                    nm_preds[oi].push(json!({ "rect": rect_to_json(b0), "by": "own" }));

                    if t == 0 {
                        lf_preds[oi].push(json!({ "rect": rect_to_json(b0), "by": "own" }));
                        lf_crop_preds[oi].push(json!({ "rect": rect_to_json(b0), "by": "own" }));
                        lf_tuned_preds[oi].push(json!({ "rect": rect_to_json(b0), "by": "own" }));
                        dv_preds[oi].push(json!({ "rect": rect_to_json(b0), "by": "own" }));
                    } else {
                        push_lf(&mut lf_preds[oi], &lf_step[oi]);
                        push_lf(&mut lf_crop_preds[oi], &lf_crop_step[oi]);
                        push_lf(&mut lf_tuned_preds[oi], &lf_tuned_step[oi]);
                        match &dv_step[oi] {
                            Some(f) => {
                                let r = lb.dst_px_rect_to_orig_norm(f.rect);
                                dv_preds[oi].push(json!({ "rect": rect_to_json(r), "by": f.by.name() }));
                            }
                            None => dv_preds[oi].push(Value::Null),
                        }
                    }
                }
            }

            // Optional train-only sweep over content-filtered LiftFeat-Tuned RANSAC settings.
            if sweep_train {
                for (ci, &(sim, px, min_in)) in lf_sweep_wide.iter().enumerate() {
                    let st = Settings {
                        min_similarity: sim,
                        inlier_pixels: px,
                        min_inliers: min_in,
                        ..Settings::default()
                    };
                    let tr = Tracker::new(lf_feats_cropped[0].clone(), st);
                    let mut preds_by_obj: Vec<Vec<BoxPred>> = vec![Vec::with_capacity(n_frames); n_objs];
                    for (t, lf_t) in lf_feats_cropped.iter().enumerate() {
                        if t == 0 {
                            for (oi, po) in preds_by_obj.iter_mut().enumerate() {
                                po.push(BoxPred {
                                    rect: gt_boxes_per_obj[oi][0],
                                    by: Some("own".into()),
                                });
                            }
                            continue;
                        }
                        let step = follow_liftfeat_cached(&tr, lf_t, lie, &f0_dst_norm);
                        for (oi, f) in step.into_iter().enumerate() {
                            preds_by_obj[oi].push(match f {
                                Some(fl) => {
                                    let (ox0, oy0) = lb.dst_norm_to_orig_norm(fl.rect.x0, fl.rect.y0);
                                    let (ox1, oy1) = lb.dst_norm_to_orig_norm(fl.rect.x1, fl.rect.y1);
                                    BoxPred {
                                        rect: Some(Rect {
                                            x0: ox0.min(ox1).clamp(0.0, 1.0),
                                            y0: oy0.min(oy1).clamp(0.0, 1.0),
                                            x1: ox0.max(ox1).clamp(0.0, 1.0),
                                            y1: oy0.max(oy1).clamp(0.0, 1.0),
                                        }),
                                        by: Some(fl.by.name().into()),
                                    }
                                }
                                None => BoxPred { rect: None, by: None },
                            });
                        }
                    }
                    let m = score_box_video(&gt_boxes_per_obj, &preds_by_obj, false, lb.src_w, lb.src_h);
                    lf_scores_wide[ci].push(m.mean_iou);
                }
            }

            // Run raw point correspondence arms when TAP-Vid point tracks are present.
            let point_preds_json = if let Some(tracks) = seq["point_tracks"].as_array() {
                // Precompute valid (non-letterbox) LiftFeat descriptor grids per frame.
                let mut lf_grid_pts = Vec::with_capacity(n_frames);
                let mut lf_grid_descs = Vec::with_capacity(n_frames);
                for g in &lf_grids {
                    let (pts, descs) = liftfeat_valid_grid(g, lb);
                    lf_grid_pts.push(pts);
                    lf_grid_descs.push(descs);
                }

                let mut nm_pt_all = Vec::with_capacity(tracks.len());
                let mut lf_pt_all = Vec::with_capacity(tracks.len());
                let mut dv_pt_all = Vec::with_capacity(tracks.len());

                for tr in tracks {
                    let qf = tr["first_visible"].as_u64().unwrap() as usize;
                    let pts = tr["points"].as_array().unwrap();
                    let qx_orig = pts[qf][0].as_f64().unwrap();
                    let qy_orig = pts[qf][1].as_f64().unwrap();
                    let (qx_px, qy_px) = lb.orig_norm_to_dst_px(qx_orig, qy_orig);

                    // Query LiftFeat descriptor at first visible frame via bilinear `describe` on the grid.
                    let qx_i = (qx_px.round() as isize).clamp(0, NET_WIDTH as isize - 1) as usize;
                    let qy_i = (qy_px.round() as isize).clamp(0, NET_HEIGHT as isize - 1) as usize;
                    let lf_q =
                        barz_track::describe(&lf_grids[qf], NET_CHANNELS, NET_HEIGHT, NET_WIDTH, &[(qx_i, qy_i)]);
                    // Query DINOv3 patch descriptor at nearest valid patch center on first visible frame.
                    let dv_q = nearest_descriptor(qx_px, qy_px, &dv_pts_all[qf], &dv_descs_all[qf], dv_ch);

                    let mut nm_tr = Vec::with_capacity(n_frames);
                    let mut lf_tr = Vec::with_capacity(n_frames);
                    let mut dv_tr = Vec::with_capacity(n_frames);
                    for t in 0..n_frames {
                        nm_tr.push(json!([qx_orig, qy_orig]));
                        if t <= qf {
                            lf_tr.push(json!([qx_orig, qy_orig]));
                            dv_tr.push(json!([qx_orig, qy_orig]));
                        } else {
                            let lp = match_point_raw(&lf_q, &lf_grid_pts[t], &lf_grid_descs[t], NET_CHANNELS);
                            let (lox, loy) = lb.dst_px_to_orig_norm(lp.x, lp.y);
                            lf_tr.push(json!([lox.clamp(0.0, 1.0), loy.clamp(0.0, 1.0)]));

                            let dp = match_point_raw(&dv_q, &dv_pts_all[t], &dv_descs_all[t], dv_ch);
                            let (dox, doy) = lb.dst_px_to_orig_norm(dp.x, dp.y);
                            dv_tr.push(json!([dox.clamp(0.0, 1.0), doy.clamp(0.0, 1.0)]));
                        }
                    }
                    nm_pt_all.push(Value::Array(nm_tr));
                    lf_pt_all.push(Value::Array(lf_tr));
                    dv_pt_all.push(Value::Array(dv_tr));
                }
                json!({
                    "no_motion_pt": nm_pt_all,
                    "liftfeat_pt_raw": lf_pt_all,
                    "dinov3_pt_raw": dv_pt_all,
                })
            } else {
                Value::Null
            };

            let gt_boxes_json: Vec<Value> = gt_boxes_per_obj
                .iter()
                .map(|o| Value::Array(o.iter().map(|b| b.map_or(Value::Null, rect_to_json)).collect()))
                .collect();

            let rec = json!({
                "kind": "sequence",
                "name": name,
                "num_frames": n_frames,
                "letterbox": lb.to_json(),
                "area_f0s": area_f0s,
                "gt_boxes": gt_boxes_json,
                "liftfeat_keypoints": {
                    "total": lf_kp_total,
                    "outside_content": lf_kp_outside,
                    "near_seam_8px": lf_kp_seam8,
                },
                "box_preds": {
                    "no_motion": nm_preds,
                    "liftfeat_ref": lf_preds,
                    "liftfeat_ref_cropped": lf_crop_preds,
                    "liftfeat_tuned": lf_tuned_preds,
                    "dinov3_ref": dv_preds,
                },
                "point_tracks": seq["point_tracks"],
                "point_preds": point_preds_json,
                "timings_ms": {
                    "liftfeat_total": lf_total_ms,
                    "liftfeat_run": lf_run_ms,
                    "dinov3": dv_ms,
                },
            });
            writeln!(writer, "{rec}").map_err(|e| e.to_string())?;
            eprintln!(
                "  [{}/{}] {:20} frames={:3} objs={} wall={:.2}s",
                seq_idx + 1,
                seq_count,
                name,
                n_frames,
                n_objs,
                seq_t0.elapsed().as_secs_f64()
            );
        }
        writer.flush().map_err(|e| e.to_string())?;
        eprintln!(
            "recorded {} sequences to {} in {:.1}s",
            seq_count,
            out_path.display(),
            wall_start.elapsed().as_secs_f64()
        );

        if sweep_train {
            let mut rows_wide: Vec<(f64, f64, f64, usize)> = lf_sweep_wide
                .iter()
                .zip(&lf_scores_wide)
                .map(|(&(sim, px, min_in), sc)| {
                    let m = sc.iter().sum::<f64>() / sc.len().max(1) as f64;
                    (m, sim, px, min_in)
                })
                .collect();
            rows_wide.sort_by(|a, b| b.0.total_cmp(&a.0));

            println!(
                "\n== Train-Split Sweep (LiftFeat-Tuned content-filtered, matched 27-point grid, {seq_count} train_tune sequences) =="
            );
            let mut rows_27: Vec<(f64, f64, f64, usize)> = rows_wide
                .iter()
                .copied()
                .filter(|&(_, sim, px, min_in)| lf_sweep_27.contains(&(sim, px, min_in)))
                .collect();
            rows_27.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (m, sim, px, min_in) in rows_27.iter().take(12) {
                println!("  min_sim={sim:.2} inlier_px={px:4.1} min_inliers={min_in} -> meanIoU={m:.4}");
            }

            println!(
                "\n== Train-Split Sweep (LiftFeat-Tuned widened edge-check, top 15 of {}, {seq_count} train_tune sequences) ==",
                rows_wide.len()
            );
            for (m, sim, px, min_in) in rows_wide.iter().take(15) {
                println!("  min_sim={sim:.2} inlier_px={px:4.1} min_inliers={min_in} -> meanIoU={m:.4}");
            }
        }
        Ok(())
    }
}

fn usage() -> ! {
    eprintln!(
        "usage:\n  \
         track_compare --self-check\n  \
         track_compare --score <predictions.jsonl>\n  \
         track_compare --synthetic-gpu <liftfeat.tflite> <dinov3_dir> <image.png>\n  \
         track_compare --record <prepared_dir> <split> <liftfeat.tflite> <dinov3_dir> <out.jsonl> \
         [--limit N] [--dino-min-sim F] [--dino-inlier-px F] [--dino-min-inliers N] \
         [--lf-min-sim F] [--lf-inlier-px F] [--lf-min-inliers N] [--sweep-train]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
    };
    let res = match cmd {
        "--self-check" => run_self_check(),
        "--score" => {
            if args.len() != 2 {
                usage();
            }
            score_jsonl(Path::new(&args[1]))
        }
        "--synthetic-gpu" => {
            #[cfg(all(
                feature = "litert",
                feature = "mlx",
                any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
            ))]
            {
                if args.len() != 4 {
                    usage();
                }
                gpu::run_synthetic_gpu(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3]))
            }
            #[cfg(not(all(
                feature = "litert",
                feature = "mlx",
                any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
            )))]
            {
                Err("--synthetic-gpu requires macOS with `--features litert,mlx`".into())
            }
        }
        "--record" => {
            #[cfg(all(
                feature = "litert",
                feature = "mlx",
                any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
            ))]
            {
                if args.len() < 6 {
                    usage();
                }
                let mut limit = None;
                let mut dino_min_sim = DEFAULT_DINO_MIN_SIM;
                let mut dino_inlier_px = DEFAULT_DINO_INLIER_PX;
                let mut dino_min_inliers = DEFAULT_DINO_MIN_INLIERS;
                let mut lf_min_sim = DEFAULT_LF_TUNED_MIN_SIM;
                let mut lf_inlier_px = DEFAULT_LF_TUNED_INLIER_PX;
                let mut lf_min_inliers = DEFAULT_LF_TUNED_MIN_INLIERS;
                let mut sweep_train = false;
                let mut i = 6;
                while i < args.len() {
                    match args[i].as_str() {
                        "--limit" if i + 1 < args.len() => {
                            i += 1;
                            limit = Some(args[i].parse().expect("invalid --limit"));
                        }
                        "--dino-min-sim" if i + 1 < args.len() => {
                            i += 1;
                            dino_min_sim = args[i].parse().expect("invalid --dino-min-sim");
                        }
                        "--dino-inlier-px" if i + 1 < args.len() => {
                            i += 1;
                            dino_inlier_px = args[i].parse().expect("invalid --dino-inlier-px");
                        }
                        "--dino-min-inliers" if i + 1 < args.len() => {
                            i += 1;
                            dino_min_inliers = args[i].parse().expect("invalid --dino-min-inliers");
                        }
                        "--lf-min-sim" if i + 1 < args.len() => {
                            i += 1;
                            lf_min_sim = args[i].parse().expect("invalid --lf-min-sim");
                        }
                        "--lf-inlier-px" if i + 1 < args.len() => {
                            i += 1;
                            lf_inlier_px = args[i].parse().expect("invalid --lf-inlier-px");
                        }
                        "--lf-min-inliers" if i + 1 < args.len() => {
                            i += 1;
                            lf_min_inliers = args[i].parse().expect("invalid --lf-min-inliers");
                        }
                        "--sweep-train" => sweep_train = true,
                        other => {
                            eprintln!("unknown option: {other}");
                            usage();
                        }
                    }
                    i += 1;
                }
                gpu::run_record(
                    Path::new(&args[1]),
                    &args[2],
                    Path::new(&args[3]),
                    Path::new(&args[4]),
                    Path::new(&args[5]),
                    limit,
                    dino_min_sim,
                    dino_inlier_px,
                    dino_min_inliers,
                    lf_min_sim,
                    lf_inlier_px,
                    lf_min_inliers,
                    sweep_train,
                )
            }
            #[cfg(not(all(
                feature = "litert",
                feature = "mlx",
                any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
            )))]
            {
                Err("--record requires macOS with `--features litert,mlx`".into())
            }
        }
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("track_compare error: {e}");
        std::process::exit(1);
    }
}
