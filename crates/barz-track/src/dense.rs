//! Full-frame mean-centered LiftFeat dense template matching (`By::Dense`).
//!
//! Replaces `By::Whole` in [`crate::liftfeat::ImageTracker`] when a box has too few local
//! keypoint matches for `By::Own`:
//! - Per-frame spatial mean subtraction across the `60 × 80` LiftFeat descriptor grid,
//!   re-normalized to unit length per cell (`DescCentered`).
//! - Full-frame stride-2 coarse scan (`40 × 30`), sidelobe PSR and second-peak margin outside
//!   the peak's exclusion window, `5 × 5` stride-1 fine scan, and 3-step bilinear sub-pixel
//!   refinement (`3.0`, `1.5`, `0.5` net pixels).
//! - When whole-image `T_cam` is valid with scale in `[0.4, 2.5]`, template offsets are
//!   warped by `T_cam`'s linear part (preserving camera zoom and rotation) and the output box
//!   takes `T_cam`'s scale/rotation centered at the dense peak.
//! - When `T_cam` is invalid (absent or scale outside `[0.4, 2.5]`), the template is searched
//!   unwarped at scale `1.0` across the full frame and the output box uses frame-0
//!   `(box_w, box_h)` centered at the dense peak.
//! - Accepted matches (`peak >= 0.65`, `PSR >= 2.5`, `margin >= 0.16`) are emitted as
//!   [`By::Dense`] (`agreed = 0`), drawn as `"estimated"` (never confirmed).

use crate::{By, CELL, Followed, Point, Rect, Similarity};

/// LiftFeat network dimensions (`480 × 640`, `64`-dim descriptors on an `8 × 8` cell grid).
pub const DENSE_NET_HEIGHT: usize = 480;
pub const DENSE_NET_WIDTH: usize = 640;
pub const DENSE_CHANNELS: usize = 64;
pub const DENSE_GRID_H: usize = DENSE_NET_HEIGHT / CELL; // 60
pub const DENSE_GRID_W: usize = DENSE_NET_WIDTH / CELL; // 80
pub const DENSE_GRID_CELLS: usize = DENSE_GRID_H * DENSE_GRID_W; // 4800

/// Frozen acceptance thresholds validated on SA-V Holdout B (`docs/decisions.md`).
pub const DENSE_MIN_PEAK: f32 = 0.65;
pub const DENSE_MIN_PSR: f32 = 2.5;
pub const DENSE_MIN_MARGIN: f32 = 0.16;

/// Valid camera-similarity scale range for warping template offsets.
const TCAM_MIN_SCALE: f64 = 0.4;
const TCAM_MAX_SCALE: f64 = 2.5;

/// Converts LiftFeat's channel-major descriptor output `[64, 60, 80]` into unit-normalized
/// cell-major `[60 * 80 * 64]`.
pub fn pack_unit_desc_grid(raw_chw: &[f32]) -> Vec<f32> {
    assert_eq!(
        raw_chw.len(),
        DENSE_CHANNELS * DENSE_GRID_CELLS,
        "raw descriptor grid must hold 64 * 60 * 80 values"
    );
    let mut out = vec![0.0f32; DENSE_GRID_CELLS * DENSE_CHANNELS];
    for idx in 0..DENSE_GRID_CELLS {
        let mut sq = 0.0f32;
        let dst = &mut out[idx * DENSE_CHANNELS..(idx + 1) * DENSE_CHANNELS];
        for c in 0..DENSE_CHANNELS {
            let v = raw_chw[c * DENSE_GRID_CELLS + idx];
            dst[c] = v;
            sq += v * v;
        }
        let inv = 1.0 / sq.sqrt().max(1e-12);
        for v in dst {
            *v *= inv;
        }
    }
    out
}

/// Subtracts the per-frame spatial mean from a unit-normalized cell-major `[60 * 80 * 64]`
/// descriptor grid and re-normalizes every cell to unit L2 length.
pub fn center_desc_grid(unit_grid: &[f32]) -> Vec<f32> {
    assert_eq!(
        unit_grid.len(),
        DENSE_GRID_CELLS * DENSE_CHANNELS,
        "unit descriptor grid must hold 60 * 80 * 64 values"
    );
    let mut mean = [0.0f32; DENSE_CHANNELS];
    for cell in 0..DENSE_GRID_CELLS {
        let src = &unit_grid[cell * DENSE_CHANNELS..(cell + 1) * DENSE_CHANNELS];
        for c in 0..DENSE_CHANNELS {
            mean[c] += src[c];
        }
    }
    let inv_n = 1.0f32 / DENSE_GRID_CELLS as f32;
    for v in &mut mean {
        *v *= inv_n;
    }
    let mut out = vec![0.0f32; unit_grid.len()];
    for cell in 0..DENSE_GRID_CELLS {
        let src = &unit_grid[cell * DENSE_CHANNELS..(cell + 1) * DENSE_CHANNELS];
        let dst = &mut out[cell * DENSE_CHANNELS..(cell + 1) * DENSE_CHANNELS];
        let mut sq = 0.0f32;
        for c in 0..DENSE_CHANNELS {
            let d = src[c] - mean[c];
            dst[c] = d;
            sq += d * d;
        }
        let inv = 1.0f32 / sq.sqrt().max(1e-12);
        for v in dst {
            *v *= inv;
        }
    }
    out
}

/// Packs LiftFeat's channel-major `[64, 60, 80]` descriptor grid and applies per-frame
/// spatial mean-centering (`DescCentered`).
pub fn prepare_centered_grid(raw_chw: &[f32]) -> Vec<f32> {
    center_desc_grid(&pack_unit_desc_grid(raw_chw))
}

#[inline]
fn dot64(a: &[f32; DENSE_CHANNELS], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..DENSE_CHANNELS {
        s += a[i] * b[i];
    }
    s
}

/// Bilinearly samples a unit-normalized 64-dim descriptor from cell-major `desc_grid` at net
/// pixel `(x, y)`. Non-finite coordinates fall back to `0.0` so edge/degenerate boxes never
/// panic.
fn sample_unit_desc(desc_grid: &[f32], x: f64, y: f64) -> [f32; DENSE_CHANNELS] {
    let x = if x.is_finite() { x } else { 0.0 };
    let y = if y.is_finite() { y } else { 0.0 };
    let gx = ((x + 0.5) / CELL as f64 - 0.5).clamp(0.0, (DENSE_GRID_W - 1) as f64);
    let gy = ((y + 0.5) / CELL as f64 - 0.5).clamp(0.0, (DENSE_GRID_H - 1) as f64);
    let (x0, y0) = (gx.floor() as usize, gy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(DENSE_GRID_W - 1), (y0 + 1).min(DENSE_GRID_H - 1));
    let (fx, fy) = ((gx - x0 as f64) as f32, (gy - y0 as f64) as f32);
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w01 = fx * (1.0 - fy);
    let w10 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let c00 = &desc_grid[(y0 * DENSE_GRID_W + x0) * DENSE_CHANNELS..][..DENSE_CHANNELS];
    let c01 = &desc_grid[(y0 * DENSE_GRID_W + x1) * DENSE_CHANNELS..][..DENSE_CHANNELS];
    let c10 = &desc_grid[(y1 * DENSE_GRID_W + x0) * DENSE_CHANNELS..][..DENSE_CHANNELS];
    let c11 = &desc_grid[(y1 * DENSE_GRID_W + x1) * DENSE_CHANNELS..][..DENSE_CHANNELS];
    let mut out = [0.0f32; DENSE_CHANNELS];
    let mut sq = 0.0f32;
    for k in 0..DENSE_CHANNELS {
        let v = c00[k] * w00 + c01[k] * w01 + c10[k] * w10 + c11[k] * w11;
        out[k] = v;
        sq += v * v;
    }
    let inv = 1.0 / sq.sqrt().max(1e-12);
    for v in &mut out {
        *v *= inv;
    }
    out
}

fn sanitize_rect(r: Rect) -> Rect {
    let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
    let (xa, xb) = (finite(r.x0), finite(r.x1));
    let (ya, yb) = (finite(r.y0), finite(r.y1));
    let x0 = xa.min(xb).clamp(0.0, (DENSE_NET_WIDTH - 1) as f64);
    let x1 = xa.max(xb).clamp(0.0, (DENSE_NET_WIDTH - 1) as f64);
    let y0 = ya.min(yb).clamp(0.0, (DENSE_NET_HEIGHT - 1) as f64);
    let y1 = ya.max(yb).clamp(0.0, (DENSE_NET_HEIGHT - 1) as f64);
    Rect { x0, y0, x1, y1 }
}

/// Frozen frame-0 dense descriptor template for one tracked reference box.
#[derive(Debug, Clone)]
pub struct DenseTemplate {
    /// Relative offsets `(dx_cells, dy_cells)` in `60 × 80` grid units from box center.
    offsets: Vec<(f64, f64)>,
    /// Unit-normalized 64-dim template vectors (one per sample).
    vecs: Vec<[f32; DENSE_CHANNELS]>,
    /// Sanitized box width and height in net pixels at frame 0 (at least `4.0`).
    box_w: f64,
    box_h: f64,
}

/// Output of one full-frame dense template search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseHit {
    /// Axis-aligned bounding box of `corners` in net pixels.
    pub rect: Rect,
    /// Placed box corners in net pixels, from top-left clockwise.
    pub corners: [Point; 4],
    /// Fine-grid correlation peak in `[-1, 1]`.
    pub peak: f32,
    /// Peak-to-sidelobe ratio outside the peak exclusion window.
    pub psr: f32,
    /// Gap between `peak` and the best coarse sidelobe outside the exclusion window.
    pub margin: f32,
}

impl DenseHit {
    /// Whether this match passes the frozen Holdout B acceptance gate.
    #[inline]
    pub fn passes(self) -> bool {
        self.peak >= DENSE_MIN_PEAK && self.psr >= DENSE_MIN_PSR && self.margin >= DENSE_MIN_MARGIN
    }

    /// Converts a passing hit into a [`Followed`] marked [`By::Dense`] (`agreed = 0`).
    pub fn into_followed(self) -> Option<Followed> {
        self.passes().then_some(Followed {
            rect: self.rect,
            corners: self.corners,
            by: By::Dense,
            agreed: 0,
        })
    }
}

fn eval_desc_at(grid: &[f32], tmpl: &DenseTemplate, gx: i32, gy: i32, ioffs: &[(i32, i32)]) -> f32 {
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for (k, &(dx, dy)) in ioffs.iter().enumerate() {
        let x = gx + dx;
        let y = gy + dy;
        if x >= 0 && x < DENSE_GRID_W as i32 && y >= 0 && y < DENSE_GRID_H as i32 {
            let off = (y as usize * DENSE_GRID_W + x as usize) * DENSE_CHANNELS;
            sum += dot64(&tmpl.vecs[k], &grid[off..off + DENSE_CHANNELS]);
            cnt += 1;
        }
    }
    if cnt * 2 < ioffs.len() { -1.0 } else { sum / cnt as f32 }
}

impl DenseTemplate {
    /// Samples a `3..=5 × 3..=5` inset grid of unit-normalized descriptors from `ref_centered`
    /// (`[60 * 80 * 64]`) inside `ref_box` (in net pixels). Safe for boxes at the frame edge,
    /// of zero size, or smaller than one `8 × 8` cell.
    pub fn build(ref_centered: &[f32], ref_box: Rect) -> DenseTemplate {
        assert_eq!(
            ref_centered.len(),
            DENSE_GRID_CELLS * DENSE_CHANNELS,
            "centered descriptor grid must hold 60 * 80 * 64 values"
        );
        let r = sanitize_rect(ref_box);
        let bw = (r.x1 - r.x0).max(4.0);
        let bh = (r.y1 - r.y0).max(4.0);
        let cx = 0.5 * (r.x0 + r.x1);
        let cy = 0.5 * (r.y0 + r.y1);
        let tw = ((bw / CELL as f64).round() as usize).clamp(3, 5);
        let th = ((bh / CELL as f64).round() as usize).clamp(3, 5);

        // Inset 12% from box edges so background border pixels do not pollute the template.
        let ix0 = r.x0 + 0.12 * bw;
        let ix1 = r.x1 - 0.12 * bw;
        let iy0 = r.y0 + 0.12 * bh;
        let iy1 = r.y1 - 0.12 * bh;

        let mut offsets = Vec::with_capacity(tw * th);
        let mut vecs = Vec::with_capacity(tw * th);
        for sy in 0..th {
            let fy = sy as f64 / (th - 1).max(1) as f64;
            let ry = iy0 + fy * (iy1 - iy0);
            for sx in 0..tw {
                let fx = sx as f64 / (tw - 1).max(1) as f64;
                let rx = ix0 + fx * (ix1 - ix0);
                let raw_v = sample_unit_desc(ref_centered, rx, ry);
                let mut v = raw_v;
                let mut sq = 0.0f32;
                for &x in &v {
                    sq += x * x;
                }
                let inv = 1.0f32 / sq.sqrt().max(1e-12);
                for x in &mut v {
                    *x *= inv;
                }
                offsets.push(((rx - cx) / CELL as f64, (ry - cy) / CELL as f64));
                vecs.push(v);
            }
        }
        DenseTemplate {
            offsets,
            vecs,
            box_w: bw,
            box_h: bh,
        }
    }

    /// Full-frame coarse-to-fine search of `self` in `live_centered` (`[60 * 80 * 64]`).
    ///
    /// When `whole` (`T_cam`) is `Some(sim)` with scale in `[0.4, 2.5]`, template offsets are
    /// warped by `sim`'s linear part and the placed box takes `sim`'s scale and rotation
    /// shifted to the dense peak. When `whole` is `None` or outside `[0.4, 2.5]`, the template
    /// is searched unwarped at scale `1.0` across the full `40 × 30` coarse grid and the
    /// placed box keeps frame-0 `(box_w, box_h)` centered at the dense peak.
    pub fn search(&self, live_centered: &[f32], ref_box: Rect, whole: Option<Similarity>) -> DenseHit {
        assert_eq!(
            live_centered.len(),
            DENSE_GRID_CELLS * DENSE_CHANNELS,
            "centered descriptor grid must hold 60 * 80 * 64 values"
        );
        const CW: usize = DENSE_GRID_W / 2; // 40
        const CH: usize = DENSE_GRID_H / 2; // 30

        let r = sanitize_rect(ref_box);
        let ref_c = Point {
            x: 0.5 * (r.x0 + r.x1),
            y: 0.5 * (r.y0 + r.y1),
        };

        let (warped_px, scale_eff, valid_whole): (Vec<(f64, f64)>, f64, Option<Similarity>) = match whole {
            Some(sim) => {
                let p0 = sim.apply(ref_c);
                let px = sim.apply(Point {
                    x: ref_c.x + 1.0,
                    y: ref_c.y,
                });
                let s_raw = (px.x - p0.x).hypot(px.y - p0.y);
                if (TCAM_MIN_SCALE..=TCAM_MAX_SCALE).contains(&s_raw) {
                    let offs = self
                        .offsets
                        .iter()
                        .map(|&(dx_c, dy_c)| {
                            let p = sim.apply(Point {
                                x: ref_c.x + dx_c * CELL as f64,
                                y: ref_c.y + dy_c * CELL as f64,
                            });
                            (p.x - p0.x, p.y - p0.y)
                        })
                        .collect();
                    (offs, s_raw, Some(sim))
                } else {
                    (
                        self.offsets
                            .iter()
                            .map(|&(dx_c, dy_c)| (dx_c * CELL as f64, dy_c * CELL as f64))
                            .collect(),
                        1.0,
                        None,
                    )
                }
            }
            None => (
                self.offsets
                    .iter()
                    .map(|&(dx_c, dy_c)| (dx_c * CELL as f64, dy_c * CELL as f64))
                    .collect(),
                1.0,
                None,
            ),
        };

        let ioffs: Vec<(i32, i32)> = warped_px
            .iter()
            .map(|&(dx_px, dy_px)| {
                (
                    (dx_px / CELL as f64).round() as i32,
                    (dy_px / CELL as f64).round() as i32,
                )
            })
            .collect();

        // Full-frame coarse stride-2 scan (40 x 30).
        let mut map = [-2.0f32; CW * CH];
        let mut best_coarse = -2.0f32;
        let mut best_cx = 0usize;
        let mut best_cy = 0usize;
        for cy in 0..CH {
            let gy = (cy * 2) as i32;
            let row = cy * CW;
            for cx in 0..CW {
                let gx = (cx * 2) as i32;
                let v = eval_desc_at(live_centered, self, gx, gy, &ioffs);
                map[row + cx] = v;
                if v > best_coarse {
                    best_coarse = v;
                    best_cx = cx;
                    best_cy = cy;
                }
            }
        }

        // Global sidelobe mean, std, and runner-up outside the peak's exclusion window.
        let ex_x = (((self.box_w * scale_eff / CELL as f64) * 0.25).ceil() as usize).max(2);
        let ex_y = (((self.box_h * scale_eff / CELL as f64) * 0.25).ceil() as usize).max(2);
        let (mut sum, mut sum2, mut n_side) = (0.0f64, 0.0f64, 0usize);
        let mut second = -2.0f32;
        for cy in 0..CH {
            let dy = cy.abs_diff(best_cy);
            let row = cy * CW;
            for cx in 0..CW {
                let dx = cx.abs_diff(best_cx);
                if dx <= ex_x && dy <= ex_y {
                    continue;
                }
                let v = map[row + cx];
                if v <= -1.5 {
                    continue;
                }
                sum += v as f64;
                sum2 += (v as f64) * (v as f64);
                n_side += 1;
                if v > second {
                    second = v;
                }
            }
        }

        // Fine 5x5 stride-1 integer-cell scan around `(2 * best_cx, 2 * best_cy)`.
        let base_gx = (best_cx * 2) as i32;
        let base_gy = (best_cy * 2) as i32;
        let mut fine_best = -2.0f32;
        let mut fgx = base_gx;
        let mut fgy = base_gy;
        for dy in -2..=2 {
            let gy = base_gy + dy;
            if gy < 0 || gy >= DENSE_GRID_H as i32 {
                continue;
            }
            for dx in -2..=2 {
                let gx = base_gx + dx;
                if gx < 0 || gx >= DENSE_GRID_W as i32 {
                    continue;
                }
                let v = eval_desc_at(live_centered, self, gx, gy, &ioffs);
                if v > fine_best {
                    fine_best = v;
                    fgx = gx;
                    fgy = gy;
                }
            }
        }

        // 3-step bilinear sub-pixel refinement (steps 3.0, 1.5, 0.5 net pixels).
        let eval_bilinear = |cx_px: f64, cy_px: f64| -> f32 {
            let mut s = 0.0f32;
            let mut cnt = 0usize;
            for (k, &(dx_px, dy_px)) in warped_px.iter().enumerate() {
                let x = cx_px + dx_px;
                let y = cy_px + dy_px;
                if x >= 0.0 && x <= (DENSE_NET_WIDTH - 1) as f64 && y >= 0.0 && y <= (DENSE_NET_HEIGHT - 1) as f64 {
                    let v = sample_unit_desc(live_centered, x, y);
                    s += dot64(&self.vecs[k], &v);
                    cnt += 1;
                }
            }
            if cnt * 2 < warped_px.len() {
                -1.0
            } else {
                s / cnt as f32
            }
        };

        let mut best_cx_px = (fgx as f64 + 0.5) * CELL as f64;
        let mut best_cy_px = (fgy as f64 + 0.5) * CELL as f64;
        let mut best_bilin = eval_bilinear(best_cx_px, best_cy_px);
        for step in [3.0f64, 1.5, 0.5] {
            let (cur_x, cur_y) = (best_cx_px, best_cy_px);
            for oy in [-1.0, 0.0, 1.0] {
                for ox in [-1.0, 0.0, 1.0] {
                    if ox == 0.0 && oy == 0.0 {
                        continue;
                    }
                    let nx = (cur_x + ox * step).clamp(0.0, (DENSE_NET_WIDTH - 1) as f64);
                    let ny = (cur_y + oy * step).clamp(0.0, (DENSE_NET_HEIGHT - 1) as f64);
                    let v = eval_bilinear(nx, ny);
                    if v > best_bilin {
                        best_bilin = v;
                        best_cx_px = nx;
                        best_cy_px = ny;
                    }
                }
            }
        }

        let (rect, corners) = match valid_whole {
            Some(sim) => {
                let p0 = sim.apply(ref_c);
                let shift_x = best_cx_px - p0.x;
                let shift_y = best_cy_px - p0.y;
                let raw_corners = [
                    Point { x: r.x0, y: r.y0 },
                    Point { x: r.x1, y: r.y0 },
                    Point { x: r.x1, y: r.y1 },
                    Point { x: r.x0, y: r.y1 },
                ];
                let base_corners = raw_corners.map(|c| sim.apply(c));
                let x0 = base_corners.iter().map(|p| p.x).fold(f64::INFINITY, f64::min) + shift_x;
                let y0 = base_corners.iter().map(|p| p.y).fold(f64::INFINITY, f64::min) + shift_y;
                let x1 = base_corners.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max) + shift_x;
                let y1 = base_corners.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) + shift_y;
                let corners = base_corners.map(|p| Point {
                    x: p.x + shift_x,
                    y: p.y + shift_y,
                });
                (Rect { x0, y0, x1, y1 }, corners)
            }
            None => {
                let hw = 0.5 * self.box_w;
                let hh = 0.5 * self.box_h;
                let rect = Rect {
                    x0: best_cx_px - hw,
                    y0: best_cy_px - hh,
                    x1: best_cx_px + hw,
                    y1: best_cy_px + hh,
                };
                let corners = [
                    Point { x: rect.x0, y: rect.y0 },
                    Point { x: rect.x1, y: rect.y0 },
                    Point { x: rect.x1, y: rect.y1 },
                    Point { x: rect.x0, y: rect.y1 },
                ];
                (rect, corners)
            }
        };

        let (psr, margin) = if n_side >= 4 {
            let mu = sum / n_side as f64;
            let std = (sum2 / n_side as f64 - mu * mu).max(0.0).sqrt().max(1e-4);
            (((fine_best as f64 - mu) / std) as f32, fine_best - second)
        } else {
            (0.0, 0.0)
        };

        DenseHit {
            rect,
            corners,
            peak: fine_best,
            psr,
            margin,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic spatially smooth 64-dim descriptor field in CHW layout `[64, 60, 80]`.
    fn synthetic_chw_grid(seed: u64) -> Vec<f32> {
        let mut raw = vec![0.0f32; DENSE_CHANNELS * DENSE_GRID_CELLS];
        for gy in 0..DENSE_GRID_H {
            for gx in 0..DENSE_GRID_W {
                let idx = gy * DENSE_GRID_W + gx;
                for c in 0..DENSE_CHANNELS {
                    let mut x = seed
                        .wrapping_add((gy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_add((gx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        .wrapping_add((c as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                    x ^= x >> 30;
                    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    x ^= x >> 27;
                    let v = ((x as f64) / (u64::MAX as f64) * 2.0 - 1.0) as f32;
                    raw[c * DENSE_GRID_CELLS + idx] = v;
                }
            }
        }
        // Smooth with a 3x3 Gaussian-like kernel (matching a stride-8 CNN receptive field).
        let mut smooth = vec![0.0f32; raw.len()];
        for c in 0..DENSE_CHANNELS {
            let base = c * DENSE_GRID_CELLS;
            for gy in 0..DENSE_GRID_H {
                for gx in 0..DENSE_GRID_W {
                    let mut s = 0.0f32;
                    for dy in -1i32..=1 {
                        let yy = (gy as i32 + dy).clamp(0, DENSE_GRID_H as i32 - 1) as usize;
                        let wy = if dy == 0 { 2.0 } else { 1.0 };
                        for dx in -1i32..=1 {
                            let xx = (gx as i32 + dx).clamp(0, DENSE_GRID_W as i32 - 1) as usize;
                            let wx = if dx == 0 { 2.0 } else { 1.0 };
                            s += wx * wy * raw[base + yy * DENSE_GRID_W + xx];
                        }
                    }
                    smooth[base + gy * DENSE_GRID_W + gx] = s;
                }
            }
        }
        smooth
    }

    fn shift_chw_grid(src: &[f32], dx_cells: i32, dy_cells: i32) -> Vec<f32> {
        let mut dst = synthetic_chw_grid(0xDEAD_BEEF_1234_5678);
        for gy in 0..DENSE_GRID_H as i32 {
            for gx in 0..DENSE_GRID_W as i32 {
                let sx = gx - dx_cells;
                let sy = gy - dy_cells;
                if (0..DENSE_GRID_W as i32).contains(&sx) && (0..DENSE_GRID_H as i32).contains(&sy) {
                    let dst_idx = gy as usize * DENSE_GRID_W + gx as usize;
                    let src_idx = sy as usize * DENSE_GRID_W + sx as usize;
                    for c in 0..DENSE_CHANNELS {
                        dst[c * DENSE_GRID_CELLS + dst_idx] = src[c * DENSE_GRID_CELLS + src_idx];
                    }
                }
            }
        }
        dst
    }

    #[test]
    fn finds_shifted_template_without_tcam_and_rejects_unrelated_grid() {
        let ref_chw = synthetic_chw_grid(1);
        let live_shifted_chw = shift_chw_grid(&ref_chw, 11, -7);
        let unrelated_chw = synthetic_chw_grid(2);

        let ref_c = prepare_centered_grid(&ref_chw);
        let live_c = prepare_centered_grid(&live_shifted_chw);
        let unrel_c = prepare_centered_grid(&unrelated_chw);

        let ref_box = Rect {
            x0: 160.0,
            y0: 160.0,
            x1: 240.0,
            y1: 240.0,
        };
        let tmpl = DenseTemplate::build(&ref_c, ref_box);

        // Invalid T_cam (None) -> unwarped scale 1.0 full-frame search finds exact shift (+88, -56 px).
        let hit = tmpl.search(&live_c, ref_box, None);
        assert!(hit.passes(), "expected pass on shifted grid: {hit:?}");
        let followed = hit.into_followed().expect("passing hit yields Followed");
        assert_eq!(followed.by, By::Dense);
        assert_eq!(followed.agreed, 0);
        assert!((followed.rect.x0 - (160.0 + 88.0)).abs() <= 1.0, "{followed:?}");
        assert!((followed.rect.y0 - (160.0 - 56.0)).abs() <= 1.0, "{followed:?}");

        // Out-of-range T_cam scale (0.1 < 0.4) also falls back cleanly to unwarped scale 1.0.
        let bad_sim = Similarity {
            p: 0.1,
            q: 0.0,
            tx: 0.0,
            ty: 0.0,
        };
        let hit_bad_tcam = tmpl.search(&live_c, ref_box, Some(bad_sim));
        assert_eq!(hit_bad_tcam, hit);

        // Unrelated grid is rejected by the frozen gate.
        let miss = tmpl.search(&unrel_c, ref_box, None);
        assert!(!miss.passes(), "expected rejection on unrelated grid: {miss:?}");
        assert!(miss.into_followed().is_none());
    }

    #[test]
    fn duplicate_target_rejected_by_margin_and_flat_grid_rejected() {
        let ref_chw = synthetic_chw_grid(7);
        let ref_c = prepare_centered_grid(&ref_chw);
        let ref_box = Rect {
            x0: 80.0,
            y0: 80.0,
            x1: 144.0,
            y1: 144.0,
        };
        let tmpl = DenseTemplate::build(&ref_c, ref_box);

        // Copy the exact patch into a second distant location in live: peak is ~1.0,
        // but runner-up is also ~1.0 so margin collapses below 0.16 and the gate rejects it.
        let mut dup_chw = ref_chw.clone();
        for gy in 8..22 {
            for gx in 8..22 {
                let src_idx = gy * DENSE_GRID_W + gx;
                let dst_idx = (gy + 30) * DENSE_GRID_W + (gx + 45);
                for c in 0..DENSE_CHANNELS {
                    dup_chw[c * DENSE_GRID_CELLS + dst_idx] = ref_chw[c * DENSE_GRID_CELLS + src_idx];
                }
            }
        }
        let dup_c = prepare_centered_grid(&dup_chw);
        let hit = tmpl.search(&dup_c, ref_box, None);
        assert!(
            hit.peak >= DENSE_MIN_PEAK && hit.psr >= DENSE_MIN_PSR,
            "expected peak and PSR to pass on duplicate: {hit:?}"
        );
        assert!(
            hit.margin < DENSE_MIN_MARGIN,
            "expected low margin on duplicate: {hit:?}"
        );
        assert!(!hit.passes());

        // Constant flat grid -> zero variance after centering -> rejected cleanly, finite.
        let flat = vec![1.0f32; DENSE_CHANNELS * DENSE_GRID_CELLS];
        let flat_c = prepare_centered_grid(&flat);
        let hit_flat = tmpl.search(&flat_c, ref_box, None);
        assert!(!hit_flat.passes());
        assert!(hit_flat.peak.is_finite() && hit_flat.psr.is_finite() && hit_flat.margin.is_finite());
    }

    #[test]
    fn valid_tcam_warps_offsets_and_scales_output_box() {
        // Warped 0.75x zoom grid around image center.
        let ref_chw = synthetic_chw_grid(42);
        let sim = Similarity {
            p: 0.75,
            q: 0.0,
            tx: 80.0,
            ty: 60.0,
        };
        let mut live_chw = synthetic_chw_grid(99);
        for gy in 0..DENSE_GRID_H {
            let ny = (gy as f64 + 0.5) * CELL as f64;
            for gx in 0..DENSE_GRID_W {
                let nx = (gx as f64 + 0.5) * CELL as f64;
                let rx = (nx - sim.tx) / sim.p;
                let ry = (ny - sim.ty) / sim.p;
                if rx >= 0.0 && rx < DENSE_NET_WIDTH as f64 && ry >= 0.0 && ry < DENSE_NET_HEIGHT as f64 {
                    let sgx = ((rx / CELL as f64).floor() as usize).min(DENSE_GRID_W - 1);
                    let sgy = ((ry / CELL as f64).floor() as usize).min(DENSE_GRID_H - 1);
                    let dst_idx = gy * DENSE_GRID_W + gx;
                    let src_idx = sgy * DENSE_GRID_W + sgx;
                    for c in 0..DENSE_CHANNELS {
                        live_chw[c * DENSE_GRID_CELLS + dst_idx] = ref_chw[c * DENSE_GRID_CELLS + src_idx];
                    }
                }
            }
        }
        let ref_c = prepare_centered_grid(&ref_chw);
        let live_c = prepare_centered_grid(&live_chw);
        let ref_box = Rect {
            x0: 200.0,
            y0: 160.0,
            x1: 320.0,
            y1: 280.0,
        };
        let tmpl = DenseTemplate::build(&ref_c, ref_box);
        let hit = tmpl.search(&live_c, ref_box, Some(sim));
        assert!(hit.passes(), "{hit:?}");
        // Placed box inherits 0.75x width & height (120 * 0.75 = 90 px).
        let got_w = hit.rect.x1 - hit.rect.x0;
        let got_h = hit.rect.y1 - hit.rect.y0;
        assert!((got_w - 90.0).abs() < 1e-6 && (got_h - 90.0).abs() < 1e-6, "{hit:?}");
    }

    #[test]
    fn edge_zero_size_and_sub_cell_boxes_never_panic() {
        let grid = prepare_centered_grid(&synthetic_chw_grid(123));
        let degenerate_boxes = [
            // Zero-size at origin
            Rect {
                x0: 0.0,
                y0: 0.0,
                x1: 0.0,
                y1: 0.0,
            },
            // Zero-size at bottom-right frame corner
            Rect {
                x0: 639.0,
                y0: 479.0,
                x1: 639.0,
                y1: 479.0,
            },
            // Smaller than one 8x8 cell (2x2 px) at left edge
            Rect {
                x0: 0.0,
                y0: 240.0,
                x1: 2.0,
                y1: 242.0,
            },
            // Smaller than one 8x8 cell at right/bottom edge
            Rect {
                x0: 637.0,
                y0: 477.0,
                x1: 640.0,
                y1: 480.0,
            },
            // Inverted & out-of-bounds
            Rect {
                x0: 700.0,
                y0: 500.0,
                x1: -10.0,
                y1: -20.0,
            },
        ];
        for r in degenerate_boxes {
            let tmpl = DenseTemplate::build(&grid, r);
            let hit = tmpl.search(&grid, r, None);
            assert!(
                hit.rect.x0.is_finite()
                    && hit.rect.y0.is_finite()
                    && hit.rect.x1.is_finite()
                    && hit.rect.y1.is_finite()
                    && hit.peak.is_finite()
                    && hit.psr.is_finite()
                    && hit.margin.is_finite(),
                "non-finite hit for {r:?}: {hit:?}"
            );
        }
    }
}
