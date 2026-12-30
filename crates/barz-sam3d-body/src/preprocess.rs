//! Pure-Rust image cropping, affine warping, camera-ray Fourier encoding, and positional
//! embedding tables matching `facebookresearch/sam-3d-body`.

use crate::{BBox, CameraIntrinsics, Error, Result};
use std::f32::consts::PI;

/// Preprocessed person or hand crop ready for the DINOv3 backbone and promptable decoder.
#[derive(Debug, Clone)]
pub struct PreparedCrop {
    /// ImageNet-normalized crop pixels in NHWC layout `[out_h, out_w, 3]`.
    pub crop_rgb_norm: Vec<f32>,
    /// Full-image to crop `2 x 3` affine matrix (same convention as `cv2.warpAffine`).
    pub affine: [[f32; 3]; 2],
    /// Aspect-fixed bounding box center `(cx, cy)` in original image pixels.
    pub bbox_center: [f32; 2],
    /// Aspect-fixed bounding box scale `(sw, sh)` in original image pixels.
    pub bbox_scale: [f32; 2],
    /// Original image dimensions `(width, height)`.
    pub orig_size: [f32; 2],
    /// Crop dimensions `[width, height]`.
    pub out_size: [usize; 2],
}

/// Convert `(x1, y1, x2, y2)` to `(center, scale)` with multiplicative `padding`.
pub fn bbox_xyxy_to_cs(bbox: BBox, padding: f32) -> ([f32; 2], [f32; 2]) {
    let cx = (bbox.x1 + bbox.x2) * 0.5;
    let cy = (bbox.y1 + bbox.y2) * 0.5;
    let sw = (bbox.x2 - bbox.x1) * padding;
    let sh = (bbox.y2 - bbox.y1) * padding;
    ([cx, cy], [sw, sh])
}

/// Expand `(w, h)` to match `aspect_ratio = dst_w / dst_h` without shrinking either side.
pub fn fix_aspect_ratio(scale: [f32; 2], aspect_ratio: f32) -> [f32; 2] {
    let [w, h] = scale;
    if w > h * aspect_ratio {
        [w, w / aspect_ratio]
    } else {
        [h * aspect_ratio, h]
    }
}

/// Exact 3-point affine matrix (`rot = 0`, `shift = (0, 0)`) matching
/// `sam_3d_body/data/transforms/bbox_utils.py::get_warp_matrix`.
pub fn get_warp_matrix(center: [f32; 2], scale: [f32; 2], output_size: [usize; 2]) -> [[f32; 3]; 2] {
    let m = get_warp_matrix_f64(center, scale, output_size);
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
    ]
}

fn get_warp_matrix_f64(center: [f32; 2], scale: [f32; 2], output_size: [usize; 2]) -> [[f64; 3]; 2] {
    let src_w = scale[0];
    let dst_w = output_size[0] as f32;
    let dst_h = output_size[1] as f32;

    let src0 = [center[0], center[1]];
    let src1 = [src0[0], src0[1] - src_w * 0.5];
    let src2 = third_point_f32(src0, src1);

    let dst0 = [dst_w * 0.5, dst_h * 0.5];
    let dst1 = [dst0[0], dst0[1] - dst_w * 0.5];
    let dst2 = third_point_f32(dst0, dst1);

    solve_affine_3pt_f64(
        [
            [src0[0] as f64, src0[1] as f64],
            [src1[0] as f64, src1[1] as f64],
            [src2[0] as f64, src2[1] as f64],
        ],
        [
            [dst0[0] as f64, dst0[1] as f64],
            [dst1[0] as f64, dst1[1] as f64],
            [dst2[0] as f64, dst2[1] as f64],
        ],
    )
}

fn third_point_f32(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    [b[0] - dy, b[1] + dx]
}

fn solve_affine_3pt_f64(src: [[f64; 2]; 3], dst: [[f64; 2]; 3]) -> [[f64; 3]; 2] {
    // Solve 3x3 linear system [x0 y0 1; x1 y1 1; x2 y2 1] * c = d independently for X and Y.
    let m = [
        [src[0][0], src[0][1], 1.0],
        [src[1][0], src[1][1], 1.0],
        [src[2][0], src[2][1], 1.0],
    ];
    let rx = solve_3x3(m, [dst[0][0], dst[1][0], dst[2][0]]);
    let ry = solve_3x3(m, [dst[0][1], dst[1][1], dst[2][1]]);
    [rx, ry]
}

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let inv_det = 1.0 / det;
    let c0 = b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]);
    let c1 = a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2]) - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]);
    let c2 = a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1]) - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    [c0 * inv_det, c1 * inv_det, c2 * inv_det]
}

/// Bilinear RGB affine warp with zero border padding, returning `u8` `[out_h, out_w, 3]`.
pub fn warp_affine_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    affine: [[f32; 3]; 2],
    out_w: usize,
    out_h: usize,
) -> Result<Vec<u8>> {
    warp_affine_rgb_f64(
        rgb,
        width,
        height,
        [
            [affine[0][0] as f64, affine[0][1] as f64, affine[0][2] as f64],
            [affine[1][0] as f64, affine[1][1] as f64, affine[1][2] as f64],
        ],
        out_w,
        out_h,
    )
}

fn warp_affine_rgb_f64(
    rgb: &[u8],
    width: usize,
    height: usize,
    affine: [[f64; 3]; 2],
    out_w: usize,
    out_h: usize,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err(Error::Input("image and crop dimensions must be non-zero".into()));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Input("image dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(Error::Input(format!(
            "expected {} RGB bytes for {width}x{height}, got {}",
            expected,
            rgb.len()
        )));
    }

    // Invert 2x3 affine matrix in f64: [a b tx; c d ty; 0 0 1].
    let a = affine[0][0];
    let b = affine[0][1];
    let tx = affine[0][2];
    let c = affine[1][0];
    let d = affine[1][1];
    let ty = affine[1][2];
    let det = a * d - b * c;
    if !det.is_finite() || det.abs() < 1e-12 {
        return Err(Error::Input("degenerate affine crop matrix".into()));
    }
    let inv_det = 1.0 / det;
    let ia = d * inv_det;
    let ib = -b * inv_det;
    let ic = -c * inv_det;
    let id = a * inv_det;
    let itx = -(ia * tx + ib * ty);
    let ity = -(ic * tx + id * ty);

    let w_i = width as isize;
    let h_i = height as isize;
    let mut out = vec![0u8; out_h * out_w * 3];

    for oy in 0..out_h {
        let yf = oy as f64;
        for ox in 0..out_w {
            let xf = ox as f64;
            let sx = ia * xf + ib * yf + itx;
            let sy = ic * xf + id * yf + ity;
            let x0 = sx.floor() as isize;
            let y0 = sy.floor() as isize;
            let fx = (sx - x0 as f64) as f32;
            let fy = (sy - y0 as f64) as f32;

            let mut acc = [0.0f32; 3];
            let ys = [(y0, 1.0 - fy), (y0 + 1, fy)];
            let xs = [(x0, 1.0 - fx), (x0 + 1, fx)];
            for (yy, wy) in ys {
                if yy < 0 || yy >= h_i {
                    continue;
                }
                let row_off = (yy as usize) * width;
                for (xx, wx) in xs {
                    if xx < 0 || xx >= w_i {
                        continue;
                    }
                    let wt = wx * wy;
                    let idx = (row_off + xx as usize) * 3;
                    acc[0] += wt * rgb[idx] as f32;
                    acc[1] += wt * rgb[idx + 1] as f32;
                    acc[2] += wt * rgb[idx + 2] as f32;
                }
            }
            let dst = (oy * out_w + ox) * 3;
            out[dst] = acc[0].round_ties_even().clamp(0.0, 255.0) as u8;
            out[dst + 1] = acc[1].round_ties_even().clamp(0.0, 255.0) as u8;
            out[dst + 2] = acc[2].round_ties_even().clamp(0.0, 255.0) as u8;
        }
    }

    Ok(out)
}

/// Horizontally mirror an RGB8 image (`[H, W, 3]`) for SAM 3D Body's left-hand crop pass.
pub fn flip_rgb_horizontal(rgb: &[u8], width: usize, height: usize) -> Result<Vec<u8>> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::Input("image dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(Error::Input(format!(
            "expected {} RGB bytes for {width}x{height}, got {}",
            expected,
            rgb.len()
        )));
    }
    let mut out = vec![0u8; expected];
    for y in 0..height {
        let row = y * width * 3;
        for x in 0..width {
            let src = row + (width - 1 - x) * 3;
            let dst = row + x * 3;
            out[dst..dst + 3].copy_from_slice(&rgb[src..src + 3]);
        }
    }
    Ok(out)
}

/// Mirror a bounding box horizontally in an image of width `width` (`x' = width - x - 1`).
pub fn flip_bbox_horizontal(bbox: BBox, width: usize) -> BBox {
    let w = width as f32;
    BBox {
        x1: w - bbox.x2 - 1.0,
        y1: bbox.y1,
        x2: w - bbox.x1 - 1.0,
        y2: bbox.y2,
    }
}

/// Normalize RGB8 pixels in `[0, 255]` to `(px / 255.0 - mean) / std` in NHWC layout.
pub fn normalize_rgb_nhwc(rgb_u8: &[u8], mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rgb_u8.len());
    let inv_255 = 1.0f32 / 255.0;
    for chunk in rgb_u8.as_chunks::<3>().0 {
        out.push((chunk[0] as f32 * inv_255 - mean[0]) / std[0]);
        out.push((chunk[1] as f32 * inv_255 - mean[1]) / std[1]);
        out.push((chunk[2] as f32 * inv_255 - mean[2]) / std[2]);
    }
    out
}

/// Prepare a single body (`padding = 1.25`) or hand (`padding = 0.9`) crop from an RGB8 image.
#[allow(clippy::too_many_arguments)]
pub fn prepare_crop(
    rgb: &[u8],
    width: usize,
    height: usize,
    bbox: BBox,
    padding: f32,
    out_size: [usize; 2],
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<PreparedCrop> {
    bbox.validate()?;
    let (bbox_center, raw_scale) = bbox_xyxy_to_cs(bbox, padding);
    // Match TopdownAffine's two-step aspect expansion: first to the 0.75 portrait prior,
    // then to the model crop aspect ratio (1.0 for 512x512).
    let prior_scale = fix_aspect_ratio(raw_scale, 0.75);
    let aspect = out_size[0] as f32 / out_size[1] as f32;
    let bbox_scale = fix_aspect_ratio(prior_scale, aspect);
    let affine_f64 = get_warp_matrix_f64(bbox_center, bbox_scale, out_size);
    let affine = [
        [
            affine_f64[0][0] as f32,
            affine_f64[0][1] as f32,
            affine_f64[0][2] as f32,
        ],
        [
            affine_f64[1][0] as f32,
            affine_f64[1][1] as f32,
            affine_f64[1][2] as f32,
        ],
    ];
    let warped_u8 = warp_affine_rgb_f64(rgb, width, height, affine_f64, out_size[0], out_size[1])?;
    let crop_rgb_norm = normalize_rgb_nhwc(&warped_u8, mean, std);
    Ok(PreparedCrop {
        crop_rgb_norm,
        affine,
        bbox_center,
        bbox_scale,
        orig_size: [width as f32, height as f32],
        out_size,
    })
}

/// CLIFF-style 3D decoder conditioning vector `[(cx - ox) / f, (cy - oy) / f, bbox_scale_x / f]`.
pub fn compute_cliff_condition(
    bbox_center: [f32; 2],
    bbox_scale_x: f32,
    orig_size: [f32; 2],
    cam_int: CameraIntrinsics,
    use_intrin_center: bool,
) -> [f32; 3] {
    let (ox, oy) = if use_intrin_center {
        (cam_int.cx, cam_int.cy)
    } else {
        (orig_size[0] * 0.5, orig_size[1] * 0.5)
    };
    let f = cam_int.fx;
    [(bbox_center[0] - ox) / f, (bbox_center[1] - oy) / f, bbox_scale_x / f]
}

/// Exact 1D PyTorch `F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)`
/// kernel weights for downsampling `in_size -> out_size` (`in_size >= out_size`).
fn pytorch_aa_bilinear_weights_1d(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = in_size as f64 / out_size as f64;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let support = if scale >= 1.0 { scale } else { 1.0 };
    let mut rows = Vec::with_capacity(out_size);
    for out_idx in 0..out_size {
        let center = scale * (out_idx as f64 + 0.5);
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(in_size as isize) as usize;
        let mut weights = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut sum = 0.0f64;
        for x in xmin..xmax {
            let d = ((x as f64 + 0.5 - center) * invscale).abs();
            let w = (1.0 - d).max(0.0);
            weights.push(w);
            sum += w;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let wf32: Vec<f32> = weights.into_iter().map(|w| (w * inv_sum) as f32).collect();
        rows.push((xmin, wf32));
    }
    rows
}

/// Compute downsampled camera rays and 99-channel Fourier positional encoding in NHWC layout
/// `[grid_h, grid_w, 99]` matching `SAM3DBody::get_ray_condition` + `CameraEncoder::forward`.
pub fn compute_ray_fourier_nhwc(
    affine: [[f32; 3]; 2],
    cam_int: CameraIntrinsics,
    crop_w: usize,
    crop_h: usize,
    patch_size: usize,
) -> Vec<f32> {
    let grid_w = crop_w / patch_size;
    let grid_h = crop_h / patch_size;

    // Raw per-pixel rays along X (independent of y) and Y (independent of x) because
    // `get_ray_condition` only divides by affine diagonal [0,0]/[1,1] and subtracts [0,2]/[1,2].
    let ax = affine[0][0];
    let tx = affine[0][2];
    let ay = affine[1][1];
    let ty = affine[1][2];

    let rx_1d: Vec<f32> = (0..crop_w)
        .map(|x| ((x as f32 / ax - tx / ax) - cam_int.cx) / cam_int.fx)
        .collect();
    let ry_1d: Vec<f32> = (0..crop_h)
        .map(|y| ((y as f32 / ay - ty / ay) - cam_int.cy) / cam_int.fy)
        .collect();

    // Since rx depends only on x and ry depends only on y, the 2D separable antialiased
    // bilinear downsample reduces cleanly to two exact 1D averages!
    let wx = pytorch_aa_bilinear_weights_1d(crop_w, grid_w);
    let wy = pytorch_aa_bilinear_weights_1d(crop_h, grid_h);

    let rx_ds: Vec<f32> = wx
        .iter()
        .map(|(x0, ws)| ws.iter().enumerate().map(|(i, &w)| w * rx_1d[x0 + i]).sum::<f32>())
        .collect();
    let ry_ds: Vec<f32> = wy
        .iter()
        .map(|(y0, ws)| ws.iter().enumerate().map(|(i, &w)| w * ry_1d[y0 + i]).sum::<f32>())
        .collect();

    // FourierPositionEncoding(n=3, num_bands=16, max_resolution=64):
    // freq_bands = linspace(1.0, 32.0, 16)
    const NUM_BANDS: usize = 16;
    let mut freqs = [0.0f32; NUM_BANDS];
    for (k, slot) in freqs.iter_mut().enumerate() {
        *slot = 1.0 + (32.0 - 1.0) * (k as f32) / ((NUM_BANDS - 1) as f32);
    }

    let mut out = vec![0.0f32; grid_h * grid_w * 99];
    for (gy, &ry) in ry_ds.iter().enumerate() {
        for (gx, &rx) in rx_ds.iter().enumerate() {
            let pos = [rx, ry, 1.0f32];
            let base = (gy * grid_w + gx) * 99;
            out[base] = pos[0];
            out[base + 1] = pos[1];
            out[base + 2] = pos[2];
            // Channel order matches camera_embed.py: [pos(3), sin(pi*pos*freq)(48), cos(pi*pos*freq)(48)]
            // where the 48 entries are ordered (dim 0..3, band 0..16).
            for (d, &coord) in pos.iter().enumerate() {
                for (b, &freq) in freqs.iter().enumerate() {
                    let angle = PI * coord * freq;
                    let idx = d * NUM_BANDS + b;
                    out[base + 3 + idx] = angle.sin();
                    out[base + 3 + 48 + idx] = angle.cos();
                }
            }
        }
    }
    out
}

/// 2D RoPE `(sin, cos)` tables of shape `[grid_h * grid_w, head_dim]` matching DINOv3's
/// `RopePositionEmbedding` using the checkpoint's `rope_embed.periods` buffer (`[head_dim / 4]`).
pub fn dinov3_rope_sin_cos(grid_h: usize, grid_w: usize, periods: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let p = periods.len();
    let half = 2 * p;
    let head_dim = 4 * p;
    let n = grid_h * grid_w;
    let mut sin = vec![0.0f32; n * head_dim];
    let mut cos = vec![0.0f32; n * head_dim];
    let two_pi = 2.0 * PI;

    for y in 0..grid_h {
        let cy = ((y as f32 + 0.5) / grid_h as f32) * 2.0 - 1.0;
        for x in 0..grid_w {
            let cx = ((x as f32 + 0.5) / grid_w as f32) * 2.0 - 1.0;
            let row = (y * grid_w + x) * head_dim;
            for k in 0..p {
                let ay = two_pi * cy / periods[k];
                let ax = two_pi * cx / periods[k];
                let (sy, cy_v) = ay.sin_cos();
                let (sx, cx_v) = ax.sin_cos();
                sin[row + k] = sy;
                cos[row + k] = cy_v;
                sin[row + p + k] = sx;
                cos[row + p + k] = cx_v;
                sin[row + half + k] = sy;
                cos[row + half + k] = cy_v;
                sin[row + half + p + k] = sx;
                cos[row + half + p + k] = cx_v;
            }
        }
    }
    (sin, cos)
}

/// Dense spatial positional encoding `[grid_h * grid_w, 2 * num_pos_feats]` matching
/// `PositionEmbeddingRandom::forward`.
/// `gaussian_matrix` is row-major `[2, num_pos_feats]`.
pub fn position_embedding_random_grid(
    grid_h: usize,
    grid_w: usize,
    gaussian_matrix: &[f32],
    num_pos_feats: usize,
) -> Vec<f32> {
    let mut pts = Vec::with_capacity(grid_h * grid_w);
    for y in 0..grid_h {
        let ny = (y as f32 + 0.5) / grid_h as f32;
        for x in 0..grid_w {
            let nx = (x as f32 + 0.5) / grid_w as f32;
            pts.push([nx, ny]);
        }
    }
    position_embedding_random_points(&pts, gaussian_matrix, num_pos_feats)
}

/// Sparse point positional encoding `[N, 2 * num_pos_feats]` for normalized `[0, 1]^2` coords,
/// matching `PositionEmbeddingRandom::_pe_encoding`.
pub fn position_embedding_random_points(
    points_01: &[[f32; 2]],
    gaussian_matrix: &[f32],
    num_pos_feats: usize,
) -> Vec<f32> {
    assert_eq!(gaussian_matrix.len(), 2 * num_pos_feats);
    let dim = 2 * num_pos_feats;
    let two_pi = 2.0 * PI;
    let mut out = vec![0.0f32; points_01.len() * dim];
    let gx = &gaussian_matrix[..num_pos_feats];
    let gy = &gaussian_matrix[num_pos_feats..];
    for (i, &[x, y]) in points_01.iter().enumerate() {
        let cx = 2.0 * x - 1.0;
        let cy = 2.0 * y - 1.0;
        let base = i * dim;
        for k in 0..num_pos_feats {
            let angle = two_pi * (cx * gx[k] + cy * gy[k]);
            let (s, c) = angle.sin_cos();
            out[base + k] = s;
            out[base + num_pos_feats + k] = c;
        }
    }
    out
}
