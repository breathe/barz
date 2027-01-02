//! Native macOS MLX implementation of LiftFeat (`480 × 640`), matching the pinned PyTorch
//! model (`models/sources/liftfeat.nix`: `lyp-deeplearning/LiftFeat` commit `ec73fa69`,
//! `weights/LiftFeat.pth` exported via `models/converters/liftfeat/export_safetensors.py`).
//!
//! Conv2d + BatchNorm2d pairs are folded in float64 at load time. In `Dtype::Float16`,
//! convolutions and linear layers execute in float16 while `InstanceNorm2d`, keypoint
//! softmax, normal/descriptor L2 normalization, and `AFTAttention` softmax + accumulation
//! execute in float32. The forward graph is compiled once on GPU via `barz_mlx::Function`.

use super::{Lie, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, gray_input};
use barz_mlx::{Array, Device, Function, Kernel, Stream, Template, dtype};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

const GRID_H: i32 = (NET_HEIGHT / 8) as i32; // 60
const GRID_W: i32 = (NET_WIDTH / 8) as i32; // 80
const GRID_CELLS: i32 = GRID_H * GRID_W; // 4800
const BN_EPS: f64 = 1e-5;
const IN_EPS: f32 = 1e-5;
const NORM_EPS: f32 = 1e-12;

/// Compute precision for LiftFeat on MLX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    /// Full IEEE float32 throughout (reference parity).
    Float32,
    /// Float16 convolutions and linear layers with float32 normalization, softmax, and
    /// AFT attention accumulation.
    Float16,
}

impl Dtype {
    fn as_mlx(self) -> barz_mlx::Dtype {
        match self {
            Dtype::Float32 => dtype::MLX_FLOAT32,
            Dtype::Float16 => dtype::MLX_FLOAT16,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Dtype::Float32 => "f32",
            Dtype::Float16 => "f16",
        }
    }
}

#[derive(Clone)]
struct Conv {
    /// MLX OHWI layout `[out_ch, 3, 3, in_ch]`.
    w_ohwi: Array,
    /// Bias `[out_ch]`.
    bias: Array,
}

impl Conv {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.conv2d(x, &self.w_ohwi, [1, 1], [1, 1], [1, 1], 1)?;
        s.add(&y, &self.bias)
    }

    fn run_relu(&self, s: &Stream, x: &Array, bias_relu: &Function) -> barz_mlx::Result<Array> {
        let y = s.conv2d(x, &self.w_ohwi, [1, 1], [1, 1], [1, 1], 1)?;
        Ok(bias_relu.call(&[&y, &self.bias])?.pop().expect("bias_relu"))
    }

    fn run_lrelu(&self, s: &Stream, x: &Array, bias_lrelu: &Function) -> barz_mlx::Result<Array> {
        let y = s.conv2d(x, &self.w_ohwi, [1, 1], [1, 1], [1, 1], 1)?;
        Ok(bias_lrelu.call(&[&y, &self.bias])?.pop().expect("bias_lrelu"))
    }
}

#[derive(Clone)]
struct Linear {
    /// Pre-transposed `[in_dim, out_dim]`.
    w_t: Array,
    bias: Array,
}

impl Linear {
    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let y = s.matmul(x, &self.w_t)?;
        s.add(&y, &self.bias)
    }

    fn run_relu(&self, s: &Stream, x: &Array, bias_relu: &Function) -> barz_mlx::Result<Array> {
        let y = s.matmul(x, &self.w_t)?;
        Ok(bias_relu.call(&[&y, &self.bias])?.pop().expect("bias_relu"))
    }
}

#[derive(Clone)]
struct AftLayer {
    query: Linear,
    key: Linear,
    value: Linear,
    proj: Linear,
    ffn0: Linear,
    ffn2: Linear,
}

#[derive(Clone)]
struct Bilinear1d {
    i0: Array,
    i1: Array,
    w0: Array,
    w1: Array,
}

#[derive(Clone)]
struct Bilinear2x {
    h: Bilinear1d,
    w: Bilinear1d,
}

impl Bilinear2x {
    fn build(s: &Stream, in_h: usize, in_w: usize, dt: barz_mlx::Dtype) -> barz_mlx::Result<Self> {
        let make = |n: usize, axis: usize| -> barz_mlx::Result<Bilinear1d> {
            let out_n = n * 2;
            let mut i0 = Vec::with_capacity(out_n);
            let mut i1 = Vec::with_capacity(out_n);
            let mut w0 = Vec::with_capacity(out_n);
            let mut w1 = Vec::with_capacity(out_n);
            let max_i = (n - 1) as f32;
            for j in 0..out_n {
                let src = (((j as f32) + 0.5) * 0.5 - 0.5).clamp(0.0, max_i);
                let lo = src.floor() as usize;
                let hi = (lo + 1).min(n - 1);
                let frac = src - (lo as f32);
                i0.push(lo as i32);
                i1.push(hi as i32);
                w0.push(1.0 - frac);
                w1.push(frac);
            }
            let mut w_shape = [1i32; 4];
            w_shape[axis] = out_n as i32;
            let w0_arr = s.astype(&Array::from_f32(&w0, &w_shape), dt)?;
            let w1_arr = s.astype(&Array::from_f32(&w1, &w_shape), dt)?;
            let i0_arr = Array::from_i32(&i0, &[out_n as i32]);
            let i1_arr = Array::from_i32(&i1, &[out_n as i32]);
            barz_mlx::eval(&[&w0_arr, &w1_arr, &i0_arr, &i1_arr])?;
            Ok(Bilinear1d {
                i0: i0_arr,
                i1: i1_arr,
                w0: w0_arr,
                w1: w1_arr,
            })
        };
        Ok(Self {
            h: make(in_h, 1)?,
            w: make(in_w, 2)?,
        })
    }

    fn run(&self, s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
        let a = s.take(x, &self.h.i0, 1)?;
        let b = s.take(x, &self.h.i1, 1)?;
        let yh = s.add(&s.multiply(&a, &self.h.w0)?, &s.multiply(&b, &self.h.w1)?)?;
        let c = s.take(&yh, &self.w.i0, 2)?;
        let d = s.take(&yh, &self.w.i1, 2)?;
        s.add(&s.multiply(&c, &self.w.w0)?, &s.multiply(&d, &self.w.w1)?)
    }
}

const MAX_POOL2X2_SRC: &str = r#"
    uint c = thread_position_in_grid.x;
    uint ox = thread_position_in_grid.y;
    uint oy = thread_position_in_grid.z;
    if (c >= uint(C) || ox >= uint(W / 2) || oy >= uint(H / 2)) return;
    uint iy = oy * 2;
    uint ix = ox * 2;
    uint r0 = iy * uint(W) + ix;
    uint r1 = (iy + 1) * uint(W) + ix;
    T a = x[r0 * uint(C) + c];
    T b = x[(r0 + 1) * uint(C) + c];
    T d = x[r1 * uint(C) + c];
    T e = x[(r1 + 1) * uint(C) + c];
    y[(oy * uint(W / 2) + ox) * uint(C) + c] = max(max(a, b), max(d, e));
"#;

const BILINEAR_2X_SRC: &str = r#"
    uint c = thread_position_in_grid.x;
    uint ox = thread_position_in_grid.y;
    uint oy = thread_position_in_grid.z;
    uint ow = uint(W) * 2;
    uint oh = uint(H) * 2;
    if (c >= uint(C) || ox >= ow || oy >= oh) return;
    int ix0 = (int(ox) - 1) >> 1;
    int ix1 = ix0 + 1;
    float wx = (ox & 1) ? 0.25f : 0.75f;
    if (ox == 0) { ix0 = 0; ix1 = 0; wx = 0.0f; }
    else if (ox == ow - 1) { ix0 = W - 1; ix1 = W - 1; wx = 0.0f; }

    int iy0 = (int(oy) - 1) >> 1;
    int iy1 = iy0 + 1;
    float wy = (oy & 1) ? 0.25f : 0.75f;
    if (oy == 0) { iy0 = 0; iy1 = 0; wy = 0.0f; }
    else if (oy == oh - 1) { iy0 = H - 1; iy1 = H - 1; wy = 0.0f; }

    float v00 = float(x[(uint(iy0) * uint(W) + uint(ix0)) * uint(C) + c]);
    float v01 = float(x[(uint(iy0) * uint(W) + uint(ix1)) * uint(C) + c]);
    float v10 = float(x[(uint(iy1) * uint(W) + uint(ix0)) * uint(C) + c]);
    float v11 = float(x[(uint(iy1) * uint(W) + uint(ix1)) * uint(C) + c]);
    float top = v00 * (1.0f - wx) + v01 * wx;
    float bot = v10 * (1.0f - wx) + v11 * wx;
    y[(oy * ow + ox) * uint(C) + c] = static_cast<T>(top * (1.0f - wy) + bot * wy);
"#;

const CONV1A_RELU_SRC: &str = r#"
    threadgroup float tile[18][18];
    threadgroup float sw[216];
    threadgroup float sb[24];

    uint tx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint tid = ty * 16 + tx;
    int bx = int(threadgroup_position_in_grid.x) * 16;
    int by = int(threadgroup_position_in_grid.y) * 16;

    for (uint idx = tid; idx < 324; idx += 256) {
        uint ly = idx / 18;
        uint lx = idx % 18;
        int gy = by + int(ly) - 1;
        int gx = bx + int(lx) - 1;
        tile[ly][lx] = (gy >= 0 && gy < H && gx >= 0 && gx < W) ? float(x[gy * W + gx]) : 0.0f;
    }
    if (tid < 216) {
        sw[tid] = float(w[tid]);
    }
    if (tid < 24) {
        sb[tid] = float(b[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int gx = bx + int(tx);
    int gy = by + int(ty);
    if (gx >= W || gy >= H) return;

    float p0 = tile[ty + 0][tx + 0];
    float p1 = tile[ty + 0][tx + 1];
    float p2 = tile[ty + 0][tx + 2];
    float p3 = tile[ty + 1][tx + 0];
    float p4 = tile[ty + 1][tx + 1];
    float p5 = tile[ty + 1][tx + 2];
    float p6 = tile[ty + 2][tx + 0];
    float p7 = tile[ty + 2][tx + 1];
    float p8 = tile[ty + 2][tx + 2];

    device T* out = y + (uint(gy) * uint(W) + uint(gx)) * uint(OUT_C);
    for (uint o = 0; o < 24; ++o) {
        uint wb = o * 9;
        float acc = sb[o]
            + p0 * sw[wb + 0] + p1 * sw[wb + 1] + p2 * sw[wb + 2]
            + p3 * sw[wb + 3] + p4 * sw[wb + 4] + p5 * sw[wb + 5]
            + p6 * sw[wb + 6] + p7 * sw[wb + 7] + p8 * sw[wb + 8];
        out[o] = static_cast<T>(max(acc, 0.0f));
    }
    for (uint o = 24; o < uint(OUT_C); ++o) {
        out[o] = static_cast<T>(0.0f);
    }
"#;

const DEP_C_L2_UNSHUFFLE_SRC: &str = r#"
    threadgroup float sw[648];
    threadgroup float sb[3];

    uint tx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint tid = ty * 16 + tx;
    for (uint idx = tid; idx < 648; idx += 256) {
        sw[idx] = float(w[idx]);
    }
    if (tid < 3) {
        sb[tid] = float(b[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int gx = int(thread_position_in_grid.x);
    int gy = int(thread_position_in_grid.y);
    if (gx >= W || gy >= H) return;

    float acc0 = sb[0];
    float acc1 = sb[1];
    float acc2 = sb[2];
    for (int ky = 0; ky < 3; ++ky) {
        int ny = gy + ky - 1;
        if (ny < 0 || ny >= H) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int nx = gx + kx - 1;
            if (nx < 0 || nx >= W) continue;
            uint kbase = uint((ky * 3 + kx) * 24);
            const device T* p0 = x2_0 + (uint(ny) * uint(W) + uint(nx)) * 16;
            const device T* p1 = x3 + (uint(ny) * uint(W) + uint(nx)) * 8;
            for (uint c = 0; c < 16; ++c) {
                float v = float(p0[c]);
                acc0 += v * sw[0 * 216 + kbase + c];
                acc1 += v * sw[1 * 216 + kbase + c];
                acc2 += v * sw[2 * 216 + kbase + c];
            }
            for (uint c = 0; c < 8; ++c) {
                float v = float(p1[c]);
                acc0 += v * sw[0 * 216 + kbase + 16 + c];
                acc1 += v * sw[1 * 216 + kbase + 16 + c];
                acc2 += v * sw[2 * 216 + kbase + 16 + c];
            }
        }
    }
    acc0 = acc0 >= 0.0f ? acc0 : acc0 * 0.1f;
    acc1 = acc1 >= 0.0f ? acc1 : acc1 * 0.1f;
    acc2 = acc2 >= 0.0f ? acc2 : acc2 * 0.1f;
    float inv_norm = 1.0f / max(sqrt(acc0 * acc0 + acc1 * acc1 + acc2 * acc2), 1e-12f);
    uint cell = (uint(gy) >> 3) * uint(W >> 3) + (uint(gx) >> 3);
    uint sub = ((uint(gy) & 7) << 3) | (uint(gx) & 7);
    y[cell * 192 + 0 * 64 + sub] = static_cast<T>(acc0 * inv_norm);
    y[cell * 192 + 1 * 64 + sub] = static_cast<T>(acc1 * inv_norm);
    y[cell * 192 + 2 * 64 + sub] = static_cast<T>(acc2 * inv_norm);
"#;

const UP_DC_LRELU_SRC: &str = r#"
    threadgroup float sw[1152];
    threadgroup float sb[8];

    uint tx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint tid = ty * 16 + tx;
    for (uint idx = tid; idx < 1152; idx += 256) {
        sw[idx] = float(w[idx]);
    }
    if (tid < 8) {
        sb[tid] = float(b[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int gx = int(thread_position_in_grid.x);
    int gy = int(thread_position_in_grid.y);
    if (gx >= W || gy >= H) return;

    float acc0 = sb[0], acc1 = sb[1], acc2 = sb[2], acc3 = sb[3];
    float acc4 = sb[4], acc5 = sb[5], acc6 = sb[6], acc7 = sb[7];
    for (int ky = 0; ky < 3; ++ky) {
        int ny = gy + ky - 1;
        if (ny < 0 || ny >= H) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int nx = gx + kx - 1;
            if (nx < 0 || nx >= W) continue;
            uint kbase = uint((ky * 3 + kx) * 16);
            const device T* px = x + (uint(ny) * uint(W) + uint(nx)) * 16;
            for (uint c = 0; c < 16; ++c) {
                float v = float(px[c]);
                acc0 += v * sw[0 * 144 + kbase + c];
                acc1 += v * sw[1 * 144 + kbase + c];
                acc2 += v * sw[2 * 144 + kbase + c];
                acc3 += v * sw[3 * 144 + kbase + c];
                acc4 += v * sw[4 * 144 + kbase + c];
                acc5 += v * sw[5 * 144 + kbase + c];
                acc6 += v * sw[6 * 144 + kbase + c];
                acc7 += v * sw[7 * 144 + kbase + c];
            }
        }
    }
    device T* out = y + (uint(gy) * uint(W) + uint(gx)) * 8;
    out[0] = static_cast<T>(acc0 >= 0.0f ? acc0 : acc0 * 0.1f);
    out[1] = static_cast<T>(acc1 >= 0.0f ? acc1 : acc1 * 0.1f);
    out[2] = static_cast<T>(acc2 >= 0.0f ? acc2 : acc2 * 0.1f);
    out[3] = static_cast<T>(acc3 >= 0.0f ? acc3 : acc3 * 0.1f);
    out[4] = static_cast<T>(acc4 >= 0.0f ? acc4 : acc4 * 0.1f);
    out[5] = static_cast<T>(acc5 >= 0.0f ? acc5 : acc5 * 0.1f);
    out[6] = static_cast<T>(acc6 >= 0.0f ? acc6 : acc6 * 0.1f);
    out[7] = static_cast<T>(acc7 >= 0.0f ? acc7 : acc7 * 0.1f);
"#;

const KP_SOFTMAX_SHUFFLE_SRC: &str = r#"
    uint gx = thread_position_in_grid.x;
    uint gy = thread_position_in_grid.y;
    if (gx >= uint(GW) || gy >= uint(GH)) return;
    const device T* row = logits + (gy * uint(GW) + gx) * 65;
    float m = float(row[0]);
    for (uint i = 1; i < 65; ++i) {
        m = max(m, float(row[i]));
    }
    float vals[64];
    float sum = 0.0f;
    for (uint i = 0; i < 64; ++i) {
        float e = exp(float(row[i]) - m);
        vals[i] = e;
        sum += e;
    }
    sum += exp(float(row[64]) - m);
    float inv = 1.0f / sum;
    uint out_w = uint(GW) * 8;
    uint base_y = gy * 8;
    uint base_x = gx * 8;
    for (uint dy = 0; dy < 8; ++dy) {
        device float* dst = heatmap + (base_y + dy) * out_w + base_x;
        for (uint dx = 0; dx < 8; ++dx) {
            dst[dx] = vals[dy * 8 + dx] * inv;
        }
    }
"#;

struct Kernels {
    max_pool2x2: Kernel,
    bilinear_2x: Kernel,
    conv1a_relu: Kernel,
    up_dc_lrelu: Kernel,
    dep_c_l2_unshuffle: Kernel,
    kp_softmax_shuffle: Kernel,
}

impl Kernels {
    fn new() -> Result<Self, String> {
        Ok(Self {
            max_pool2x2: Kernel::new("barz_liftfeat_max_pool2x2", &["x"], &["y"], MAX_POOL2X2_SRC)
                .map_err(|e| e.to_string())?,
            bilinear_2x: Kernel::new("barz_liftfeat_bilinear_2x", &["x"], &["y"], BILINEAR_2X_SRC)
                .map_err(|e| e.to_string())?,
            conv1a_relu: Kernel::new("barz_liftfeat_conv1a_relu", &["x", "w", "b"], &["y"], CONV1A_RELU_SRC)
                .map_err(|e| e.to_string())?,
            up_dc_lrelu: Kernel::new("barz_liftfeat_up_dc_lrelu", &["x", "w", "b"], &["y"], UP_DC_LRELU_SRC)
                .map_err(|e| e.to_string())?,
            dep_c_l2_unshuffle: Kernel::new(
                "barz_liftfeat_dep_c_l2_unshuffle",
                &["x2_0", "x3", "w", "b"],
                &["y"],
                DEP_C_L2_UNSHUFFLE_SRC,
            )
            .map_err(|e| e.to_string())?,
            kp_softmax_shuffle: Kernel::new(
                "barz_liftfeat_kp_softmax_shuffle",
                &["logits"],
                &["heatmap"],
                KP_SOFTMAX_SHUFFLE_SRC,
            )
            .map_err(|e| e.to_string())?,
        })
    }
}

struct Weights {
    dt: barz_mlx::Dtype,
    use_gpu_kernels: bool,
    kernels: Option<Kernels>,
    // Backbone
    conv1a: Conv,
    conv1b: Conv,
    conv2a: Conv,
    conv2b: Conv,
    conv3a: Conv,
    conv3b: Conv,
    conv4a: Conv,
    conv4b: Conv,
    conv5a: Conv,
    conv5b: Conv,
    // Multi-scale fusion
    upsample5: Conv,
    conv_fusion45: Conv,
    upsample4: Conv,
    conv_fusion34: Conv,
    // Keypoint head
    kp_layers: [Conv; 5],
    kp_conv: Conv,
    // Descriptor head
    desc_layers: [Conv; 4],
    // Depth / normal head
    up_da: Conv,
    dep_a: Conv,
    up_db: Conv,
    dep_b: Conv,
    up_dc: Conv,
    dep_c: Conv,
    // FeatureBooster
    denc: [Linear; 3],
    /// Folded 4-layer linear `nenc` (`192 -> 128 -> 64 -> 64 -> 64`, no activation) folded in FP64.
    nenc: Linear,
    aft: [AftLayer; 3],
    // Index helpers (CPU fallback)
    idx0: Array,
    idx1: Array,
    // Precomputed 2x bilinear upsample tables (CPU fallback only)
    up_15x20: Bilinear2x,
    up_30x40: Bilinear2x,
    up_60x80: Bilinear2x,
    up_120x160: Bilinear2x,
    up_240x320: Bilinear2x,
}

fn max_pool2x2(s: &Stream, x: &Array, idx0: &Array, idx1: &Array) -> barz_mlx::Result<Array> {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    let (h2, w2) = (h / 2, w / 2);
    let r = s.reshape(x, &[b, h2, 2, w2, 2, c])?;
    let r0 = s.take(&r, idx0, 2)?;
    let r1 = s.take(&r, idx1, 2)?;
    let mh = s.maximum(&r0, &r1)?;
    let c0 = s.take(&mh, idx0, 3)?;
    let c1 = s.take(&mh, idx1, 3)?;
    s.maximum(&c0, &c1)
}

fn l2_normalize_last_f32(s: &Stream, x: &Array) -> barz_mlx::Result<Array> {
    let xf = if x.dtype() == dtype::MLX_FLOAT32 {
        x.clone()
    } else {
        s.astype(x, dtype::MLX_FLOAT32)?
    };
    let last_axis = (xf.shape().len() as i32) - 1;
    let sq_sum = s.sum_axis(&s.square(&xf)?, last_axis, true)?;
    let norm = s.maximum(&s.sqrt(&sq_sum)?, &Array::scalar(NORM_EPS))?;
    s.divide(&xf, &norm)
}

impl Weights {
    fn pool2x2(&self, s: &Stream, x: &Array, h: i32, w: i32, c: i32) -> barz_mlx::Result<Array> {
        if let Some(k) = self.kernels.as_ref().filter(|_| self.use_gpu_kernels) {
            let h2 = h / 2;
            let w2 = w / 2;
            let gx = c.min(32);
            let gy = w2.min(4);
            let gz = h2.min(2);
            let mut out = k.max_pool2x2.apply(
                s,
                &[x],
                &[
                    ("T", Template::Type(self.dt)),
                    ("H", Template::Int(h)),
                    ("W", Template::Int(w)),
                    ("C", Template::Int(c)),
                ],
                [c, w2, h2],
                [gx, gy, gz],
                &[(&[1, h2, w2, c], self.dt)],
            )?;
            Ok(out.pop().expect("max_pool2x2 output"))
        } else {
            max_pool2x2(s, x, &self.idx0, &self.idx1)
        }
    }

    fn upsample2x(
        &self,
        s: &Stream,
        x: &Array,
        h: i32,
        w: i32,
        c: i32,
        fallback: &Bilinear2x,
    ) -> barz_mlx::Result<Array> {
        if let Some(k) = self.kernels.as_ref().filter(|_| self.use_gpu_kernels) {
            let oh = h * 2;
            let ow = w * 2;
            let gx = c.min(32);
            let gy = ow.min(4);
            let gz = oh.min(2);
            let mut out = k.bilinear_2x.apply(
                s,
                &[x],
                &[
                    ("T", Template::Type(self.dt)),
                    ("H", Template::Int(h)),
                    ("W", Template::Int(w)),
                    ("C", Template::Int(c)),
                ],
                [c, ow, oh],
                [gx, gy, gz],
                &[(&[1, oh, ow, c], self.dt)],
            )?;
            Ok(out.pop().expect("bilinear_2x output"))
        } else {
            fallback.run(s, x)
        }
    }

    /// Run backbone + fusion from already InstanceNorm'd FP32 grayscale `[1, 480, 640, 1]`,
    /// returning fused features `[1, 60, 80, 64]` in `self.dt`.
    fn backbone_and_fusion(
        &self,
        s: &Stream,
        norm_gray_f32: &Array,
        bias_relu: &Function,
        bias_lrelu: &Function,
    ) -> barz_mlx::Result<Array> {
        let x1 = if let Some(k) = self.kernels.as_ref().filter(|_| self.use_gpu_kernels) {
            let mut out = k.conv1a_relu.apply(
                s,
                &[norm_gray_f32, &self.conv1a.w_ohwi, &self.conv1a.bias],
                &[
                    ("T", Template::Type(self.dt)),
                    ("H", Template::Int(NET_HEIGHT as i32)),
                    ("W", Template::Int(NET_WIDTH as i32)),
                    ("OUT_C", Template::Int(32)),
                ],
                [NET_WIDTH as i32, NET_HEIGHT as i32, 1],
                [16, 16, 1],
                &[(&[1, NET_HEIGHT as i32, NET_WIDTH as i32, 32], self.dt)],
            )?;
            out.pop().expect("conv1a_relu output")
        } else {
            let x0 = if self.dt == dtype::MLX_FLOAT32 {
                norm_gray_f32.clone()
            } else {
                s.astype(norm_gray_f32, self.dt)?
            };
            self.conv1a.run_relu(s, &x0, bias_relu)?
        };
        let x1 = self.conv1b.run_relu(s, &x1, bias_relu)?;
        let x1 = self.pool2x2(s, &x1, 480, 640, 32)?;

        let x2 = self.conv2a.run_relu(s, &x1, bias_relu)?;
        let x2 = self.conv2b.run_relu(s, &x2, bias_relu)?;
        let x2 = self.pool2x2(s, &x2, 240, 320, 32)?;

        let x3 = self.conv3a.run_relu(s, &x2, bias_relu)?;
        let x3 = self.conv3b.run_relu(s, &x3, bias_relu)?;
        let x3 = self.pool2x2(s, &x3, 120, 160, 64)?;

        let x4 = self.conv4a.run_relu(s, &x3, bias_relu)?;
        let x4 = self.conv4b.run_relu(s, &x4, bias_relu)?;
        let x4 = self.pool2x2(s, &x4, 60, 80, 64)?;

        let x5 = self.conv5a.run_relu(s, &x4, bias_relu)?;
        let x5 = self.conv5b.run_relu(s, &x5, bias_relu)?;
        let x5 = self.pool2x2(s, &x5, 30, 40, 128)?;

        // Feature fusion
        let x5_up = self.upsample2x(s, &x5, 15, 20, 128, &self.up_15x20)?;
        let x5_up = self.upsample5.run_lrelu(s, &x5_up, bias_lrelu)?;
        let f45 = self.conv_fusion45.run(s, &s.concatenate(&[&x4, &x5_up], 3)?)?;

        let x4_up = self.upsample2x(s, &f45, 30, 40, 64, &self.up_30x40)?;
        let x4_up = self.upsample4.run_lrelu(s, &x4_up, bias_lrelu)?;
        self.conv_fusion34.run(s, &s.concatenate(&[&x3, &x4_up], 3)?)
    }

    /// Keypoint head `[1, 60, 80, 64]` -> logits `[1, 60, 80, 65]` in `self.dt`.
    fn keypoint_logits(&self, s: &Stream, feat: &Array, bias_relu: &Function) -> barz_mlx::Result<Array> {
        let mut k = feat.clone();
        for layer in &self.kp_layers {
            k = layer.run_relu(s, &k, bias_relu)?;
        }
        self.kp_conv.run(s, &k)
    }

    /// Keypoint head `[1, 60, 80, 64]` -> `[1, 60, 80, 64]` FP32 probabilities (`softmax[:, :64]`).
    fn keypoint_scores64(&self, s: &Stream, feat: &Array, bias_relu: &Function) -> barz_mlx::Result<Array> {
        let logits = self.keypoint_logits(s, feat, bias_relu)?;
        let logits_f32 = if logits.dtype() == dtype::MLX_FLOAT32 {
            logits
        } else {
            s.astype(&logits, dtype::MLX_FLOAT32)?
        };
        let probs = s.softmax(&logits_f32, 3)?;
        s.slice(&probs, &[0, 0, 0, 0], &[1, GRID_H, GRID_W, 64])
    }

    /// Full LiftFeat forward pass: InstanceNorm'd FP32 grayscale `[1, 480, 640, 1]` ->
    /// `(refined descriptors [4800, 64] FP32 contiguous, heatmap [480, 640] FP32 contiguous)`.
    fn forward_full(
        &self,
        s: &Stream,
        norm_gray_f32: &Array,
        bias_relu: &Function,
        bias_lrelu: &Function,
    ) -> barz_mlx::Result<(Array, Array)> {
        let feat = self.backbone_and_fusion(s, norm_gray_f32, bias_relu, bias_lrelu)?;

        // Keypoint head -> contiguous 480x640 FP32 heatmap via softmax + pixel_shuffle(8).
        let heatmap = if let Some(k) = self.kernels.as_ref().filter(|_| self.use_gpu_kernels) {
            let logits = self.keypoint_logits(s, &feat, bias_relu)?;
            let mut out = k.kp_softmax_shuffle.apply(
                s,
                &[&logits],
                &[
                    ("T", Template::Type(self.dt)),
                    ("GH", Template::Int(GRID_H)),
                    ("GW", Template::Int(GRID_W)),
                ],
                [GRID_W, GRID_H, 1],
                [16, 12, 1],
                &[(&[NET_HEIGHT as i32, NET_WIDTH as i32], dtype::MLX_FLOAT32)],
            )?;
            out.pop().expect("kp_softmax_shuffle output")
        } else {
            let scores64 = self.keypoint_scores64(s, &feat, bias_relu)?;
            let hm = s.reshape(&scores64, &[1, GRID_H, GRID_W, 8, 8])?;
            let hm = s.transpose(&hm, &[0, 1, 3, 2, 4])?;
            s.reshape(&hm, &[NET_HEIGHT as i32, NET_WIDTH as i32])?
        };

        // Descriptor head: layer 0 has ReLU, layers 1..3 have no activation.
        let mut d = self.desc_layers[0].run_relu(s, &feat, bias_relu)?;
        d = self.desc_layers[1].run(s, &d)?;
        d = self.desc_layers[2].run(s, &d)?;
        d = self.desc_layers[3].run(s, &d)?;
        let desc_v = s.reshape(&d, &[GRID_CELLS, NET_CHANNELS as i32])?;

        // Depth/normal head (each bilinear_2x is shared between the skip and upsample conv).
        let x0 = self.upsample2x(s, &feat, 60, 80, 64, &self.up_60x80)?;
        let x1 = self.up_da.run_lrelu(s, &x0, bias_lrelu)?;
        let x1 = self.dep_a.run_lrelu(s, &s.concatenate(&[&x0, &x1], 3)?, bias_lrelu)?;

        let x1_0 = self.upsample2x(s, &x1, 120, 160, 32, &self.up_120x160)?;
        let x2 = self.up_db.run_lrelu(s, &x1_0, bias_lrelu)?;
        let x2 = self.dep_b.run_lrelu(s, &s.concatenate(&[&x1_0, &x2], 3)?, bias_lrelu)?;

        let x2_0 = self.upsample2x(s, &x2, 240, 320, 16, &self.up_240x320)?;
        let x3 = if let Some(k) = self.kernels.as_ref().filter(|_| self.use_gpu_kernels) {
            let mut out = k.up_dc_lrelu.apply(
                s,
                &[&x2_0, &self.up_dc.w_ohwi, &self.up_dc.bias],
                &[
                    ("T", Template::Type(self.dt)),
                    ("H", Template::Int(NET_HEIGHT as i32)),
                    ("W", Template::Int(NET_WIDTH as i32)),
                ],
                [NET_WIDTH as i32, NET_HEIGHT as i32, 1],
                [16, 16, 1],
                &[(&[1, NET_HEIGHT as i32, NET_WIDTH as i32, 8], self.dt)],
            )?;
            out.pop().expect("up_dc_lrelu output")
        } else {
            self.up_dc.run_lrelu(s, &x2_0, bias_lrelu)?
        };

        let normals_v = if let Some(k) = self.kernels.as_ref().filter(|_| self.use_gpu_kernels) {
            let mut out = k.dep_c_l2_unshuffle.apply(
                s,
                &[&x2_0, &x3, &self.dep_c.w_ohwi, &self.dep_c.bias],
                &[
                    ("T", Template::Type(self.dt)),
                    ("H", Template::Int(NET_HEIGHT as i32)),
                    ("W", Template::Int(NET_WIDTH as i32)),
                ],
                [NET_WIDTH as i32, NET_HEIGHT as i32, 1],
                [16, 16, 1],
                &[(&[GRID_CELLS, 192], self.dt)],
            )?;
            out.pop().expect("dep_c_l2_unshuffle output")
        } else {
            let n = self.dep_c.run_lrelu(s, &s.concatenate(&[&x2_0, &x3], 3)?, bias_lrelu)?;
            let normals_f32 = l2_normalize_last_f32(s, &n)?;
            let normals = if self.dt == dtype::MLX_FLOAT32 {
                normals_f32
            } else {
                s.astype(&normals_f32, self.dt)?
            };
            let nu = s.reshape(&normals, &[1, GRID_H, 8, GRID_W, 8, 3])?;
            let nu = s.transpose(&nu, &[0, 1, 3, 5, 2, 4])?;
            s.reshape(&nu, &[GRID_CELLS, 192])?
        };

        // FeatureBooster: denc (residual MLP with ReLU), folded nenc (4-layer linear),
        // then 3 AFT attentional + FFN blocks.
        let mut h = self.denc[0].run_relu(s, &desc_v, bias_relu)?;
        h = self.denc[1].run_relu(s, &h, bias_relu)?;
        let mut x = s.add(&desc_v, &self.denc[2].run(s, &h)?)?;
        x = s.add(&x, &self.nenc.run(s, &normals_v)?)?;

        for layer in &self.aft {
            let q = layer.query.run(s, &x)?;
            let k = layer.key.run(s, &x)?;
            let v = layer.value.run(s, &x)?;
            // Compute AFT softmax and weighted sum across 4,800 cells in FP32.
            let (qf, kf, vf) = if self.dt == dtype::MLX_FLOAT32 {
                (q, k, v)
            } else {
                (
                    s.astype(&q, dtype::MLX_FLOAT32)?,
                    s.astype(&k, dtype::MLX_FLOAT32)?,
                    s.astype(&v, dtype::MLX_FLOAT32)?,
                )
            };
            let kw = s.softmax(&kf, 0)?;
            let kv = s.sum_axis(&s.multiply(&kw, &vf)?, 0, true)?;
            let att_f32 = s.multiply(&qf, &kv)?;
            let att = if self.dt == dtype::MLX_FLOAT32 {
                att_f32
            } else {
                s.astype(&att_f32, self.dt)?
            };
            x = s.add(&x, &layer.proj.run(s, &att)?)?;

            let f = layer.ffn0.run_relu(s, &x, bias_relu)?;
            x = s.add(&x, &layer.ffn2.run(s, &f)?)?;
        }

        // Final L2 normalize in FP32 -> contiguous [4800, 64] (transposed to [64, 60, 80] on CPU).
        let refined = l2_normalize_last_f32(s, &x)?;
        Ok((refined, heatmap))
    }

    /// Pooled-heatmap-only fast path (skips descriptor_head, depth_head, and feature_boost):
    /// InstanceNorm'd FP32 grayscale `[1, 480, 640, 1]` -> `[60, 80]` FP32 8×8 cell means.
    fn forward_pooled_heatmap(
        &self,
        s: &Stream,
        norm_gray_f32: &Array,
        bias_relu: &Function,
        bias_lrelu: &Function,
    ) -> barz_mlx::Result<Array> {
        let feat = self.backbone_and_fusion(s, norm_gray_f32, bias_relu, bias_lrelu)?;
        let scores64 = self.keypoint_scores64(s, &feat, bias_relu)?;
        let pooled = s.mean_axis(&scores64, 3, false)?;
        s.reshape(&pooled, &[GRID_H, GRID_W])
    }
}

/// LiftFeat running natively on macOS MLX (`480 × 640`).
pub struct LiftFeatMlx {
    stream: Stream,
    dtype: Dtype,
    weights: Weights,
    bias_relu_fn: Function,
    bias_lrelu_fn: Function,
}

impl std::fmt::Debug for LiftFeatMlx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiftFeatMlx").field("dtype", &self.dtype).finish()
    }
}

fn take_f32_checked(
    cpu: &Stream,
    tensors: &mut BTreeMap<String, Array>,
    key: &str,
    expected_shape: &[i32],
) -> Result<Vec<f32>, String> {
    let arr = tensors
        .remove(key)
        .ok_or_else(|| format!("LiftFeat MLX weights missing tensor {key:?}"))?;
    if arr.shape() != expected_shape {
        return Err(format!(
            "LiftFeat MLX tensor {key:?}: expected shape {expected_shape:?}, got {:?}",
            arr.shape()
        ));
    }
    cpu.to_f32(&arr).map_err(|e| format!("reading {key:?}: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn load_conv_padded(
    cpu: &Stream,
    dev: &Stream,
    tensors: &mut BTreeMap<String, Array>,
    conv_key: &str,
    bn_key: Option<(&str, bool)>,
    has_conv_bias: bool,
    out_ch: usize,
    in_ch: usize,
    pad_out: usize,
    pad_in: usize,
    dt: barz_mlx::Dtype,
) -> Result<Conv, String> {
    assert!(pad_out >= out_ch && pad_in >= in_ch);
    let w_oihw = take_f32_checked(
        cpu,
        tensors,
        &format!("{conv_key}.weight"),
        &[out_ch as i32, in_ch as i32, 3, 3],
    )?;
    let b_raw = if has_conv_bias {
        take_f32_checked(cpu, tensors, &format!("{conv_key}.bias"), &[out_ch as i32])?
    } else {
        vec![0.0f32; out_ch]
    };

    let (scale, shift) = match bn_key {
        None => (vec![1.0f64; out_ch], vec![0.0f64; out_ch]),
        Some((bn, affine)) => {
            let mean = take_f32_checked(cpu, tensors, &format!("{bn}.running_mean"), &[out_ch as i32])?;
            let var = take_f32_checked(cpu, tensors, &format!("{bn}.running_var"), &[out_ch as i32])?;
            let (gamma, beta) = if affine {
                (
                    take_f32_checked(cpu, tensors, &format!("{bn}.weight"), &[out_ch as i32])?,
                    take_f32_checked(cpu, tensors, &format!("{bn}.bias"), &[out_ch as i32])?,
                )
            } else {
                (vec![1.0f32; out_ch], vec![0.0f32; out_ch])
            };
            let mut sc = Vec::with_capacity(out_ch);
            let mut sh = Vec::with_capacity(out_ch);
            for o in 0..out_ch {
                let inv = (gamma[o] as f64) / ((var[o] as f64) + BN_EPS).sqrt();
                sc.push(inv);
                sh.push((beta[o] as f64) - (mean[o] as f64) * inv);
            }
            (sc, sh)
        }
    };

    // Fold Conv+BN in FP64, transpose OIHW -> MLX OHWI, and optionally zero-pad channels to
    // multiples of 32 so MLX dispatches its fast simdgroup implicit-GEMM conv kernel.
    let mut w_ohwi = vec![0.0f32; pad_out * 3 * 3 * pad_in];
    let mut b_folded = vec![0.0f32; pad_out];
    for o in 0..out_ch {
        let s = scale[o];
        b_folded[o] = ((b_raw[o] as f64) * s + shift[o]) as f32;
        for i in 0..in_ch {
            for ky in 0..3 {
                for kx in 0..3 {
                    let src = ((o * in_ch + i) * 3 + ky) * 3 + kx;
                    let dst = ((o * 3 + ky) * 3 + kx) * pad_in + i;
                    w_ohwi[dst] = ((w_oihw[src] as f64) * s) as f32;
                }
            }
        }
    }

    let w_arr = dev
        .astype(&Array::from_f32(&w_ohwi, &[pad_out as i32, 3, 3, pad_in as i32]), dt)
        .map_err(|e| e.to_string())?;
    let b_arr = dev
        .astype(&Array::from_f32(&b_folded, &[pad_out as i32]), dt)
        .map_err(|e| e.to_string())?;
    barz_mlx::eval(&[&w_arr, &b_arr]).map_err(|e| e.to_string())?;
    Ok(Conv {
        w_ohwi: w_arr,
        bias: b_arr,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_conv(
    cpu: &Stream,
    dev: &Stream,
    tensors: &mut BTreeMap<String, Array>,
    conv_key: &str,
    bn_key: Option<(&str, bool)>,
    has_conv_bias: bool,
    out_ch: usize,
    in_ch: usize,
    dt: barz_mlx::Dtype,
) -> Result<Conv, String> {
    load_conv_padded(
        cpu,
        dev,
        tensors,
        conv_key,
        bn_key,
        has_conv_bias,
        out_ch,
        in_ch,
        out_ch,
        in_ch,
        dt,
    )
}

fn load_linear(
    cpu: &Stream,
    dev: &Stream,
    tensors: &mut BTreeMap<String, Array>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    dt: barz_mlx::Dtype,
) -> Result<Linear, String> {
    let w_oi = take_f32_checked(
        cpu,
        tensors,
        &format!("{prefix}.weight"),
        &[out_dim as i32, in_dim as i32],
    )?;
    let b = take_f32_checked(cpu, tensors, &format!("{prefix}.bias"), &[out_dim as i32])?;
    let mut w_io = vec![0.0f32; in_dim * out_dim];
    for o in 0..out_dim {
        for i in 0..in_dim {
            w_io[i * out_dim + o] = w_oi[o * in_dim + i];
        }
    }
    let w_t = dev
        .astype(&Array::from_f32(&w_io, &[in_dim as i32, out_dim as i32]), dt)
        .map_err(|e| e.to_string())?;
    let bias = dev
        .astype(&Array::from_f32(&b, &[out_dim as i32]), dt)
        .map_err(|e| e.to_string())?;
    barz_mlx::eval(&[&w_t, &bias]).map_err(|e| e.to_string())?;
    Ok(Linear { w_t, bias })
}

impl LiftFeatMlx {
    /// Load `liftfeat.safetensors` (either a file path or a directory containing
    /// `liftfeat.safetensors`) onto the macOS GPU in `dtype`.
    pub fn load(path: &Path, dtype: Dtype) -> Result<Self, String> {
        Self::load_on(path, Device::Gpu, dtype)
    }

    /// Load `liftfeat.safetensors` onto an explicit MLX `device` and `dtype`.
    pub fn load_on(path: &Path, device: Device, dtype: Dtype) -> Result<Self, String> {
        Self::load_with_options(path, device, dtype, device == Device::Gpu)
    }

    /// Load `liftfeat.safetensors` using only portable MLX operations (no Metal custom kernels),
    /// matching the cross-backend MLX graph used off Metal / on ROCm or CPU.
    pub fn load_portable(path: &Path, device: Device, dtype: Dtype) -> Result<Self, String> {
        Self::load_with_options(path, device, dtype, false)
    }

    fn load_with_options(path: &Path, device: Device, dtype: Dtype, use_metal_kernels: bool) -> Result<Self, String> {
        let file = if path.is_dir() {
            path.join("liftfeat.safetensors")
        } else {
            path.to_path_buf()
        };
        let cpu = Stream::new(Device::Cpu);
        let tensors = cpu
            .load_safetensors(&file)
            .map_err(|e| format!("loading {}: {e}", file.display()))?;
        Self::from_tensors_with_options(tensors, device, dtype, use_metal_kernels)
    }

    /// Build from an in-memory PyTorch-named tensor map (useful for synthetic GPU tests).
    pub fn from_tensors(tensors: BTreeMap<String, Array>, device: Device, dtype: Dtype) -> Result<Self, String> {
        Self::from_tensors_with_options(tensors, device, dtype, device == Device::Gpu)
    }

    /// Build from an in-memory tensor map with explicit control over Metal custom kernels.
    pub fn from_tensors_with_options(
        mut tensors: BTreeMap<String, Array>,
        device: Device,
        dtype: Dtype,
        use_metal_kernels: bool,
    ) -> Result<Self, String> {
        let cpu = Stream::new(Device::Cpu);
        let stream = Stream::new(device);
        let dt = dtype.as_mlx();

        let conv =
            |t: &mut BTreeMap<String, Array>, k: &str, bn: Option<(&str, bool)>, bias: bool, o: usize, i: usize| {
                load_conv(&cpu, &stream, t, k, bn, bias, o, i, dt)
            };
        let conv_pad =
            |t: &mut BTreeMap<String, Array>,
             k: &str,
             bn: Option<(&str, bool)>,
             bias: bool,
             o: usize,
             i: usize,
             po: usize,
             pi: usize| { load_conv_padded(&cpu, &stream, t, k, bn, bias, o, i, po, pi, dt) };
        let lin =
            |t: &mut BTreeMap<String, Array>, k: &str, o: usize, i: usize| load_linear(&cpu, &stream, t, k, o, i, dt);

        let use_gpu_kernels = cfg!(target_os = "macos") && device == Device::Gpu && use_metal_kernels;
        let kernels = if use_gpu_kernels { Some(Kernels::new()?) } else { None };
        let weights = Weights {
            dt,
            use_gpu_kernels,
            kernels,
            // Zero-pad backbone stages 1-2 from 24 -> 32 channels (mathematically identical) so
            // MLX dispatches its fast simdgroup implicit-GEMM conv2d kernel instead of fallback.
            conv1a: conv_pad(&mut tensors, "conv1a", None, true, 24, 1, 32, 1)?,
            conv1b: conv_pad(&mut tensors, "conv1b", None, true, 24, 24, 32, 32)?,
            conv2a: conv_pad(&mut tensors, "conv2a", None, true, 24, 24, 32, 32)?,
            conv2b: conv_pad(&mut tensors, "conv2b", None, true, 24, 24, 32, 32)?,
            conv3a: conv_pad(&mut tensors, "conv3a", None, true, 64, 24, 64, 32)?,
            conv3b: conv(&mut tensors, "conv3b", None, true, 64, 64)?,
            conv4a: conv(&mut tensors, "conv4a", None, true, 64, 64)?,
            conv4b: conv(&mut tensors, "conv4b", None, true, 64, 64)?,
            conv5a: conv(&mut tensors, "conv5a", None, true, 128, 64)?,
            conv5b: conv(&mut tensors, "conv5b", None, true, 128, 128)?,
            upsample5: conv(
                &mut tensors,
                "upsample5.conv",
                Some(("upsample5.bn", true)),
                true,
                64,
                128,
            )?,
            conv_fusion45: conv(&mut tensors, "conv_fusion45", None, true, 64, 128)?,
            upsample4: conv(
                &mut tensors,
                "upsample4.conv",
                Some(("upsample4.bn", true)),
                true,
                32,
                64,
            )?,
            conv_fusion34: conv(&mut tensors, "conv_fusion34", None, true, 64, 96)?,
            kp_layers: [
                conv(
                    &mut tensors,
                    "keypoint_head.layer1.layer.0",
                    Some(("keypoint_head.layer1.layer.1", false)),
                    false,
                    32,
                    64,
                )?,
                conv(
                    &mut tensors,
                    "keypoint_head.layer2.layer.0",
                    Some(("keypoint_head.layer2.layer.1", false)),
                    false,
                    32,
                    32,
                )?,
                conv(
                    &mut tensors,
                    "keypoint_head.layer3.layer.0",
                    Some(("keypoint_head.layer3.layer.1", false)),
                    false,
                    64,
                    32,
                )?,
                conv(
                    &mut tensors,
                    "keypoint_head.layer4.layer.0",
                    Some(("keypoint_head.layer4.layer.1", false)),
                    false,
                    64,
                    64,
                )?,
                conv(
                    &mut tensors,
                    "keypoint_head.layer5.layer.0",
                    Some(("keypoint_head.layer5.layer.1", false)),
                    false,
                    128,
                    64,
                )?,
            ],
            kp_conv: conv(
                &mut tensors,
                "keypoint_head.conv",
                Some(("keypoint_head.bn", true)),
                true,
                65,
                128,
            )?,
            desc_layers: [
                conv(
                    &mut tensors,
                    "descriptor_head.layer.0.layer.0",
                    Some(("descriptor_head.layer.0.layer.1", false)),
                    false,
                    32,
                    64,
                )?,
                conv(
                    &mut tensors,
                    "descriptor_head.layer.1.layer.0",
                    Some(("descriptor_head.layer.1.layer.1", false)),
                    false,
                    32,
                    32,
                )?,
                conv(
                    &mut tensors,
                    "descriptor_head.layer.2.layer.0",
                    Some(("descriptor_head.layer.2.layer.1", false)),
                    false,
                    64,
                    32,
                )?,
                conv(
                    &mut tensors,
                    "descriptor_head.layer.3.layer.0",
                    Some(("descriptor_head.layer.3.layer.1", false)),
                    false,
                    64,
                    64,
                )?,
            ],
            up_da: conv(
                &mut tensors,
                "depth_head.upsampleDa.conv",
                Some(("depth_head.upsampleDa.bn", true)),
                true,
                32,
                64,
            )?,
            dep_a: conv(
                &mut tensors,
                "depth_head.convDepa",
                Some(("depth_head.bnDepa", true)),
                true,
                32,
                96,
            )?,
            up_db: conv(
                &mut tensors,
                "depth_head.upsampleDb.conv",
                Some(("depth_head.upsampleDb.bn", true)),
                true,
                16,
                32,
            )?,
            dep_b: conv(
                &mut tensors,
                "depth_head.convDepb",
                Some(("depth_head.bnDepb", true)),
                true,
                16,
                48,
            )?,
            up_dc: conv(
                &mut tensors,
                "depth_head.upsampleDc.conv",
                Some(("depth_head.upsampleDc.bn", true)),
                true,
                8,
                16,
            )?,
            dep_c: conv(
                &mut tensors,
                "depth_head.convDepc",
                Some(("depth_head.bnDepc", true)),
                true,
                3,
                24,
            )?,
            denc: [
                lin(&mut tensors, "feature_boost.denc.encoder.0", 64, 64)?,
                lin(&mut tensors, "feature_boost.denc.encoder.2", 64, 64)?,
                lin(&mut tensors, "feature_boost.denc.encoder.4", 64, 64)?,
            ],
            nenc: load_folded_nenc(&cpu, &stream, &mut tensors, dt)?,
            aft: [
                load_aft_layer(&cpu, &stream, &mut tensors, 0, dt)?,
                load_aft_layer(&cpu, &stream, &mut tensors, 1, dt)?,
                load_aft_layer(&cpu, &stream, &mut tensors, 2, dt)?,
            ],
            idx0: Array::scalar_i32(0),
            idx1: Array::scalar_i32(1),
            up_15x20: Bilinear2x::build(&stream, 15, 20, dt).map_err(|e| e.to_string())?,
            up_30x40: Bilinear2x::build(&stream, 30, 40, dt).map_err(|e| e.to_string())?,
            up_60x80: Bilinear2x::build(&stream, 60, 80, dt).map_err(|e| e.to_string())?,
            up_120x160: Bilinear2x::build(&stream, 120, 160, dt).map_err(|e| e.to_string())?,
            up_240x320: Bilinear2x::build(&stream, 240, 320, dt).map_err(|e| e.to_string())?,
        };

        let bias_relu_fn = Function::compile(device, move |inputs| {
            let s = Stream::new(device);
            let y = s.add(&inputs[0], &inputs[1])?;
            let z = s.astype(&Array::scalar(0.0), y.dtype())?;
            Ok(vec![s.maximum(&y, &z)?])
        })
        .map_err(|e| e.to_string())?;
        let bias_lrelu_fn = Function::compile(device, move |inputs| {
            let s = Stream::new(device);
            let y = s.add(&inputs[0], &inputs[1])?;
            let sl = s.astype(&Array::scalar(0.1), y.dtype())?;
            Ok(vec![s.maximum(&y, &s.multiply(&y, &sl)?)?])
        })
        .map_err(|e| e.to_string())?;

        Ok(Self {
            stream,
            dtype,
            weights,
            bias_relu_fn,
            bias_lrelu_fn,
        })
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Run LiftFeat on an exact `[1, 3, 480, 640]` NCHW float32 RGB image in `0..1`
    /// (matching PyTorch's `ref_input.f32` / `live_input.f32` layout).
    ///
    /// Returns `(descriptors [64 * 60 * 80], heatmap [480 * 640], network_ms)` including GPU
    /// synchronization and host readback.
    pub fn forward_nchw(&self, input_nchw: &[f32]) -> Result<(Vec<f32>, Vec<f32>, f64), String> {
        let plane = NET_HEIGHT * NET_WIDTH;
        if input_nchw.len() != 3 * plane {
            return Err(format!(
                "LiftFeat MLX NCHW input length {} != expected {}",
                input_nchw.len(),
                3 * plane
            ));
        }
        let mut gray = vec![0.0f32; plane];
        let r = &input_nchw[0..plane];
        let g = &input_nchw[plane..2 * plane];
        let b = &input_nchw[2 * plane..3 * plane];
        for i in 0..plane {
            gray[i] = (r[i] + g[i] + b[i]) / 3.0;
        }
        self.forward_gray(&gray)
    }

    /// Run LiftFeat on an RGB8 frame with orientation `lie`, returning
    /// `(descriptors [64 * 60 * 80], heatmap [480 * 640], network_ms)` including GPU
    /// synchronization and host readback.
    pub fn forward_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        lie: Lie,
    ) -> Result<(Vec<f32>, Vec<f32>, f64), String> {
        let mut gray = gray_input(rgb, width, height, lie)?;
        instance_norm_inplace(&mut gray);
        self.forward_norm_gray(&gray)
    }

    fn forward_gray(&self, gray: &[f32]) -> Result<(Vec<f32>, Vec<f32>, f64), String> {
        let mut norm = gray.to_vec();
        instance_norm_inplace(&mut norm);
        self.forward_norm_gray(&norm)
    }

    fn forward_norm_gray(&self, norm: &[f32]) -> Result<(Vec<f32>, Vec<f32>, f64), String> {
        let start = Instant::now();
        let x = Array::from_f32(norm, &[1, NET_HEIGHT as i32, NET_WIDTH as i32, 1]);
        let (refined_arr, heat_arr) = self
            .weights
            .forward_full(&self.stream, &x, &self.bias_relu_fn, &self.bias_lrelu_fn)
            .map_err(|e| e.to_string())?;
        barz_mlx::eval(&[&refined_arr, &heat_arr]).map_err(|e| e.to_string())?;
        let refined = self.stream.to_f32(&refined_arr).map_err(|e| e.to_string())?;
        let heat = self.stream.to_f32(&heat_arr).map_err(|e| e.to_string())?;
        let grid = transpose_cells_to_chw(&refined);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        if !grid.iter().all(|v| v.is_finite()) || !heat.iter().all(|v| v.is_finite()) {
            return Err("LiftFeat MLX produced non-finite output".into());
        }
        Ok((grid, heat, ms))
    }

    /// Run only the backbone + fusion + keypoint head and compute the `8×8`-pooled heatmap
    /// directly on GPU in source-image orientation (`80×60` landscape, `60×80` portrait),
    /// skipping the descriptor head, depth head, and FeatureBooster.
    pub fn forward_pooled_heatmap_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        lie: Lie,
    ) -> Result<(Vec<f32>, usize, usize, f64), String> {
        let mut gray = gray_input(rgb, width, height, lie)?;
        instance_norm_inplace(&mut gray);
        let start = Instant::now();
        let x = Array::from_f32(&gray, &[1, NET_HEIGHT as i32, NET_WIDTH as i32, 1]);
        let pooled_arr = self
            .weights
            .forward_pooled_heatmap(&self.stream, &x, &self.bias_relu_fn, &self.bias_lrelu_fn)
            .map_err(|e| e.to_string())?;
        let raw = self.stream.to_f32(&pooled_arr).map_err(|e| e.to_string())?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        if !raw.iter().all(|v| v.is_finite()) {
            return Err("LiftFeat MLX pooled heatmap produced non-finite output".into());
        }
        const NET_FH: usize = NET_HEIGHT / 8; // 60
        const NET_FW: usize = NET_WIDTH / 8; // 80
        if lie.transposed {
            let mut out = vec![0.0f32; NET_FH * NET_FW];
            for ny in 0..NET_FH {
                for nx in 0..NET_FW {
                    out[nx * NET_FH + ny] = raw[ny * NET_FW + nx];
                }
            }
            Ok((out, NET_FH, NET_FW, ms))
        } else {
            Ok((raw, NET_FW, NET_FH, ms))
        }
    }
}

/// Exact `InstanceNorm2d(1, eps=1e-5, affine=False)` in place in FP64 accumulation + SIMD-friendly f32 scale.
fn instance_norm_inplace(gray: &mut [f32]) {
    let n = gray.len() as f64;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in gray.iter() {
        let vf = f64::from(v);
        sum += vf;
        sum_sq += vf * vf;
    }
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    let mean_f = mean as f32;
    let inv_std = (1.0 / (var + f64::from(IN_EPS)).sqrt()) as f32;
    for v in gray.iter_mut() {
        *v = (*v - mean_f) * inv_std;
    }
}

/// Transpose contiguous `[4800, 64]` descriptors to NCHW `[64, 60, 80]` on CPU.
fn transpose_cells_to_chw(cells_hwc: &[f32]) -> Vec<f32> {
    const CELLS: usize = (NET_HEIGHT / 8) * (NET_WIDTH / 8); // 4800
    debug_assert_eq!(cells_hwc.len(), CELLS * NET_CHANNELS);
    let mut out = vec![0.0f32; CELLS * NET_CHANNELS];
    for cell in 0..CELLS {
        let row = &cells_hwc[cell * NET_CHANNELS..(cell + 1) * NET_CHANNELS];
        for c in 0..NET_CHANNELS {
            out[c * CELLS + cell] = row[c];
        }
    }
    out
}

/// Fold `NormalEncoder` (`MLP_no_ReLU([192, 128, 64, 64, 64])`: 4 consecutive Linear layers
/// with no activation) into a single mathematically identical `192 -> 64` Linear in FP64.
fn load_folded_nenc(
    cpu: &Stream,
    dev: &Stream,
    tensors: &mut BTreeMap<String, Array>,
    dt: barz_mlx::Dtype,
) -> Result<Linear, String> {
    let dims = [(128usize, 192usize), (64, 128), (64, 64), (64, 64)];
    // Start with layer 0: W [128, 192], b [128].
    let w0 = take_f32_checked(cpu, tensors, "feature_boost.nenc.encoder.0.weight", &[128, 192])?;
    let b0 = take_f32_checked(cpu, tensors, "feature_boost.nenc.encoder.0.bias", &[128])?;
    let mut cur_w: Vec<f64> = w0.into_iter().map(f64::from).collect();
    let mut cur_b: Vec<f64> = b0.into_iter().map(f64::from).collect();
    let mut cur_out = dims[0].0;
    let in_dim = dims[0].1;

    for (layer_idx, &(next_out, next_in)) in dims.iter().enumerate().skip(1) {
        assert_eq!(next_in, cur_out);
        let wl = take_f32_checked(
            cpu,
            tensors,
            &format!("feature_boost.nenc.encoder.{layer_idx}.weight"),
            &[next_out as i32, next_in as i32],
        )?;
        let bl = take_f32_checked(
            cpu,
            tensors,
            &format!("feature_boost.nenc.encoder.{layer_idx}.bias"),
            &[next_out as i32],
        )?;
        let mut next_w = vec![0.0f64; next_out * in_dim];
        let mut next_b = vec![0.0f64; next_out];
        for o in 0..next_out {
            let mut bv = bl[o] as f64;
            for k in 0..cur_out {
                let w_ok = wl[o * cur_out + k] as f64;
                bv += w_ok * cur_b[k];
                for i in 0..in_dim {
                    next_w[o * in_dim + i] += w_ok * cur_w[k * in_dim + i];
                }
            }
            next_b[o] = bv;
        }
        cur_w = next_w;
        cur_b = next_b;
        cur_out = next_out;
    }

    let mut w_io = vec![0.0f32; in_dim * cur_out];
    for o in 0..cur_out {
        for i in 0..in_dim {
            w_io[i * cur_out + o] = cur_w[o * in_dim + i] as f32;
        }
    }
    let b_f32: Vec<f32> = cur_b.into_iter().map(|v| v as f32).collect();
    let w_t = dev
        .astype(&Array::from_f32(&w_io, &[in_dim as i32, cur_out as i32]), dt)
        .map_err(|e| e.to_string())?;
    let bias = dev
        .astype(&Array::from_f32(&b_f32, &[cur_out as i32]), dt)
        .map_err(|e| e.to_string())?;
    barz_mlx::eval(&[&w_t, &bias]).map_err(|e| e.to_string())?;
    Ok(Linear { w_t, bias })
}

fn load_aft_layer(
    cpu: &Stream,
    dev: &Stream,
    tensors: &mut BTreeMap<String, Array>,
    idx: usize,
    dt: barz_mlx::Dtype,
) -> Result<AftLayer, String> {
    let p = format!("feature_boost.attn_proj.layers.{idx}");
    Ok(AftLayer {
        query: load_linear(cpu, dev, tensors, &format!("{p}.attn.query"), 64, 64, dt)?,
        key: load_linear(cpu, dev, tensors, &format!("{p}.attn.key"), 64, 64, dt)?,
        value: load_linear(cpu, dev, tensors, &format!("{p}.attn.value"), 64, 64, dt)?,
        proj: load_linear(cpu, dev, tensors, &format!("{p}.attn.proj"), 64, 64, dt)?,
        ffn0: load_linear(cpu, dev, tensors, &format!("{p}.ffn.mlp.0"), 128, 64, dt)?,
        ffn2: load_linear(cpu, dev, tensors, &format!("{p}.ffn.mlp.2"), 64, 128, dt)?,
    })
}

/// Deterministic small-magnitude synthetic LiftFeat tensor map matching `liftfeat.safetensors`,
/// for zero-file MLX GPU tests.
pub fn synthetic_tensors(seed: u64) -> BTreeMap<String, Array> {
    struct Synth {
        state: u64,
        map: BTreeMap<String, Array>,
    }
    impl Synth {
        fn next(&mut self, scale: f32) -> f32 {
            self.state ^= self.state << 13;
            self.state ^= self.state >> 7;
            self.state ^= self.state << 17;
            let u = ((self.state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn put(&mut self, name: String, shape: &[i32], scale: f32) {
            let len: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..len).map(|_| self.next(scale)).collect();
            self.map.insert(name, Array::from_f32(&vals, shape));
        }
        fn put_const(&mut self, name: String, shape: &[i32], val: f32) {
            let len: usize = shape.iter().map(|&d| d as usize).product();
            self.map.insert(name, Array::from_f32(&vec![val; len], shape));
        }
        fn put_conv(&mut self, k: &str, bn: Option<(&str, bool)>, bias: bool, o: i32, i: i32) {
            self.put(format!("{k}.weight"), &[o, i, 3, 3], 0.05);
            if bias {
                self.put(format!("{k}.bias"), &[o], 0.01);
            }
            if let Some((b, affine)) = bn {
                self.put_const(format!("{b}.running_mean"), &[o], 0.0);
                self.put_const(format!("{b}.running_var"), &[o], 1.0);
                if affine {
                    self.put_const(format!("{b}.weight"), &[o], 1.0);
                    self.put_const(format!("{b}.bias"), &[o], 0.0);
                }
            }
        }
        fn put_lin(&mut self, k: &str, o: i32, i: i32) {
            self.put(format!("{k}.weight"), &[o, i], 0.05);
            self.put(format!("{k}.bias"), &[o], 0.01);
        }
    }

    let mut s = Synth {
        state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        map: BTreeMap::new(),
    };

    s.put_conv("conv1a", None, true, 24, 1);
    s.put_conv("conv1b", None, true, 24, 24);
    s.put_conv("conv2a", None, true, 24, 24);
    s.put_conv("conv2b", None, true, 24, 24);
    s.put_conv("conv3a", None, true, 64, 24);
    s.put_conv("conv3b", None, true, 64, 64);
    s.put_conv("conv4a", None, true, 64, 64);
    s.put_conv("conv4b", None, true, 64, 64);
    s.put_conv("conv5a", None, true, 128, 64);
    s.put_conv("conv5b", None, true, 128, 128);
    s.put_conv("upsample5.conv", Some(("upsample5.bn", true)), true, 64, 128);
    s.put_conv("conv_fusion45", None, true, 64, 128);
    s.put_conv("upsample4.conv", Some(("upsample4.bn", true)), true, 32, 64);
    s.put_conv("conv_fusion34", None, true, 64, 96);

    s.put_conv(
        "keypoint_head.layer1.layer.0",
        Some(("keypoint_head.layer1.layer.1", false)),
        false,
        32,
        64,
    );
    s.put_conv(
        "keypoint_head.layer2.layer.0",
        Some(("keypoint_head.layer2.layer.1", false)),
        false,
        32,
        32,
    );
    s.put_conv(
        "keypoint_head.layer3.layer.0",
        Some(("keypoint_head.layer3.layer.1", false)),
        false,
        64,
        32,
    );
    s.put_conv(
        "keypoint_head.layer4.layer.0",
        Some(("keypoint_head.layer4.layer.1", false)),
        false,
        64,
        64,
    );
    s.put_conv(
        "keypoint_head.layer5.layer.0",
        Some(("keypoint_head.layer5.layer.1", false)),
        false,
        128,
        64,
    );
    s.put_conv("keypoint_head.conv", Some(("keypoint_head.bn", true)), true, 65, 128);

    s.put_conv(
        "descriptor_head.layer.0.layer.0",
        Some(("descriptor_head.layer.0.layer.1", false)),
        false,
        32,
        64,
    );
    s.put_conv(
        "descriptor_head.layer.1.layer.0",
        Some(("descriptor_head.layer.1.layer.1", false)),
        false,
        32,
        32,
    );
    s.put_conv(
        "descriptor_head.layer.2.layer.0",
        Some(("descriptor_head.layer.2.layer.1", false)),
        false,
        64,
        32,
    );
    s.put_conv(
        "descriptor_head.layer.3.layer.0",
        Some(("descriptor_head.layer.3.layer.1", false)),
        false,
        64,
        64,
    );

    s.put_conv(
        "depth_head.upsampleDa.conv",
        Some(("depth_head.upsampleDa.bn", true)),
        true,
        32,
        64,
    );
    s.put_conv("depth_head.convDepa", Some(("depth_head.bnDepa", true)), true, 32, 96);
    s.put_conv(
        "depth_head.upsampleDb.conv",
        Some(("depth_head.upsampleDb.bn", true)),
        true,
        16,
        32,
    );
    s.put_conv("depth_head.convDepb", Some(("depth_head.bnDepb", true)), true, 16, 48);
    s.put_conv(
        "depth_head.upsampleDc.conv",
        Some(("depth_head.upsampleDc.bn", true)),
        true,
        8,
        16,
    );
    s.put_conv("depth_head.convDepc", Some(("depth_head.bnDepc", true)), true, 3, 24);

    s.put_lin("feature_boost.denc.encoder.0", 64, 64);
    s.put_lin("feature_boost.denc.encoder.2", 64, 64);
    s.put_lin("feature_boost.denc.encoder.4", 64, 64);
    s.put_lin("feature_boost.nenc.encoder.0", 128, 192);
    s.put_lin("feature_boost.nenc.encoder.1", 64, 128);
    s.put_lin("feature_boost.nenc.encoder.2", 64, 64);
    s.put_lin("feature_boost.nenc.encoder.3", 64, 64);
    for idx in 0..3 {
        let p = format!("feature_boost.attn_proj.layers.{idx}");
        s.put_lin(&format!("{p}.attn.query"), 64, 64);
        s.put_lin(&format!("{p}.attn.key"), 64, 64);
        s.put_lin(&format!("{p}.attn.value"), 64, 64);
        s.put_lin(&format!("{p}.attn.proj"), 64, 64);
        s.put_lin(&format!("{p}.ffn.mlp.0"), 128, 64);
        s.put_lin(&format!("{p}.ffn.mlp.2"), 64, 128);
    }

    s.map
}
