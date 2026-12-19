//! Images as models take them: RGB, a byte a channel, decoded by the caller, and the resize
//! the model families share: torchvision's antialiased bicubic on uint8, which is PIL's
//! algorithm in fixed point, the width first, then the height, each pass rounding to uint8.
//! Checked byte-exact against transformers through Gemma 4's preprocessing
//! (`tests/gemma4_vision_reference.rs`).

/// An image: `height` rows of `width` RGB pixels, a byte a channel.
#[derive(Debug, Clone, Copy)]
pub struct Rgb8<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

/// The cubic convolution kernel (a = -0.5), as PIL and torch's antialiased resize use it.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// One output position's taps: the first input index and the fixed-point weights.
struct Taps {
    first: usize,
    weights: Vec<i64>,
}

/// The taps of resampling `insize` samples to `size`, and the fixed-point bits of their
/// weights: torch's `_compute_indices_weights_aa` and its uint8 path's precision.
fn taps(insize: usize, size: usize) -> (Vec<Taps>, u32) {
    let scale = insize as f64 / size as f64;
    let (support, invscale) = if scale >= 1.0 {
        (2.0 * scale, 1.0 / scale)
    } else {
        (2.0, 1.0)
    };
    let mut all = Vec::with_capacity(size);
    let mut largest = 0.0f64;
    for i in 0..size {
        let center = scale * (i as f64 + 0.5);
        // Truncation toward zero, as C's (and Python's) int() does.
        let lo = ((center - support + 0.5) as i64).max(0) as usize;
        let hi = ((center + support + 0.5) as i64).min(insize as i64) as usize;
        let w: Vec<f64> = (0..hi - lo)
            .map(|j| cubic((j as f64 + lo as f64 - center + 0.5) * invscale))
            .collect();
        let total: f64 = w.iter().sum();
        let w: Vec<f64> = w.iter().map(|x| x / total).collect();
        largest = w.iter().copied().fold(largest, f64::max);
        all.push((lo, w));
    }
    // The most fractional bits, up to 22, that keep the largest weight within an i16.
    let mut bits = 0u32;
    while bits < 22 && ((0.5 + largest * (1u64 << (bits + 1)) as f64) as i64) < (1 << 15) {
        bits += 1;
    }
    let one = (1u64 << bits) as f64;
    let taps = all
        .into_iter()
        .map(|(first, w)| Taps {
            first,
            // Rounded half away from zero.
            weights: w
                .iter()
                .map(|x| ((x.abs() * one + 0.5).floor() as i64) * x.signum() as i64)
                .collect(),
        })
        .collect();
    (taps, bits)
}

/// Resamples `pixels` (rows of `width` RGB pixels) along one axis: across each row to
/// `to` columns, or down the columns to `to` rows.
fn resample(pixels: &[u8], width: usize, height: usize, to: usize, across: bool) -> Vec<u8> {
    let (insize, outer) = if across { (width, height) } else { (height, width) };
    let (taps, bits) = taps(insize, to);
    let (out_w, out_h) = if across { (to, height) } else { (width, to) };
    let mut out = vec![0u8; out_w * out_h * 3];
    for o in 0..outer {
        for (i, t) in taps.iter().enumerate() {
            for c in 0..3 {
                let mut acc: i64 = 1 << (bits - 1);
                for (j, w) in t.weights.iter().enumerate() {
                    let k = t.first + j;
                    let src = if across {
                        (o * width + k) * 3 + c
                    } else {
                        (k * width + o) * 3 + c
                    };
                    acc += pixels[src] as i64 * w;
                }
                let dst = if across {
                    (o * out_w + i) * 3 + c
                } else {
                    (i * out_w + o) * 3 + c
                };
                out[dst] = (acc >> bits).clamp(0, 255) as u8;
            }
        }
    }
    out
}

/// Resizes `image` to `height × width`: the width first, then the height, as torchvision's
/// antialiased bicubic resize of a uint8 image does on the CPU.
pub fn resize(image: Rgb8, height: usize, width: usize) -> Vec<u8> {
    let mut pixels = image.pixels.to_vec();
    let (mut w, h) = (image.width, image.height);
    if w != width {
        pixels = resample(&pixels, w, h, width, true);
        w = width;
    }
    if h != height {
        pixels = resample(&pixels, w, h, height, false);
    }
    pixels
}

/// A box a model placed around a thing in an image, in fractions of the image: 0 at its
/// left and top, 1 at its right and bottom. Each family reads these from its own form
/// (`models::gemma4::detection`, `models::qwen4::detection`).
#[derive(Debug, Clone, PartialEq)]
pub struct Detected {
    pub label: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}
