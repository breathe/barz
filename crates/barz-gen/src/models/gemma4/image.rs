//! Gemma 4's image preprocessing, as transformers' `Gemma4ImageProcessor` does it with its
//! torchvision backend: an RGB image resized, keeping its aspect ratio, to the most pixels a
//! soft-token budget allows, then cut into 16×16 patches with their positions. Checked
//! byte-exact against transformers (`tests/gemma4_vision_reference.rs`).
//!
//! The steps (`image_processing_gemma4.py`):
//!
//! - the size ([`target_size`]): scaled by `sqrt(9·budget·256 / (h·w))`, each side then
//!   rounded down to a multiple of 48 (3×3 patches of 16), a side that comes to 0 set to 48
//!   and the other to `floor(long / short)·48`, at most `budget·48`. Images grow as well as
//!   shrink;
//! - the resize ([`resize`]): torchvision's antialiased bicubic on uint8, which is PIL's
//!   algorithm in fixed point, the width first, then the height, each pass rounding to uint8;
//! - the patches ([`preprocess`]): each byte times `f32(1/255)` (a multiply, not a division:
//!   they differ in the last bit for some bytes), patches row-major over the image, a patch's
//!   pixels row-major with RGB interleaved; each patch's position `[x, y]` (column, row);
//!   then padding to `9·budget` patches, zero, at position `[-1, -1]`.
//!
//! No mean or standard deviation: the vision encoder scales its inputs itself.

/// Pixels on a side of a patch.
pub const PATCH: usize = 16;
/// Patches on a side of what pools into one soft token.
pub const POOL: usize = 3;
/// Floats in a patch.
pub const PATCH_FLOATS: usize = PATCH * PATCH * 3;
/// The soft-token budgets Gemma 4's processor accepts.
pub const BUDGETS: [usize; 5] = [70, 140, 280, 560, 1120];

/// An image: `height` rows of `width` RGB pixels, a byte a channel.
#[derive(Debug, Clone, Copy)]
pub struct Rgb8<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

/// An image ready for the vision encoder at one budget.
#[derive(Debug, Clone, PartialEq)]
pub struct Patches {
    pub budget: usize,
    /// The resized image's size, multiples of 48.
    pub width: usize,
    pub height: usize,
    /// `9·budget` patches of [`PATCH_FLOATS`], the image's first, then zeros.
    pub patches: Vec<f32>,
    /// `9·budget` positions `[x, y]`, flattened; `[-1, -1]` for padding.
    pub positions: Vec<i32>,
    /// The soft tokens the image takes: its patches over 9.
    pub soft_tokens: usize,
}

/// What preprocessing refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Gemma 4 image: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// The size (height, width) an image of `height × width` is resized to for `budget` soft
/// tokens.
pub fn target_size(height: usize, width: usize, budget: usize) -> Result<(usize, usize), Error> {
    if !BUDGETS.contains(&budget) {
        return Err(Error(format!(
            "a budget of {budget} soft tokens; Gemma 4 takes {BUDGETS:?}"
        )));
    }
    if height == 0 || width == 0 {
        return Err(Error(format!("an image of {width}×{height}")));
    }
    let max_patches = budget * POOL * POOL;
    let factor = ((max_patches * PATCH * PATCH) as f64 / (height * width) as f64).sqrt();
    let side = POOL * PATCH;
    let mut h = (factor * height as f64 / side as f64).floor() as usize * side;
    let mut w = (factor * width as f64 / side as f64).floor() as usize * side;
    let longest = (max_patches / (POOL * POOL)) * side;
    match (h, w) {
        (0, 0) => return Err(Error(format!("an image of {width}×{height} resizes to nothing"))),
        (0, _) => {
            h = side;
            w = ((width as f64 / height as f64).floor() as usize * side).min(longest);
        }
        (_, 0) => {
            w = side;
            h = ((height as f64 / width as f64).floor() as usize * side).min(longest);
        }
        _ => {}
    }
    Ok((h, w))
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

/// `image` resized and cut into patches for `budget` soft tokens.
pub fn preprocess(image: Rgb8, budget: usize) -> Result<Patches, Error> {
    if image.pixels.len() != image.width * image.height * 3 {
        return Err(Error(format!(
            "{} bytes for {}×{} RGB pixels",
            image.pixels.len(),
            image.width,
            image.height
        )));
    }
    let (height, width) = target_size(image.height, image.width, budget)?;
    let pixels = resize(image, height, width);
    let (pw, ph) = (width / PATCH, height / PATCH);
    let n = budget * POOL * POOL;
    let mut patches = vec![0.0f32; n * PATCH_FLOATS];
    let mut positions = vec![-1i32; n * 2];
    let scale = 1.0f32 / 255.0;
    for py in 0..ph {
        for px in 0..pw {
            let p = py * pw + px;
            let patch = &mut patches[p * PATCH_FLOATS..][..PATCH_FLOATS];
            for y in 0..PATCH {
                let row = ((py * PATCH + y) * width + px * PATCH) * 3;
                for (v, &b) in patch[y * PATCH * 3..][..PATCH * 3]
                    .iter_mut()
                    .zip(&pixels[row..row + PATCH * 3])
                {
                    *v = b as f32 * scale;
                }
            }
            positions[p * 2] = px as i32;
            positions[p * 2 + 1] = py as i32;
        }
    }
    Ok(Patches {
        budget,
        width,
        height,
        patches,
        positions,
        soft_tokens: pw * ph / (POOL * POOL),
    })
}
