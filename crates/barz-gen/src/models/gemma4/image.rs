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

pub use crate::image::{Rgb8, resize};
use std::sync::Arc;

/// Pixels on a side of a patch.
pub const PATCH: usize = 16;
/// Patches on a side of what pools into one soft token.
pub const POOL: usize = 3;
/// Floats in a patch.
pub const PATCH_FLOATS: usize = PATCH * PATCH * 3;
/// Pixels on a side of a merged super-patch (`POOL × PATCH = 48`) used by Gemma 4 unified models.
pub const MERGED_PATCH: usize = PATCH * POOL;
/// Floats in a merged super-patch (`48 × 48 × 3 = 6,912`).
pub const MERGED_PATCH_FLOATS: usize = MERGED_PATCH * MERGED_PATCH * 3;
/// The soft-token budgets Gemma 4's processor accepts.
pub const BUDGETS: [usize; 5] = [70, 140, 280, 560, 1120];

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

impl Patches {
    /// Packs this image's valid `16×16` patches into `soft_tokens` row-major `48×48×3`
    /// super-patches (`[0, 1]` float32) and their `(x, y)` merged-grid positions, matching
    /// transformers' `Gemma4UnifiedImageProcessor::patches_merge` bit-for-bit.
    pub fn merged_48(&self) -> (Vec<f32>, Vec<[i32; 2]>) {
        let pw = self.width / PATCH;
        let mw = self.width / MERGED_PATCH;
        let mh = self.height / MERGED_PATCH;
        let n = mw * mh;
        debug_assert_eq!(n, self.soft_tokens);
        let mut out = vec![0.0f32; n * MERGED_PATCH_FLOATS];
        let mut positions = Vec::with_capacity(n);
        for my in 0..mh {
            for mx in 0..mw {
                let dst_patch = &mut out[(my * mw + mx) * MERGED_PATCH_FLOATS..][..MERGED_PATCH_FLOATS];
                for ky in 0..POOL {
                    let py = my * POOL + ky;
                    for kx in 0..POOL {
                        let px = mx * POOL + kx;
                        let src_patch = &self.patches[(py * pw + px) * PATCH_FLOATS..][..PATCH_FLOATS];
                        for y in 0..PATCH {
                            let dst_row = ((ky * PATCH + y) * MERGED_PATCH + kx * PATCH) * 3;
                            let src_row = y * PATCH * 3;
                            dst_patch[dst_row..dst_row + PATCH * 3]
                                .copy_from_slice(&src_patch[src_row..src_row + PATCH * 3]);
                        }
                    }
                }
                positions.push([mx as i32, my as i32]);
            }
        }
        (out, positions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_48_preserves_row_major_pixel_and_grid_order() {
        let (w, h) = (96usize, 48usize);
        let mut pixels = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                pixels[i] = x as u8;
                pixels[i + 1] = y as u8;
                pixels[i + 2] = ((x + y) % 251) as u8;
            }
        }
        let patches = preprocess(
            Rgb8 {
                width: w,
                height: h,
                pixels: &pixels,
            },
            70,
        )
        .unwrap();
        // 96x48 at budget 70 grows (e.g. to 336x144 or similar); build a direct Patches at 96x48
        // to test exact pixel placement independent of resize.
        let scale = 1.0f32 / 255.0;
        let pw = w / PATCH;
        let ph = h / PATCH;
        let mut pdata = vec![0.0f32; pw * ph * PATCH_FLOATS];
        let mut ppos = vec![-1i32; pw * ph * 2];
        for py in 0..ph {
            for px in 0..pw {
                let p = py * pw + px;
                let dst = &mut pdata[p * PATCH_FLOATS..][..PATCH_FLOATS];
                for y in 0..PATCH {
                    let row = ((py * PATCH + y) * w + px * PATCH) * 3;
                    for (d, &b) in dst[y * PATCH * 3..][..PATCH * 3]
                        .iter_mut()
                        .zip(&pixels[row..row + PATCH * 3])
                    {
                        *d = b as f32 * scale;
                    }
                }
                ppos[p * 2] = px as i32;
                ppos[p * 2 + 1] = py as i32;
            }
        }
        let direct = Patches {
            budget: 70,
            width: w,
            height: h,
            patches: pdata,
            positions: ppos,
            soft_tokens: 2,
        };
        let (merged, mpos) = direct.merged_48();
        assert_eq!(mpos, vec![[0, 0], [1, 0]]);
        assert_eq!(merged.len(), 2 * MERGED_PATCH_FLOATS);
        for my in 0..1 {
            for mx in 0..2 {
                let block = &merged[(my * 2 + mx) * MERGED_PATCH_FLOATS..][..MERGED_PATCH_FLOATS];
                for y in 0..MERGED_PATCH {
                    for x in 0..MERGED_PATCH {
                        let gx = mx * MERGED_PATCH + x;
                        let gy = my * MERGED_PATCH + y;
                        let o = (y * MERGED_PATCH + x) * 3;
                        assert_eq!(block[o], gx as f32 * scale);
                        assert_eq!(block[o + 1], gy as f32 * scale);
                        assert_eq!(block[o + 2], ((gx + gy) % 251) as f32 * scale);
                    }
                }
            }
        }
        assert!(patches.soft_tokens > 0);
    }
}

/// Gemma 4's vision models on a runtime: an image's patches to the embeddings the decoder
/// takes in its place.
pub trait Vision: std::fmt::Debug {
    /// The soft-token budgets it takes images at, smallest first.
    fn budgets(&self) -> Vec<usize>;

    /// The embeddings of `image`'s own soft tokens, in order, each of the decoder's width.
    fn embed(&mut self, image: &Patches) -> crate::causal_lm::Result<Vec<Arc<[f32]>>>;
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
