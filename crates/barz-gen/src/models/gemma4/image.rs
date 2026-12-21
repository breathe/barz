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
