//! Qwen4's image preprocessing, for its vision encoder on either runtime:
//! an RGB image resized, keeping its aspect ratio, to the most pixels a number of image
//! tokens allows, then cut into the 32×32 squares the encoder takes, one for each token.
//!
//! The steps are LiteRT-LM's for this model (`qwen4_data_processor.cc`,
//! `image_preprocessor_utils.cc`), which is the only implementation the bundle has.
//!
//! - the size ([`target_size`]): scaled by `sqrt(tokens·32·32 / (h·w))`, each side then
//!   rounded down to a multiple of 32 (2×2 patches of 16, which the encoder merges into one
//!   token), a side that comes to 0 set to 32 and the other to `floor(long / short)·32`, at
//!   most `tokens·32`. Images grow as well as shrink. It is Gemma 4's rule with other
//!   numbers, and not the rule of the model's Hugging Face processor, which rounds each side
//!   to the nearest multiple;
//! - the resize: barz's ([`crate::image::resize`]), antialiased bicubic on uint8, which is
//!   what the Hugging Face processor does. LiteRT-LM resizes with stb's Catmull-Rom in
//!   linear light: the same kind of filter, not the same bytes;
//! - the squares ([`preprocess`]): each byte times `f32(1/255) / 0.5`, less 1 (so -1 to 1),
//!   squares row-major over the image, a square's pixels row-major with RGB interleaved; each
//!   square's position `[x, y]` (column, row) among the squares.
//!
//! The encoder is given the image twice, as the two frames its patches span in time. The
//! bundle's takes a fixed number of squares, to which its driver (`qwen4::vision`) pads.

use crate::image::{Rgb8, resize};
use std::sync::Arc;

/// Pixels on a side of a square: 2×2 patches of 16.
pub const SIDE: usize = 32;
/// Floats in a square.
pub const SQUARE_FLOATS: usize = SIDE * SIDE * 3;

/// An image ready for the vision encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Squares {
    /// The resized image's size, multiples of 32.
    pub width: usize,
    pub height: usize,
    /// The image's squares, [`SQUARE_FLOATS`] each: as many as it takes tokens.
    pub squares: Vec<f32>,
    /// Each square's position `[x, y]`, flattened.
    pub positions: Vec<i32>,
}

impl Squares {
    /// The image tokens the image takes: one a square.
    pub fn tokens(&self) -> usize {
        self.positions.len() / 2
    }
}

/// Qwen4's vision models on a runtime: an image's squares, or two frames' of a video, to the
/// embeddings the decoder takes in their place.
pub trait Vision: std::fmt::Debug {
    /// The most tokens an image can be.
    fn capacity(&self) -> usize;

    /// Encodes two `frames` of a video, or an image as both: each frame's squares
    /// ([`SQUARE_FLOATS`] each) at the `positions` they share (an `[x, y]` pair a square), a
    /// whole image's in reading order. An embedding of the decoder's width for each square,
    /// in order.
    fn encode(&mut self, frames: [&[f32]; 2], positions: &[i32]) -> crate::causal_lm::Result<Vec<Arc<[f32]>>>;
}

/// What preprocessing refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Qwen4 image: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// The model's patches (16×16 pixels) in a square: 2×2, merged into one token.
pub const PATCHES_A_SQUARE: usize = 4;

/// The size (height, width) an image of `height × width` is resized to, to take at most
/// `tokens` image tokens.
pub fn target_size(height: usize, width: usize, tokens: usize) -> Result<(usize, usize), Error> {
    size_in_patches(height, width, tokens * PATCHES_A_SQUARE)
}

/// [`target_size`], the allowance given in the model's patches: a video's frames are
/// allowed a share of its patches, which need not be whole tokens.
pub fn size_in_patches(height: usize, width: usize, patches: usize) -> Result<(usize, usize), Error> {
    let tokens = patches / PATCHES_A_SQUARE;
    if tokens == 0 {
        return Err(Error("an image of no tokens".into()));
    }
    if height == 0 || width == 0 {
        return Err(Error(format!("an image of {width}×{height}")));
    }
    let pixels = patches * SIDE * SIDE / PATCHES_A_SQUARE;
    let factor = (pixels as f64 / (height * width) as f64).sqrt();
    let mut h = (factor * height as f64 / SIDE as f64).floor() as usize * SIDE;
    let mut w = (factor * width as f64 / SIDE as f64).floor() as usize * SIDE;
    let longest = tokens * SIDE;
    match (h, w) {
        (0, 0) => return Err(Error(format!("an image of {width}×{height} resizes to nothing"))),
        (0, _) => {
            h = SIDE;
            w = ((width as f64 / height as f64).floor() as usize * SIDE).min(longest);
        }
        (_, 0) => {
            w = SIDE;
            h = ((height as f64 / width as f64).floor() as usize * SIDE).min(longest);
        }
        _ => {}
    }
    Ok((h, w))
}

/// `image` resized and cut into squares, at most `tokens` of them.
pub fn preprocess(image: Rgb8, tokens: usize) -> Result<Squares, Error> {
    let (height, width) = target_size(image.height, image.width, tokens)?;
    cut(image, height, width)
}

/// `image` resized to `height × width` (multiples of [`SIDE`]) and cut into squares.
pub fn cut(image: Rgb8, height: usize, width: usize) -> Result<Squares, Error> {
    if image.pixels.len() != image.width * image.height * 3 {
        return Err(Error(format!(
            "{} bytes for {}×{} RGB pixels",
            image.pixels.len(),
            image.width,
            image.height
        )));
    }
    if height == 0 || width == 0 || !height.is_multiple_of(SIDE) || !width.is_multiple_of(SIDE) {
        return Err(Error(format!("squares of {SIDE} do not cut {width}×{height}")));
    }
    let pixels = resize(image, height, width);
    let (across, down) = (width / SIDE, height / SIDE);
    let mut squares = vec![0.0f32; across * down * SQUARE_FLOATS];
    let mut positions = Vec::with_capacity(across * down * 2);
    let scale = (1.0f32 / 255.0) / 0.5;
    for sy in 0..down {
        for sx in 0..across {
            let square = &mut squares[(sy * across + sx) * SQUARE_FLOATS..][..SQUARE_FLOATS];
            for y in 0..SIDE {
                let row = ((sy * SIDE + y) * width + sx * SIDE) * 3;
                for (v, &b) in square[y * SIDE * 3..][..SIDE * 3]
                    .iter_mut()
                    .zip(&pixels[row..row + SIDE * 3])
                {
                    *v = b as f32 * scale - 1.0;
                }
            }
            positions.extend([sx as i32, sy as i32]);
        }
    }
    Ok(Squares {
        width,
        height,
        squares,
        positions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_keeps_the_aspect_ratio_within_the_tokens() {
        // A square image at the encoder's most: 24×24 squares.
        assert_eq!(target_size(1000, 1000, 576), Ok((768, 768)));
        assert_eq!(target_size(64, 64, 576), Ok((768, 768)), "small images grow");
        // 4:3, 576 tokens: 665.1 × 886.8 before rounding down.
        assert_eq!(target_size(3024, 4032, 576), Ok((640, 864)));
        assert_eq!(target_size(4032, 3024, 576), Ok((864, 640)));
        for (h, w, tokens) in [
            (480, 640, 280),
            (1, 5000, 64),
            (5000, 1, 64),
            (333, 777, 1),
            (90, 90, 3),
        ] {
            let (th, tw) = target_size(h, w, tokens).unwrap();
            assert!(th > 0 && tw > 0 && th % SIDE == 0 && tw % SIDE == 0, "{th}×{tw}");
            assert!((th / SIDE) * (tw / SIDE) <= tokens, "{h}×{w} at {tokens}: {th}×{tw}");
        }
        assert!(target_size(0, 10, 64).is_err());
        assert!(target_size(10, 10, 0).is_err());
    }

    #[test]
    fn squares_are_the_image_in_reading_order_from_minus_one_to_one() {
        // 64×32 pixels, already a size of its own: left square black, right square white,
        // but for one red pixel at the right square's second row, third column.
        let mut pixels = vec![0u8; 64 * 32 * 3];
        for y in 0..32 {
            for x in 32..64 {
                pixels[(y * 64 + x) * 3..][..3].fill(255);
            }
        }
        pixels[(64 + 34) * 3..][..3].copy_from_slice(&[255, 0, 0]);
        let squares = preprocess(
            Rgb8 {
                width: 64,
                height: 32,
                pixels: &pixels,
            },
            2,
        )
        .unwrap();
        assert_eq!((squares.height, squares.width, squares.tokens()), (32, 64, 2));
        assert_eq!(squares.positions, [0, 0, 1, 0]);
        let (left, right) = squares.squares.split_at(SQUARE_FLOATS);
        assert!(left.iter().all(|v| *v == -1.0));
        let red = (32 + 2) * 3;
        assert_eq!(right[red..red + 3], [1.0, -1.0, -1.0]);
        assert!(
            right
                .iter()
                .enumerate()
                .all(|(i, v)| *v == 1.0 || (red + 1..red + 3).contains(&i))
        );
    }

    #[test]
    fn pixels_that_are_not_the_image_are_refused() {
        let image = Rgb8 {
            width: 4,
            height: 4,
            pixels: &[0; 10],
        };
        assert!(preprocess(image, 4).is_err());
    }
}
