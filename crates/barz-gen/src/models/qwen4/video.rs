//! Qwen4's video preprocessing, as LiteRT-LM does it for the published bundle
//! (`Qwen4VideoInputExpander` in `qwen4_data_processor.cc`), which follows the Hugging Face
//! processor of the model's family:
//!
//! - a video is its frames, each with the time it was taken, in seconds ([`times`] gives
//!   them for frames taken evenly);
//! - frames `2k` and `2k + 1` are a pair, encoded together: the encoder's patches span two
//!   frames in time. An odd last frame is paired with itself, and a pair's time is the mean
//!   of its frames';
//! - the video's tokens ([`TOKENS`] unless asked otherwise) are shared among its pairs
//!   ([`frame_patches`]): each frame is resized as an image allowed that many patches is
//!   ([`super::image`]), so every frame of a video comes to one size, and more frames are
//!   smaller frames;
//! - in the prompt each pair is `<1.5 seconds>` ([`mark`]) and then its rows between
//!   `<|vision_start|>` and `<|vision_end|>`, in order, where the video's part was
//!   (`qwen4::prompt_with_images`).

use super::image::{Error, PATCHES_A_SQUARE, Squares, cut, size_in_patches};
use crate::image::Rgb8;

/// The image tokens a video takes over all its pairs of frames, unless asked otherwise.
pub const TOKENS: usize = 768;

/// Frames a second, of frames that come without their times.
pub const FRAMES_A_SECOND: f64 = 2.0;

/// Two frames of a video, ready for the vision encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    /// When the pair is: the mean of its frames' times, in seconds.
    pub seconds: f64,
    /// The first frame, and the positions both frames' squares share.
    pub first: Squares,
    /// The second frame's squares; the first's again for an odd last frame.
    pub second: Vec<f32>,
}

/// When each of `frames` frames taken `a_second` a second is, the first at 0.
pub fn times(frames: usize, a_second: f64) -> Vec<f64> {
    (0..frames).map(|i| i as f64 / a_second).collect()
}

/// The patches (16×16 pixels; [`PATCHES_A_SQUARE`] a token) each frame of a video of
/// `frames` frames is allowed, for the video to take about `tokens` tokens: an equal share
/// for each pair, at least one token's and at most `most` tokens' (what the encoder takes).
pub fn frame_patches(frames: usize, tokens: usize, most: usize) -> usize {
    let pairs = frames.div_ceil(2).max(1);
    (tokens.saturating_mul(PATCHES_A_SQUARE) / pairs)
        .clamp(PATCHES_A_SQUARE, most.max(1).saturating_mul(PATCHES_A_SQUARE))
}

/// What a pair of frames at `seconds` is marked with in the prompt, before its rows.
pub fn mark(seconds: f64) -> String {
    format!("<{seconds:.1} seconds>")
}

/// Validates `seconds` (one finite, non-negative, non-decreasing time per frame, for at
/// least one frame) and returns each pair's time: the mean of its frames' times, an odd last
/// frame paired with itself.
pub fn pair_times(frames: usize, seconds: &[f64]) -> Result<Vec<f64>, Error> {
    if frames == 0 || frames != seconds.len() {
        return Err(Error(format!("a video of {frames} frames and {} times", seconds.len())));
    }
    let mut prev: Option<f64> = None;
    for &t in seconds {
        if !t.is_finite() || t < 0.0 {
            return Err(Error(format!("a video frame at {t} seconds")));
        }
        if let Some(p) = prev
            && t < p
        {
            return Err(Error(format!("a video's frame times go backwards ({p} to {t})")));
        }
        prev = Some(t);
    }
    let mut out = Vec::with_capacity(frames.div_ceil(2));
    let mut at = 0;
    while at < frames {
        let a = seconds[at];
        let b = seconds.get(at + 1).copied().unwrap_or(a);
        // 0 <= a <= b < inf, so b - a cannot overflow and the mean stays in [a, b].
        out.push(a + (b - a) * 0.5);
        at += 2;
    }
    Ok(out)
}

/// `frames`, taken at `seconds`, as the pairs the encoder takes, the video allowed `tokens`
/// tokens in all and a pair at most `most`.
pub fn preprocess(frames: &[Rgb8], seconds: &[f64], tokens: usize, most: usize) -> Result<Vec<Pair>, Error> {
    let pair_seconds = pair_times(frames.len(), seconds)?;
    if tokens == 0 || most == 0 {
        return Err(Error("a video of no tokens".into()));
    }
    let patches = frame_patches(frames.len(), tokens, most);
    let size = size_in_patches(frames[0].height, frames[0].width, patches)?;
    let mut cuts = Vec::with_capacity(frames.len());
    for frame in frames {
        if size_in_patches(frame.height, frame.width, patches)? != size {
            return Err(Error("the frames of a video are not all one size".into()));
        }
        cuts.push(cut(*frame, size.0, size.1)?);
    }
    let mut pairs = Vec::with_capacity(pair_seconds.len());
    let mut cuts = cuts.into_iter();
    for seconds in pair_seconds {
        let first = cuts.next().expect("a pair has a first frame");
        let second = match cuts.next() {
            Some(second) => second.squares,
            None => first.squares.clone(),
        };
        pairs.push(Pair { seconds, first, second });
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_videos_tokens_are_shared_among_its_pairs() {
        // One pair takes what an image may; more share the video's 768 tokens.
        assert_eq!(frame_patches(1, TOKENS, 576), 2304);
        assert_eq!(frame_patches(2, TOKENS, 576), 2304);
        assert_eq!(frame_patches(4, TOKENS, 576), 1536);
        assert_eq!(frame_patches(5, TOKENS, 576), 1024);
        assert_eq!(frame_patches(10, TOKENS, 576), 614);
        // And never less than a token a pair.
        assert_eq!(frame_patches(10_000, TOKENS, 576), 4);
    }

    #[test]
    fn a_pair_is_marked_with_its_time_to_a_tenth() {
        assert_eq!(mark(0.25), "<0.2 seconds>");
        assert_eq!(mark(1.0), "<1.0 seconds>");
        assert_eq!(mark(12.75), "<12.8 seconds>");
    }

    #[test]
    fn frames_pair_in_order_and_an_odd_last_one_with_itself() {
        // Three 64×32 frames: black, white, grey.
        let shades = [0u8, 255, 128].map(|v| vec![v; 64 * 32 * 3]);
        let frames: Vec<Rgb8> = shades
            .iter()
            .map(|pixels| Rgb8 {
                width: 64,
                height: 32,
                pixels,
            })
            .collect();
        let pairs = preprocess(&frames, &times(3, FRAMES_A_SECOND), 4, 576).unwrap();
        assert_eq!(pairs.len(), 2);
        // Two tokens a pair: each frame as it is, two squares.
        assert_eq!((pairs[0].first.height, pairs[0].first.width), (32, 64));
        assert_eq!(pairs[0].first.positions, [0, 0, 1, 0]);
        assert!(pairs[0].first.squares.iter().all(|v| *v == -1.0));
        assert!(pairs[0].second.iter().all(|v| *v == 1.0));
        assert_eq!(pairs[0].seconds, 0.25);
        assert_eq!(pairs[1].second, pairs[1].first.squares);
        assert_eq!(pairs[1].seconds, 1.0);
    }

    #[test]
    fn frames_of_different_sizes_are_refused() {
        let (a, b) = (vec![0u8; 64 * 32 * 3], vec![0u8; 32 * 64 * 3]);
        let frames = [
            Rgb8 {
                width: 64,
                height: 32,
                pixels: &a,
            },
            Rgb8 {
                width: 32,
                height: 64,
                pixels: &b,
            },
        ];
        assert!(preprocess(&frames, &[0.0, 0.5], 4, 576).is_err());
        assert!(preprocess(&frames[..1], &[0.0, 0.5], 4, 576).is_err());
        assert!(preprocess(&[], &[], 4, 576).is_err());
    }

    #[test]
    fn bad_times_are_refused_and_extreme_times_do_not_overflow() {
        for bad in [
            vec![f64::NAN, 1.0],
            vec![0.0, f64::INFINITY],
            vec![f64::NEG_INFINITY, 0.0],
            vec![-0.1, 0.5],
            vec![1.0, 0.5],
        ] {
            assert!(pair_times(2, &bad).is_err(), "{bad:?}");
        }
        // Equal times are allowed, and large finite times do not overflow their mean.
        assert_eq!(pair_times(2, &[0.5, 0.5]).unwrap(), [0.5]);
        assert_eq!(pair_times(2, &[f64::MAX, f64::MAX]).unwrap(), [f64::MAX]);
        let half = pair_times(2, &[0.0, f64::MAX]).unwrap();
        assert!(half[0].is_finite() && half[0] > 0.0);
        // Huge budgets saturate instead of overflowing.
        assert_eq!(frame_patches(4, usize::MAX, 576), 576 * PATCHES_A_SQUARE);
        assert_eq!(frame_patches(4, TOKENS, usize::MAX), TOKENS * PATCHES_A_SQUARE / 2);
    }
}
