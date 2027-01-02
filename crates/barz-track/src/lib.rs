//! Following boxes from one image to another by matched local features.
//!
//! A local feature model (LiftFeat, converted with `models/converters`) gives two dense
//! outputs for an image: a heatmap, the probability that each pixel is a keypoint, and a
//! grid with one descriptor for each 8 x 8 pixels. Everything of varying size comes after
//! the model, and is here:
//!
//! - [`keypoints`]: the heatmap's local maxima, the strongest first;
//! - [`describe`]: the descriptor grid read at each keypoint;
//! - [`matches`]: the keypoints of two images that are each other's nearest neighbour;
//! - [`Tracker`]: a reference image's features, and where a box drawn on it is in another
//!   image, by the similarity (scale, turn and shift) most matches inside the box agree on.
//!
//! No model runs in these and they depend on no runtime: the inputs are the model's two
//! outputs as slices. (With the `litert` feature or `mlx` feature on macOS / `x86_64-linux`,
//! [`liftfeat`] runs the model itself on images.) The arithmetic is double precision and every choice is fixed (ties in
//! a fixed order, a seeded generator for the pairs tried), so the same inputs give the same
//! boxes on every machine; the reference it is checked against is
//! `models/converters/liftfeat/track.py`.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
pub mod da2;
pub mod dense;
pub use dinov3::Rgb8;
pub mod dinov3;
pub mod liftfeat;
pub mod sam3;

/// How many pixels a descriptor's cell is across.
pub const CELL: usize = 8;

/// How the steps are set. The defaults are the ones the reference was run with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// A keypoint is a local maximum over this many pixels each way from it.
    pub nms_radius: usize,
    /// And above this probability.
    pub threshold: f32,
    /// At most this many keypoints an image, the strongest.
    pub top_k: usize,
    /// A match's descriptors are at least this similar (cosine).
    pub min_similarity: f64,
    /// A match agrees with a transform when it lands within this many pixels.
    pub inlier_pixels: f64,
    /// A box is followed by its own matches when at least this many agree.
    pub min_inliers: usize,
    /// How many pairs are tried for a box, and for the whole image.
    pub rounds: usize,
    pub rounds_whole: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            nms_radius: 2,
            threshold: 0.1,
            top_k: 1024,
            min_similarity: 0.8,
            inlier_pixels: 6.0,
            min_inliers: 6,
            rounds: 200,
            rounds_whole: 500,
        }
    }
}

/// A point in pixels: `x` across, `y` down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

/// A box in pixels, its corners inclusive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    fn holds(&self, p: Point) -> bool {
        p.x >= self.x0 && p.x <= self.x1 && p.y >= self.y0 && p.y <= self.y1
    }

    fn corners(&self) -> [Point; 4] {
        [
            Point { x: self.x0, y: self.y0 },
            Point { x: self.x1, y: self.y0 },
            Point { x: self.x1, y: self.y1 },
            Point { x: self.x0, y: self.y1 },
        ]
    }
}

/// The heatmap's local maxima above the threshold, as pixel positions: the strongest
/// `top_k`, equal scores in row order and then column order. `heatmap` is `height * width`
/// values, row by row.
pub fn keypoints(heatmap: &[f32], height: usize, width: usize, settings: &Settings) -> Vec<(usize, usize)> {
    assert_eq!(heatmap.len(), height * width, "the heatmap is height * width values");
    let radius = settings.nms_radius;
    let mut found: Vec<(usize, usize)> = vec![];
    for y in 0..height {
        for x in 0..width {
            let score = heatmap[y * width + x];
            // A NaN is above nothing.
            if score.partial_cmp(&settings.threshold) != Some(std::cmp::Ordering::Greater) {
                continue;
            }
            let rows = y.saturating_sub(radius)..=(y + radius).min(height - 1);
            let peak = rows.into_iter().all(|ny| {
                let columns = x.saturating_sub(radius)..=(x + radius).min(width - 1);
                columns.into_iter().all(|nx| score >= heatmap[ny * width + nx])
            });
            if peak {
                found.push((x, y));
            }
        }
    }
    // Found in row order, and the sort is stable: equal scores stay so.
    found.sort_by(|a, b| {
        let (sa, sb) = (heatmap[a.1 * width + a.0], heatmap[b.1 * width + b.0]);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });
    found.truncate(settings.top_k);
    found
}

/// The descriptor at each keypoint: the grid read between its four nearest cells, each
/// cell's descriptor standing at the centre of its pixels, then made unit length. `grid` is
/// `channels * (height / CELL) * (width / CELL)` values, channel by channel; what comes back
/// is `channels` values a keypoint.
pub fn describe(grid: &[f32], channels: usize, height: usize, width: usize, at: &[(usize, usize)]) -> Vec<f64> {
    let (gh, gw) = (height / CELL, width / CELL);
    assert_eq!(grid.len(), channels * gh * gw, "the grid is channels * cells");
    let mut out = Vec::with_capacity(at.len() * channels);
    for &(x, y) in at {
        let gx = ((x as f64 + 0.5) / CELL as f64 - 0.5).clamp(0.0, (gw - 1) as f64);
        let gy = ((y as f64 + 0.5) / CELL as f64 - 0.5).clamp(0.0, (gh - 1) as f64);
        let (x0, y0) = (gx.floor() as usize, gy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(gw - 1), (y0 + 1).min(gh - 1));
        let (fx, fy) = (gx - x0 as f64, gy - y0 as f64);
        let start = out.len();
        let mut squared = 0.0;
        for c in 0..channels {
            let cell = |cy: usize, cx: usize| f64::from(grid[(c * gh + cy) * gw + cx]);
            let value = cell(y0, x0) * (1.0 - fx) * (1.0 - fy)
                + cell(y0, x1) * fx * (1.0 - fy)
                + cell(y1, x0) * (1.0 - fx) * fy
                + cell(y1, x1) * fx * fy;
            squared += value * value;
            out.push(value);
        }
        let length = squared.sqrt().max(1e-12);
        for value in &mut out[start..] {
            *value /= length;
        }
    }
    out
}

/// Scores `R` rows of `a` (`i0..i0 + R`) against panels `panels` of channel-major
/// `packed_b`, updating `best_of_a` and `best_of_b` in exact increasing `i` and `j` order.
fn score_rows<const R: usize, const PANEL: usize>(
    rows: [&[f64]; R],
    packed_b: &[[f64; PANEL]],
    i0: usize,
    panels: std::ops::Range<usize>,
    best_of_a: &mut [(usize, f64)],
    best_of_b: &mut [(usize, f64)],
) {
    let channels = rows[0].len();
    let nb = best_of_b.len();
    let mut best: [(usize, f64); R] = std::array::from_fn(|r| best_of_a[r]);
    for p in panels {
        let j0 = p * PANEL;
        let len = (nb - j0).min(PANEL);
        let panel = &packed_b[p * channels..(p + 1) * channels];
        let mut acc = [[0.0f64; PANEL]; R];
        for (k, &bk) in panel.iter().enumerate() {
            for r in 0..R {
                let ak = rows[r][k];
                for lane in 0..PANEL {
                    acc[r][lane] += ak * bk[lane];
                }
            }
        }
        for (lane, best_b) in best_of_b[j0..j0 + len].iter_mut().enumerate() {
            let j = j0 + lane;
            let (mut bj_i, mut bj_s) = *best_b;
            for r in 0..R {
                let sim = acc[r][lane];
                if sim > best[r].1 {
                    best[r] = (j, sim);
                }
                if sim > bj_s {
                    bj_s = sim;
                    bj_i = i0 + r;
                }
            }
            *best_b = (bj_i, bj_s);
        }
    }
    best_of_a.copy_from_slice(&best);
}

/// The pairs `(i, j)` of two images' descriptors that are each other's nearest neighbour and
/// above `min_similarity` alike, by `i`. Each of `a` and `b` is `channels` values a
/// keypoint, unit length.
pub fn matches(a: &[f64], b: &[f64], channels: usize, min_similarity: f64) -> Vec<(usize, usize)> {
    let (na, nb) = (a.len() / channels, b.len() / channels);
    if na == 0 || nb == 0 {
        return vec![];
    }
    // Pack `b` channel-major in panels of 8 descriptors so SIMD runs across independent
    // pairs while each dot product still sums `0..channels` in its original scalar order
    // (bit-identical to the scalar loop, full tiles and tails alike).
    const PANEL: usize = 8;
    const PANEL_BLOCK: usize = 16; // 16 * 64 * 8 * 8 B = 64 KiB at 64 channels.
    let panels = nb.div_ceil(PANEL);
    let mut packed = vec![[0.0f64; PANEL]; panels * channels];
    for p in 0..panels {
        let j0 = p * PANEL;
        let len = (nb - j0).min(PANEL);
        let dst = &mut packed[p * channels..(p + 1) * channels];
        for lane in 0..len {
            let src = &b[(j0 + lane) * channels..(j0 + lane + 1) * channels];
            for k in 0..channels {
                dst[k][lane] = src[k];
            }
        }
    }
    // For each of a its best of b, and for each of b its best of a: the first of equals.
    let mut best_of_a = vec![(0usize, f64::NEG_INFINITY); na];
    let mut best_of_b = vec![(0usize, f64::NEG_INFINITY); nb];
    let mut p0 = 0;
    while p0 < panels {
        let p_end = (p0 + PANEL_BLOCK).min(panels);
        let mut i = 0;
        while i + 2 <= na {
            let rows = [
                &a[i * channels..(i + 1) * channels],
                &a[(i + 1) * channels..(i + 2) * channels],
            ];
            score_rows::<2, PANEL>(rows, &packed, i, p0..p_end, &mut best_of_a[i..i + 2], &mut best_of_b);
            i += 2;
        }
        if i < na {
            let rows = [&a[i * channels..(i + 1) * channels]];
            score_rows::<1, PANEL>(rows, &packed, i, p0..p_end, &mut best_of_a[i..i + 1], &mut best_of_b);
        }
        p0 = p_end;
    }
    (0..na)
        .filter_map(|i| {
            let (j, similarity) = best_of_a[i];
            (best_of_b[j].0 == i && similarity > min_similarity).then_some((i, j))
        })
        .collect()
}

/// Scale and turn together, then a shift: `x' = p x - q y + tx`, `y' = q x + p y + ty`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity {
    pub p: f64,
    pub q: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity {
    pub fn apply(&self, point: Point) -> Point {
        Point {
            x: self.p * point.x - self.q * point.y + self.tx,
            y: self.q * point.x + self.p * point.y + self.ty,
        }
    }

    /// How much it enlarges.
    pub fn scale(&self) -> f64 {
        self.p.hypot(self.q)
    }

    /// The similarity that best takes each of `from` to its pair in `to`, least squares;
    /// none when the points are all in one place.
    pub fn fit(from: &[Point], to: &[Point]) -> Option<Similarity> {
        let n = from.len() as f64;
        if from.is_empty() || from.len() != to.len() {
            return None;
        }
        let mean = |points: &[Point]| Point {
            x: points.iter().map(|p| p.x).sum::<f64>() / n,
            y: points.iter().map(|p| p.y).sum::<f64>() / n,
        };
        let (ca, cb) = (mean(from), mean(to));
        let (mut spread, mut dot, mut cross) = (0.0, 0.0, 0.0);
        for (a, b) in from.iter().zip(to) {
            let (ax, ay, bx, by) = (a.x - ca.x, a.y - ca.y, b.x - cb.x, b.y - cb.y);
            spread += ax * ax + ay * ay;
            dot += ax * bx + ay * by;
            cross += ax * by - ay * bx;
        }
        if spread < 1e-9 {
            return None;
        }
        let (p, q) = (dot / spread, cross / spread);
        Some(Similarity {
            p,
            q,
            tx: cb.x - (p * ca.x - q * ca.y),
            ty: cb.y - (q * ca.x + p * ca.y),
        })
    }
}

/// The generator the pairs tried are drawn from: fixed, so that the same matches give the
/// same transform wherever this runs and in the reference.
struct Generator(u64);

impl Generator {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// The similarity most of the pairs agree with: fitted to two pairs at a time, the one the
/// most pairs land within `inlier_pixels` of, refitted to all of those. With it, which pairs
/// agreed.
fn agreed(from: &[Point], to: &[Point], rounds: usize, settings: &Settings) -> (Option<Similarity>, Vec<bool>) {
    let n = from.len();
    let mut best: Option<Similarity> = None;
    let mut best_in = vec![false; n];
    let mut best_count = 0;
    if n < 2 {
        return (None, best_in);
    }
    let mut generator = Generator(1);
    for _ in 0..rounds {
        let (i, j) = (generator.below(n), generator.below(n));
        if i == j {
            continue;
        }
        let Some(tried) = Similarity::fit(&[from[i], from[j]], &[to[i], to[j]]) else {
            continue;
        };
        if !(tried.scale() > 0.25 && tried.scale() < 4.0) {
            continue;
        }
        let inliers: Vec<bool> = from
            .iter()
            .zip(to)
            .map(|(a, b)| {
                let landed = tried.apply(*a);
                (landed.x - b.x).hypot(landed.y - b.y) < settings.inlier_pixels
            })
            .collect();
        let count = inliers.iter().filter(|inlier| **inlier).count();
        if count > best_count {
            (best, best_in, best_count) = (Some(tried), inliers, count);
        }
    }
    if best_count < 2 {
        return (None, best_in);
    }
    let pick = |points: &[Point]| -> Vec<Point> {
        points
            .iter()
            .zip(&best_in)
            .filter_map(|(point, inlier)| inlier.then_some(*point))
            .collect()
    };
    let refined = Similarity::fit(&pick(from), &pick(to));
    (refined.or(best), best_in)
}

/// By what a box was followed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    /// The matches inside the box.
    Own,
    /// Too few inside it agreed: the whole image's matches, which is right for a scene
    /// that moved as one and wrong for a thing that moved in it.
    Whole,
    /// Too few local keypoints inside it agreed: matched directly against the box's frozen
    /// frame-0 dense LiftFeat descriptor template (`barz_track::dense`), drawn as estimated.
    Dense,
}

impl By {
    /// Its name, as an event tells it.
    pub fn name(self) -> &'static str {
        match self {
            By::Own => "own",
            By::Whole => "whole",
            By::Dense => "dense",
        }
    }
}

/// Where a box is in the other image.
#[derive(Debug, Clone, PartialEq)]
pub struct Followed {
    /// The box that holds its four corners there.
    pub rect: Rect,
    /// The corners themselves, from the top left clockwise: the box turned and scaled.
    pub corners: [Point; 4],
    pub by: By,
    /// How many matches agreed with the transform it was placed by.
    pub agreed: usize,
}

/// An image's keypoints and their descriptors.
#[derive(Debug, Clone)]
pub struct Features {
    pub points: Vec<Point>,
    descriptors: Vec<f64>,
    channels: usize,
}

impl Features {
    /// From pre-extracted points and unit-length descriptors (`points.len() * channels` values).
    pub fn from_points(points: Vec<Point>, descriptors: Vec<f64>, channels: usize) -> Features {
        assert_eq!(
            descriptors.len(),
            points.len() * channels,
            "descriptors must hold points.len() * channels values"
        );
        Features {
            points,
            descriptors,
            channels,
        }
    }

    pub fn descriptors(&self) -> &[f64] {
        &self.descriptors
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// A copy holding only the keypoints for which `keep` returns `true`.
    pub fn retain(&self, mut keep: impl FnMut(Point) -> bool) -> Features {
        let mut points = Vec::with_capacity(self.points.len());
        let mut descriptors = Vec::with_capacity(self.descriptors.len());
        for (i, &p) in self.points.iter().enumerate() {
            if keep(p) {
                points.push(p);
                let start = i * self.channels;
                descriptors.extend_from_slice(&self.descriptors[start..start + self.channels]);
            }
        }
        Features {
            points,
            descriptors,
            channels: self.channels,
        }
    }

    /// From the model's two outputs for an image of `height` by `width` pixels.
    pub fn of(
        heatmap: &[f32],
        grid: &[f32],
        channels: usize,
        height: usize,
        width: usize,
        settings: &Settings,
    ) -> Features {
        let at = keypoints(heatmap, height, width, settings);
        let descriptors = describe(grid, channels, height, width, &at);
        Features {
            points: at
                .iter()
                .map(|&(x, y)| Point {
                    x: x as f64,
                    y: y as f64,
                })
                .collect(),
            descriptors,
            channels,
        }
    }
}

/// A reference image's features, by which boxes drawn on it are found in other images of
/// the same scene. Each image is matched against the reference itself, not the one before
/// it, so what is lost in one frame is found again in the next and nothing drifts.
#[derive(Debug, Clone)]
pub struct Tracker {
    reference: Features,
    settings: Settings,
}

impl Tracker {
    pub fn new(reference: Features, settings: Settings) -> Tracker {
        Tracker { reference, settings }
    }

    /// The reference's keypoints and the other image's that match them, pair by pair.
    pub fn matched(&self, other: &Features) -> (Vec<Point>, Vec<Point>) {
        let pairs = matches(
            &self.reference.descriptors,
            &other.descriptors,
            self.reference.channels,
            self.settings.min_similarity,
        );
        pairs
            .iter()
            .map(|&(i, j)| (self.reference.points[i], other.points[j]))
            .unzip()
    }

    /// Follows each of `boxes` using only its own in-box keypoint matches (`By::Own`),
    /// returning `(own_boxes, whole_transform)` from a single matching and whole-image RANSAC
    /// pass. `own_boxes` are bit-identical to the `By::Own` results of [`Self::follow`];
    /// `whole_transform` is the refined whole-image similarity (when at least 2 matches
    /// agreed), used by [`crate::dense::DenseTemplate::search`] to warp template offsets.
    pub fn follow_own_and_whole(
        &self,
        other: &Features,
        boxes: &[Rect],
    ) -> (Vec<Option<Followed>>, Option<Similarity>) {
        let (from, to) = self.matched(other);
        let (whole, _) = agreed(&from, &to, self.settings.rounds_whole, &self.settings);
        let own_boxes = boxes
            .iter()
            .map(|rect| {
                let (inside_from, inside_to): (Vec<Point>, Vec<Point>) = from
                    .iter()
                    .zip(&to)
                    .filter(|(a, _)| rect.holds(**a))
                    .map(|(a, b)| (*a, *b))
                    .unzip();
                let (own, own_in) = agreed(&inside_from, &inside_to, self.settings.rounds, &self.settings);
                let own_agreed = own_in.iter().filter(|inlier| **inlier).count();
                let transform = match own {
                    Some(own) if own_agreed >= self.settings.min_inliers => own,
                    _ => return None,
                };
                let corners = rect.corners().map(|corner| transform.apply(corner));
                let over = |pick: fn(&Point) -> f64, least: bool| {
                    corners
                        .iter()
                        .map(pick)
                        .fold(if least { f64::INFINITY } else { f64::NEG_INFINITY }, |a, b| {
                            if least { a.min(b) } else { a.max(b) }
                        })
                };
                Some(Followed {
                    rect: Rect {
                        x0: over(|p| p.x, true),
                        y0: over(|p| p.y, true),
                        x1: over(|p| p.x, false),
                        y1: over(|p| p.y, false),
                    },
                    corners,
                    by: By::Own,
                    agreed: own_agreed,
                })
            })
            .collect();
        (own_boxes, whole)
    }

    /// Where each of `boxes`, drawn on the reference, is in the other image: none for one
    /// that neither its own matches nor the whole image's place.
    pub fn follow(&self, other: &Features, boxes: &[Rect]) -> Vec<Option<Followed>> {
        let (from, to) = self.matched(other);
        let (whole, whole_in) = agreed(&from, &to, self.settings.rounds_whole, &self.settings);
        let whole_agreed = whole_in.iter().filter(|inlier| **inlier).count();
        boxes
            .iter()
            .map(|rect| {
                let (inside_from, inside_to): (Vec<Point>, Vec<Point>) = from
                    .iter()
                    .zip(&to)
                    .filter(|(a, _)| rect.holds(**a))
                    .map(|(a, b)| (*a, *b))
                    .unzip();
                let (own, own_in) = agreed(&inside_from, &inside_to, self.settings.rounds, &self.settings);
                let own_agreed = own_in.iter().filter(|inlier| **inlier).count();
                let (transform, by, agreed) = match own {
                    Some(own) if own_agreed >= self.settings.min_inliers => (own, By::Own, own_agreed),
                    _ => match whole {
                        Some(whole) if whole_agreed >= self.settings.min_inliers => (whole, By::Whole, whole_agreed),
                        _ => return None,
                    },
                };
                let corners = rect.corners().map(|corner| transform.apply(corner));
                let over = |pick: fn(&Point) -> f64, least: bool| {
                    corners
                        .iter()
                        .map(pick)
                        .fold(if least { f64::INFINITY } else { f64::NEG_INFINITY }, |a, b| {
                            if least { a.min(b) } else { a.max(b) }
                        })
                };
                Some(Followed {
                    rect: Rect {
                        x0: over(|p| p.x, true),
                        y0: over(|p| p.y, true),
                        x1: over(|p| p.x, false),
                        y1: over(|p| p.y, false),
                    },
                    corners,
                    by,
                    agreed,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
