//! Evaluation benchmark for looser LiftFeat `By::Own` matching on `barz-camera` (`ImageTracker`).
//!
//! Compares production strict matching (`barz_track::Tracker` with `Settings::default()`,
//! `0.80 / 6 px / 6`) against a private Stage-2 guarded loose `By::Own` candidate (keeping
//! `By::Whole` strictly at `0.80 / 6 px / 6`) on DAVIS 2017 `train` (8 tuning clips + 52
//! held-out clips) and `val` (30 clips), plus `BARZ_LIFTFEAT_TESTDATA` drift and CPU timing.
//! The frozen candidate missed the pre-registered held-out cross-scene ship bar, so strict
//! matching stays in `barz-track` and `barz-camera` (`docs/decisions.md`).
//!
//! No DAVIS data or weights enter Git, Nix checks, or the binary cache. Prepare splits with
//! `scripts/track/prepare_camera_eval.py`.
//!
//! Usage:
//!   cargo run --release -p barz-track --features litert --example camera_track_eval -- \
//!     --extract LIFTFEAT_TFLITE PREPARED_SPLIT_DIR OUT_CACHE_BIN
//!   cargo run --release -p barz-track --features litert --example camera_track_eval -- \
//!     --tune TUNE_CACHE_BIN
//!   cargo run --release -p barz-track --features litert --example camera_track_eval -- \
//!     --eval HELDOUT_CACHE_BIN [--val-cache VAL_CACHE_BIN] [--testdata LIFTFEAT_TESTDATA_DIR]

#[cfg(not(feature = "litert"))]
fn main() {
    eprintln!("camera_track_eval requires --features litert");
    std::process::exit(1);
}

#[cfg(feature = "litert")]
fn main() -> Result<(), String> {
    eval::run()
}

#[cfg(feature = "litert")]
mod eval {
    use barz_track::liftfeat::{Lie, LiftFeat, NET_CHANNELS, NET_HEIGHT, NET_WIDTH};
    use barz_track::{By, Features, Followed, Point, Rect, Settings, Similarity, Tracker, matches};
    use serde_json::Value;
    use std::fs::File;
    use std::io::{BufReader, BufWriter, Read, Write};
    use std::path::Path;
    use std::time::Instant;

    /// Frozen 8-clip DAVIS 2017 *train* tuning set.
    const TUNE_CLIPS: &[&str] = &[
        "bear",
        "bmx-bumps",
        "car-turn",
        "classic-car",
        "dog-agility",
        "longboard",
        "mallard-water",
        "scooter-board",
    ];

    /// Frozen 52-clip DAVIS 2017 *train* held-out set (all remaining clips in `train.txt`).
    const HELDOUT_CLIPS: &[&str] = &[
        "boat",
        "boxing-fisheye",
        "breakdance-flare",
        "bus",
        "cat-girl",
        "color-run",
        "crossing",
        "dance-jump",
        "dancing",
        "disc-jockey",
        "dog-gooses",
        "dogs-scale",
        "drift-turn",
        "drone",
        "elephant",
        "flamingo",
        "hike",
        "hockey",
        "horsejump-low",
        "kid-football",
        "kite-walk",
        "koala",
        "lady-running",
        "lindy-hop",
        "lucia",
        "mallard-fly",
        "miami-surf",
        "motocross-bumps",
        "motorbike",
        "night-race",
        "paragliding",
        "planes-water",
        "rallye",
        "rhino",
        "rollerblade",
        "schoolgirls",
        "scooter-gray",
        "sheep",
        "skate-park",
        "snowboard",
        "soccerball",
        "stroller",
        "stunt",
        "surf",
        "swing",
        "tennis",
        "tractor-sand",
        "train",
        "tuk-tuk",
        "upside-down",
        "varanus-cage",
        "walking",
    ];

    /// Pre-registered rigid clips inside `HELDOUT_CLIPS` checked for non-regression (`<= 0.005` IoU).
    const HELDOUT_RIGID_CLIPS: &[&str] = &["boat", "bus", "tractor-sand", "train", "tuk-tuk"];

    /// Pre-registered ship bar thresholds (evaluated once on `HELDOUT_CLIPS`).
    const SHIP_MAX_ABSENT_INCREASE_PP: f64 = 2.0;
    const SHIP_MAX_CROSS_SCENE_OWN_RATE: f64 = 0.01;
    const SHIP_MAX_CROSS_SCENE_COMB_INCREASE_PP: f64 = 1.0;
    const SHIP_MAX_RIGID_DROP: f64 = 0.005;
    const SHIP_MAX_ADDED_MATCH_MS: f64 = 1.0;

    /// Stage-2 loose `By::Own` minimum agreeing inliers across all evaluated variants.
    const LOOSE_MIN_INLIERS: usize = 4;

    /// Private Stage-2 guarded loose `By::Own` parameters (only fields exercised by the
    /// ablation table and frozen candidate in `docs/decisions.md`).
    #[derive(Debug, Clone, Copy)]
    struct LooseOwn {
        min_similarity: f64,
        min_margin: f64,
        /// `true`: `clamp(0.10 * box_diag, 10, 24)` px; `false`: fixed `24.0` px.
        box_relative_tol: bool,
        /// Core guard 1: 2-point RANSAC baseline `>= max(8, 0.12 * min(w, h))`.
        baseline_guard: bool,
        /// Core guard 2: final inlier spatial spread `>= max(8, 0.12 * box_diag)`.
        spread_guard: bool,
        /// Core guard 3: final inlier median residual `<= 0.50 * tol`.
        residual_guard: bool,
        /// Optional guard: final inlier mean cosine similarity (`0.0` disables).
        min_mean_similarity: f64,
        /// Optional guard: `final_agreed / inside_before_margin` when `>= 20` (`0.0` disables).
        min_inlier_fraction: f64,
        /// Optional guard: tighten scale `[0.45, 2.25]` and rotation `<= 75 deg`.
        tighter_scale_rot: bool,
        /// Optional check: demote loose `By::Own` to `By::Whole` if corners agree within px (`0.0` disables).
        demote_to_whole_px: f64,
    }

    impl LooseOwn {
        /// Tuning ablation anchor (`sim=0.60`, box-relative `0.10 * diag` in `[10, 24]` px, core-3).
        fn anchor() -> LooseOwn {
            LooseOwn {
                min_similarity: 0.60,
                min_margin: 0.0,
                box_relative_tol: true,
                baseline_guard: true,
                spread_guard: true,
                residual_guard: true,
                min_mean_similarity: 0.0,
                min_inlier_fraction: 0.0,
                tighter_scale_rot: false,
                demote_to_whole_px: 0.0,
            }
        }

        /// Frozen candidate evaluated once on the 52 held-out clips.
        fn frozen_candidate() -> LooseOwn {
            LooseOwn {
                min_similarity: 0.80,
                min_margin: 0.03,
                box_relative_tol: false,
                ..LooseOwn::anchor()
            }
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct ScoredMatch {
        i: usize,
        j: usize,
        similarity: f64,
        margin: f64,
    }

    fn score_rows_scored<const R: usize, const PANEL: usize>(
        rows: [&[f64]; R],
        packed_b: &[[f64; PANEL]],
        i0: usize,
        panels: std::ops::Range<usize>,
        best_of_a: &mut [(usize, f64, f64)],
        best_of_b: &mut [(usize, f64)],
    ) {
        let channels = rows[0].len();
        let nb = best_of_b.len();
        let mut best: [(usize, f64, f64); R] = std::array::from_fn(|r| best_of_a[r]);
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
                        best[r] = (j, sim, best[r].1);
                    } else if sim > best[r].2 {
                        best[r].2 = sim;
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

    /// Single-pass mutual NN scoring with cosine similarity and best-vs-second-best margin.
    fn matches_scored(a: &[f64], b: &[f64], channels: usize, min_similarity: f64) -> Vec<ScoredMatch> {
        let (na, nb) = (a.len() / channels, b.len() / channels);
        if na == 0 || nb == 0 {
            return vec![];
        }
        const PANEL: usize = 8;
        const PANEL_BLOCK: usize = 16;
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
        let mut best_of_a = vec![(0usize, f64::NEG_INFINITY, f64::NEG_INFINITY); na];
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
                score_rows_scored::<2, PANEL>(rows, &packed, i, p0..p_end, &mut best_of_a[i..i + 2], &mut best_of_b);
                i += 2;
            }
            if i < na {
                let rows = [&a[i * channels..(i + 1) * channels]];
                score_rows_scored::<1, PANEL>(rows, &packed, i, p0..p_end, &mut best_of_a[i..i + 1], &mut best_of_b);
            }
            p0 = p_end;
        }
        (0..na)
            .filter_map(|i| {
                let (j, similarity, second) = best_of_a[i];
                if best_of_b[j].0 == i && similarity > min_similarity {
                    let margin = if second.is_finite() {
                        similarity - second
                    } else {
                        f64::INFINITY
                    };
                    Some(ScoredMatch {
                        i,
                        j,
                        similarity,
                        margin,
                    })
                } else {
                    None
                }
            })
            .collect()
    }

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

    fn rect_holds(rect: Rect, p: Point) -> bool {
        p.x >= rect.x0 && p.x <= rect.x1 && p.y >= rect.y0 && p.y <= rect.y1
    }

    fn rect_corners(rect: Rect) -> [Point; 4] {
        [
            Point { x: rect.x0, y: rect.y0 },
            Point { x: rect.x1, y: rect.y0 },
            Point { x: rect.x1, y: rect.y1 },
            Point { x: rect.x0, y: rect.y1 },
        ]
    }

    fn place_box(rect: &Rect, transform: Similarity, by: By, agreed: usize) -> Followed {
        let corners = rect_corners(*rect).map(|corner| transform.apply(corner));
        let over = |pick: fn(&Point) -> f64, least: bool| {
            corners
                .iter()
                .map(pick)
                .fold(if least { f64::INFINITY } else { f64::NEG_INFINITY }, |a, b| {
                    if least { a.min(b) } else { a.max(b) }
                })
        };
        Followed {
            rect: Rect {
                x0: over(|p| p.x, true),
                y0: over(|p| p.y, true),
                x1: over(|p| p.x, false),
                y1: over(|p| p.y, false),
            },
            corners,
            by,
            agreed,
        }
    }

    /// Strict RANSAC helper identical to `barz_track::Tracker`'s internal `agreed()`.
    fn agreed_strict(
        from: &[Point],
        to: &[Point],
        rounds: usize,
        settings: &Settings,
    ) -> (Option<Similarity>, Vec<bool>) {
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

    /// Guarded Stage-2 loose `By::Own` similarity fit: enforces optional 2-point baseline,
    /// refits on RANSAC inliers, then recomputes inliers, spread, residual, mean similarity,
    /// and inlier fraction (against `inside_before_margin`) on the final refined transform.
    fn agreed_loose(
        from: &[Point],
        to: &[Point],
        sims: &[f64],
        inside_before_margin: usize,
        rect: Rect,
        rounds: usize,
        loose: &LooseOwn,
    ) -> Option<(Similarity, usize)> {
        let n = from.len();
        if n < LOOSE_MIN_INLIERS {
            return None;
        }
        let box_w = (rect.x1 - rect.x0).abs();
        let box_h = (rect.y1 - rect.y0).abs();
        let diag = box_w.hypot(box_h);
        let tol = if loose.box_relative_tol {
            (0.10 * diag).clamp(10.0, 24.0)
        } else {
            24.0
        };
        let min_base = if loose.baseline_guard {
            8.0_f64.max(0.12 * box_w.min(box_h))
        } else {
            0.0
        };
        let min_spread = if loose.spread_guard {
            8.0_f64.max(0.12 * diag)
        } else {
            0.0
        };
        let (min_scale, max_scale, max_rot) = if loose.tighter_scale_rot {
            (0.45, 2.25, 75.0_f64.to_radians())
        } else {
            (0.25, 4.0, std::f64::consts::PI)
        };

        let mut best: Option<Similarity> = None;
        let mut best_in = vec![false; n];
        let mut best_count = 0;
        let mut generator = Generator(1);
        for _ in 0..rounds {
            let (i, j) = (generator.below(n), generator.below(n));
            if i == j {
                continue;
            }
            if (from[i].x - from[j].x).hypot(from[i].y - from[j].y) < min_base {
                continue;
            }
            let Some(tried) = Similarity::fit(&[from[i], from[j]], &[to[i], to[j]]) else {
                continue;
            };
            let s = tried.scale();
            if !(s > min_scale && s < max_scale) {
                continue;
            }
            if tried.q.atan2(tried.p).abs() > max_rot {
                continue;
            }
            let inliers: Vec<bool> = from
                .iter()
                .zip(to)
                .map(|(a, b)| {
                    let landed = tried.apply(*a);
                    (landed.x - b.x).hypot(landed.y - b.y) < tol
                })
                .collect();
            let count = inliers.iter().filter(|inlier| **inlier).count();
            if count > best_count {
                (best, best_in, best_count) = (Some(tried), inliers, count);
            }
        }
        if best_count < 2 {
            return None;
        }
        let pick = |points: &[Point]| -> Vec<Point> {
            points
                .iter()
                .zip(&best_in)
                .filter_map(|(point, inlier)| inlier.then_some(*point))
                .collect()
        };
        let final_sim = Similarity::fit(&pick(from), &pick(to)).or(best)?;
        let final_scale = final_sim.scale();
        if !(final_scale > min_scale && final_scale < max_scale) {
            return None;
        }
        if final_sim.q.atan2(final_sim.p).abs() > max_rot {
            return None;
        }

        let mut final_indices = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut sim_sum = 0.0;
        for k in 0..n {
            let landed = final_sim.apply(from[k]);
            let err = (landed.x - to[k].x).hypot(landed.y - to[k].y);
            if err < tol {
                final_indices.push(k);
                residuals.push(err);
                sim_sum += sims[k];
            }
        }
        let final_agreed = final_indices.len();
        if final_agreed < LOOSE_MIN_INLIERS {
            return None;
        }
        if loose.min_inlier_fraction > 0.0
            && inside_before_margin >= 20
            && (final_agreed as f64) / (inside_before_margin as f64) < loose.min_inlier_fraction
        {
            return None;
        }
        if loose.min_mean_similarity > 0.0 && (sim_sum / final_agreed as f64) < loose.min_mean_similarity {
            return None;
        }
        if min_spread > 0.0 {
            let mut max_dist = 0.0f64;
            for a in 0..final_indices.len() {
                let pa = from[final_indices[a]];
                for &kb in &final_indices[(a + 1)..] {
                    let pb = from[kb];
                    let d = (pa.x - pb.x).hypot(pa.y - pb.y);
                    if d > max_dist {
                        max_dist = d;
                    }
                }
            }
            if max_dist < min_spread {
                return None;
            }
        }
        if loose.residual_guard {
            residuals.sort_by(|a, b| a.total_cmp(b));
            let mid = residuals.len() / 2;
            let median = if residuals.len().is_multiple_of(2) {
                0.5 * (residuals[mid - 1] + residuals[mid])
            } else {
                residuals[mid]
            };
            if median > 0.50 * tol {
                return None;
            }
        }
        Some((final_sim, final_agreed))
    }

    /// Stage-1 strict `By::Own` -> Stage-2 guarded loose `By::Own` -> Stage-3 strict `By::Whole`.
    fn follow_loose(
        reference: &Features,
        other: &Features,
        boxes: &[Rect],
        strict: &Settings,
        loose: &LooseOwn,
        skip_stage1: bool,
    ) -> Vec<Option<Followed>> {
        let floor_sim = strict.min_similarity.min(loose.min_similarity);
        let scored = matches_scored(
            reference.descriptors(),
            other.descriptors(),
            reference.channels(),
            floor_sim,
        );
        let mut strict_from = Vec::with_capacity(scored.len());
        let mut strict_to = Vec::with_capacity(scored.len());
        for m in &scored {
            if m.similarity > strict.min_similarity {
                strict_from.push(reference.points[m.i]);
                strict_to.push(other.points[m.j]);
            }
        }
        let (whole, whole_in) = agreed_strict(&strict_from, &strict_to, strict.rounds_whole, strict);
        let whole_agreed = whole_in.iter().filter(|inlier| **inlier).count();
        let valid_whole = whole.filter(|_| whole_agreed >= strict.min_inliers);

        boxes
            .iter()
            .map(|rect| {
                if !skip_stage1 {
                    let (strict_in_from, strict_in_to): (Vec<Point>, Vec<Point>) = strict_from
                        .iter()
                        .zip(&strict_to)
                        .filter(|(a, _)| rect_holds(*rect, **a))
                        .map(|(a, b)| (*a, *b))
                        .unzip();
                    let (strict_own, strict_own_in) =
                        agreed_strict(&strict_in_from, &strict_in_to, strict.rounds, strict);
                    let strict_own_agreed = strict_own_in.iter().filter(|inlier| **inlier).count();
                    if let Some(own) = strict_own
                        && strict_own_agreed >= strict.min_inliers
                    {
                        return Some(place_box(rect, own, By::Own, strict_own_agreed));
                    }
                }

                let mut inside_before_margin = 0usize;
                let mut loose_from = Vec::new();
                let mut loose_to = Vec::new();
                let mut loose_sims = Vec::new();
                for m in &scored {
                    if m.similarity <= loose.min_similarity {
                        continue;
                    }
                    let pa = reference.points[m.i];
                    if !rect_holds(*rect, pa) {
                        continue;
                    }
                    inside_before_margin += 1;
                    if loose.min_margin > 0.0 && m.margin < loose.min_margin {
                        continue;
                    }
                    loose_from.push(pa);
                    loose_to.push(other.points[m.j]);
                    loose_sims.push(m.similarity);
                }
                if let Some((loose_own, loose_agreed)) = agreed_loose(
                    &loose_from,
                    &loose_to,
                    &loose_sims,
                    inside_before_margin,
                    *rect,
                    strict.rounds,
                    loose,
                ) {
                    if loose.demote_to_whole_px > 0.0
                        && let Some(w) = valid_whole
                    {
                        let max_corner_diff = rect_corners(*rect)
                            .iter()
                            .map(|&c| {
                                let a = loose_own.apply(c);
                                let b = w.apply(c);
                                (a.x - b.x).hypot(a.y - b.y)
                            })
                            .fold(0.0f64, f64::max);
                        if max_corner_diff <= loose.demote_to_whole_px {
                            return Some(place_box(rect, w, By::Whole, whole_agreed));
                        }
                    }
                    return Some(place_box(rect, loose_own, By::Own, loose_agreed));
                }

                valid_whole.map(|w| place_box(rect, w, By::Whole, whole_agreed))
            })
            .collect()
    }

    #[derive(Clone)]
    struct CachedClip {
        name: String,
        lie: Lie,
        gt_boxes: Vec<Vec<Option<Rect>>>,
        frames: Vec<Features>,
    }

    fn decode_rgb_png(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut decoder = png::Decoder::new(BufReader::new(file));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
        let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png buffer size overflow")?];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let bytes = &buf[..info.buffer_size()];
        let (w, h) = (info.width as usize, info.height as usize);
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| [c[0], c[1], c[2]])
                .collect(),
            png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
            other => return Err(format!("{}: unsupported png color type {other:?}", path.display())),
        };
        Ok((rgb, w, h))
    }

    fn write_cache(path: &Path, split: &str, clips: &[CachedClip]) -> Result<(), String> {
        let mut w = BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
        w.write_all(b"BLFC0001").map_err(|e| e.to_string())?;
        let sb = split.as_bytes();
        w.write_all(&(sb.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(sb).map_err(|e| e.to_string())?;
        w.write_all(&(clips.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for c in clips {
            let nb = c.name.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(nb).map_err(|e| e.to_string())?;
            w.write_all(&[u8::from(c.lie.transposed)]).map_err(|e| e.to_string())?;
            w.write_all(&(c.gt_boxes.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            w.write_all(&(c.frames.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            for obj in &c.gt_boxes {
                for b in obj {
                    match b {
                        None => w.write_all(&[0u8]).map_err(|e| e.to_string())?,
                        Some(r) => {
                            w.write_all(&[1u8]).map_err(|e| e.to_string())?;
                            for v in [r.x0, r.y0, r.x1, r.y1] {
                                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                            }
                        }
                    }
                }
            }
            for f in &c.frames {
                w.write_all(&(f.points.len() as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                w.write_all(&(f.channels() as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                for p in &f.points {
                    w.write_all(&(p.x as f32).to_le_bytes()).map_err(|e| e.to_string())?;
                    w.write_all(&(p.y as f32).to_le_bytes()).map_err(|e| e.to_string())?;
                }
                for &d in f.descriptors() {
                    w.write_all(&(d as f32).to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
        }
        w.flush().map_err(|e| e.to_string())
    }

    fn read_cache(path: &Path) -> Result<(String, Vec<CachedClip>), String> {
        let mut r = BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"BLFC0001" {
            return Err("invalid cache magic".into());
        }
        let read_u32 = |r: &mut BufReader<File>| -> Result<u32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(b))
        };
        let read_f64 = |r: &mut BufReader<File>| -> Result<f64, String> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(f64::from_le_bytes(b))
        };
        let read_f32 = |r: &mut BufReader<File>| -> Result<f32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(f32::from_le_bytes(b))
        };
        let slen = read_u32(&mut r)? as usize;
        let mut sb = vec![0u8; slen];
        r.read_exact(&mut sb).map_err(|e| e.to_string())?;
        let split = String::from_utf8(sb).map_err(|e| e.to_string())?;
        let n_clips = read_u32(&mut r)? as usize;
        let mut clips = Vec::with_capacity(n_clips);
        for _ in 0..n_clips {
            let nlen = read_u32(&mut r)? as usize;
            let mut nb = vec![0u8; nlen];
            r.read_exact(&mut nb).map_err(|e| e.to_string())?;
            let name = String::from_utf8(nb).map_err(|e| e.to_string())?;
            let mut tb = [0u8; 1];
            r.read_exact(&mut tb).map_err(|e| e.to_string())?;
            let lie = Lie { transposed: tb[0] != 0 };
            let n_objs = read_u32(&mut r)? as usize;
            let n_frames = read_u32(&mut r)? as usize;
            let mut gt_boxes = Vec::with_capacity(n_objs);
            for _ in 0..n_objs {
                let mut obj = Vec::with_capacity(n_frames);
                for _ in 0..n_frames {
                    let mut present = [0u8; 1];
                    r.read_exact(&mut present).map_err(|e| e.to_string())?;
                    if present[0] == 0 {
                        obj.push(None);
                    } else {
                        obj.push(Some(Rect {
                            x0: read_f64(&mut r)?,
                            y0: read_f64(&mut r)?,
                            x1: read_f64(&mut r)?,
                            y1: read_f64(&mut r)?,
                        }));
                    }
                }
                gt_boxes.push(obj);
            }
            let mut frames = Vec::with_capacity(n_frames);
            for _ in 0..n_frames {
                let n_pts = read_u32(&mut r)? as usize;
                let ch = read_u32(&mut r)? as usize;
                let mut points = Vec::with_capacity(n_pts);
                for _ in 0..n_pts {
                    let x = f64::from(read_f32(&mut r)?);
                    let y = f64::from(read_f32(&mut r)?);
                    points.push(Point { x, y });
                }
                let mut raw = vec![0u8; n_pts * ch * 4];
                r.read_exact(&mut raw).map_err(|e| e.to_string())?;
                let mut descriptors = Vec::with_capacity(n_pts * ch);
                for w in raw.as_chunks::<4>().0 {
                    descriptors.push(f64::from(f32::from_le_bytes(*w)));
                }
                for k in 0..n_pts {
                    let slice = &mut descriptors[k * ch..(k + 1) * ch];
                    let norm = slice.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                    for v in slice {
                        *v /= norm;
                    }
                }
                frames.push(Features::from_points(points, descriptors, ch));
            }
            clips.push(CachedClip {
                name,
                lie,
                gt_boxes,
                frames,
            });
        }
        Ok((split, clips))
    }

    fn rect_to_net(b: Rect, lie: Lie) -> Rect {
        let ((xa, ya), (xb, yb)) = (lie.to_net(b.x0, b.y0), lie.to_net(b.x1, b.y1));
        Rect {
            x0: xa.min(xb),
            y0: ya.min(yb),
            x1: xa.max(xb),
            y1: ya.max(yb),
        }
    }

    fn followed_to_norm(f: &Followed, lie: Lie) -> Rect {
        let (ax, ay) = lie.out_of_net(f.rect.x0, f.rect.y0);
        let (bx, by) = lie.out_of_net(f.rect.x1, f.rect.y1);
        Rect {
            x0: ax.min(bx),
            y0: ay.min(by),
            x1: ax.max(bx),
            y1: ay.max(by),
        }
    }

    fn iou(a: Option<Rect>, b: Rect) -> f64 {
        let Some(a) = a else { return 0.0 };
        let ix0 = a.x0.max(b.x0);
        let iy0 = a.y0.max(b.y0);
        let ix1 = a.x1.min(b.x1);
        let iy1 = a.y1.min(b.y1);
        let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
        let ua =
            (a.x1 - a.x0).max(0.0) * (a.y1 - a.y0).max(0.0) + (b.x1 - b.x0).max(0.0) * (b.y1 - b.y0).max(0.0) - inter;
        if ua > 0.0 { inter / ua } else { 0.0 }
    }

    struct ClipMetrics {
        name: String,
        mean_iou: f64,
        succ_05: f64,
        vis_frames: usize,
        own_vis: usize,
        whole_vis: usize,
        absent_frames: usize,
        absent_lock_comb: usize,
        absent_lock_own: usize,
        absent_lock_whole: usize,
        absent_max_streak_comb: usize,
        absent_max_streak_own: usize,
        absent_max_streak_whole: usize,
    }

    struct SplitEval {
        per_clip: Vec<ClipMetrics>,
        mean_iou: f64,
        succ_05: f64,
        own_pct: f64,
        whole_pct: f64,
        absent_total: usize,
        absent_comb: usize,
        absent_own: usize,
        absent_whole: usize,
        absent_max_streak_comb: usize,
        absent_max_streak_own: usize,
        absent_max_streak_whole: usize,
        cross_pairs_total: usize,
        cross_comb: Vec<bool>,
        cross_own: Vec<bool>,
        cross_whole: Vec<bool>,
        replaced_whole_count: usize,
        replaced_whole_good_count: usize,
        replaced_whole_delta_iou_sum: f64,
        weak_strict_own_count: usize,
        weak_strict_loose_better_count: usize,
    }

    fn eval_variant(
        clips: &[CachedClip],
        loose: Option<LooseOwn>,
        cross_pairs: &[(usize, usize)],
        compare_against_strict: bool,
    ) -> SplitEval {
        let strict = Settings::default();
        let mut per_clip = Vec::with_capacity(clips.len());
        let mut replaced_whole_count = 0usize;
        let mut replaced_whole_good_count = 0usize;
        let mut replaced_whole_delta_iou_sum = 0.0f64;
        let mut weak_strict_own_count = 0usize;
        let mut weak_strict_loose_better_count = 0usize;

        for clip in clips {
            let f0_boxes: Vec<Rect> = clip
                .gt_boxes
                .iter()
                .map(|o| rect_to_net(o[0].expect("frame-0 box present"), clip.lie))
                .collect();
            let strict_tracker = Tracker::new(clip.frames[0].clone(), strict);

            let mut iou_sum = 0.0;
            let mut succ_cnt = 0usize;
            let mut vis_frames = 0usize;
            let mut own_vis = 0usize;
            let mut whole_vis = 0usize;
            let mut absent_frames = 0usize;
            let mut absent_lock_comb = 0usize;
            let mut absent_lock_own = 0usize;
            let mut absent_lock_whole = 0usize;
            let n_objs = f0_boxes.len();
            let mut streak_comb = vec![0usize; n_objs];
            let mut streak_own = vec![0usize; n_objs];
            let mut streak_whole = vec![0usize; n_objs];
            let mut max_streak_comb = 0usize;
            let mut max_streak_own = 0usize;
            let mut max_streak_whole = 0usize;

            for fi in 1..clip.frames.len() {
                let preds = match loose {
                    None => strict_tracker.follow(&clip.frames[fi], &f0_boxes),
                    Some(l) => follow_loose(&clip.frames[0], &clip.frames[fi], &f0_boxes, &strict, &l, false),
                };
                let strict_preds = compare_against_strict.then(|| strict_tracker.follow(&clip.frames[fi], &f0_boxes));
                let loose_only_preds = if compare_against_strict {
                    loose.map(|l| follow_loose(&clip.frames[0], &clip.frames[fi], &f0_boxes, &strict, &l, true))
                } else {
                    None
                };

                for oi in 0..n_objs {
                    let pred = &preds[oi];
                    match clip.gt_boxes[oi][fi] {
                        Some(gt) => {
                            streak_comb[oi] = 0;
                            streak_own[oi] = 0;
                            streak_whole[oi] = 0;
                            vis_frames += 1;
                            let pred_rect = pred.as_ref().map(|f| followed_to_norm(f, clip.lie));
                            let v = iou(pred_rect, gt);
                            iou_sum += v;
                            if v >= 0.5 {
                                succ_cnt += 1;
                            }
                            if let Some(f) = pred {
                                match f.by {
                                    By::Own => own_vis += 1,
                                    By::Whole => whole_vis += 1,
                                    By::Dense => {}
                                }
                            }
                            if let Some(sp) = &strict_preds {
                                let s_pred = &sp[oi];
                                if let (Some(sf), Some(lf)) = (s_pred, pred) {
                                    if sf.by == By::Whole && lf.by == By::Own {
                                        let s_iou = iou(Some(followed_to_norm(sf, clip.lie)), gt);
                                        replaced_whole_count += 1;
                                        if s_iou >= 0.5 {
                                            replaced_whole_good_count += 1;
                                        }
                                        replaced_whole_delta_iou_sum += v - s_iou;
                                    }
                                    if sf.by == By::Own && sf.agreed <= 11 {
                                        weak_strict_own_count += 1;
                                        if let Some(lop) = &loose_only_preds
                                            && let Some(lof) = &lop[oi]
                                            && lof.by == By::Own
                                        {
                                            let lo_iou = iou(Some(followed_to_norm(lof, clip.lie)), gt);
                                            if lo_iou > v + 0.05 {
                                                weak_strict_loose_better_count += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        None => {
                            absent_frames += 1;
                            let is_comb = pred.is_some();
                            let is_own = pred.as_ref().is_some_and(|f| f.by == By::Own);
                            let is_whole = pred.as_ref().is_some_and(|f| f.by == By::Whole);
                            if is_comb {
                                absent_lock_comb += 1;
                                streak_comb[oi] += 1;
                                max_streak_comb = max_streak_comb.max(streak_comb[oi]);
                            } else {
                                streak_comb[oi] = 0;
                            }
                            if is_own {
                                absent_lock_own += 1;
                                streak_own[oi] += 1;
                                max_streak_own = max_streak_own.max(streak_own[oi]);
                            } else {
                                streak_own[oi] = 0;
                            }
                            if is_whole {
                                absent_lock_whole += 1;
                                streak_whole[oi] += 1;
                                max_streak_whole = max_streak_whole.max(streak_whole[oi]);
                            } else {
                                streak_whole[oi] = 0;
                            }
                        }
                    }
                }
            }

            per_clip.push(ClipMetrics {
                name: clip.name.clone(),
                mean_iou: iou_sum / vis_frames.max(1) as f64,
                succ_05: succ_cnt as f64 / vis_frames.max(1) as f64,
                vis_frames,
                own_vis,
                whole_vis,
                absent_frames,
                absent_lock_comb,
                absent_lock_own,
                absent_lock_whole,
                absent_max_streak_comb: max_streak_comb,
                absent_max_streak_own: max_streak_own,
                absent_max_streak_whole: max_streak_whole,
            });
        }

        let n = per_clip.len().max(1) as f64;
        let mean_iou = per_clip.iter().map(|c| c.mean_iou).sum::<f64>() / n;
        let succ_05 = per_clip.iter().map(|c| c.succ_05).sum::<f64>() / n;
        let tot_vis: usize = per_clip.iter().map(|c| c.vis_frames).sum();
        let tot_own: usize = per_clip.iter().map(|c| c.own_vis).sum();
        let tot_whole: usize = per_clip.iter().map(|c| c.whole_vis).sum();
        let absent_total: usize = per_clip.iter().map(|c| c.absent_frames).sum();
        let absent_comb: usize = per_clip.iter().map(|c| c.absent_lock_comb).sum();
        let absent_own: usize = per_clip.iter().map(|c| c.absent_lock_own).sum();
        let absent_whole: usize = per_clip.iter().map(|c| c.absent_lock_whole).sum();
        let absent_max_streak_comb = per_clip.iter().map(|c| c.absent_max_streak_comb).max().unwrap_or(0);
        let absent_max_streak_own = per_clip.iter().map(|c| c.absent_max_streak_own).max().unwrap_or(0);
        let absent_max_streak_whole = per_clip.iter().map(|c| c.absent_max_streak_whole).max().unwrap_or(0);

        let mut cross_comb = Vec::with_capacity(cross_pairs.len());
        let mut cross_own = Vec::with_capacity(cross_pairs.len());
        let mut cross_whole = Vec::with_capacity(cross_pairs.len());
        for &(ia, ib) in cross_pairs {
            let ca = &clips[ia];
            let cb = &clips[ib];
            let f0_boxes: Vec<Rect> = ca
                .gt_boxes
                .iter()
                .map(|o| rect_to_net(o[0].expect("frame-0 box present"), ca.lie))
                .collect();
            let mid_b = cb.frames.len() / 2;
            let preds = match loose {
                None => Tracker::new(ca.frames[0].clone(), strict).follow(&cb.frames[mid_b], &f0_boxes),
                Some(l) => follow_loose(&ca.frames[0], &cb.frames[mid_b], &f0_boxes, &strict, &l, false),
            };
            cross_comb.push(preds.iter().any(|p| p.is_some()));
            cross_own.push(preds.iter().any(|p| p.as_ref().is_some_and(|f| f.by == By::Own)));
            cross_whole.push(preds.iter().any(|p| p.as_ref().is_some_and(|f| f.by == By::Whole)));
        }

        SplitEval {
            per_clip,
            mean_iou,
            succ_05,
            own_pct: 100.0 * tot_own as f64 / tot_vis.max(1) as f64,
            whole_pct: 100.0 * tot_whole as f64 / tot_vis.max(1) as f64,
            absent_total,
            absent_comb,
            absent_own,
            absent_whole,
            absent_max_streak_comb,
            absent_max_streak_own,
            absent_max_streak_whole,
            cross_pairs_total: cross_pairs.len(),
            cross_comb,
            cross_own,
            cross_whole,
            replaced_whole_count,
            replaced_whole_good_count,
            replaced_whole_delta_iou_sum,
            weak_strict_own_count,
            weak_strict_loose_better_count,
        }
    }

    fn bootstrap_ci(deltas: &[f64]) -> (f64, f64, f64) {
        let n = deltas.len();
        if n == 0 {
            return (0.0, 0.0, 0.0);
        }
        let mean = deltas.iter().sum::<f64>() / n as f64;
        let b = 10_000usize;
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut samples = Vec::with_capacity(b);
        for _ in 0..b {
            let mut s = 0.0;
            for _ in 0..n {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let idx = ((rng >> 33) as usize) % n;
                s += deltas[idx];
            }
            samples.push(s / n as f64);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let lo = samples[(0.025 * b as f64) as usize];
        let hi = samples[(0.975 * b as f64) as usize];
        (mean, lo, hi)
    }

    fn make_cross_pairs(n_clips: usize, partners_per_clip: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        if n_clips < 2 {
            return out;
        }
        let k = partners_per_clip.min(n_clips - 1);
        let step = ((n_clips - 1) / k).max(1);
        for i in 0..n_clips {
            for p in 0..k {
                let j = (i + 1 + p * step) % n_clips;
                if j != i {
                    out.push((i, j));
                }
            }
        }
        out
    }

    fn pct_rate(num: usize, den: usize) -> f64 {
        if den == 0 { 0.0 } else { 100.0 * num as f64 / den as f64 }
    }

    fn print_row(label: &str, base: &SplitEval, cur: &SplitEval) {
        let diou: Vec<f64> = cur
            .per_clip
            .iter()
            .zip(&base.per_clip)
            .map(|(a, b)| a.mean_iou - b.mean_iou)
            .collect();
        let dsucc: Vec<f64> = cur
            .per_clip
            .iter()
            .zip(&base.per_clip)
            .map(|(a, b)| (a.succ_05 - b.succ_05) * 100.0)
            .collect();
        let (m_iou, lo_iou, hi_iou) = bootstrap_ci(&diou);
        let (m_s, lo_s, hi_s) = bootstrap_ci(&dsucc);
        let cross_c = cur.cross_comb.iter().filter(|&&x| x).count();
        let cross_o = cur.cross_own.iter().filter(|&&x| x).count();
        let cross_w = cur.cross_whole.iter().filter(|&&x| x).count();
        println!(
            "{label:32} | IoU={:.4} ({:+.4} [{:+.4},{:+.4}]) | S@0.5={:5.1}% ({:+5.1}pp [{:+5.1},{:+5.1}]) | Own/Wh={:4.1}/{:4.1}% | Abs(C/O/W)={:5.1}/{:5.1}/{:5.1}% stk={}/{}/{} | XScene(C/O/W)={}/{}/{} of {} ({:.2}%)",
            cur.mean_iou,
            m_iou,
            lo_iou,
            hi_iou,
            cur.succ_05 * 100.0,
            m_s,
            lo_s,
            hi_s,
            cur.own_pct,
            cur.whole_pct,
            pct_rate(cur.absent_comb, cur.absent_total),
            pct_rate(cur.absent_own, cur.absent_total),
            pct_rate(cur.absent_whole, cur.absent_total),
            cur.absent_max_streak_comb,
            cur.absent_max_streak_own,
            cur.absent_max_streak_whole,
            cross_c,
            cross_o,
            cross_w,
            cur.cross_pairs_total,
            pct_rate(cross_c, cur.cross_pairs_total),
        );
    }

    fn cmd_extract(model_path: &Path, split_dir: &Path, out_cache: &Path) -> Result<(), String> {
        let manifest_text =
            std::fs::read_to_string(split_dir.join("manifest.json")).map_err(|e| format!("manifest.json: {e}"))?;
        let root: Value = serde_json::from_str(&manifest_text).map_err(|e| e.to_string())?;
        let split = root["split"].as_str().ok_or("missing split")?.to_string();
        let clips_raw = root["clips"].as_array().ok_or("missing clips")?;
        let expected: Option<&[&str]> = match split.as_str() {
            "tune" => Some(TUNE_CLIPS),
            "heldout" => Some(HELDOUT_CLIPS),
            _ => None,
        };
        if let Some(exp) = expected {
            let got: Vec<&str> = clips_raw.iter().filter_map(|c| c["name"].as_str()).collect();
            if got != exp {
                return Err(format!(
                    "split {split} clip list mismatch: got {} vs {}",
                    got.len(),
                    exp.len()
                ));
            }
        }

        let mut lf = LiftFeat::load(model_path, true)?;
        let t0 = Instant::now();
        let mut cached = Vec::with_capacity(clips_raw.len());
        let mut total_frames = 0usize;
        for c in clips_raw {
            let name = c["name"].as_str().ok_or("clip name")?.to_string();
            let w = c["width"].as_u64().ok_or("width")? as usize;
            let h = c["height"].as_u64().ok_or("height")? as usize;
            let lie = Lie::of(w, h);
            let frames_raw = c["frames"].as_array().ok_or("frames")?;
            let gt_raw = c["gt_boxes"].as_array().ok_or("gt_boxes")?;
            let mut gt_boxes = Vec::with_capacity(gt_raw.len());
            for obj in gt_raw {
                let arr = obj.as_array().ok_or("obj boxes")?;
                let mut row = Vec::with_capacity(arr.len());
                for item in arr {
                    if item.is_null() {
                        row.push(None);
                    } else {
                        let b = item.as_array().ok_or("box")?;
                        row.push(Some(Rect {
                            x0: b[0].as_f64().unwrap(),
                            y0: b[1].as_f64().unwrap(),
                            x1: b[2].as_f64().unwrap(),
                            y1: b[3].as_f64().unwrap(),
                        }));
                    }
                }
                gt_boxes.push(row);
            }
            let mut feats = Vec::with_capacity(frames_raw.len());
            for fr in frames_raw {
                let rel = fr.as_str().ok_or("frame path")?;
                let (rgb, rw, rh) = decode_rgb_png(&split_dir.join(rel))?;
                assert_eq!((rw, rh), (w, h));
                let (feat, _ms) = lf.features(&rgb, w, h, lie)?;
                feats.push(feat);
                total_frames += 1;
            }
            cached.push(CachedClip {
                name,
                lie,
                gt_boxes,
                frames: feats,
            });
        }
        write_cache(out_cache, &split, &cached)?;
        println!(
            "extracted split={split}: {} clips, {total_frames} frames in {:.2}s -> {}",
            cached.len(),
            t0.elapsed().as_secs_f64(),
            out_cache.display()
        );
        Ok(())
    }

    fn cmd_tune(cache_path: &Path) -> Result<(), String> {
        let (split, clips) = read_cache(cache_path)?;
        if split != "tune" {
            return Err(format!("--tune requires split=tune, got {split}"));
        }
        let cross_pairs = make_cross_pairs(clips.len(), clips.len() - 1);
        let base = eval_variant(&clips, None, &cross_pairs, false);
        println!(
            "=== TUNE ABLATION ({} clips, {} absent obj-frames, {} unique cross-scene pairs) ===",
            clips.len(),
            base.absent_total,
            cross_pairs.len()
        );
        print_row("Strict (0.80/6px/6)", &base, &base);

        let anchor = LooseOwn::anchor();
        let variants: &[(&str, LooseOwn)] = &[
            ("anchor (sim=0.60 rel0.10 core3)", anchor),
            (
                "-baseline",
                LooseOwn {
                    baseline_guard: false,
                    ..anchor
                },
            ),
            (
                "-spread",
                LooseOwn {
                    spread_guard: false,
                    ..anchor
                },
            ),
            (
                "-residual",
                LooseOwn {
                    residual_guard: false,
                    ..anchor
                },
            ),
            (
                "+min_mean_sim(0.68)",
                LooseOwn {
                    min_mean_similarity: 0.68,
                    ..anchor
                },
            ),
            (
                "+min_inlier_frac(0.15)",
                LooseOwn {
                    min_inlier_fraction: 0.15,
                    ..anchor
                },
            ),
            (
                "+demote_to_whole(8px)",
                LooseOwn {
                    demote_to_whole_px: 8.0,
                    ..anchor
                },
            ),
            (
                "+scale[0.45..2.25]+rot75deg",
                LooseOwn {
                    tighter_scale_rot: true,
                    ..anchor
                },
            ),
            (
                "+min_margin(0.03)",
                LooseOwn {
                    min_margin: 0.03,
                    ..anchor
                },
            ),
            (
                "+min_margin(0.05)",
                LooseOwn {
                    min_margin: 0.05,
                    ..anchor
                },
            ),
            ("Frozen (sim=0.80 fix24 m=0.03)", LooseOwn::frozen_candidate()),
        ];
        for &(name, l) in variants {
            let res = eval_variant(&clips, Some(l), &cross_pairs, true);
            print_row(name, &base, &res);
        }
        Ok(())
    }

    fn bench_testdata_and_timing(testdata_dir: &Path, candidate: LooseOwn) -> Result<(), String> {
        let read_f32s = |name: &str| -> Result<Vec<f32>, String> {
            let bytes = std::fs::read(testdata_dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
            let (words, rest) = bytes.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(format!("{name}: bad f32 len"));
            }
            Ok(words.iter().map(|w| f32::from_le_bytes(*w)).collect())
        };
        let strict = Settings::default();
        let f_ref = Features::of(
            &read_f32s("ref_torch_heatmap.f32")?,
            &read_f32s("ref_torch_descriptors.f32")?,
            NET_CHANNELS,
            NET_HEIGHT,
            NET_WIDTH,
            &strict,
        );
        let f_live = Features::of(
            &read_f32s("live_torch_heatmap.f32")?,
            &read_f32s("live_torch_descriptors.f32")?,
            NET_CHANNELS,
            NET_HEIGHT,
            NET_WIDTH,
            &strict,
        );
        let listed = std::fs::read_to_string(testdata_dir.join("boxes.txt")).map_err(|e| e.to_string())?;
        let boxes: Vec<Rect> = listed
            .lines()
            .map(|line| {
                let v: Vec<f64> = line.split_whitespace().take(4).map(|w| w.parse().unwrap()).collect();
                Rect {
                    x0: v[0],
                    y0: v[1],
                    x1: v[2],
                    y1: v[3],
                }
            })
            .collect();

        let t_strict = Tracker::new(f_ref.clone(), strict);
        let s_out = t_strict.follow(&f_live, &boxes);
        let c_out = follow_loose(&f_ref, &f_live, &boxes, &strict, &candidate, false);
        println!("\n=== BARZ_LIFTFEAT_TESTDATA (ref/live, {} boxes) ===", boxes.len());
        for (i, (s, c)) in s_out.iter().zip(&c_out).enumerate() {
            let drift = match (s, c) {
                (Some(a), Some(b)) => [
                    (a.rect.x0 - b.rect.x0).abs(),
                    (a.rect.y0 - b.rect.y0).abs(),
                    (a.rect.x1 - b.rect.x1).abs(),
                    (a.rect.y1 - b.rect.y1).abs(),
                ]
                .into_iter()
                .fold(0.0, f64::max),
                _ => f64::NAN,
            };
            println!(
                "  box {i}: strict=({:?}, {}) camera=({:?}, {}) max_corner_drift={:.4}px",
                s.as_ref().map(|x| x.by),
                s.as_ref().map_or(0, |x| x.agreed),
                c.as_ref().map(|x| x.by),
                c.as_ref().map_or(0, |x| x.agreed),
                drift
            );
        }

        fn bench(mut f: impl FnMut()) -> (f64, f64) {
            for _ in 0..5 {
                f();
            }
            let mut ts = Vec::with_capacity(40);
            for _ in 0..40 {
                let t0 = Instant::now();
                f();
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            (ts[ts.len() / 2], ts[(ts.len() * 95) / 100])
        }
        let (m_p50, m_p95) = bench(|| {
            std::hint::black_box(matches(f_ref.descriptors(), f_live.descriptors(), NET_CHANNELS, 0.8));
        });
        let floor_sim = candidate.min_similarity.min(strict.min_similarity);
        let (ms_p50, ms_p95) = bench(|| {
            std::hint::black_box(matches_scored(
                f_ref.descriptors(),
                f_live.descriptors(),
                NET_CHANNELS,
                floor_sim,
            ));
        });
        let (f1s_p50, f1s_p95) = bench(|| {
            std::hint::black_box(t_strict.follow(&f_live, &boxes[..1]));
        });
        let (f1c_p50, f1c_p95) = bench(|| {
            std::hint::black_box(follow_loose(&f_ref, &f_live, &boxes[..1], &strict, &candidate, false));
        });
        let fb4 = vec![boxes[2]; 4];
        let (f4s_p50, f4s_p95) = bench(|| {
            std::hint::black_box(t_strict.follow(&f_live, &fb4));
        });
        let (f4c_p50, f4c_p95) = bench(|| {
            std::hint::black_box(follow_loose(&f_ref, &f_live, &fb4, &strict, &candidate, false));
        });
        println!("\n=== Timing (Mac CPU, 1024x1024x64, n=40) ===");
        println!("  default matches() (Mirror path): p50={m_p50:.2}ms p95={m_p95:.2}ms");
        println!("  matches_scored(sim>{floor_sim:.2}):       p50={ms_p50:.2}ms p95={ms_p95:.2}ms");
        println!(
            "  follow 1 box  strict={f1s_p50:.2}/{f1s_p95:.2}ms  camera={f1c_p50:.2}/{f1c_p95:.2}ms (delta p50={:+.2}ms p95={:+.2}ms)",
            f1c_p50 - f1s_p50,
            f1c_p95 - f1s_p95
        );
        println!(
            "  follow 4 fallback boxes strict={f4s_p50:.2}/{f4s_p95:.2}ms  camera={f4c_p50:.2}/{f4c_p95:.2}ms (delta p50={:+.2}ms p95={:+.2}ms)",
            f4c_p50 - f4s_p50,
            f4c_p95 - f4s_p95
        );
        if f4c_p95 - f4s_p95 > SHIP_MAX_ADDED_MATCH_MS {
            println!(
                "  NOTE: 4-box fallback p95 delta {:+.2}ms exceeds {SHIP_MAX_ADDED_MATCH_MS:.1}ms",
                f4c_p95 - f4s_p95
            );
        }
        Ok(())
    }

    fn cmd_eval(
        heldout_cache: &Path,
        val_cache: Option<&Path>,
        testdata_dir: Option<&Path>,
        candidate: LooseOwn,
    ) -> Result<(), String> {
        let (split, clips) = read_cache(heldout_cache)?;
        if split != "heldout" {
            return Err(format!("--eval requires split=heldout, got {split}"));
        }
        let cross_pairs = make_cross_pairs(clips.len(), 5);
        let base = eval_variant(&clips, None, &cross_pairs, false);
        let cam = eval_variant(&clips, Some(candidate), &cross_pairs, true);

        println!(
            "=== HELD-OUT ({} clips, {} absent obj-frames, {} unique cross-scene pairs) ===",
            clips.len(),
            base.absent_total,
            cross_pairs.len()
        );
        print_row("Strict (0.80/6px/6)", &base, &base);
        print_row("Camera preset", &base, &cam);
        println!(
            "  diag: replaced_whole={} (good={}, dIoU_sum={:+.2}) | weak_strict={} (loose_better={})",
            cam.replaced_whole_count,
            cam.replaced_whole_good_count,
            cam.replaced_whole_delta_iou_sum,
            cam.weak_strict_own_count,
            cam.weak_strict_loose_better_count,
        );

        let x_base_comb: Vec<f64> = base.cross_comb.iter().map(|&b| if b { 100.0 } else { 0.0 }).collect();
        let x_cam_comb: Vec<f64> = cam.cross_comb.iter().map(|&b| if b { 100.0 } else { 0.0 }).collect();
        let x_base_own: Vec<f64> = base.cross_own.iter().map(|&b| if b { 100.0 } else { 0.0 }).collect();
        let x_cam_own: Vec<f64> = cam.cross_own.iter().map(|&b| if b { 100.0 } else { 0.0 }).collect();
        let (xbc_m, xbc_lo, xbc_hi) = bootstrap_ci(&x_base_comb);
        let (xcc_m, xcc_lo, xcc_hi) = bootstrap_ci(&x_cam_comb);
        let (xbo_m, xbo_lo, xbo_hi) = bootstrap_ci(&x_base_own);
        let (xco_m, xco_lo, xco_hi) = bootstrap_ci(&x_cam_own);
        println!(
            "  cross-scene any-box ({} unique pairs): Combined Strict={:.2}% [{:.2}%, {:.2}%] Camera={:.2}% [{:.2}%, {:.2}%] | Own Strict={:.2}% [{:.2}%, {:.2}%] Camera={:.2}% [{:.2}%, {:.2}%]",
            cross_pairs.len(),
            xbc_m,
            xbc_lo,
            xbc_hi,
            xcc_m,
            xcc_lo,
            xcc_hi,
            xbo_m,
            xbo_lo,
            xbo_hi,
            xco_m,
            xco_lo,
            xco_hi
        );

        let mut rigid_b = 0.0;
        let mut rigid_c = 0.0;
        let mut rigid_n = 0usize;
        println!("\n--- Held-out rigid subset ---");
        for (b, c) in base.per_clip.iter().zip(&cam.per_clip) {
            if HELDOUT_RIGID_CLIPS.contains(&b.name.as_str()) {
                rigid_b += b.mean_iou;
                rigid_c += c.mean_iou;
                rigid_n += 1;
                println!(
                    "  {:16} strict={:.4} camera={:.4} delta={:+.4}",
                    b.name,
                    b.mean_iou,
                    c.mean_iou,
                    c.mean_iou - b.mean_iou
                );
            }
        }
        let rigid_delta = (rigid_c - rigid_b) / rigid_n.max(1) as f64;

        println!("\n--- Held-out per-clip absent object-frames ---");
        for (b, c) in base.per_clip.iter().zip(&cam.per_clip) {
            if b.absent_frames > 0 {
                println!(
                    "  {:18} abs={:3} | Strict C/O/W={:3}/{:3}/{:3} stk={:2}/{:2}/{:2} | Camera C/O/W={:3}/{:3}/{:3} stk={:2}/{:2}/{:2}",
                    b.name,
                    b.absent_frames,
                    b.absent_lock_comb,
                    b.absent_lock_own,
                    b.absent_lock_whole,
                    b.absent_max_streak_comb,
                    b.absent_max_streak_own,
                    b.absent_max_streak_whole,
                    c.absent_lock_comb,
                    c.absent_lock_own,
                    c.absent_lock_whole,
                    c.absent_max_streak_comb,
                    c.absent_max_streak_own,
                    c.absent_max_streak_whole,
                );
            }
        }

        let diou: Vec<f64> = cam
            .per_clip
            .iter()
            .zip(&base.per_clip)
            .map(|(a, b)| a.mean_iou - b.mean_iou)
            .collect();
        let dsucc: Vec<f64> = cam
            .per_clip
            .iter()
            .zip(&base.per_clip)
            .map(|(a, b)| (a.succ_05 - b.succ_05) * 100.0)
            .collect();
        let (_, lo_iou, _) = bootstrap_ci(&diou);
        let (_, lo_succ, _) = bootstrap_ci(&dsucc);
        let abs_delta_pp = pct_rate(cam.absent_comb, cam.absent_total) - pct_rate(base.absent_comb, base.absent_total);
        let streak_ok = cam.absent_max_streak_comb <= base.absent_max_streak_comb;
        let x_own_rate = cam.cross_own.iter().filter(|&&x| x).count() as f64 / cross_pairs.len().max(1) as f64;
        let x_comb_delta_pp = xcc_m - xbc_m;
        let bar_iou = lo_iou > 0.0;
        let bar_succ = lo_succ > 0.0;
        let bar_abs = abs_delta_pp <= SHIP_MAX_ABSENT_INCREASE_PP && streak_ok;
        let bar_x =
            x_own_rate <= SHIP_MAX_CROSS_SCENE_OWN_RATE && x_comb_delta_pp <= SHIP_MAX_CROSS_SCENE_COMB_INCREASE_PP;
        let bar_rigid = rigid_delta >= -SHIP_MAX_RIGID_DROP;
        println!("\n=== SHIP BAR VERDICT (held-out 52 clips) ===");
        println!("  1. meanIoU CI > 0:              {} (lo={:+.4})", bar_iou, lo_iou);
        println!("  2. Succ@0.5 CI > 0:             {} (lo={:+.2}pp)", bar_succ, lo_succ);
        println!(
            "  3. Absent <=+2pp & stk:         {} (delta={:+.2}pp, streak {} <= {})",
            bar_abs, abs_delta_pp, cam.absent_max_streak_comb, base.absent_max_streak_comb
        );
        println!(
            "  4. Cross-scene Own<=1% & +<=1pp: {} (Own={:.2}%, Comb delta={:+.2}pp vs Strict {:.2}%)",
            bar_x,
            x_own_rate * 100.0,
            x_comb_delta_pp,
            xbc_m
        );
        println!("  5. Rigid >= -0.005:             {} ({:+.4})", bar_rigid, rigid_delta);
        println!(
            "SHIP_BAR: {}",
            if bar_iou && bar_succ && bar_abs && bar_x && bar_rigid {
                "PASS"
            } else {
                "FAIL"
            }
        );

        if let Some(vp) = val_cache {
            let (_vsplit, vclips) = read_cache(vp)?;
            let vcross = make_cross_pairs(vclips.len(), 5);
            let vbase = eval_variant(&vclips, None, &vcross, false);
            let vcam = eval_variant(&vclips, Some(candidate), &vcross, true);
            println!(
                "\n=== ALREADY-SEEN VAL ({} clips, reference check only) ===",
                vclips.len()
            );
            print_row("Val Strict", &vbase, &vbase);
            print_row("Val Camera", &vbase, &vcam);
            for name in [
                "blackswan",
                "goat",
                "car-shadow",
                "motocross-jump",
                "india",
                "kite-surf",
            ] {
                if let Some((b, c)) = vbase.per_clip.iter().zip(&vcam.per_clip).find(|(b, _)| b.name == name) {
                    println!(
                        "  val {:16} strict={:.4} camera={:.4} delta={:+.4} | abs C/O/W={}/{}/{} -> {}/{}/{}",
                        name,
                        b.mean_iou,
                        c.mean_iou,
                        c.mean_iou - b.mean_iou,
                        b.absent_lock_comb,
                        b.absent_lock_own,
                        b.absent_lock_whole,
                        c.absent_lock_comb,
                        c.absent_lock_own,
                        c.absent_lock_whole,
                    );
                }
            }
        }

        if let Some(td) = testdata_dir {
            bench_testdata_and_timing(td, candidate)?;
        }
        Ok(())
    }

    pub fn run() -> Result<(), String> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.is_empty() {
            return Err("pass --extract, --tune, or --eval".into());
        }
        match args[0].as_str() {
            "--extract" => {
                if args.len() != 4 {
                    return Err("usage: --extract LIFTFEAT_TFLITE PREPARED_SPLIT_DIR OUT_CACHE".into());
                }
                cmd_extract(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3]))
            }
            "--tune" => {
                if args.len() != 2 {
                    return Err("usage: --tune TUNE_CACHE".into());
                }
                cmd_tune(Path::new(&args[1]))
            }
            "--eval" => {
                if args.len() < 2 {
                    return Err("usage: --eval HELDOUT_CACHE [--val-cache VAL_CACHE] [--testdata DIR]".into());
                }
                let heldout = Path::new(&args[1]);
                let mut val_cache = None;
                let mut testdata = None;
                let mut i = 2;
                while i < args.len() {
                    match args[i].as_str() {
                        "--val-cache" if i + 1 < args.len() => {
                            val_cache = Some(Path::new(&args[i + 1]));
                            i += 2;
                        }
                        "--testdata" if i + 1 < args.len() => {
                            testdata = Some(Path::new(&args[i + 1]));
                            i += 2;
                        }
                        other => return Err(format!("unknown arg: {other}")),
                    }
                }
                cmd_eval(heldout, val_cache, testdata, LooseOwn::frozen_candidate())
            }
            other => Err(format!("unknown subcommand: {other}")),
        }
    }
}
