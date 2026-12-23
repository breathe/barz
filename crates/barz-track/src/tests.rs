use super::*;
use std::path::{Path, PathBuf};

/// A heatmap's keypoints are its local maxima above the threshold, the strongest first, and
/// equal ones in row order.
#[test]
fn keypoints_are_the_strongest_local_maxima() {
    let (height, width) = (16, 16);
    let mut heat = vec![0.0f32; height * width];
    let mut put = |x: usize, y: usize, score: f32| heat[y * width + x] = score;
    put(3, 3, 0.9);
    // Beside a stronger one, within the window: not a maximum.
    put(4, 3, 0.5);
    put(12, 3, 0.4);
    // Two equal ones: both kept, the earlier row first.
    put(12, 12, 0.6);
    put(3, 12, 0.6);
    // Below the threshold.
    put(8, 8, 0.05);
    let settings = Settings::default();
    assert_eq!(
        keypoints(&heat, height, width, &settings),
        [(3, 3), (3, 12), (12, 12), (12, 3)]
    );
    let two = Settings { top_k: 2, ..settings };
    assert_eq!(keypoints(&heat, height, width, &two), [(3, 3), (3, 12)]);
}

/// A descriptor is read between the cells around the keypoint and comes back unit length; at
/// a cell's centre it is that cell's.
#[test]
fn a_descriptor_is_read_between_cells() {
    // Two channels over a 2 x 2 grid of cells: 16 x 16 pixels.
    let grid: Vec<f32> = vec![
        1.0, 0.0, 1.0, 0.0, // the first channel
        0.0, 1.0, 0.0, 1.0, // the second
    ];
    // A cell's centre is between its fourth and fifth pixels. Left of the left cell's
    // centre: that cell's alone. Then 15/16 of the way to the right cell's, and 7/16.
    let got = describe(&grid, 2, 16, 16, &[(3, 3), (11, 3), (7, 3)]);
    let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
    assert!(close(got[0], 1.0) && close(got[1], 0.0), "{got:?}");
    assert!(close(got[2] / got[3], (1.0 / 16.0) / (15.0 / 16.0)), "{got:?}");
    assert!(close(got[4] / got[5], (9.0 / 16.0) / (7.0 / 16.0)), "{got:?}");
    for one in got.as_chunks::<2>().0 {
        assert!(close(one[0] * one[0] + one[1] * one[1], 1.0), "{got:?}");
    }
}

/// A match is two keypoints that each choose the other, and are alike enough.
#[test]
fn matches_are_mutual_and_alike() {
    let unit = |x: f64, y: f64| {
        let length = x.hypot(y);
        [x / length, y / length]
    };
    let a = [unit(1.0, 0.0), unit(0.0, 1.0), unit(1.0, 1.0)].concat();
    // b's first is nearest a's first; b's second is nearest a's second but far from alike
    // enough at a high bar; nothing chooses a's third back.
    let b = [unit(1.0, 0.05), unit(0.3, 1.0)].concat();
    assert_eq!(matches(&a, &b, 2, 0.5), [(0, 0), (1, 1)]);
    assert_eq!(matches(&a, &b, 2, 0.99), [(0, 0)]);
    assert!(matches(&a, &[], 2, 0.5).is_empty());
    assert!(matches(&[], &b, 2, 0.5).is_empty());
}

/// The plain scalar matching loop `matches` must agree with pair for pair.
fn scalar_matches(a: &[f64], b: &[f64], channels: usize, min_similarity: f64) -> Vec<(usize, usize)> {
    let (na, nb) = (a.len() / channels, b.len() / channels);
    if na == 0 || nb == 0 {
        return vec![];
    }
    let mut best_a = vec![(0usize, f64::NEG_INFINITY); na];
    let mut best_b = vec![(0usize, f64::NEG_INFINITY); nb];
    for i in 0..na {
        let da = &a[i * channels..(i + 1) * channels];
        for j in 0..nb {
            let db = &b[j * channels..(j + 1) * channels];
            let similarity: f64 = da.iter().zip(db).map(|(x, y)| x * y).sum();
            if similarity > best_a[i].1 {
                best_a[i] = (j, similarity);
            }
            if similarity > best_b[j].1 {
                best_b[j] = (i, similarity);
            }
        }
    }
    (0..na)
        .filter_map(|i| {
            let (j, similarity) = best_a[i];
            (best_b[j].0 == i && similarity > min_similarity).then_some((i, j))
        })
        .collect()
}

/// Packed matching matches the scalar loop across arbitrary tile/tail shapes, duplicate
/// descriptors straddling panel and row boundaries, near-ties with cancellation, and strict
/// `>` at the threshold.
#[test]
fn matches_agrees_with_scalar_across_tiles_ties_and_thresholds() {
    // 1. Shapes covering full panels (8), partial tails, odd row counts, and non-multiple channels.
    let make = |n: usize, channels: usize, seed: u64| -> Vec<f64> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f64) / ((1u64 << 31) as f64) * 2.0 - 1.0
        };
        let mut out = Vec::with_capacity(n * channels);
        for _ in 0..n {
            let start = out.len();
            let mut sq = 0.0;
            for _ in 0..channels {
                let v = next();
                sq += v * v;
                out.push(v);
            }
            let len = sq.sqrt().max(1e-12);
            for v in &mut out[start..] {
                *v /= len;
            }
        }
        out
    };
    for (na, nb, channels) in [
        (0, 5, 64),
        (5, 0, 64),
        (1, 1, 1),
        (1, 9, 3),
        (3, 17, 7),
        (9, 17, 63),
        (17, 9, 64),
        (19, 25, 65),
        (35, 131, 64), // crosses PANEL_BLOCK (16 * 8 = 128)
    ] {
        let a = make(na, channels, 11);
        let b = make(nb, channels, 29);
        assert_eq!(
            matches(&a, &b, channels, 0.0),
            scalar_matches(&a, &b, channels, 0.0),
            "shape ({na}, {nb}, {channels})"
        );
    }

    // 2. Duplicate descriptors straddling panel (7 vs 8) and 2-row tile (1 vs 2, 16 vs 17) edges:
    //    the earliest index in each direction must win.
    let c = 16;
    let mut a = make(19, c, 3);
    let mut b = make(19, c, 5);
    let dup: Vec<f64> = (0..c).map(|k| if k == 0 { 1.0 } else { 0.0 }).collect();
    for idx in [1usize, 2, 16, 17] {
        a[idx * c..(idx + 1) * c].copy_from_slice(&dup);
    }
    for idx in [7usize, 8, 17, 18] {
        b[idx * c..(idx + 1) * c].copy_from_slice(&dup);
    }
    let got = matches(&a, &b, c, 0.5);
    assert_eq!(got, scalar_matches(&a, &b, c, 0.5));
    assert!(got.contains(&(1, 7)), "earliest duplicate pair must win: {got:?}");
    assert!(
        !got.iter()
            .any(|&(i, j)| (i == 2 || i == 16 || i == 17) && (j == 7 || j == 8 || j == 17 || j == 18))
    );

    // 3. Cancellation and strict `>` at the exact scalar score: a 4-lane horizontal sum would
    //    order `(1e16 + -1e16) + 1.0` differently from `((1e16 + 1.0) + -1e16)` since 1.0 is
    //    below 1 ULP of 1e16; channel-major accumulation preserves the exact scalar sum.
    let da = [1e16, 1.0, -1e16, 0.5, 0.25, 0.0, 0.0, 0.0];
    let db = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let scalar_score: f64 = da.iter().zip(db).map(|(x, y)| x * y).sum();
    // Exact equality at min_similarity must NOT match (strict `>`).
    assert_eq!(matches(&da, &db, 8, scalar_score), vec![]);
    assert_eq!(scalar_matches(&da, &db, 8, scalar_score), vec![]);
    // One ULP below must match.
    let just_below = f64::from_bits(scalar_score.to_bits() - 1);
    assert_eq!(matches(&da, &db, 8, just_below), vec![(0, 0)]);
    assert_eq!(scalar_matches(&da, &db, 8, just_below), vec![(0, 0)]);
}

/// A box is followed by the transform its own matches agree on, whatever a minority of wrong
/// matches say; with too few of its own, by the whole image's; with neither, it is lost.
#[test]
fn a_box_follows_what_most_of_its_matches_agree_on() {
    // A scene turned by 10 degrees, enlarged by 1.2 and shifted.
    let turn = 10f64.to_radians();
    let moved = Similarity {
        p: 1.2 * turn.cos(),
        q: 1.2 * turn.sin(),
        tx: 40.0,
        ty: -15.0,
    };
    let settings = Settings::default();
    let rect = Rect {
        x0: 100.0,
        y0: 100.0,
        x1: 200.0,
        y1: 180.0,
    };
    let mut from = vec![];
    let mut to = vec![];
    for k in 0..30 {
        let point = Point {
            x: 100.0 + (k * 37 % 100) as f64,
            y: 100.0 + (k * 53 % 80) as f64,
        };
        from.push(point);
        // A third of them wrong: matched to somewhere unrelated.
        to.push(match k % 3 {
            0 => Point {
                x: (k * 91 % 600) as f64,
                y: (k * 67 % 400) as f64,
            },
            _ => moved.apply(point),
        });
    }
    let (found, inliers) = agreed(&from, &to, settings.rounds, &settings);
    let found = found.expect("most agree");
    assert_eq!(inliers.iter().filter(|inlier| **inlier).count(), 20);
    for (got, want) in [
        (found.p, moved.p),
        (found.q, moved.q),
        (found.tx, moved.tx),
        (found.ty, moved.ty),
    ] {
        assert!((got - want).abs() < 1e-9, "{found:?}");
    }

    // Through a tracker: features whose descriptors are each their own, so every keypoint
    // matches its counterpart.
    let features = |points: &[Point]| {
        let channels = points.len();
        let mut descriptors = vec![0.0; channels * channels];
        for i in 0..channels {
            descriptors[i * channels + i] = 1.0;
        }
        Features {
            points: points.to_vec(),
            descriptors,
            channels,
        }
    };
    let tracker = Tracker::new(features(&from), settings);
    let elsewhere = Rect {
        x0: 400.0,
        y0: 300.0,
        x1: 450.0,
        y1: 350.0,
    };
    let followed = tracker.follow(&features(&to), &[rect, elsewhere]);
    let own = followed[0].as_ref().expect("followed by its own matches");
    assert_eq!((own.by, own.agreed), (By::Own, 20));
    let want = moved.apply(Point { x: 100.0, y: 100.0 });
    assert!((own.corners[0].x - want.x).abs() < 1e-6 && (own.corners[0].y - want.y).abs() < 1e-6);
    // A box with no matches of its own is placed by the whole image's.
    assert_eq!(followed[1].as_ref().map(|found| found.by), Some(By::Whole));
    // And with nothing agreeing anywhere, it is lost.
    let scattered: Vec<Point> = (0..30)
        .map(|k| Point {
            x: (k * 91 % 600) as f64,
            y: (k * 67 % 400) as f64,
        })
        .collect();
    assert_eq!(tracker.follow(&features(&scattered), &[rect]), [None]);
}

/// The folder PyTorch's outputs and the reference's results for two real images are in
/// (models/converters/liftfeat): its checks are given it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips, saying so;
/// `provable prove` always runs it.
fn reference() -> Option<PathBuf> {
    // A leading `~/` is the app's container on an iOS device.
    (!barz_testing::absent("BARZ_LIFTFEAT_TESTDATA")).then(|| barz_testing::data_path("BARZ_LIFTFEAT_TESTDATA"))
}

fn floats(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn pairs(path: &Path) -> Vec<(usize, usize)> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let numbers: Vec<usize> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b) as usize)
        .collect();
    numbers
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0], pair[1]))
        .collect()
}

/// On the model's outputs for two photographs of one building, every step gives what the
/// reference in Python gives: the same keypoints, the same matches, and each box where the
/// reference put it.
#[test]
fn real_images_follow_as_the_reference_does() {
    let Some(dir) = reference() else { return };
    let (height, width, channels) = (480, 640, 64);
    let settings = Settings::default();
    let features = |name: &str| {
        let heat = floats(&dir.join(format!("{name}_torch_heatmap.f32")));
        let grid = floats(&dir.join(format!("{name}_torch_descriptors.f32")));
        let found = Features::of(&heat, &grid, channels, height, width, &settings);
        let at: Vec<(usize, usize)> = found.points.iter().map(|p| (p.x as usize, p.y as usize)).collect();
        assert_eq!(
            at,
            pairs(&dir.join(format!("{name}_keypoints.i32"))),
            "{name}'s keypoints"
        );
        found
    };
    let (reference, live) = (features("ref"), features("live"));
    let matched = matches(
        &reference.descriptors,
        &live.descriptors,
        channels,
        settings.min_similarity,
    );
    assert_eq!(matched, pairs(&dir.join("matches.i32")), "the matches");

    let listed = std::fs::read_to_string(dir.join("boxes.txt")).unwrap();
    let rows: Vec<Vec<&str>> = listed.lines().map(|line| line.split_whitespace().collect()).collect();
    let number = |word: &str| word.parse::<f64>().unwrap();
    let boxes: Vec<Rect> = rows
        .iter()
        .map(|row| Rect {
            x0: number(row[0]),
            y0: number(row[1]),
            x1: number(row[2]),
            y1: number(row[3]),
        })
        .collect();
    assert!(boxes.len() >= 3, "{listed}");
    let followed = Tracker::new(reference, settings).follow(&live, &boxes);
    for (row, found) in rows.iter().zip(&followed) {
        let found = found.as_ref().unwrap_or_else(|| panic!("lost: {row:?}"));
        let want = [number(row[4]), number(row[5]), number(row[6]), number(row[7])];
        let got = [found.rect.x0, found.rect.y0, found.rect.x1, found.rect.y1];
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-3, "{row:?}: {found:?}");
        }
        assert_eq!(found.agreed, row[8].parse::<usize>().unwrap(), "{row:?}");
        assert_eq!(found.by, if row[9] == "its" { By::Own } else { By::Whole }, "{row:?}");
    }
}
