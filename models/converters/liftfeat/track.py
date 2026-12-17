"""Post-processing and box tracking over LiftFeat's outputs: the reference barz-track is
checked against.

Usage: track.py DIR

DIR is what convert.py wrote: the two images as the network takes them and PyTorch's
outputs for each. This adds what each step makes of them (`<name>_keypoints.i32`,
`matches.i32`, `boxes.txt`) and a picture of the boxes followed (`tracked.png`).

  heatmap -> keypoints            local maxima over 5 x 5, above a threshold, the strongest K
  descriptor grid -> descriptors  bilinear at each keypoint, unit length
  two images -> matches           mutual nearest neighbours above a similarity
  a box + matches -> the box      a similarity transform (scale, turn, shift) fitted to the
                                  matches inside the box by RANSAC; when too few agree, the
                                  whole image's transform

Everything here is plain arithmetic over arrays, written so each step has an exact
counterpart in Rust: no sorting ties left to a library, no randomness without a seed.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

H, W = 480, 640
TOP_K = 1024
THRESHOLD = 0.1
MIN_SIMILARITY = 0.8
INLIER_PIXELS = 6.0
MIN_INLIERS = 6


def keypoints(heat: np.ndarray):
    """(x, y) of local maxima over 5 x 5 above THRESHOLD: the strongest TOP_K, ties by row
    then column."""
    h, w = heat.shape
    padded = np.full((h + 4, w + 4), -np.inf, dtype=heat.dtype)
    padded[2:-2, 2:-2] = heat
    peak = np.ones_like(heat, dtype=bool)
    for dy in range(5):
        for dx in range(5):
            peak &= heat >= padded[dy : dy + h, dx : dx + w]
    peak &= heat > THRESHOLD
    ys, xs = np.nonzero(peak)
    # Strongest first; equal scores in row-major order.
    order = np.lexsort((xs, ys, -heat[ys, xs]))[:TOP_K]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float32), heat[ys, xs][order]


def describe(grid: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The descriptor grid (64, H/8, W/8) read bilinearly at each pixel point: a cell's
    descriptor sits at the centre of its 8 x 8 pixels."""
    c, gh, gw = grid.shape
    # In double precision throughout, as the Rust port is: the two then agree to the last
    # match, not merely closely.
    grid, points = grid.astype(np.float64), points.astype(np.float64)
    gx = np.clip((points[:, 0] + 0.5) / 8.0 - 0.5, 0, gw - 1)
    gy = np.clip((points[:, 1] + 0.5) / 8.0 - 0.5, 0, gh - 1)
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    x1, y1 = np.minimum(x0 + 1, gw - 1), np.minimum(y0 + 1, gh - 1)
    fx, fy = (gx - x0)[None], (gy - y0)[None]
    out = (
        grid[:, y0, x0] * (1 - fx) * (1 - fy)
        + grid[:, y0, x1] * fx * (1 - fy)
        + grid[:, y1, x0] * (1 - fx) * fy
        + grid[:, y1, x1] * fx * fy
    ).T
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def match(da: np.ndarray, db: np.ndarray):
    """Pairs (i, j) that are each other's nearest neighbour, with similarity above
    MIN_SIMILARITY."""
    sim = da @ db.T
    ab, ba = sim.argmax(1), sim.argmax(0)
    i = np.arange(len(da))
    keep = (ba[ab] == i) & (sim[i, ab] > MIN_SIMILARITY)
    return i[keep], ab[keep]


def fit_similarity(a: np.ndarray, b: np.ndarray):
    """The scale-and-turn (p, q) and shift (tx, ty) that best take points a to b, least
    squares: x' = p x - q y + tx, y' = q x + p y + ty."""
    ca, cb = a.mean(0), b.mean(0)
    a0, b0 = a - ca, b - cb
    denom = (a0**2).sum()
    if denom < 1e-9:
        return None
    p = (a0 * b0).sum() / denom
    q = (a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0]).sum() / denom
    tx = cb[0] - (p * ca[0] - q * ca[1])
    ty = cb[1] - (q * ca[0] + p * ca[1])
    return float(p), float(q), float(tx), float(ty)


def apply(t, pts: np.ndarray) -> np.ndarray:
    p, q, tx, ty = t
    return np.stack([p * pts[:, 0] - q * pts[:, 1] + tx, q * pts[:, 0] + p * pts[:, 1] + ty], axis=1)


class Lcg:
    """A small fixed generator, so the same pairs are tried in Python and in Rust."""

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def below(self, n: int) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (self.state >> 33) % n


def ransac(a: np.ndarray, b: np.ndarray, rounds: int = 200, seed: int = 1):
    """The similarity most matches agree with: fitted to two matches at a time, then
    refitted to everything within INLIER_PIXELS of the best."""
    n = len(a)
    if n < 2:
        return None, np.zeros(n, dtype=bool)
    rng, best, best_in = Lcg(seed), None, np.zeros(n, dtype=bool)
    for _ in range(rounds):
        i, j = rng.below(n), rng.below(n)
        if i == j:
            continue
        t = fit_similarity(a[[i, j]], b[[i, j]])
        if t is None:
            continue
        scale = (t[0] ** 2 + t[1] ** 2) ** 0.5
        if not 0.25 < scale < 4.0:
            continue
        inliers = np.linalg.norm(apply(t, a) - b, axis=1) < INLIER_PIXELS
        if inliers.sum() > best_in.sum():
            best, best_in = t, inliers
    if best is None or best_in.sum() < 2:
        return None, best_in
    refined = fit_similarity(a[best_in], b[best_in])
    return (refined or best), best_in


def track_box(box, pa: np.ndarray, pb: np.ndarray, whole):
    """Where `box` (x0, y0, x1, y1 in the reference) is in the other image, from the matches
    pa -> pb: how it was found and how many matches agreed."""
    x0, y0, x1, y1 = box
    inside = (pa[:, 0] >= x0) & (pa[:, 0] <= x1) & (pa[:, 1] >= y0) & (pa[:, 1] <= y1)
    t, inliers = ransac(pa[inside], pb[inside])
    how, agreed = "its own matches", int(inliers.sum())
    if t is None or agreed < MIN_INLIERS:
        t, how, agreed = whole[0], "the whole image's matches", int(whole[1].sum())
        if t is None or agreed < MIN_INLIERS:
            return {"box": None, "how": "lost", "agreed": agreed, "inside": int(inside.sum())}
    corners = apply(t, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
    moved = [float(corners[:, 0].min()), float(corners[:, 1].min()), float(corners[:, 0].max()), float(corners[:, 1].max())]
    return {"box": moved, "quad": corners.tolist(), "how": how, "agreed": agreed, "inside": int(inside.sum())}


# The boxes followed in the reference: two on the building's front, which their own matches
# place, and one over the crowd, where too few match and the whole image's movement does.
BOXES = [(100.0, 100.0, 300.0, 300.0), (350.0, 150.0, 560.0, 400.0), (0.0, 400.0, 60.0, 470.0)]


def main(folder: Path) -> None:
    pictures, feats = {}, {}
    for name in ("ref", "live"):
        tensor = np.fromfile(folder / f"{name}_input.f32", dtype="<f4").reshape(3, H, W)
        pictures[name] = Image.fromarray((tensor.transpose(1, 2, 0) * 255.0).round().astype(np.uint8))
        grid = np.fromfile(folder / f"{name}_torch_descriptors.f32", dtype="<f4").reshape(64, H // 8, W // 8)
        heat = np.fromfile(folder / f"{name}_torch_heatmap.f32", dtype="<f4").reshape(H, W)
        points, _ = keypoints(heat)
        feats[name] = (points, describe(grid, points))
    ia, ib = match(feats["ref"][1], feats["live"][1])
    pa, pb = feats["ref"][0][ia].astype(np.float64), feats["live"][0][ib].astype(np.float64)
    whole = ransac(pa, pb, rounds=500)
    results = [track_box(box, pa, pb, whole) for box in BOXES]
    print(f"keypoints {len(feats['ref'][0])} and {len(feats['live'][0])}; matches {len(pa)}; whole image: {int(whole[1].sum())} agree")
    for box, result in zip(BOXES, results):
        found = None if result["box"] is None else [round(v) for v in result["box"]]
        print(box, "->", found, f"({result['how']}, {result['agreed']} agree, {result['inside']} matches inside)")

    # A picture of both images side by side: the boxes as given, and as found.
    canvas = Image.new("RGB", (W * 2 + 16, H), "white")
    canvas.paste(pictures["ref"], (0, 0))
    canvas.paste(pictures["live"], (W + 16, 0))
    draw = ImageDraw.Draw(canvas)
    colours = ["#E0A526", "#2E86DE", "#E74C3C", "#27AE60"]
    for k, (box, result) in enumerate(zip(BOXES, results)):
        colour = colours[k % len(colours)]
        draw.rectangle(box, outline=colour, width=4)
        if result["box"] is not None:
            quad = [(x + W + 16, y) for x, y in result["quad"]]
            draw.line(quad + [quad[0]], fill=colour, width=4)
    canvas.save(folder / "tracked.png")

    # What barz-track is checked against, as flat files a test reads with no parser:
    # little-endian int32 pairs, and one line a box of what was given, what was found, how
    # many matches agreed and by whose.
    np.asarray(feats["ref"][0], dtype="<i4").tofile(folder / "ref_keypoints.i32")
    np.asarray(feats["live"][0], dtype="<i4").tofile(folder / "live_keypoints.i32")
    np.stack([ia, ib], axis=1).astype("<i4").tofile(folder / "matches.i32")
    lines = []
    for box, result in zip(BOXES, results):
        found = result["box"] or [0.0, 0.0, 0.0, 0.0]
        lines.append(" ".join(f"{v:.6f}" for v in [*box, *found]) + f" {result['agreed']} {result['how'].split()[0]}")
    (folder / "boxes.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
