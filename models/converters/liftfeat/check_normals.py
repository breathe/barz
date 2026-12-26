"""Reproducible check of LiftFeat's auxiliary `depth_head` ("normals") output on the
published `LiftFeat.pth` checkpoint.

Usage: check_normals.py LIFTFEAT_SOURCE

Uses only the LiftFeat source's own sample photographs (`assert/ref.jpg`, `assert/query.jpg`),
a uniform mid-grey image, and a synthetic 3D perspective room box with known opposite wall
orientations. No third-party datasets are read.
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

H, W = 480, 640


def load_net(source: Path):
    sys.modules.setdefault("cv2", types.ModuleType("cv2"))
    sys.path.insert(0, str(source))
    from models.model import LiftFeatSPModel
    from utils.config import featureboost_config

    net = LiftFeatSPModel(featureboost_config).eval()
    state = torch.load(source / "weights/LiftFeat.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net


def load_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR)
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def render_room_box():
    """Synthetic perspective corridor with opposite left/right walls and floor/ceiling."""
    fx = fy = 450.0
    cx, cy = W / 2.0, H / 2.0
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    dx = (xx - cx) / fx
    dy = (yy - cy) / fy
    dz = np.ones_like(dx)

    tx = np.where(dx > 0, 1.0 / np.maximum(dx, 1e-9), -1.0 / np.minimum(dx, -1e-9))
    ty = np.where(dy > 0, 0.75 / np.maximum(dy, 1e-9), -0.75 / np.minimum(dy, -1e-9))
    tz = 3.0 / dz
    t = np.minimum(np.minimum(tx, ty), tz)
    px, py, pz = t * dx, t * dy, t * dz

    is_left = (tx <= ty) & (tx <= tz) & (dx < 0)
    is_right = (tx <= ty) & (tx <= tz) & (dx >= 0)
    is_ceil = (ty < tx) & (ty <= tz) & (dy < 0)
    is_floor = (ty < tx) & (ty <= tz) & (dy >= 0)
    is_back = (tz < tx) & (tz < ty)

    img = np.zeros((3, H, W), dtype=np.float32)
    atten = np.clip(1.2 / (0.6 + 0.35 * pz), 0.3, 1.0).astype(np.float32)
    surfaces = [
        (is_floor, (0.95, 0.85, 0.72), (0.35 + 0.35 * ((np.floor(px * 4) + np.floor(pz * 4)) % 2 == 0)) * atten),
        (is_ceil, (0.92, 0.94, 0.98), (0.65 + 0.20 * ((np.floor(px * 3) + np.floor(pz * 3)) % 2 == 0)) * atten),
        (is_left, (0.95, 0.78, 0.68), (0.45 + 0.25 * ((np.floor(py * 5) + np.floor(pz * 5)) % 2 == 0)) * atten),
        (is_right, (0.72, 0.82, 0.95), (0.40 + 0.25 * ((np.floor(py * 5) + np.floor(pz * 5)) % 2 == 0)) * atten),
        (is_back, (0.85, 0.88, 0.82), (0.50 + 0.20 * ((np.floor(px * 4) + np.floor(py * 4)) % 2 == 0)) * atten),
    ]
    for mask, rgb, col in surfaces:
        for c in range(3):
            img[c][mask] = np.clip(col[mask] * rgb[c], 0.0, 1.0)
    masks = {
        "left_wall": is_left,
        "right_wall": is_right,
        "floor": is_floor,
        "ceiling": is_ceil,
        "back_wall": is_back,
    }
    return torch.from_numpy(img)[None], masks


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.clip(np.sum(a * b, axis=0), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def main(source: Path) -> None:
    torch.set_num_threads(4)
    net = load_net(source)
    ref = load_image(source / "assert/ref.jpg")
    query = load_image(source / "assert/query.jpg")
    blank = torch.full((1, 3, H, W), 0.5)
    room, masks = render_room_box()

    with torch.no_grad():
        n_ref = net.forward1(ref)[2][0].numpy()
        n_ref_hflip = net.forward1(ref.flip(-1))[2][0].flip(-1).numpy()
        n_query = net.forward1(query)[2][0].numpy()
        n_query_hflip = net.forward1(query.flip(-1))[2][0].flip(-1).numpy()
        n_blank = net.forward1(blank)[2][0].numpy()
        n_room = net.forward1(room)[2][0].numpy()

    for label, n in (("ref", n_ref), ("query", n_query), ("blank_0.5", n_blank)):
        ang = angle_deg(n, n_blank)
        print(
            f"{label:10s} | mean=({n[0].mean():+.3f},{n[1].mean():+.3f},{n[2].mean():+.3f}) "
            f"| vs_blank med={np.median(ang):.2f}deg p95={np.percentile(ang, 95):.2f}deg"
        )

    ang_rq = angle_deg(n_ref, n_query)
    corrs_rq = [float(np.corrcoef(n_ref[c].ravel(), n_query[c].ravel())[0, 1]) for c in range(3)]
    print(
        f"ref_vs_query | med={np.median(ang_rq):.2f}deg p95={np.percentile(ang_rq, 95):.2f}deg "
        f"| corr=({corrs_rq[0]:+.3f}, {corrs_rq[1]:+.3f}, {corrs_rq[2]:+.3f})"
    )

    for label, n, nh in (("ref", n_ref, n_ref_hflip), ("query", n_query, n_query_hflip)):
        ch0_corr = float(np.corrcoef(n[0].ravel(), nh[0].ravel())[0, 1])
        res0_corr = float(
            np.corrcoef((n[0] - n_blank[0]).ravel(), (nh[0] - n_blank[0, :, ::-1]).ravel())[0, 1]
        )
        print(f"{label:10s} hflip | ch0_corr={ch0_corr:+.3f} residual_ch0_corr={res0_corr:+.3f} (real normals expect ~ -1)")

    for name, mask in masks.items():
        m = n_room[:, mask].mean(axis=1)
        print(f"room {name:10s} | mean=({m[0]:+.3f}, {m[1]:+.3f}, {m[2]:+.3f})")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
