"""Converts LiftFeat's network to LiteRT as one dense, fixed-shape function, and compares the
converted model with PyTorch on two real images.

Usage: convert.py LIFTFEAT_REPO OUT_DIR

The network as published is dense: every cell of the H/8 x W/8 grid gets a descriptor, and
the attention runs over all cells. What varies in size (which cells are keypoints, how many,
and the descriptors sampled at them) is post-processing outside the network, so it stays
outside the converted model.

  image float32[1, 3, H, W] in 0..1
    -> descriptors float32[1, 64, H/8, W/8], unit length per cell
    -> heatmap     float32[1, 1, H, W], the probability each pixel is a keypoint
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

H, W = 480, 640


def load_net(repo: Path):
    # The published model file imports OpenCV at its top and uses it only in a self-test.
    sys.modules.setdefault("cv2", types.ModuleType("cv2"))
    sys.path.insert(0, str(repo))
    from models.model import LiftFeatSPModel
    from utils.config import featureboost_config

    net = LiftFeatSPModel(featureboost_config).eval()
    state = torch.load(repo / "weights/LiftFeat.pth", map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(state, strict=False)
    return net, missing, unexpected


class Dense(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        descs, keypoints, normals = self.net.forward1(image)
        b, c, h, w = descs.shape
        # The published `_unfold2d` with a window of 8: the same rearrangement.
        normals8 = F.pixel_unshuffle(normals, 8)
        rows = lambda t: t[0].permute(1, 2, 0).reshape(h * w, t.shape[1])
        refined = self.net.feature_boost(rows(descs), rows(keypoints), rows(normals8))
        refined = refined.reshape(1, h, w, c).permute(0, 3, 1, 2)
        refined = F.normalize(refined, p=2.0, dim=1)
        # 65 logits a cell: 64 positions in its 8 x 8 pixels and "no keypoint here".
        scores = torch.softmax(keypoints, dim=1)[:, :64]
        heatmap = F.pixel_shuffle(scores, 8)
        return refined, heatmap


def published(net, image):
    """The same two outputs by the published code path (its wrapper's `extract`)."""
    m1, k1, d1 = net.forward1(image)
    refined = net.forward2(m1, k1, d1)
    refined = refined.reshape(m1.shape[0], m1.shape[2], m1.shape[3], -1).permute(0, 3, 1, 2)
    refined = F.normalize(refined, 2, dim=1)
    scores = torch.softmax(k1, dim=1)[:, :64]
    heatmap = scores.permute(0, 2, 3, 1).reshape(scores.shape[0], scores.shape[2], scores.shape[3], 8, 8)
    heatmap = heatmap.permute(0, 1, 3, 2, 4).reshape(scores.shape[0], 1, scores.shape[2] * 8, scores.shape[3] * 8)
    return refined, heatmap


def load_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR)
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def keypoints(heatmap: np.ndarray, threshold=0.1, top_k=1024):
    """Local maxima over 5 x 5 above a threshold, the strongest `top_k`: (x, y) pixels."""
    t = torch.from_numpy(heatmap)
    peak = (t == F.max_pool2d(t, 5, 1, 2)) & (t > threshold)
    ys, xs = torch.nonzero(peak[0, 0], as_tuple=True)
    order = torch.argsort(t[0, 0, ys, xs], descending=True)[:top_k]
    return torch.stack([xs[order], ys[order]], dim=1).float()


def sample(descs: np.ndarray, points: torch.Tensor) -> torch.Tensor:
    grid = 2.0 * points / torch.tensor([W - 1.0, H - 1.0]) - 1.0
    out = F.grid_sample(torch.from_numpy(descs), grid[None, :, None, :], mode="bicubic", align_corners=False)
    return F.normalize(out[0, :, :, 0].T, p=2.0, dim=1)


def matches(a, b):
    """Mutual nearest neighbours between two images' (points, descriptors)."""
    (pa, da), (pb, db) = a, b
    sim = da @ db.T
    ab, ba = sim.argmax(1), sim.argmax(0)
    mutual = ba[ab] == torch.arange(len(ab))
    return pa[mutual], pb[ab[mutual]]


def main(repo: Path, out: Path) -> None:
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    net, missing, unexpected = load_net(repo)
    print(f"weights: {len(missing)} missing, {len(unexpected)} unexpected keys")
    print("parameters:", sum(p.numel() for p in net.parameters()))
    dense = Dense(net).eval()
    images = {name: load_image(repo / "assert" / f"{name}.jpg") for name in ("ref", "query")}

    with torch.no_grad():
        theirs = {name: published(net, image) for name, image in images.items()}
        ours = {name: dense(image) for name, image in images.items()}
    for name in images:
        for what, x, y in zip(("descriptors", "heatmap"), theirs[name], ours[name]):
            print(f"torch, rewritten vs published, {name} {what}: max abs diff {(x - y).abs().max().item():.3g}")

    import litert_torch

    path = out / f"liftfeat_{H}x{W}.tflite"
    litert_torch.convert(dense, (images["ref"],)).export(str(path))
    print(f"converted: {path} ({path.stat().st_size / 1e6:.1f} MB)")

    from ai_edge_litert.interpreter import Interpreter
    import time

    interpreter = Interpreter(model_path=str(path), num_threads=4)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    outs = interpreter.get_output_details()
    print("input:", inp["shape"], "outputs:", [o["shape"].tolist() for o in outs])
    lite = {}
    for name, image in images.items():
        interpreter.set_tensor(inp["index"], image.numpy())
        began = time.perf_counter()
        interpreter.invoke()
        took = time.perf_counter() - began
        got = [interpreter.get_tensor(o["index"]).copy() for o in outs]
        # Told apart by shape: the heatmap has one channel.
        descs = next(g for g in got if g.shape[1] == 64)
        heat = next(g for g in got if g.shape[1] == 1)
        lite[name] = (descs, heat)
        td, th = (t.numpy() for t in ours[name])
        cos = (descs * td).sum(1)
        print(
            f"litert vs torch, {name}: descriptors max abs diff {np.abs(descs - td).max():.3g}, "
            f"cosine min {cos.min():.6f} mean {cos.mean():.6f}; heatmap max abs diff {np.abs(heat - th).max():.3g}; "
            f"{took * 1000:.0f} ms on the CPU"
        )

    def features(pair):
        descs, heat = pair
        points = keypoints(np.asarray(heat))
        return points, sample(np.asarray(descs), points)

    torch_feats = {n: features(tuple(t.numpy() for t in ours[n])) for n in images}
    lite_feats = {n: features(lite[n]) for n in images}
    for label, feats in (("torch", torch_feats), ("litert", lite_feats)):
        a, b = matches(feats["ref"], feats["query"])
        print(f"{label}: {len(feats['ref'][0])} and {len(feats['query'][0])} keypoints, {len(a)} mutual matches")
    same = (torch_feats["ref"][0].shape == lite_feats["ref"][0].shape) and bool(
        (torch_feats["ref"][0] == lite_feats["ref"][0]).all()
    )
    print("keypoints identical between torch and litert on ref:", same)
    for name in images:
        a = {tuple(p) for p in torch_feats[name][0].int().tolist()}
        b = {tuple(p) for p in lite_feats[name][0].int().tolist()}
        print(f"keypoints in common, {name}: {len(a & b)} of {len(a)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
