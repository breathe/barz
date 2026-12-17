"""Converts LiftFeat's network to LiteRT as one dense, fixed-shape function, and writes
PyTorch's own outputs for two real images beside it, for barz to compare against.

Usage: convert.py LIFTFEAT_SOURCE OUT_DIR

The network as published is dense: every cell of the H/8 x W/8 grid gets a descriptor, and
its attention runs over all cells. What varies in size (which pixels are keypoints, how
many, the descriptors read at them, the matches) is post-processing outside the network
(barz-track), so it stays outside the converted model.

  image float32[1, 3, H, W] in 0..1
    -> descriptors float32[1, 64, H/8, W/8], unit length per cell
    -> heatmap     float32[1, 1, H, W], the probability each pixel is a keypoint

OUT_DIR gets, for each of the source's two sample photographs (`ref`, `live`):
  liftfeat_480x640.tflite       the converted network
  <name>_input.f32              the image as the network takes it, little-endian float32
  <name>_torch_descriptors.f32  PyTorch's two outputs for it, the same layout
  <name>_torch_heatmap.f32

It fails when the rewritten network is not the published one exactly, in PyTorch.
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

H, W = 480, 640
# The source's sample photographs: two views of one building, on different days.
IMAGES = {"ref": "assert/ref.jpg", "live": "assert/query.jpg"}


def load_net(source: Path):
    # The published model file imports OpenCV at its top and uses it only in a self-test.
    sys.modules.setdefault("cv2", types.ModuleType("cv2"))
    sys.path.insert(0, str(source))
    from models.model import LiftFeatSPModel
    from utils.config import featureboost_config

    net = LiftFeatSPModel(featureboost_config).eval()
    state = torch.load(source / "weights/LiftFeat.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net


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


def main(source: Path, out: Path) -> None:
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    net = load_net(source)
    dense = Dense(net).eval()
    images = {name: load_image(source / path) for name, path in IMAGES.items()}
    with torch.no_grad():
        for name, image in images.items():
            theirs, ours = published(net, image), dense(image)
            for what, x, y in zip(("descriptors", "heatmap"), theirs, ours):
                differs = (x - y).abs().max().item()
                assert differs == 0.0, f"{name} {what}: the rewritten network differs from the published one by {differs}"
            image.numpy().astype("<f4").tofile(out / f"{name}_input.f32")
            ours[0].numpy().astype("<f4").tofile(out / f"{name}_torch_descriptors.f32")
            ours[1].numpy().astype("<f4").tofile(out / f"{name}_torch_heatmap.f32")

    import litert_torch

    litert_torch.convert(dense, (images["ref"],)).export(str(out / f"liftfeat_{H}x{W}.tflite"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
