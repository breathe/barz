"""Depth Anything V2 Small, PyTorch float32. Use pinned public photos and synthetic ramps."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

source, photos, out = map(Path, sys.argv[1:])
torch.set_num_threads(3)
model = AutoModelForDepthEstimation.from_pretrained(source, attn_implementation="eager", use_kernels=False).eval()
processor = AutoImageProcessor.from_pretrained(source)


def ramps(w, h):
    y, x = np.indices((h, w))
    disk = (x-w//2)**2 + (y-h//2)**2 < h*h//10
    return np.stack([255*x//w, 255*y//h, 255*disk], -1).astype(np.uint8)


def photo(name):
    return np.asarray(Image.open(photos / (name + ".png")).convert("RGB"))


@torch.inference_mode()
def reference(name, rgb, h, w):
    folder = out / name
    folder.mkdir()
    rgb.tofile(folder / "rgb")
    x = torch.tensor(rgb).permute(2, 0, 1)[None].float()/255
    x = torch.nn.functional.interpolate(x, (h, w), mode="bilinear", align_corners=False, antialias=True)
    x = (x - torch.tensor(processor.image_mean)[None,:,None,None])/torch.tensor(processor.image_std)[None,:,None,None]
    x.numpy().astype("<f4").tofile(folder / "input")
    hooks = []

    def dump(key, data):
        assert torch.isfinite(data).all()
        data.contiguous().numpy().astype("<f4").tofile(folder / key)

    if name == "wide":
        def stages(_, args, output):
            for i, layer in enumerate(output.feature_maps):
                dump(f"stage{i}", layer[:, 1:, :])

        hooks.append(model.backbone.register_forward_hook(stages))
        hooks.append(model.backbone.embeddings.register_forward_hook(lambda m, a, y: dump("positions", y)))
        for i, layer in enumerate(model.neck.fusion_stage.layers):
            hooks.append(layer.register_forward_hook(lambda m, a, y, i=i: dump(f"fusion{i}", y.permute(0,2,3,1))))
    depth = model(pixel_values=x).predicted_depth
    dump("depth", depth)
    for hook in hooks:
        hook.remove()
    if name == "large":
        def full_frame(grid):
            return torch.nn.functional.interpolate(
                grid[:, None], rgb.shape[:2], mode="bilinear", align_corners=True
            )

        dump("predict", full_frame(depth))
        official = processor(images=Image.fromarray(rgb), return_tensors="pt").pixel_values
        print("Official grid", official.shape, flush=True)
        dump("official", full_frame(model(pixel_values=official).predicted_depth))


reference("disk", ramps(518,392),392,518)
reference("wide", ramps(630,350),350,630)
reference("coffee", photo("coffee"),420,630)
reference("rocket", photo("tall"),476,126)
# A tiled photograph exercises large downsampling without inventing detail by upscaling.
reference("large", np.tile(photo("coffee"), (3,4,1))[:1080,:1920],350,630)
