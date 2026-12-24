# Float32 reference outputs for DINOv3 ViT-S/16 (facebook/dinov3-vits16-pretrain-lvd1689m),
# computed by Hugging Face transformers on the CPU in float32 with eager attention.
# Usage: hf_dinov3_reference.py MODEL_DIR IMAGES_DIR MODEL_JSON OUT
#
# For each publishable non-person sample image (coffee, tall, tiny) at (height, width) in
# [(224, 224), (512, 512), (480, 640)], and for a translated 480x640 crop pair (shift_a,
# shift_b) with an exact (dy=2, dx=3)-patch (32, 48)-pixel offset derived from coffee.png,
# writes:
# - images/{name}.png: the RGB PNG inputs (copied or cropped)
# - pixels/{name}_{h}x{w}.f32: NCHW float32 pixel_values from DINOv3ViTImageProcessor
# - hidden/{name}_{h}x{w}.f32: [1 + registers + Hp*Wp, 384] float32 last_hidden_state after
#   the final LayerNorm
# - index.json: pinned transformers/torch/torchvision/processor metadata, model revision &
#   file hashes, and case shapes.
import json
import os
import sys
import time

import numpy as np
import torch
import torchvision
import transformers
from PIL import Image

model_dir, images_dir, model_json_path, out = sys.argv[1:]
torch.manual_seed(0)
torch.set_grad_enabled(False)
for d in ("images", "pixels", "hidden"):
    os.makedirs(f"{out}/{d}", exist_ok=True)

processor = transformers.AutoImageProcessor.from_pretrained(model_dir)
start = time.monotonic()
model = transformers.AutoModel.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager", use_kernels=False
)
model.eval()
print(
    f"loaded {type(model).__name__} ({type(processor).__name__}) in {time.monotonic() - start:.1f} s",
    flush=True,
)

# Non-person publishable images from gemma4-vision-images.nix.
SAMPLE_NAMES = ["coffee", "tall", "tiny"]
SIZES = [(224, 224), (512, 512), (480, 640)]  # (height, width)

cases = []

def run_case(name: str, pil_img: Image.Image, h: int, w: int):
    rgb = pil_img.convert("RGB")
    inputs = processor(images=rgb, size={"height": h, "width": w}, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(dtype=torch.float32).contiguous()
    assert tuple(pixel_values.shape) == (1, 3, h, w), f"unexpected pixel_values shape {pixel_values.shape}"
    out_model = model(pixel_values=pixel_values)
    hidden = out_model.last_hidden_state.to(dtype=torch.float32).contiguous()
    hp, wp = h // model.config.patch_size, w // model.config.patch_size
    prefix = 1 + model.config.num_register_tokens
    expected_tokens = prefix + hp * wp
    assert tuple(hidden.shape) == (1, expected_tokens, model.config.hidden_size), (
        f"unexpected hidden shape {hidden.shape}"
    )

    pix_rel = f"pixels/{name}_{h}x{w}.f32"
    hid_rel = f"hidden/{name}_{h}x{w}.f32"
    pixel_values[0].numpy().astype("<f4").tofile(f"{out}/{pix_rel}")
    hidden[0].numpy().astype("<f4").tofile(f"{out}/{hid_rel}")
    cases.append(
        {
            "name": name,
            "image": f"images/{name}.png",
            "src_height": rgb.height,
            "src_width": rgb.width,
            "height": h,
            "width": w,
            "height_patches": hp,
            "width_patches": wp,
            "prefix_tokens": prefix,
            "hidden_size": model.config.hidden_size,
            "pixels": pix_rel,
            "hidden": hid_rel,
        }
    )


for name in SAMPLE_NAMES:
    img = Image.open(f"{images_dir}/{name}.png").convert("RGB")
    img.save(f"{out}/images/{name}.png", optimize=False)
    for h, w in SIZES:
        run_case(name, img, h, w)

# Translated 480x640 crop pair from coffee.png with exact (dy=2, dx=3)-patch offset
# (32, 48 pixels): upscale coffee once to 544x704 (width=704, height=544), then take two
# exact 480x640 crops so interior patches share identical pixels at an exact patch shift.
coffee = Image.open(f"{images_dir}/coffee.png").convert("RGB")
base_img = coffee.resize((704, 544), resample=Image.Resampling.BICUBIC)
shift_dy, shift_dx = 2, 3
py_off, px_off = shift_dy * model.config.patch_size, shift_dx * model.config.patch_size
shift_a = base_img.crop((0, 0, 640, 480))
shift_b = base_img.crop((px_off, py_off, px_off + 640, py_off + 480))
shift_a.save(f"{out}/images/shift_a.png", optimize=False)
shift_b.save(f"{out}/images/shift_b.png", optimize=False)
run_case("shift_a", shift_a, 480, 640)
run_case("shift_b", shift_b, 480, 640)

with open(model_json_path) as f:
    model_info = json.load(f)

index = {
    "model": model_info,
    "versions": {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "image_processor": type(processor).__name__,
        "image_backend": getattr(processor, "backend", "torchvision"),
        "attn_implementation": "eager",
    },
    "config": {
        "patch_size": model.config.patch_size,
        "hidden_size": model.config.hidden_size,
        "num_hidden_layers": model.config.num_hidden_layers,
        "num_attention_heads": model.config.num_attention_heads,
        "num_register_tokens": model.config.num_register_tokens,
        "rope_theta": model.config.rope_theta,
    },
    "shift_pair": {
        "a": "shift_a",
        "b": "shift_b",
        "height": 480,
        "width": 640,
        "dy_patches": shift_dy,
        "dx_patches": shift_dx,
    },
    "cases": cases,
}

with open(f"{out}/index.json", "w") as f:
    json.dump(index, f, indent=2)
    f.write("\n")
