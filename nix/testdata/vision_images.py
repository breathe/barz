# barz's test images for Gemma 4's image input, written as PNG so every reader decodes the
# same pixels (a JPEG's decoding differs between decoders). Run by gemma4-vision-images.nix;
# usage: vision_images.py SKIMAGE_DATA_DIR OUT
#
# Each image is a scikit-image sample (public domain or CC0, as its docstring in
# skimage/data/_fetchers.py states), a crop of one, or drawn here from a formula.
import hashlib
import json
import sys

import numpy as np
from PIL import Image

data, out = sys.argv[1:]

# The samples' bytes, so that another scikit-image in nixpkgs cannot change the images
# unnoticed.
SHA256 = {
    "coffee.png": "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
    "text.png": "bd84aa3a6e3c9887850d45d606c96b2e59433fbef50338570b63c319e668e6d1",
    "astronaut.png": "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    "rocket.jpg": "c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c",
}


def sample(name):
    path = f"{data}/{name}"
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != SHA256[name]:
        sys.exit(f"{name}: sha256 {digest}, expected {SHA256[name]}")
    return Image.open(path)


images = []


def save(name, image, source, licence, why):
    image.save(f"{out}/{name}.png", optimize=False)
    images.append(
        {
            "name": name,
            "file": f"{name}.png",
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "source": source,
            "licence": licence,
            "why": why,
        }
    )


save(
    "coffee",
    sample("coffee.png"),
    "scikit-image data/coffee.png (Rachel Michetti, courtesy of Pikolo Espresso Bar)",
    "CC0",
    "a natural photo, 3:2",
)
save(
    "text",
    sample("text.png"),
    "scikit-image data/text.png (Wikipedia, File:Corner.png)",
    "public domain",
    "printed text; a grayscale (L) image, made RGB by the processor",
)
save(
    "wide",
    sample("astronaut.png").crop((0, 200, 512, 296)),
    "scikit-image data/astronaut.png (NASA, Eileen Collins), rows 200-295",
    "public domain",
    "wide, 16:3",
)
# rocket.jpg decoded once, by this PIL, and cropped to the rocket's column.
save(
    "tall",
    sample("rocket.jpg").convert("RGB").crop((250, 0, 370, 427)),
    "scikit-image data/rocket.jpg (SpaceX, DSCOVR launch), columns 250-369",
    "public domain",
    "tall, about 1:3.6",
)

# Drawn: smooth ramps with a checker, so a resize's filter shows.
def drawn(width, height):
    y, x = np.mgrid[0:height, 0:width]
    r = (x * 255 // max(width - 1, 1)).astype(np.uint8)
    g = (y * 255 // max(height - 1, 1)).astype(np.uint8)
    b = np.where((x // 4 + y // 4) % 2 == 0, 230, 25).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), "RGB")


save("tiny", drawn(20, 14), "drawn (vision_images.py)", "public domain", "smaller than one patch: upscaled")
save(
    "strip",
    drawn(1000, 10),
    "drawn (vision_images.py)",
    "public domain",
    "100:1; at 70 soft tokens its height rounds to 0, the resize's edge case",
)

json.dump(images, open(f"{out}/images.json", "w"), indent=1)
