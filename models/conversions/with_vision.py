"""Puts Gemma 4's vision models, which `mlx-lm convert` leaves out, beside its text model.

    python with_vision.py SOURCE CONVERTED OUT

SOURCE is the model as published, CONVERTED what `mlx-lm` made of it. OUT is CONVERTED with
SOURCE's vision tower and its projection to the decoder added to `model.safetensors`, as
they are: their names and 16-bit floats as published. The converted `config.json` has no
settings of them either, and is given the source's.
"""

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

source_dir, converted_dir, out_dir = map(Path, sys.argv[1:])
VISION = ("model.vision_tower.", "model.embed_vision.")

source = mx.load(str(source_dir / "model.safetensors"))
vision = {name: array for name, array in source.items() if name.startswith(VISION)}
assert vision, "the source has no vision models"
out = mx.load(str(converted_dir / "model.safetensors"))
assert not out.keys() & vision.keys()
out.update(vision)

out_dir.mkdir(parents=True)
for f in converted_dir.iterdir():
    if f.name not in ("model.safetensors", "model.safetensors.index.json", "config.json"):
        shutil.copy(f, out_dir / f.name)
mx.save_safetensors(str(out_dir / "model.safetensors"), out, metadata={"format": "mlx"})
config = json.load(open(converted_dir / "config.json"))
config["vision_config"] = json.load(open(source_dir / "config.json"))["vision_config"]
json.dump(config, open(out_dir / "config.json", "w"), indent=4)
index = json.load(open(converted_dir / "model.safetensors.index.json"))
index["metadata"]["total_size"] += sum(array.nbytes for array in vision.values())
index["weight_map"] = {name: "model.safetensors" for name in sorted(out)}
json.dump(index, open(out_dir / "model.safetensors.index.json", "w"), indent=4)
