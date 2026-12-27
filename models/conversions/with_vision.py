"""Puts Gemma 4 E2B's vision and audio towers, which `mlx-lm convert` leaves out, beside its
quantized text model.

    python with_vision.py SOURCE CONVERTED OUT

SOURCE is the model as published, CONVERTED what `mlx-lm` made of it. OUT is CONVERTED with
SOURCE's vision tower, audio tower, and their projections to the decoder added to
`model.safetensors`, as they are: their names and 16-bit floats as published. The converted
`config.json` is given the source's `vision_config` and `audio_config`.
"""

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

source_dir, converted_dir, out_dir = map(Path, sys.argv[1:])
VISION = ("model.vision_tower.", "model.embed_vision.")
AUDIO = ("model.audio_tower.", "model.embed_audio.")
AUDIO_TENSOR_COUNT = 752
AUDIO_PARAM_COUNT = 307_184_384
AUDIO_EMBED_KEY = "model.embed_audio.embedding_projection.weight"
AUDIO_EMBED_SHAPE = (1536, 1536)

source = mx.load(str(source_dir / "model.safetensors"))
vision = {name: array for name, array in source.items() if name.startswith(VISION)}
audio = {name: array for name, array in source.items() if name.startswith(AUDIO)}
assert vision, "the source has no vision models"
assert len(audio) == AUDIO_TENSOR_COUNT, f"expected {AUDIO_TENSOR_COUNT} audio tensors, got {len(audio)}"
assert sum(a.size for a in audio.values()) == AUDIO_PARAM_COUNT, "unexpected audio parameter count"
assert all(a.dtype == mx.bfloat16 for a in audio.values()), "audio tensors must be bfloat16"
assert AUDIO_EMBED_KEY in audio, f"missing {AUDIO_EMBED_KEY}"
assert tuple(audio[AUDIO_EMBED_KEY].shape) == AUDIO_EMBED_SHAPE, (
    f"{AUDIO_EMBED_KEY}: expected {AUDIO_EMBED_SHAPE}, got {tuple(audio[AUDIO_EMBED_KEY].shape)}"
)
extra = {**vision, **audio}

out = mx.load(str(converted_dir / "model.safetensors"))
assert not out.keys() & extra.keys()
out.update(extra)

out_dir.mkdir(parents=True)
for f in converted_dir.iterdir():
    if f.name not in ("model.safetensors", "model.safetensors.index.json", "config.json"):
        shutil.copy(f, out_dir / f.name)
mx.save_safetensors(str(out_dir / "model.safetensors"), out, metadata={"format": "mlx"})
src_config = json.load(open(source_dir / "config.json"))
config = json.load(open(converted_dir / "config.json"))
config["vision_config"] = src_config["vision_config"]
config["audio_config"] = src_config["audio_config"]
json.dump(config, open(out_dir / "config.json", "w"), indent=4)
index = json.load(open(converted_dir / "model.safetensors.index.json"))
index["metadata"]["total_size"] += sum(array.nbytes for array in extra.values())
index["weight_map"] = {name: "model.safetensors" for name in sorted(out)}
json.dump(index, open(out_dir / "model.safetensors.index.json", "w"), indent=4)
