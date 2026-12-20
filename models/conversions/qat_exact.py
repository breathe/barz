"""Gemma 4's quantization-aware trained weights written as MLX's 4 bits with nothing lost.

Each group of 32 of the trained weights holds at most 16 values, on a grid whose step is the
group's largest magnitude over 8 or over 7. MLX's affine 4 bits hold such a grid exactly: the
step as the scale, the lowest level as the bias, each weight's level counted from it. `mlx-lm`
takes the scale from the group's range instead, and misses the grid wherever the group does
not reach both of its ends.

    python qat_exact.py SOURCE CONVERTED OUT

SOURCE is the trained weights (16-bit floats), CONVERTED what `mlx-lm convert` made of them in
groups of 32 at 4 bits: its every other tensor, its config and its files are kept; each of its
quantized matrices is written again from SOURCE. Every one is dequantized after and compared
with SOURCE, and a report of it written (exact.json). A group off the grid is rounded as
`mlx-lm` rounds it and counted: none is, of the 145 million in the weights of 2026-07. Some
weights do not come back bit for bit, a scale of a largest magnitude over 7, or a bias of
some levels of a step, being rounded to the 16 bits MLX keeps it in: by a tenth of a step
at most, which moves no measure.
"""

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

source_dir, converted_dir, out_dir = map(Path, sys.argv[1:])
BITS, GROUP = 4, 32
ROWS = 8192  # rows of a matrix at a time: the per-layer embedding is 4.7 GB


def exact(w):
    """`w` ([rows, columns], 16-bit floats) as packed levels, scales and biases, and the
    number of its groups that are off the grid."""
    rows, columns = w.shape
    g = w.astype(mx.float32).reshape(rows, columns // GROUP, GROUP)
    largest = mx.max(mx.abs(g), axis=-1, keepdims=True)
    largest = mx.where(largest == 0, 1.0, largest)
    chosen = None
    fits = mx.zeros(largest.shape, dtype=mx.bool_)
    for over in (8.0, 7.0):
        # The step as the bfloat16 scale will hold it, so the levels are counted in that.
        step = (largest / over).astype(mx.bfloat16).astype(mx.float32)
        z = g / step
        q = mx.round(z)
        span = mx.max(q, axis=-1, keepdims=True) - mx.min(q, axis=-1, keepdims=True)
        ok = (mx.max(mx.abs(z - q), axis=-1, keepdims=True) < 0.05) & (span <= 15)
        new = ok & ~fits
        chosen = step if chosen is None else mx.where(new, step, chosen)
        fits = fits | ok
    # Off the grid: as `mlx-lm` rounds, from the group's range.
    low, high = mx.min(g, axis=-1, keepdims=True), mx.max(g, axis=-1, keepdims=True)
    ranged = mx.maximum((high - low) / 15, 1e-12).astype(mx.bfloat16).astype(mx.float32)
    step = mx.where(fits, chosen, ranged)
    levels = mx.where(fits, mx.round(g / step), mx.round((g - low) / step))
    lowest = mx.where(fits, mx.min(levels, axis=-1, keepdims=True), 0.0)
    bias = mx.where(fits, lowest * step, low)
    counted = mx.clip(levels - lowest, 0, 15).astype(mx.uint32)
    # Eight levels to a word, the first in the lowest bits.
    counted = counted.reshape(rows, columns // 8, 8)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    packed = mx.sum(mx.left_shift(counted, shifts), axis=-1).astype(mx.uint32)
    scales = step.reshape(rows, -1).astype(mx.bfloat16)
    biases = bias.reshape(rows, -1).astype(mx.bfloat16)
    return packed, scales, biases, mx.sum(~fits).item()


def name_in_source(name):
    return "model.language_model." + name.removeprefix("language_model.model.")


source = mx.load(str(source_dir / "model.safetensors"))
converted = mx.load(str(converted_dir / "model.safetensors"))
out = dict(converted)
matrices = sorted(k[: -len(".scales")] for k in converted if k.endswith(".scales"))
off_grid = groups = differing = elements = 0
worst = 0.0
for base in matrices:
    w = source[name_in_source(base + ".weight")]
    parts = []
    for start in range(0, w.shape[0], ROWS):
        rows = w[start : start + ROWS]
        packed, scales, biases, off = exact(rows)
        back = mx.dequantize(packed, scales, biases, group_size=GROUP, bits=BITS)
        mx.eval(packed, scales, biases, back)
        error = mx.abs(back.astype(mx.float32) - rows.astype(mx.float32))
        step = mx.repeat(scales.astype(mx.float32), GROUP, axis=-1)
        worst = max(worst, mx.max(error / step).item())
        differing += mx.sum(back != rows).item()
        elements += rows.size
        off_grid += off
        groups += rows.size // GROUP
        parts.append((packed, scales, biases))
    out[base + ".weight"] = mx.concatenate([p[0] for p in parts])
    out[base + ".scales"] = mx.concatenate([p[1] for p in parts])
    out[base + ".biases"] = mx.concatenate([p[2] for p in parts])
    mx.eval(out[base + ".weight"], out[base + ".scales"], out[base + ".biases"])
    print(f"{base}: done", flush=True)

out_dir.mkdir(parents=True)
for f in converted_dir.iterdir():
    if f.name not in ("model.safetensors", "README.md"):
        shutil.copy(f, out_dir / f.name)
mx.save_safetensors(str(out_dir / "model.safetensors"), out, metadata={"format": "mlx"})
report = {
    "matrices": len(matrices),
    "groups": groups,
    "groups_off_grid": off_grid,
    "weights": elements,
    "weights_not_given_back_exactly": differing,
    "worst_error_in_steps": worst,
}
json.dump(report, open(out_dir / "exact.json", "w"), indent=1)
print(json.dumps(report))
