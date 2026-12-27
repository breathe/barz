"""Quantizes Gemma 4 12B (`gemma4_unified`) for barz on MLX in a pure offline build.

    python quantize_gemma4_unified.py SOURCE OUT BITS GROUP_SIZE

Reads Google's published `model.safetensors` from SOURCE and writes a single self-contained
`model.safetensors` into OUT:
- Every 2D text decoder weight matrix (`embed_tokens`, `self_attn.{q,k,v,o}_proj`,
  `mlp.{gate,up,down}_proj`) is affine-quantized with `mx.quantize(..., group_size, bits)`
  and stored under `language_model.model.<name>.{weight,scales,biases}` (matching `mlx-lm`'s
  layout that `barz_gen::models::gemma4::mlx::Gemma4Mlx` loads as `Weights::Stored`).
- All decoder norms and `layer_scalar` stay bfloat16 under `language_model.model.<name>`.
- All 10 vision embedder & projection tensors (`model.vision_embedder.*`, `model.embed_vision.*`)
  stay bfloat16 under their original published names.
- The audio projection tensor (`model.embed_audio.embedding_projection.weight`, `[3840, 640]`,
  4.9 MB) stays bfloat16 under its original published name.
"""

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)

source_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
bits = int(sys.argv[3])
group_size = int(sys.argv[4])

LM_PREFIX = "model.language_model."
OUT_LM_PREFIX = "language_model.model."
VISION_PREFIXES = ("model.vision_embedder.", "model.embed_vision.")
AUDIO_PREFIX = "model.embed_audio."
AUDIO_TENSOR = "model.embed_audio.embedding_projection.weight"
QUANT_SUFFIXES = (
    "embed_tokens.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

src = mx.load(str(source_dir / "model.safetensors"))
out = {}
quantized_count = 0
vision_count = 0
audio_count = 0

for name in sorted(src):
    if name.startswith(AUDIO_PREFIX):
        assert name == AUDIO_TENSOR, f"unexpected audio tensor name: {name}"
        arr = src[name]
        assert arr.shape == (3840, 640) and arr.dtype == mx.bfloat16, (
            f"unexpected audio tensor {name}: shape={arr.shape}, dtype={arr.dtype}"
        )
        out[name] = arr
        audio_count += 1
        continue
    if name.startswith(VISION_PREFIXES):
        out[name] = src[name]
        vision_count += 1
        continue
    if not name.startswith(LM_PREFIX):
        raise SystemExit(f"unexpected tensor name in Gemma 4 12B source: {name}")
    rel = name[len(LM_PREFIX) :]
    dst_name = OUT_LM_PREFIX + rel
    arr = src[name]
    if rel.endswith(QUANT_SUFFIXES):
        assert arr.ndim == 2 and arr.shape[-1] % group_size == 0, f"bad matrix {name} {arr.shape}"
        stem = dst_name[: -len(".weight")]
        w_q, scales, biases = mx.quantize(arr, group_size=group_size, bits=bits)
        mx.eval(w_q, scales, biases)
        out[f"{stem}.weight"] = w_q
        out[f"{stem}.scales"] = scales
        out[f"{stem}.biases"] = biases
        quantized_count += 1
    else:
        out[dst_name] = arr

assert quantized_count > 0, "no decoder matrices quantized"
assert vision_count == 10, f"expected 10 vision tensors, got {vision_count}"
assert audio_count == 1, f"expected 1 audio tensor, got {audio_count}"

out_dir.mkdir(parents=True, exist_ok=True)
for fname in (
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
):
    shutil.copy(source_dir / fname, out_dir / fname)

mx.save_safetensors(str(out_dir / "model.safetensors"), out, metadata={"format": "mlx"})

config = json.load(open(source_dir / "config.json", encoding="utf-8"))
config["quantization"] = {"group_size": group_size, "bits": bits}
json.dump(config, open(out_dir / "config.json", "w", encoding="utf-8"), indent=2)
print(
    f"quantized {quantized_count} decoder matrices ({bits}-bit, group_size={group_size}), "
    f"kept {vision_count} vision and {audio_count} audio tensors in bfloat16",
    flush=True,
)
