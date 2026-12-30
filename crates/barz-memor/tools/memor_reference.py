#!/usr/bin/env python3
"""Generate local exact_eager reference outputs for Memor Stage 1 (2 and 4 views).

Runs the pinned upstream `facebookresearch/memor` (`035ac739`) `exact_eager` backend
against user-supplied local `facebook/memor` weights (`config.json` + `model.safetensors`)
on deterministic synthetic multi-view RGB images, saving reference tensors locally for
`examples/memor_check.rs`.

Noncommercial research only (FAIR Noncommercial Research License v1 + FAIR AUP).
Keep all checkpoints and generated reference outputs strictly local outside Git/Nix/caches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


def make_synthetic_views(num_views: int, height: int, width: int, seed: int) -> torch.Tensor:
    """Deterministic smooth + textured multi-view RGB images in [0, 1], shape (V, 3, H, W)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    views = []
    for v in range(num_views):
        shift_x = 0.12 * v
        shift_y = -0.05 * v
        r = 0.5 + 0.35 * np.sin(3.0 * (xx + shift_x) + 1.5 * yy)
        g = 0.5 + 0.35 * np.cos(2.5 * (yy + shift_y) - 2.0 * xx)
        b = 0.5 + 0.35 * np.sin(4.0 * (xx + shift_x) * (yy + shift_y) + 0.4 * v)
        noise = rng.uniform(-0.08, 0.08, size=(3, height, width)).astype(np.float32)
        img = np.clip(np.stack([r, g, b], axis=0) + noise, 0.0, 1.0).astype(np.float32)
        views.append(img)
    return torch.from_numpy(np.stack(views, axis=0))


def check_finite(name: str, t: torch.Tensor) -> None:
    if not bool(torch.isfinite(t).all().item()):
        raise RuntimeError(f"Non-finite values in reference tensor {name} (shape={tuple(t.shape)})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Memor Stage 1 exact_eager reference.")
    parser.add_argument("--memor-src", type=Path, required=True, help="Local facebookresearch/memor repo")
    parser.add_argument("--model-dir", type=Path, required=True, help="Local facebook/memor directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Local output directory")
    parser.add_argument("--dtype", choices=["bf16", "f32"], default="bf16")
    parser.add_argument("--device", default="cpu", help="PyTorch device (cpu or mps)")
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()

    sys.path.insert(0, str(args.memor_src.resolve()))
    from memor.decoders.geometry import GeometryDecoder
    from memor.models.memor import Memor

    compute_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    device = torch.device(args.device)
    model_dir = args.model_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Memor backbone from {model_dir} (device={device}, dtype={args.dtype})...", flush=True)
    model = Memor.from_checkpoint(
        model_dir,
        device=device,
        backend="exact_eager",
        compute_dtype=compute_dtype,
        fold_weights=False,
        store_weights_in_compute_dtype=(compute_dtype == torch.bfloat16),
    )

    print("Loading GeometryDecoder (dpt / mogev2_conv)...", flush=True)
    geom_dpt = GeometryDecoder.from_checkpoint(
        model_dir,
        pointmap_head="dpt",
        device=device,
        backend="exact_eager",
        compute_dtype=compute_dtype,
        fold_weights=False,
        store_weights_in_compute_dtype=(compute_dtype == torch.bfloat16),
    )

    print("Loading GeometryDecoder (linear)...", flush=True)
    geom_lin = GeometryDecoder.from_checkpoint(
        model_dir,
        pointmap_head="linear",
        device=device,
        backend="exact_eager",
        compute_dtype=compute_dtype,
        fold_weights=False,
        store_weights_in_compute_dtype=(compute_dtype == torch.bfloat16),
    )

    images_4 = make_synthetic_views(4, args.height, args.width, args.seed)
    images_2 = images_4[:2].clone()

    tensors: dict[str, torch.Tensor] = {
        "images_4": images_4.contiguous().cpu().float(),
    }

    with torch.no_grad():
        # 1. Encoder standalone check on 2 views.
        print("Running encoder on 2 views...", flush=True)
        enc_patches_2, enc_cls_2 = model.encode_views(images_2, compute_dtype=compute_dtype)
        tensors["v2_enc_patches_nhwc"] = enc_patches_2.permute(0, 2, 3, 1).contiguous().cpu().float()
        tensors["v2_enc_cls"] = enc_cls_2.contiguous().cpu().float()

        # 2. 2-view offline bidirectional SceneMemory + DPT & Linear geometry.
        print("Running 2-view offline exact_eager...", flush=True)
        with model.build_memory(
            images_2,
            backend="exact_eager",
            routing="dense",
            compute_dtype=compute_dtype,
        ) as mem2:
            emb2 = mem2.memory_tokens_slice(0, mem2.total_memory_tokens).cpu().float()
            dpt2 = geom_dpt.decode(mem2, metric=True, relative_to_first_view=True)
            lin2 = geom_lin.decode(mem2, metric=True, relative_to_first_view=True)
            tensors["v2_off_embeddings"] = emb2.contiguous()
            tensors["v2_off_scale"] = dpt2.scale.reshape(1).cpu().float().contiguous()
            tensors["v2_off_c2w"] = dpt2.camera_to_world.cpu().float().contiguous()
            tensors["v2_off_dpt_local"] = dpt2.local_points.cpu().float().contiguous()
            tensors["v2_off_dpt_world"] = dpt2.points.cpu().float().contiguous()
            tensors["v2_off_lin_local"] = lin2.local_points.cpu().float().contiguous()
            tensors["v2_off_lin_world"] = lin2.points.cpu().float().contiguous()

            # 3. 4-view ONLINE causal extension: extend mem2 with views [2:4]!
            print("Running 4-view online exact_eager (build 2 + extend 2)...", flush=True)
            mem2.extend(images_4[2:4])
            emb4_on = mem2.memory_tokens_slice(0, mem2.total_memory_tokens).cpu().float()
            dpt4_on = geom_dpt.decode(mem2, metric=True, relative_to_first_view=True)
            lin4_on = geom_lin.decode(mem2, metric=True, relative_to_first_view=True)
            tensors["v4_on_embeddings"] = emb4_on.contiguous()
            tensors["v4_on_scale"] = dpt4_on.scale.reshape(1).cpu().float().contiguous()
            tensors["v4_on_c2w"] = dpt4_on.camera_to_world.cpu().float().contiguous()
            tensors["v4_on_dpt_local"] = dpt4_on.local_points.cpu().float().contiguous()
            tensors["v4_on_dpt_world"] = dpt4_on.points.cpu().float().contiguous()
            tensors["v4_on_lin_local"] = lin4_on.local_points.cpu().float().contiguous()
            tensors["v4_on_lin_world"] = lin4_on.points.cpu().float().contiguous()

        # 4. 4-view OFFLINE bidirectional SceneMemory + DPT & Linear geometry.
        print("Running 4-view offline exact_eager...", flush=True)
        with model.build_memory(
            images_4,
            backend="exact_eager",
            routing="dense",
            compute_dtype=compute_dtype,
        ) as mem4:
            emb4_off = mem4.memory_tokens_slice(0, mem4.total_memory_tokens).cpu().float()
            dpt4_off = geom_dpt.decode(mem4, metric=True, relative_to_first_view=True)
            lin4_off = geom_lin.decode(mem4, metric=True, relative_to_first_view=True)
            tensors["v4_off_embeddings"] = emb4_off.contiguous()
            tensors["v4_off_scale"] = dpt4_off.scale.reshape(1).cpu().float().contiguous()
            tensors["v4_off_c2w"] = dpt4_off.camera_to_world.cpu().float().contiguous()
            tensors["v4_off_dpt_local"] = dpt4_off.local_points.cpu().float().contiguous()
            tensors["v4_off_dpt_world"] = dpt4_off.points.cpu().float().contiguous()
            tensors["v4_off_lin_local"] = lin4_off.local_points.cpu().float().contiguous()
            tensors["v4_off_lin_world"] = lin4_off.points.cpu().float().contiguous()

    for name, t in tensors.items():
        check_finite(name, t)

    out_path = args.out_dir / f"reference_{args.dtype}_{args.height}x{args.width}.safetensors"
    save_file(tensors, str(out_path))

    meta = {
        "dtype": args.dtype,
        "device": str(device),
        "height": args.height,
        "width": args.width,
        "seed": args.seed,
        "config_sha256": sha256_file(model_dir / "config.json"),
        "scales": {
            "v2_off": float(tensors["v2_off_scale"].item()),
            "v4_off": float(tensors["v4_off_scale"].item()),
            "v4_on": float(tensors["v4_on_scale"].item()),
        },
        "reference_file": out_path.name,
    }
    meta_path = args.out_dir / f"meta_{args.dtype}_{args.height}x{args.width}.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {len(tensors)} finite reference tensors to {out_path}", flush=True)
    print(f"Reference scales: {meta['scales']}", flush=True)


if __name__ == "__main__":
    main()
