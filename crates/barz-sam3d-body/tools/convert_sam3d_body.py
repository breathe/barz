#!/usr/bin/env python3
"""Convert a user-supplied local `facebook/sam-3d-body-dinov3` PyTorch checkpoint
(`model.ckpt` + `model_config.yaml`, SAM License) into `config.json` + `model.safetensors`
for `barz-sam3d-body` on macOS MLX.

Provenance & boundaries:
- Weights (`facebook/sam-3d-body-dinov3`) are governed by Meta's SAM License and are NEVER
  committed to Git, packaged in Nix, or uploaded to any shared cache.
- This converter drops `assets/mhr_model.pt` (TorchScript) and face tables; at runtime
  `barz-sam3d-body` evaluates official Apache-2.0 `facebookresearch/MHR` (`v1.2.2`) per-LOD
  `.npz` assets directly through pure-Rust `barz-body`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src-dir",
        type=Path,
        required=True,
        help="Local directory containing model.ckpt and model_config.yaml",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Local output directory for config.json and model.safetensors",
    )
    args = ap.parse_args()

    cfg_path = args.src_dir / "model_config.yaml"
    ckpt_path = args.src_dir / "model.ckpt"
    if not cfg_path.is_file() or not ckpt_path.is_file():
        raise FileNotFoundError(f"expected model_config.yaml and model.ckpt in {args.src_dir}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    # Infer exact DINOv3 backbone dimensions from checkpoint weights.
    patch_w = sd["backbone.encoder.patch_embed.proj.weight"]
    embed_dim = int(patch_w.shape[0])
    patch_size = int(patch_w.shape[2])
    n_blocks = (
        max(int(k.split(".")[3]) for k in sd if k.startswith("backbone.encoder.blocks.")) + 1
    )
    storage_tokens = int(sd["backbone.encoder.storage_tokens"].shape[1])
    periods_len = int(sd["backbone.encoder.rope_embed.periods"].shape[0])
    head_dim = periods_len * 4
    backbone_heads = embed_dim // head_dim
    backbone_mlp_hidden = int(sd["backbone.encoder.blocks.0.mlp.w1.weight"].shape[0])

    model_cfg = raw_cfg["MODEL"]
    dec_cfg = model_cfg["DECODER"]
    out_cfg = {
        "architecture": "sam_3d_body",
        "image_size": [int(x) for x in model_cfg["IMAGE_SIZE"]],
        "image_mean": [float(x) for x in model_cfg["IMAGE_MEAN"]],
        "image_std": [float(x) for x in model_cfg["IMAGE_STD"]],
        "backbone": {
            "type": str(model_cfg["BACKBONE"]["TYPE"]),
            "embed_dim": embed_dim,
            "patch_size": patch_size,
            "depth": n_blocks,
            "num_heads": backbone_heads,
            "mlp_hidden_dim": backbone_mlp_hidden,
            "num_storage_tokens": storage_tokens,
            "layer_norm_eps": 1e-5,
        },
        "decoder": {
            "dim": int(dec_cfg["DIM"]),
            "depth": int(dec_cfg["DEPTH"]),
            "heads": int(dec_cfg["HEADS"]),
            "head_dim": int(dec_cfg["DIM_HEAD"]),
            "mlp_dim": int(dec_cfg["MLP_DIM"]),
            "layer_norm_eps": 1e-6,
            "repeat_pe": bool(dec_cfg.get("REPEAT_PE", True)),
            "use_intrin_center": bool(dec_cfg.get("USE_INTRIN_CENTER", True)),
            "do_interm_preds": bool(dec_cfg.get("DO_INTERM_PREDS", True)),
            "do_hand_detect_tokens": bool(dec_cfg.get("DO_HAND_DETECT_TOKENS", True)),
            "do_keypoint_tokens": bool(dec_cfg.get("DO_KEYPOINT_TOKENS", True)),
            "do_keypoint3d_tokens": bool(dec_cfg.get("DO_KEYPOINT3D_TOKENS", True)),
        },
        "prompt_encoder": {
            "num_body_joints": 70,
            "mask_embed_type": str(model_cfg["PROMPT_ENCODER"].get("MASK_EMBED_TYPE", "v2")),
        },
        "camera_head": {
            "default_scale_factor_body": 1.0,
            "default_scale_factor_hand": float(
                model_cfg["CAMERA_HEAD"].get("DEFAULT_SCALE_FACTOR_HAND", 10.0)
            ),
        },
        "enable_body": bool(model_cfg.get("ENABLE_BODY", True)),
        "enable_hand": bool(model_cfg.get("ENABLE_HAND", True)),
    }

    shared_head_buffers = {
        "hand_pose_mean",
        "joint_rotation",
        "keypoint_mapping",
        "scale_comps",
        "scale_mean",
    }

    tensors: dict[str, torch.Tensor] = {}
    for k, v in sorted(sd.items()):
        # Pre-apply qkv.bias_mask and skip the mask buffer itself.
        if k.endswith(".attn.qkv.bias_mask"):
            continue
        if k.endswith(".attn.qkv.bias"):
            mask_k = k + "_mask"
            if mask_k in sd:
                v = v * sd[mask_k].to(v.dtype)
        # Skip faces buffers (read directly from Apache-2.0 MHR lod<N>.npz).
        if k in ("head_pose.faces", "head_pose_hand.faces"):
            continue
        # Deduplicate buffers shared identically between head_pose and head_pose_hand.
        if k.startswith("head_pose_hand."):
            suffix = k[len("head_pose_hand.") :]
            if suffix in shared_head_buffers and f"head_pose.{suffix}" in sd:
                assert torch.equal(v, sd[f"head_pose.{suffix}"]), (
                    f"expected {k} to equal head_pose.{suffix}"
                )
                continue
        # Keep only the 70 MHR keypoints used by SAM 3D Body (drops unused 238 rows).
        if k == "head_pose.keypoint_mapping":
            v = v[:70]
        # Keep int64 index buffers as int32 for compact MLX/CPU loading.
        if v.dtype == torch.int64:
            v = v.to(torch.int32)
        tensors[k] = v.contiguous().clone()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2)
    out_st = args.out_dir / "model.safetensors"
    save_file(tensors, str(out_st))
    print(
        f"converted {len(tensors)} tensors -> {out_st} "
        f"({out_st.stat().st_size / (1024 * 1024):.1f} MiB)"
    )


if __name__ == "__main__":
    main()
