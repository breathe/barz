#!/usr/bin/env python3
"""Generate FP32 CPU reference tensors from pinned `facebookresearch/dinov3`
(`dinov3_vitl16_dinotxt_tet1280d20h24l`) using local user-supplied weights.

Records separate upstream outputs so `barz-dinotxt` can verify:
  - CLIP BPE tokenization (ASCII, Unicode, HTML/whitespace, >77 truncation),
  - ViT-L/16 backbone CLS/register/patch outputs on square (224x224) and
    non-square (224x336) grids,
  - VisionHead global (2048-d) and dense aligned patch (1024-d) embeddings,
  - TextTower raw (2048-d), L2-normalized global (2048-d), and L2-normalized
    patch-aligned second half (`[:, 1024:2048]`) embeddings,
  - `logit_scale.exp()` and upstream `DINOTxt.get_logits` (global logits),
  - Upstream `dinotxt_segmentation_inference.ipynb` `predict_whole` dense
    patch cosine similarity (`normalize(head_patches) @ normalize(text[:, 1024:2048])^T`),
    explicitly distinct from `global_logits`.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def load_hf_vitl16_into_dinov3(backbone: torch.nn.Module, hf_safetensors: Path) -> None:
    """Map Hugging Face `DINOv3ViTModel` safetensors weights onto `dinov3_vitl16`."""
    meta_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(hf_safetensors), framework="pt", device="cpu") as f:
        def t(name: str) -> torch.Tensor:
            return f.get_tensor(name).to(dtype=torch.float32).contiguous()

        meta_sd["cls_token"] = t("embeddings.cls_token")
        meta_sd["storage_tokens"] = t("embeddings.register_tokens")
        meta_sd["mask_token"] = t("embeddings.mask_token").reshape(1, -1)
        meta_sd["patch_embed.proj.weight"] = t("embeddings.patch_embeddings.weight")
        meta_sd["patch_embed.proj.bias"] = t("embeddings.patch_embeddings.bias")
        meta_sd["norm.weight"] = t("norm.weight")
        meta_sd["norm.bias"] = t("norm.bias")

        n_layers = len(backbone.blocks)
        for i in range(n_layers):
            src = f"layer.{i}"
            dst = f"blocks.{i}"
            meta_sd[f"{dst}.norm1.weight"] = t(f"{src}.norm1.weight")
            meta_sd[f"{dst}.norm1.bias"] = t(f"{src}.norm1.bias")
            qw = t(f"{src}.attention.q_proj.weight")
            kw = t(f"{src}.attention.k_proj.weight")
            vw = t(f"{src}.attention.v_proj.weight")
            meta_sd[f"{dst}.attn.qkv.weight"] = torch.cat([qw, kw, vw], dim=0)
            qb = t(f"{src}.attention.q_proj.bias")
            kb = torch.zeros_like(qb)
            vb = t(f"{src}.attention.v_proj.bias")
            meta_sd[f"{dst}.attn.qkv.bias"] = torch.cat([qb, kb, vb], dim=0)
            meta_sd[f"{dst}.attn.proj.weight"] = t(f"{src}.attention.o_proj.weight")
            meta_sd[f"{dst}.attn.proj.bias"] = t(f"{src}.attention.o_proj.bias")
            meta_sd[f"{dst}.ls1.gamma"] = t(f"{src}.layer_scale1.lambda1")
            meta_sd[f"{dst}.norm2.weight"] = t(f"{src}.norm2.weight")
            meta_sd[f"{dst}.norm2.bias"] = t(f"{src}.norm2.bias")
            meta_sd[f"{dst}.mlp.fc1.weight"] = t(f"{src}.mlp.up_proj.weight")
            meta_sd[f"{dst}.mlp.fc1.bias"] = t(f"{src}.mlp.up_proj.bias")
            meta_sd[f"{dst}.mlp.fc2.weight"] = t(f"{src}.mlp.down_proj.weight")
            meta_sd[f"{dst}.mlp.fc2.bias"] = t(f"{src}.mlp.down_proj.bias")
            meta_sd[f"{dst}.ls2.gamma"] = t(f"{src}.layer_scale2.lambda1")

    missing, unexpected = backbone.load_state_dict(meta_sd, strict=False)
    # Only RoPE period buffer and qkv.bias_mask buffers are not stored in HF safetensors.
    bad_missing = [k for k in missing if not (k.endswith("rope_embed.periods") or k.endswith("attn.qkv.bias_mask"))]
    if bad_missing or unexpected:
        raise RuntimeError(f"backbone load mismatch: missing={bad_missing}, unexpected={unexpected}")


def make_synthetic_rgb(height: int, width: int, seed: int) -> np.ndarray:
    """Deterministic structured RGB image (`[H, W, 3]`, uint8) with spatial gradients & shapes."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    phase = float(seed) * 0.7
    r = 0.5 + 0.35 * np.sin(2.0 * np.pi * (xx * 2.0 + phase)) * np.cos(np.pi * yy)
    g = 0.45 + 0.35 * np.cos(2.0 * np.pi * (yy * 1.5 - phase))
    b = 0.5 + 0.4 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.14).astype(np.float32) - 0.2 * xx
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def normalize_rgb(rgb_u8: np.ndarray) -> torch.Tensor:
    """Rescale by 1/255 and apply ImageNet mean/std normalization (no resize)."""
    x = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dinov3-src", type=Path, required=True)
    ap.add_argument("--backbone-dir", type=Path, required=True)
    ap.add_argument("--dinotxt-pth", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.dinov3_src))
    used_real_ftfy = True
    try:
        import ftfy  # noqa: F401
    except ImportError:
        used_real_ftfy = False
        m = types.ModuleType("ftfy")
        m.fix_text = lambda s: unicodedata.normalize("NFC", s)
        sys.modules["ftfy"] = m

    from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l

    model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(
        pretrained=False,
        bpe_path_or_url=str(args.vocab),
    )
    load_hf_vitl16_into_dinov3(model.visual_model.backbone, args.backbone_dir / "model.safetensors")
    dt_sd = torch.load(str(args.dinotxt_pth), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(dt_sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith("visual_model.backbone.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"dinotxt load mismatch: missing={bad_missing}, unexpected={unexpected}")
    model.eval()
    model.to(dtype=torch.float32)

    prompts = [
        "a photo of a red circle on a blue background",
        "a desert stage with bright spotlights",
        "café naïve résumé — 東京 🌵 123!",
        "don't you're we've I'm he'll she'd rock &amp; roll   tabs\tand\nnewlines",
        " ".join([f"token{i}" for i in range(95)]),  # >77 tokens -> tests truncation + final EOT
    ]

    with torch.inference_mode():
        tokens = tokenizer.tokenize(prompts, context_length=77)
        text_raw_2048 = model.encode_text(tokens, normalize=False)
        text_norm_2048 = model.encode_text(tokens, normalize=True)
        text_patch_half_raw = text_raw_2048[:, text_raw_2048.shape[1] // 2 :]
        text_patch_half_norm = F.normalize(text_patch_half_raw, p=2, dim=-1)
        logit_scale = model.logit_scale.detach().clone()

        tensors: dict[str, torch.Tensor] = {
            "prompt_tokens": tokens.to(dtype=torch.int32).contiguous(),
            "text_raw_2048": text_raw_2048.contiguous(),
            "text_norm_2048": text_norm_2048.contiguous(),
            "text_patch_half_norm_1024": text_patch_half_norm.contiguous(),
            "logit_scale": logit_scale.contiguous(),
        }

        cases = [
            ("sq224", 224, 224, 1),
            ("rect224x336", 224, 336, 2),
        ]
        for name, h, w, seed in cases:
            rgb_u8 = make_synthetic_rgb(h, w, seed)
            x = normalize_rgb(rgb_u8)
            cls_bb, patch_bb, reg_bb = model.visual_model.get_backbone_features(x)
            img_global_raw, head_patches, _ = model.encode_image_with_patch_tokens(x, normalize=False)
            img_global_norm = F.normalize(img_global_raw, p=2, dim=-1)
            global_logits, _ = model.get_logits(x, tokens)

            # Match upstream `dinotxt_segmentation_inference.ipynb::predict_whole`:
            # raw cosine similarity between L2-normalized head patch tokens and L2-normalized
            # second half of text embeddings (no `logit_scale`).
            hp, wp = h // 16, w // 16
            head_patches_grid = head_patches.reshape(hp, wp, -1)
            head_patches_norm = F.normalize(head_patches_grid, p=2, dim=-1)
            patch_cosine = torch.einsum("cd,hwd->chw", text_patch_half_norm, head_patches_norm)

            tensors[f"{name}.rgb_u8"] = torch.from_numpy(rgb_u8).contiguous()
            tensors[f"{name}.backbone_cls"] = cls_bb.squeeze(0).contiguous()
            tensors[f"{name}.backbone_reg"] = reg_bb.squeeze(0).contiguous()
            tensors[f"{name}.backbone_patches"] = patch_bb.squeeze(0).contiguous()
            tensors[f"{name}.image_global_raw_2048"] = img_global_raw.squeeze(0).contiguous()
            tensors[f"{name}.image_global_norm_2048"] = img_global_norm.squeeze(0).contiguous()
            tensors[f"{name}.head_patches_raw_1024"] = head_patches_grid.contiguous()
            tensors[f"{name}.head_patches_norm_1024"] = head_patches_norm.contiguous()
            tensors[f"{name}.global_logits"] = global_logits.squeeze(0).contiguous()
            tensors[f"{name}.patch_cosine"] = patch_cosine.contiguous()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out_dir / "reference.safetensors"))
    meta = {
        "used_real_ftfy": used_real_ftfy,
        "prompts": prompts,
        "cases": [{"name": n, "height": h, "width": w, "seed": s} for n, h, w, s in cases],
        "logit_scale_exp": float(logit_scale.exp().item()),
    }
    (args.out_dir / "reference_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote FP32 reference ({len(tensors)} tensors, used_real_ftfy={used_real_ftfy}) to {args.out_dir}")
    print(f"  logit_scale.exp() = {meta['logit_scale_exp']:.6f}")
    print(f"  sq224 global_logits = {[round(v, 4) for v in tensors['sq224.global_logits'].tolist()]}")
    print(f"  rect224x336 global_logits = {[round(v, 4) for v in tensors['rect224x336.global_logits'].tolist()]}")


if __name__ == "__main__":
    main()
