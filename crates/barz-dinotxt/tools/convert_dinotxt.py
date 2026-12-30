#!/usr/bin/env python3
"""Convert user-supplied local DINOv3 ViT-L/16 + dino.txt checkpoints into a
single local `config.json` + `model.safetensors` bundle for `barz-dinotxt`.

Inputs are strictly local and authorized by the user:
  - `--backbone-dir`: local Hugging Face `facebook/dinov3-vitl16-pretrain-lvd1689m`
    directory containing `config.json`, `preprocessor_config.json`, and `model.safetensors`.
  - `--dinotxt-pth`: local `dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`.
  - `--vocab` (optional): local `bpe_simple_vocab_16e6.txt.gz` copied into `--out-dir`.
  - `--out-dir`: output directory for `config.json` and `model.safetensors`.

Outputs stay local; never commit converted weights or vocabulary files to Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone-dir", type=Path, required=True)
    ap.add_argument("--dinotxt-pth", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    bb_cfg_path = args.backbone_dir / "config.json"
    bb_pre_path = args.backbone_dir / "preprocessor_config.json"
    bb_st_path = args.backbone_dir / "model.safetensors"
    if not bb_cfg_path.is_file() or not bb_st_path.is_file():
        raise SystemExit(f"backbone-dir missing config.json or model.safetensors: {args.backbone_dir}")
    if not args.dinotxt_pth.is_file():
        raise SystemExit(f"missing dinotxt checkpoint: {args.dinotxt_pth}")

    bb_cfg = json.loads(bb_cfg_path.read_text())
    if bb_cfg.get("model_type") != "dinov3_vit":
        raise SystemExit(f"unsupported backbone model_type: {bb_cfg.get('model_type')}")
    if bb_cfg.get("use_gated_mlp", False):
        raise SystemExit("expected non-gated GELU MLP for ViT-L/16 dino.txt backbone")
    if bb_cfg.get("key_bias", False):
        raise SystemExit("key_bias=true is unsupported")

    pre_cfg = {}
    if bb_pre_path.is_file():
        pre_cfg = json.loads(bb_pre_path.read_text())

    n_bb_layers = int(bb_cfg["num_hidden_layers"])
    bb_dim = int(bb_cfg["hidden_size"])
    bb_heads = int(bb_cfg["num_attention_heads"])
    bb_inter = int(bb_cfg["intermediate_size"])
    bb_reg = int(bb_cfg["num_register_tokens"])
    patch_size = int(bb_cfg["patch_size"])

    out_tensors: dict[str, torch.Tensor] = {}

    with safe_open(str(bb_st_path), framework="pt", device="cpu") as f:
        def grab_bb(name: str) -> torch.Tensor:
            return f.get_tensor(name).to(dtype=torch.float32).contiguous()

        out_tensors["vision.backbone.cls_token"] = grab_bb("embeddings.cls_token")
        out_tensors["vision.backbone.register_tokens"] = grab_bb("embeddings.register_tokens")
        out_tensors["vision.backbone.patch_embed.weight"] = grab_bb("embeddings.patch_embeddings.weight")
        out_tensors["vision.backbone.patch_embed.bias"] = grab_bb("embeddings.patch_embeddings.bias")
        out_tensors["vision.backbone.norm.weight"] = grab_bb("norm.weight")
        out_tensors["vision.backbone.norm.bias"] = grab_bb("norm.bias")

        for i in range(n_bb_layers):
            src = f"layer.{i}"
            dst = f"vision.backbone.blocks.{i}"
            out_tensors[f"{dst}.norm1.weight"] = grab_bb(f"{src}.norm1.weight")
            out_tensors[f"{dst}.norm1.bias"] = grab_bb(f"{src}.norm1.bias")
            out_tensors[f"{dst}.attn.q.weight"] = grab_bb(f"{src}.attention.q_proj.weight")
            out_tensors[f"{dst}.attn.q.bias"] = grab_bb(f"{src}.attention.q_proj.bias")
            out_tensors[f"{dst}.attn.k.weight"] = grab_bb(f"{src}.attention.k_proj.weight")
            out_tensors[f"{dst}.attn.v.weight"] = grab_bb(f"{src}.attention.v_proj.weight")
            out_tensors[f"{dst}.attn.v.bias"] = grab_bb(f"{src}.attention.v_proj.bias")
            out_tensors[f"{dst}.attn.proj.weight"] = grab_bb(f"{src}.attention.o_proj.weight")
            out_tensors[f"{dst}.attn.proj.bias"] = grab_bb(f"{src}.attention.o_proj.bias")
            out_tensors[f"{dst}.ls1.gamma"] = grab_bb(f"{src}.layer_scale1.lambda1")
            out_tensors[f"{dst}.norm2.weight"] = grab_bb(f"{src}.norm2.weight")
            out_tensors[f"{dst}.norm2.bias"] = grab_bb(f"{src}.norm2.bias")
            out_tensors[f"{dst}.mlp.fc1.weight"] = grab_bb(f"{src}.mlp.up_proj.weight")
            out_tensors[f"{dst}.mlp.fc1.bias"] = grab_bb(f"{src}.mlp.up_proj.bias")
            out_tensors[f"{dst}.mlp.fc2.weight"] = grab_bb(f"{src}.mlp.down_proj.weight")
            out_tensors[f"{dst}.mlp.fc2.bias"] = grab_bb(f"{src}.mlp.down_proj.bias")
            out_tensors[f"{dst}.ls2.gamma"] = grab_bb(f"{src}.layer_scale2.lambda1")

    dt_sd = torch.load(str(args.dinotxt_pth), map_location="cpu", weights_only=True)
    if not isinstance(dt_sd, dict):
        raise SystemExit("unexpected dinotxt checkpoint format")

    def grab_dt(name: str) -> torch.Tensor:
        if name not in dt_sd:
            raise SystemExit(f"missing key in dinotxt checkpoint: {name}")
        return dt_sd[name].to(dtype=torch.float32).contiguous()

    # Count vision head blocks & infer SwiGLU hidden dim.
    n_vh_blocks = 0
    while f"visual_model.head.blocks.{n_vh_blocks}.norm1.weight" in dt_sd:
        n_vh_blocks += 1
    if n_vh_blocks == 0:
        raise SystemExit("no visual_model.head.blocks found in dinotxt checkpoint")
    vh_swiglu_dim = int(dt_sd["visual_model.head.blocks.0.mlp.w1.weight"].shape[0])

    for i in range(n_vh_blocks):
        src = f"visual_model.head.blocks.{i}"
        dst = f"vision.head.blocks.{i}"
        out_tensors[f"{dst}.norm1.weight"] = grab_dt(f"{src}.norm1.weight")
        out_tensors[f"{dst}.norm1.bias"] = grab_dt(f"{src}.norm1.bias")
        out_tensors[f"{dst}.attn.qkv.weight"] = grab_dt(f"{src}.attn.qkv.weight")
        out_tensors[f"{dst}.attn.proj.weight"] = grab_dt(f"{src}.attn.proj.weight")
        out_tensors[f"{dst}.attn.proj.bias"] = grab_dt(f"{src}.attn.proj.bias")
        out_tensors[f"{dst}.ls1.gamma"] = grab_dt(f"{src}.ls1.gamma")
        out_tensors[f"{dst}.norm2.weight"] = grab_dt(f"{src}.norm2.weight")
        out_tensors[f"{dst}.norm2.bias"] = grab_dt(f"{src}.norm2.bias")
        out_tensors[f"{dst}.mlp.w1.weight"] = grab_dt(f"{src}.mlp.w1.weight")
        out_tensors[f"{dst}.mlp.w1.bias"] = grab_dt(f"{src}.mlp.w1.bias")
        out_tensors[f"{dst}.mlp.w2.weight"] = grab_dt(f"{src}.mlp.w2.weight")
        out_tensors[f"{dst}.mlp.w2.bias"] = grab_dt(f"{src}.mlp.w2.bias")
        out_tensors[f"{dst}.mlp.w3.weight"] = grab_dt(f"{src}.mlp.w3.weight")
        out_tensors[f"{dst}.mlp.w3.bias"] = grab_dt(f"{src}.mlp.w3.bias")
        out_tensors[f"{dst}.ls2.gamma"] = grab_dt(f"{src}.ls2.gamma")

    out_tensors["vision.head.ln_final.weight"] = grab_dt("visual_model.head.ln_final.weight")
    out_tensors["vision.head.ln_final.bias"] = grab_dt("visual_model.head.ln_final.bias")

    # Text tower
    pos_emb = grab_dt("text_model.backbone.positional_embedding")
    tok_emb = grab_dt("text_model.backbone.token_embedding.weight")
    lin_proj = grab_dt("text_model.head.linear_projection.weight")
    context_length, text_dim = int(pos_emb.shape[0]), int(pos_emb.shape[1])
    vocab_size = int(tok_emb.shape[0])
    embed_dim = int(lin_proj.shape[0])

    n_text_layers = 0
    while f"text_model.backbone.blocks.{n_text_layers}.attention_norm.weight" in dt_sd:
        n_text_layers += 1
    if n_text_layers == 0:
        raise SystemExit("no text_model.backbone.blocks found in dinotxt checkpoint")
    text_ffn_dim = int(dt_sd["text_model.backbone.blocks.0.feed_forward.fc1.weight"].shape[0])

    out_tensors["text.token_embedding.weight"] = tok_emb
    out_tensors["text.positional_embedding"] = pos_emb
    for i in range(n_text_layers):
        src = f"text_model.backbone.blocks.{i}"
        dst = f"text.blocks.{i}"
        out_tensors[f"{dst}.norm1.weight"] = grab_dt(f"{src}.attention_norm.weight")
        out_tensors[f"{dst}.norm1.bias"] = grab_dt(f"{src}.attention_norm.bias")
        out_tensors[f"{dst}.attn.qkv.weight"] = grab_dt(f"{src}.attention.qkv.weight")
        out_tensors[f"{dst}.attn.proj.weight"] = grab_dt(f"{src}.attention.proj.weight")
        out_tensors[f"{dst}.attn.proj.bias"] = grab_dt(f"{src}.attention.proj.bias")
        out_tensors[f"{dst}.norm2.weight"] = grab_dt(f"{src}.ffn_norm.weight")
        out_tensors[f"{dst}.norm2.bias"] = grab_dt(f"{src}.ffn_norm.bias")
        out_tensors[f"{dst}.mlp.fc1.weight"] = grab_dt(f"{src}.feed_forward.fc1.weight")
        out_tensors[f"{dst}.mlp.fc1.bias"] = grab_dt(f"{src}.feed_forward.fc1.bias")
        out_tensors[f"{dst}.mlp.fc2.weight"] = grab_dt(f"{src}.feed_forward.fc2.weight")
        out_tensors[f"{dst}.mlp.fc2.bias"] = grab_dt(f"{src}.feed_forward.fc2.bias")

    out_tensors["text.ln_final.weight"] = grab_dt("text_model.backbone.ln_final.weight")
    out_tensors["text.ln_final.bias"] = grab_dt("text_model.backbone.ln_final.bias")
    out_tensors["text.linear_projection.weight"] = lin_proj
    out_tensors["logit_scale"] = grab_dt("logit_scale")

    # Verify every key in dt_sd was consumed (no silently dropped parameters).
    consumed_dt = (
        1  # logit_scale
        + 2  # vision head ln_final
        + n_vh_blocks * 15
        + 2  # tok_emb + pos_emb
        + n_text_layers * 11
        + 2  # text ln_final
        + 1  # text linear_projection
    )
    if consumed_dt != len(dt_sd):
        raise SystemExit(f"expected {len(dt_sd)} dinotxt keys, consumed {consumed_dt}")

    config = {
        "architecture": "dinov3_dinotxt",
        "embed_dim": embed_dim,
        "vision_backbone": {
            "hidden_size": bb_dim,
            "intermediate_size": bb_inter,
            "num_hidden_layers": n_bb_layers,
            "num_attention_heads": bb_heads,
            "num_register_tokens": bb_reg,
            "patch_size": patch_size,
            "rope_theta": float(bb_cfg["rope_theta"]),
            "layer_norm_eps": float(bb_cfg.get("layer_norm_eps", 1e-5)),
        },
        "vision_head": {
            "num_blocks": n_vh_blocks,
            "num_attention_heads": bb_heads,
            "swiglu_hidden_size": vh_swiglu_dim,
            "layer_norm_eps": 1e-5,
            "use_class_token": True,
            "use_patch_tokens": True,
            "patch_tokens_pooler": "mean",
        },
        "text": {
            "context_length": context_length,
            "vocab_size": vocab_size,
            "hidden_size": text_dim,
            "num_attention_heads": 20 if text_dim == 1280 else text_dim // 64,
            "num_hidden_layers": n_text_layers,
            "ffn_dim": text_ffn_dim,
            "layer_norm_eps": 1e-5,
            "sot_token_id": vocab_size - 2,
            "eot_token_id": vocab_size - 1,
            "pad_token_id": 0,
        },
        "preprocess": {
            "default_height": int(pre_cfg.get("size", {}).get("height", 224)),
            "default_width": int(pre_cfg.get("size", {}).get("width", 224)),
            "rescale_factor": float(pre_cfg.get("rescale_factor", 1.0 / 255.0)),
            "image_mean": list(pre_cfg.get("image_mean", [0.485, 0.456, 0.406])),
            "image_std": list(pre_cfg.get("image_std", [0.229, 0.224, 0.225])),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg_out = args.out_dir / "config.json"
    st_out = args.out_dir / "model.safetensors"
    cfg_out.write_text(json.dumps(config, indent=2) + "\n")
    save_file(out_tensors, str(st_out))

    if args.vocab is not None:
        if not args.vocab.is_file():
            raise SystemExit(f"missing vocab file: {args.vocab}")
        shutil.copy2(args.vocab, args.out_dir / args.vocab.name)

    total_params = sum(t.numel() for t in out_tensors.values())
    print(f"Wrote {len(out_tensors)} tensors ({total_params:,} params) to {st_out}")
    print(f"  backbone safetensors sha256: {sha256_file(bb_st_path)}")
    print(f"  dinotxt  pth         sha256: {sha256_file(args.dinotxt_pth)}")
    print(f"  output   safetensors sha256: {sha256_file(st_out)}")


if __name__ == "__main__":
    main()
