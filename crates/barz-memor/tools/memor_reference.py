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
    parser.add_argument("--with-tracking", action="store_true", help="Also generate Stage 2 TrackingDecoder references")
    parser.add_argument("--tracking-dir", type=Path, default=None, help="Local tracking/ dir (default: <model-dir>/tracking)")
    parser.add_argument("--with-grounding", action="store_true", help="Also generate Stage 3 GroundingDecoder references")
    parser.add_argument("--grounding-dir", type=Path, default=None, help="Local grounding/ dir (default: <model-dir>/grounding)")
    args = parser.parse_args()

    sys.path.insert(0, str(args.memor_src.resolve()))
    from memor.decoders.geometry import GeometryDecoder
    from memor.decoders.grounding import GroundingDecoder
    from memor.decoders.tracking import TrackingDecoder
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

    tracker = None
    if args.with_tracking:
        tracking_dir = (args.tracking_dir or (model_dir / "tracking")).resolve()
        print(f"Loading TrackingDecoder from {tracking_dir}...", flush=True)
        tracker = TrackingDecoder.from_checkpoint(
            tracking_dir,
            model_config=model.config,
            device=device,
            backend="exact_eager",
            compute_dtype=compute_dtype,
            fold_weights=False,
            store_weights_in_compute_dtype=(compute_dtype == torch.bfloat16),
        )

    grounding = None
    if args.with_grounding:
        grounding_dir = (args.grounding_dir or (model_dir / "grounding")).resolve()
        print(f"Loading GroundingDecoder from {grounding_dir}...", flush=True)
        grounding = GroundingDecoder.from_checkpoint(
            grounding_dir,
            device=device,
            compute_dtype=compute_dtype,
            fold_weights=False,
            store_weights_in_compute_dtype=(compute_dtype == torch.bfloat16),
        )

    images_4 = make_synthetic_views(4, args.height, args.width, args.seed)
    images_2 = images_4[:2].clone()

    grounding_prompts = [
        "the red chair",
        "a wooden table near the window.",
        "floor",
    ]

    # Deterministic sparse queries covering multiple source views AND two points inside the
    # same patch (tests deduplication + round-half-to-even + multi-source conditioning).
    sparse_queries = torch.tensor(
        [
            [0.0, 5.0, 7.0],
            [0.0, 10.0, 11.0],  # same patch (0, 0) as query 0 when patch_size=16
            [0.0, float(args.width - 9), float(args.height - 13)],
            [1.0, float(args.width // 2), float(args.height // 2)],
        ],
        dtype=torch.float32,
    )

    tensors: dict[str, torch.Tensor] = {
        "images_4": images_4.contiguous().cpu().float(),
        "track_sparse_queries": sparse_queries.contiguous().cpu().float(),
    }

    def record_tracks(prefix: str, mem, scale_t: torch.Tensor) -> None:
        if tracker is None:
            return
        with geom_dpt.vct_kv_session(mem, category="tracks") as kv_read:
            sp = tracker.decode(
                mem,
                sparse_queries,
                target_views=None,
                camera_view="source",
                metric=True,
                scale=scale_t,
                kv_read=kv_read,
            )
            dn = tracker.decode(
                mem,
                None,
                source_view=0,
                target_views=None,
                camera_view="source",
                metric=True,
                scale=scale_t,
                kv_read=kv_read,
            )
        for tag, pred in (("sp", sp), ("dn", dn)):
            tensors[f"{prefix}_trk_{tag}_points"] = pred.points.cpu().float().contiguous()
            tensors[f"{prefix}_trk_{tag}_vis"] = pred.visibility.cpu().float().contiguous()
            if pred.confidence is not None:
                tensors[f"{prefix}_trk_{tag}_conf"] = pred.confidence.cpu().float().contiguous()
            if pred.uv is not None:
                tensors[f"{prefix}_trk_{tag}_uv"] = pred.uv.cpu().float().contiguous()
            if pred.displacement is not None:
                tensors[f"{prefix}_trk_{tag}_disp"] = pred.displacement.cpu().float().contiguous()

    def record_grounding(prefix: str, mem, geom_pred) -> None:
        if grounding is None:
            return
        geom_mem = geom_pred.to_memor_coordinate()
        pts_flat = geom_mem.points.reshape(-1, 3).cpu().float()
        mask_flat = geom_mem.mask.reshape(-1).cpu()
        valid_idx = torch.nonzero(mask_flat, as_tuple=False).reshape(-1)
        # Sample up to 64 evenly strided valid 3D points across all views for fast exact CPU parity.
        if valid_idx.numel() > 64:
            picks = torch.linspace(0, valid_idx.numel() - 1, steps=64).long()
            valid_idx = valid_idx[picks]
        sample_pts = pts_flat[valid_idx].contiguous()
        cam0_c2w = geom_mem.camera_to_world[0].cpu().float().contiguous()
        tensors[f"{prefix}_grd_points"] = sample_pts
        tensors[f"{prefix}_grd_cam0_c2w"] = cam0_c2w

        pred_nocam = grounding.decode(
            mem,
            grounding_prompts,
            sample_pts,
            camera_pose=None,
            use_translation=True,
        )
        pred_cam_rt = grounding.decode(
            mem,
            grounding_prompts,
            sample_pts,
            camera_pose=cam0_c2w,
            use_translation=True,
        )
        pred_cam_r = grounding.decode(
            mem,
            grounding_prompts,
            sample_pts,
            camera_pose=cam0_c2w,
            use_translation=False,
        )
        for tag, pred in (("nocam", pred_nocam), ("cam_rt", pred_cam_rt), ("cam_r", pred_cam_r)):
            tensors[f"{prefix}_grd_{tag}_logits"] = pred.logits.cpu().float().contiguous()
            tensors[f"{prefix}_grd_{tag}_scores"] = pred.scores.cpu().float().contiguous()

    with torch.no_grad():
        if grounding is not None:
            print("Running GroundingDecoder tokenizer + text_encoder...", flush=True)
            tokenizer = grounding.grounding_head.text_encoder.ensure_tokenizer()
            tok_ids, _, tok_lens = tokenizer.encode_batch(
                grounding_prompts, max_length=grounding.config.text_max_length
            )
            text_feats, _ = grounding.grounding_head.encode_prompts(
                grounding_prompts, compute_dtype=compute_dtype
            )
            tensors["grd_prompt_ids"] = tok_ids.to(torch.int32).cpu().contiguous()
            tensors["grd_prompt_lengths"] = torch.tensor(tok_lens, dtype=torch.int32)
            tensors["grd_text_features"] = text_feats.cpu().float().contiguous()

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
            record_tracks("v2_off", mem2, dpt2.scale)
            record_grounding("v2_off", mem2, dpt2)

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
            record_tracks("v4_on", mem2, dpt4_on.scale)
            record_grounding("v4_on", mem2, dpt4_on)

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
            record_tracks("v4_off", mem4, dpt4_off.scale)
            record_grounding("v4_off", mem4, dpt4_off)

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
