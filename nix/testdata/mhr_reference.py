#!/usr/bin/env python3
"""Generate local reference outputs from official Apache-2.0 facebookresearch/MHR v1.2.2.

Provenance:
- Reference code: facebookresearch/MHR release v1.2.2 (Apache-2.0), pure-PyTorch
  `mhr._model.MHR.from_files` (no PyMomentum or TorchScript dependency).
- Assets: official `mhr-assets-v1-common.zip` (`rig.npz`) and
  `mhr-assets-v1-lod<N>.zip` (`lod<N>.npz`), Apache-2.0 (LICENSE.txt inside each
  archive; Meta confirmation at https://github.com/facebookresearch/MHR/issues/62).
- Keep all downloaded assets and generated reference files local (outside Git).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def build_cases(num_id: int, num_mp: int, num_expr: int, param_names: list[str]):
    rng = np.random.default_rng(20261229)

    zeros_id = np.zeros(num_id, dtype=np.float32)
    zeros_mp = np.zeros(num_mp, dtype=np.float32)

    # 1. Body pose: rigid root translation/rotation + spine/arm/leg angles.
    body_mp = np.zeros(num_mp, dtype=np.float32)
    for i, name in enumerate(param_names[:num_mp]):
        if name in ("root_tx", "root_ty", "root_tz"):
            body_mp[i] = float(rng.uniform(-15.0, 15.0))
        elif name.startswith("scale_"):
            continue
        elif any(tok in name for tok in ("thumb", "index", "middle", "ring", "pinky")):
            continue
        else:
            body_mp[i] = float(rng.uniform(-0.85, 0.85))

    # 2. Hand pose + skeleton scaling parameters.
    hand_scale_mp = np.zeros(num_mp, dtype=np.float32)
    for i, name in enumerate(param_names[:num_mp]):
        if name.startswith("scale_"):
            hand_scale_mp[i] = float(rng.uniform(-0.25, 0.25))
        elif any(tok in name for tok in ("thumb", "index", "middle", "ring", "pinky", "wrist")):
            hand_scale_mp[i] = float(rng.uniform(-0.9, 0.9))

    # 3. Identity shape + facial expression coefficients.
    non_neutral_id = rng.uniform(-1.5, 1.5, size=num_id).astype(np.float32)
    non_neutral_expr = rng.uniform(-1.0, 1.0, size=num_expr).astype(np.float32)

    # 4. Combined full non-neutral pose + hands + scale + identity + expression.
    full_mp = (body_mp + hand_scale_mp).astype(np.float32)

    return [
        ("neutral_corr", zeros_id, zeros_mp, None, True),
        ("neutral_nocorr", zeros_id, zeros_mp, None, False),
        ("body_pose", zeros_id, body_mp, None, True),
        ("hand_and_scale", zeros_id, hand_scale_mp, None, True),
        ("identity_and_face", non_neutral_id, zeros_mp, non_neutral_expr, True),
        ("full_non_neutral_corr", non_neutral_id, full_mp, non_neutral_expr, True),
        ("full_non_neutral_nocorr", non_neutral_id, full_mp, non_neutral_expr, False),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mhr-src",
        type=Path,
        required=True,
        help="Path to unpacked facebookresearch/MHR v1.2.2 source root",
    )
    ap.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="Directory containing rig.npz and lod<N>.npz",
    )
    ap.add_argument("--lod", type=int, default=3, choices=range(7))
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output uncompressed .npz path for reference tensors",
    )
    args = ap.parse_args()

    sys.path.insert(0, str(args.mhr_src.resolve()))
    from mhr._model import MHR

    model = MHR.from_files(
        folder=args.assets,
        device="cpu",
        lod=args.lod,
        wants_pose_correctives=True,
    )
    model.eval()

    num_id = model.get_num_identity_blendshapes()
    num_expr = model.get_num_face_expression_blendshapes()
    param_names = list(model.character_torch.parameter_transform.parameter_names)
    num_mp = len(param_names) - (num_id + num_expr)

    cases = build_cases(num_id, num_mp, num_expr, param_names)
    arrays: dict[str, np.ndarray] = {
        "lod": np.array([args.lod], dtype=np.int64),
        "faces": model.faces.detach().cpu().numpy().astype(np.int32),
        "case_names": np.array([c[0] for c in cases]),
    }

    with torch.no_grad():
        for name, identity, mp, expr, apply_corr in cases:
            id_t = torch.from_numpy(identity).unsqueeze(0)
            mp_t = torch.from_numpy(mp).unsqueeze(0)
            expr_t = None if expr is None else torch.from_numpy(expr).unsqueeze(0)
            verts, skel = model(id_t, mp_t, expr_t, apply_correctives=apply_corr)
            verts_np = verts[0].detach().cpu().numpy().astype(np.float32)
            skel_np = skel[0].detach().cpu().numpy().astype(np.float32)

            arrays[f"{name}__identity"] = identity
            arrays[f"{name}__model_parameters"] = mp
            arrays[f"{name}__has_face_expression"] = np.array([expr is not None], dtype=np.bool_)
            if expr is not None:
                arrays[f"{name}__face_expression"] = expr
            arrays[f"{name}__apply_correctives"] = np.array([apply_corr], dtype=np.bool_)
            arrays[f"{name}__vertices"] = verts_np
            arrays[f"{name}__skel_state"] = skel_np
            print(
                f"generated {name:24s}: verts={verts_np.shape} skel={skel_np.shape} "
                f"vert_range=[{verts_np.min():.2f}, {verts_np.max():.2f}]"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Save uncompressed (ZIP_STORED) so barz-body's pure-Rust NpzArchive reads it directly.
    np.savez(args.out, **arrays)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
