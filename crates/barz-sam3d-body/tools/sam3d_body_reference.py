#!/usr/bin/env python3
"""Generate local CPU float32 reference tensors from the published PyTorch
`facebookresearch/sam-3d-body` architecture (`b5c765a0`) paired with official
Apache-2.0 `facebookresearch/MHR` (`v1.2.2`, LOD 1, zero TorchScript).

This script runs inside Nix's pinned PyTorch environment without requiring
external pip installs (`roma`, `einops`, `cv2`, `yacs`, or `torch.hub` network
access) by installing small in-process shims matching their exact math.
Keep all downloaded checkpoints, inputs, and generated references strictly local.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from safetensors.torch import save_file


# ---------------------------------------------------------------------------
# Minimal in-process shims so unmodified sam_3d_body runs offline in Nix PyTorch
# ---------------------------------------------------------------------------


def _install_shims(mhr_src: Path, mhr_assets: Path) -> None:
    # 1. yacs.config.CfgNode
    class CfgNode(dict):
        def __getattr__(self, name):
            if name in self:
                return self[name]
            raise AttributeError(name)

        def __setattr__(self, name, value):
            self[name] = value

        def clone(self):
            return _to_cfg(self)

    def _to_cfg(obj):
        if isinstance(obj, dict):
            return CfgNode({k: _to_cfg(v) for k, v in obj.items()})
        return obj

    yacs_mod = types.ModuleType("yacs")
    yacs_cfg_mod = types.ModuleType("yacs.config")
    yacs_cfg_mod.CfgNode = CfgNode
    yacs_mod.config = yacs_cfg_mod
    sys.modules["yacs"] = yacs_mod
    sys.modules["yacs.config"] = yacs_cfg_mod

    # 2. einops.rearrange (only used in camera_embed.py: "b (h w) c -> b c h w")
    einops_mod = types.ModuleType("einops")

    def rearrange(x, pattern, **axes):
        if pattern == "b (h w) c -> b c h w":
            b, _, c = x.shape
            h, w = axes["h"], axes["w"]
            return x.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        raise NotImplementedError(f"unsupported einops pattern: {pattern}")

    einops_mod.rearrange = rearrange
    sys.modules["einops"] = einops_mod

    # 3. roma (exact 3-Clause BSD naver/roma Tait-Bryan Euler & unitquat conventions)
    roma_mod = types.ModuleType("roma")

    def unitquat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
        q = F.normalize(q, dim=-1)
        x, y, z, w = q.unbind(-1)
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return torch.stack(
            [
                1 - 2 * (yy + zz),
                2 * (xy - wz),
                2 * (xz + wy),
                2 * (xy + wz),
                1 - 2 * (xx + zz),
                2 * (yz - wx),
                2 * (xz - wy),
                2 * (yz + wx),
                1 - 2 * (xx + yy),
            ],
            dim=-1,
        ).reshape(*q.shape[:-1], 3, 3)

    def rotmat_to_unitquat(R: torch.Tensor) -> torch.Tensor:
        # Shepperd's method returning xyzw unit quaternion (exact match to roma/scipy).
        orig = R.shape[:-2]
        m = R.reshape(-1, 3, 3)
        m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
        m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
        m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
        t = m00 + m11 + m22
        q = torch.zeros((m.shape[0], 4), dtype=R.dtype, device=R.device)
        c0 = t > 0
        c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
        c2 = (~c0) & (~c1) & (m11 >= m22)
        c3 = (~c0) & (~c1) & (~c2)
        if c0.any():
            s = torch.sqrt((t[c0] + 1.0).clamp_min(1e-12)) * 2.0
            q[c0, 3] = 0.25 * s
            q[c0, 0] = (m21[c0] - m12[c0]) / s
            q[c0, 1] = (m02[c0] - m20[c0]) / s
            q[c0, 2] = (m10[c0] - m01[c0]) / s
        if c1.any():
            s = torch.sqrt((1.0 + m00[c1] - m11[c1] - m22[c1]).clamp_min(1e-12)) * 2.0
            q[c1, 3] = (m21[c1] - m12[c1]) / s
            q[c1, 0] = 0.25 * s
            q[c1, 1] = (m01[c1] + m10[c1]) / s
            q[c1, 2] = (m02[c1] + m20[c1]) / s
        if c2.any():
            s = torch.sqrt((1.0 + m11[c2] - m00[c2] - m22[c2]).clamp_min(1e-12)) * 2.0
            q[c2, 3] = (m02[c2] - m20[c2]) / s
            q[c2, 0] = (m01[c2] + m10[c2]) / s
            q[c2, 1] = 0.25 * s
            q[c2, 2] = (m12[c2] + m21[c2]) / s
        if c3.any():
            s = torch.sqrt((1.0 + m22[c3] - m00[c3] - m11[c3]).clamp_min(1e-12)) * 2.0
            q[c3, 3] = (m10[c3] - m01[c3]) / s
            q[c3, 0] = (m02[c3] + m20[c3]) / s
            q[c3, 1] = (m12[c3] + m21[c3]) / s
            q[c3, 2] = 0.25 * s
        q = F.normalize(q, dim=-1)
        return q.reshape(*orig, 4)

    def _quat_mul(q1, q2):
        x1, y1, z1, w1 = q1.unbind(-1)
        x2, y2, z2, w2 = q2.unbind(-1)
        return torch.stack(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ],
            dim=-1,
        )

    def _axis_quat(axis: str, angle: torch.Tensor) -> torch.Tensor:
        half = angle * 0.5
        s, c = torch.sin(half), torch.cos(half)
        z = torch.zeros_like(s)
        if axis == "X":
            return torch.stack([s, z, z, c], dim=-1)
        if axis == "Y":
            return torch.stack([z, s, z, c], dim=-1)
        if axis == "Z":
            return torch.stack([z, z, s, c], dim=-1)
        raise ValueError(axis)

    def euler_to_rotmat(convention: str, angles: torch.Tensor) -> torch.Tensor:
        parts = [t.squeeze(-1) for t in torch.split(angles, 1, dim=-1)]
        if convention.islower():
            convention = convention.upper()[::-1]
            parts = parts[::-1]
        q = _axis_quat(convention[0], parts[0])
        for ax, ang in zip(convention[1:], parts[1:]):
            q = _quat_mul(q, _axis_quat(ax, ang))
        return unitquat_to_rotmat(q)

    def unitquat_to_euler(convention: str, quat: torch.Tensor, epsilon: float = 1e-7) -> torch.Tensor:
        extrinsic = convention.islower()
        if not extrinsic:
            convention = convention.lower()[::-1]
        orig = quat.shape[:-1]
        q = F.normalize(quat.reshape(-1, 4), dim=-1)
        idx_map = {"x": 0, "y": 1, "z": 2}
        i, j, k = idx_map[convention[0]], idx_map[convention[1]], idx_map[convention[2]]
        sign = (i - j) * (j - k) * (k - i) // 2
        a = q[:, 3] - q[:, j]
        b = q[:, i] + q[:, k] * sign
        c = q[:, j] + q[:, 3]
        d = q[:, k] * sign - q[:, i]
        first, third = (0, 2) if extrinsic else (2, 0)
        ang = [None, None, None]
        ang[1] = 2.0 * torch.atan2(torch.hypot(c, d), torch.hypot(a, b))
        case1 = torch.abs(ang[1]) <= epsilon
        case2 = torch.abs(ang[1] - math.pi) <= epsilon
        case12 = case1 | case2
        half_sum = torch.atan2(b, a)
        half_diff = torch.atan2(d, c)
        ang[first] = half_sum - half_diff
        ang[third] = half_sum + half_diff
        ang[2] = torch.where(case12, torch.zeros_like(ang[2]), ang[2])
        ang[0] = torch.where(case1, 2.0 * half_sum, ang[0])
        ang[0] = torch.where(case2, 2.0 * (-1 if extrinsic else 1) * half_diff, ang[0])
        ang[third] = ang[third] * sign
        ang[1] = ang[1] - math.pi / 2.0
        for idx in range(3):
            v = ang[idx]
            v = torch.where(v < -math.pi, v + 2.0 * math.pi, v)
            v = torch.where(v > math.pi, v - 2.0 * math.pi, v)
            ang[idx] = v.reshape(orig)
        return torch.stack(ang, dim=-1)

    def rotmat_to_euler(convention: str, R: torch.Tensor) -> torch.Tensor:
        return unitquat_to_euler(convention, rotmat_to_unitquat(R))

    roma_mod.unitquat_to_rotmat = unitquat_to_rotmat
    roma_mod.rotmat_to_unitquat = rotmat_to_unitquat
    roma_mod.euler_to_rotmat = euler_to_rotmat
    roma_mod.rotmat_to_euler = rotmat_to_euler
    sys.modules["roma"] = roma_mod

    # 4. Minimal cv2 shim for getAffineTransform & warpAffine (exact linear math)
    cv2_mod = types.ModuleType("cv2")
    cv2_mod.INTER_LINEAR = 1

    def getAffineTransform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        A = np.zeros((6, 6), dtype=np.float64)
        b = np.zeros((6,), dtype=np.float64)
        for i in range(3):
            A[2 * i, 0:3] = [src[i, 0], src[i, 1], 1.0]
            A[2 * i + 1, 3:6] = [src[i, 0], src[i, 1], 1.0]
            b[2 * i] = dst[i, 0]
            b[2 * i + 1] = dst[i, 1]
        sol = np.linalg.solve(A, b)
        return sol.reshape(2, 3).astype(np.float64)

    def warpAffine(img: np.ndarray, M: np.ndarray, dsize: tuple[int, int], flags: int = 1) -> np.ndarray:
        out_w, out_h = int(dsize[0]), int(dsize[1])
        M3 = np.eye(3, dtype=np.float64)
        M3[:2, :] = M
        inv = np.linalg.inv(M3)
        ys, xs = np.meshgrid(np.arange(out_h, dtype=np.float64), np.arange(out_w, dtype=np.float64), indexing="ij")
        sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
        sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
        h, w = img.shape[:2]
        x0 = np.floor(sx).astype(np.int64)
        y0 = np.floor(sy).astype(np.int64)
        fx = (sx - x0).astype(np.float32)
        fy = (sy - y0).astype(np.float32)
        src_f = img.astype(np.float32)
        if src_f.ndim == 2:
            src_f = src_f[:, :, None]
        c = src_f.shape[2]
        out = np.zeros((out_h, out_w, c), dtype=np.float32)
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            yy = y0 + dy
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                xx = x0 + dx
                valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                xv = np.clip(xx, 0, w - 1)
                yv = np.clip(yy, 0, h - 1)
                wt = (wx * wy * valid)[:, :, None]
                out += wt * src_f[yv, xv]
        if img.dtype == np.uint8:
            out = np.clip(np.round(out), 0, 255).astype(np.uint8)
        return out[:, :, 0] if (img.ndim == 2 or img.shape[2] == 1) else out

    cv2_mod.getAffineTransform = getAffineTransform
    cv2_mod.warpAffine = warpAffine
    sys.modules["cv2"] = cv2_mod

    # 5. Official Apache-2.0 MHR (v1.2.2) in place of PyMomentum / TorchScript
    sys.path.insert(0, str(mhr_src.resolve()))
    from mhr._model import MHR as ApacheMHR

    mhr_mhr_mod = types.ModuleType("mhr.mhr")

    class _LocalMHR:
        @staticmethod
        def from_files(device="cpu", lod=1):
            return ApacheMHR.from_files(folder=mhr_assets, device="cpu", lod=lod)

    mhr_mhr_mod.MHR = _LocalMHR
    sys.modules["mhr.mhr"] = mhr_mhr_mod

    # 6. Offline DINOv3 ViT-H/16+ matching facebookresearch/dinov3 exactly
    class _Dinov3ViTH16Plus(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 16
            self.embed_dim = 1280
            self.n_blocks = 32
            self.num_heads = 20
            self.head_dim = 64
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 1280))
            self.storage_tokens = nn.Parameter(torch.zeros(1, 4, 1280))

            class _PatchEmbed(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.proj = nn.Conv2d(3, 1280, kernel_size=16, stride=16)

            class _Rope(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer("periods", torch.zeros(16))

                def forward(self, H, W):
                    ch = (torch.arange(0.5, H, dtype=torch.float32) / H) * 2.0 - 1.0
                    cw = (torch.arange(0.5, W, dtype=torch.float32) / W) * 2.0 - 1.0
                    coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"), dim=-1).flatten(0, 1)
                    angles = 2.0 * math.pi * coords[:, :, None] / self.periods.float()[None, None, :]
                    angles = angles.flatten(1, 2).tile(2)
                    return torch.sin(angles), torch.cos(angles)

            class _QKV(nn.Linear):
                def __init__(self):
                    super().__init__(1280, 3840, bias=True)
                    self.register_buffer("bias_mask", torch.zeros(3840))

                def forward(self, x):
                    return F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype))

            class _Attn(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.qkv = _QKV()
                    self.proj = nn.Linear(1280, 1280)

                def forward(self, x, sin, cos):
                    B, N, D = x.shape
                    qkv = self.qkv(x).reshape(B, N, 3, 20, 64).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv[0], qkv[1], qkv[2]
                    # Apply RoPE to patch tokens only (skip 5 prefix tokens: 1 cls + 4 storage).
                    def apply_rope(t):
                        pref, pat = t[:, :, :5, :], t[:, :, 5:, :]
                        half = pat.shape[-1] // 2
                        rot = torch.cat([-pat[..., half:], pat[..., :half]], dim=-1)
                        pat = pat * cos[None, None, :, :] + rot * sin[None, None, :, :]
                        return torch.cat([pref, pat], dim=2)
                    q = apply_rope(q)
                    k = apply_rope(k)
                    out = F.scaled_dot_product_attention(q, k, v)
                    return self.proj(out.transpose(1, 2).reshape(B, N, D))

            class _LS(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.gamma = nn.Parameter(torch.ones(1280))

            class _SwiGLU(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w1 = nn.Linear(1280, 5120)
                    self.w2 = nn.Linear(1280, 5120)
                    self.w3 = nn.Linear(5120, 1280)

                def forward(self, x):
                    return self.w3(F.silu(self.w1(x)) * self.w2(x))

            class _Block(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.norm1 = nn.LayerNorm(1280, eps=1e-5)
                    self.attn = _Attn()
                    self.ls1 = _LS()
                    self.norm2 = nn.LayerNorm(1280, eps=1e-5)
                    self.mlp = _SwiGLU()
                    self.ls2 = _LS()

                def forward(self, x, sin, cos):
                    x = x + self.attn(self.norm1(x), sin, cos) * self.ls1.gamma
                    x = x + self.mlp(self.norm2(x)) * self.ls2.gamma
                    return x

            self.patch_embed = _PatchEmbed()
            self.rope_embed = _Rope()
            self.blocks = nn.ModuleList([_Block() for _ in range(32)])
            self.norm = nn.LayerNorm(1280, eps=1e-5)

        def get_intermediate_layers(self, x, n=1, reshape=True, norm=True):
            B, _, H, W = x.shape
            ph, pw = H // 16, W // 16
            pat = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
            tokens = torch.cat(
                [self.cls_token.expand(B, -1, -1), self.storage_tokens.expand(B, -1, -1), pat],
                dim=1,
            )
            sin, cos = self.rope_embed(ph, pw)
            sin, cos = sin.to(tokens.dtype), cos.to(tokens.dtype)
            for blk in self.blocks:
                tokens = blk(tokens, sin, cos)
            if norm:
                tokens = self.norm(tokens)
            out = tokens[:, 5:, :]
            if reshape:
                out = out.transpose(1, 2).reshape(B, 1280, ph, pw).contiguous()
            return (out,)

    def _hub_load(repo, name, **kwargs):
        assert name == "dinov3_vith16plus", f"unexpected hub model {name}"
        return _Dinov3ViTH16Plus()

    torch.hub.load = _hub_load

    # 7. Lightweight stubs for pytorch_lightning and torchvision (only used by package __init__ imports)
    pl_mod = types.ModuleType("pytorch_lightning")

    class _LM(nn.Module):
        def save_hyperparameters(self, *args, **kwargs):
            pass

    pl_mod.LightningModule = _LM
    pl_mod.callbacks = types.SimpleNamespace(ModelCheckpoint=object)
    pl_loggers = types.ModuleType("pytorch_lightning.loggers")
    pl_loggers.TensorBoardLogger = object
    pl_loggers.WandbLogger = object
    pl_utils = types.ModuleType("pytorch_lightning.utilities")
    pl_utils.rank_zero_only = lambda fn: fn
    sys.modules["pytorch_lightning"] = pl_mod
    sys.modules["pytorch_lightning.loggers"] = pl_loggers
    sys.modules["pytorch_lightning.utilities"] = pl_utils

    tv_mod = types.ModuleType("torchvision")
    tv_tf = types.ModuleType("torchvision.transforms")
    tv_tf_fn = types.ModuleType("torchvision.transforms.functional")

    class _ToTensor:
        def __call__(self, arr):
            arr = np.asarray(arr)
            return torch.from_numpy(arr.transpose(2, 0, 1).copy()).float() / 255.0

    tv_tf.ToTensor = _ToTensor
    tv_tf.functional = tv_tf_fn
    tv_mod.transforms = tv_tf
    sys.modules["torchvision"] = tv_mod
    sys.modules["torchvision.transforms"] = tv_tf
    sys.modules["torchvision.transforms.functional"] = tv_tf_fn

    # 8. Unused top-level imports pulled in by sam_3d_body/__init__.py
    for mod_name in ("braceexpand", "huggingface_hub", "omegaconf", "omegaconf.errors"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["huggingface_hub"].snapshot_download = lambda *a, **kw: ""
    sys.modules["omegaconf"].DictConfig = dict
    sys.modules["omegaconf"].ListConfig = list
    sys.modules["omegaconf"].OmegaConf = types.SimpleNamespace(create=lambda x: x)
    sys.modules["omegaconf.errors"].InterpolationResolutionError = Exception


def make_synthetic_image(w: int = 640, h: int = 480) -> np.ndarray:
    """Deterministic non-restricted RGB test image (geometric mannequin silhouette)."""
    yy, xx = np.meshgrid(np.linspace(0, 1, h, dtype=np.float32), np.linspace(0, 1, w, dtype=np.float32), indexing="ij")
    r = 0.25 + 0.35 * np.sin(xx * 6.0) * np.cos(yy * 4.0) + 0.2 * yy
    g = 0.30 + 0.25 * np.cos(xx * 5.0 + 0.5) + 0.2 * (1.0 - xx)
    b = 0.35 + 0.20 * np.sin((xx + yy) * 7.0)
    img = np.stack([r, g, b], axis=-1)
    # Draw a bright central torso/head/limbs silhouette so pose cues are non-degenerate.
    torso = (np.abs(xx - 0.50) < 0.11) & (yy > 0.28) & (yy < 0.62)
    head = ((xx - 0.50) ** 2 + ((yy - 0.20) * (h / w)) ** 2) < 0.055**2
    larm = (xx > 0.28) & (xx < 0.39) & (yy > 0.30) & (yy < 0.44)
    rarm = (xx > 0.61) & (xx < 0.72) & (yy > 0.30) & (yy < 0.44)
    lleg = (xx > 0.41) & (xx < 0.48) & (yy > 0.62) & (yy < 0.88)
    rleg = (xx > 0.52) & (xx < 0.59) & (yy > 0.62) & (yy < 0.88)
    person = torso | head | larm | rarm | lleg | rleg
    img[person] = np.array([0.82, 0.68, 0.56], dtype=np.float32)
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sam-src", type=Path, required=True, help="Local facebookresearch/sam-3d-body repo")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Local dir with model.ckpt and model_config.yaml")
    ap.add_argument("--mhr-src", type=Path, required=True, help="Local facebookresearch/MHR v1.2.2 source")
    ap.add_argument("--mhr-assets", type=Path, required=True, help="Local dir with rig.npz and lod1.npz")
    ap.add_argument("--image", type=Path, default=None, help="Optional local RGB image (default: synthetic)")
    ap.add_argument("--bbox", type=str, default=None, help="Optional x1,y1,x2,y2 bbox")
    ap.add_argument("--mode", choices=["body", "full", "both"], default="both")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    _install_shims(args.mhr_src, args.mhr_assets)
    sys.path.insert(0, str(args.sam_src.resolve()))

    from yacs.config import CfgNode
    from sam_3d_body.models.meta_arch.sam3d_body import SAM3DBody
    from sam_3d_body.data.transforms import Compose, GetBBoxCenterScale, TopdownAffine, VisionTransformWrapper
    from sam_3d_body.data.utils.prepare_batch import prepare_batch

    # Patch `.cuda()` calls inside sam3d_body.py to stay on CPU cleanly.
    orig_cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *a, **kw: self
    orig_rec = None
    import sam_3d_body.models.meta_arch.sam3d_body as s3b_mod
    s3b_mod.recursive_to = lambda x, dev: x

    def _to_cfg(obj):
        if isinstance(obj, dict):
            return CfgNode({k: _to_cfg(v) for k, v in obj.items()})
        return obj

    with open(args.ckpt_dir / "model_config.yaml", "r", encoding="utf-8") as f:
        cfg = _to_cfg(yaml.safe_load(f))
    cfg.TRAIN.USE_FP16 = False  # Pure float32 CPU reference!
    cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = ""

    model = SAM3DBody(cfg)
    ckpt = torch.load(args.ckpt_dir / "model.ckpt", map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Ignore mhr internal buffers (loaded from Apache-2.0 MHR) and unused hand_pose_comps_ori.
    real_missing = [k for k in missing if ".mhr." not in k and "hand_pose_comps_ori" not in k]
    assert not real_missing, f"unexpected missing keys: {real_missing}"
    model.eval()
    print(f"loaded SAM3DBody CPU float32 (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    if args.image is not None:
        img = np.array(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    else:
        img = make_synthetic_image(640, 480)
    h, w = img.shape[:2]
    if args.bbox is not None:
        bbox = np.array([[float(x) for x in args.bbox.split(",")]], dtype=np.float32)
    else:
        bbox = np.array([[w * 0.22, h * 0.10, w * 0.78, h * 0.92]], dtype=np.float32)

    def _to_tensor(arr):
        return torch.from_numpy(arr.transpose(2, 0, 1).copy()).float() / 255.0

    transform_body = Compose([
        GetBBoxCenterScale(padding=1.25),
        TopdownAffine(input_size=cfg.MODEL.IMAGE_SIZE, use_udp=False),
        VisionTransformWrapper(_to_tensor),
    ])
    transform_hand = Compose([
        GetBBoxCenterScale(padding=0.9),
        TopdownAffine(input_size=cfg.MODEL.IMAGE_SIZE, use_udp=False),
        VisionTransformWrapper(_to_tensor),
    ])

    batch = prepare_batch(img, transform_body, bbox)
    model._initialize_batch(batch)

    tensors: dict[str, torch.Tensor] = {
        "input_rgb": torch.from_numpy(img.copy()),
        "bbox": torch.from_numpy(bbox[0].copy()),
        "cam_int": batch["cam_int"][0].float().contiguous(),
        "crop_img": batch["img"][0, 0].float().contiguous(),
        "affine_trans": batch["affine_trans"][0, 0].float().contiguous(),
        "bbox_center": batch["bbox_center"][0, 0].float().contiguous(),
        "bbox_scale": batch["bbox_scale"][0, 0].float().contiguous(),
    }

    with torch.no_grad():
        # Capture intermediate backbone & ray-conditioned features on the body crop.
        x_norm = model.data_preprocess(model._flatten_person(batch["img"]), crop_width=False)
        bb_out = model.backbone(x_norm)
        ray_cond = model._flatten_person(model.get_ray_condition(batch))
        mask_emb = model._get_mask_prompt(batch, bb_out)
        img_with_mask = bb_out + mask_emb
        ray_out = model.ray_cond_emb(img_with_mask, ray_cond)
        tensors["x_norm"] = x_norm[0].float().contiguous()
        tensors["backbone_out"] = bb_out[0].float().contiguous()
        tensors["ray_cond"] = ray_cond[0].float().contiguous()
        tensors["ray_out"] = ray_out[0].float().contiguous()

        if args.mode in ("body", "both"):
            body_out = model.run_inference(img, batch, inference_type="body")
            m = body_out["mhr"]
            tensors["body_mhr_model_params"] = m["mhr_model_params"][0].float().contiguous()
            tensors["body_shape"] = m["shape"][0].float().contiguous()
            tensors["body_pred_cam"] = m["pred_cam"][0].float().contiguous()
            tensors["body_pred_cam_t"] = m["pred_cam_t"][0].float().contiguous()
            tensors["body_keypoints_3d"] = m["pred_keypoints_3d"][0].float().contiguous()
            tensors["body_keypoints_2d"] = m["pred_keypoints_2d"][0].float().contiguous()
            tensors["body_vertices"] = m["pred_vertices"][0].float().contiguous()
            tensors["body_joint_coords"] = m["pred_joint_coords"][0].float().contiguous()
            tensors["body_hand_box"] = m["hand_box"][0].float().contiguous()
            tensors["body_hand_logits"] = m["hand_logits"][0].float().contiguous()
            print(
                f"body mode: cam_t={m['pred_cam_t'][0].tolist()} "
                f"verts_range=[{m['pred_vertices'].min():.3f}, {m['pred_vertices'].max():.3f}]",
                flush=True,
            )

        if args.mode in ("full", "both"):
            batch_full = prepare_batch(img, transform_body, bbox)
            model._initialize_batch(batch_full)
            full_out, b_lh, b_rh, _, _ = model.run_inference(
                img, batch_full, inference_type="full", transform_hand=transform_hand
            )
            m = full_out["mhr"]
            tensors["full_mhr_model_params"] = m["mhr_model_params"][0].float().contiguous()
            tensors["full_shape"] = m["shape"][0].float().contiguous()
            tensors["full_pred_cam"] = m["pred_cam"][0].float().contiguous()
            tensors["full_pred_cam_t"] = m["pred_cam_t"][0].float().contiguous()
            tensors["full_keypoints_3d"] = m["pred_keypoints_3d"][0].float().contiguous()
            tensors["full_keypoints_2d"] = m["pred_keypoints_2d"][0].float().contiguous()
            tensors["full_vertices"] = m["pred_vertices"][0].float().contiguous()
            tensors["full_joint_coords"] = m["pred_joint_coords"][0].float().contiguous()
            lh_c = b_lh["bbox_center"].flatten(0, 1)[0]
            lh_s = b_lh["bbox_scale"].flatten(0, 1)[0]
            rh_c = b_rh["bbox_center"].flatten(0, 1)[0]
            rh_s = b_rh["bbox_scale"].flatten(0, 1)[0]
            tensors["full_lhand_bbox"] = torch.stack(
                [lh_c[0] - lh_s[0] / 2, lh_c[1] - lh_s[1] / 2, lh_c[0] + lh_s[0] / 2, lh_c[1] + lh_s[1] / 2]
            ).float().contiguous()
            tensors["full_rhand_bbox"] = torch.stack(
                [rh_c[0] - rh_s[0] / 2, rh_c[1] - rh_s[1] / 2, rh_c[0] + rh_s[0] / 2, rh_c[1] + rh_s[1] / 2]
            ).float().contiguous()
            print(
                f"full mode: cam_t={m['pred_cam_t'][0].tolist()} "
                f"verts_range=[{m['pred_vertices'].min():.3f}, {m['pred_vertices'].max():.3f}]",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out_dir / "reference.safetensors"))
    manifest = {
        "image_width": w,
        "image_height": h,
        "bbox": bbox[0].tolist(),
        "mode": args.mode,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {args.out_dir}/reference.safetensors and manifest.json", flush=True)


if __name__ == "__main__":
    main()
