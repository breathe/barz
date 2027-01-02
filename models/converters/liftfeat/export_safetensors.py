"""Exports LiftFeat's inference weights from the pinned PyTorch checkpoint to safetensors
for native MLX inference (`barz_track::liftfeat::mlx`).

Usage: export_safetensors.py LIFTFEAT_SOURCE OUT_DIR

Reads `weights/LiftFeat.pth` strictly through `LiftFeatSPModel(featureboost_config)` so any
unexpected or missing key fails immediately, drops unused training/matcher keys
(`fine_matcher.*` and `*.num_batches_tracked`), and writes `liftfeat.safetensors` with all
155 inference tensors in exact float32 (PyTorch layouts; BatchNorm folding is performed in
float64 at Rust load time).
"""

import json
import shutil
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file


def main(source: Path, out: Path) -> None:
    sys.modules.setdefault("cv2", types.ModuleType("cv2"))
    sys.path.insert(0, str(source))
    from models.model import LiftFeatSPModel
    from utils.config import featureboost_config

    net = LiftFeatSPModel(featureboost_config).eval()
    state = torch.load(source / "weights/LiftFeat.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)

    exported: dict[str, torch.Tensor] = {}
    for name, tensor in net.state_dict().items():
        if name.startswith("fine_matcher.") or name.endswith(".num_batches_tracked"):
            continue
        exported[name] = tensor.detach().contiguous().to(dtype=torch.float32, device="cpu")

    out.mkdir(parents=True, exist_ok=True)
    save_file(
        exported,
        str(out / "liftfeat.safetensors"),
        # One metadata value avoids nondeterministic map ordering in safetensors.
        metadata={"provenance": json.dumps({
            "source_repo": "lyp-deeplearning/LiftFeat",
            "source_commit": "ec73fa69b1b5a32d0153ef883c9613a9de1eaa5c",
            "source_weights_sha256": "0da33b2216bde964989f3d13e9b9c9cbdd65c98fb05fb4d4771b7d2f3a807c8b",
            "readme_license": "Apache-2.0 (no LICENSE file in pinned repo)",
        }, sort_keys=True)},
    )
    shutil.copyfile(source / "README.md", out / "README.md")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
