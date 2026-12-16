"""Converts a tiny PyTorch module to LiteRT with litert-torch, and writes torch's own outputs
for fixed inputs beside it, for barz to compare against.

Usage: convert.py OUT_DIR

OUT_DIR gets:
  tiny.tflite     the converted module, one signature: x float32[2, 16] -> float32[2, 8]
  input.f32       x, little-endian float32, row-major
  expected.f32    module(x) as torch computes it, the same layout

Weights and inputs are closed-form functions of their indices, not random draws, so they
do not depend on torch's RNG, and the script reads nothing but itself.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import litert_torch

D_IN, D_HIDDEN, D_OUT, BATCH = 16, 32, 8, 2


def fill(*shape: int, phase: float) -> torch.Tensor:
    """A deterministic tensor with values in about [-0.5, 0.5]."""
    n = math.prod(shape)
    i = torch.arange(n, dtype=torch.float64)
    return (0.5 * torch.sin(0.37 * i + phase)).reshape(shape).to(torch.float32)


class Tiny(torch.nn.Module):
    """A residual MLP block: the ops a transformer layer is made of, at toy size."""

    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(D_IN, D_HIDDEN)
        self.down = torch.nn.Linear(D_HIDDEN, D_IN)
        self.norm = torch.nn.LayerNorm(D_IN)
        self.head = torch.nn.Linear(D_IN, D_OUT)
        with torch.no_grad():
            for k, p in enumerate(self.parameters()):
                p.copy_(fill(*p.shape, phase=0.5 * k))

    def forward(self, x):
        h = x + self.down(torch.nn.functional.gelu(self.up(x), approximate="tanh"))
        return torch.softmax(self.head(self.norm(h)), dim=-1)


def main(out: Path) -> None:
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    module = Tiny().eval()
    x = fill(BATCH, D_IN, phase=1.0) * 4.0
    with torch.no_grad():
        expected = module(x)

    litert_torch.convert(module, (x,)).export(str(out / "tiny.tflite"))
    x.numpy().astype("<f4").tofile(out / "input.f32")
    expected.numpy().astype("<f4").tofile(out / "expected.f32")
    print(f"converted with litert-torch {litert_torch.__version__}, torch {torch.__version__}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
