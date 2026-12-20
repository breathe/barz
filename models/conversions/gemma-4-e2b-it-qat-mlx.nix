# Gemma 4 E2B's quantization-aware trained weights as MLX's 4 bits, nothing lost: `mlx-lm`'s
# conversion of them (`rounded`, in the groups of 32 they were trained for) with every
# quantized matrix written again from the trained weights by `qat_exact.py`, each group's
# grid read from them, its step the scale and its lowest level the bias, and checked by
# dequantizing it (`exact.json` in the output). What `mlx-lm`'s rounding gives instead
# misses the grid in three groups of five.
#
# nixpkgs' MLX is built without the GPU, which none of this needs.
{
  runCommand,
  python3,
  source,
  rounded,
}:
runCommand "gemma-4-e2b-it-qat-mlx-4bit"
  {
    nativeBuildInputs = [ (python3.withPackages (packages: [ packages.mlx ])) ];
  }
  ''
    python3 -I ${./qat_exact.py} ${source} ${rounded} "$out"
    # Not a group off the grid.
    grep -q '"groups_off_grid": 0,' "$out/exact.json"
  ''
