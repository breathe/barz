# Gemma 4 E2B's text model as MLX holds a quantized model, converted by `mlx-lm` in a build
# with no network: the matrices of Google's published weights rounded to `bits` bits in
# groups of 64, each group with a scale and a bias (MLX's affine quantization, `mlx-lm`'s
# default grouping), the rest as published; the vision and audio models left out. What
# barz's decoder on MLX reads as it is (crates/barz-gen, models::gemma4::mlx), where the
# published floats would be read whole and rounded at every load.
#
# nixpkgs' MLX is built without the GPU, which rounding does not need.
{
  runCommand,
  python3,
  gemma-4-e2b-it-hf,
  bits ? 4,
}:
runCommand "gemma-4-e2b-it-mlx-${toString bits}bit"
  {
    nativeBuildInputs = [ (python3.withPackages (packages: [ packages.mlx-lm ])) ];
  }
  ''
    export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python -m mlx_lm convert --hf-path ${gemma-4-e2b-it-hf} --mlx-path "$out" \
      -q --q-bits ${toString bits} --q-group-size 64
  ''
