# Gemma 4 E2B as MLX holds a quantized model, its text model converted by `mlx-lm` in a build
# with no network: the matrices of `source`'s weights rounded to `bits` bits in groups of
# `groupSize`, each group with a scale and a bias (MLX's affine quantization), the rest as
# published; the vision and audio towers and their projections, which `mlx-lm` leaves out,
# put back as published (`with_vision.py`, unquantized bfloat16: 585.9 MiB for the 752 audio
# tensors). What barz on MLX reads as it is (crates/barz-gen, models::gemma4::mlx), where
# the published floats would be read whole and rounded at every load.
#
# `source` is Google's published model (`mlx-lm`'s default groups of 64), or its
# quantization-aware trained one, trained for groups of 32.
#
# nixpkgs' MLX is built without the GPU, which rounding does not need.
{
  runCommand,
  python3,
  source,
  name,
  bits ? 4,
  groupSize ? 64,
}:
runCommand name
  {
    nativeBuildInputs = [ (python3.withPackages (packages: [ packages.mlx-lm ])) ];
  }
  ''
    export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python -m mlx_lm convert --hf-path ${source} --mlx-path "$TMPDIR/text" \
      -q --q-bits ${toString bits} --q-group-size ${toString groupSize}
    python -I ${./with_vision.py} ${source} "$TMPDIR/text" "$out"
  ''
