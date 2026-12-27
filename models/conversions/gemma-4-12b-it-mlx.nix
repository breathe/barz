# Gemma 4 12B (`gemma4_unified`) quantized for barz on MLX in a pure offline build: every
# decoder matrix affine-quantized by MLX (`mx.quantize`) to `bits` bits in groups of
# `groupSize` (default 8 bits, groups of 64), norms and `layer_scalar` kept in bfloat16,
# the 10 vision embedder/projection tensors and the 1 audio projection tensor
# (`model.embed_audio.embedding_projection.weight`, 4.9 MB) kept in bfloat16 under their
# published names.
#
# nixpkgs' MLX runs on CPU here, which affine quantization does not need a GPU for.
{
  runCommand,
  python3,
  source,
  name ? "gemma-4-12b-it-mlx-${toString bits}bit",
  bits ? 8,
  groupSize ? 64,
}:
runCommand name
  {
    nativeBuildInputs = [ (python3.withPackages (packages: [ packages.mlx ])) ];
  }
  ''
    export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python3 -I ${./quantize_gemma4_unified.py} ${source} "$out" ${toString bits} ${toString groupSize}
  ''
