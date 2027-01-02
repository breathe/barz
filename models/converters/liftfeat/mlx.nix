# LiftFeat inference weights exported cleanly from the pinned PyTorch checkpoint
# (`models/sources/liftfeat.nix`) to `liftfeat.safetensors` (~4.3 MiB, 155 float32 tensors,
# excluding unused `fine_matcher.*` and `*.num_batches_tracked`) for native macOS MLX
# inference (`barz_track::liftfeat::mlx`) without requiring LiteRT.
{
  runCommand,
  litert-torch,
  liftfeat-source,
}:
runCommand "liftfeat-mlx"
  {
    nativeBuildInputs = [ litert-torch ];
  }
  ''
    export HOME=$TMPDIR
    python ${./export_safetensors.py} ${liftfeat-source} $out
  ''
