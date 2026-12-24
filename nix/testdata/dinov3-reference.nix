# Float32 reference outputs for DINOv3 ViT-S/16 (facebook/dinov3-vits16-pretrain-lvd1689m),
# computed by Hugging Face transformers on the CPU in float32 with eager attention
# (hf_dinov3_reference.py) over barz's publishable test images (gemma4-vision-images.nix,
# non-person samples only) at 224x224, 512x512, and 480x640, plus a translated 480x640 crop
# pair with an exact (2, 3)-patch offset.
#
# Built on demand against the gated dinov3-vits16 source; never part of provable.builds,
# testEnv, or any required gate target.
{
  lib,
  callPackage,
  runCommand,
  qwen4-transformers,
  dinov3-vits16,
}:
let
  images = callPackage ./gemma4-vision-images.nix { };
  model = builtins.toFile "dinov3-vits16-reference-model.json" (
    builtins.toJSON {
      inherit (dinov3-vits16) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) dinov3-vits16.files;
    }
  );
in
runCommand "barz-dinov3-vits16-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_dinov3_reference.py} ${dinov3-vits16} ${images} ${model} "$out"
''
