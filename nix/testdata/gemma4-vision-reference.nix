# Gemma 4 E2B's image input as transformers handles it, on the original weights in float32 on
# the CPU (hf_vision_reference.py): for each test image (gemma4-vision-images.nix) at 70, 140
# and 280 soft tokens, the processor's resized pixels, patch positions and expanded prompt,
# the vision tower's and the projection's outputs; and teacher-forced next-token distributions
# over a few image prompts with the reference's answers. The reference barz's image
# preprocessing, image prompts and vision models are measured against
# (crates/barz-gen/tests/gemma4_vision_reference.rs). About 43 MB; reads the weights (~20 GB
# of memory as float32); about half a minute on an M5.
{
  lib,
  callPackage,
  runCommand,
  python3,
  litert-torch,
  gemma-4-e2b-it-hf,
}:
let
  images = callPackage ./gemma4-vision-images.nix { };
  cases = ../../crates/barz-gen/testdata/gemma4-vision-cases.json;
  # transformers' default image backend is torchvision's when it is installed, as it is
  # wherever torch is; the converter's environment lacks it, so it is added here.
  python = python3.withPackages (ps: [
    litert-torch.litert-torch
    ps.torchvision
  ]);
  # The exact model files read, recorded in the output's index.json.
  model = builtins.toFile "gemma4-vision-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-e2b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-e2b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-vision-reference-testdata" { nativeBuildInputs = [ python ]; } ''
  mkdir -p "$out"
  cp -r ${images} "$out/images"
  chmod -R u+w "$out/images"
  cp ${cases} "$out/cases.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_vision_reference.py} ${gemma-4-e2b-it-hf} ${images} ${cases} ${model} "$out"
''
