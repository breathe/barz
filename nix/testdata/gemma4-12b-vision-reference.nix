# Gemma 4 12B (`gemma4_unified`) image input and bidirectional-vision decoder reference,
# computed by transformers 5.27.1 on Google's published weights in float32 on the CPU
# (hf_gemma4_12b_vision_reference.py): for all 6 test images at 70, 140 and 280 soft tokens,
# resized pixels, merged 48x48 positions, pre- and post-projection embedder outputs; plus
# teacher-forced top-64 next-token distributions over single-image, two-image, and a 1,024
# sliding-window straddle sequence.
# Reads the 22.3 GiB BF16 weights (measured 67.5 GiB peak RSS in float32 on M5 Max).
{
  lib,
  callPackage,
  runCommand,
  qwen4-transformers,
  gemma-4-12b-it-hf,
}:
let
  images = callPackage ./gemma4-vision-images.nix { };
  cases = ../../crates/barz-gen/testdata/gemma4-vision-cases.json;
  texts = ../../crates/barz-gen/testdata/gemma4-reference-texts.json;
  model = builtins.toFile "gemma4-12b-vision-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-12b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-12b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-12b-vision-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out"
  cp -r ${images} "$out/images"
  chmod -R u+w "$out/images"
  cp ${cases} "$out/cases.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_gemma4_12b_vision_reference.py} ${gemma-4-12b-it-hf} ${images} ${cases} ${texts} ${model} "$out"
''
