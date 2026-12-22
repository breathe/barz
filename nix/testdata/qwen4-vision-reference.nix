# Qwen4-35B-A3B with images, by transformers on the original weights in float32 on the CPU:
# for each image of barz's texts that show some, its resized pixels and its embeddings, and
# the next-token distributions over the texts, the images in them. What barz's vision
# encoder and its decoder's places for images are measured against. Computed as the texts
# without images are (qwen4-reference.nix); one of these is past 2,051 tokens, where the
# decoder's indexer starts to choose what is attended to. The images are Gemma 4's.
{
  lib,
  callPackage,
  runCommand,
  qwen4-transformers,
  qwen4-35b-a3b-hf,
}:
let
  texts = ../../crates/barz-gen/testdata/qwen4-vision-reference-texts.json;
  images = callPackage ./gemma4-vision-images.nix { };
  # The exact model files read, recorded in the output's index.json.
  model = builtins.toFile "qwen4-vision-reference-model.json" (
    builtins.toJSON {
      inherit (qwen4-35b-a3b-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) qwen4-35b-a3b-hf.files;
    }
  );
in
runCommand "barz-qwen4-vision-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out"
  cp ${texts} "$out/texts.json"
  cp -r ${images} "$out/images"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_qwen4_reference.py} ${qwen4-35b-a3b-hf} ${texts} ${model} "$out" sdpa ${images}
''
