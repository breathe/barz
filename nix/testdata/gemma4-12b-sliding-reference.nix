# Gemma 4 12B's next-token distributions past its 1,024 sliding window (~1,315 tokens),
# computed by transformers 5.27.1 in float32 on the CPU. Separate from
# `gemma4-12b-reference.nix` so adding this check does not invalidate the 7-text reference.
{
  lib,
  runCommand,
  qwen4-transformers,
  gemma-4-12b-it-hf,
}:
let
  texts = ../../crates/barz-gen/testdata/gemma4-reference-texts.json;
  model = builtins.toFile "gemma4-12b-sliding-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-12b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-12b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-12b-sliding-reference-testdata"
  { nativeBuildInputs = [ qwen4-transformers ]; }
  ''
    mkdir -p "$out"
    export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python3 ${./hf_gemma4_12b_sliding_reference.py} ${gemma-4-12b-it-hf} ${texts} ${model} "$out"
  ''
