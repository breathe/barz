# Gemma 4 12B's next-token distributions over barz's reference texts, computed by
# transformers 5.27.1 on Google's published weights in float32 on the CPU: the reference
# barz's MLX runs of Gemma 4 12B are measured against (crates/barz-gen/tests/gemma4_12b_mlx.rs).
# Reads the 22.3 GiB BF16 weights (~48 GB as float32).
{
  lib,
  runCommand,
  qwen4-transformers,
  gemma-4-12b-it-hf,
}:
let
  texts = ../../crates/barz-gen/testdata/gemma4-reference-texts.json;
  # The exact model files read, recorded in the output's index.json.
  model = builtins.toFile "gemma4-12b-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-12b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-12b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-12b-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out"
  cp ${texts} "$out/texts.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_gemma4_12b_reference.py} ${gemma-4-12b-it-hf} ${texts} ${model} "$out"
''
