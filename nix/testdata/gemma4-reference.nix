# Gemma 4 E2B's next-token distributions over barz's reference texts, computed by
# transformers on the original weights in float32 on the CPU: the reference barz's runs of
# the model are measured against (crates/barz-gen/tests/gemma4_reference.rs). Reads the
# weights, ~20 GB of memory as float32; about half a minute on an M5.
{
  lib,
  runCommand,
  litert-torch,
  gemma-4-e2b-it-hf,
}:
let
  texts = ../../crates/barz-gen/testdata/gemma4-reference-texts.json;
  # The exact model files read, recorded in the output's index.json.
  model = builtins.toFile "gemma4-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-e2b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-e2b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-reference-testdata" { nativeBuildInputs = [ litert-torch ]; } ''
  mkdir -p "$out"
  cp ${texts} "$out/texts.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_reference.py} ${gemma-4-e2b-it-hf} ${texts} ${model} "$out"
''
