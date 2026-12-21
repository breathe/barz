# Qwen4-35B-A3B's next-token distributions over barz's reference texts, computed by
# transformers on the original weights in float32 on the CPU, one decoder layer at a time:
# the reference barz's runs of the model are measured against. Reads the 114 GB of weights
# once; a layer in float32 is a few GB of memory.
{
  lib,
  runCommand,
  qwen4-transformers,
  qwen4-35b-a3b-hf,
}:
let
  texts = ../../crates/barz-gen/testdata/qwen4-reference-texts.json;
  # The exact model files read, recorded in the output's index.json.
  model = builtins.toFile "qwen4-reference-model.json" (
    builtins.toJSON {
      inherit (qwen4-35b-a3b-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) qwen4-35b-a3b-hf.files;
    }
  );
in
runCommand "barz-qwen4-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out"
  cp ${texts} "$out/texts.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_qwen4_reference.py} ${qwen4-35b-a3b-hf} ${texts} ${model} "$out"
''
