# Gemma 4 E2B's next-token distributions over barz's long agent conversation (some 30,000
# tokens of tool calls and their results, crates/barz-gen/testdata/gemma4-long-conversation.json),
# by transformers on the given weights in float32 on the CPU, in chunks through its own cache:
# the reference barz's runs of the model are measured against at depth
# (crates/barz-gen/tests/gemma4_long.rs). Reads the weights, about 20 GB of memory.
{
  lib,
  runCommand,
  litert-torch,
  gemma-4-e2b-it-hf,
}:
let
  conversation = ../../crates/barz-gen/testdata/gemma4-long-conversation.json;
  # The exact model files read, recorded in the output's index.json.
  model = builtins.toFile "gemma4-long-reference-model.json" (
    builtins.toJSON {
      inherit (gemma-4-e2b-it-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) gemma-4-e2b-it-hf.files;
    }
  );
in
runCommand "barz-gemma4-long-reference-testdata" { nativeBuildInputs = [ litert-torch ]; } ''
  mkdir -p "$out"
  cp ${conversation} "$out/conversation.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_long_reference.py} ${gemma-4-e2b-it-hf} ${conversation} ${model} "$out"
''
