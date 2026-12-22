# Qwen4-35B-A3B's next-token distributions over barz's long agent conversation (the one Gemma 4
# is measured on, gemma4-long-reference.nix, rendered with Qwen4's template), by transformers
# on the original weights in float32 on the CPU: the reference barz's runs of the model are
# measured against past 2,051 tokens, where its indexer starts to choose what is attended to.
# Computed as the short texts' is (qwen4-reference.nix).
{
  lib,
  runCommand,
  litert-torch,
  qwen4-transformers,
  qwen4-35b-a3b-hf,
}:
let
  testdata = ../../crates/barz-gen/testdata;
  scripts = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./qwen4_chat.py
      ./qwen4_conversation.py
    ];
  };
  texts = runCommand "barz-qwen4-long-conversation" { nativeBuildInputs = [ litert-torch ]; } ''
    export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    python3 ${scripts}/qwen4_conversation.py ${testdata}/qwen4-chat-template.jinja \
      ${testdata}/gemma4-long-conversation.json "$out"
  '';
  # The exact model files read, recorded in the output's index.json.
  model = builtins.toFile "qwen4-long-reference-model.json" (
    builtins.toJSON {
      inherit (qwen4-35b-a3b-hf) repo commit;
      files = lib.mapAttrs (_: f: f.outputHash) qwen4-35b-a3b-hf.files;
    }
  );
in
runCommand "barz-qwen4-long-reference-testdata" { nativeBuildInputs = [ qwen4-transformers ]; } ''
  mkdir -p "$out"
  cp ${texts} "$out/texts.json"
  cp ${testdata}/gemma4-long-conversation.json "$out/conversation.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_qwen4_reference.py} ${qwen4-35b-a3b-hf} ${texts} ${model} "$out" sdpa
''
