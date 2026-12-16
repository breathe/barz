# Gemma 4's chat template, as Google publishes it, rendering barz's test conversations through
# transformers' apply_chat_template: the reference barz's Gemma 4 renderer must match string
# for string. Reads only the tokenizer and template files, not the weights.
{ runCommand, litert-torch, gemma-4-e2b-it-hf }:
let
  inherit (gemma-4-e2b-it-hf) files;
  cases = ../../crates/barz-gen/testdata/gemma4-chat-cases.json;
in
runCommand "barz-gemma4-chat-testdata" { nativeBuildInputs = [ litert-torch ]; } ''
  mkdir -p "$out" tok
  cp ${files."tokenizer.json"} tok/tokenizer.json
  cp ${files."tokenizer_config.json"} tok/tokenizer_config.json
  cp ${files."chat_template.jinja"} tok/chat_template.jinja
  cp ${cases} "$out/cases.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_chat.py} tok ${cases} "$out"
''
