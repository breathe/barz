# Gemma 4 12B's chat template, as Google publishes it, rendering barz's test conversations
# through transformers' apply_chat_template (both string and token ids): verifies barz's
# RenderOptions::from_dir + render_with_options + prompt_with_options match string for string
# and token for token. Reads only the 3 small tokenizer/template files, not the weights.
{ runCommand, litert-torch, gemma-4-12b-it-hf }:
let
  inherit (gemma-4-12b-it-hf) files;
  baseCases = ../../crates/barz-gen/testdata/gemma4-chat-cases.json;
  extraCases = ../../crates/barz-gen/testdata/gemma4-12b-chat-cases.json;
in
runCommand "barz-gemma4-12b-chat-testdata" { nativeBuildInputs = [ litert-torch ]; } ''
  mkdir -p "$out" tok
  cp ${files."tokenizer.json"} tok/tokenizer.json
  cp ${files."tokenizer_config.json"} tok/tokenizer_config.json
  cp ${files."chat_template.jinja"} tok/chat_template.jinja
  cp ${files."tokenizer.json"} "$out/tokenizer.json"
  cp ${files."chat_template.jinja"} "$out/chat_template.jinja"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_gemma4_12b_chat.py} tok ${baseCases} ${extraCases} "$out"
''
