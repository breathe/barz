# Qwen4's chat template as its LiteRT-LM bundle carries it (kept beside the cases; a test
# checks it is the bundle's), rendering barz's test conversations through Jinja as
# transformers sets it up: the reference barz's Qwen4 renderer must match string for string.
# It is checked here against what LiteRT-LM itself rendered for four of them.
{ runCommand, litert-torch }:
let
  testdata = ../../crates/barz-gen/testdata;
in
runCommand "barz-qwen4-chat-testdata" { nativeBuildInputs = [ litert-torch ]; } ''
  mkdir -p "$out"
  cp ${testdata}/qwen4-chat-template.jinja "$out/template.jinja"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./qwen4_chat.py} ${testdata}/qwen4-chat-template.jinja \
    ${testdata}/qwen4-chat-cases.json ${testdata}/qwen4-chat-litertlm.json "$out"
''
