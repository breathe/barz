# Gemma 4's own tokenizer (tokenizer.json, as Google publishes it) and what Hugging Face's
# tokenizers library and transformers make of barz's test inputs under it: the reference
# barz's tokenizer must match for Gemma 4. Reads only the tokenizer files, not the weights.
{ runCommand, litert-torch, gemma-4-e2b-it-hf }:
let
  inherit (gemma-4-e2b-it-hf) files;
  testdata = ../../crates/barz-gen/testdata;
in
runCommand "barz-gemma4-tokenizer-testdata" { nativeBuildInputs = [ litert-torch ]; } ''
  mkdir -p "$out" tok
  cp ${files."tokenizer.json"} tok/tokenizer.json
  cp ${files."tokenizer_config.json"} tok/tokenizer_config.json
  cp ${files."tokenizer.json"} "$out/tokenizer.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_tokenizer.py} tok "$out" \
    ${testdata}/inputs.txt ${testdata}/chat.txt ${testdata}/corpus.txt
''
