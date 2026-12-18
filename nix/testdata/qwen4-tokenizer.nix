# Qwen4's vocabulary as a Hugging Face tokenizer.json (the model's `tokenizer-compat`), and
# what Hugging Face's tokenizers library makes of barz's test inputs under it: the reference
# barz's tokenizer must match for Qwen4, from the tokenizer its bundle carries. transformers'
# AutoTokenizer is not asked: the model's own tokenizer class is code of its repository.
{ runCommand, litert-torch, qwen4-35b-a3b-hf }:
let
  inherit (qwen4-35b-a3b-hf) files;
  testdata = ../../crates/barz-gen/testdata;
in
runCommand "barz-qwen4-tokenizer-testdata" { nativeBuildInputs = [ litert-torch ]; } ''
  mkdir -p "$out" tok
  cp ${files."tokenizer-compat/tokenizer.json"} tok/tokenizer.json
  cp ${files."tokenizer-compat/tokenizer.json"} "$out/tokenizer.json"
  export HOME="$TMPDIR" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python3 ${./hf_tokenizer.py} tok "$out" \
    ${testdata}/inputs.txt ${testdata}/chat.txt ${testdata}/corpus.txt
''
