# SentencePiece BPE models trained by Google's own trainer on barz's small corpus, and what
# Google's own encoder and decoder make of each test input: the reference barz's tokenizer
# must match exactly. Nothing gated, nothing downloaded; one thread, so training is
# deterministic. Driven through the Python bindings: nixpkgs' spm_train crashes on
# aarch64-darwin (0.2.1), and the bindings are the same library on every system.
#
#   <model>.model         the trained model
#   <model>.ids           spm_encode --output_format=id, one line per input line
#   <model>.pieces        spm_encode --output_format=piece
#   <model>.decoded       spm_decode of the ids
{ lib, runCommand, python3 }:
let
  testdata = ../../crates/barz-gen/testdata;
  common = [
    "--model_type=bpe"
    "--num_threads=1"
    "--normalization_rule_name=identity"
    "--hard_vocab_limit=false"
    "--character_coverage=0.98"
    "--max_sentence_length=100000"
  ];
  # Gemma's choices: bytes for what the vocabulary lacks, no dummy prefix, whitespace kept as
  # it is, turn markers as whole pieces.
  gemmaLike = common ++ [
    "--vocab_size=600"
    "--byte_fallback=true"
    "--add_dummy_prefix=false"
    "--remove_extra_whitespaces=false"
    "--allow_whitespace_only_pieces=true"
    "--split_digits=true"
    "--user_defined_symbols=<start_of_turn>,<end_of_turn>"
  ];
  # SentencePiece's own defaults: a dummy prefix, extra whitespace removed, unknown pieces.
  classic = common ++ [ "--vocab_size=400" ];
in
runCommand "barz-spm-testdata"
  { nativeBuildInputs = [ (python3.withPackages (ps: [ ps.sentencepiece ])) ]; }
  ''
    mkdir -p "$out"
    cp ${testdata}/inputs.txt "$out/inputs.txt"
    train() {
      python3 ${./spm.py} ${testdata}/corpus.txt ${testdata}/inputs.txt "$out" "$@"
      rm "$out/$1.vocab"
    }
    train gemma_like ${lib.escapeShellArgs gemmaLike}
    train classic ${lib.escapeShellArgs classic}
  ''
