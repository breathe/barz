# Trains SentencePiece models on a corpus and writes what Google's encoder and decoder make
# of each input line. Run by spm.nix; usage: spm.py CORPUS INPUTS OUT NAME [TRAINER_FLAG ...]
import sys

import sentencepiece as spm

corpus, inputs, out, name, *flags = sys.argv[1:]
prefix = f"{out}/{name}"
options = dict(flag.removeprefix("--").split("=", 1) for flag in flags)
spm.SentencePieceTrainer.train(input=corpus, model_prefix=prefix, minloglevel=1, **options)

sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
with open(inputs, encoding="utf-8", newline="") as f:
    lines = f.read().split("\n")
if lines and lines[-1] == "":
    lines.pop()

with (
    open(f"{prefix}.ids", "w", encoding="utf-8") as ids,
    open(f"{prefix}.pieces", "w", encoding="utf-8") as pieces,
    open(f"{prefix}.decoded", "w", encoding="utf-8") as decoded,
):
    for line in lines:
        encoded = sp.encode(line, out_type=int)
        ids.write(" ".join(map(str, encoded)) + "\n")
        pieces.write(" ".join(sp.encode(line, out_type=str)) + "\n")
        decoded.write(sp.decode(encoded) + "\n")
