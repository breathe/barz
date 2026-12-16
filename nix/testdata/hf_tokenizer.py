# Writes what Hugging Face's tokenizers library makes of each input line under a
# tokenizer.json, after checking that transformers' AutoTokenizer agrees. Run by
# gemma4-tokenizer.nix; usage: hf_tokenizer.py TOKENIZER_DIR OUT INPUT_FILE...
import sys

import tokenizers
import transformers

tokenizer_dir, out, *input_files = sys.argv[1:]
hf = tokenizers.Tokenizer.from_file(f"{tokenizer_dir}/tokenizer.json")
auto = transformers.AutoTokenizer.from_pretrained(tokenizer_dir)

lines = []
for path in input_files:
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read().split("\n")
    if text and text[-1] == "":
        text.pop()
    lines += text

with (
    open(f"{out}/inputs.txt", "w", encoding="utf-8") as inputs,
    open(f"{out}/ids", "w", encoding="utf-8") as ids,
    open(f"{out}/decoded", "w", encoding="utf-8") as decoded,
):
    for line in lines:
        encoded = hf.encode(line, add_special_tokens=False).ids
        via_auto = auto(line, add_special_tokens=False)["input_ids"]
        if encoded != via_auto:
            sys.exit(f"tokenizers and AutoTokenizer differ on {line!r}:\n  {encoded}\n  {via_auto}")
        inputs.write(line + "\n")
        ids.write(" ".join(map(str, encoded)) + "\n")
        decoded.write(hf.decode(encoded, skip_special_tokens=False) + "\n")
    with open(f"{out}/versions", "w") as v:
        v.write(f"tokenizers {tokenizers.__version__}\ntransformers {transformers.__version__}\n")
