# Renders each case of a JSON file with transformers' apply_chat_template, using a model's
# own chat template. Run by gemma4-chat.nix; usage: hf_chat.py TOKENIZER_DIR CASES OUT
import json
import sys

import transformers

tokenizer_dir, cases_path, out = sys.argv[1:]
tok = transformers.AutoTokenizer.from_pretrained(tokenizer_dir)
cases = json.load(open(cases_path, encoding="utf-8"))
rendered = []
for case in cases:
    text = tok.apply_chat_template(
        case["messages"],
        tools=case.get("tools") or None,
        tokenize=False,
        add_generation_prompt=case.get("add_generation_prompt", False),
        enable_thinking=case.get("enable_thinking", False),
        preserve_thinking=case.get("preserve_thinking", False),
    )
    rendered.append({"name": case["name"], "text": text})
json.dump(rendered, open(f"{out}/expected.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
