# Renders each case from base + extra JSON files with Gemma 4 12B's chat_template.jinja
# through transformers' apply_chat_template, recording both the rendered string and the exact
# token ids. Run by gemma4-12b-chat.nix; usage:
#   hf_gemma4_12b_chat.py TOKENIZER_DIR BASE_CASES EXTRA_CASES OUT
import json
import sys

import transformers

tokenizer_dir, base_path, extra_path, out = sys.argv[1:]
tok = transformers.AutoTokenizer.from_pretrained(tokenizer_dir)
cases = json.load(open(base_path, encoding="utf-8")) + json.load(open(extra_path, encoding="utf-8"))
json.dump(cases, open(f"{out}/cases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

rendered = []
for case in cases:
    kwargs = dict(
        tools=case.get("tools") or None,
        add_generation_prompt=case.get("add_generation_prompt", False),
        enable_thinking=case.get("enable_thinking", False),
        preserve_thinking=case.get("preserve_thinking", False),
    )
    text = tok.apply_chat_template(case["messages"], tokenize=False, **kwargs)
    enc = tok.apply_chat_template(case["messages"], tokenize=True, **kwargs)
    if isinstance(enc, list):
        ids = enc
    else:
        ids = list(enc["input_ids"])
    rendered.append({"name": case["name"], "text": text, "ids": ids})
json.dump(rendered, open(f"{out}/expected.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
