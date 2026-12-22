# The long agent conversation as Qwen4 is given it, rendered with its chat template: the text
# hf_qwen4_reference.py computes over. Run by qwen4-long-reference.nix;
# usage: qwen4_conversation.py TEMPLATE CONVERSATION TEXTS
import json
import sys

from qwen4_chat import render, template_at

template_path, conversation_path, texts_path = sys.argv[1:]
[case] = json.load(open(conversation_path, encoding="utf-8"))
text = render(template_at(template_path), case)
json.dump(
    [{"name": "conversation", "text": text, "conversation": True}],
    open(texts_path, "w", encoding="utf-8"),
    ensure_ascii=False,
)
