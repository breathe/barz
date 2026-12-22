# Renders each case of a JSON file with Qwen4's chat template as its LiteRT-LM bundle carries
# it, through transformers' Jinja environment (its `tojson` is Python's json.dumps, as
# LiteRT-LM's is), after writing each message as LiteRT-LM's messages are written: content a
# list of typed items, a tool's result an item of its own, thinking as `reasoning_content`.
# Checks first that this gives what LiteRT-LM itself rendered for the cases it was asked
# (FIXTURES, each with its `text`). Run by qwen4-chat.nix;
# usage: qwen4_chat.py TEMPLATE CASES FIXTURES OUT
import json
import sys

from transformers.utils.chat_template_utils import _compile_jinja_template


def items(content):
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [{"type": "image"} if part["type"] == "image_url" else part for part in content]


def result(content):
    """A tool's result given as text: the object or list it is, or the text."""
    if not isinstance(content, str):
        return items(content)
    try:
        read = json.loads(content)
    except ValueError:
        read = None
    return [{"type": "tool_response", "response": read if isinstance(read, (dict, list)) else content}]


def theirs(message):
    made = {"role": message["role"]}
    if message["role"] == "tool":
        made["content"] = result(message.get("content"))
        return made
    made["content"] = items(message.get("content"))
    if message.get("reasoning") is not None:
        made["reasoning_content"] = message["reasoning"]
    made["tool_calls"] = message.get("tool_calls") or []
    return made


def render(template, case):
    return template.render(
        messages=[theirs(m) for m in case["messages"]],
        tools=case.get("tools") or None,
        add_generation_prompt=case.get("add_generation_prompt", False),
        enable_thinking=case.get("enable_thinking", False),
        **({"reasoning_effort": case["reasoning_effort"]} if "reasoning_effort" in case else {}),
        preserve_thinking=case.get("preserve_thinking", False),
    )


def template_at(path):
    return _compile_jinja_template(open(path, encoding="utf-8").read())


if __name__ == "__main__":
    template_path, cases_path, fixtures_path, out = sys.argv[1:]
    template = template_at(template_path)
    fixtures = json.load(open(fixtures_path, encoding="utf-8"))
    for case in fixtures:
        text = render(template, case)
        if text != case["text"]:
            sys.exit(f"{case['name']}: LiteRT-LM rendered\n{case['text']!r}\nand this\n{text!r}")

    cases = json.load(open(cases_path, encoding="utf-8")) + fixtures
    rendered = [{"name": case["name"], "text": render(template, case)} for case in cases]
    json.dump(cases, open(f"{out}/cases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(rendered, open(f"{out}/expected.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
