# Gemma 4's next-token distributions over barz's long agent conversation, by transformers in
# float32 on the CPU: the conversation rendered with the model's own chat template, run in
# chunks through transformers' own cache (a whole pass of some 26,000 tokens would hold
# every layer's attention scores at once), after checking on its start that chunked and
# whole agree. Written as hf_reference.py writes the reference texts, so the same reader
# takes it, with where the model's own writing is: each span from the start of a model
# turn, or from the end of the tool results it called for, to the token that ends it
# (`<|tool_response>`, handing over to the tools, or `<turn|>`), inclusive.
#
# Run by gemma4-long-reference.nix; usage:
#   hf_long_reference.py MODEL_DIR CONVERSATION FILES_JSON OUT
import hashlib
import json
import sys
import time

import torch
import transformers

TOP_K = 64
CHUNK = 1024
CHECKED = 2048

model_dir, conversation_path, files_path, out = sys.argv[1:]
torch.manual_seed(0)
torch.set_grad_enabled(False)

start = time.monotonic()
tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
model = transformers.Gemma4ForConditionalGeneration.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager"
)
model.eval()
print(f"loaded {type(model).__name__} in {time.monotonic() - start:.0f} s", flush=True)

[case] = json.load(open(conversation_path, encoding="utf-8"))
text = tokenizer.apply_chat_template(case["messages"], tools=case["tools"], tokenize=False)
ids = tokenizer(text, add_special_tokens=False)["input_ids"]
if ids[0] != tokenizer.bos_token_id:
    sys.exit("the conversation does not start with <bos>")
print(f"{case['name']}: {len(ids)} tokens", flush=True)


def token(piece):
    [i] = tokenizer.convert_tokens_to_ids([piece])
    return i


turn_open, turn_close = token("<|turn>"), token("<turn|>")
response_open, response_close = token("<|tool_response>"), token("<tool_response|>")
model_line = tokenizer("model\n", add_special_tokens=False)["input_ids"]

# The model's own spans: [first, last] token indices.
spans = []
i = 0
while i < len(ids):
    if ids[i] == turn_open and ids[i + 1 : i + 1 + len(model_line)] == model_line:
        first = i + 1 + len(model_line)
        while True:
            last = first
            while ids[last] not in (response_open, turn_close):
                last += 1
            spans.append([first, last])
            if ids[last] == turn_close:
                i = last
                break
            # The tool results, then the model writes again after the last of them.
            j = last
            while ids[j] != turn_close and not (ids[j] == response_close and ids[j + 1] != response_open):
                j += 1
            if ids[j] == turn_close:
                i = j
                break
            first = j + 1
    i += 1
calls = sum(1 for a, _ in spans if tokenizer.convert_ids_to_tokens(ids[a]) == "<|tool_call>")
print(f"{len(spans)} spans the model writes, {calls} of them tool calls", flush=True)


def run(input_ids, cache=None):
    out = model(
        input_ids=input_ids,
        attention_mask=None,
        past_key_values=cache,
        use_cache=cache is not None,
    )
    return out.logits[0].to(torch.float32), out.past_key_values


# Chunked as whole: the start both ways.
whole, _ = run(torch.tensor([ids[:CHECKED]]))
cache = transformers.DynamicCache(config=model.config.get_text_config())
parts = []
for at in range(0, CHECKED, CHUNK):
    logits, cache = run(torch.tensor([ids[at : at + CHUNK]]), cache)
    parts.append(logits)
chunked = torch.cat(parts)
whole, chunked = torch.log_softmax(whole, -1), torch.log_softmax(chunked, -1)
# Held to a bound over the tokens the reference keeps, and by KL over all of them: the largest
# gap anywhere is at a token of no consequence (one of probability 3e-16, once, by 1.0e-3).
kept = whole.topk(TOP_K, dim=-1).indices
gap = (whole - chunked).gather(1, kept).abs().max().item()
kl = (whole.exp() * (whole - chunked)).sum(-1).max().item()
print(
    f"chunked against whole over the first {CHECKED} tokens: largest log-probability gap {gap:.2e} "
    f"over the top {TOP_K}, {(whole - chunked).abs().max().item():.2e} over all; largest KL {kl:.1e}",
    flush=True,
)
if not (gap <= 1e-3 and kl <= 1e-5):
    sys.exit(f"chunked and whole differ by {gap}, KL {kl}")
del whole, chunked, parts, kept

t0 = time.monotonic()
cache = transformers.DynamicCache(config=model.config.get_text_config())
tops, target = [], []
for at in range(0, len(ids), CHUNK):
    logits, cache = run(torch.tensor([ids[at : at + CHUNK]]), cache)
    logprobs = torch.log_softmax(logits, -1)
    # Position p predicts token p + 1; the last position predicts nothing here.
    upto = min(at + CHUNK, len(ids) - 1) - at
    lp = logprobs[:upto]
    nxt = torch.tensor(ids[at + 1 : at + 1 + upto])
    target.append(lp.gather(1, nxt[:, None])[:, 0])
    top_lp, top_ids = lp.topk(TOP_K, dim=-1)
    tops.append(torch.stack([top_ids.to(torch.int32).view(torch.float32), top_lp], dim=-1))
    print(f"  {at + CHUNK} of {len(ids)} in {time.monotonic() - t0:.0f} s", flush=True)
target = torch.cat(target)
records = torch.cat(tops)
name = "conversation"
with open(f"{out}/{name}.top", "wb") as f:
    f.write(records.contiguous().numpy().astype("<f4").tobytes())
print(f"nll {-target.mean().item():.4f}, {time.monotonic() - t0:.0f} s", flush=True)

json.dump([{"name": name, "text": text}], open(f"{out}/texts.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(
    {
        "top_k": TOP_K,
        "model": json.load(open(files_path)),
        "conversation_sha256": hashlib.sha256(open(conversation_path, "rb").read()).hexdigest(),
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
        "dtype": "float32",
        "chunk": CHUNK,
        "chunked_against_whole": gap,
        "chunked_against_whole_kl": kl,
        "texts": [
            {
                "name": name,
                "ids": ids,
                "target_logprob": target.tolist(),
                "top": f"{name}.top",
                "spans": spans,
            }
        ],
    },
    open(f"{out}/index.json", "w"),
    indent=1,
)
