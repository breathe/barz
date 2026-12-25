# Gemma 4 12B (`gemma4_unified`) next-token distributions past its 1,024 sliding window,
# computed by transformers 5.27.1 on Google's published weights in float32 on the CPU.
#
# Usage: hf_gemma4_12b_sliding_reference.py MODEL_DIR TEXTS FILES_JSON OUT
#
# Concatenates `long` (982 tokens) and `prose` (without its leading `<bos>`) from TEXTS
# into a single ~1,315-token text so sliding-attention layers evict ~290 positions past
# `sliding_window = 1024`. Writes `index.json` + `sliding.top` in the same format as
# `hf_gemma4_12b_reference.py` (all positions recorded, so tests can check both prefill
# across the 1,024 boundary and single-token decoding past 1,024).
import hashlib
import json
import sys
import time

import torch
import transformers

TOP_K = 64

model_dir, texts_path, files_path, out = sys.argv[1:]
torch.manual_seed(0)
torch.set_grad_enabled(False)

start = time.monotonic()
tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
model = transformers.Gemma4UnifiedForConditionalGeneration.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager", use_kernels=False
)
model.eval()
print(f"loaded {type(model).__name__} in {time.monotonic() - start:.0f} s", flush=True)

texts = {case["name"]: case["text"] for case in json.load(open(texts_path, encoding="utf-8"))}
long_text = texts["long"]
prose_body = texts["prose"]
if prose_body.startswith("<bos>"):
    prose_body = prose_body[len("<bos>") :]
combined = long_text + "\n\n" + prose_body

ids = tokenizer(combined, add_special_tokens=False)["input_ids"]
if ids[0] != tokenizer.bos_token_id:
    sys.exit("sliding: the text does not start with <bos>")
if len(ids) <= 1200:
    sys.exit(f"sliding: expected > 1200 tokens past sliding_window=1024, got {len(ids)}")

t0 = time.monotonic()
input_ids = torch.tensor([ids])
logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False).logits
logits = logits[0, :-1].to(torch.float32)
lse = torch.logsumexp(logits, dim=-1)
logprobs = logits - lse[:, None]
target = torch.tensor(ids[1:])
target_logprob = logprobs.gather(1, target[:, None])[:, 0]
top_lp, top_ids = logprobs.topk(TOP_K, dim=-1)
records = torch.stack([top_ids.to(torch.int32).view(torch.float32), top_lp], dim=-1)
with open(f"{out}/sliding.top", "wb") as f:
    f.write(records.contiguous().numpy().astype("<f4").tobytes())
top1 = (top_ids[:, 0] == target).float().mean().item()
nll = -target_logprob.mean().item()
print(f"sliding: {len(ids)} tokens, {time.monotonic() - t0:.1f} s, nll {nll:.4f}, top-1 {top1:.3f}", flush=True)

texts_sha256 = hashlib.sha256(open(texts_path, "rb").read()).hexdigest()
json.dump(
    [{"name": "sliding", "text": combined}],
    open(f"{out}/texts.json", "w", encoding="utf-8"),
    indent=1,
)
json.dump(
    {
        "top_k": TOP_K,
        "model": json.load(open(files_path)),
        "texts_sha256": texts_sha256,
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
        "dtype": "float32",
        "texts": [
            {
                "name": "sliding",
                "ids": ids,
                "target_logprob": target_logprob.tolist(),
                "logsumexp": lse.tolist(),
                "top": "sliding.top",
            }
        ],
    },
    open(f"{out}/index.json", "w"),
    indent=1,
)
