# Gemma 4 12B (`gemma4_unified`) next-token distributions over barz's reference texts, by
# transformers on Google's published weights in float32 on the CPU: the reference barz's
# MLX runs of Gemma 4 12B are measured against (crates/barz-gen/tests/gemma4_12b_mlx.rs).
#
# Usage: hf_gemma4_12b_reference.py MODEL_DIR TEXTS FILES_JSON OUT
#
# Teacher-forced: one forward pass over each text on the CPU, the bfloat16 weights loaded as
# float32 (~48 GB RAM) and computed in float32 with eager attention. Output format is identical
# to hf_reference.py (`index.json` + `{name}.top`).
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

texts = json.load(open(texts_path, encoding="utf-8"))
index = []
for case in texts:
    name, text = case["name"], case["text"]
    # Each text starts with "<bos>" written out; the tokenizer adds nothing of its own.
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if ids[0] != tokenizer.bos_token_id:
        sys.exit(f"{name}: the text does not start with <bos>")
    t0 = time.monotonic()
    input_ids = torch.tensor([ids])
    logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False).logits
    logits = logits[0, :-1].to(torch.float32)  # position p predicts token p + 1
    lse = torch.logsumexp(logits, dim=-1)
    logprobs = logits - lse[:, None]
    target = torch.tensor(ids[1:])
    target_logprob = logprobs.gather(1, target[:, None])[:, 0]
    top_lp, top_ids = logprobs.topk(TOP_K, dim=-1)
    records = torch.stack([top_ids.to(torch.int32).view(torch.float32), top_lp], dim=-1)
    with open(f"{out}/{name}.top", "wb") as f:
        f.write(records.contiguous().numpy().astype("<f4").tobytes())
    top1 = (top_ids[:, 0] == target).float().mean().item()
    nll = -target_logprob.mean().item()
    print(f"{name}: {len(ids)} tokens, {time.monotonic() - t0:.1f} s, nll {nll:.4f}, top-1 {top1:.3f}", flush=True)
    index.append(
        {
            "name": name,
            "ids": ids,
            "target_logprob": target_logprob.tolist(),
            "logsumexp": lse.tolist(),
            "top": f"{name}.top",
        }
    )

texts_sha256 = hashlib.sha256(open(texts_path, "rb").read()).hexdigest()
json.dump(
    {
        "top_k": TOP_K,
        "model": json.load(open(files_path)),
        "texts_sha256": texts_sha256,
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
        "dtype": "float32",
        "texts": index,
    },
    open(f"{out}/index.json", "w"),
    indent=1,
)
