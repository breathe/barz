# Draft for LiteRT: on the GPU, a prefill and a decode quantize an int8 cache differently

Not filed. A draft of an issue for github.com/google-ai-edge/LiteRT, with what barz
measured; `docs/design.md` has the history.

## Summary

With `litert-community/gemma-4-E2B-it-litert-lm`'s `gemma-4-E2B-it.litertlm` (its
key-value cache is int8) on the GPU delegate, the logits after a prompt depend on how the
prompt was run: prefilled in one batch (`prefill_128`), or one position at a time through
`decode`. The two part by 3.2 where the largest logit is 24.7. On the CPU the two ways
agree to the bit, and so does a bundle of the same model whose cache is float32, on the
GPU, to 0.0001.

## What was run

- LiteRT at commit 727e05e58ba3779d6c7b35c6a2058ecf5cb903d7 (2026-12-17), built from
  source, with the prebuilt Metal accelerator of the same commit, on an Apple M5, macOS
  27.3. GPU options as LiteRT-LM's for Gemma 4: precision fp32, the cache and
  `param_tensor` as external tensors bound as outputs only, weights converted on the GPU.
- The prompt, 36 tokens: `<bos><|turn>user\nExplain in detail how a bicycle stays upright
  while moving, and why a faster bicycle is steadier than a slow one.<turn|>\n<|turn>model\nA
  bicycle stays`
- Way A: the cache zeroed, each of the 36 tokens through `decode` at positions 0..35.
- Way B: the cache zeroed, the first 35 tokens through `prefill_128` (padded, masked), the
  last through `decode`.
- Compared: the logits after the last token.

| bundle | device | A twice | B twice | A against B |
|---|---|---|---|---|
| Google's (int8 cache) | CPU | 0 | 0 | 0 |
| Google's (int8 cache) | GPU | 0 | 0 | **3.19** of 24.7 |
| barz's conversion (float32 cache) | CPU | 0 | 0 | 0 |
| barz's conversion (float32 cache) | GPU | 0 | 0 | 0.0001 of 28.8 |

(The largest difference of any logit; each way repeats itself exactly.)

## What it looks like

The cache's bytes themselves differ between the two ways, from a single prefilled token
on. Over three prefilled tokens, read back from the GPU after each way: 403 bytes differ
by a sign wrap (127 in one, -128 in the other), 6,402 by one, 3,447 by more. So one of
the two kernels wraps where the other saturates when it writes the quantized keys and
values, and they round differently. (Measured on the LiteRT of 2026-04; the logits'
difference is measured again on the commit above.)

## Why it matters

A runtime that prefills a prompt and then decodes, which is every one, gets logits from
this bundle on the GPU that no single way of running the model gives. The likeliest token
was the same in this example; over a long generation it need not be.

## To reproduce with barz

```sh
BARZ_AGREE_GPU=1 cargo run --release -p barz-gen --features litert --example bundle_agree -- \
    path/to/gemma-4-E2B-it.litertlm \
    '<bos><|turn>user\nExplain in detail how a bicycle stays upright while moving, and why a faster bicycle is steadier than a slow one.<turn|>\n<|turn>model\nA bicycle stays'
```
