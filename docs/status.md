# barz: status

[design.md](design.md) is the target. This page lists only the gaps between it and the
code, grouped by the design's sections. Remove an item in the commit that closes it, and add
one in the commit that opens or finds it; this file is meant to shrink to nothing. The
reasons and measurements behind an item are in [decisions.md](decisions.md).

## Backends and generation

- **Forced runs of a grammar are decoded one token at a time**, not fed through prefill.
  (Whether to is an open question in decisions.md.)

## LiteRT and bundles

- **Google's Gemma 4 bundle on the GPU: its prefilled cache is not its decoded one.** The
  GPU delegate's int8 cache quantizes the same keys and values differently in its batched
  prefill and one-row decode kernels. The report for LiteRT is drafted
  (`docs/upstream/litert-gpu-int8-cache.md`), not filed; barz's own bundle stays the
  default until it is fixed.

## MLX

- **Gemma 4's images on MLX.** The decoder takes text only; the vision models are LiteRT's.
- **Qwen4 on MLX.**
- **The assistant opens only LiteRT-LM bundles.** MLX is reached through `CausalLm` and
  the generation API, not the assistant's configuration or the C interface.

## Correctness

- **Prefill against decode, measured apart.** The reference measure prefills only the long
  text, once, 64 tokens from its end; it should cut at points through every text, past the
  window too, and set each cut's next-token distribution against the reference and against
  the same model's decoded distribution there.
- **No long-context reference.** The reference texts stop at 982 tokens, and Gemma 4 E2B
  takes 131,072. Wanted: an agent conversation of a dozen turns and more, with tool calls
  and results, at 16k and 32k tokens in the model's chat template, by transformers in
  float32 in chunks; measured by depth (0–1k, 1–4k, 4–16k, 16–32k), and at every tool call
  whether the model starts it and makes it.
- **Qwen4 has no float reference**; it is measured against LiteRT-LM's own runs.

## Conversation and the agent

- **Retrieval (RAG), with ephemeral parts**, is not begun: retrieved context as a
  transcript part marked ephemeral and rendered last, next to the message it serves, so
  dropping it next turn rebuilds only the tail of the cache.
- **History does not yet replace old images with a placeholder or summarise dropped
  turns** (by the model), though images cost the most context and memory on a device.

## Applications and the C interface

- **Video only through the agent** (`Agent::send_with`): not the assistant's configuration,
  the C interface, or the camera app.
- **No Kotlin or Python over the C interface**, which Android and scripts need, and no Swift
  wrapper of `barz.h` itself (Swift wraps only the camera's calls; one for tools written in
  Swift has no user yet).
- **The camera app**: the camera and the screen are checked only by hand (the self-test runs
  without a person; the keyboard does not show while a UI test types); no photo sharper than
  the video frame; memory not measured in the app; a thing that itself moves is not
  followed.

## Local features and box tracking

- **LiftFeat's matching is one thread in f64**, the larger part of a GPU frame on the
  iPhone; several threads or f32 wanted.

## Model conversion

- **No channel** offers LiteRT, barz and the converted models to other repositories (wanted
  when one needs them).

## Platforms

- **iOS**: the machine's own part of a build (Xcode and its SDK) is outside the
  `ios-build` check's key, so a new Xcode is not noticed until something else changes; the
  simulator's slices are built, not run; old test data is not removed from the phone; no
  App Store packaging (LiteRT's libraries as frameworks).
- **Android is built, not run**: no device yet. The tests on one as `ios-tests` runs them,
  then Kotlin over the C interface and an application. Whether libLiteRt built here and
  Google's accelerator work together on a device is not known until then.

## Build

- **x86_64-linux's passes are not shared with the gate** (through the binary cache), and
  aarch64-linux is not checked.
