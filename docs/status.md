# barz: status

[design.md](design.md) is the target. This page lists only the gaps between it and the
code, grouped by the design's sections, and only for behaviour design.md states: an
undecided idea is an open question in [decisions.md](decisions.md), not a gap. Remove an
item in the commit that closes it, once design.md states what it named, and add one in the
commit that opens or finds it; this file is meant to shrink to nothing. The reasons and
measurements behind an item are in decisions.md; how the code works today is
[how_it_works.md](how_it_works.md).

## Principles

- **Google's Gemma 4 bundle on the GPU: its prefilled cache is not its decoded one.** The
  GPU delegate's int8 cache quantizes the same keys and values differently in its batched
  prefill and one-row decode kernels. The report for LiteRT is drafted
  (`docs/upstream/litert-gpu-int8-cache.md`), not filed; barz's own bundle stays the
  default until it is fixed.

## Models and backends

- **Gemma 4's images on MLX.** The decoder takes text only; the vision models are LiteRT's.
- **Qwen4 on MLX.**

## Conversation, tools and media

- **History does not replace old images with a placeholder or summarise dropped turns**:
  only whole turns go, the oldest first.
- **Retrieval is not begun.**
- **Video only through the agent** (`Agent::send_with`): not the assistant's configuration,
  the C interface, or the camera app.

## Applications and the C interface

- **The assistant opens only LiteRT-LM bundles.** MLX is reached through `CausalLm` and the
  generation API, not the assistant's configuration or the C interface.
- **No Kotlin or Python over the C interface**, and no Swift wrapper of `barz.h` itself
  (Swift wraps only the camera's calls; one for tools written in Swift has no user yet).
- **The camera app**: the photo is one of the video frames, not sharper; a thing that itself
  moves is not followed; memory is not measured in the app; the camera and the screen are
  checked only by hand (the self-test runs without a person; the keyboard does not show
  while a UI test types).

## Local features and tracking

- **LiftFeat's matching is one thread in f64**, the larger part of a GPU frame on the
  iPhone; several threads or f32 wanted.

## Correctness

- **No long-context reference.** The reference texts stop at 982 tokens, and Gemma 4 E2B
  takes 131,072; the long agent conversation design.md describes is not built.
- **Qwen4 has no float reference**; it is measured against LiteRT-LM's own runs.

## Platforms

- **iOS**: the machine's own part of a build (Xcode and its SDK) is outside the
  `ios-build` check's key, so a new Xcode is not noticed until something else changes; the
  simulator's slices are built, not run; old test data is not removed from the phone; no
  App Store packaging (LiteRT's libraries as frameworks).
- **Android is built, not run**: no device yet. The tests on one as `ios-tests` runs them,
  then Kotlin over the C interface and an application. Whether libLiteRt built here and
  Google's accelerator work together on a device is not known until then.

## Reproducibility and distribution

- **x86_64-linux's passes are not shared with the gate** (through the binary cache), and
  aarch64-linux is not checked.
- **No channel** offers LiteRT, barz and the converted models to other repositories (wanted
  when one needs them).
