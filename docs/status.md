# barz: status

[design.md](design.md) is the target. This page lists only the gaps between it and the
code, grouped by the design's sections, and only for behaviour design.md states: an
undecided idea is an open question in [decisions.md](decisions.md), not a gap. Remove an
item in the commit that closes it, once design.md states what it named, and add one in the
commit that opens or finds it; this file is meant to shrink to nothing. The reasons and
measurements behind an item are in decisions.md; how the code works today is
[how_it_works.md](how_it_works.md).

## Principles

- **Google's Gemma 4 bundle on the GPU: its prefilled cache is not its decoded one.** A prefill
  rounds its layers' inputs to 8 bits where a decode does not, and the model, trained with fixed
  8-bit steps, answers to smaller differences still (decisions.md, 2026-12-23). No setting makes
  the two agree; barz's own bundle, where they do, stays the default.
- **Gemma 4 12B at 8 bits on MLX: cutting a long prefill back to `<bos>` (`cut = 1`) departs
  from a fresh `<bos>` cache on some continuations.** Despite bit-exact diverging tails,
  reusing `<bos>` from an 899-token prefill scored `KL 4.84` (top-1 `0.40` vs float32) on one
  continuation and `KL 0.0182` on another (decisions.md, 2026-12-24). This is the path
  `Session` takes when a long conversation is followed by an unrelated prompt sharing only
  `<bos>`; measuring real `Session` prompts and deciding whether `keep == 1` should replay
  from `0` is open in [decisions.md](decisions.md).

## Models and backends

- **Gemma 4 12B on MLX runs text only.** Its encoder-free vision embedder (`48×48` patches)
  and block-bidirectional attention over image spans are not yet implemented; image embeddings
  are refused at the decoder.
- **Qwen4 on MLX runs from the published weights alone.**

## Applications and the C interface

- **No Kotlin or Python over the C interface**, and no Swift wrapper of `barz.h` itself
  (Swift wraps only the camera's calls; one for tools written in Swift has no user yet).
- **The camera app**: the photo is one of the video frames, not sharper; a thing that itself
  moves is not followed; the camera and the screen are
  checked only by hand (the self-test runs without a person; the keyboard does not show
  while a UI test types).

## Platforms

- **iOS**: the simulator's slices are built, not run; old test data is not removed from the
  phone; no App Store packaging (LiteRT's libraries as frameworks).
- **Android is built, not run**: no device yet. The tests on one as `ios-tests` runs them,
  then Kotlin over the C interface and an application. Whether libLiteRt built here and
  Google's accelerator work together on a device is not known until then.

## Reproducibility and distribution

- **aarch64-linux is not checked**: no machine is set up to.
- **No channel** offers LiteRT, barz and the converted models to other repositories (wanted
  when one needs them).
