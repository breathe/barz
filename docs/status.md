# barz: status

These are the remaining gaps in the [design](design.md).

## Principles

- **Google's Gemma 4 bundle on the GPU: its prefilled cache is not its decoded one.** A prefill
  rounds its layers' inputs to 8 bits where a decode does not, and the model, trained with fixed
  8-bit steps, answers to smaller differences still (decisions.md, 2026-12-23). No setting makes
  the two agree; barz's own bundle, where they do, stays the default.
- **Gemma 4 12B at 8 bits on MLX: direct `CausalLm::truncate(1)` back to `<bos>` departs
  from a fresh `<bos>` cache on some continuations.** Despite bit-exact diverging tails,
  reusing `<bos>` from an 899-token prefill via direct `truncate(1)` scored `KL 4.84` (top-1
  `0.40` vs float32) on one continuation and `KL 0.0182` on another (decisions.md,
  2026-12-24). `Session` avoids this path by replaying from `0` whenever rewinding a
  rewindable cache would keep only one token (decisions.md, 2026-12-25).

## Models and backends

- **Qwen4 on MLX** requires the original weights even for 4-bit and 8-bit inference.
  It quantizes them at load time and cannot load a pre-quantized checkpoint.

## Applications and the C interface

- **No Kotlin over the C interface**, and no Swift wrapper of `barz.h` itself
  (Swift wraps only the camera's calls; one for tools written in Swift has no user yet).
- **The camera app**: the photo is one of the video frames, not sharper; a thing that itself
  moves is not followed (decisions.md, 2026-12-29: a frozen frame-0 LiftFeat dense template
  reaches an unconstrained oracle ceiling of `13.1%` on moved frames, so following moving
  objects requires a stronger model); the live camera is still checked only by hand (isolated simulator
  presentation checks run in `ios-sim-tests`, and saved-picture `barz-dev ios app selftest`
  and camera-free `barz-dev ios app screens` exist, though `screens` is started by hand and the
  keyboard does not show while a UI test types).

## Platforms

- **iOS**: old test data is not removed from the phone. App Store packaging
  (LiteRT's libraries as frameworks) is missing.
- **Android is built, not run**: no device yet. The tests on one as `ios-tests` runs them,
  then Kotlin over the C interface and an application. Whether libLiteRt built here and
  Google's accelerator work together on a device is not known until then.

## Reproducibility and distribution

- **aarch64-linux is not checked**: no machine is set up to.
- **No channel** offers LiteRT, barz and the converted models to other repositories (wanted
  when one needs them).
