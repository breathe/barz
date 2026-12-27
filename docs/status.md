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
- **Gemma 4 12B at 8 bits on MLX: direct `CausalLm::truncate(1)` back to `<bos>` departs
  from a fresh `<bos>` cache on some continuations.** Despite bit-exact diverging tails,
  reusing `<bos>` from an 899-token prefill via direct `truncate(1)` scored `KL 4.84` (top-1
  `0.40` vs float32) on one continuation and `KL 0.0182` on another (decisions.md,
  2026-12-24). `Session` avoids this path by replaying from `0` whenever rewinding a
  rewindable cache would keep only one token (decisions.md, 2026-12-25).

## Models and backends

- **Qwen4 on MLX runs from the published weights alone.**
- **Gemma 4 audio**: implemented for Gemma 4 12B on MLX (16 kHz mono files up to 30 s) in
  `barz-gen` and `barz-agent`; `barz.h` has no `barz_send_audio` entry point yet, and Gemma 4
  E2B audio (Conformer + mel on MLX, then LiteRT / iPhone) is not yet implemented.

## Applications and the C interface

- **No Kotlin over the C interface**, and no Swift wrapper of `barz.h` itself
  (Swift wraps only the camera's calls; one for tools written in Swift has no user yet).
- **The camera app**: the photo is one of the video frames, not sharper; a thing that itself
  moves is not followed; the live camera is still checked only by hand (isolated simulator
  presentation checks run in `ios-sim-tests`, and saved-picture `barz-dev ios app selftest`
  and camera-free `barz-dev ios app screens` exist, though `screens` is started by hand and the
  keyboard does not show while a UI test types).

## Platforms

- **iOS**: the simulator's Rust test slices are built, not run (`BarzCamera` runs
  `--selftest-events` on a simulator in `ios-sim-tests`); old test data is not removed from the
  phone; no App Store packaging (LiteRT's libraries as frameworks).
- **Android is built, not run**: no device yet. The tests on one as `ios-tests` runs them,
  then Kotlin over the C interface and an application. Whether libLiteRt built here and
  Google's accelerator work together on a device is not known until then.

## Reproducibility and distribution

- **aarch64-linux is not checked**: no machine is set up to.
- **No channel** offers LiteRT, barz and the converted models to other repositories (wanted
  when one needs them).
