# Agent instructions

Before changing documentation, run `provable guide docs` and follow it.

Barz keeps open questions with the decision history so the evidence stays together.
The status page lists only gaps in the design.

- `docs/design.md` is the target: the shape barz is meant to have, short, written so that
  work can move toward it without being told each step. It does not say what is built. A
  change to what barz should do changes the design first, deliberately.
- `docs/how_it_works.md` explains how barz works as implemented, following the data and
  control flow; update it in the same commit as a change to the mechanisms it describes.
  Keep the intended architecture in design.md, the reasons in decisions.md, the gaps in
  status.md; link between them rather than repeat.
- `docs/status.md` says where the code falls short of the design, and nothing else, only
  for behaviour design.md states (an undecided idea is an open question in decisions.md).
  It stays small and is meant to shrink: whoever closes a gap removes its entry in the
  same commit, and whoever finds or opens one adds it. An entry is removed only once
  design.md states the behaviour it named, so closing a gap never deletes its specification.
- `docs/decisions.md` holds the settled choices, each with its reason, dated, and what was
  tried and dropped; read a subject's entries before designing in it. A decision and the
  measurement behind it go there, and a measurement names the commit, the machine and the
  command that reproduce it ("Measured at `<commit>` on <machine>: `<command>`"). A
  benchmark a decision rests on is committed with it, as an example or a scenario of one
  that exists, not thrown away. Open questions are listed at its end until they are decided.
- Every command runs in the flake's development shell, as the flake has it then. In Claude
  Code the `SessionStart` hook in `.claude/settings.json` writes the line that loads it
  (`provable shell-env --deferred`) before each Bash command, so run `cargo`, `provable` and
  the rest directly. Elsewhere: `provable shell -- <command>`.
- The development shell stays light: test data made with the model converters (and converted
  models such as the Gemma 4 bundle) is in no shell. The flake gives each test binary's check
  the `BARZ_*` variables it reads (`testVariables`): a test that reads a new one is listed
  there, or its check fails, naming it. A plain `cargo test` skips such tests, printing why
  (`barz_testing::absent`); `provable prove` runs them, and `provable run <check>` runs one by
  hand with its data.
- Run tests by hand with `cargo nextest run` (or `provable run <check>`), not `cargo test`:
  nextest gives each test its own process, as the checks do, so one test's memory, GPU state
  or redirected standard error cannot reach another's.
  GPU tests (`*gpu*`) run one at a time (`.config/nextest.toml`): each Qwen4 one puts the
  whole model on the GPU.
- `provable prove` runs the checks the flake declares (`fmt`, `clippy`, `compile`, the
  `tests.*`, `tests-gpu.*`, and on macOS `float32-split`) and reuses a pass until something
  they read changes; checks declared `on.named` or `on.every` (such as `tests-float32`, the
  three whole-model Qwen4 float32 GPU tests) run when named (`provable prove tests-float32`)
  or via `provable prove --due` (policy in `docs/decisions.md`). Records are in `.provable/`.
- To land a commit: `cargo fmt`, `git add`, `provable prove --brief --staged`, commit, then
  `provable admit --brief main`. It asks max-framework for x86_64-linux's part, waits for it
  (up to two hours; about one when nothing can be reused) and pushes the commit to `origin` itself: do
  not push `main` there by hand. `--brief` says only what did not pass, and the exit
  status the rest: do not cut the output with `tail` or `grep`, which hide a failure and give
  their own status for provable's.
- A run takes its source once, at its start: `--staged` proves the index, just what the commit
  will hold, and the checkout can be edited while it runs.
- `.githooks/pre-push` refuses a push of `main` that provable has not admitted. Turn it on once
  in each checkout: `git config core.hooksPath .githooks`.
- On macOS, Claude Code's sandbox blocks Metal: the GPU tests (`*gpu*`) crash inside it
  with SIGSEGV. Run `provable prove` outside the sandbox when those must run.
- Before adding a model or evaluation fixture, follow the
  [provenance decision](docs/decisions.md#model-and-fixture-provenance).
  Check the exact checkpoint and reference code separately. Keep provenance
  beside the pin or generator so reviewers can verify the inputs.
- ML models are never compressed in the binary cache: weights (safetensors, `.litertlm`
  bundles, `.tflite` with weights) barely compress, and xz, Nix's default, spends tens of
  minutes on each push and again on each fetch. Every model `provable.builds` pushes is
  marked to go uncompressed.
- For local use, `provable build ENTRY` holds a declared build without publication or
  credentials. Use `scripts/build-path.sh ENTRY` for its output path. For test fixtures
  use `provable run CHECK`. Use `nix build --no-link` for raw inspection or bootstrap,
  never an out-link or `--add-root`. Keep restricted inputs outside Nix.
- For intentional sharing of new or changed cache assets, run `provable prove --builds`
  outside the sandbox at the clean, checked commit. Tell the user first because cache
  credentials may ask for Touch ID. Local retention alone needs no publication.
- The Mac gate takes Provable updates and runs scheduled checks. Fetch origin before
  landing your own changes because the gate can advance main independently.
- iOS: `scripts/ios/build.sh check` is what the `ios-build` check runs (the XCFrameworks,
  the camera app unsigned, every test binary for a device); `provable prove ios-tests` runs
  the tests on the iPhone named in `~/.barz/device`, and says "not now" without one. Both
  are host checks: they use the machine's Xcode, outside the sandbox.
- Android: `provable prove android-build` builds barz for `aarch64-linux-android` (the
  libraries and every test binary) with the NDK and LiteRT the flake pins; nothing runs,
  there being no device. By hand: `nix develop .#android -c cargo build --target
  aarch64-linux-android ...`.
- Nix only sees files Git tracks: `git add` a new file before building.
- `x86_64-linux` is checked on `max-framework`, when the gate asks. To look into a failure
  there: `ssh max-framework` (its login shell is fish, so run `bash -s`), and `git push
  max-framework main`, which updates its checkout in place.
- The repository lives at `github.com/breathe/barz`, public, the `origin` remote. The
  gate pushes to it.
- Everything pushed is public: no personal address, home path, device or team id in a commit or
  its message. Commit as the no-reply address (`git log -1 --format=%ae`).
