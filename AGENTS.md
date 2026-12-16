# Agent instructions

- Read [docs/design.md](docs/design.md) first: it says what is built and what is designed.
- Every command runs in the flake's development shell, as the flake has it then. In Claude
  Code the `SessionStart` hook in `.claude/settings.json` writes the line that loads it
  (`provable shell-env --deferred`) before each Bash command, so run `cargo`, `provable` and
  the rest directly. Elsewhere: `provable shell -- <command>`.
- `provable check` runs the checks the flake declares (`fmt`, `clippy`, `compile`, the
  `tests.*`) and reuses a pass until something they read changes. Records are in
  `.provable/`.
- Before a commit lands: `cargo fmt`, `git add`, `provable check`, commit, then
  `provable gate main`, which judges the commit from the passes alone and runs nothing. A
  file left unstaged after checking is a commit the passes do not cover.
- On macOS, Claude Code's sandbox blocks Metal: the GPU tests (`*gpu*`) crash inside it
  with SIGSEGV. Run `provable check` outside the sandbox when those must run.
- Nix only sees files Git tracks: `git add` a new file before building.
- `x86_64-linux` is checked on `max-framework` (`ssh max-framework`; its login shell is
  fish, so run `bash -s`). Push with `git push max-framework main`: its checkout updates in
  place.
