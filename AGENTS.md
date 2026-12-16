# Agent instructions

- Read [docs/design.md](docs/design.md) first: it says what is built and what is designed.
- Commands run in the flake's development shell: `provable shell -- <command>` or
  `nix develop --command <command>`.
- `provable check` runs the checks the flake declares (`clippy`, `compile`, `fmt`, `tests`)
  and reuses a pass until something they read changes. Records are in `.provable/`.
- Before a commit lands: check, commit, then `provable gate main`, which judges the commit
  from the passes alone and runs nothing.
- Nix files only list files Git tracks: `git add` a new file before building.
