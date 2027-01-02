#!/usr/bin/env bash
# A declared build's default output. From a plain Nix installation, bootstrap
# without a permanent root. Never hide a Provable failure by retrying with Nix.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
entry=${1:?expected a provable.builds entry}
if ! command -v provable >/dev/null 2>&1; then
  exec nix build --no-link --print-out-paths "$root#$entry"
fi
if report=$(provable build --flake "$root" --json "$entry"); then
  jq_path=${BARZ_JQ:-}
  if [ -z "$jq_path" ]; then
    jq_path=$(nix build --no-link --print-out-paths --inputs-from "$root" nixpkgs#jq^bin)/bin/jq
  fi
  path=$("$jq_path" -er --arg entry "$entry" '
    select(.schema == "provable.build_shown.v1")
    | .entries[$entry].outputs.out
    | select(type == "string" and startswith("/nix/store/"))
  ' <<<"$report")
  [ -d "$path" ] || { echo "No output directory for $entry" >&2; exit 1; }
  printf "%s\n" "$path"
else
  status=$?
  printf '%s\n' "$report" >&2
  exit "$status"
fi
