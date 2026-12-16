#!/usr/bin/env bash
# Regenerates src/litertlm_header_schema_generated.rs from schema/ with the flake's flatc
# (the one LiteRT is built with; the flatbuffers crate is pinned to its version). Commit the
# result: a schema update shows up as a reviewed diff.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
root="$(cd "$here/../.." && pwd)"
flatc="$(nix build --no-link --print-out-paths "$root#flatc")/bin/flatc"
"$flatc" --version
"$flatc" --rust -o "$here/src" "$here/schema/litertlm_header_schema.fbs"
echo "wrote $here/src/litertlm_header_schema_generated.rs"
