# What MLX's build asks Xcode's `xcrun` when its Metal kernels are not compiled by it
# (./default.nix), answered without Xcode:
#
#   xcrun -sdk macosx --show-sdk-version         the SDK's version
#   ... | xcrun -sdk macosx metal ... -E ... -   Metal's language version, of
#                                                `__METAL_VERSION__` on standard input
#   xcrun -sdk macosx metal -x metal ... -E -H FILE
#                                                the headers FILE includes, as `-H` lists
#                                                them on standard error: clang's
#                                                preprocessor, with empty headers for
#                                                Metal's own, which are left out
#
# Anything else is an error: a build that asks `metal` to compile wants Xcode.
set -euo pipefail
[ "${1:-}" != -sdk ] || shift 2
if [ "${1:-}" = --show-sdk-version ]; then
  echo "$BARZ_SDK_VERSION"
  exit 0
fi
[ "${1:-}" = metal ] || { echo "xcrun (barz's, without Xcode): $*" >&2; exit 1; }
shift
preprocess=0 listing=0 stdin=0 args=() skip=0
for arg in "$@"; do
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  case "$arg" in
  -x) skip=1 ;;
  -E) preprocess=1; args+=("$arg") ;;
  -H) listing=1; args+=("$arg") ;;
  -) stdin=1 ;;
  *) args+=("$arg") ;;
  esac
done
[ "$preprocess" = 1 ] || { echo "xcrun metal (barz's, without Xcode) only preprocesses: $*" >&2; exit 1; }
if [ "$stdin" = 1 ]; then
  cat >/dev/null
  echo "$BARZ_METAL_VERSION"
  exit 0
fi
[ "$listing" = 1 ] || { echo "xcrun metal (barz's, without Xcode) only lists headers: $*" >&2; exit 1; }
listed=$(mktemp)
"$BARZ_CLANG" -x c++ -nostdinc -nostdinc++ -isystem "$BARZ_METAL_HEADERS" \
  "-D__METAL_VERSION__=$BARZ_METAL_VERSION" "${args[@]}" >/dev/null 2>"$listed" || {
  cat "$listed" >&2
  exit 1
}
# Only the included headers (lines of dots and a path), and of them only MLX's own.
grep '^\.' "$listed" | grep -v -F "$BARZ_METAL_HEADERS" >&2 || true
rm -f "$listed"
