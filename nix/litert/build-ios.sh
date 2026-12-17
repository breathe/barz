#!/usr/bin/env bash
# Builds libLiteRt for iOS from the prepared source tree (litert.passthru.iosSource): the
# same pinned source, barz's patches and dependencies as the Nix build, compiled by Xcode's
# compiler for an iOS SDK, which Nix does not have.
#
#   build-ios.sh SDK PREPARED OUT
#
# SDK is iphoneos or iphonesimulator. OUT receives lib/libLiteRt.dylib (its install name
# @rpath/libLiteRt.dylib) and include/. CMake and Ninja are the development shell's; the
# shell's own SDK settings are cleared so that CMake asks Xcode for the iOS one.
set -euo pipefail
sdk=$1 prepared=$2 out=$3
case "$sdk" in iphoneos | iphonesimulator) ;; *) echo "SDK: iphoneos or iphonesimulator" >&2; exit 2 ;; esac
unset SDKROOT DEVELOPER_DIR MACOSX_DEPLOYMENT_TARGET NIX_CFLAGS_COMPILE NIX_LDFLAGS CC CXX LD AR
export DEVELOPER_DIR=$(/usr/bin/xcode-select -p)

work="$out/build"
mkdir -p "$work"
if [ ! -d "$work/src" ]; then
  cp -R "$prepared/src" "$work/src"
  cp -R "$prepared/deps" "$work/deps"
  chmod -R u+w "$work"
fi
args=()
while IFS= read -r line; do args+=("${line//@ROOT@/$work}"); done <"$prepared/cmake-args"

cmake -S "$work/src/litert" -B "$work/out" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_OSX_SYSROOT="$sdk" \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=16.0 \
  -DCMAKE_MACOSX_BUNDLE=OFF \
  -DCMAKE_C_COMPILER="$(/usr/bin/xcrun -f clang)" \
  -DCMAKE_CXX_COMPILER="$(/usr/bin/xcrun -f clang++)" \
  "${args[@]}"
cmake --build "$work/out" --target litert_runtime_c_api_shared_lib

mkdir -p "$out/lib" "$out/include"
install -m755 "$work/out/c/libLiteRt.dylib" "$out/lib/libLiteRt.dylib"
/usr/bin/install_name_tool -id @rpath/libLiteRt.dylib "$out/lib/libLiteRt.dylib"
cp -R "$work/src/litert" "$out/include/"
find "$out/include" -type f ! \( -name '*.h' -o -name '*.hpp' -o -name '*.inc' \) -delete
echo "built $out/lib/libLiteRt.dylib for $sdk"
