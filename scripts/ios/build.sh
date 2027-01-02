#!/usr/bin/env bash
# Builds barz for iOS: what Nix pins (Rust with iOS's standard libraries, LiteRT's prepared
# source, Google's Metal accelerators, XcodeGen) built and put together with what only the
# machine has (Xcode's compiler, linker and SDKs).
#
#   build.sh litert SDK      libLiteRt and its Metal accelerator for iphoneos or
#                            iphonesimulator, built once for each LiteRT the flake pins
#   build.sh xcframeworks    barz and LiteRT as XCFrameworks, for a device and the simulator
#   build.sh tests           every test binary of the workspace for a device, each an app's
#                            executable (test-host.m); their list is OUT/tests.txt
#   build.sh app [ARG...]    the camera app with xcodebuild, from the XCFrameworks; ARGs are
#                            xcodebuild's (signing). With none it is built unsigned
#   build.sh app-sim         the camera app for the iOS Simulator (unsigned), from the XCFrameworks
#   build.sh check           all of it: what the `ios-build` check runs
#
# Everything is written under OUT: BARZ_IOS_OUT, else target/ios. LiteRT alone is kept
# under ~/.cache/barz/ios, since it takes ten minutes to build and changes only with the
# flake's pin.
#
# --pinned DIR supplies all tools in checks. Otherwise use the declared ios-pinned
# build when Provable is installed. With Nix alone, build individual inputs and
# find CMake and Ninja on PATH. The pinned folder contains rust,
# `litert-source`, `accelerator-iphoneos`, `accelerator-iphonesimulator`, `xcodegen`,
# `cmake` and `ninja`.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${BARZ_IOS_OUT:-$root/target/ios}
kept="$HOME/.cache/barz/ios"
mkdir -p "$out"

# Xcode's tools in a clean environment: the development shell's compiler, linker and SDK
# settings are Nix's, which Xcode's toolchain must not see.
x() { env -i HOME="$HOME" USER="${USER:-$(id -un)}" PATH=/usr/bin:/bin:/usr/sbin:/sbin "$@"; }

# A pinned input, as a store path: the link of that name, or the flake's attribute built now.
pinned() {
  local name=$1 attribute=$2
  if [ -n "${BARZ_IOS_PINNED:-}" ]; then
    /usr/bin/readlink "$BARZ_IOS_PINNED/$name"
  else
    nix build --inputs-from "$root" --no-link --print-out-paths "$attribute"
  fi
}
flake() { echo "$root#$1"; }

litert() {
  local sdk=$1 source accelerator xcode recipe cmake_bin ninja_bin dir key
  source=$(pinned litert-source "$(flake litert.iosSource)")
  case "$sdk" in
  iphoneos) accelerator=$(pinned accelerator-iphoneos "$(flake litert.sources.iosAccelerators.iphoneos)") ;;
  iphonesimulator) accelerator=$(pinned accelerator-iphonesimulator "$(flake litert.sources.iosAccelerators.iphonesimulator)") ;;
  *) echo "SDK: iphoneos or iphonesimulator" >&2; exit 2 ;;
  esac
  dir="$kept/litert-$sdk"
  # Built from this source, accelerator, recipe, build tools, and Xcode/SDK, or built again.
  xcode="$(x /usr/bin/xcodebuild -version | tr '\n' ' ')$(x /usr/bin/xcrun --sdk "$sdk" --show-sdk-build-version)"
  recipe=$(/usr/bin/shasum -a 256 "$root/nix/litert/build-ios.sh" | cut -d' ' -f1)
  if [ -n "${BARZ_IOS_PINNED:-}" ]; then
    cmake_bin="$(/usr/bin/readlink "$BARZ_IOS_PINNED/cmake")/bin/cmake"
    ninja_bin="$(/usr/bin/readlink "$BARZ_IOS_PINNED/ninja")/bin/ninja"
  else
    cmake_bin=$(command -v cmake)
    ninja_bin=$(command -v ninja)
  fi
  key="$source $accelerator $xcode $recipe $cmake_bin $ninja_bin"
  if [ "$(cat "$dir/pinned" 2>/dev/null)" != "$key" ] || [ ! -f "$dir/lib/libLiteRt.dylib" ]; then
    echo "building LiteRT for $sdk (about ten minutes); the log is $dir.log" >&2
    rm -rf "$dir"
    mkdir -p "$kept"
    (
      [ -z "${BARZ_IOS_PINNED:-}" ] || PATH="$BARZ_IOS_PINNED/cmake/bin:$BARZ_IOS_PINNED/ninja/bin:$PATH"
      "$root/nix/litert/build-ios.sh" "$sdk" "$source" "$dir" >"$dir.log" 2>&1
    ) || { tail -20 "$dir.log" >&2; exit 1; }
    install -m644 "$accelerator" "$dir/lib/libLiteRtMetalAccelerator.dylib"
    echo "$key" >"$dir/pinned"
  fi
  echo "$dir/lib"
}

# cargo for an iOS target, with the pinned Rust and Xcode's linker.
cargo_ios() {
  local rust
  rust=$(pinned rust "$(flake packages.aarch64-darwin.rust-ios)")
  (
    cd "$root"
    PATH="$rust/bin:$PATH" RUSTC="$rust/bin/rustc" \
      CARGO_TARGET_AARCH64_APPLE_IOS_LINKER="$here/xcode-clang" \
      CARGO_TARGET_AARCH64_APPLE_IOS_SIM_LINKER="$here/xcode-clang" \
      "$rust/bin/cargo" "$@"
  )
}

# One XCFramework of a library built for a device and for the simulator: NAME, the
# library's file name, then the headers to go with it (none for a library not called from
# Swift or C). Headers go under a folder of the framework's name with a module map, so
# `import NAME` finds them and two XCFrameworks' maps never share a folder.
xcframework() {
  local name=$1 file=$2 device=$3 simulator=$4
  shift 4
  local to="$out/xcframeworks/$name.xcframework" args=()
  rm -rf "$to" "$out/headers/$name"
  for library in "$device/$file" "$simulator/$file"; do
    args+=(-library "$library")
    if [ $# -gt 0 ]; then
      mkdir -p "$out/headers/$name/$name"
      cp "$@" "$out/headers/$name/$name/"
      {
        echo "module $name {"
        for header in "$@"; do echo "  header \"$(basename "$header")\""; done
        echo "  export *"
        echo "}"
      } >"$out/headers/$name/$name/module.modulemap"
      args+=(-headers "$out/headers/$name")
    fi
  done
  x /usr/bin/xcodebuild -create-xcframework "${args[@]}" -output "$to" >/dev/null
  echo "made $to"
}

xcframeworks() {
  local device simulator
  device=$(litert iphoneos)
  simulator=$(litert iphonesimulator)
  LITERT_LIB_DIR="$device" CARGO_TARGET_DIR="$out/cargo" \
    cargo_ios build --release --target aarch64-apple-ios -p barz-ffi -p barz-camera
  LITERT_LIB_DIR="$simulator" CARGO_TARGET_DIR="$out/cargo" \
    cargo_ios build --release --target aarch64-apple-ios-sim -p barz-ffi -p barz-camera
  mkdir -p "$out/xcframeworks"
  local built="$out/cargo/aarch64-apple-ios/release" built_simulator="$out/cargo/aarch64-apple-ios-sim/release"
  # barz's C interface by itself, for an application whose tools are not in Rust; and the
  # camera's library, which holds that interface too. An application links one of them.
  xcframework Barz libbarz_ffi.a "$built" "$built_simulator" "$root/crates/barz-ffi/include/barz.h"
  xcframework BarzCameraCore libbarz_camera.a "$built" "$built_simulator" \
    "$root/apps/camera/core/include/barz_camera.h" "$root/crates/barz-ffi/include/barz.h"
  # LiteRT and its accelerator, which the runtime opens by name beside libLiteRt.
  xcframework LiteRt libLiteRt.dylib "$device" "$simulator"
  xcframework LiteRtMetalAccelerator libLiteRtMetalAccelerator.dylib "$device" "$simulator"
}

tests() {
  local device host flags
  device=$(litert iphoneos)
  # The app a test binary becomes, linked in as its entry. Its object is named by its
  # content, so a changed host builds the binaries again.
  mkdir -p "$out/host"
  host="$out/host/test-host-$(/usr/bin/shasum -a 256 "$here/test-host.m" | cut -c1-16).o"
  [ -f "$host" ] || x /usr/bin/xcrun --sdk iphoneos clang -c -fobjc-arc -target arm64-apple-ios16.0 \
    "$here/test-host.m" -o "$host"
  flags="-C link-arg=$host -C link-arg=-Wl,-e,_barz_test_host_main"
  flags+=" -C link-arg=-framework -C link-arg=UIKit -C link-arg=-framework -C link-arg=Foundation"
  # Their own target folder: the flags are every crate's, and the libraries have none.
  LITERT_LIB_DIR="$device" CARGO_TARGET_DIR="$out/cargo-tests" CARGO_TARGET_AARCH64_APPLE_IOS_RUSTFLAGS="$flags" \
    cargo_ios test --no-run --release --target aarch64-apple-ios --workspace --message-format=json \
    >"$out/tests.json"
  # PACKAGE NAME KIND EXECUTABLE, a line a test binary.
  /usr/bin/jq -r 'select(.reason == "compiler-artifact" and .profile.test and .executable != null)
    | "\(.package_id | capture("(#(?<named>[^#@]+)@|/(?<folder>[^/#]+)#[0-9])") | .named // .folder) \(.target.name) \(.target.kind[0]) \(.executable)"' \
    "$out/tests.json" | sort >"$out/tests.txt"
  [ -s "$out/tests.txt" ] || { echo "no test binaries were built" >&2; exit 1; }
  echo "built $(wc -l <"$out/tests.txt" | tr -d ' ') test binaries for a device: $out/tests.txt"
}

app_project() {
  local xcodegen project="$root/apps/ios/BarzCamera"
  xcodegen=$(pinned xcodegen "nixpkgs#xcodegen")
  # What the Xcode project links and embeds, in the one folder it names.
  rm -rf "$project/Vendor"
  mkdir -p "$project/Vendor"
  cp -R "$out/xcframeworks/BarzCameraCore.xcframework" "$out/xcframeworks/LiteRt.xcframework" \
    "$out/xcframeworks/LiteRtMetalAccelerator.xcframework" "$project/Vendor/"
  (cd "$project" && x "$xcodegen/bin/xcodegen" generate --quiet)
}

app() {
  local project="$root/apps/ios/BarzCamera" signing=("$@")
  [ ${#signing[@]} -gt 0 ] || signing=(CODE_SIGNING_ALLOWED=NO)
  app_project
  x /usr/bin/xcodebuild build -project "$project/BarzCamera.xcodeproj" -scheme BarzCamera \
    -configuration Debug -destination 'generic/platform=iOS' -derivedDataPath "$out/app" \
    "${signing[@]}" -quiet
  echo "built $out/app/Build/Products/Debug-iphoneos/BarzCamera.app"
}

app_sim() {
  local project="$root/apps/ios/BarzCamera"
  app_project
  x /usr/bin/xcodebuild build -project "$project/BarzCamera.xcodeproj" -scheme BarzCamera \
    -configuration Debug -destination 'generic/platform=iOS Simulator' -derivedDataPath "$out/sim-app" \
    ARCHS=arm64 CODE_SIGNING_ALLOWED=NO -quiet
  echo "built $out/sim-app/Build/Products/Debug-iphonesimulator/BarzCamera.app"
}

# Check the tools a caller can actually be missing, in one place, instead of exiting silently
# under `set -e` (e.g. `command -v cmake`).
require_tools() {
  local need_litert=$1 missing=()
  if [ -z "${BARZ_IOS_PINNED:-}" ] && command -v provable >/dev/null 2>&1; then
    BARZ_IOS_PINNED=$("$root/scripts/build-path.sh" ios-pinned) || exit $?
    export BARZ_IOS_PINNED
  fi
  x /usr/bin/xcodebuild -version >/dev/null 2>&1 || missing+=("xcodebuild (install Xcode and select it with xcode-select)")
  if [ -n "${BARZ_IOS_PINNED:-}" ]; then
    [ -d "$BARZ_IOS_PINNED" ] || missing+=("pinned directory $BARZ_IOS_PINNED (pass --pinned DIR from the flake's ios-pinned)")
  else
    command -v nix >/dev/null 2>&1 || missing+=("nix (install Nix or pass --pinned DIR)")
    if [ "$need_litert" -eq 1 ]; then
      command -v cmake >/dev/null 2>&1 || missing+=("cmake (run in the development shell: provable shell -- scripts/ios/build.sh ...)")
      command -v ninja >/dev/null 2>&1 || missing+=("ninja (run in the development shell: provable shell -- scripts/ios/build.sh ...)")
    fi
  fi
  if [ ${#missing[@]} -gt 0 ]; then
    printf 'scripts/ios/build.sh: missing required tools:\n' >&2
    printf '  - %s\n' "${missing[@]}" >&2
    exit 1
  fi
}

if [ "${1:-}" = --pinned ]; then
  export BARZ_IOS_PINNED=$2
  shift 2
fi
command=${1:-}
shift || true
case "$command" in
litert) require_tools 1; litert "${1:-}" ;;
xcframeworks) require_tools 1; xcframeworks ;;
tests) require_tools 1; tests ;;
app) require_tools 0; app "$@" ;;
app-sim) require_tools 0; app_sim ;;
check)
  require_tools 1
  xcframeworks
  app
  tests
  ;;
*)
  sed -n '2,23p' "$0" >&2
  exit 2
  ;;
esac
