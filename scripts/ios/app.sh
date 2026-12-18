#!/usr/bin/env bash
# Builds barz's camera app (apps/ios/BarzCamera) and puts it on an attached iPhone.
#
#   app.sh build                       the app, for a device
#   app.sh install DEVICE              onto the device (after build)
#   app.sh data DEVICE [SRC=DEST]...   the models into the app's Documents, each once
#   app.sh selftest DEVICE IMAGE       a session on IMAGE without camera or screen; the
#                                      events on the console, the last line its verdict
#   app.sh screens DEVICE DIR [ASK]... the screen driven as a person would (after build): a
#                                      photo with the shutter, each ASK typed and sent, and
#                                      a picture of the screen at each step, copied to DIR.
#                                      With BARZ_PHOTO naming an image in the app's
#                                      Documents, that image stands in for the camera.
#                                      The phone must be unlocked, with UI automation
#                                      allowed in its developer settings
#   app.sh launch DEVICE               the app itself
#   app.sh records DEVICE DIR          the sessions' event records, copied to DIR
#
# DEVICE is a devicectl identifier. The team is read from ~/.barz/team. The first build
# registers the App ID org.barz.camera with its two kernel capabilities in that team and
# makes its development profile, through Xcode's automatic signing: it changes the team,
# and needs Xcode signed in to it.
#
# `data` with no pairs copies barz's own Gemma 4 bundle and LiftFeat from the flake's
# builds (model.litertlm, 2.8 GB, and liftfeat_480x640.tflite). LiteRT for iphoneos is the
# one nix/litert/build-ios.sh left in ~/.cache/barz/ios/litert-iphoneos.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
app="$root/apps/ios/BarzCamera"
bundle_id=org.barz.camera
built="$app/build/Build/Products/Debug-iphoneos/BarzCamera.app"
# Xcode's tools in a clean environment: the development shell's compiler, linker and SDK
# settings are Nix's, which Xcode's toolchain must not see.
x() { env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin:/usr/sbin:/sbin "$@"; }
device() { [ -n "${1:-}" ] || { echo "which device? (xcrun devicectl list devices)" >&2; exit 2; }; }

command=${1:-}
shift || true
case "$command" in
build)
  team=$(tr -d '[:space:]' <"$HOME/.barz/team")
  litert="$HOME/.cache/barz/ios/litert-iphoneos/lib"
  [ -f "$litert/libLiteRt.dylib" ] || { echo "no LiteRT for iphoneos in $litert (nix/litert/build-ios.sh)" >&2; exit 1; }
  rust=$(nix build --no-link --print-out-paths "$root#packages.aarch64-darwin.rust-ios")
  (
    cd "$root"
    PATH="$rust/bin:$PATH" RUSTC="$rust/bin/rustc" LITERT_LIB_DIR="$litert" \
      CARGO_TARGET_AARCH64_APPLE_IOS_LINKER="$here/xcode-clang" CARGO_TARGET_DIR="$root/target/ios" \
      cargo build --release --target aarch64-apple-ios -p barz-camera
  )
  # What the Xcode project links and embeds, gathered in one folder it can name.
  rm -rf "$app/Vendor"
  mkdir -p "$app/Vendor"
  cp "$root/target/ios/aarch64-apple-ios/release/libbarz_camera.a" "$root/apps/camera/core/include/barz_camera.h" \
    "$root/crates/barz-ffi/include/barz.h" \
    "$litert/libLiteRt.dylib" "$litert/libLiteRtMetalAccelerator.dylib" "$app/Vendor/"
  (cd "$app" && nix run --inputs-from "$root" nixpkgs#xcodegen -- generate --quiet)
  x /usr/bin/xcodebuild build -project "$app/BarzCamera.xcodeproj" -scheme BarzCamera \
    -configuration Debug -destination 'generic/platform=iOS' -derivedDataPath "$app/build" \
    -allowProvisioningUpdates DEVELOPMENT_TEAM="$team" -quiet
  echo "built $built"
  ;;
install)
  device "${1:-}"
  x /usr/bin/xcrun devicectl device install app --device "$1" "$built" >/dev/null
  echo "installed $bundle_id on $1"
  ;;
data)
  device "${1:-}"
  dev=$1
  shift
  pairs=("$@")
  if [ ${#pairs[@]} = 0 ]; then
    gemma=$(nix build --no-link --print-out-paths "$root#packages.aarch64-darwin.gemma-4-e2b-it-litertlm")
    liftfeat=$(nix build --no-link --print-out-paths "$root#packages.aarch64-darwin.liftfeat-litert")
    pairs=("$gemma/model.litertlm=Documents/model.litertlm"
      "$liftfeat/liftfeat_480x640.tflite=Documents/liftfeat_480x640.tflite")
  fi
  for pair in "${pairs[@]}"; do
    src=${pair%%=*} dest=${pair#*=}
    if x /usr/bin/xcrun devicectl device info files --device "$dev" --domain-type appDataContainer \
      --domain-identifier "$bundle_id" --subdirectory "$dest" >/dev/null 2>&1; then
      echo "kept $dest (already on the device)"
      continue
    fi
    x /usr/bin/xcrun devicectl device copy to --device "$dev" --domain-type appDataContainer \
      --domain-identifier "$bundle_id" --source "$src" --destination "$dest" >/dev/null
    echo "copied $src to $dest"
  done
  ;;
selftest)
  device "${1:-}"
  [ -n "${2:-}" ] || { echo "which image? (a file name in the app's Documents)" >&2; exit 2; }
  out=$(x /usr/bin/xcrun devicectl device process launch --device "$1" --console --terminate-existing \
    "$bundle_id" --selftest "$2" 2>&1 | tr -d "\r") || true
  printf "%s\n" "$out" | grep -vE "^(INFO|WARNING|[IWE][0-9]{4}) "
  printf "%s\n" "$out" | grep -q "^selftest: ok$"
  ;;
screens)
  device "${1:-}"
  [ -n "${2:-}" ] || { echo "to which directory?" >&2; exit 2; }
  dev=$1 out=$2
  shift 2
  team=$(tr -d '[:space:]' <"$HOME/.barz/team")
  # The requests reach the test through its runner's environment, which xcodebuild fills
  # from variables named TEST_RUNNER_*.
  ask=$(
    IFS='|'
    echo "$*"
  )
  mkdir -p "$out"
  result="$app/build/screens.xcresult"
  rm -rf "$result"
  failed=0
  x TEST_RUNNER_BARZ_ASK="$ask" TEST_RUNNER_BARZ_PHOTO="${BARZ_PHOTO:-}" /usr/bin/xcodebuild test -project "$app/BarzCamera.xcodeproj" -scheme BarzCamera \
    -configuration Debug -destination "id=$dev" -derivedDataPath "$app/build" -resultBundlePath "$result" \
    -allowProvisioningUpdates DEVELOPMENT_TEAM="$team" -quiet || failed=1
  # The pictures taken before a failure are what explains it.
  x /usr/bin/xcrun xcresulttool export attachments --path "$result" --output-path "$out" >/dev/null
  echo "copied the screens to $out"
  exit $failed
  ;;
launch)
  device "${1:-}"
  x /usr/bin/xcrun devicectl device process launch --device "$1" --terminate-existing "$bundle_id"
  ;;
records)
  device "${1:-}"
  [ -n "${2:-}" ] || { echo "to which directory?" >&2; exit 2; }
  mkdir -p "$2"
  x /usr/bin/xcrun devicectl device copy from --device "$1" --domain-type appDataContainer \
    --domain-identifier "$bundle_id" --source Documents/events --destination "$2" >/dev/null
  echo "copied the event records to $2"
  ;;
*)
  sed -n '2,27p' "$0" >&2
  exit 2
  ;;
esac
