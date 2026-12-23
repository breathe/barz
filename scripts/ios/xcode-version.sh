#!/bin/bash
# Writes what this machine builds for iOS with, which no Nix pin names, to $GENERATED at the
# path it is committed at (scripts/ios/xcode-version.txt): Xcode's version and build, and each
# iOS SDK's. The `xcode-version` check fails when it is not the committed one, and
# `provable update xcode-version` writes the machine's there; `ios-build`, which reads the
# file, then runs again.
set -euo pipefail
x() { /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin "$@"; }
to="$GENERATED/scripts/ios/xcode-version.txt"
mkdir -p "$(dirname "$to")"
{
  x /usr/bin/xcodebuild -version
  for sdk in iphoneos iphonesimulator; do
    echo "$sdk $(x /usr/bin/xcrun --sdk "$sdk" --show-sdk-version) $(x /usr/bin/xcrun --sdk "$sdk" --show-sdk-build-version)"
  done
} >"$to"
