#!/usr/bin/env bash
# Registers barz's iOS test App ID (org.barz.tests) with its capabilities and makes its
# development profile, through Xcode's automatic signing: builds the stand-in project in
# scripts/ios/provisioning once with -allowProvisioningUpdates. Needs Xcode signed in to the
# account of the team in ~/.barz/team. Changes that team: a new App ID and profile.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
team=$(tr -d '[:space:]' <"$HOME/.barz/team")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$here/provisioning/." "$work/"
(cd "$work" && nix run --inputs-from "$here/../.." nixpkgs#xcodegen -- generate --quiet)
# A clean environment: the development shell's compiler and linker settings are Nix's,
# which Xcode's toolchain must not see.
xb() { env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin:/usr/sbin:/sbin /usr/bin/xcodebuild "$@"; }
xb build -project "$work/BarzProvisioning.xcodeproj" -scheme BarzTests \
  -configuration Debug -destination 'generic/platform=iOS' -derivedDataPath "$work/derived" \
  -allowProvisioningUpdates DEVELOPMENT_TEAM="$team" -quiet
echo "org.barz.tests is provisioned for team $team"
