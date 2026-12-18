#!/usr/bin/env bash
# Runs barz's tests on an attached iPhone: every test binary scripts/ios/build.sh built
# (OUT/tests.txt), each as the test app's executable, one launch a binary, with the test
# data the tests read copied into the app's own container once.
#
#   device-tests.sh [--pinned DIR] [--build] [--data VARIABLE PATH]... [PACKAGE[.NAME]]...
#
# --build builds the test binaries first (scripts/ios/build.sh tests), which is quick when
# they are built: a check then runs what the commit is, not what was last built. --pinned is
# build.sh's, for it.
#
# Each --data is a test-data variable (BARZ_GEMMA4_BUNDLE) and the folder it names on this
# machine, which is copied to the phone under a name that is its own (a store path's, so a
# changed folder is a new copy and never a stale one) and given to the tests as that
# variable. With names, only those binaries run: a package's (`barz-gen`), or one of them
# (`barz-gen.gemma4_litert`).
#
# The phone is the one named in BARZ_IOS_DEVICE, else in ~/.barz/device (a devicectl
# identifier: its name or UDID). It exits 75, "not now", when there is none to run on: none
# named, not attached, or locked. Any other failure is the tests'.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${BARZ_IOS_OUT:-$root/target/ios}
x() { env -i HOME="$HOME" USER="${USER:-$(id -un)}" PATH=/usr/bin:/bin:/usr/sbin:/sbin "$@"; }
not_now() {
  echo "not now: $1" >&2
  [ -z "${SUMMARY:-}" ] || echo "not run: $1" >"$SUMMARY"
  exit 75
}

data=() env=() only=() build=0
while [ $# -gt 0 ]; do
  case "$1" in
  --data)
    name=$(basename "$3")
    data+=(--data "$3=Documents/data/$name")
    env+=(--env "$2=~/Documents/data/$name")
    shift 3
    ;;
  --build) build=1; shift ;;
  --pinned) export BARZ_IOS_PINNED=$2; shift 2 ;;
  *) only+=("$1"); shift ;;
  esac
done

device=${BARZ_IOS_DEVICE:-$(tr -d '[:space:]' <"$HOME/.barz/device" 2>/dev/null || true)}
[ -n "$device" ] || not_now "no phone is named (BARZ_IOS_DEVICE, or ~/.barz/device)"
x /usr/bin/xcrun devicectl list devices 2>/dev/null | grep -F "$device" | grep -qE "available|connected" ||
  not_now "the phone $device is not attached"
x /usr/bin/xcrun devicectl device info lockState --device "$device" 2>/dev/null | grep -q "passcodeRequired: *true" &&
  not_now "the phone $device is locked"

[ $build = 0 ] || "$here/build.sh" tests
[ -s "$out/tests.txt" ] || { echo "no test binaries: run scripts/ios/build.sh tests" >&2; exit 1; }
lib="$HOME/.cache/barz/ios/litert-iphoneos/lib"
log="$out/device-tests"
rm -rf "$log"
mkdir -p "$log"

binaries=0 passed=0 failed=() first=1
while read -r package name kind executable <&3; do
  label="$package.$name"
  [ "$kind" = test ] || label="$package"
  if [ ${#only[@]} -gt 0 ]; then
    wanted=0
    for want in "${only[@]}"; do
      if [ "$want" = "$label" ] || [ "$want" = "$package" ]; then wanted=1; fi
    done
    [ $wanted = 1 ] || continue
  fi
  echo "== $label"
  # The data is copied by the first launch, and is there for the rest.
  copy=()
  if [ $first = 1 ]; then copy=(${data[@]+"${data[@]}"}); fi
  first=0
  # One test at a time: the tests of a binary would otherwise load several models at once,
  # in a phone's memory.
  "$here/run-on-device.sh" "$device" "$lib" "$executable" ${copy[@]+"${copy[@]}"} ${env[@]+"${env[@]}"} \
    -- --test-threads=1 </dev/null >"$log/$label.log" 2>&1 || true
  tr -d "\r" <"$log/$label.log" | grep -E "^(test |running |failures:|---- |thread |skipped|kept |copied |App terminated)" |
    grep -v "\.\.\. ok$" || true
  binaries=$((binaries + 1))
  # The harness's verdict, wherever on a line it fell: LiteRT's log shares the console.
  result=$(tr -d "\r" <"$log/$label.log" | grep -oE "test result: (ok|FAILED)\. [0-9]+ passed" | tail -1)
  case "$result" in
  "test result: ok."*)
    count=${result#test result: ok. }
    passed=$((passed + ${count%% *}))
    ;;
  *)
    if grep -qiE "device (is|was) locked|could not be unlocked" "$log/$label.log"; then
      not_now "the phone $device is locked"
    fi
    failed+=("$label")
    tail -5 "$log/$label.log" | tr -d "\r"
    ;;
  esac
done 3<"$out/tests.txt"

[ $binaries -gt 0 ] || { echo "no test binary is named ${only[*]}" >&2; exit 1; }
summary="$passed tests in $((binaries - ${#failed[@]})) of $binaries binaries passed on $device"
[ ${#failed[@]} = 0 ] || summary+="; failed: ${failed[*]}"
echo "$summary (logs: $log)"
[ -z "${SUMMARY:-}" ] || echo "$summary" >"$SUMMARY"
[ ${#failed[@]} = 0 ]
