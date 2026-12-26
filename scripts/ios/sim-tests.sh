#!/usr/bin/env bash
# Runs BarzCamera's zero-model synthetic-event checks (--selftest-events) on a fresh
# ephemeral iOS Simulator inside a unique CoreSimulator device set (`simctl --set`)
# created for this run and torn down on every exit path. Never touches the default
# simulator set or any pre-existing simulator.
#
#   sim-tests.sh [--pinned DIR] [--timeout SECS]
#
# Reuses XCFrameworks already built by `scripts/ios/build.sh` in BARZ_IOS_OUT (or
# target/ios), building only the simulator slice of BarzCamera.app if needed. Fails
# plainly if no available iOS Simulator runtime is installed, if any step exceeds the
# hard time limit, or if `selftest-events: ok` is not printed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${BARZ_IOS_OUT:-$root/target/ios}

pinned=()
timeout=90
while [ $# -gt 0 ]; do
  case "$1" in
  --pinned)
    pinned=(--pinned "$2")
    shift 2
    ;;
  --timeout)
    timeout=$2
    shift 2
    ;;
  *)
    echo "usage: $0 [--pinned DIR] [--timeout SECS]" >&2
    exit 2
    ;;
  esac
done

# Xcode's tools in a clean environment: the development shell's compiler, linker and SDK
# settings are Nix's, which Xcode's toolchain must not see.
x() { env -i HOME="$HOME" USER="${USER:-$(id -un)}" PATH=/usr/bin:/bin:/usr/sbin:/sbin "$@"; }

# Run a command with a hard wall-clock alarm, via background + wait so SIGTERM/SIGINT
# traps interrupt a blocked boot/launch immediately rather than waiting for it to finish.
timed() {
  local limit=$1 rc=0
  shift
  x /usr/bin/perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$limit" "$@" &
  child_pid=$!
  wait "$child_pid" || rc=$?
  child_pid=""
  return "$rc"
}

now_ms() {
  /usr/bin/perl -MTime::HiRes=time -e 'printf "%.0f\n", time() * 1000'
}

sim_set=""
sim=""
child_pid=""
launch_log=""
cleaned=0
cleanup() {
  local interrupted=${1:-0}
  if [ "$cleaned" -eq 0 ]; then
    cleaned=1
    if [ -n "$child_pid" ]; then
      kill "$child_pid" >/dev/null 2>&1 || true
      wait "$child_pid" >/dev/null 2>&1 || true
      child_pid=""
    fi
    if [ -n "$launch_log" ]; then
      rm -f "$launch_log"
      launch_log=""
    fi
    if [ -n "$sim_set" ] && [ -d "$sim_set" ]; then
      x /usr/bin/xcrun simctl --set "$sim_set" shutdown all >/dev/null 2>&1 || true
      x /usr/bin/xcrun simctl --set "$sim_set" delete all >/dev/null 2>&1 || true
      # If interrupted during create/boot, CoreSimulatorService may materialize a late
      # device inside the owned set; pause briefly and reap once more before removing.
      if [ "$interrupted" -eq 1 ]; then
        sleep 2
        x /usr/bin/xcrun simctl --set "$sim_set" shutdown all >/dev/null 2>&1 || true
        x /usr/bin/xcrun simctl --set "$sim_set" delete all >/dev/null 2>&1 || true
      fi
      # Only remove the set directory if CoreSimulator reports no remaining devices;
      # otherwise retain its path and report it for explicit reconciliation.
      local left
      left=$(x /usr/bin/xcrun simctl --set "$sim_set" list devices -j 2>/dev/null \
        | /usr/bin/jq -r '[.devices[]? | length] | add // 0' 2>/dev/null || echo "unknown")
      if [ "$left" = "0" ]; then
        rm -rf "$sim_set"
      else
        echo "warning: retained simulator set $sim_set ($left devices still listed) for later cleanup" >&2
      fi
    fi
  fi
}
on_signal() {
  local sig=$1
  cleanup 1
  trap - "$sig" EXIT
  kill -s "$sig" "$$"
}
trap 'cleanup 0' EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

t_start=$(now_ms)

# Pick the newest available iOS Simulator runtime and a compatible iPhone device type.
info=$(x /usr/bin/xcrun simctl list runtimes -j | /usr/bin/jq -r '
  [.runtimes[] | select(.isAvailable and (.identifier | contains("iOS")))] | last
  | if . == null then "" else
      [.identifier, ([.supportedDeviceTypes[]? | select(.identifier | contains("iPhone")) | .identifier] | last // "")] | @tsv
    end
')
rt=$(printf "%s" "$info" | cut -f1)
devtype=$(printf "%s" "$info" | cut -f2)
if [ -z "$rt" ] || [ -z "$devtype" ]; then
  echo "error: no available iOS Simulator runtime with a compatible iPhone device type; install an iOS Simulator runtime in Xcode" >&2
  exit 1
fi

# Reuse already-built XCFrameworks (from ios-build) when present; build them only if absent.
if [ ! -d "$out/xcframeworks/BarzCameraCore.xcframework" ]; then
  "$here/build.sh" ${pinned[@]+"${pinned[@]}"} xcframeworks
fi

t_build0=$(now_ms)
"$here/build.sh" ${pinned[@]+"${pinned[@]}"} app-sim >/dev/null
t_build1=$(now_ms)
app="$out/sim-app/Build/Products/Debug-iphonesimulator/BarzCamera.app"
[ -d "$app" ] || { echo "error: simulator app missing at $app" >&2; exit 1; }

# Isolated CoreSimulator device set owned exclusively by this invocation.
sim_set=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/barz-sim-set.XXXXXX")

t_sim0=$(now_ms)
sim=$(timed "$timeout" /usr/bin/xcrun simctl --set "$sim_set" create "barz-sim-test-$$" "$devtype" "$rt")
[ -n "$sim" ] || { echo "error: failed to create ephemeral simulator" >&2; exit 1; }
t_create1=$(now_ms)

timed "$timeout" /usr/bin/xcrun simctl --set "$sim_set" boot "$sim"
timed "$timeout" /usr/bin/xcrun simctl --set "$sim_set" bootstatus "$sim" -b >/dev/null
t_boot1=$(now_ms)

timed "$timeout" /usr/bin/xcrun simctl --set "$sim_set" install "$sim" "$app"
t_install1=$(now_ms)

set +e
launch_log=$(/usr/bin/mktemp "${TMPDIR:-/tmp}/barz-sim-launch.XXXXXX")
timed "$timeout" /usr/bin/xcrun simctl --set "$sim_set" launch --console-pty "$sim" org.barz.camera --selftest-events >"$launch_log" 2>&1
launch_rc=$?
set -e
launch_out=$(cat "$launch_log")
rm -f "$launch_log"
launch_log=""
t_launch1=$(now_ms)

printf "%s\n" "$launch_out" | tr -d "\r"
if [ "$launch_rc" -ne 0 ]; then
  echo "error: BarzCamera --selftest-events exited $launch_rc" >&2
  exit 1
fi
if ! printf "%s\n" "$launch_out" | tr -d "\r" | grep -q "^selftest-events: ok$"; then
  echo "error: missing 'selftest-events: ok' verdict" >&2
  exit 1
fi

cleanup 0
t_end=$(now_ms)
printf "ios-sim-tests: ok (runtime=%s build=%dms create=%dms boot=%dms install=%dms launch=%dms cleanup=%dms total=%dms)\n" \
  "$rt" \
  "$((t_build1 - t_build0))" \
  "$((t_create1 - t_sim0))" \
  "$((t_boot1 - t_create1))" \
  "$((t_install1 - t_boot1))" \
  "$((t_launch1 - t_install1))" \
  "$((t_end - t_launch1))" \
  "$((t_end - t_start))"
