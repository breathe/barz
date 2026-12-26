#!/usr/bin/env bash
# Runs BarzCamera's zero-model synthetic-event checks (--selftest-events) on a fresh
# ephemeral iOS Simulator inside a unique CoreSimulator device set (`simctl --set`)
# under BARZ_IOS_OUT/sim-sets. The owned set is deleted once cleanup verifies zero
# remaining devices, or retained with a warning for reconciliation if create was
# interrupted/timed out or device listing is uncertain. Never touches the default
# simulator set or any pre-existing simulator.
#
#   sim-tests.sh [--pinned DIR] [--timeout SECS]
#
# Always refreshes XCFrameworks via `scripts/ios/build.sh xcframeworks` (incremental via
# Cargo) before building the simulator slice so a reused `ios-build` cache slot from
# another commit can never link stale libraries against this commit's Swift. Fails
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

# Optional override for deterministic cancellation/timeout harness tests; production uses
# Xcode's /usr/bin/xcrun simctl.
simctl_cmd=(/usr/bin/xcrun simctl)
if [ -n "${BARZ_SIMCTL_BIN:-}" ]; then
  simctl_cmd=("$BARZ_SIMCTL_BIN")
fi

# Run a command with a hard wall-clock alarm in the parent shell (no shell-function
# subshell) so $! is the exec'd child PID and SIGTERM/SIGINT traps kill it immediately.
child_pid=""
timed() {
  local limit=$1 rc=0
  shift
  env -i HOME="$HOME" USER="${USER:-$(id -un)}" PATH=/usr/bin:/bin:/usr/sbin:/sbin \
    /usr/bin/perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$limit" "$@" &
  child_pid=$!
  wait "$child_pid" || rc=$?
  child_pid=""
  return "$rc"
}

# Bounded helper for cleanup commands (does not clobber child_pid).
bounded() {
  local limit=$1
  shift
  x /usr/bin/perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$limit" "$@"
}

now_ms() {
  /usr/bin/perl -MTime::HiRes=time -e 'printf "%.0f\n", time() * 1000'
}

sim_set=""
sim=""
create_started=0
create_done=0
tmp_files=()
cleaned=0
cleanup() {
  if [ "$cleaned" -eq 0 ]; then
    cleaned=1
    if [ -n "$child_pid" ]; then
      kill -TERM "$child_pid" >/dev/null 2>&1 || true
      wait "$child_pid" >/dev/null 2>&1 || true
      child_pid=""
    fi
    if [ ${#tmp_files[@]} -gt 0 ]; then
      rm -f "${tmp_files[@]}"
      tmp_files=()
    fi
    if [ -n "$sim_set" ] && [ -d "$sim_set" ]; then
      bounded 30 "${simctl_cmd[@]}" --set "$sim_set" shutdown all >/dev/null 2>&1 || true
      bounded 30 "${simctl_cmd[@]}" --set "$sim_set" delete all >/dev/null 2>&1 || true
      # If create did not finish cleanly (signal, alarm timeout, or error), CoreSimulator
      # may still materialize a late device after an empty listing. Retain the owned set
      # directory and report its path rather than claiming clean removal.
      if [ "$create_started" -eq 1 ] && [ "$create_done" -eq 0 ]; then
        echo "warning: create did not complete cleanly; retaining owned simulator set $sim_set for reconciliation" >&2
        return
      fi
      local list_out list_rc=0 left=""
      list_out=$(bounded 15 "${simctl_cmd[@]}" --set "$sim_set" list devices -j 2>/dev/null) || list_rc=$?
      if [ "$list_rc" -eq 0 ]; then
        left=$(printf "%s" "$list_out" | /usr/bin/jq -er 'if (.devices | type) == "object" then ([.devices[] | length] | add // 0) else error("missing .devices") end' 2>/dev/null) || list_rc=1
      fi
      if [ "$list_rc" -eq 0 ] && [ "$left" = "0" ]; then
        rm -rf "$sim_set"
      else
        echo "warning: simulator set $sim_set cleanup uncertain (list_rc=$list_rc, left=${left:-unknown}); retaining for reconciliation" >&2
      fi
    fi
  fi
}
on_signal() {
  local sig=$1
  cleanup
  trap - "$sig" EXIT
  kill -s "$sig" "$$"
}
trap cleanup EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

t_start=$(now_ms)

# Pick the newest available iOS Simulator runtime and a compatible iPhone device type.
info=$(bounded 30 "${simctl_cmd[@]}" list runtimes -j | /usr/bin/jq -r '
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

# Always refresh XCFrameworks from this commit's source so a reused ios-build cache slot
# from another commit can never be linked against this commit's Swift. Cargo skips
# unchanged crates quickly.
t_build0=$(now_ms)
if [ -n "${BARZ_SIMCTL_BIN:-}" ]; then
  echo "harness mode (BARZ_SIMCTL_BIN set): skipping build and refusing pass exit" >&2
else
  "$here/build.sh" ${pinned[@]+"${pinned[@]}"} xcframeworks >/dev/null
  "$here/build.sh" ${pinned[@]+"${pinned[@]}"} app-sim >/dev/null
fi
t_build1=$(now_ms)
app="$out/sim-app/Build/Products/Debug-iphonesimulator/BarzCamera.app"
if [ -z "${BARZ_SIMCTL_BIN:-}" ]; then
  [ -d "$app" ] || { echo "error: simulator app missing at $app" >&2; exit 1; }
fi

# Isolated CoreSimulator device set owned exclusively by this invocation, placed under
# BARZ_IOS_OUT/sim-sets (outside ephemeral scratch TMPDIR) so a retained set survives
# after provable removes scratch.
mkdir -p "$out/sim-sets"
sim_set=$(/usr/bin/mktemp -d "$out/sim-sets/barz-sim-set.XXXXXX")
echo "ios-sim-tests: owned set $sim_set" >&2

create_log=$(/usr/bin/mktemp "${TMPDIR:-/tmp}/barz-sim-create.XXXXXX")
tmp_files+=("$create_log")
t_sim0=$(now_ms)
create_started=1
timed "$timeout" "${simctl_cmd[@]}" --set "$sim_set" create "barz-sim-test-$$" "$devtype" "$rt" >"$create_log"
sim=$(tr -d "\r\n" <"$create_log")
[ -n "$sim" ] || { echo "error: failed to create ephemeral simulator" >&2; exit 1; }
create_done=1
t_create1=$(now_ms)

timed "$timeout" "${simctl_cmd[@]}" --set "$sim_set" boot "$sim"
timed "$timeout" "${simctl_cmd[@]}" --set "$sim_set" bootstatus "$sim" -b >/dev/null
t_boot1=$(now_ms)

timed "$timeout" "${simctl_cmd[@]}" --set "$sim_set" install "$sim" "$app"
t_install1=$(now_ms)

launch_log=$(/usr/bin/mktemp "${TMPDIR:-/tmp}/barz-sim-launch.XXXXXX")
tmp_files+=("$launch_log")
set +e
timed "$timeout" "${simctl_cmd[@]}" --set "$sim_set" launch --console-pty "$sim" org.barz.camera --selftest-events >"$launch_log" 2>&1
launch_rc=$?
set -e
launch_out=$(cat "$launch_log")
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

cleanup
if [ -n "${BARZ_SIMCTL_BIN:-}" ]; then
  echo "harness mode (BARZ_SIMCTL_BIN set): refusing pass exit" >&2
  exit 2
fi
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
