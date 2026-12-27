#!/usr/bin/env bash
# Runs a barz test binary built for aarch64-apple-ios on an attached iPhone: wraps it in a
# minimal app (libLiteRt and its Metal accelerator in Frameworks), signs it for the
# development team, installs it, copies test data into the app's own container, and launches
# it with its output on the console.
#
#   run-on-device.sh DEVICE LITERT_LIB TEST_BINARY [--data SRC=DEST]... [--env K=V]... [--each-test] [-- ARGS]
#
# DEVICE is a devicectl identifier. LITERT_LIB holds libLiteRt.dylib and
# libLiteRtMetalAccelerator.dylib built for iphoneos. Each --data copies SRC (a file or a
# directory) to DEST under the app's data container (its HOME), once: an existing DEST is
# kept. --env sets the test's environment (a leading ~/ is the container: see
# barz_testing::data_path). --each-test launches the app once for each test the binary
# lists (ARGS filtering them), not once for all: see below. The team id is read from
# ~/.barz/team; the profile is the App ID's own (`barz-dev ios provision`), else the team's wildcard one.
#
# Written for the bash macOS ships (3.2), which a check runs it with: an empty array is
# expanded only behind a test that it is set.
set -euo pipefail
device=$1 lib=$2 binary=$3
shift 3
data=() env=() args=() each=0
while [ $# -gt 0 ]; do
  case "$1" in
  --data) data+=("$2"); shift 2 ;;
  --env) env+=("$2"); shift 2 ;;
  --each-test) each=1; shift ;;
  --) shift; args=("$@"); break ;;
  *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
unset SDKROOT DEVELOPER_DIR
x() { /usr/bin/xcrun "$@"; }

team=$(tr -d '[:space:]' <"$HOME/.barz/team")
bundle_id=org.barz.tests
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# The App ID's own development profile (`barz-dev ios provision`), which carries the
# kernel entitlements a model this size needs; else the team's wildcard one. Then the
# certificate it names that this keychain can sign with.
profile= kernel=
for want in "$team.$bundle_id" "$team.*"; do
  for p in "$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles"/*.mobileprovision; do
    /usr/bin/security cms -D -i "$p" >"$work/profile.plist" 2>/dev/null || continue
    [ "$(/usr/bin/plutil -extract Entitlements.application-identifier raw -o - "$work/profile.plist")" = "$want" ] || continue
    profile=$p
    break 2
  done
done
[ -n "$profile" ] || { echo "no development profile for $bundle_id in team $team" >&2; exit 1; }
for key in com.apple.developer.kernel.extended-virtual-addressing com.apple.developer.kernel.increased-memory-limit; do
  if [ "$(/usr/libexec/PlistBuddy -c "Print :Entitlements:$key" "$work/profile.plist" 2>/dev/null)" = true ]; then
    kernel+="  <key>$key</key><true/>
"
  fi
done
echo "profile: $(/usr/bin/plutil -extract Name raw -o - "$work/profile.plist")"
identity=
for i in $(seq 0 9); do
  der=$(/usr/bin/plutil -extract "DeveloperCertificates.$i" raw -o - "$work/profile.plist" 2>/dev/null) || break
  hash=$(echo "$der" | /usr/bin/base64 -d | /usr/bin/shasum -a 1 | cut -d' ' -f1 | tr a-f A-F)
  if /usr/bin/security find-identity -v -p codesigning | grep -q "$hash"; then identity=$hash; break; fi
done
[ -n "$identity" ] || { echo "no signing identity in this keychain matches the profile" >&2; exit 1; }

app="$work/BarzTests.app"
mkdir -p "$app/Frameworks"
cp "$binary" "$app/BarzTests"
cp "$lib/libLiteRt.dylib" "$lib/libLiteRtMetalAccelerator.dylib" "$app/Frameworks/"
chmod u+w "$app/BarzTests" "$app/Frameworks/"*
x install_name_tool -add_rpath @executable_path/Frameworks "$app/BarzTests" 2>/dev/null || true
cp "$profile" "$app/embedded.mobileprovision"
cat >"$app/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>$bundle_id</string>
  <key>CFBundleExecutable</key><string>BarzTests</string>
  <key>CFBundleName</key><string>BarzTests</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.0.1</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>CFBundleSupportedPlatforms</key><array><string>iPhoneOS</string></array>
  <key>MinimumOSVersion</key><string>16.0</string>
  <key>UIDeviceFamily</key><array><integer>1</integer></array>
  <key>UIFileSharingEnabled</key><true/>
  <key>UILaunchScreen</key><dict/>
  <key>UIApplicationSceneManifest</key><dict>
    <key>UIApplicationSupportsMultipleScenes</key><false/>
    <key>UISceneConfigurations</key><dict>
      <key>UIWindowSceneSessionRoleApplication</key><array><dict>
        <key>UISceneConfigurationName</key><string>Default</string>
        <key>UISceneDelegateClassName</key><string>BarzTestScene</string>
      </dict></array>
    </dict>
  </dict>
</dict></plist>
EOF
cat >"$work/entitlements.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>application-identifier</key><string>$team.$bundle_id</string>
  <key>com.apple.developer.team-identifier</key><string>$team</string>
  <key>get-task-allow</key><true/>
$(printf "%b" "$kernel")</dict></plist>
EOF
for f in "$app/Frameworks/"*; do /usr/bin/codesign -f -s "$identity" "$f"; done
/usr/bin/codesign -f -s "$identity" --entitlements "$work/entitlements.plist" "$app"
echo "signed $app with: $(/usr/bin/codesign -d --entitlements - --xml "$app" 2>/dev/null | /usr/bin/plutil -convert json -o - - | tr -d "{}\"" )"

x devicectl device install app --device "$device" "$app" >/dev/null
echo "installed $bundle_id on $device"
for pair in ${data[@]+"${data[@]}"}; do
  src=${pair%%=*} dest=${pair#*=}
  if x devicectl device info files --device "$device" --domain-type appDataContainer \
    --domain-identifier "$bundle_id" --subdirectory "$dest" >/dev/null 2>&1; then
    echo "kept $dest (already on the device)"
    continue
  fi
  x devicectl device copy to --device "$device" --domain-type appDataContainer \
    --domain-identifier "$bundle_id" --source "$src" --destination "$dest" >/dev/null
  echo "copied $src to $dest"
done
json="{"
for kv in ${env[@]+"${env[@]}"}; do json+="\"${kv%%=*}\":\"${kv#*=}\","; done
json="${json%,}}"
# devicectl refuses an environment of nothing.
environment=()
if [ "$json" != "{}" ]; then environment=(--environment-variables "$json"); fi
launch() {
  x devicectl device process launch --device "$device" --console --terminate-existing \
    ${environment[@]+"${environment[@]}"} "$bundle_id" "$@"
}
if [ "$each" = 0 ]; then
  launch ${args[@]+"${args[@]}"}
  exit
fi
# One launch a test: iOS kills an app that has not finished launching 20 seconds after it
# started (the launch watchdog, 0x8BADF00D), and a test binary never tells it it has. A
# test that passes prints "test result: ok"; the run fails if any does not. (The console
# ends its lines with CRLF.)
tests=$(launch --list --format terse ${args[@]+"${args[@]}"} | tr -d "\r" | sed -n "s/: test\$//p")
[ -n "$tests" ] || { echo "no tests listed" >&2; exit 1; }
failed=()
while IFS= read -r t <&3; do
  echo "== $t"
  out=$(launch --exact "$t" ${args[@]+"${args[@]}"} </dev/null 2>&1 | tr -d "\r") || true
  printf "%s\n" "$out" | grep -vE "^(INFO|WARNING): "
  printf "%s\n" "$out" | grep -q "^test result: ok\. 1 passed" || failed+=("$t")
done 3<<<"$tests"
echo "$(($(wc -l <<<"$tests") - ${#failed[@]})) of $(wc -l <<<"$tests") tests passed, each in its own launch"
for t in ${failed[@]+"${failed[@]}"}; do echo "FAILED: $t"; done
[ ${#failed[@]} = 0 ]
