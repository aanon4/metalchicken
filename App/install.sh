#!/bin/bash
# Builds MetalChicken.app (menu + helper) and installs it in ~/Applications,
# re-registering the helper (a replaced app needs the old registration
# cleared first).
set -euo pipefail
cd "$(dirname "$0")"
xcodegen --quiet
# The team in project.yml by default; DEVELOPMENT_TEAM=XXXXXXXXXX for
# another, DEVELOPMENT_TEAM= (empty) for an ad hoc build.
if [ "${DEVELOPMENT_TEAM+set}" = set ] && [ -z "$DEVELOPMENT_TEAM" ]; then
    sign=(DEVELOPMENT_TEAM= CODE_SIGN_IDENTITY=-)
elif [ -n "${DEVELOPMENT_TEAM:-}" ]; then
    sign=(DEVELOPMENT_TEAM="$DEVELOPMENT_TEAM" -allowProvisioningUpdates)
else
    sign=(-allowProvisioningUpdates)
fi
# Not -quiet: it prints "error: the following command failed with exit code 0"
# for compilations that only gave warnings (Xcode 27.3).
mkdir -p build
log="$PWD/build/install.log"
if ! xcodebuild -project MetalChicken.xcodeproj -scheme MetalChickenMenu -configuration Release \
    -derivedDataPath build "${sign[@]}" build >"$log" 2>&1; then
    grep -E "error:|\*\* BUILD FAILED" "$log" >&2 || tail -20 "$log" >&2
    echo "the build failed; all its output: $log" >&2
    exit 1
fi
app="$HOME/Applications/MetalChicken.app"
if [ -d "$app" ]; then
    osascript -e 'quit app id "dev.metalchicken.MetalChicken"' 2>/dev/null || true
    "$app/Contents/MacOS/MetalChicken" --unregister || true
    sleep 3
    rm -rf "$app"
fi
mkdir -p "$HOME/Applications"
ditto build/Build/Products/Release/MetalChicken.app "$app"
# Background Task Management keeps the app's record (and its signer) from
# the first registration; LaunchServices and a launch refresh it, else the
# helper meets a launch constraint violation (seen going ad hoc -> team).
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$app"
# An ad hoc build is known by its code hash: the first registration after a
# replace can still meet the old one (launch constraint violation), so
# clear and register with the new build until the helper answers.
# (3 s between unregistering and registering was not always enough; 8 was.)
for attempt in 1 2 3 4; do
    "$app/Contents/MacOS/MetalChicken" --unregister >/dev/null 2>&1 || true
    sleep $((attempt * 4))
    "$app/Contents/MacOS/MetalChicken" --register
    sleep 4
    if "$app/Contents/MacOS/MetalChicken" --snapshot | grep -q '"pid"'; then break; fi
    open "$app"     # the menu registers the helper itself at launch
    sleep 6
    if "$app/Contents/MacOS/MetalChicken" --snapshot | grep -q '"pid"'; then break; fi
    if [ "$attempt" = 4 ]; then echo "the helper did not start: see Console for chickend" >&2; exit 1; fi
done
echo "installed $app (open it for the menu; the helper logs to ~/Library/Logs/MetalChicken/helper.log)"
