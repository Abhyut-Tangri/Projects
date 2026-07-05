#!/bin/bash
# Build CCStatus.app — menu-bar state widget for Claude Code.
#
# Default: Objective-C/AppKit build (Sources/main.m) via clang — works with
# any Command Line Tools install.
#
# ./build.sh --swift builds the SwiftUI MenuBarExtra variant (Sources/main.swift)
# instead. As of 2026-07-03 the CLT on this machine has a compiler/SDK version
# mismatch that breaks ALL swiftc compilation ("this SDK is not supported by
# the compiler"); repair with:
#   sudo rm -rf /Library/Developer/CommandLineTools && xcode-select --install
set -euo pipefail

cd "$(dirname "$0")"
APP=build/CCStatus.app
MACOS="$APP/Contents/MacOS"

rm -rf build
mkdir -p "$MACOS"

if [ "${1:-}" = "--swift" ]; then
    swiftc -O -parse-as-library \
        -target arm64-apple-macosx13.0 \
        Sources/main.swift \
        -o "$MACOS/CCStatus"
else
    clang -O2 -fobjc-arc -framework AppKit \
        Sources/main.m \
        -o "$MACOS/CCStatus"
fi

cat > "$APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>com.local.ccstatus</string>
    <key>CFBundleName</key>
    <string>CCStatus</string>
    <key>CFBundleExecutable</key>
    <string>CCStatus</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>LSUIElement</key>
    <true/>
</dict>
</plist>
EOF

# Ad-hoc sign so Gatekeeper is happy with a personal local build.
codesign --force -s - "$APP"

echo "Built $PWD/$APP"
