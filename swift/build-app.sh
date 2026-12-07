#!/bin/zsh
# Build script for the Trnscrb .app bundle.
#
# Requirements on macOS:
#   - Swift toolchain 6.0.3 on PATH (or use SWIFT_BIN env var)
#   - Apple Silicon (arm64) — CTranslate2 has no x86_64 release yet
#   - CT2 runtime available (install via pip install ctranslate2)
#
# Usage:
#   ./build-app.sh                 # build to build/Trnscrb.app
#   SWIFT_BIN=/path/to/swift ./build-app.sh
#   ./build-app.sh clean           # remove build/ before building
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_NAME="Trnscrb"
BUILD_DIR="${SCRIPT_DIR}/build"
APP_PATH="${BUILD_DIR}/${APP_NAME}.app"

# Swift toolchain — prefer SWIFT_BIN, fall back to PATH
SWIFT_BIN="${SWIFT_BIN:-$(command -v swift)}"
if [[ -z "${SWIFT_BIN}" ]]; then
    echo "Error: swift not found. Set SWIFT_BIN or add swift to PATH."
    exit 1
fi

echo "=== Trnscrb .app build ==="
echo "Swift:   ${SWIFT_BIN}"
echo "Build:   ${BUILD_DIR}"
echo "App:     ${APP_PATH}"
echo ""

# Check macOS
if [[ "$(uname)" != "Darwin" ]]; then
    echo "Error: This script must be run on macOS."
    echo "The .app bundle format is macOS-only."
    echo ""
    echo "To build on a Mac:"
    echo "  1. Install Swift toolchain 6.0.3"
    echo "  2. pip install ctranslate2  (gets the pre-built Apple Silicon wheel)"
    echo "  3. Run this script"
    exit 1
fi

# Clean
if [[ "${1:-}" == "clean" ]]; then
    echo "Removing build/..."
    rm -rf "${BUILD_DIR}"
fi

# Ensure build dir exists
mkdir -p "${BUILD_DIR}"

# 1. Build with SwiftPM (produces Release binary)
echo "[1/4] Building with SwiftPM..."
cd "${SCRIPT_DIR}"
"${SWIFT_BIN}" build -c release 2>&1
echo ""

# Find the compiled binary
BINARY=""
for candidate in \
    "${BUILD_DIR}/.build/release/trnscrb" \
    "${BUILD_DIR}/.build/debug/trnscrb" \
    "build/release/trnscrb" \
    "build/debug/trnscrb"; do
    if [[ -f "${candidate}" && -x "${candidate}" ]]; then
        BINARY="${candidate}"
        break
    fi
done

if [[ -z "${BINARY}" ]]; then
    echo "Error: compiled binary not found."
    echo "Searched paths:"
    for candidate in \
        "${BUILD_DIR}/.build/release/trnscrb" \
        "${BUILD_DIR}/.build/debug/trnscrb" \
        "build/release/trnscrb" \
        "build/debug/trnscrb"; do
        echo "  ${candidate}"
        [[ -f "${candidate}" ]] && echo "    (exists)" || echo "    (not found)"
    done
    exit 1
fi

echo "  Binary: ${BINARY}"
echo ""

# 2. Create .app bundle structure
echo "[2/4] Creating .app bundle..."

# .app is a bundle: Contents/MacOS/<binary>, Contents/Info.plist
mkdir -p "${APP_PATH}/Contents/MacOS"
mkdir -p "${APP_PATH}/Contents/Resources"

# Copy binary
cp "${BINARY}" "${APP_PATH}/Contents/MacOS/${APP_NAME}"
chmod +x "${APP_PATH}/Contents/MacOS/${APP_NAME}"

# Copy Info.plist
cp "${SCRIPT_DIR}/Info.plist" "${APP_PATH}/Contents/Info.plist"

# 2b. Generate app icon (optional — .app works without it)
ICON_DIR="${SCRIPT_DIR}/icons"
ICNS_PATH="${APP_PATH}/Contents/Resources/Trnscrb.icns"
if command -v swift &>/dev/null && command -v iconutil &>/dev/null; then
    echo "  Generating app icon..."
    SWIFT_BIN="${SWIFT_BIN}" swift "${SCRIPT_DIR}/Scripts/icon_gen.swift" "${ICNS_PATH}" "${ICON_DIR}" 2>/dev/null && \
        echo "    ✓ Icon generated" || \
        echo "    ⚠ Icon generation skipped (non-fatal — app runs fine without icon)"
else
    echo "  ⚠ Skipping icon (requires Swift + iconutil)"
fi
echo ""

# 3. Code sign (local signing — for distribution need an Apple Developer ID)
echo "[3/4] Signing app..."
if command -v codesign &>/dev/null; then
    ENTITLEMENTS="${SCRIPT_DIR}/entitlements.plist"
    if [[ -f "${ENTITLEMENTS}" ]]; then
        codesign --force --sign - \
            --entitlements "${ENTITLEMENTS}" \
            "${APP_PATH}" 2>&1 && \
            echo "  Signed with entitlements" || \
            echo "  Warning: signing failed (non-fatal for local use)"
    else
        codesign --force --sign - "${APP_PATH}" 2>&1 && \
            echo "  Signed (basic)" || \
            echo "  Warning: signing failed (non-fatal for local use)"
    fi
else
    echo "  codesign not found — skipping signing"
fi
echo ""

# 4. Verify
echo "[4/4] Verification..."
if file "${APP_PATH}/Contents/MacOS/${APP_NAME}" | grep -q "Mach-O"; then
    echo "  ✓ Binary is a Mach-O executable"
else
    echo "  ✗ Binary is NOT a Mach-O executable"
fi

if [[ -f "${APP_PATH}/Contents/Info.plist" ]]; then
    echo "  ✓ Info.plist present"
else
    echo "  ✗ Info.plist missing"
fi

if [[ "$(uname -m)" == "arm64" ]]; then
    echo "  ✓ Running on Apple Silicon (required for CTranslate2)"
else
    echo "  ⚠ Running on $(uname -m) — CTranslate2 may not work"
fi

# Bundle size
if command -v du &>/dev/null; then
    SIZE=$(du -sh "${APP_PATH}" 2>/dev/null | cut -f1)
    echo "  Bundle size: ${SIZE}"
fi

echo ""
echo "=== Done ==="
echo "Run: open \"${APP_PATH}\""
echo ""
echo "Notes:"
echo "  - CT2 model: ~/.config/trnscrb/models/whisper/"
echo "  - Notes dir: ~/meeting-notes"
echo "  - Requires: macOS 14+, microphone access, input monitoring,"
echo "    screen recording (for system audio capture)"
echo "  - Self-signed with your local developer identity — runs fine"
echo "    after you approve it in System Settings → Privacy & Security"