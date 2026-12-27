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
setopt NULL_GLOB

# Homebrew wraps the build in its own `sandbox-exec`. macOS refuses *nested*
# sandbox application — a process already inside a sandbox may only re-apply
# the identical profile — so SwiftPM's manifest sandbox then dies with
# `sandbox-exec: sandbox_apply: Operation not permitted`. The fix that
# actually works is `--disable-sandbox` on the `swift` command below (the
# `SWIFTPM_DISABLE_SANDBOX` / `HOMEBREW_NO_SANDBOX` env vars are not honored).
# The exports are kept as harmless belt-and-suspenders.
export HOMEBREW_NO_SANDBOX=1
export SWIFT_BUILD_SANDBOX=0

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

# 1. Build with SwiftPM (produces Release binaries)
echo "[1/4] Building with SwiftPM..."
cd "${SCRIPT_DIR}"
# --disable-sandbox: stop SwiftPM from applying its own (nested) manifest
# sandbox, which macOS rejects when brew is already sandboxing the build.
"${SWIFT_BIN}" build -c release --disable-sandbox --product trnscrb-app 2>&1
# Chrome native-messaging host (control-only Meet recording).
"${SWIFT_BIN}" build -c release --disable-sandbox --product trnscrb-browser-host 2>&1
echo ""

# Find the compiled binary
# The bundle wraps the menu-bar app product, not the CLI. Preference order
# mirrors the products: release app, debug app, then release CLI (a bundle
# built from the CLI cannot launch as a GUI).
BINARY=""
for candidate in \
    "${SCRIPT_DIR}/.build/release/trnscrb-app" \
    "${SCRIPT_DIR}/.build/debug/trnscrb-app" \
    "${BUILD_DIR}/.build/release/trnscrb-app" \
    "${BUILD_DIR}/.build/debug/trnscrb-app" \
    ".build/release/trnscrb-app" \
    ".build/debug/trnscrb-app"; do
    if [[ -f "${candidate}" && -x "${candidate}" ]]; then
        BINARY="${candidate}"
        break
    fi
done

if [[ -z "${BINARY}" ]]; then
    echo "Error: compiled binary not found."
    echo "Searched paths:"
    for candidate in \
        "${SCRIPT_DIR}/.build/release/trnscrb-app" \
        "${SCRIPT_DIR}/.build/debug/trnscrb-app"; do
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

# Copy the Chrome native-messaging host + extension into the bundle. The host
# must live OUTSIDE Contents/MacOS: a separately-signed helper keeps the app's
# designated requirement stable (so TCC grants survive), and macOS shows its
# own Screen-Recording prompt under the helper's identity.
HOST_BIN="${SCRIPT_DIR}/.build/release/trnscrb-browser-host"
if [[ -f "${HOST_BIN}" && -x "${HOST_BIN}" ]]; then
    cp "${HOST_BIN}" "${APP_PATH}/Contents/Resources/trnscrb-browser-host"
    chmod +x "${APP_PATH}/Contents/Resources/trnscrb-browser-host"
    codesign --force --sign - "${APP_PATH}/Contents/Resources/trnscrb-browser-host" 2>/dev/null || true
    echo "  ✓ trnscrb-browser-host bundled"
    # Ship the extension + host-manifest template next to it.
    if [[ -d "${SCRIPT_DIR}/../browser/extension" ]]; then
        cp -R "${SCRIPT_DIR}/../browser/extension" \
              "${APP_PATH}/Contents/Resources/trnscrb-browser-extension"
        for tmpl in host-manifest.json host-manifest-gecko.json; do
            if [[ -f "${SCRIPT_DIR}/../browser/$tmpl" ]]; then
                cp "${SCRIPT_DIR}/../browser/$tmpl" \
                   "${APP_PATH}/Contents/Resources/trnscrb-${tmpl}"
            fi
        done
        echo "  ✓ Meet extension bundled (browser/extension)"
    fi
else
    echo "  ⚠ trnscrb-browser-host not built — Meet extension will not work"
fi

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

# 2c. Bundle the CT2 + ONNX runtimes into the app so it is
# self-contained, then fix up the load commands.
#   CT2: linked at build time under the auditwheel name
#        libctranslate2-f05ccfd2.so; the dylib comes from the
#        ctranslate2 wheel — TRNSCRB_RUNTIME_LIBS points at the
#        unzipped wheel, or fall back to /usr/local/lib (CI links it).
#   ONNX: dlopen'd at run time (candidate @rpath/libonnxruntime.1.dylib);
#        the dylib comes from the onnxruntime wheel (optional).
echo "[2c/4] Bundling runtimes..."
APP_BIN="${APP_PATH}/Contents/MacOS/${APP_NAME}"
RES_LIBS="${APP_PATH}/Contents/Resources/libs"
mkdir -p "${RES_LIBS}"

RUNTIME_LIBS="${TRNSCRB_RUNTIME_LIBS:-/usr/local/lib}"
CT2_LIB_FILE=""
for candidate in \
    "${RUNTIME_LIBS}"/ctranslate2.libs/libctranslate2* \
    "${RUNTIME_LIBS}"/ctranslate2/.dylibs/libctranslate2* \
    "${RUNTIME_LIBS}"/libctranslate2*; do
    if [[ -f "${candidate}" ]]; then
        CT2_LIB_FILE="${candidate}"
        break
    fi
done
if [[ -n "${CT2_LIB_FILE}" ]]; then
    cp "${CT2_LIB_FILE}" "${RES_LIBS}/libctranslate2.dylib"
    echo "  ✓ CT2 runtime bundled ($(basename "${CT2_LIB_FILE}"))"
    # Rewrite every ctranslate2 load command to the bundled copy.
    otool -L "${APP_BIN}" | awk 'NR > 1 { print $1 }' | while read -r dep; do
        case "${dep}" in
            *ctranslate2*)
                install_name_tool -change "${dep}" \
                    "@executable_path/../Resources/libs/libctranslate2.dylib" \
                    "${APP_BIN}"
                ;;
        esac
    done
else
    echo "  ⚠ CT2 runtime not found — transcription will fail at run time"
fi

ONNX_LIB_FILE="${TRNSCRB_ONNXRUNTIME_LIB:-}"
if [[ -z "${ONNX_LIB_FILE}" || ! -f "${ONNX_LIB_FILE}" ]]; then
    ONNX_LIB_FILE=""
    for candidate in "${RUNTIME_LIBS}"/onnxruntime/capi/libonnxruntime*.dylib; do
        if [[ -f "${candidate}" ]]; then
            ONNX_LIB_FILE="${candidate}"
            break
        fi
    done
fi
if [[ -n "${ONNX_LIB_FILE}" ]]; then
    cp "${ONNX_LIB_FILE}" "${RES_LIBS}/libonnxruntime.1.dylib"
    echo "  ✓ ONNX runtime bundled ($(basename "${ONNX_LIB_FILE}"))"
else
    echo "  ⚠ ONNX runtime not found — diarization features stay disabled"
fi

# rpath for the bundled ONNX dlopen candidate.
install_name_tool -add_rpath "@executable_path/../Resources/libs" "${APP_BIN}" 2>/dev/null || true
echo ""

# 3. Code sign (local signing — for distribution need an Apple Developer ID)
echo "[3/4] Signing app..."
if command -v codesign &>/dev/null; then
    ENTITLEMENTS="${SCRIPT_DIR}/entitlements.plist"
    # A stable signing identity keeps the app's designated requirement the
    # same across rebuilds, which is what stops macOS dropping the user's
    # Input Monitoring / Accessibility grants on every upgrade. Created by
    # `scripts/make-signing-identity.sh`; absent on CI, where ad-hoc is fine.
    SIGN_KEYCHAIN="$HOME/Library/Keychains/trnscrb-signing.keychain-db"
    SIGN_PASS_FILE="$HOME/.config/trnscrb/signing-keychain-pass"
    if [[ -f "${SIGN_KEYCHAIN}" && -f "${SIGN_PASS_FILE}" ]]; then
        security unlock-keychain -p "$(cat "${SIGN_PASS_FILE}")" "${SIGN_KEYCHAIN}" >/dev/null 2>&1 || true
        if codesign --force --keychain "${SIGN_KEYCHAIN}" --sign "Trnscrb Local" \
                --entitlements "${ENTITLEMENTS}" "${APP_PATH}" 2>/dev/null; then
            echo "  Signed with the local identity (grants survive upgrades)"
        else
            echo "  ⚠ Stable identity unusable — falling back to ad-hoc"
        fi
    elif [[ -f "${ENTITLEMENTS}" ]]; then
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

if [[ -x "${APP_PATH}/Contents/Resources/trnscrb-browser-host" ]]; then
    echo "  ✓ trnscrb-browser-host bundled"
else
    echo "  ⚠ trnscrb-browser-host missing (Meet extension unavailable)"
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
echo "  - CT2 model: ~/.config/trnscrb/models/whisper-<size>/ (auto-downloaded)"
echo "  - Notes dir: ~/meeting-notes"
echo "  - Requires: macOS 14+, microphone access, input monitoring,"
echo "    screen recording (for system audio capture)"
echo "  - Self-signed with your local developer identity — runs fine"
echo "    after you approve it in System Settings → Privacy & Security"