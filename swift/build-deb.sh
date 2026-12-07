#!/usr/bin/env bash
# Build a .deb package for trnscrb-server on Debian/Ubuntu (bookworm+)
# Usage: swift/build-deb.sh [version]
#
# Prerequisites:
#   1. Build the server first: swift build --target TrnscrbServer
#   2. CT2 runtime must be on the system (installed by trnscrb pip package
#      or available at /usr/local/lib/libctranslate2-f05ccfd2.so.4.9.2)

set -euo pipefail

VERSION="${1:-1.0.0}"
BUILD_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$BUILD_DIR/.build/x86_64-unknown-linux-gnu/debug"
STAGING="$(mktemp -d)/trnscrb-deb-build"
OUT="$(pwd)/build"

mkdir -p "$STAGING"/{DEBIAN,usr/local/bin,usr/local/lib}

# Copy Swift binary
cp "$BUILD_DIR/trnscrb-server" "$STAGING/usr/local/bin/"
chmod 755 "$STAGING/usr/local/bin/trnscrb-server"

# Bundle CT2 runtime lib (the actual .so file, not a symlink)
CT2_LIB=""
for candidate in \
  /usr/local/lib/libctranslate2-f05ccfd2.so.4.9.2 \
  /usr/local/lib/libctranslate2-f05ccfd2.so; do
  if [ -f "$candidate" ] && readelf -d "$candidate" 2>/dev/null | grep -q 'SONAME.*libctranslate2'; then
    CT2_LIB="$candidate"
    break
  fi
done

if [ -z "$CT2_LIB" ]; then
  echo "ERROR: Cannot find libctranslate2-f05ccfd2.so.4.9.2"
  echo "  Install the trnscrb Python package or place the library in /usr/local/lib/"
  exit 1
fi

cp "$CT2_LIB" "$STAGING/usr/local/lib/"
ln -s "libctranslate2-f05ccfd2.so.4.9.2" "$STAGING/usr/local/lib/libctranslate2-f05ccfd2.so"

# Control file
cat > "$STAGING/DEBIAN/control" <<CTRL
Package: trnscrb-server
Version: $VERSION
Section: utils
Priority: optional
Architecture: amd64
Maintainer: trnscrb <trnscrb@example.com>
Description: Headless meeting transcription server with REST + MCP endpoints
 trnscrb-server provides a REST API + MCP endpoints for meeting
 transcription on Linux/macOS. Features include transcript
 storage, action items persistence, and MCP tool discovery.
 It bundles the CTranslate2 inference runtime for speech
 recognition.
CTRL

# postinst
cat > "$STAGING/DEBIAN/postinst" <<'POST'
#!/bin/sh
ldconfig
if [ -f /usr/local/lib/libctranslate2-f05ccfd2.so.4.9.2 ] && \
   [ ! -L /usr/local/lib/libctranslate2-f05ccfd2.so ]; then
    ln -sf libctranslate2-f05ccfd2.so.4.9.2 /usr/local/lib/libctranslate2-f05ccfd2.so
fi
exit 0
POST
chmod 755 "$STAGING/DEBIAN/postinst"

# Build .deb
mkdir -p "$OUT"
dpkg-deb --build "$STAGING" "$OUT/trnscrb-server_${VERSION}_amd64.deb"
echo "Built: $OUT/trnscrb-server_${VERSION}_amd64.deb"

# Cleanup
rm -rf "$STAGING"
