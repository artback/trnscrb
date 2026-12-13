#!/bin/zsh
# Create the local code-signing identity used by build-app.sh.
#
# Ad-hoc signatures change on every build, and macOS drops the app's privacy
# grants (Input Monitoring, Accessibility, Microphone) when the identity
# changes. A self-signed certificate gives the app a stable designated
# requirement, so grants survive `brew upgrade`.
#
# Run once per machine:
#   zsh swift/scripts/make-signing-identity.sh
set -euo pipefail

IDENTITY_NAME="Trnscrb Local"
KEYCHAIN="$HOME/Library/Keychains/trnscrb-signing.keychain-db"
PASS_FILE="$HOME/.config/trnscrb/signing-keychain-pass"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if security find-identity -v -p codesigning "$KEYCHAIN" 2>/dev/null | grep -q "$IDENTITY_NAME"; then
  echo "identity already present in $KEYCHAIN"
  exit 0
fi

PW="$(openssl rand -hex 16)"
mkdir -p "$(dirname "$PASS_FILE")"
umask 077
printf '%s' "$PW" > "$PASS_FILE"

openssl req -x509 -newkey rsa:2048 -keyout "$TMP/k.pem" -out "$TMP/c.pem" \
  -days 3650 -nodes -subj "/CN=$IDENTITY_NAME" \
  -addext "extendedKeyUsage=codeSigning" \
  -addext "keyUsage=critical,digitalSignature" 2>/dev/null
# -legacy: macOS Security cannot read OpenSSL 3's default PKCS#12 MAC
openssl pkcs12 -export -legacy -out "$TMP/c.p12" -inkey "$TMP/k.pem" -in "$TMP/c.pem" \
  -passout "pass:$PW" 2>/dev/null

security delete-keychain "$KEYCHAIN" 2>/dev/null || true
security create-keychain -p "$PW" "$KEYCHAIN"
security set-keychain-settings -t 36000 -u "$KEYCHAIN"
security unlock-keychain -p "$PW" "$KEYCHAIN"
security import "$TMP/c.p12" -k "$KEYCHAIN" -P "$PW" -T /usr/bin/codesign -A >/dev/null
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$PW" "$KEYCHAIN" >/dev/null

echo "created '$IDENTITY_NAME' in $KEYCHAIN"
echo "password stored in $PASS_FILE (mode 600)"
echo "build-app.sh will now sign with it automatically"
