#!/usr/bin/env bash
# UI parity: the committed GTK ui-spec.json must equal what Swift's UISpec
# emits, and the GTK shell must keep consuming it.
#
#   ./deploy/ui-parity.sh               # check (CI + local)
#   ./deploy/ui-parity.sh --regenerate  # refresh the committed file
#
# Runs wherever the trnscrb CLI builds (macOS or Linux CI).
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=""
for candidate in swift/.build/release/trnscrb swift/.build/debug/trnscrb; do
  if [[ -x "$candidate" ]]; then BIN="$candidate"; break; fi
done
if [[ -z "$BIN" ]]; then
  (cd swift && swift build --product trnscrb)
  BIN="swift/.build/debug/trnscrb"
fi

if [[ "${1:-}" == "--regenerate" ]]; then
  "$BIN" spec --default > deploy/gtk/ui-spec.json
  echo "regenerated deploy/gtk/ui-spec.json"
  exit 0
fi

# 1. The committed spec must match the in-code UISpec.default.
"$BIN" spec --check deploy/gtk/ui-spec.json

# 2. The GTK shell must read the spec file at runtime.
grep -q 'ui-spec.json' deploy/gtk/trnscrb-shell.c \
  || { echo "parity: trnscrb-shell.c no longer reads ui-spec.json"; exit 1; }

# 3. The shell's compiled-in fallbacks must still match the committed spec:
#    every hex colour in the spec appears as a FALLBACK_ value, and the
#    HUD geometry matches the FALLBACK_ numbers.
while IFS= read -r hex; do
  grep -qF "$hex" deploy/gtk/trnscrb-shell.c \
    || { echo "parity: $hex missing from trnscrb-shell.c fallbacks"; exit 1; }
done < <(grep -oE '"#[0-9A-Fa-f]{6,8}"' deploy/gtk/ui-spec.json | tr -d '"' | sort -u)

for pair in 'FALLBACK_HUD_WIDTH:"width"' 'FALLBACK_HUD_HEIGHT:"height"' \
            'FALLBACK_HUD_RADIUS:"cornerRadius"' 'FALLBACK_BORDER_WIDTH:"borderWidth"' \
            'FALLBACK_FONT_SIZE:"fontSize"' 'FALLBACK_BOTTOM_INSET:"bottomInset"'; do
  const="${pair%%:*}"
  key="${pair#*:}"
  value=$(grep -oE "${key//[[:space:]]/}[[:space:]]*:[[:space:]]*[0-9]+" \
            deploy/gtk/ui-spec.json | grep -oE '[0-9]+$')
  grep -qF "${const} ${value}" deploy/gtk/trnscrb-shell.c \
    || { echo "parity: $const drifted from spec $key=$value"; exit 1; }
done

echo "ui parity OK: spec, shell fallbacks and runtime read all agree"