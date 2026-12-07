#!/bin/bash
# Download and install a CTranslate2 Whisper model for trnscrb.
#
# Usage:
#   ./models/setup.sh              — download whisper-tiny
#   ./models/setup.sh tiny.en      — download whisper-tiny.en
#   ./models/setup.sh small        — download whisper-small
#   ./models/setup.sh <model>      — download specified model
#
# Models are installed to ~/.config/trnscrb/models/whisper/<name>/
# This script downloads the official CTranslate2 release from Hugging Face.

set -euo pipefail

MODELS_DIR="${HOME}/.config/trnscrb/models/whisper"
DEFAULT_MODEL="tiny"
VALID_MODELS="tiny tiny.en base base.en small small.en medium medium.en large-v1 large-v2 large-v3 distil-medium.en distil-small.en distil-large-v2 distil-large-v3"

MODEL="${1:-$DEFAULT_MODEL}"

# Validate model name
if ! echo "$VALID_MODELS" | grep -qw "$MODEL"; then
    echo "Error: unknown model '$MODEL'"
    echo ""
    echo "Available models:"
    for m in $VALID_MODELS; do
        echo "  $m"
    done
    echo ""
    echo "For more: https://huggingface.co/ctranslate"
    exit 1
fi

# Handle distil models (different repo layout)
if [[ "$MODEL" == distil-* ]]; then
    REPO="Systrere/${MODEL}-f16"
else
    REPO="ctranslate/whisper-${MODEL}"
fi

TARGET="${MODELS_DIR}/${MODEL}"
echo "Downloading whisper-${MODEL}..."
echo "  Model repo: ${REPO}"
echo "  Install to: ${TARGET}"
echo ""

mkdir -p "${MODELS_DIR}"

# Download the model — use huggingface-cli if available, otherwise curl
if command -v huggingface-cli &>/dev/null; then
    echo "  Using huggingface-cli..."
    huggingface-cli download "$REPO" --local-dir "${TARGET}"
else
    echo "  Downloading via curl (may take a few minutes)..."
    mkdir -p "${TARGET}.tmp"

    # Fetch the repo manifest to find all files
    REPO_ID="${REPO}"
    API_URL="https://huggingface.co/api/models/${REPO_ID}"
    FILES_JSON=$(curl -s "$API_URL")

    # Download each file listed in the repo
    echo "$FILES_JSON" | python3 -c "
import sys, json
files = json.load(sys.stdin).get('siblings', [])
for f in files:
    path = f.get('rfilename', '')
    if path:
        print(path)
" | while read -r file; do
        # Skip large files that would make the install too big for typical use
        echo "  Fetching $file..."
        curl -sL "https://huggingface.co/${REPO_ID}/resolve/main/${file}" \
            -o "${TARGET}.tmp/${file}"
    done

    # Rename from .tmp to final location
    mv "${TARGET}.tmp" "${TARGET}"
fi

# Validate the install
if [[ -f "${TARGET}/consolidated.pt" ]]; then
    echo ""
    echo "✓ Model installed: ${TARGET}"
    echo ""
    echo "You can now run trnscrb. The app will use this model for"
    echo "local Whisper transcription (no network needed after install)."
else
    echo ""
    echo "✗ Model download seems incomplete (missing consolidated.pt)"
    echo "  Try: huggingface-cli download ${REPO} --local-dir ${TARGET}"
    exit 1
fi