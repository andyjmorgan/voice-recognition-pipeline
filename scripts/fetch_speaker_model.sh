#!/usr/bin/env bash
# Fetch the speaker embedding model into models/.
#
# WeSpeaker ResNet34, large-margin finetuned on VoxCeleb. 26 MB of ONNX, not
# committed to git — the Docker build pulls it the same way.
set -euo pipefail

DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/models}"
URL="https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx"
FILE="$DEST/voxceleb_resnet34_LM.onnx"

mkdir -p "$DEST"
if [[ -s "$FILE" ]]; then
  echo "already present: $FILE"
  exit 0
fi

echo "fetching speaker model -> $FILE"
curl -fsSL -o "$FILE.tmp" "$URL"
mv "$FILE.tmp" "$FILE"
ls -lh "$FILE"
