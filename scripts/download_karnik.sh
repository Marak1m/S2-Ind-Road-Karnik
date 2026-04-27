#!/usr/bin/env bash
# Download the Karnik Sentinel-2 Roads (India) dataset from Zenodo.
# Linux / macOS / RunPod. Windows users: run scripts/download_karnik.py instead.
#
# Usage: bash scripts/download_karnik.sh [DATA_DIR]
# Default DATA_DIR is ./data

set -euo pipefail
DATA_DIR="${1:-data}"
ZENODO="https://zenodo.org/records/15765738/files"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

for f in images_tif.zip masks_tif.zip; do
    if [ ! -f "$f" ]; then
        echo "=== Downloading $f ==="
        wget --continue "$ZENODO/$f"
    fi
    if [ ! -d "${f%.zip}" ]; then
        echo "=== Unzipping $f ==="
        unzip -q "$f"
    fi
done

echo ""
echo "=== Done. Layout: ==="
ls -la
echo ""
echo "Expected: images_tif/  masks_tif/  (each ~5,634 *.tif)"
