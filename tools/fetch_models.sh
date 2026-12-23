#!/bin/bash
# Downloads test models into Models/ (git-ignored) and verifies checksums.
# Usage: tools/fetch_models.sh [tiny]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

fetch_tiny() {
    local repo=shibatch/tinydeepseekv3-3m
    local dest="$ROOT/Models/tinydeepseekv3-3m"
    mkdir -p "$dest/hf"
    local base="https://huggingface.co/$repo/resolve/main"
    curl -sfL -o "$dest/SHA256SUMS" "$base/SHA256SUMS"
    for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
        [ -f "$dest/hf/$f" ] || curl -sfL -o "$dest/hf/$f" "$base/hf/$f"
    done
    (cd "$dest" && grep -E '\./hf/' SHA256SUMS | sed 's#\./##' | shasum -a 256 -c -)
    echo "tiny model ready at $dest/hf"
}

case "${1:-tiny}" in
    tiny) fetch_tiny ;;
    *) echo "unknown model '$1'" >&2; exit 2 ;;
esac
