#!/bin/bash
# Downloads test models into Models/ (git-ignored) and verifies checksums.
# Usage: tools/fetch_models.sh [tiny] [tokenizers]   (default: tiny)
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

# Tokenizer files only (no weights) for Kimi K2.6 and Moonlight. Both use
# the same tiktoken.model; their special-token names differ.
TIKTOKEN_SHA256=b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103
fetch_tokenizer() {
    local repo=$1 dest="$ROOT/Models/$2-tokenizer"
    mkdir -p "$dest"
    local base="https://huggingface.co/$repo/resolve/main"
    for f in tiktoken.model tokenizer_config.json config.json; do
        [ -f "$dest/$f" ] || curl -sfL -o "$dest/$f" "$base/$f"
    done
    echo "$TIKTOKEN_SHA256  $dest/tiktoken.model" | shasum -a 256 -c -
    echo "tokenizer ready at $dest"
}

[ $# -eq 0 ] && set -- tiny
for what in "$@"; do
    case "$what" in
        tiny) fetch_tiny ;;
        tokenizers)
            fetch_tokenizer moonshotai/Kimi-K2.6 kimi-k2.6
            fetch_tokenizer moonshotai/Moonlight-16B-A3B moonlight-16b-a3b ;;
        *) echo "unknown model '$what'" >&2; exit 2 ;;
    esac
done
