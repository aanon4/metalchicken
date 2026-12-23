#!/bin/bash
# Downloads test models into Models/ (git-ignored) and verifies checksums.
# Usage: tools/fetch_models.sh [tiny] [tokenizers] [moonlight]   (default: tiny)
#   moonlight: Moonlight-16B-A3B BF16 (~32 GB download) into
#   Models/moonlight-16b-a3b/bf16, then INT4 experts (~11 GB, Kimi K2's
#   compressed-tensors format) into Models/moonlight-16b-a3b/int4.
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

# Moonlight-16B-A3B at a pinned revision. Shards are checked against the
# repo's LFS SHA-256s for that revision; downloads resume. Moonshot's .py
# files are never downloaded.
MOONLIGHT_REVISION=476b36a473d4467f94469414bef6cee75c9c8172
fetch_moonlight() {
    local repo=moonshotai/Moonlight-16B-A3B
    local dest="$ROOT/Models/moonlight-16b-a3b"
    local src="$dest/bf16"
    if [ -f "$dest/int4/model.safetensors.index.json" ]; then
        echo "INT4 model already at $dest/int4 (delete it to rebuild from BF16)"
        return
    fi
    mkdir -p "$src"
    local base="https://huggingface.co/$repo/resolve/$MOONLIGHT_REVISION"
    curl -sfL -o "$dest/tree.json" "https://huggingface.co/api/models/$repo/tree/$MOONLIGHT_REVISION"
    for f in config.json generation_config.json model.safetensors.index.json tiktoken.model tokenizer_config.json; do
        [ -f "$src/$f" ] || curl -sfL -o "$src/$f" "$base/$f"
    done
    python3 -I -c '
import json, sys
for e in json.load(open(sys.argv[1])):
    if e["path"].endswith(".safetensors"):
        print(e["lfs"]["oid"] + "  " + e["path"])' "$dest/tree.json" > "$dest/SHA256SUMS"
    while read -r sum name; do
        if [ -f "$src/$name.ok" ]; then continue; fi
        echo "downloading $name"
        curl -fL -C - --retry 5 --retry-delay 5 -o "$src/$name" "$base/$name"
        echo "$sum  $src/$name" | shasum -a 256 -c - >/dev/null
        touch "$src/$name.ok"
    done < "$dest/SHA256SUMS"
    echo "$TIKTOKEN_SHA256  $src/tiktoken.model" | shasum -a 256 -c -
    echo "BF16 model ready at $src"
    if [ ! -f "$dest/int4/model.safetensors.index.json" ]; then
        "$ROOT/.venv/bin/python" -I "$ROOT/tools/quantize_int4.py" "$src" "$dest/int4"
    fi
    echo "INT4 model ready at $dest/int4"
}

[ $# -eq 0 ] && set -- tiny
for what in "$@"; do
    case "$what" in
        tiny) fetch_tiny ;;
        tokenizers)
            fetch_tokenizer moonshotai/Kimi-K2.6 kimi-k2.6
            fetch_tokenizer moonshotai/Moonlight-16B-A3B moonlight-16b-a3b ;;
        moonlight) fetch_moonlight ;;
        *) echo "unknown model '$what'" >&2; exit 2 ;;
    esac
done
