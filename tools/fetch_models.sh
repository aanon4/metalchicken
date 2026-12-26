#!/bin/bash
# Downloads test models into Models/ (git-ignored) and verifies checksums.
# Usage: tools/fetch_models.sh [tiny] [tokenizers] [moonlight] [qwen4]   (default: tiny)
#   tokenizers: Kimi K2.6, Moonlight and Qwen4-35B-A3B tokenizer files.
#   qwen4: Qwen4-35B-A3B converted shard by shard (~114 GB download, ~46 GB
#   kept) into Models/qwen4-35b-a3b/int4.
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

# Qwen4-35B-A3B tokenizer files at the pinned model revision (no .py files:
# tokenization_qwen4.py is read, never run). tokenizer_config.json and
# config.json are small git files, checked by git blob hash.
QWEN4_REVISION=c93e56b88723044caa5fb44d752795e41f7a0cc8
QWEN4_TIKTOKEN_SHA256=0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315
fetch_qwen4_tokenizer() {
    local dest="$ROOT/Models/qwen4-35b-a3b-tokenizer"
    local base="https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/$QWEN4_REVISION"
    mkdir -p "$dest"
    for f in tiktoken.model tokenizer_config.json config.json; do
        [ -f "$dest/$f" ] || curl -sfL -o "$dest/$f" "$base/$f"
    done
    echo "$QWEN4_TIKTOKEN_SHA256  $dest/tiktoken.model" | shasum -a 256 -c -
    for pair in tokenizer_config.json:2b41c8b4e2d42db09607c728785cb5e2bb47b60a \
                config.json:9158e5703f20a821b60b0b32ee7f56c228a4ca29; do
        local f=${pair%%:*} want=${pair#*:}
        [ "$(git hash-object "$dest/$f")" = "$want" ] || { echo "$f: git hash mismatch" >&2; exit 1; }
    done
    echo "tokenizer ready at $dest"
}

# Qwen4-35B-A3B (BF16 113.6 GB) converted shard by shard: each source shard
# is downloaded to Models/qwen4-35b-a3b/download, checked against the
# revision's LFS SHA-256, converted into .../int4 (int4 routed experts,
# int8-per-row n-gram table in ngram-* files, vision dropped), then deleted.
# Needs ~46 GB for the output plus one source shard; resumable. Qwen's .py
# files are never downloaded.
fetch_qwen4() {
    local repo=Qwen/Qwen4-35B-A3B
    local dest="$ROOT/Models/qwen4-35b-a3b"
    local src="$dest/download" out="$dest/int4"
    local base="https://huggingface.co/$repo/resolve/$QWEN4_REVISION"
    if [ -f "$out/model.safetensors.index.json" ]; then
        echo "Qwen4 int4 model already at $out"
        return
    fi
    mkdir -p "$src" "$out" "$dest/done"
    curl -sfL -o "$dest/tree.json" "https://huggingface.co/api/models/$repo/tree/$QWEN4_REVISION"
    for f in config.json generation_config.json model.safetensors.index.json tiktoken.model tokenizer_config.json; do
        [ -f "$src/$f" ] || curl -sfL -o "$src/$f" "$base/$f"
    done
    echo "$QWEN4_TIKTOKEN_SHA256  $src/tiktoken.model" | shasum -a 256 -c - >/dev/null
    python3 -I -c '
import json, sys
for e in json.load(open(sys.argv[1])):
    if e["path"].endswith(".safetensors"):
        print(e["lfs"]["oid"], e["lfs"]["size"], e["path"])' "$dest/tree.json" > "$dest/SHA256SUMS"
    local n=0 total
    total=$(wc -l < "$dest/SHA256SUMS" | tr -d ' ')
    while read -r sum size name; do
        n=$((n + 1))
        if [ -f "$dest/done/$name" ]; then continue; fi
        local free_kb need_kb
        free_kb=$(df -k "$dest" | awk 'NR==2 {print $4}')
        need_kb=$(( (size - $( [ -f "$src/$name" ] && stat -f %z "$src/$name" || echo 0 )) / 1024 + 4 * 1024 * 1024 ))
        if [ "$free_kb" -lt "$need_kb" ]; then
            echo "not enough disk for $name: $((free_kb / 1048576)) GB free, need $((need_kb / 1048576)) GB" >&2
            exit 1
        fi
        echo "[$n/$total] downloading $name ($((size / 1000000)) MB)"
        curl -fL -C - --retry 5 --retry-delay 5 -o "$src/$name" "$base/$name"
        echo "$sum  $src/$name" | shasum -a 256 -c - >/dev/null
        "$ROOT/.venv/bin/python" -I "$ROOT/tools/quantize_int4.py" --shard "$src/$name" "$out"
        rm -f "$src/$name"
        touch "$dest/done/$name"
    done < "$dest/SHA256SUMS"
    "$ROOT/.venv/bin/python" -I "$ROOT/tools/quantize_int4.py" --finish "$src" "$out" \
        --source "Qwen/Qwen4-35B-A3B@$QWEN4_REVISION"
    echo "Qwen4 int4 model ready at $out"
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
        "$ROOT/.venv/bin/python" -I "$ROOT/tools/quantize_int4.py" "$src" "$dest/int4" \
            --source "moonshotai/Moonlight-16B-A3B@$MOONLIGHT_REVISION"
    fi
    echo "INT4 model ready at $dest/int4"
}

[ $# -eq 0 ] && set -- tiny
for what in "$@"; do
    case "$what" in
        tiny) fetch_tiny ;;
        tokenizers)
            fetch_tokenizer moonshotai/Kimi-K2.6 kimi-k2.6
            fetch_tokenizer moonshotai/Moonlight-16B-A3B moonlight-16b-a3b
            fetch_qwen4_tokenizer ;;
        moonlight) fetch_moonlight ;;
        qwen4) fetch_qwen4 ;;
        *) echo "unknown model '$what'" >&2; exit 2 ;;
    esac
done
