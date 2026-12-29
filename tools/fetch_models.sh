#!/bin/bash
# Downloads test models into Models/ (git-ignored) and verifies checksums.
# Usage: tools/fetch_models.sh [tiny] [tokenizers] [moonlight] [qwen4] [qwen3-30b] [deepseek-v2-lite] [nemotron3-nano]
#   (default: tiny)
#   tokenizers: Kimi K2.6, Moonlight, Qwen4-35B-A3B, TinyLlama and Mistral v0.3 tokenizer files.
#   qwen4: Qwen4-35B-A3B converted shard by shard (~114 GB download, ~46 GB
#   kept) into Models/qwen4-35b-a3b/int4.
#   qwen3-30b: Qwen3-30B-A3B likewise (~61 GB download, ~17 GB kept) into
#   Models/qwen3-30b-a3b/int4.
#   deepseek-v2-lite: DeepSeek-V2-Lite-Chat likewise (~31 GB download) into
#   Models/deepseek-v2-lite-chat/int4.
#   nemotron3-nano: NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 likewise (~63 GB
#   download) into Models/nemotron-3-nano-30b-a3b/int4.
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

# Sentencepiece-style (byte fallback) tokenizers at pinned revisions, each
# file checked by SHA-256: TinyLlama (a legacy Prepend file read by
# transformers' LlamaTokenizer) and Mistral v0.3 (Metaspace, read as written).
fetch_pinned_tokenizer() {
    local repo=$1 rev=$2 dest="$ROOT/Models/$3-tokenizer"; shift 3
    mkdir -p "$dest"
    for pair in "$@"; do
        local f=${pair%%:*} want=${pair#*:}
        [ -f "$dest/$f" ] || curl -sfL -o "$dest/$f" "https://huggingface.co/$repo/resolve/$rev/$f"
        echo "$want  $dest/$f" | shasum -a 256 -c - >/dev/null || { echo "$dest/$f: SHA-256 mismatch" >&2; exit 1; }
    done
    echo "tokenizer ready at $dest"
}
fetch_sentencepiece_tokenizers() {
    fetch_pinned_tokenizer TinyLlama/TinyLlama-1.1B-Chat-v1.0 fe8a4ea1ffedaf415f4da2f062534de366a451e6 tinyllama-1.1b-chat \
        tokenizer.json:bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e \
        tokenizer_config.json:7b41ba7d0eb91e77914ca3dafde559ea3e19878769b7e68409e89bed5222e77a \
        config.json:486bedda3a6988332e60d9638a09ca4b260d34ebcf1b19e22cf3b140b63d8fe9
    fetch_pinned_tokenizer mistralai/Mistral-7B-Instruct-v0.3 c170c708c41dac9275d15a8fff4eca08d52bab71 mistral-7b-instruct-v0.3 \
        tokenizer.json:e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49 \
        tokenizer_config.json:0533dec9cfe319163801b6618d0f3ec9cfa126b6288e3df5deca6e32acb09cd2 \
        config.json:affafc6478ec0fd07a32f0ca57aa2fc57743f4d17d6730f86a96ac24d1507f99
}

# A checkpoint converted shard by shard: each source shard is downloaded to
# DEST/download, checked against the revision's LFS SHA-256, converted into
# DEST/int4 by quantize_int4.py (int4 routed experts; Qwen4 also an
# int8-per-row n-gram table in ngram-* files, vision dropped), then deleted.
# Needs the output plus one source shard on disk; resumable. The repo's .py
# files are never downloaded.
# Usage: convert_by_shard REPO REVISION DEST "SMALL FILES" [FILE:SHA256 ...]
convert_by_shard() {
    local repo=$1 revision=$2 dest=$3 files=$4
    shift 4
    local src="$dest/download" out="$dest/int4"
    local base="https://huggingface.co/$repo/resolve/$revision"
    mkdir -p "$src" "$out" "$dest/done"
    curl -sfL -o "$dest/tree.json" "https://huggingface.co/api/models/$repo/tree/$revision"
    for f in $files; do
        [ -f "$src/$f" ] || curl -sfL -o "$src/$f" "$base/$f"
    done
    local check
    for check in "$@"; do
        echo "${check#*:}  $src/${check%%:*}" | shasum -a 256 -c - >/dev/null
    done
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
        --source "$repo@$revision"
    echo "int4 model ready at $out"
}

# Qwen4-35B-A3B (BF16 113.6 GB): ~46 GB kept.
fetch_qwen4() {
    local dest="$ROOT/Models/qwen4-35b-a3b"
    if [ -f "$dest/int4/model.safetensors.index.json" ]; then
        echo "Qwen4 int4 model already at $dest/int4"
        return
    fi
    convert_by_shard Qwen/Qwen4-35B-A3B "$QWEN4_REVISION" "$dest" \
        "config.json generation_config.json model.safetensors.index.json tiktoken.model tokenizer_config.json" \
        "tiktoken.model:$QWEN4_TIKTOKEN_SHA256"
}

# Qwen3-30B-A3B (Qwen3-MoE, Apache-2.0; BF16 61.1 GB): ~17 GB kept. Its
# small files come from the pinned revision (no LFS checksums for them).
QWEN3_30B_REVISION=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
fetch_qwen3_30b() {
    local dest="$ROOT/Models/qwen3-30b-a3b"
    if [ -f "$dest/int4/model.safetensors.index.json" ]; then
        echo "Qwen3-30B-A3B int4 model already at $dest/int4"
        return
    fi
    convert_by_shard Qwen/Qwen3-30B-A3B "$QWEN3_30B_REVISION" "$dest" \
        "config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json merges.txt"
}

# DeepSeek-V2-Lite-Chat (DeepSeek License; BF16 31.4 GB): int4 routed
# experts, shard by shard. Its .py files are never downloaded.
DEEPSEEK_V2_LITE_REVISION=85864749cd611b4353ce1decdb286193298f64c7
fetch_deepseek_v2_lite() {
    local dest="$ROOT/Models/deepseek-v2-lite-chat"
    if [ -f "$dest/int4/model.safetensors.index.json" ]; then
        echo "DeepSeek-V2-Lite-Chat int4 model already at $dest/int4"
        return
    fi
    convert_by_shard deepseek-ai/DeepSeek-V2-Lite-Chat "$DEEPSEEK_V2_LITE_REVISION" "$dest" \
        "config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json"
}

# NVIDIA-Nemotron-3-Nano-30B-A3B (NVIDIA Open Model License): routed
# experts int4, the rest BF16. NVIDIA's .py files are never downloaded.
NEMOTRON3_NANO_REVISION=bf77c3174f68ad409e1c2aa60daeb46e32d1c606
fetch_nemotron3_nano() {
    local dest="$ROOT/Models/nemotron-3-nano-30b-a3b"
    if [ -f "$dest/int4/model.safetensors.index.json" ]; then
        echo "Nemotron 3 Nano int4 model already at $dest/int4"
        return
    fi
    convert_by_shard nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 "$NEMOTRON3_NANO_REVISION" "$dest" \
        "config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json chat_template.jinja special_tokens_map.json"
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
        "$ROOT/.venv/bin/python" -I "$ROOT/tools/quantize_int4.py" "$src" "$dest/int4" --fitted \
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
            fetch_qwen4_tokenizer
            fetch_sentencepiece_tokenizers ;;
        moonlight) fetch_moonlight ;;
        qwen4) fetch_qwen4 ;;
        qwen3-30b) fetch_qwen3_30b ;;
        deepseek-v2-lite) fetch_deepseek_v2_lite ;;
        nemotron3-nano) fetch_nemotron3_nano ;;
        *) echo "unknown model '$what'" >&2; exit 2 ;;
    esac
done
