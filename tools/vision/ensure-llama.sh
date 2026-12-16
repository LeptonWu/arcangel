#!/usr/bin/env bash
# Also used by the installer before Docker snapshots the build context.
set -euo pipefail
cd "$(dirname "$0")/../.."
path=third_party/llama.cpp
if [[ ! -f "$path/tools/mtmd/CMakeLists.txt" ]]; then
    if [[ ! -e .git ]] || ! command -v git >/dev/null; then
        echo "Missing $path. Run git submodule update --init --depth 1 -- $path in the source checkout before copying it." >&2
        exit 1
    fi
    git submodule update --init --checkout --depth 1 -- "$path"
fi

# Docker and the A580 sandbox receive the source tree without usable Git
# metadata. In a Git checkout, protect local work if the revision differs.
if [[ -e .git && -e "$path/.git" ]] && command -v git >/dev/null; then
    expected=$(git rev-parse --verify ":$path" 2>/dev/null || true)
    actual=$(git -C "$path" rev-parse --verify HEAD 2>/dev/null || true)
    if [[ -n "$expected" && -n "$actual" && "$actual" != "$expected" ]]; then
        echo "$path is at $actual, expected $expected. Save local work and run git submodule update --init -- $path" >&2
        exit 1
    fi
fi
