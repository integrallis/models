#!/usr/bin/env bash
# Build the llama.cpp logits oracle (#477) against an independently built llama.cpp.
#
#   models-bench/oracle/build.sh LLAMA_CPP_SOURCE OUTPUT_DIR
#
# LLAMA_CPP_SOURCE is a llama.cpp checkout whose build/bin holds libllama (build it with
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF
#   cmake --build build --target llama
# for a CPU-only oracle; record any other flags beside the result). The revision, the build's
# CMake flags and the binaries' SHA-256 are written to OUTPUT_DIR/oracle-build.txt, because a
# cross-implementation claim names the oracle revision it was made against
# (scripts/oracle-revision.sh says why the clone on disk is not enough).
set -euo pipefail

source=${1:?usage: build.sh LLAMA_CPP_SOURCE OUTPUT_DIR}
output=${2:?usage: build.sh LLAMA_CPP_SOURCE OUTPUT_DIR}
script_dir=$(cd "$(dirname "$0")" && pwd)
[[ -d $source/build/bin ]] || { echo "no build/bin under $source; build libllama first" >&2; exit 1; }
mkdir -p "$output"

c++ -O2 -std=c++17 -Wno-deprecated-declarations \
  -I "$source/include" -I "$source/ggml/include" \
  "$script_dir/llama-logits-oracle.cpp" \
  -L "$source/build/bin" -Wl,-rpath,"$source/build/bin" -lllama -lggml -lggml-base \
  -o "$output/llama-logits-oracle"

if command -v sha256sum >/dev/null; then hash=(sha256sum); else hash=(shasum -a 256); fi
{
  echo "llama.cpp: $(git -C "$source" rev-parse HEAD) ($(git -C "$source" log -1 --format=%cd --date=short))"
  echo "llama.cpp dirty: $(git -C "$source" status --porcelain --untracked-files=no | wc -l | tr -d ' ') tracked change(s)"
  echo "cmake flags: $(grep -E '^(GGML_METAL|GGML_BLAS|GGML_NATIVE|CMAKE_BUILD_TYPE):' "$source/build/CMakeCache.txt" | tr '\n' ' ')"
  echo "driver source sha256: $("${hash[@]}" "$script_dir/llama-logits-oracle.cpp" | awk '{print $1}')"
  "${hash[@]}" "$output/llama-logits-oracle" "$source"/build/bin/libllama*.* "$source"/build/bin/libggml*.*
} > "$output/oracle-build.txt"
cat "$output/oracle-build.txt"
