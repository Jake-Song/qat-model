#!/usr/bin/env bash
# Build on Jetson Orin (SM87). Only the CPU-side GGUF reader needs to be built from llama.cpp.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export LLAMA_SRC=${LLAMA_SRC:-"$HOME/llama.cpp"}
export BUILD=${BUILD:-"$root/build/orin"}
export ARCH=87
cmake -S "$LLAMA_SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF
cmake --build "$BUILD" --target ggml-base -j "${JOBS:-2}"
bash "$root/scripts/build-qwen35.sh"
