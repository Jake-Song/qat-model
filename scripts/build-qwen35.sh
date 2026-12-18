#!/usr/bin/env bash
# Build the native Qwen3.5-4B decode runner. ARCH is the CUDA compute capability (80 for A100,
# 75 for Turing). The GGUF parser comes from the llama.cpp build in $BUILD (scripts/build.sh).
set -euo pipefail
src=${LLAMA_SRC:-"$HOME/llama.cpp"}
build=${BUILD:-"$PWD/build"}
arch=${ARCH:-80}
bin="$build/bin"
here="$(dirname "$0")/../native/qwen35"
host=$(command -v g++-12 || command -v g++)
flags=(-std=c++17 -O3 -lineinfo -ccbin "$host" -gencode "arch=compute_$arch,code=sm_$arch"
       -I"$src/ggml/include" -L"$bin" -Xlinker -rpath -Xlinker '$ORIGIN' -lggml-base)
nvcc "${flags[@]}" "$here/gemv_test.cu" -o "$bin/qwen35-gemv-test"
if [[ -f "$here/main.cu" ]]; then
    nvcc "${flags[@]}" "$here/main.cu" -o "$bin/qwen35-decode"
fi
