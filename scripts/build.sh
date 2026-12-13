#!/usr/bin/env bash
set -euo pipefail
src=${LLAMA_SRC:-"$HOME/llama.cpp"}
build=${BUILD:-"$PWD/build"}
backend=${1:-cpu}
case "$backend" in
    cpu) cuda=OFF ;;
    a100) cuda=ON ;;
    *) echo 'Usage: scripts/build.sh cpu|a100' >&2; exit 2 ;;
esac
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA="$cuda" -DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DBUILD_SHARED_LIBS=ON
cmake --build "$build" -j "${JOBS:-4}" --target llama-quantize llama-perplexity llama-server
bin="$build/bin"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -I"$src/include" -I"$src/ggml/include" \
    "$(dirname "$0")/../native/probe.cpp" -L"$bin" -Wl,-rpath,'$ORIGIN' \
    -lllama -lggml -lggml-base -o "$bin/qat-probe"
git -C "$src" rev-parse HEAD > "$bin/llama-revision"
git -C "$src" diff HEAD | sha256sum > "$bin/llama-diff.sha256"
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fopenmp -Wall -Wextra \
    -I"$src/ggml/include" "$(dirname "$0")"/../native/quantize/*.cpp \
    -L"$bin" -Wl,-rpath,'$ORIGIN' -lggml-base -o "$bin/qat-quantize"
if [[ "$backend" == a100 ]]; then
    cuda_root=${CUDA_HOME:-/usr/local/cuda}
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -I"$src/include" -I"$src/ggml/include" \
        -I"$cuda_root/include" "$(dirname "$0")/../native/profile.cpp" \
        -L"$bin" -Wl,-rpath,'$ORIGIN' -L"$cuda_root/lib64" \
        -lllama -lggml -lggml-base -lcudart -ldl -o "$bin/qat-profile"
fi
