#!/usr/bin/env bash
# Rebuild only the CUDA plugin for the PrismML b12368 Linux release.
# GGML_CUDA_PTQ1_SM75=0 disables both prefill and decode changes at runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
rev=cefef7c9d1415814ef2d00ca721ee1b8a6984d55
sha=4855651c141d43c156e562452e3d3fb742f7e65d433954993449679c7716dc27
release=build/llama-prism-b12368-cefef7c
tarball=build/prism-cefef7c.tar.gz
src=build/prism-src-cefef7c
obj=build/prism-sm75
bin=build/prism-sm75-opt
patches=patches/prism-sm75

if [[ ! -f "$release/libggml-cuda.so" || ! -x "$release/llama-server" ]]; then
    echo "Expected the PrismML b12368 Linux CUDA release in $release" >&2
    exit 1
fi
if [[ ! -f "$tarball" ]]; then
    curl -fL "https://codeload.github.com/PrismML-Eng/llama.cpp/tar.gz/$rev" -o "$tarball.part"
    echo "$sha  $tarball.part" | sha256sum -c -
    mv "$tarball.part" "$tarball"
fi
echo "$sha  $tarball" | sha256sum -c -
if [[ ! -d "$src" ]]; then
    mkdir -p "$src"
    tar -xzf "$tarball" --strip-components=1 -C "$src"
fi
# Check every hunk before editing a previously extracted source tree.
if patch -d "$src" -p1 --forward --dry-run --batch -F0 -s < "$patches/backend.patch" >/dev/null; then
    patch -d "$src" -p1 --forward --batch -F0 < "$patches/backend.patch"
elif ! patch -d "$src" -p1 -R --forward --dry-run --batch -F0 -s < "$patches/backend.patch" >/dev/null; then
    echo "Source in $src differs from both the pinned release and the patched version." >&2
    exit 1
fi
for header in "$patches"/*.cuh; do
    dst="$src/ggml/src/ggml-cuda/${header##*/}"
    cmp -s "$header" "$dst" || cp "$header" "$dst"
done

cc=$(command -v "${CC:-gcc-12}")
cxx=$(command -v "${CXX:-g++-12}")
cmake -G Ninja -S "$src" -B "$obj" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_CUDA_HOST_COMPILER="$cxx" \
    -DCMAKE_CUDA_ARCHITECTURES=75-real -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN' \
    -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
    -DGGML_CCACHE=OFF -DGGML_CUDA_NCCL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build "$obj" --target ggml-cuda -j "${JOBS:-3}"

# The dynamic loader searches the executable's own directory for backends.
mkdir -p "$bin"
for file in "$release"/*; do
    if [[ "${file##*/}" != libggml-cuda.so ]]; then
        cp -a --remove-destination "$file" "$bin/"
    fi
done
cp --remove-destination "$obj/bin/libggml-cuda.so" "$bin/"
echo "PrismML SM75 binaries are in $bin"
