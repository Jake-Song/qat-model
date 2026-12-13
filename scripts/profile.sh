#!/usr/bin/env bash
set -euo pipefail
model=${1:?usage: scripts/profile.sh R2.gguf CORPUS OUTPUT_DIR}
corpus=${2:?missing corpus}
out=${3:?missing output directory}
bin=${BUILD:-build}/bin/qat-profile
mkdir "$out"
sha256sum "$model" > "$out/model.sha256"
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop -o "$out/r2" \
    "$bin" "$model" "$corpus" > "$out/trace.log" 2>&1
nsys export --type sqlite --output "$out/r2.sqlite" "$out/r2.nsys-rep" >> "$out/trace.log" 2>&1
"$bin" "$model" "$corpus" "$out/routes.csv" > "$out/audit.log" 2>&1
python -m qbench.profile "$out" > "$out/profile.json"
