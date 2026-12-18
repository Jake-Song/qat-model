#!/usr/bin/env bash
# Profile a batch-1 decode on NVIDIA L4 or A100. Optionally supply a KL base file or token-only header.
set -euo pipefail
unset QAT_NCU_STEPS
model=${1:?Pass a Qwen3.5-4B Q4_K_M GGUF}
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)
case "$gpu" in
    "NVIDIA L4") arch=89; peak=300; name=l4 ;;
    *A100*40GB*) arch=80; peak=1555; name=a100 ;;
    *A100*80GB*PCIe*|*A100*PCIe*80GB*) arch=80; peak=1935; name=a100 ;;
    *A100*SXM*80GB*) arch=80; peak=2039; name=a100 ;;
    *) echo "Unsupported GPU: $gpu" >&2; exit 1 ;;
esac
out=${3:-runs/$name-roof}
echo "$gpu, SM $arch, peak $peak GB/s"
tokens=${2:-"$out/wiki.ids"}
root=$(cd "$(dirname "$0")/.." && pwd)
bin=${BUILD:-"$root/build"}/bin
cuda=${CUDA_HOME:-/usr/local/cuda}
mkdir -p "$out"
if [[ -z ${2:-} ]]; then
    (
        cd "$out"
        curl -fsSL --retry 3 'https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=validation&offset=0&length=100' -o wiki.json
        curl -fsSL --retry 3 'https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer.json' -o tokenizer.json
        python3 - <<'PY'
import json
from pathlib import Path
import struct
from tokenizers import Tokenizer

text = "".join(r["row"]["text"] for r in json.loads(Path("wiki.json").read_text())["rows"])
ids = Tokenizer.from_file("tokenizer.json").encode(text, add_special_tokens=False).ids[:2304]
Path("wiki.ids").write_bytes(struct.pack("<8s3i2304i", b"_logits_", 2304, 248320, 1, *ids))
PY
        echo 'e252eab4344eb9354baf9a45085a41e87d122f871030bf25d8c74ed56fe709d0  wiki.ids' | sha256sum -c -
    )
fi
nvcc -arch=sm_"$arch" -std=c++17 -O3 "$root/native/qwen35/decode_bandwidth.cu" -o "$out/bw"
g++ -O2 -std=c++17 -shared -fPIC -I"$cuda/include" "$root/native/cupti_trace.cpp" \
    -L"$cuda/lib64" -lcupti -o "$out/trace.so"
args=("$model" --bench "$tokens" --prompt 2048 --generate 256)
for pass in plain1 traced plain2; do
    if [[ $pass == traced ]]; then
        QAT_KERNELS="$out/decode.tsv" LD_PRELOAD="$out/trace.so" \
            "$bin/qwen35-decode" "${args[@]}" > "$out/$pass.json"
    else
        "$bin/qwen35-decode" "${args[@]}" > "$out/$pass.json"
    fi
    cat "$out/$pass.json"
    nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv -i 0
done
for past in 2176 2176 256 8192; do "$out/bw" "$past"; done | tee "$out/bandwidth.log"

# Optional. The runtime must permit access to GPU performance counters.
summary_args=(--peak-gbs "$peak")
if [[ ${NCU:-0} == 1 ]]; then
    metrics=dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum
    QAT_NCU_STEPS=1 ncu --profile-from-start off --graph-profiling graph \
        --clock-control none --cache-control none --metrics "$metrics" --csv --print-units base \
        "$bin/qwen35-decode" "${args[@]}" | tee "$out/dram.log"
    summary_args+=(--ncu "$out/dram.log")
fi
python3 "$root/scripts/summarize-decode.py" "$out/decode.tsv" "${summary_args[@]}" | tee "$out/summary.json"
