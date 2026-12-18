#!/usr/bin/env bash
set -euo pipefail
bin=${BUILD:-build}/bin
fixture=${1:?pass stories15M.gguf and a new output directory}
out=${2:?pass a new output directory}
echo "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a  $fixture" | sha256sum -c -
mkdir "$out"
extra=()
case "${3:-dense}" in
    dense) ;;
    hybrid)
        python tests/tiny_hybrid.py "$fixture" "$out/synthetic.gguf"
        fixture="$out/synthetic.gguf"
        extra=(--candidate "$out/control.gguf")
        ;;
    *) echo 'Choose dense or hybrid' >&2; exit 2 ;;
esac
"$bin/llama-quantize" "$fixture" "$out/ref.gguf" BF16 >"$out/bf16.log" 2>&1
if [[ ${#extra[@]} -gt 0 ]]; then
    "$bin/llama-quantize" "$out/ref.gguf" "$out/control.gguf" Q8_0 >"$out/q8.log" 2>&1
fi
"$bin/llama-quantize" "$out/ref.gguf" "$out/q4.gguf" Q4_0 >"$out/q4.log" 2>&1
for i in {1..25}; do
    echo 'Once upon a time, Lily saw two small birds in the garden. One bird was blue. The other bird was red.'
done > "$out/text.txt"
python -m qbench --smoke --bin "$bin" --out "$out/run" --bf16 "$out/ref.gguf" \
    "${extra[@]}" --methods reference fp16 mse --steps 16 --extra Q4="$out/q4.gguf" \
    --corpus "$out/text.txt" --tasks examples/smoke.jsonl --ctx 128 --chunks 2 \
    --probe 64 --prompt 64 --generate 16 --server-ctx 128 --warmups 1 --repeats 3
python tests/check_smoke.py "$out/run" "${3:-dense}"
