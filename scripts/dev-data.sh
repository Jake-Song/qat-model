#!/usr/bin/env bash
# Public validation/dev splits only. Recheck the hashes before pairing runs.
set -euo pipefail
root=${1:?usage: scripts/dev-data.sh OUTPUT_DIR}
mkdir -p "$root/km"
rows() {
    local dataset=$1 config=$2 split=$3 offset=$4 file=$5
    curl --retry 3 -fsSLG https://datasets-server.huggingface.co/rows \
        --data-urlencode "dataset=$dataset" --data-urlencode "config=$config" \
        -d "split=$split&offset=$offset&length=100" -o "$file"
}
rows Salesforce/wikitext wikitext-2-raw-v1 validation 0 "$root/Salesforce%2Fwikitext.json"
for offset in {100..700..100}; do
    rows Salesforce/wikitext wikitext-2-raw-v1 validation "$offset" "$root/w$offset.json"
done
rows TIGER-Lab/MMLU-Pro default validation 0 "$root/TIGER-Lab%2FMMLU-Pro.json"
curl --retry 3 -fsSL 'https://datasets-server.huggingface.co/splits?dataset=HAERAE-HUB%2FKMMLU' -o "$root/km.json"
python -c 'import json,sys
for r in json.load(open(sys.argv[1]))["splits"]:
    if r["split"] == "dev":
        print(r["config"])' "$root/km.json" |
while IFS= read -r subject; do
    [[ "$subject" != */* && -n "$subject" ]]
    rows HAERAE-HUB/KMMLU "$subject" dev 0 "$root/km/$subject.json"
done
python -m qbench.devset "$root"
(cd "$root" && sha256sum -c - <<'EOF'
4b4e2fa4484da1ff49c5bc5240ca5d218a31385bfc4caa21282ec98d8a1f83e5  dev.txt
84876ea13da2e2a7769f6d3fe3d1c3b74734fa12c32d6c921b389c188e6f4279  dev.jsonl
EOF
)
