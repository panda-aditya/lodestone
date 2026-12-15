#!/usr/bin/env bash
# Runs the HNSW reproduction sweep fixed in docs/HNSW_REPRODUCTION.md.
#
#   scripts/hnsw_repro.sh OUT_DIR
#
# Needs the benchmark built with -DLODESTONE_BUILD_BENCH=ON (BENCH below) and
# the datasets plus their ground truth under $LODESTONE_DATA. Writes
# OUT_DIR/meta.json, one JSON-lines file per dataset and OUT_DIR/load.csv.
#
# Since D-043 both libraries run in one process per setting with their timed
# passes interleaved, a sampler on the Windows side logs outside CPU load the
# whole time, and settings whose search ran under more outside load than the
# protocol allows are measured once more at the end, into OUT_DIR/remeasure/.
#
# To measure part of the grid only, set DATASETS and M_VALUES, e.g.
#   DATASETS=glove-100-angular M_VALUES="32 48" scripts/hnsw_repro.sh OUT_DIR
set -euo pipefail

OUT=${1:?usage: scripts/hnsw_repro.sh OUT_DIR}
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
BENCH=${BENCH:-$HOME/lodestone-build/bench/lodestone_bench_hnsw}
DATA=${LODESTONE_DATA:-$HOME/lodestone-data}
REPO=$(cd "$(dirname "$0")/.." && pwd)

read -r -a M_VALUES <<<"${M_VALUES:-8 16 32 48}"
EF_CONSTRUCTION=200
EFS=10,16,24,32,48,64,96,128,192,256,384,512,768,1024
BUILD_CPUS=0,2,4,6,8,10,12,14   # one logical CPU per physical core
SEARCH_CPU=2

power() {
    # Win32_Battery.BatteryStatus 2 means on AC power. Empty when not on WSL.
    powershell.exe -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' 2>/dev/null | tr -d '\r' || true
}
plan() {
    powercfg.exe /getactivescheme 2>/dev/null | tr -d '\r' | sed -n 's/.*(\(.*\)).*/\1/p' || true
}

cat > "$OUT/meta.json" <<EOF
{
  "protocol": "docs/HNSW_REPRODUCTION.md",
  "commit": "$(git -C "$REPO" rev-parse HEAD)$(git -C "$REPO" diff --quiet HEAD -- . || echo -dirty)",
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "cpu": "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')",
  "kernel": "$(uname -r)",
  "battery_status_at_start": "$(power)",
  "power_plan": "$(plan)",
  "m_values": [$(IFS=,; echo "${M_VALUES[*]}")],
  "ef_construction": $EF_CONSTRUCTION,
  "efs": [$EFS],
  "build_cpus": "$BUILD_CPUS",
  "search_cpu": $SEARCH_CPU
}
EOF

# Outside load, sampled on the Windows side for the whole sweep (D-043).
STOP="$OUT/.stop-load-sampler"
rm -f "$STOP"
SAMPLER=""
if command -v powershell.exe >/dev/null && command -v wslpath >/dev/null; then
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$REPO/scripts/load_sampler.ps1")" \
        -Out "$(wslpath -w "$OUT")\\load.csv" -StopFile "$(wslpath -w "$OUT")\\.stop-load-sampler" &
    SAMPLER=$!
    trap 'touch "$STOP"' EXIT
else
    echo "warning: not on WSL; outside load is not sampled" >&2
fi

metric_of() { case "$1" in sift-128-euclidean) echo l2 ;; glove-100-angular) echo cosine ;; esac; }

measure() {  # measure DATASET M OUTFILE
    local name=$1 m=$2 out=$3
    echo "$(date -u +%H:%M:%S) $name M=$m" >&2
    taskset -c "$BUILD_CPUS" "$BENCH" --data "$DATA/$name" --metric "$(metric_of "$name")" --lib both \
        --M "$m" --ef-construction "$EF_CONSTRUCTION" --seed 0 --build-threads 8 \
        --ef "$EFS" --k 10 --repeats 5 --search-cpu "$SEARCH_CPU" >> "$out"
}

for spec in "sift-128-euclidean l2" "glove-100-angular cosine"; do
    read -r name _ <<<"$spec"
    [[ " ${DATASETS:-$name} " == *" $name "* ]] || continue
    out="$OUT/$name.jsonl"
    : > "$out"
    for m in "${M_VALUES[@]}"; do
        measure "$name" "$m" "$out"
    done
done

# Settings whose search ran under too much outside load are measured once
# more; the protocol uses the second measurement, flagged or not.
if [[ -n "$SAMPLER" ]]; then
    sleep 6  # one more load sample after the last search
    while read -r name m; do
        [[ -n "$name" ]] || continue
        mkdir -p "$OUT/remeasure"
        echo "remeasuring $name M=$m (outside load)" >&2
        measure "$name" "$m" "$OUT/remeasure/$name.jsonl"
    done < <(PYTHONPATH="$REPO/python" python3 -m lodestone.hnsw_repro flagged "$OUT")
    sleep 6
    touch "$STOP"
    wait "$SAMPLER" || true
    rm -f "$STOP"
fi

# Record when the sweep ended and the power source then.
python3 - "$OUT/meta.json" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(power)" <<'EOF'
import json, sys
path, ended, power = sys.argv[1:]
meta = json.load(open(path))
meta["ended_utc"] = ended
meta["battery_status_at_end"] = power
json.dump(meta, open(path, "w"), indent=2)
open(path, "a").write("\n")
EOF
echo "done: $OUT" >&2
