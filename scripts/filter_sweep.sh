#!/usr/bin/env bash
# Runs a filtered-search sweep fixed in docs/FILTERED_SEARCH.md, section 5.
#
#   SPLIT=calib METHODS=exact,traverse2 scripts/filter_sweep.sh OUT_DIR
#   SPLIT=test METHODS=planner,traverse1,traverse2,exact,postfilter,hnswlib \
#       THRESHOLD_SIFT=... THRESHOLD_GLOVE=... THRESHOLD_YFCC=... scripts/filter_sweep.sh OUT_DIR
#
# Needs the benchmark built with -DLODESTONE_BUILD_BENCH=ON (BENCH below), and
# under $LODESTONE_DATA each dataset with its filters/ directory: the
# workloads from `python -m lodestone.filter_workloads` and their ground truth
# from `lodestone_bench_filter gt`. Writes OUT_DIR/meta.json, one JSON-lines
# file per dataset and OUT_DIR/load.csv.
#
# As in the hnswlib reproduction (D-043), a sampler on the Windows side logs
# outside CPU load for the whole sweep, and every (dataset, workload, level)
# whose searches ran under more outside load than the protocol allows is
# measured once more at the end, into OUT_DIR/remeasure/.
#
# DATASETS and WORKLOADS narrow the sweep, e.g.
#   DATASETS=sift-128-euclidean WORKLOADS="label-rand label-neg" ...
set -euo pipefail

OUT=${1:?usage: SPLIT=calib|test METHODS=... scripts/filter_sweep.sh OUT_DIR}
SPLIT=${SPLIT:?set SPLIT to calib or test}
METHODS=${METHODS:?set METHODS, e.g. exact,traverse2}
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
BENCH=${BENCH:-$HOME/lodestone-build/p3-bench/lodestone_bench_filter}
DATA=${LODESTONE_DATA:-$HOME/lodestone-data}
REPO=$(cd "$(dirname "$0")/.." && pwd)

# Section 5.6: one graph per dataset, M 32 and efConstruction 200, 8 threads.
M=32
EF_CONSTRUCTION=200
EFS=10,16,24,32,48,64,96,128,192,256,384,512,768,1024,2048,4096
BUILD_CPUS=0,2,4,6,8,10,12,14   # one logical CPU per physical core
SEARCH_CPU=2
REPEATS=5
SYNTHETIC="label-rand label-pos label-neg range-rand range-pos range-neg mixed"

power() {
    powershell.exe -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' 2>/dev/null | tr -d '\r' || true
}
plan() {
    powercfg.exe /getactivescheme 2>/dev/null | tr -d '\r' | sed -n 's/.*(\(.*\)).*/\1/p' || true
}
metric_of() { case "$1" in sift-128-euclidean | yfcc-1m) echo l2 ;; glove-100-angular) echo cosine ;; esac; }
# Section 5.4: the first 1,000 queries calibrate on SIFT and GloVe, 5,000 on YFCC.
calib_of() { case "$1" in yfcc-1m) echo 5000 ;; *) echo 1000 ;; esac; }
workloads_of() { case "$1" in yfcc-1m) echo tags ;; *) echo "$SYNTHETIC" ;; esac; }
threshold_of() {
    case "$1" in
        sift-128-euclidean) echo "${THRESHOLD_SIFT:-0}" ;;
        glove-100-angular) echo "${THRESHOLD_GLOVE:-0}" ;;
        yfcc-1m) echo "${THRESHOLD_YFCC:-0}" ;;
    esac
}
values_of() {
    case "$1" in
        range-rand | mixed) echo "--values values-rand" ;;
        range-pos | range-neg) echo "--values values-proj" ;;
    esac
}

# Git inside WSL cannot read the .git file of a worktree created by Windows git, so the
# caller may pass the commit in LODESTONE_COMMIT (checked clean on the Windows side).
commit_id() {
    if [[ -n "${LODESTONE_COMMIT:-}" ]]; then
        echo "$LODESTONE_COMMIT"
        return
    fi
    local h
    h=$(git -C "$REPO" rev-parse HEAD 2>/dev/null) || { echo unknown; return; }
    git -C "$REPO" diff --quiet HEAD -- . 2>/dev/null || h="$h-dirty"
    echo "$h"
}

cat > "$OUT/meta.json" <<JSON
{
  "protocol": "docs/FILTERED_SEARCH.md section 5",
  "commit": "$(commit_id)",
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "cpu": "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')",
  "kernel": "$(uname -r)",
  "battery_status_at_start": "$(power)",
  "power_plan": "$(plan)",
  "split": "$SPLIT",
  "methods": "$METHODS",
  "threshold_sift": $(threshold_of sift-128-euclidean),
  "threshold_glove": $(threshold_of glove-100-angular),
  "threshold_yfcc": $(threshold_of yfcc-1m),
  "m": $M,
  "ef_construction": $EF_CONSTRUCTION,
  "efs": [$EFS],
  "repeats": $REPEATS,
  "build_cpus": "$BUILD_CPUS",
  "search_cpu": $SEARCH_CPU
}
JSON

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

measure() {  # measure DATASET WORKLOAD OUTFILE [LEVEL]
    local name=$1 w=$2 out=$3 level=${4:-}
    echo "$(date -u +%H:%M:%S) $name $w ${level:-all levels}" >&2
    # shellcheck disable=SC2046  # values_of expands to a flag and its value
    taskset -c "$BUILD_CPUS" "$BENCH" search --data "$DATA/$name" --metric "$(metric_of "$name")" \
        --workload "$w" $(values_of "$w") --k 10 --split "$SPLIT" --calib "$(calib_of "$name")" \
        ${level:+--levels "$level"} --methods "$METHODS" --ef "$EFS" \
        --threshold "$(threshold_of "$name")" --expansion 2 \
        --m "$M" --ef-construction "$EF_CONSTRUCTION" --seed 0 --build-threads 8 \
        --repeats "$REPEATS" --search-cpu "$SEARCH_CPU" --max-pass-seconds 60 --max-queries 1000 >> "$out"
}

for name in sift-128-euclidean glove-100-angular yfcc-1m; do
    [[ " ${DATASETS:-$name} " == *" $name "* ]] || continue
    out="$OUT/$name.jsonl"
    : > "$out"
    for w in $(workloads_of "$name"); do
        [[ " ${WORKLOADS:-$w} " == *" $w "* ]] || continue
        measure "$name" "$w" "$out"
    done
done

# Cells measured under too much outside load are measured once more; the
# protocol uses the second measurement, flagged or not.
if [[ -n "$SAMPLER" ]]; then
    sleep 6
    while read -r name w level; do
        [[ -n "$name" ]] || continue
        mkdir -p "$OUT/remeasure"
        echo "remeasuring $name $w $level (outside load)" >&2
        measure "$name" "$w" "$OUT/remeasure/$name.jsonl" "$level"
    done < <(PYTHONPATH="$REPO/python" python3 -m lodestone.filter_eval flagged "$OUT")
    sleep 6
    touch "$STOP"
    wait "$SAMPLER" || true
    rm -f "$STOP"
fi

python3 - "$OUT/meta.json" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(power)" <<'PY'
import json, sys
path, ended, power = sys.argv[1:]
meta = json.load(open(path))
meta["ended_utc"] = ended
meta["battery_status_at_end"] = power
json.dump(meta, open(path, "w"), indent=2)
open(path, "a").write("\n")
PY
echo "done: $OUT" >&2
