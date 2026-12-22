#!/usr/bin/env bash
# Runs a filtered-search sweep fixed in docs/FILTERED_SEARCH.md, section 5.
#
#   SPLIT=calib METHODS=exact,traverse2 scripts/filter_sweep.sh OUT_DIR
#   SPLIT=test STOP_RECALL=0.99 METHODS=planner,hnswlib \
#       AB_METHODS=exact,traverse1,traverse2,postfilter,acorn-gamma,acorn-1 AB_LEVELS=0.1,0.01,0.001 \
#       THRESHOLD_SIFT=... THRESHOLD_GLOVE=... THRESHOLD_YFCC=... scripts/filter_sweep.sh OUT_DIR
#
# Planner v2 (D-053 to D-055):
#   SPLIT=calib STOP_RECALL=0.99 METHODS=exact,probe,traverse2,navigate PER_QUERY=1 \
#       MAX_QUERIES=500 REPEATS=3 MAX_PASS_SECONDS=15 scripts/filter_sweep.sh OUT_DIR
#   SPLIT=test SAMPLE_SKIP=1000 STOP_RECALL=0.99 METHODS=planner,hnswlib \
#       THRESHOLD_SIFT=... PROBE_LIMIT_SIFT=... NAVIGATE_RATE_SIFT=... (and GLOVE, YFCC) \
#       scripts/filter_sweep.sh OUT_DIR
# PER_QUERY=1 also writes OUT_DIR/perquery/DATASET.jsonl.gz, the per-query
# lines the calibration replay reads.
#
# D-052: on SIFT and GloVe, METHODS run at every level and AB_METHODS only at
# AB_LEVELS; on YFCC every method runs at every level.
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
# and with ONE_AT_A_TIME=1 so does LEVELS="0.02 0.001".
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
REPEATS=${REPEATS:-5}
MAX_QUERIES=${MAX_QUERIES:-1000}       # D-048
MAX_PASS_SECONDS=${MAX_PASS_SECONDS:-60}
SAMPLE_SKIP=${SAMPLE_SKIP:-0}         # D-053: 1000 for the second test sample
PER_QUERY=${PER_QUERY:-0}             # D-055: 1 for the replay's calibration run
STOP_RECALL=${STOP_RECALL:-0}   # D-052: 0.99 on the test split, 0 (off) for calibration
ONE_AT_A_TIME=${ONE_AT_A_TIME:-0}     # D-078: 1 keeps one index in memory, for sets of several GB
CAP=()
SETTLE_SECONDS=0
if [[ "$ONE_AT_A_TIME" == 1 ]]; then
    SETTLE_SECONDS=6   # above the sampler's 5 s
    # Without a cap the file cache grows until Windows pages WSL2's memory out.
    MEMORY_MAX=${MEMORY_MAX:-5G}
    CAP=(systemd-run --user --scope --quiet -p "MemoryMax=$MEMORY_MAX" -p MemorySwapMax=0)
fi
AB_METHODS=${AB_METHODS:-}      # D-052: methods measured only at AB_LEVELS on SIFT and GloVe
AB_LEVELS=${AB_LEVELS:-}
all_methods() { echo "$METHODS${AB_METHODS:+,$AB_METHODS}"; }
# Whether LEVEL is one of AB_LEVELS, compared as numbers.
in_ab_levels() { [[ -n "$AB_LEVELS" ]] && awk -v l="$1" -v s="$AB_LEVELS" 'BEGIN { n = split(s, a, ","); for (i = 1; i <= n; i++) if (a[i] + 0 == l + 0) exit 0; exit 1 }'; }
SYNTHETIC="label-rand label-pos label-neg range-rand range-pos range-neg mixed"

power() {
    powershell.exe -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' 2>/dev/null | tr -d '\r' || true
}
plan() {
    powercfg.exe /getactivescheme 2>/dev/null | tr -d '\r' | sed -n 's/.*(\(.*\)).*/\1/p' || true
}
metric_of() { case "$1" in sift-128-euclidean | yfcc-1m) echo l2 ;; glove-100-angular | arxiv-1m) echo cosine ;; esac; }
# Section 5.4: the first 1,000 queries calibrate on SIFT and GloVe, 5,000 on YFCC.
calib_of() { case "$1" in yfcc-1m | arxiv-1m) echo 5000 ;; *) echo 1000 ;; esac; }
workloads_of() { case "$1" in yfcc-1m) echo tags ;; arxiv-1m) echo "cat-own cat-rand date-rand date-own" ;; *) echo "$SYNTHETIC" ;; esac; }
threshold_of() {
    case "$1" in
        sift-128-euclidean) echo "${THRESHOLD_SIFT:-0}" ;;
        glove-100-angular) echo "${THRESHOLD_GLOVE:-0}" ;;
        yfcc-1m) echo "${THRESHOLD_YFCC:-0}" ;;
        arxiv-1m) echo "${THRESHOLD_ARXIV:-0}" ;;
    esac
}
# Planner v2's K and tau (D-054); the defaults leave the probe off.
probe_limit_of() {
    case "$1" in
        sift-128-euclidean) echo "${PROBE_LIMIT_SIFT:-0}" ;;
        glove-100-angular) echo "${PROBE_LIMIT_GLOVE:-0}" ;;
        yfcc-1m) echo "${PROBE_LIMIT_YFCC:-0}" ;;
        arxiv-1m) echo "${PROBE_LIMIT_ARXIV:-0}" ;;
    esac
}
navigate_rate_of() {
    case "$1" in
        sift-128-euclidean) echo "${NAVIGATE_RATE_SIFT:-2}" ;;
        glove-100-angular) echo "${NAVIGATE_RATE_GLOVE:-2}" ;;
        yfcc-1m) echo "${NAVIGATE_RATE_YFCC:-2}" ;;
        arxiv-1m) echo "${NAVIGATE_RATE_ARXIV:-2}" ;;
    esac
}
values_of() {
    case "$1" in
        range-rand | mixed) echo "--values values-rand" ;;
        range-pos | range-neg) echo "--values values-proj" ;;
        date-rand | date-own) echo "--values values-date" ;;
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
  "ablation_methods": "$AB_METHODS",
  "ablation_levels": "$AB_LEVELS",
  "threshold_sift": $(threshold_of sift-128-euclidean),
  "threshold_glove": $(threshold_of glove-100-angular),
  "threshold_yfcc": $(threshold_of yfcc-1m),
  "threshold_arxiv": $(threshold_of arxiv-1m),
  "probe_limit_sift": $(probe_limit_of sift-128-euclidean),
  "probe_limit_glove": $(probe_limit_of glove-100-angular),
  "probe_limit_yfcc": $(probe_limit_of yfcc-1m),
  "probe_limit_arxiv": $(probe_limit_of arxiv-1m),
  "navigate_rate_sift": $(navigate_rate_of sift-128-euclidean),
  "navigate_rate_glove": $(navigate_rate_of glove-100-angular),
  "navigate_rate_yfcc": $(navigate_rate_of yfcc-1m),
  "navigate_rate_arxiv": $(navigate_rate_of arxiv-1m),
  "max_queries": $MAX_QUERIES,
  "max_pass_seconds": $MAX_PASS_SECONDS,
  "one_at_a_time": $ONE_AT_A_TIME,
  "memory_max": "${MEMORY_MAX:-}",
  "sample_skip": $SAMPLE_SKIP,
  "per_query": $PER_QUERY,
  "m": $M,
  "ef_construction": $EF_CONSTRUCTION,
  "efs": [$EFS],
  "repeats": $REPEATS,
  "stop_recall": $STOP_RECALL,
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

measure() {  # measure DATASET WORKLOAD OUTFILE METHODS [LEVELS]
    local name=$1 w=$2 out=$3 methods=$4 level=${5:-}
    local pq=()
    if [[ "$PER_QUERY" == 1 ]]; then
        mkdir -p "$(dirname "$out")/perquery"
        pq=(--per-query "$(dirname "$out")/perquery/$name.jsonl")
    fi
    echo "$(date -u +%H:%M:%S) $name $w $methods ${level:-all levels}" >&2
    # shellcheck disable=SC2046  # values_of expands to a flag and its value
    ${CAP[@]+"${CAP[@]}"} taskset -c "$BUILD_CPUS" "$BENCH" search --data "$DATA/$name" --metric "$(metric_of "$name")" \
        --workload "$w" $(values_of "$w") --k 10 --split "$SPLIT" --calib "$(calib_of "$name")" \
        ${level:+--levels "$level"} --methods "$methods" --ef "$EFS" \
        --threshold "$(threshold_of "$name")" --probe-limit "$(probe_limit_of "$name")" \
        --navigate-rate "$(navigate_rate_of "$name")" --expansion 2 \
        --m "$M" --ef-construction "$EF_CONSTRUCTION" --seed 0 --build-threads 8 \
        --repeats "$REPEATS" --search-cpu "$SEARCH_CPU" --max-pass-seconds "$MAX_PASS_SECONDS" \
        --settle-seconds "$SETTLE_SECONDS" --max-queries "$MAX_QUERIES" --sample-skip "$SAMPLE_SKIP" --stop-recall "$STOP_RECALL" "${pq[@]}" >> "$out"
}

# With ONE_AT_A_TIME=1 (D-078), each level is measured by one process per method, in
# turn and in alternating order, so that only one index is ever in memory.
swap=0
measure_level() {  # measure_level DATASET WORKLOAD OUTFILE METHODS LEVEL
    if [[ "$ONE_AT_A_TIME" != 1 ]]; then
        measure "$@"
        return
    fi
    local list=(${4//,/ }) i
    for ((i = 0; i < ${#list[@]}; ++i)); do
        measure "$1" "$2" "$3" "${list[$((swap ? ${#list[@]} - 1 - i : i))]}" "$5"
        sleep "$SETTLE_SECONDS"
    done
    swap=$((1 - swap))
}
levels_of() {  # the levels of a workload, largest first
    python3 -c 'import json, sys; print(*sorted({json.loads(l)["level"] for l in open(sys.argv[1])}, reverse=True))' \
        "$DATA/$1/filters/$2.jsonl"
}

# arXiv (D-071) runs only when DATASETS names it; the earlier sweeps did not have it.
for name in sift-128-euclidean glove-100-angular yfcc-1m arxiv-1m; do
    [[ " ${DATASETS:-sift-128-euclidean glove-100-angular yfcc-1m} " == *" $name "* ]] || continue
    out="$OUT/$name.jsonl"
    : > "$out"
    rm -f "$OUT/perquery/$name.jsonl"
    for w in $(workloads_of "$name"); do
        [[ " ${WORKLOADS:-$w} " == *" $w "* ]] || continue
        if [[ "$ONE_AT_A_TIME" == 1 ]]; then
            for level in ${LEVELS:-$(levels_of "$name" "$w")}; do
                measure_level "$name" "$w" "$out" "$METHODS" "$level"
            done
        elif [[ "$name" == yfcc-1m || -z "$AB_METHODS" ]]; then
            measure "$name" "$w" "$out" "$(all_methods)"
        else
            measure "$name" "$w" "$out" "$METHODS"
            measure "$name" "$w" "$out" "$AB_METHODS" "$AB_LEVELS"
        fi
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
        methods=$METHODS
        if [[ -n "$AB_METHODS" ]] && { [[ "$name" == yfcc-1m ]] || in_ab_levels "$level"; }; then
            methods=$(all_methods)
        fi
        measure_level "$name" "$w" "$OUT/remeasure/$name.jsonl" "$methods" "$level"
    done < <(PYTHONPATH="$REPO/python" python3 -m lodestone.filter_eval flagged "$OUT")
    sleep 6
    touch "$STOP"
    wait "$SAMPLER" || true
    rm -f "$STOP"
fi

# The per-query lines are large; they are kept compressed (-n: no name or time
# in the header, so the same lines give the same bytes).
for f in "$OUT"/perquery/*.jsonl "$OUT"/remeasure/perquery/*.jsonl; do
    [[ -f "$f" ]] && gzip -9 -n -f "$f"
done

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
