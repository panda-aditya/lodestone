#!/usr/bin/env bash
# Runs the collection benchmark fixed in D-075 on an idle laptop.
#
#   BENCH=build/lodestone_bench_service scripts/service_bench.sh OUT_DIR
#
# The collection is kept in WORK (default: a new directory in the home folder,
# removed at the end), which must be on the disk whose fsync is to be measured.
set -euo pipefail

OUT=${1:?usage: scripts/service_bench.sh OUT_DIR}
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
REPO=$(cd "$(dirname "$0")/.." && pwd)
BENCH=${BENCH:?set BENCH to the lodestone_bench_service binary}
COMMIT=${LODESTONE_COMMIT:-$(git -C "$REPO" rev-parse --short HEAD)}
DATASET=${DATASET:-sift-128-euclidean}
RECORDS=${RECORDS:-200000}
REPEATS=${REPEATS:-3}
DATA=${LODESTONE_DATA:-$HOME/lodestone-data}/$DATASET
WORK=$(mktemp -d "${WORK:-$HOME}/lodestone-service.XXXXXX")

STOP="$OUT/.stop-load-sampler"
rm -f "$STOP"
trap 'touch "$STOP"; rm -rf "$WORK"' EXIT
if command -v powershell.exe >/dev/null && command -v wslpath >/dev/null; then
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$REPO/scripts/load_sampler.ps1")" \
        -Out "$(wslpath -w "$OUT")\\load.csv" -StopFile "$(wslpath -w "$OUT")\\.stop-load-sampler" &
    SAMPLER=$!
else
    echo "warning: not on WSL; outside load is not sampled" >&2
    SAMPLER=""
fi
sleep 5

for ((i = 1; i <= REPEATS; ++i)); do
    start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    "$BENCH" --base "$DATA/base.fbin" --queries "$DATA/query.fbin" --dir "$WORK/$i" --records "$RECORDS" \
        > "$WORK/result.json"
    python3 - "$WORK/result.json" "$OUT/repeat-$i.json" "$i" "$DATASET" "$COMMIT" "$start" \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" <<'PY'
import json, sys
src, dst, repeat, dataset, commit, start, end = sys.argv[1:]
run = {"repeat": int(repeat), "dataset": dataset, "binary_commit": commit, "utc_start": start, "utc_end": end,
       "result": json.load(open(src))}
json.dump(run, open(dst, "w"), indent=2)
open(dst, "a").write("\n")
PY
    rm -rf "${WORK:?}/$i"
    echo "repeat $i done" >&2
done
sleep 6
touch "$STOP"
[[ -n "$SAMPLER" ]] && { wait "$SAMPLER" || true; }
rm -f "$STOP"
echo "done: $OUT" >&2
