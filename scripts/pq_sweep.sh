#!/usr/bin/env bash
# Runs the PQ comparison fixed in D-067 on an idle laptop.
#
#   scripts/pq_sweep.sh OUT_DIR                      # every dataset
#   DATASETS="sift-128-euclidean" scripts/pq_sweep.sh OUT_DIR
#
# Needs the Python module built (docs/PYTHON.md) and `uv sync --group bench`.
# Graphs and codebooks are built on BUILD_CPUS; every timed search runs on
# SEARCH_CPU alone (lodestone.pq_bench pins itself). As in D-043, a sampler on
# the Windows side logs outside load into OUT_DIR/load.csv; points measured
# under more than the protocol allows are listed by `pq_bench record` and
# measured again into OUT_DIR/remeasure/ by this script.
set -euo pipefail

OUT=${1:?usage: scripts/pq_sweep.sh OUT_DIR}
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATASETS=${DATASETS:-"sift-128-euclidean glove-100-angular arxiv-1m"}
export LODESTONE_BUILD_CPUS=${LODESTONE_BUILD_CPUS:-0,2,4,6,8,10,12,14}  # one logical CPU per physical core
export LODESTONE_SEARCH_CPU=${LODESTONE_SEARCH_CPU:-2}
PY=(uv run --no-sync python -m lodestone.pq_bench)

power() {
    powershell.exe -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' 2>/dev/null | tr -d '\r' || true
}

cat > "$OUT/meta.json" <<JSON
{
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "cpu": "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')",
  "kernel": "$(uname -r)",
  "battery_status_at_start": "$(power)",
  "datasets": "$DATASETS",
  "build_cpus": "$LODESTONE_BUILD_CPUS",
  "search_cpu": $LODESTONE_SEARCH_CPU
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

cd "$REPO"
for name in $DATASETS; do
    echo "$(date -u +%H:%M:%S) $name" >&2
    "${PY[@]}" run "$name" "$OUT"
done

# Re-measure what ran under outside load, once, with its own load log.
sleep 6
touch "$STOP"
[[ -n "$SAMPLER" ]] && { wait "$SAMPLER" || true; }
rm -f "$STOP"
"${PY[@]}" record "$OUT" || true
if compgen -G "$OUT/flagged-*.txt" >/dev/null; then
    mkdir -p "$OUT/remeasure"
    if [[ -n "$SAMPLER" ]]; then
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$REPO/scripts/load_sampler.ps1")" \
            -Out "$(wslpath -w "$OUT/remeasure")\\load.csv" -StopFile "$(wslpath -w "$OUT")\\.stop-load-sampler" &
        SAMPLER=$!
    fi
    for f in "$OUT"/flagged-*.txt; do
        name=$(basename "$f" .txt); name=${name#flagged-}
        "${PY[@]}" run "$name" "$OUT" --only "$f"
        rm -f "$f"
    done
    sleep 6
    touch "$STOP"
    [[ -n "$SAMPLER" ]] && { wait "$SAMPLER" || true; }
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
