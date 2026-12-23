# HNSW reproduction against hnswlib

Lodestone's HNSW against hnswlib v0.8.0: QPS at equal recall@10, with single-threaded search and the same M and efConstruction. The protocol, fixed before any measurement, is [`docs/HNSW_REPRODUCTION.md`](../../docs/HNSW_REPRODUCTION.md) (D-041). It was amended before run 3 (D-043). Every point here is in [`registry/trials.jsonl`](../../registry/trials.jsonl).

**Ratio** below means Lodestone's QPS divided by hnswlib's at the same recall@10. It is read off each library's Pareto front at recall 0.80, 0.81, …, 0.99, wherever both fronts reach. The verdict needs every ratio at or above 0.80, for every dataset and M. L is Lodestone and h is hnswlib.

## State

| Run | Commit | What it measured | Verdict |
|---|---|---|---|
| 1 | `7c114e6` | The full grid, each library timed on its own, one after the other | reproduced, with disturbed hnswlib points (below) |
| 2 | `7bd408c`, with the parallel-build fix | SIFT and GloVe M 8 and 16; GloVe disturbed, then stopped | None; incomplete |
| 3 | `1a7f101`, the amended protocol | The full grid, both libraries interleaved, outside load logged | **reproduced** |

Run 3's verdict is the one the README reports.

## Run 3

SIFT-128 (1M × 128, L2) and GloVe-100 (1.18M × 100, cosine), 10,000 queries each, efConstruction 200, 8 build threads. Both libraries ran in one process for each setting, with their timed passes interleaved (D-043). Measured on 2026-12-16 between 07:10 and 14:53 UTC, on AC power, with the Ultimate Performance power plan. Raw lines, the load log and session times are in [`run3/`](run3/); the comparison is in [`run3/summary.json`](run3/summary.json).

**Verdict: reproduced.** The smallest ratio anywhere on the grid is 0.977, on SIFT M 48 at recall 0.97. The bar is 0.80. Lodestone's median ratio is above 1.0 at every setting, so at equal recall the two libraries run at about the same speed.

| Dataset | M | Ratio min (at recall) | Median | Max | Levels | Build s (L / h) | Index MiB (L / h) | Outside load, CPUs |
|---|---:|---|---:|---:|---:|---|---|---|
| glove-100-angular | 8 | 1.000 (0.87) | 1.014 | 1.029 | 9 | 75 / 85 | 535 / 543 | 0.51 |
| glove-100-angular | 16 | 0.994 (0.93) | 1.021 | 1.093 | 16 | 146 / 186 | 607 / 615 | 0.33 |
| glove-100-angular | 32 | 0.993 (0.97) | 1.024 | 1.076 | 19 | 205 / 243 | 751 / 759 | 0.16 |
| glove-100-angular | 48 | 1.071 (0.99) | 1.091 | 1.157 | 20 | 248 / 310 | 895 / 903 | 0.13 |
| sift-128-euclidean | 8 | 0.990 (0.97) | 1.053 | 1.068 | 20 | 61 / 78 | 559 / 566 | 0.26 |
| sift-128-euclidean | 16 | 1.035 (0.99) | 1.070 | 1.103 | 20 | 113 / 124 | 619 / 626 | 0.18 |
| sift-128-euclidean | 32 | 1.017 (0.99) | 1.065 | 1.081 | 20 | 121 / 154 | 741 / 748 | 0.15 (remeasured) |
| sift-128-euclidean | 48 | 0.977 (0.97) | 1.049 | 1.123 | 20 | 133 / 163 | 863 / 870 | 0.54 |

- **Outside load** is the mean number of logical CPUs used by other Windows processes during the setting's searches. Over the whole run the median 5-second sample was 0.21, and 11% of samples were above 1.0.
- **SIFT M 32** averaged more than 1.0 during its first measurement, so it was measured again, as D-043 requires. The table uses the second measurement. No setting is above the limit in the measurement used.
- **GloVe M 8:** both libraries top out near recall 0.888 at ef 1024, so only 9 levels are compared, as in run 1.
- **Build times** come from 8-thread builds. The order in which those threads insert varies from run to run, so builds are compared here but not hash-pinned (D-015).

## Run 1

SIFT-128 (1M × 128, L2) and GloVe-100 (1.18M × 100, cosine), 10,000 queries each, efConstruction 200, 8 build threads. Run on 2026-12-15 from 09:35 to 12:56 UTC, on AC power, with the Ultimate Performance power plan. Raw lines are in [`run1/`](run1/) and the comparison in [`run1/summary.json`](run1/summary.json).

| Dataset | M | Ratio min (at recall) | Median | Max | Levels | Build s (L / h) | Index MiB (L / h) |
|---|---:|---|---:|---:|---:|---|---|
| glove-100-angular | 8 | 0.953 (0.83) | 0.959 | 0.968 | 9 | 134 / 81 | 535 / 543 |
| glove-100-angular | 16 | 0.997 (0.95) | 1.002 | 1.016 | 16 | 136 / 150 | 607 / 615 |
| glove-100-angular | 32 | 0.903 (0.80) | 1.015 | 1.151 | 19 | 290 / 330 | 751 / 759 |
| glove-100-angular | 48 | 1.035 (0.98) | 1.127 | 1.233 | 20 | 394 / 410 | 895 / 903 |
| sift-128-euclidean | 8 | 0.947 (0.99) | 1.016 | 1.243 | 20 | 61 / 73 | 559 / 566 |
| sift-128-euclidean | 16 | 0.974 (0.99) | 1.063 | 1.099 | 20 | 97 / 124 | 619 / 626 |
| sift-128-euclidean | 32 | 1.129 (0.97) | 1.207 | 1.358 | 20 | 138 / 157 | 741 / 748 |
| sift-128-euclidean | 48 | 1.098 (0.99) | 1.146 | 1.222 | 20 | 143 / 168 | 863 / 870 |

On GloVe M 8, both libraries top out near recall 0.888 at ef 1024, so only 9 levels are compared.

**Read with care:**

- **Disturbed points.** Some hnswlib points were slowed by something outside the benchmark:
  - SIFT M 32: ef 64 ran slower than ef 128, with passes from 1,782 to 2,576 QPS.
  - SIFT M 48: from ef 384 up, hnswlib ran at about half of Lodestone's QPS, against near parity on the rest of that curve.

  These points raise the SIFT M 32 and M 48 ratios.
- **A bug in this build.** Lodestone at this commit had a bug in its parallel build that capped its SIFT recall: 0.9995 against hnswlib's 1.0000 at M 32, ef 1024. It is fixed in `7bd408c` (D-042). The single-threaded, hash-pinned build was never affected.

## Run 2

The same protocol, rerun on the fixed commit. With the fix, Lodestone's recall matches hnswlib's along every SIFT curve, for example 0.99992 against 0.99997 at M 16, ef 1024. Its points are recorded, but run 2 gives no verdict:

- GloVe M 32 ran into another job using about 8 cores. Those points are in [`run2/disturbed/`](run2/disturbed/).
- GloVe M 48 wasn't measured.
- On GloVe M 8 and 16 both libraries ran 15–30% slower than in run 1, unevenly, at the same recall.

Over the settings it finished, run 2 gives:

| Dataset | M | Ratio min (at recall) | Median | Max | Levels | Build s (L / h) | Index MiB (L / h) |
|---|---:|---|---:|---:|---:|---|---|
| glove-100-angular | 8 | 0.830 (0.88) | 1.048 | 1.111 | 9 | 97 / 129 | 535 / 543 |
| glove-100-angular | 16 | 0.627 (0.83) | 0.751 | 0.892 | 16 | 164 / 197 | 607 / 615 |
| sift-128-euclidean | 8 | 0.941 (0.96) | 1.024 | 1.046 | 20 | 93 / 96 | 559 / 566 |
| sift-128-euclidean | 16 | 1.035 (0.99) | 1.078 | 1.103 | 20 | 149 / 159 | 619 / 626 |
| sift-128-euclidean | 32 | 0.956 (0.86) | 1.030 | 1.071 | 20 | 194 / 227 | 741 / 748 |
| sift-128-euclidean | 48 | 0.944 (0.97) | 1.037 | 1.080 | 20 | 231 / 235 | 863 / 870 |

The GloVe M 16 row's smallest ratio, 0.627, is the drift described above, not a change in either library; the protocol document gives the detail. That drift is why the protocol now interleaves the two libraries (D-043).

## Reproduce

```bash
cmake -S . -B ~/lodestone-build/bench -G Ninja -DCMAKE_BUILD_TYPE=Release -DLODESTONE_BUILD_BENCH=ON -DLODESTONE_BUILD_TESTS=OFF
cmake --build ~/lodestone-build/bench
scripts/hnsw_repro.sh results/hnsw_repro/run3
PYTHONPATH=python python -m lodestone.hnsw_repro record results/hnsw_repro/run3 --study hnsw-repro-run3
PYTHONPATH=python python -m lodestone.hnsw_repro report results/hnsw_repro/run3 --study hnsw-repro-run3 --out results/hnsw_repro/run3/summary.json
```

The sweep needs the datasets and their ground truth from Phase 1 under `$LODESTONE_DATA`, as described in the README. It needs WSL2 for the Windows-side load sampler.
