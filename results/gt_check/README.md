# Ground truth checked against ANN-benchmarks

Lodestone computes its own exact neighbours for every recall figure (`lodestone_ground_truth`). This directory records the check of those neighbours against the 100 nearest neighbours that ANN-benchmarks ships with each dataset.

## Reproduce

```bash
PYTHONPATH=python uv run python -m lodestone.datasets fetch sift-128-euclidean
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
D=$LODESTONE_DATA/sift-128-euclidean
build/lodestone_ground_truth --base $D/base.fbin --query $D/query.fbin --metric l2 --k 100 \
    --out $D/gt.ibin --distances $D/gt_dist.fbin
PYTHONPATH=python uv run python -m lodestone.gt_check sift-128-euclidean --out results/gt_check/sift-128-euclidean.json
```

GloVe is the same with `glove-100-angular` and `--metric cosine`.

## Result

10,000 queries per set, top 100:

| | SIFT-128 (L2) | GloVe-100 (cosine) |
|---|---:|---:|
| identical lists | 4,401 | 9,948 |
| same neighbours, tied ones in another order | 5,487 | 51 |
| one tied neighbour swapped at rank 100 | 112 | 1 |
| real disagreements | 0 | 0 |

Every list that differs agrees with ANN-benchmarks' rank by rank on distance, recomputed in float64, to within 1e-5 of the 100th distance. Lodestone orders equal distances by id; ANN-benchmarks' order among them is arbitrary.

SIFT has so many ties because its coordinates are whole numbers from 0 to 255. Squared L2 distances are then whole numbers below 2^24, which float32 holds exactly, so equal distances are common and exactly equal.

## Output hashes

SHA-256 of the files written by the commands above (Ryzen 9 8945HS, GCC 15.2 Release, AVX-512 kernels, 16 threads). Every kernel returns the same bits and ties are ordered by id, so these do not depend on the machine's instruction set or the thread count.

| File | SHA-256 |
|---|---|
| `sift-128-euclidean/gt.ibin` | `ff55675142a855420ea2bd08f724e33ac45cd674b79e8240940b2f8af98ecfff` |
| `sift-128-euclidean/gt_dist.fbin` | `51ae8d03d5c40793f2d066b3c7896150ae4526f5558907a1320c5bfecbd052d3` |
| `glove-100-angular/gt.ibin` | `0520a1732e25a1be8afe82ba15cfad44b2f1b2feab2ede6b5fd5b65d72fc9c1d` |
| `glove-100-angular/gt_dist.fbin` | `f865898d1e4f838a91d20cccd756a26d848451559b140bc39b180c33fb627b9b` |

Checked on the same machine: SIFT recomputed with 5 threads, and GloVe with the AVX2 kernels forced (`LODESTONE_ISA=avx2`) and 5 threads, give the same hashes.

With 16 threads the brute-force pass took 208 s for SIFT (1,000,000 × 128) and 188 s for GloVe (1,183,514 × 100); the 5-thread SIFT run took 109 s. These are single runs, not measured with the benchmarking method, and are only a guide to what reproducing this costs. The exact search has not been tuned, and why fewer threads ran faster here has not been looked into.
