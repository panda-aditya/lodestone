# Collections: what durability, writing and restarting cost

The benchmark fixed in D-075 ([`docs/DECISIONS.md`](../../docs/DECISIONS.md)), run on 2026-12-22 with the program at commit `9ce60fe`. It has no pass bar: whether a collection is correct is decided by the tests ([`docs/SERVICE.md`](../../docs/SERVICE.md) section 6), and this measures what it costs.

**Set-up.** The first 200,000 SIFT vectors (128 dimensions, L2), M 16, efConstruction 200, seed 0, capacity 250,000. Searches use the first 1,000 test queries at k = 10 and ef 100. The writer and the searching thread are each pinned to one core. Every figure is the median of three repeats; `n` is the number of timed operations in one repeat.

## Writing and restarting

| Step | Result |
|---|---:|
| Load 200,000 records, 1,000 per change, each change forced to disk | 43.0 s (4,650 records/s) |
| Open from the log alone, replaying every change | 42.0 s |
| Write a snapshot | 0.59 s |
| Open from the snapshot | 0.38 s |
| Log / snapshot size | 106.6 MB / 134.3 MB |

Both ways of opening gave the state hash of the collection that was closed. Replaying the log takes as long as loading did, because it builds the graph again; a snapshot avoids that.

## One record per change

| Replace one record | p50 | p99 | Largest | n |
|---|---:|---:|---:|---:|
| Log forced to disk before the change is acknowledged (the default) | 1.91 ms | 2.83 ms | 8.25 ms | 2,000 |
| Log written but not forced | 0.31 ms | 0.59 ms | 2.04 ms | 2,000 |

Forcing the log to disk is about five sixths of the cost of a single write. Changes that carry many records share it.

## Searching while every record is replaced

The writer removes the 1,000 oldest records and inserts 1,000 new ones, 200 times, without pausing. Its log is not forced to disk in this step, so that it keeps the writer as busy as possible.

| Search latency on one core | p50 | p99 | Largest | n |
|---|---:|---:|---:|---:|
| Nobody writing | 141 µs | 221 µs | 1.07 ms | 5,000 |
| Beside the writer | 160 µs | 279 µs | 4.53 ms | 876,000 |

| Writer | p50 | p99 | Largest |
|---|---:|---:|---:|
| Remove 1,000 records | 0.10 ms | 10.7 s | 11.1 s |
| Insert 1,000 records | 297 ms | 359 ms | 361 ms |

- **Searches are slowed, not blocked.** The median search takes 13% longer beside the writer and the 99th percentile 26% longer.
- **Compaction stalls the writer.** A removal that leaves more than 10% of the graph hidden runs a compaction before it returns, and that took about 10 s. Eight of them account for 83 of the 143 s the replacement took. (`compactions` in the raw files says 9: it counts one run before this step.) Searches carry on during a compaction; other writes wait.

## Recall

| recall@10 at ef 100 | |
|---|---:|
| Before | 0.9908 |
| After every record was replaced | 0.9880 |
| A new collection holding the same records | 0.9901 |

Replacing everything once cost 0.0021 of recall against building afresh.

## Measurement notes

- Outside load averaged 0.12 logical CPUs, and none of 180 samples was above 1.0 (D-043).
- The three repeats agree within 11% on every figure in the tables except the largest latencies. The largest unforced write ranged from 0.70 to 6.24 ms and the largest search with nobody writing from 0.71 to 3.22 ms.
- The disk is WSL2's virtual disk on the laptop's SSD. What a forced write costs, and what it survives, depends on that layer and on the drive.

## Reproduce

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLODESTONE_BUILD_SERVICE_BENCH=ON
cmake --build build
BENCH=build/lodestone_bench_service scripts/service_bench.sh results/service/run1   # about 15 minutes
PYTHONPATH=python python -m lodestone.service_bench record results/service/run1
PYTHONPATH=python python -m lodestone.service_bench report results/service/run1
```

The three repeats are in [`registry/trials.jsonl`](../../registry/trials.jsonl) under the study `service`.
