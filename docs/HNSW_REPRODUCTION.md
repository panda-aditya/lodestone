# HNSW reproduction protocol

This fixes, before any measurement, how Lodestone's HNSW is compared with hnswlib and what counts as reproducing it (D-012, D-041). Results go in [`results/hnsw_repro/`](../results/hnsw_repro/). The method of measurement is [`BENCHMARKING.md`](BENCHMARKING.md).

## Claim under test

At equal recall@10, single-threaded search, with the same M and efConstruction, Lodestone's queries per second are at least 80% of hnswlib's (D-012). Lodestone is not claimed to be faster.

## Fixed in advance

| | |
|---|---|
| Datasets | SIFT-128 (1,000,000 × 128, L2) and GloVe-100 (1,183,514 × 100, cosine), 10,000 queries each, as pinned in `datasets/manifest.json` |
| Ground truth | Lodestone's exact search (`results/gt_check/`) |
| Libraries | Lodestone at the commit under test; hnswlib v0.8.0, built as in D-040 |
| Build | M ∈ {8, 16, 32, 48}; efConstruction 200; seed 0; 8 build threads pinned one per physical core (`taskset -c 0,2,4,6,8,10,12,14`); one build per library and setting |
| Search | k = 10; ef ∈ {10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024}; one thread pinned to logical CPU 2; one warm-up pass over all queries, then 5 timed passes; the median is used and min and max are reported |
| Recall | D-035: a returned id counts if its distance is at most the 10th exact distance |
| Order | For each dataset and M, Lodestone then hnswlib, back to back in one session |
| Machine | Ryzen 9 8945HS, Ubuntu on WSL2, GCC 15.2 Release, on AC power; power source and plan recorded |

The command is `scripts/hnsw_repro.sh results/hnsw_repro/runN`. Every point it produces is recorded in `registry/trials.jsonl` (`python -m lodestone.hnsw_repro record results/hnsw_repro/runN`) before the comparison is computed from it.

## Comparison

For each dataset and M:

1. Each library's points (one per ef) are reduced to their Pareto front: points where no other point of the same library has both higher recall and higher QPS.
2. Along each front, log QPS is interpolated linearly in recall between neighbouring points. No extrapolation is done beyond a front's highest or lowest recall.
3. The ratio QPS(Lodestone) / QPS(hnswlib) is evaluated at recall 0.80, 0.81, …, 0.99, at every level both fronts reach.

**Verdict.** Reproduced if the ratio is at least 0.80 at every evaluated level, for every dataset and every M. Otherwise the verdict is "not reproduced", reported with the smallest ratio and where it occurs. The smallest, median and largest ratio for each setting are reported whether the verdict passes or fails. A setting where the fronts share no recall level in [0.80, 0.99] is listed as not comparable, not dropped.

Build time and index size are reported for both libraries but are not part of the verdict.

## Known limits of this comparison

- The 8-thread builds of both libraries insert in a different order each run, so their graphs, and the curves, vary a little between runs. One build per setting is measured; that variation is not estimated here.
- One machine, one compiler, one OS. WSL2 runs under a hypervisor, and its scheduler and Windows' are both involved.
- hnswlib is compiled for this CPU (`-march=native`) and Lodestone chooses its kernels at run time (AVX-512 here). Lodestone's non-kernel code is compiled for generic x86-64.

## Before this protocol

A smoke run on the first 100,000 SIFT vectors and 1,000 queries (M 16, efConstruction 100, ef 10, 40 and 160, 3 repeats) checked that the harness works for both libraries. It is recorded in the registry as `hnsw-smoke` and is not part of any result.

## Runs

| Run | Commit | Registry study | Why |
|---|---|---|---|
| 1 | `7c114e6` | `hnsw-repro` | The protocol as fixed above. |
| 2 | the fix below | `hnsw-repro-run2` | Run 1's data showed a bug in Lodestone's parallel build. |

**Why there is a second run.** In run 1, Lodestone's recall on SIFT levelled off below hnswlib's at the top of the range. At M 32, ef 768 and 1024, Lodestone reached 0.9995 and hnswlib 1.0000, and more ef didn't help. That pointed at the graph rather than the search. The cause was a lost update in the parallel build:

1. A thread searching from the level above could reach a node whose insert was still running.
2. It linked to that node and added the node's link back to it.
3. The node's own insert then wrote its link list over that link.

ThreadSanitizer can't see this, because every access was under a lock. hnswlib avoids it by holding a node's lock for its whole insert. Lodestone now merges such links into the node's list instead, so it never holds two node locks at once. A test that fails on the old code within a few seeds now guards it. The single-threaded build never took that path, so its pinned hash is unchanged.

**How the two runs are used.** Run 2 repeats the protocol exactly, on the fixed commit, and is recorded as its own study. Both runs and both verdicts are reported. The README's figures come from run 2, because that is the code in the repository. Run 1 isn't dropped or replaced. Nothing else changes between the runs, and no part of the protocol was adjusted after seeing run 1's results.

**Disturbed timings in run 1.** Some of run 1's hnswlib points on SIFT were slowed by something outside the benchmark:

- At M 32, ef 64 ran at 2,262 QPS, below ef 128's 2,350, with its timed passes spread from 1,782 to 2,576.
- At M 48, ef 384 to 1,024 ran at about half of Lodestone's QPS, against near parity everywhere else on that curve.

The protocol keeps one measurement per setting, so these points stand in run 1's verdict. In particular, they raise its SIFT M 32 and M 48 ratios. Run 2 is a second sample of the same points.

## What happened to run 2, and the amendment before run 3 (D-043)

**Run 2 is incomplete and its GloVe half was disturbed.**

- **SIFT (all four M) and GloVe M 8 and 16** were measured at `7bd408c` on 2026-12-15 from 13:12 UTC. They are recorded as `hnsw-repro-run2`, 168 points.
- **GloVe M 32** ran into another CPU-heavy job that started on the laptop at 15:59 UTC and kept about 8 cores busy. hnswlib's build took 395 s against Lodestone's 226 s for the same setting, and at ef 768 hnswlib ran at 114 QPS against 385 in run 1. Its points are set aside in `run2/disturbed/` and recorded as `hnsw-repro-run2-disturbed`, 27 points.
- **GloVe M 48** wasn't measured: the sweep was stopped once the cause was found.

The points measured before that job started were not clean either:

- On GloVe M 8 and 16, both libraries ran 15–30% slower than in run 1, unevenly. One Lodestone pass at ef 128 ran at 1,300 QPS, another at 2,237. Recall matches run 1 to within 0.001, so the graphs are equivalent and the speed difference isn't real.
- On SIFT both libraries ran about 8% slower than in run 1 (median over points).

Taken over its finished settings, run 2's comparison gives a smallest ratio of 0.627 on GloVe M 16, where run 1 measured about 1.00 for the same code path. Read with the above, that says the machine slowed down while one library was being timed, not that either library changed speed.

**What this shows about the method.** On a laptop that is also in daily use, the machine's speed drifts by 10–30% over minutes. Timing Lodestone and hnswlib one after the other, each for 10–20 minutes, lets that drift fall on one library and not the other. Runs 1 and 2 both show it, in different places.

**The amendment.** Fixed before run 3, and applied to the whole grid. Everything else in the protocol above is unchanged: datasets, grid, pinning, repeats, the comparison and the 0.80 verdict.

1. **Interleaved timing.** For each dataset and M, one process builds both indexes, Lodestone first, and then times them together. For each ef it runs a warm-up pass of each, then the five timed passes of each, alternating: Lodestone then hnswlib, hnswlib then Lodestone, and so on (`lodestone_bench_hnsw --lib both`). A change in the machine's speed then falls on both libraries almost equally, and the ratio, which is what the verdict uses, keeps its meaning.
2. **Outside load is measured.** `scripts/load_sampler.ps1` runs on the Windows side for the whole sweep. Every 5 s it logs the CPU time used by all Windows processes except the WSL2 VM, which an unelevated process can't see, in logical CPUs. Each search block carries its UTC start and end time, so each setting's search can be matched to the load during it.
3. **One remeasurement.** A setting whose search ran under a mean outside load above 1.0 logical CPU is measured once more, both libraries together, after the rest of the grid. The remeasurement replaces the first measurement in the comparison, and both are recorded (`STUDY` and `STUDY-remeasure`). If the remeasurement is above the limit too, it is used anyway and listed as still flagged next to the verdict.

**Which run is the result.** Run 3 runs the amended protocol on the code as committed for it, and its verdict is the one the README reports. This replaces the earlier plan to use run 2. Runs 1 and 2 stay in `results/hnsw_repro/` and in the registry with their own verdicts and notes.

| Run | Commit | Registry study | State |
|---|---|---|---|
| 1 | `7c114e6` | `hnsw-repro` | Complete; verdict reproduced; some hnswlib points disturbed |
| 2 | `7bd408c` | `hnsw-repro-run2`, `hnsw-repro-run2-disturbed` | Incomplete; GloVe disturbed; no verdict |
| 3 | `1a7f101` | `hnsw-repro-run3`, `hnsw-repro-run3-remeasure` | Complete; verdict reproduced (smallest ratio 0.977); SIFT M 32 remeasured for outside load |

