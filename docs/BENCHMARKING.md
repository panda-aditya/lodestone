# Benchmarking method

Every number Lodestone publishes is produced the way this page describes, from a committed command, and recorded in the trial registry before it is used (D-027). A result that was produced any other way is not published.

## Machine

Headline numbers come from one laptop, under Ubuntu in WSL2 with GCC (D-010):

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS (Zen 4), 8 cores, 16 threads, AVX-512 |
| RAM | 15.2 GB; WSL2 limited to 12 GB (`%UserProfile%\.wslconfig`, D-030) |
| OS | Windows 11, Ubuntu under WSL2 (kernel 6.18) |
| Compiler | GCC 15.2, CMake `Release` (`-O3 -DNDEBUG`) |

Every result file records, alongside the numbers: the CPU model, the kernel, the compiler and build type from `lodestone::build_info()`, the distance kernels in use (`scalar`, `avx2` or `avx512`), the thread count and core pinning, the commit, and whether the laptop was on AC power. Results from different machines, compilers or power states are never mixed in one table or curve.

No `-march=native`: the distance kernels pick AVX2 or AVX-512 at run time (`include/lodestone/distance.hpp`), so one binary runs on every machine and gives identical distances on each.

## Procedure

1. **AC power, nothing else running.** Browsers, IDE indexers and other heavy processes closed. The power source and the Windows power plan are written into the result.
2. **Pinning.** A single-threaded run is pinned to one logical core with `taskset -c 2` (core 0 takes most interrupts). A multithreaded run is pinned to one logical core per physical core (`taskset -c 0,2,4,...`), so two of its threads never share a core's execution units through SMT. The pinning is recorded.
3. **Data in memory first.** Base vectors, queries and the index are loaded, and the index built, before timing starts. Files live on WSL2's own file system (D-034), never on a Windows drive.
4. **Warm-up.** One full pass over the queries is run and discarded.
5. **Repeats.** The timed pass is then run 5 times. The median is reported, with the minimum and maximum beside it so the spread is visible.
6. **What is timed.** Search only, per query, single-threaded unless stated: queries per second is the number of queries divided by the wall time of the pass (`std::chrono::steady_clock`). Index build time is reported separately.
7. **Comparisons are interleaved.** When two implementations are compared, both are built in one process and their timed passes alternate (A B, B A, A B, …), so drift in the machine's speed falls on both alike (D-043). Timing one for 10–20 minutes and then the other let that drift pick a winner, by 10–30% here.
8. **Outside load is logged.** `scripts/load_sampler.ps1` records the CPU used by Windows processes other than the WSL2 VM every 5 s during a sweep, and each search block carries its UTC start and end. A setting run under more outside load than its protocol allows is measured once more, and the load is reported with the result.
9. **Paging is logged.** Windows can move WSL2's memory to its compressed store or page file without WSL2 showing it, and a search then runs 100 times slower at no CPU load. The sampler also logs the pages a second that Windows reads back, and the arXiv filter sweep measures again any setting where the mean is above 2,000 (D-078). Sets too large to hold two indexes are measured with one index in memory at a time, alternating between the libraries at every level.

## Recall

The ground truth is always exact search (`lodestone_ground_truth`, brute force over the whole base set with the same distance kernels), never the neighbour lists shipped with a dataset. Those lists are only used to check the exact search itself (`python -m lodestone.gt_check`).

**recall@k** for one query is the fraction of the k ids returned whose distance is at most the k-th exact distance, averaged over all queries. Because all of Lodestone's kernels return the same bits for the same pair of vectors, a returned neighbour's distance can be compared exactly with the ground truth's, with no tolerance: a different neighbour at exactly the same distance as the k-th counts, and nothing else does. With no ties this is the usual id-matching recall. Results from other libraries (hnswlib, FAISS) are scored the same way, by recomputing the distances of the ids they return with Lodestone's kernels (D-035).

## Curves, not points

A method is never shown at one hand-picked setting. Each is run over a grid of its parameters fixed before the run (for HNSW: M and efConstruction for the build, efSearch for the search), every point is recorded in the registry, and the result is the Pareto front of recall against queries per second. Index size and peak memory are reported with every curve.

## Optimizations

Each optimization is measured before and after on the same build of everything else, run back to back in the same session, with result hashes checked to be unchanged so it is known to compute the same answer. The write-up gives both numbers and what changed, as Fulcrum's fill-or-kill change did.
