# Lodestone

A vector search engine in C++20 with a Python retrieval layer. It is built to answer nearest-neighbour queries that carry a metadata filter, and to measure, against exact search, how much each approximation it makes costs in recall and in end-to-end retrieval quality.

## Status

All eight phases of the plan are complete. Phase 1 covers the build, CI, distance kernels, dataset tooling, exact search and the trial registry. Phase 2 covers the HNSW index and its comparison with hnswlib, which passed. Phase 3 covers filtered search and its pre-declared evaluation. Two versions of the filtered-search planner each met one of its two pass criteria and failed the other; the second fails it at 15 settings where the first failed at 36. Phase 4 covers the Python bindings, local embeddings and retrieval quality on three BEIR test sets, which passed its criterion. Phase 5 covers a fine-tuned embedding model, which failed its pass bar, and the end-to-end cost of filters and compression. Phase 6 covers product quantization, measured against FAISS IVF-PQ with no pass bar. Phase 7 is the report site, with the engine running in the browser. Phase 8 covers collections that can be changed while they are searched, survive being killed, and can be used over HTTP. The plan is in [`docs/PLAN.md`](docs/PLAN.md) and every decision behind it, with its reason, in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## What's here

| Component | What it does |
|---|---|
| Distance kernels | L2, inner product and cosine in scalar, AVX2 and AVX-512 versions, chosen at run time, that return the same bits for the same input on every machine and compiler |
| `exact_knn` | Brute-force k nearest neighbours over all threads; equal distances ordered by id, so the result does not depend on thread count. The ground truth for every recall figure |
| `lodestone_ground_truth` | Writes exact neighbours and distances for a query set as BigANN `.ibin` / `.fbin` files |
| Binary file I/O | BigANN `.fbin`, `.u8bin` and `.ibin` in C++ and Python, sizes checked against headers |
| `lodestone.datasets` | Downloads the ANN-benchmarks SIFT-128 and GloVe-100 sets, checks them against pinned SHA-256 digests and converts them |
| `lodestone.gt_check` | Compares Lodestone's exact neighbours with the ones ANN-benchmarks ships |
| Trial registry | `registry/trials.jsonl`: every configuration tried, hash-chained and append-only, recorded before its result is used. Some trials name commits that were later rebuilt with a corrected author; [`registry/rewritten-commits.md`](registry/rewritten-commits.md) maps the old ids to the new |
| `HnswIndex` | HNSW graph index: insert, parallel build, search with a chosen ef, save and load. A seeded single-threaded build is byte-identical on GCC and MSVC, with its hash pinned in the tests |
| `lodestone_bench_hnsw` | Builds Lodestone's and hnswlib's indexes from the same data and times single-threaded search with their passes interleaved; recall@10 scored from the ids each returns |
| `scripts/hnsw_repro.sh`, `lodestone.hnsw_repro` | Run the pre-registered comparison with hnswlib, log outside CPU load, record every point in the registry and compute the verdict |
| `FilterIndex`, filtered `HnswIndex::search` | Labels and one integer attribute per vector; a query filter of any-of labels, all-of labels and a range, combined with AND. The planner counts the passing vectors exactly and probes the pass rate around the node where the query's descent reaches level 0, then scans the passing vectors, walks the graph as hnswlib does, or walks it expanding through neighbours of neighbours that fail the filter (after ACORN-1) |
| `Collection` | Records with ids, vectors, labels and a value that can be added, replaced, removed and searched at the same time. Every change goes to a write-ahead log before it is acknowledged; reopening after a crash rebuilds the same state, byte for byte ([`docs/SERVICE.md`](docs/SERVICE.md)) |
| `lodestone_server` | A collection over HTTP and JSON, for one machine: add, fetch, delete and search records with filters ([`docs/HTTP.md`](docs/HTTP.md)) |
| `lodestone.filter_workloads`, `lodestone.yfcc` | Seeded synthetic filter workloads on SIFT and GloVe (random, positively and negatively correlated), and the 1M YFCC subset with its real tags |
| `lodestone_bench_filter`, `scripts/filter_sweep.sh`, `lodestone.filter_eval`, `lodestone.filter_replay` | Filtered ground truth, the interleaved sweep against hnswlib's filter callback and the ACORN authors' code, calibration of the planner's parameters, and the verdict |
| `lodestone` Python module | pybind11 bindings to exact search, `HnswIndex`, `FilterIndex` and product quantization, taking NumPy arrays ([`docs/PYTHON.md`](docs/PYTHON.md)) |
| `ProductQuantizer`, `PqIndex` | k-means codebooks trained in the engine from a seed, asymmetric distances, and graph search over the codes with an optional exact re-rank |
| `scripts/pq_sweep.sh`, `lodestone.pq_bench` | Run, record and report the comparison of compressed search with FAISS IVF-PQ |
| `lodestone.embed`, `lodestone.beir`, `lodestone.retrieval` | bge-base embeddings made on the local GPU, the BEIR datasets checked against pinned digests, and nDCG@10 and recall@100 with paired bootstrap intervals |
| `lodestone.finetune`, `lodestone.ft_verdict` | Fine-tuning on SciFact and NFCorpus under a fixed budget, selection on dev data, and one reading of the test splits |
| `lodestone.e2e` | What filtered search and compression cost in nDCG@10, against exact search over the same embeddings |
| `site/`, `lodestone.demo` | The report site: the curves and tables drawn from the committed result files, and this engine compiled to WebAssembly searching 10,000 arXiv papers in the browser. Its build checks the page's figures against this README and the browser's answers against the native engine's |

## Results so far

**Ground truth.** Lodestone's exact search was checked against the neighbour lists ANN-benchmarks ships: 10,000 queries, top 100, on SIFT-128 and GloVe-100. There were no disagreements. Every list that differs differs only in tied neighbours: the same distance at every rank, recomputed in float64. The output is byte-identical with 5 or 16 threads and with AVX2 or AVX-512 kernels. Details, commands and hashes: [`results/gt_check/`](results/gt_check/README.md).

**HNSW against hnswlib: reproduced.**

- **The claim** (D-012; protocol fixed in advance in [`docs/HNSW_REPRODUCTION.md`](docs/HNSW_REPRODUCTION.md)): at equal recall@10, Lodestone's single-threaded QPS is at least 80% of hnswlib v0.8.0's. It is tested on SIFT-128 and GloVe-100, for M = 8, 16, 32 and 48, at every recall level from 0.80 to 0.99 that both libraries reach.
- **The result** (run 3, 2026-12-16):
  - The smallest ratio of Lodestone's QPS to hnswlib's is 0.977, on SIFT M 48 at recall 0.97.
  - The median ratio per setting runs from 1.014 to 1.091.
  - The two libraries' timed passes were interleaved in one process, and outside CPU load was logged and checked (D-043).
- **Build.** Lodestone's 8-thread build was faster than hnswlib's at every setting, for example 121 s against 154 s on SIFT M 32. Its index is 7–8 MiB smaller.
- **Earlier runs.**
  - Run 1 also passed, but some of its hnswlib timings were disturbed.
  - Run 1 exposed a lost-link bug in Lodestone's parallel build, now fixed (D-042).
  - Run 2 was disturbed by other work on the laptop and gave no verdict.

All three runs, with per-setting tables, are in [`results/hnsw_repro/`](results/hnsw_repro/README.md).

**Filtered search: criterion 1 passed, criterion 2 failed, for both versions of the planner.**

- **The protocol** ([`docs/FILTERED_SEARCH.md`](docs/FILTERED_SEARCH.md) section 5, fixed before any test query was searched) judges Lodestone's planner on test queries, at 9 selectivity levels from 0.5 to 0.001 of 7 synthetic workloads on SIFT-1M and GloVe-100: 120 settings. QPS is single-threaded at recall@10 0.95, with Lodestone and hnswlib v0.8.0's filter callback interleaved in one process over the same allow set.
- **Two planners.** Planner v1 chooses by the passing count alone: an exact scan of the passing vectors, or a graph walk that expands through neighbours of neighbours (after ACORN-1). It failed criterion 2 on the first test run. Planner v2 adds hnswlib's own filtered walk and a probe of the pass rate around the node where the query's descent through the upper layers reaches the bottom layer. Its parameters were fitted on calibration queries and frozen before it was judged on a second set of test queries that the first run never searched (D-053 to D-056).
- **Headline** (SIFT-1M, fixed in advance; planner v2 on the second test run):

  | Setting | Lodestone QPS | hnswlib QPS | Best recall, Lodestone / hnswlib |
  |---|---:|---:|---|
  | random labels, 1% pass | 948 | 469 | 0.991 / 0.996 |
  | random labels, 0.1% pass | 10,895 | 69 | 1.000 / 1.000 |
  | labels far from the query, 1% pass | 864 | never reaches 0.95 | 1.000 / 0.901 |

  With the time to build each query's allow set added back, Lodestone's QPS in those three settings is 893, 7,406 and 823. Planner v1's numbers on the first run's queries were 996, 13,070 and 828.
- **Criterion 1, coverage: passed by both.** Each planner reaches 0.95 at all 120 settings. hnswlib's callback misses it at 13 settings in the second run and 12 in the first, all with labels far from the query.
- **Criterion 2, at least hnswlib's QPS wherever hnswlib reaches 0.95: failed by both.** v2 fails at 15 of 107 settings, at 0.67 to 0.999 of hnswlib's QPS. v1 failed at 36 of 108, at 0.09 to 0.99. Ten of v2's failures are filters that pass 10–50% of vectors; in eight of them the probe sends some or all queries to the neighbours-of-neighbours walk instead of hnswlib's. The rest are on SIFT with filters near the query at 0.2–5% passing, where hnswlib's walk beats v2's mix of exact scan and walks.
- **YFCC 1M with its real tags** (no pass bar): Lodestone is faster than hnswlib in all 11 selectivity buckets with either planner. With v2, the ratio runs from 1.04× at 10% passing to over 10,000× at 0.001% passing.
- **arXiv 1M with its own categories and dates** (768-dimensional embeddings, no pass bar): planner v2 ran with parameters that were not fitted to this set. It reaches 0.95 at all 38 settings and is faster than hnswlib at 34 of the 35 where hnswlib does too; at the other, hnswlib is 4% faster, within the variation between runs. hnswlib was stopped by the 30 s limit per pass at the remaining three.

  | Filter | Passing | Lodestone QPS | hnswlib QPS |
  |---|---:|---:|---:|
  | the paper's own category | 2% | 997 | 798 |
  | the paper's own category | 0.2% | 969 | 375 |
  | a random category | 5% | 153 | 21 |
  | a random category | 0.2% | 592 | 7.0 |
  | dates around the paper's own | 20% | 1,099 | 1,140 |
  | dates around the paper's own | 1% | 303 | 200 |
- **ACORN** (the authors' code, no pass bar, first run only): ACORN-γ is faster than planner v1 at 2 of 40 SIFT and GloVe settings measured, ACORN-1 at none. Both miss 0.95 at many settings below their design selectivity.

Per-setting tables, the ablation of the planner's parts and the measurement notes are in [`results/filtered/`](results/filtered/README.md).

**Retrieval quality through the graph: passed.** With bge-base-en-v1.5 embeddings, replacing exact search with the HNSW graph at ef 256 changes nDCG@10 by at most 0.0016 on SciFact, NFCorpus and TREC-COVID. The criterion was ±0.005. Exact search scores 0.7416, 0.3742 and 0.7794, within 0.0021 of the figures Anserini publishes for the same model. Details: [`results/retrieval/`](results/retrieval/README.md).

**Fine-tuning bge-base: failed.** The bar, fixed in advance, was a gain in nDCG@10 on both test sets with a 95% interval above zero.

| Test set | Queries | bge-base nDCG@10 | Fine-tuned | Δ [95% CI] | Outcome |
|---|---:|---:|---:|---|---|
| SciFact | 300 | 0.7416 | 0.8065 | +0.0649 [+0.0334, +0.0989] | pass |
| NFCorpus | 323 | 0.3742 | 0.3803 | +0.0061 [−0.0099, +0.0214] | fail |
| TREC-COVID (not trained on) | 50 | 0.7794 | 0.7103 | −0.0691 [−0.1153, −0.0221] | regression |

On NFCorpus recall@100 rose by 0.058, but nDCG@10 was the bar. Much of the TREC-COVID drop comes from documents nobody judged, which count as irrelevant: on judged documents alone it is −0.0203 [−0.0567, +0.0218]. Details: [`results/finetune/`](results/finetune/README.md).

**What filters and compression cost a person searching** (bge-base, against exact search):

- **Random filters on TREC-COVID** cost the planner under 0.003 nDCG@10 at every selectivity from 0.5 to 0.01, and every interval includes zero.
- **Searching compressed vectors alone** costs up to 0.115 nDCG@10 at 48 bytes a vector (TREC-COVID). Re-ranking the best 256 candidates with their full vectors brings the largest loss on any dataset down to 0.0020.

Details, and the same measurements for the fine-tuned model: [`results/e2e/`](results/e2e/README.md).

**Product quantization: much less memory, somewhat slower.** Searching one-byte-per-sub-vector codes on the HNSW graph, then re-ranking with the full vectors, against the same graph on full vectors and against FAISS IVF-PQ (single thread, about a million vectors a set, no pass bar):

| Set, recall@10 | Full vectors: bytes a vector, QPS | Lodestone on codes, re-ranked | FAISS IVF-PQ, re-ranked |
|---|---|---|---|
| SIFT-1M, 0.95 | 650 B, 6,201 | 157 B, 4,763 (16-byte codes) | 26 B, 2,507 (16-byte codes) |
| arXiv-1M (768-d), 0.95 | 3,210 B, 1,312 | 333 B, 1,127 (192-byte codes) | 117 B, 578 (96-byte codes) |
| GloVe, 0.90 | 538 B, 1,077 | 191 B, 675 (50-byte codes) | 60 B, 870 (50-byte codes) |

Each cell is the fastest setting that reaches the recall, with the bytes its search reads per vector, not counting the full vectors kept for re-ranking. Codes alone never reach 0.90 on any set. FAISS is ahead on GloVe at every recall level both reach. Its codes and lists take less memory than Lodestone's codes and graph at every code size, but on SIFT it also keeps a precomputed table that the figure leaves out (67 B a vector at 16-byte codes). Details: [`results/pq/`](results/pq/README.md).

**Collections: what durability and writing cost** (200,000 SIFT vectors, no pass bar).

- A single write takes 1.91 ms at the median with its log forced to disk, and 0.31 ms without.
- Beside a writer that never pauses, the median search takes 160 µs instead of 141 µs, and the 99th percentile 279 µs instead of 221 µs.
- A compaction holds up the writer, but not searches, for about 10 s.
- Reopening takes 42.0 s when it replays the log and 0.38 s from a snapshot.
- After every record was replaced once, recall@10 is 0.9880, against 0.9901 for a collection built afresh.

Details: [`results/service/`](results/service/README.md).

## Design notes

### The same distance on every machine

An index's graph is built from distance comparisons, so if two machines computed a distance differently in its last bit, a near-tie could break the other way and the graph, and every result hash after it, would differ. Lodestone pins its index hashes on GCC and MSVC (D-015), on whatever CPU runs CI, so every distance kernel follows one evaluation order:

* sixteen partial sums, element `i` going to sum `i % 16`;
* one fused multiply-add per element, rounded once;
* a short final block padded with zeros, the padded lanes still taking their `fma(0, 0, s)`, as a masked vector load does;
* a fixed tree to combine the sixteen sums.

The scalar kernel writes this out with `std::fma`; the AVX2 kernel keeps the sixteen sums in two 8-wide registers and the AVX-512 kernel in one 16-wide register. GCC is told not to fuse multiply-adds on its own (`-ffp-contract=off`), since a fused and an unfused `a*b+c` round differently. The AVX kernels sit in their own source files, compiled for their instruction set, and include no standard-library headers, so no AVX-512 copy of an inline function can be chosen by the linker for code that runs on older CPUs.

The tests compare every kernel with the scalar one bit for bit, on every tail length, on unaligned pointers and on products that underflow, and pin a hash of the results that GCC and MSVC both reproduce.

### Exact search

`exact_knn` keeps each query's k best in a max-heap ordered by (distance, id) and splits the queries across threads in contiguous blocks, each writing only its own part of the output. Recall is scored against it exactly: a returned neighbour counts if its distance is at most the k-th exact distance, a comparison with no tolerance because every kernel returns the same bits ([`docs/BENCHMARKING.md`](docs/BENCHMARKING.md)).

### Collections

`Collection` wraps the graph for use as a store. One writer changes it while any number of searches run without waiting: links are single words published with release order, a new node is linked before it becomes visible, and a freed slot is reused only after every search that could still be on it has finished. Removed records are hidden at once and stay in the graph for routing until a compaction links their neighbours to one another.

Changes are logged and forced to disk before they are applied. Applying one depends only on the state before it, so replaying the log rebuilds the same graph, and the tests check recovery by comparing a hash of the whole state: after a log cut at many positions, after flipped bits, and after 40 kills with `SIGKILL` in the middle of writing. The design, file formats and limits are in [`docs/SERVICE.md`](docs/SERVICE.md).

## Build

Requires a C++20 compiler and CMake 3.20 or later. Configuring downloads GoogleTest, so the first configure needs network access.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

With sanitizers (GCC or Clang):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLODESTONE_SANITIZER=address   # ASan + UBSan
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DLODESTONE_SANITIZER=thread    # TSan
```

The HTTP server is built with `-DLODESTONE_BUILD_SERVER=ON`, which also downloads cpp-httplib and nlohmann/json, checked against pinned digests.

`LODESTONE_ISA=scalar|avx2|avx512` forces one set of distance kernels.

## Test

```bash
ctest --test-dir build --output-on-failure
```

On Windows with the Visual Studio generator, add `-C Release`.

The Python tools need Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy python && uv run pytest -q
```

CI runs four C++ builds on every push and pull request (GCC Release, GCC with AddressSanitizer and UndefinedBehaviorSanitizer, GCC with ThreadSanitizer, and MSVC), the Python checks, and a check that the trial registry was only appended to.

## Datasets

Data lives outside the repository, under `$LODESTONE_DATA` (default `~/lodestone-data`).

```bash
PYTHONPATH=python uv run python -m lodestone.datasets fetch sift-128-euclidean
PYTHONPATH=python uv run python -m lodestone.datasets fetch glove-100-angular
```

The files come from the ANN-benchmarks project. ann-benchmarks.com serves them slowly, so they are downloaded from a Hugging Face copy whose size and sampled bytes were compared with the originals before their SHA-256 digests were pinned in [`datasets/manifest.json`](datasets/manifest.json) (D-036).

## Limits

- The hnswlib comparison covers single-threaded search on two datasets at one efConstruction (200). Multi-threaded search throughput isn't measured.
- The filtered-search planner is slower than hnswlib's filter callback at 15 of the 107 settings where hnswlib reaches recall 0.95 (Phase 3's criterion 2), by up to a third. It chooses between its two walks from a pass rate sampled around one node near the query and from thresholds fitted per dataset, and on filters that pass 10–20% of vectors it often picks the slower one.
- Filtered-search QPS excludes the time to build each query's allow set, for every method. It is reported separately: 40–457 µs per query on SIFT, 0.18–3.4 ms on YFCC in the second test run, where it exceeds planner v2's search time in every bucket, and 39–347 µs on arXiv.
- The two arXiv indexes don't fit in this laptop's memory together, so the arXiv filter comparison measures one library at a time instead of interleaving their passes. Ratios within 10% of 1 there are ties.
- The outside-load check sees only Windows processes. A disturbance inside WSL is not caught; one YFCC bucket was affected this way and is marked in its results.
- A collection has a fixed capacity and one writer at a time, and a compaction runs inside the write that triggers it, which takes about 10 s on 200,000 records. Recovery is tested by killing the process, not by cutting the power.
- The HTTP server has no login or encryption and is meant for use from the same machine.
- One machine for every measurement; results are not claimed to carry over to other hardware.
- The distance kernels are float32 only; YFCC's uint8 vectors are converted to float32 before indexing.
- The BEIR datasets carry no metadata suited to filters, so the end-to-end filter results use random ones. Those are the easy case; filters correlated with the query are measured only on the engine benchmarks.
- TREC-COVID has 50 test queries, so its intervals are wide.
- Fine-tuning tried six configurations with one seed each, and the best was at the edge of the grid.
- Compressed search can't be combined with a filter, and its re-rank keeps the full vectors in memory.
- The YFCC result uses a 1M subset of the 10M benchmark set with its own ground truth, so it isn't comparable with published 10M results.

## Licence

MIT. See [LICENSE](LICENSE).
