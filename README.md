# Lodestone

A vector search engine in C++20 with a Python retrieval layer. It is built to answer nearest-neighbour queries that carry a metadata filter, and to measure, against exact search, how much each approximation it makes costs in recall and in end-to-end retrieval quality.

## Status

Phase 1 of 8 is complete: the build, CI, distance kernels, dataset tooling, exact search and the trial registry. There is no approximate index yet, so there are no speed results. The plan is in [`docs/PLAN.md`](docs/PLAN.md) and every decision behind it, with its reason, in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## What's here

| Component | What it does |
|---|---|
| Distance kernels | L2, inner product and cosine in scalar, AVX2 and AVX-512 versions, chosen at run time, that return the same bits for the same input on every machine and compiler |
| `exact_knn` | Brute-force k nearest neighbours over all threads; equal distances ordered by id, so the result does not depend on thread count. The ground truth for every recall figure |
| `lodestone_ground_truth` | Writes exact neighbours and distances for a query set as BigANN `.ibin` / `.fbin` files |
| Binary file I/O | BigANN `.fbin`, `.u8bin` and `.ibin` in C++ and Python, sizes checked against headers |
| `lodestone.datasets` | Downloads the ANN-benchmarks SIFT-128 and GloVe-100 sets, checks them against pinned SHA-256 digests and converts them |
| `lodestone.gt_check` | Compares Lodestone's exact neighbours with the ones ANN-benchmarks ships |
| Trial registry | `registry/trials.jsonl`: every configuration tried, hash-chained and append-only, recorded before its result is used |

## Results so far

**Ground truth.** Lodestone's exact search was checked against the neighbour lists ANN-benchmarks ships: 10,000 queries, top 100, on SIFT-128 and GloVe-100. There were no disagreements. Every list that differs differs only in tied neighbours: the same distance at every rank, recomputed in float64. The output is byte-identical with 5 or 16 threads and with AVX2 or AVX-512 kernels. Details, commands and hashes: [`results/gt_check/`](results/gt_check/README.md).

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

- No approximate index yet: exact search only.
- One machine for every measurement; results are not claimed to carry over to other hardware.
- The distance kernels are float32 only; uint8 vectors (YFCC) are read but not yet searched.

## Licence

MIT. See [LICENSE](LICENSE).
