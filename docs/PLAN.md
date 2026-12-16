# Plan

Built on the decisions in [`DECISIONS.md`](DECISIONS.md) (cited as D-nnn). Approved by Adi on 2026-12-15; Phase 1 started that day.

## Phase order

The brief's order is changed in one way: the ML loop moves ahead of product quantization and the service layer. D-005 protects the depth axis and the ML loop and cuts the service layer first, and D-004 wants a presentable result as early as possible. So after Phase 5 the project already has its full story (engine, filtering, a trained model, the end-to-end loop); Phases 6 to 8 add depth.

Every phase ends with the README updated, its numbers reproducible from a committed command, and CI green. Each one is a stopping point that can be shown to a recruiter.

| # | Phase | Milestone (done when) |
|---|---|---|
| 1 | Foundations | CI runs four builds (GCC, ASan+UBSan, TSan, MSVC); SIMD brute-force k-NN matches the ground truth bundled with SIFT-1M and GloVe-100; trial registry and its append-only check work. **Adi makes the repo public (D-025).** |
| 2 | HNSW and reproduction | Seeded single-threaded build is byte-identical on GCC and MSVC, with the hash pinned (D-015); recall@10/QPS Pareto curves on SIFT-1M and GloVe-100 within 20% of hnswlib (D-012), or the gap reported. |
| 3 | Filtered search | A survey and design note in `docs/` comes first. Then the headline: "at X% selectivity, recall@10 is A against B for stock HNSW, at similar QPS", on synthetic filters (uncorrelated and correlated) and the YFCC 1M subset (D-013, D-022), against hnswlib's filter callback, the authors' ACORN and FAISS HNSW (D-014, D-045). Method, protocol and API: D-044 to D-047 and `docs/FILTERED_SEARCH.md`. |
| 4 | Bindings, embeddings, BEIR baseline | pybind11 module; bge-base embeddings (D-016) of SciFact, NFCorpus, TREC-COVID (D-018) and ~1M arXiv abstracts (D-019); baseline nDCG@10 and recall@100 through Lodestone equal exact search within a stated tolerance. arXiv metadata becomes the real filter set. |
| 5 | Fine-tune and the end-to-end loop | Training protocol and splits pre-registered (D-020, D-021, D-024) before the first run; fine-tuned bge-base re-embedded and re-indexed; the verdict reported either way, TREC-COVID checked for regressions; nDCG as a function of engine recall and filter selectivity against exact search. |
| 6 | Product quantization | In-engine k-means codebooks, ADC traversal and exact re-rank (D-028); memory vs recall curve against FAISS IVF-PQ; PQ's effect on end-to-end nDCG added to the Phase 5 loop. |
| 7 | Report site | `lodestone.adityapanda.dev` (D-026): curves, filtered result, PQ trade-off, nDCG results, trial registry, figures checked against the README, and the WASM engine running filtered search over a preset set. |
| 8 | Service layer (first to cut) | HTTP/JSON server (D-011), write-ahead log, crash recovery tested by killing mid-insert, concurrent readers during writes (TSan-clean), tombstone deletes with local repair (D-029). |

## Decisions still to come, each asked before it is made

These are hard to undo, so each gets its own question when its phase reaches it:

- **Phase 1:** the vector file format. Proposal: BigANN's `.fbin` / `.u8bin` / `.ibin` (a count and a dimension, then row-major data), so YFCC loads as published and ANN-benchmarks HDF5 files are converted once by a Python tool.
- **Phase 2:** the public C++ API and the index's on-disk format (with a version field from day one).
- **Phase 3:** which filtered-search method to build, chosen after the survey.
- **Phase 4:** the exact arXiv source and its licence; the BEIR loading route.
- **Phase 5:** hyperparameter search budget, logged in the registry before any run.
- **Phase 8:** the HTTP API.

Dependencies needing approval, in the phase that first needs them: GoogleTest (1); numpy and h5py for the dataset converter (1); hnswlib and faiss-cpu for baselines (2, 3); pybind11 and scikit-build-core (4); torch (CUDA build), sentence-transformers and a BEIR loader (4, 5); Next.js and Emscripten (7); an HTTP library such as cpp-httplib (8).

## First week: Phase 1

One branch and PR per item (D-023). Adi reviews and merges each.

1. **Repository skeleton.** CMake project with a `lodestone_core` library; options for ASan+UBSan and for TSan; GoogleTest; warnings as in Fulcrum; MIT `LICENSE`; a README stub with Status and Limits sections; a uv project for the Python tools (Python 3.12, ruff, mypy, pytest).
2. **CI.** Four C++ jobs (GCC Release with tests, ASan+UBSan, TSan, MSVC) and one Python lint/type/test job, on every push and pull request.
3. **Distance kernels.** L2, inner product and cosine (vectors normalised on insert, then inner product). A scalar reference plus AVX2+FMA and AVX-512 versions, chosen at run time. *The determinism trap:* if different machines pick different kernels, or a compiler fuses multiply-adds differently, the same input gives slightly different floats, a different graph and a different hash. So every kernel uses one fixed reduction order (16 partial sums combined in a fixed tree, FMA everywhere, `std::fma` in the scalar version), the build sets `-ffp-contract=off` on GCC, and a test checks that all kernels return bit-identical results.
4. **Dataset tooling.** A Python script downloads SIFT-128-euclidean and GloVe-100-angular from ann-benchmarks.com, records their SHA-256 in a manifest, and converts them to the agreed format; a C++ reader with tests.
5. **Exact search.** Multithreaded brute-force k-NN, ties broken by id so it is deterministic; a ground-truth tool; a test that it agrees with the neighbours bundled in the HDF5 files (differences only at exact ties, which are counted and reported).
6. **Trial registry.** Port Praxis's hash-chained registry and its append-only checker (D-027), and wire the checker into CI.
7. **Benchmark method.** `docs/BENCHMARKING.md`: pinned cores, warm-up, median of N repeats, hardware, OS, compiler and power state recorded with every result, as in Fulcrum's Performance section.

Before the first benchmark: run `wsl --shutdown` once so the 12 GB WSL memory limit (D-030) takes effect.

## Risks

- **AVX-512 on CI runners.** GitHub's runners may or may not have it, which is why kernel results must be identical whichever one runs (task 3).
- **Fine-tune gains may be small or null** on 809 + ~2.6k training queries. The criterion is fixed in advance and a null result is reported (D-017, D-021).
- **TREC-COVID has 50 queries,** so its intervals are wide; it is a regression check, not a headline.
- **Disk:** C: has 58.7 GB free. Raw datasets, embeddings and indexes are kept under one data directory outside the repository, and G: is the fallback.
