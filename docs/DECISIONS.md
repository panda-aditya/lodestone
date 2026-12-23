# Decisions

Append-only. Each entry records one decision: the question, the answer, the date and a one-line reason. A changed decision is a new entry that names the one it replaces; old entries are never edited.

## Environment, as checked (2026-12-15)

Facts measured on the laptop, not decisions. They bound dataset sizes.

| | |
|---|---|
| CPU | AMD Ryzen 9 8945HS (Zen 4): AVX2, FMA, AVX-512F, AVX-512 BF16 |
| RAM | 15.2 GB on Windows; WSL2 currently gets 7 GB (the default, half) |
| GPU | RTX 4060 Laptop, 8 GB VRAM, driver 621.47; reachable from WSL2 |
| Disk | C: 58.7 GB free, G: 55.7 GB free |
| WSL2 | Ubuntu, GCC 15.2, CMake 4.2.3 |
| Windows | uv 0.12.3, Python 3.13, Node 24.16; MSVC via Visual Studio (CMake not on the plain PATH) |

---

### D-001: Project name
- **Date:** 2026-12-15
- **Question:** What is the project and repository called?
- **Answer:** Lodestone; repository `panda-aditya/lodestone`.
- **Reason:** A natural magnet pulls the nearest things toward it, which is what nearest-neighbour search does; it sits next to Fulcrum as another physical object with a mechanical meaning.

### D-002: Repository
- **Date:** 2026-12-15
- **Question:** Where does the code live, and who creates the README and licence?
- **Answer:** A private GitHub repository created empty by Adi. The README and licence are written in the repo, not by GitHub. The local working copy is its own git repository; local tool files are excluded through `.git/info/exclude`, as in Fulcrum.
- **Reason:** Adi's choice.

### D-003: Commit authorship
- **Date:** 2026-12-15
- **Question:** How are commits attributed?
- **Answer:** Commits are authored by Adi's account, with no co-author trailers or tool credits in commits, PR bodies, the README, result files or committed paths.
- **Reason:** Carried over from Fulcrum and Praxis.

### D-004: Timing
- **Date:** 2026-12-15
- **Question:** How much time per week, and is there a deadline?
- **Answer:** No hard deadline, but as soon as possible: Lodestone is needed as a clear signal for internship applications.
- **Reason:** Adi's answer. Plan phases so that each one ends in something presentable, in case applications start before the end.

### D-005: What to protect when time runs short
- **Date:** 2026-12-15
- **Question:** Engine depth (Part A) or the ML layer (Part B) first?
- **Answer:** Protect the depth axis and a minimal end-to-end ML loop (BEIR baseline plus one trained model). The service layer (WAL, network API, crash recovery) is the first thing cut.
- **Reason:** The service layer differentiates least and costs the most time; the ML loop fills the gap in the portfolio.

### D-006: Audience
- **Date:** 2026-12-15
- **Question:** Which recruiters does the README speak to first?
- **Answer:** ML infrastructure. The README leads with the filtered-search result and with how the engine's approximations change end-to-end retrieval quality.
- **Reason:** It connects the C++ systems work Adi already has to the ML side the portfolio lacks.

### D-007: Who writes the code
- **Date:** 2026-12-15
- **Question:** How is writing the code split?
- **Answer:** Adi reviews and merges every change. Non-obvious choices are explained in code comments and in `docs/`, so each review doubles as learning.
- **Reason:** Speed, while keeping every design choice one Adi can explain and defend in an interview.

### D-008: Depth axis
- **Date:** 2026-12-15
- **Question:** Which hard problem does the engine attack beyond stock HNSW?
- **Answer:** Filtered search: recall@10 must hold up as the filter becomes very selective. Known approaches (pre-filtering, post-filtering with over-fetch, filter-aware traversal such as ACORN, Filtered-DiskANN) are surveyed in `docs/` before any implementation.
- **Reason:** Stock HNSW fails measurably here, and metadata filters carry straight into the retrieval layer.

### D-009: Filter semantics
- **Date:** 2026-12-15
- **Question:** What predicate can a query carry?
- **Answer:** Each vector has a set of integer labels and one numeric attribute. A query filter is: any-of a set of labels, AND the attribute within a closed range. Either part may be absent.
- **Reason:** Covers the label-style and range-style benchmarks without a query language; boolean expressions are left out.

### D-010: Primary platform
- **Date:** 2026-12-15
- **Question:** Which platform is primary for C++ development and headline benchmarks?
- **Answer:** Ubuntu under WSL2 with GCC is primary, and headline numbers come from it. CI also builds and tests with MSVC on Windows, and pinned hashes must match on both.
- **Reason:** ThreadSanitizer and perf exist only on Linux, and GCC was 1.5 to 2 times faster than MSVC in Fulcrum; the MSVC build keeps portability honest.

### D-011: Library or service
- **Date:** 2026-12-15
- **Question:** Library first or service first, and which network API?
- **Answer:** A C++ library with Python bindings first. The service phase adds a small HTTP/JSON server.
- **Reason:** Avoids a protobuf/gRPC build on Windows, and the service layer is the first cut if time runs short (D-005).

### D-012: Reproduction criterion against hnswlib
- **Date:** 2026-12-15
- **Question:** What margin counts as reproducing hnswlib?
- **Answer:** Within 20% of hnswlib's queries per second at equal recall@10, single-threaded search, same M and efConstruction, on SIFT-1M and GloVe-100, across recall@10 from 0.80 to 0.99. Fixed before any tuning; a miss is reported, not re-defined.
- **Reason:** Reachable by a careful SIMD implementation without copying hnswlib's internals, and tight enough to mean something.

### D-013: Filtered-search datasets
- **Date:** 2026-12-15
- **Question:** Which datasets carry the filtered-search result?
- **Answer:** All three: (1) synthetic labels and attributes on SIFT-1M and GloVe-100, sweeping selectivity and filter-query correlation; (2) the real metadata of the locally embedded corpus; (3) the BigANN-2023 filtered track (YFCC tags), at a size still to be decided.
- **Reason:** Synthetic gives a controlled sweep, real metadata makes the headline realistic, and YFCC makes it comparable with published results.

### D-014: Reference baselines
- **Date:** 2026-12-15
- **Question:** Which libraries are the baselines?
- **Answer:** hnswlib (including its filter callback) and FAISS (HNSW, IVF-PQ for the quantization curve, and its ACORN index for filtered search, availability to be confirmed in the installed version). Brute force with an exact pre-filter is always the ground truth.
- **Reason:** hnswlib is the reproduction target; FAISS gives a second reference and the strongest filtered baseline.

### D-015: Determinism of index construction
- **Date:** 2026-12-15
- **Question:** How strict is determinism for the index build?
- **Answer:** The seeded single-threaded build is byte-identical across runs and compilers, and its hash is pinned in tests and CI. A multithreaded build is offered for speed; it is checked by recall, not by hash.
- **Reason:** Keeps the Fulcrum guarantee where it is cheap; a deterministic parallel build is extra work with little payoff.

### D-016: Embedding model
- **Date:** 2026-12-15
- **Question:** Which open embedding model is the off-the-shelf baseline?
- **Answer:** `BAAI/bge-base-en-v1.5` (768 dimensions, MIT licence), run locally on the RTX 4060.
- **Reason:** Strong BEIR baseline that can be fully fine-tuned in 8 GB of VRAM.

### D-017: What gets trained
- **Date:** 2026-12-15
- **Question:** Fine-tune the embedder or train a re-ranker?
- **Answer:** Fine-tune the embedder. The fine-tuned vectors are re-embedded and re-indexed in Lodestone and measured through it.
- **Reason:** The improvement then runs through the engine rather than beside it. Gains on small training sets may be modest; a null or negative result is reported as such.

### D-018: BEIR datasets
- **Date:** 2026-12-15
- **Question:** Which BEIR datasets are used?
- **Answer:** SciFact, NFCorpus and TREC-COVID. FiQA is excluded as finance.
- **Reason:** SciFact and NFCorpus have training splits; TREC-COVID has real dates and sources for filters and is large enough (171k documents) for approximation to matter, though its 50 queries give wide intervals.

### D-019: Large embedded corpus
- **Date:** 2026-12-15
- **Question:** Which larger corpus is embedded locally for 768-d engine benchmarks and real-metadata filters?
- **Answer:** About 1M arXiv abstracts. arXiv categories become labels and the submission date becomes the numeric attribute (D-009). The licence of the exact source is checked before download.
- **Reason:** Real multi-label metadata and dates with nothing invented; about 3 GB at 768 dimensions in float32.

### D-020: Fine-tuning data and held-out splits
- **Date:** 2026-12-15
- **Question:** What trains the fine-tune, and what is it judged on?
- **Answer:** Train on the SciFact and NFCorpus training splits. Checkpoints are chosen on a dev set: NFCorpus's own dev split, and for SciFact a slice of its training queries carved off by a fixed seed before training. The official BEIR test splits of both are evaluated once, at the end. TREC-COVID is never used for training or selection; it is an out-of-domain check for regressions.
- **Reason:** Test queries are never seen while tuning, and TREC-COVID shows whether the fine-tune hurts a domain it wasn't trained on.

### D-021: Success criterion for the fine-tune
- **Date:** 2026-12-15
- **Question:** What decides whether the fine-tune worked?
- **Answer:** The gain in nDCG@10 over off-the-shelf bge-base on the held-out test queries, with a 95% paired bootstrap interval over queries lying entirely above zero. Recall@100 is reported alongside. How the two test sets combine into one verdict is settled in D-024.
- **Reason:** A plain significance bar fixed before training; the size of the gain is reported, not gated.

### D-022: YFCC size
- **Date:** 2026-12-15
- **Question:** How much of the BigANN-2023 YFCC filtered set is used?
- **Answer:** A 1M-vector subset drawn with a fixed seed, with its own brute-force filtered ground truth. The README states that it is not directly comparable with published 10M results.
- **Reason:** Real tag structure at a size that fits the laptop and builds quickly.

### D-023: Change workflow
- **Date:** 2026-12-15
- **Question:** How do changes reach `main`?
- **Answer:** One branch and pull request per reviewable step. CI must pass; Adi reviews and merges. Commit messages are plain imperative sentences, as in Fulcrum, with no co-author trailers (D-003).
- **Reason:** Adi reviews every change (D-007); a PR is the review gate.

### D-024: One verdict from two test sets
- **Date:** 2026-12-15
- **Question:** How do SciFact and NFCorpus combine into the D-021 verdict?
- **Answer:** Both must pass separately: the 95% paired bootstrap interval of the nDCG@10 gain lies above zero on SciFact and, separately, on NFCorpus.
- **Reason:** Strictest and simplest to defend; the larger set can't carry the smaller.

### D-025: Visibility
- **Date:** 2026-12-15
- **Question:** When does the repository go public?
- **Answer:** After Phase 1 lands (repository, CI, brute-force baseline). Adi changes visibility himself.
- **Reason:** Public repositories get free Actions minutes for the sanitizer and MSVC builds and free GitHub Pages; private ones on GitHub Free get 2,000 minutes a month with Windows at double rate.

### D-026: Report site
- **Date:** 2026-12-15
- **Question:** What is the report site?
- **Answer:** A Next.js static site at `lodestone.adityapanda.dev`, as for Fulcrum and Praxis, with charts, the trial registry, figures checked against the README on every build, and the engine compiled to WebAssembly running filtered search live over a small preset set.
- **Reason:** Matches the existing reports; the live demo is what makes Fulcrum's report memorable.

### D-027: Trial registry format
- **Date:** 2026-12-15
- **Question:** What format is `registry/trials.jsonl`?
- **Answer:** Praxis's: hash-chained JSONL with `seq`, `prev_hash`, `hash`, `config`, `config_hash`, `code_version`, `metrics`, `corrects`, `note`, `recorded_at`. A trial is recorded before its result is used, and CI checks the file was only appended to.
- **Reason:** Same audit trail as Praxis, and the checker can be adapted rather than re-invented.

### D-028: Product quantization
- **Date:** 2026-12-15
- **Question:** How does PQ fit into the engine?
- **Answer:** Inside HNSW: k-means codebooks trained in-engine, graph traversal on PQ codes with asymmetric distance computation, then an exact re-rank of the top candidates with the full vectors. The memory vs recall curve is compared with FAISS IVF-PQ.
- **Reason:** One index type, so filtering and PQ compose instead of living in two code paths.

### D-029: Deletes
- **Date:** 2026-12-15
- **Question:** How are vectors deleted?
- **Answer:** Tombstones: a deleted node is excluded from results but still used for routing. Compaction reconnects its neighbours locally and frees its slot, without a full rebuild.
- **Reason:** Keeps recall steady under deletes without paying for a rebuild.

### D-030: WSL2 memory
- **Date:** 2026-12-15
- **Question:** How much RAM does WSL2 get?
- **Answer:** 12 GB, set with `memory=12GB` in `%UserProfile%\.wslconfig`; it applies after `wsl --shutdown`.
- **Reason:** The 1M x 768-d arXiv set, its index and the baselines don't fit comfortably in the default 7 GB.

### D-031: Licence and toolchains
- **Date:** 2026-12-15
- **Question:** Confirm the licence and toolchains.
- **Answer:** MIT licence. C++20 with CMake and GoogleTest. Python 3.12 with uv, ruff, mypy and pytest; bindings with pybind11 built by scikit-build-core. CI runs a plain GCC build, an ASan + UBSan build, a TSan build and an MSVC build.
- **Reason:** The same stack as Fulcrum and Praxis.

### D-032: Vector and ground-truth file format
- **Date:** 2026-12-15
- **Question:** Which on-disk format holds input vectors and ground truth?
- **Answer:** BigANN's: `.fbin` (float32), `.u8bin` (uint8) and `.ibin` (int32), each a little-endian uint32 count and uint32 dimension followed by row-major data. ANN-benchmarks HDF5 files are converted once by a Python tool. The index's own format is a separate decision (Phase 2).
- **Reason:** YFCC loads as published, files can be memory-mapped as one array, and numpy writes them directly.

### D-033: Phase 1 dependencies
- **Date:** 2026-12-15
- **Question:** Which dependencies may Phase 1 add?
- **Answer:** GoogleTest (a pinned release fetched by CMake, as in Fulcrum), and numpy and h5py in the Python tools' development group, used only to convert the HDF5 datasets.
- **Reason:** The minimum for tests and dataset conversion.

### D-034: Data directory
- **Date:** 2026-12-15
- **Question:** Where do datasets, ground truth and indexes live?
- **Answer:** Outside the repository, at `~/lodestone-data` on WSL2's own ext4 file system, set by the `LODESTONE_DATA` environment variable.
- **Reason:** Reading Windows drives from WSL2 goes through a slow file bridge that would skew benchmarks and memory-mapping.

### D-035: Recall definition
- **Date:** 2026-12-15
- **Question:** How is recall@k scored?
- **Answer:** For each query, the fraction of the k ids returned whose distance is at most the k-th exact distance, averaged over queries. The ground truth always comes from Lodestone's own exact search. Other libraries' results are scored by recomputing their returned ids' distances with Lodestone's kernels. Written up in `docs/BENCHMARKING.md`.
- **Reason:** Every kernel returns identical bits (PR 2), so distances compare exactly: a neighbour tied with the k-th counts, with no tolerance to choose, and without ties this is ordinary id-matching recall.

### D-036: Where the ANN-benchmarks files are downloaded from
- **Date:** 2026-12-15
- **Question:** ann-benchmarks.com served the files at about 15 KB/s (most of a day for both). Where do they come from?
- **Answer:** The Hugging Face copy at `huggingface.co/datasets/hhy3/ann-datasets`. Before a file is first recorded, its size and eight 64 KB samples spread over it are compared with the canonical file at ann-benchmarks.com through range requests; the check is stored in `datasets/manifest.json` with the SHA-256 that pins the file from then on.
- **Reason:** Same bytes as the canonical files at about 600 times the speed, with the copy checked rather than trusted. The ground-truth check (`python -m lodestone.gt_check`) checks the data a second way.

### D-037: The HNSW index's C++ API
- **Date:** 2026-12-15
- **Question:** What is the public C++ interface of the HNSW index?
- **Answer:** One class, `lodestone::HnswIndex` (`include/lodestone/hnsw.hpp`). It is built with a dimension, a metric, `HnswParams {M, ef_construction, seed}` and a fixed capacity. `add` inserts one vector and `add_all` a matrix, on one thread (deterministic) or several. `search(query, k, ef)` returns `Neighbor {distance, id}` closest first, with ties broken by id. `serialize`/`deserialize` and `save`/`load` handle persistence, and read-only accessors expose the graph for tests. A vector's id is its insertion number (`uint32`). Searches may run concurrently with each other, but not with inserts.
- **Reason:** It mirrors hnswlib's surface, so the comparison is like for like. Sequential ids keep the on-disk format and the bindings simple. External labels, deletes and searching while inserting belong to the service layer (Phase 8, D-029), which can add them without changing this interface.

### D-038: The HNSW on-disk format, version 1
- **Date:** 2026-12-15
- **Question:** How is an index stored on disk?
- **Answer:** One little-endian file. A 56-byte header holds the magic `LDSTHNSW`, a format version (1), the dimension, metric, M, M0, ef_construction, seed and count, the entry point and the top level. Then come the level-0 blocks (link count, M0 link slots and the vector, per node), one level byte per node, the upper-level link lists of the nodes that have them, and a 64-bit FNV-1a hash of everything before it. Unused link slots are zero. `load` refuses any other version, a wrong hash, and any link that points outside the index. The layout is documented above `HnswIndex::serialize`.
- **Reason:** The version field is there from the first file, as the plan asked. Zeroed slots and a fixed layout mean a deterministic build saves byte-identical files, so the pinned hash is the hash of the file itself. The hash and the link checks make a damaged file fail when it loads, rather than send a search out of bounds.

### D-039: How node levels are drawn
- **Date:** 2026-12-15
- **Question:** How is each node's level drawn, given that the build must be byte-identical across compilers (D-015)?
- **Answer:** With integer arithmetic only, from (seed, id). The draw is the id-th output of a SplitMix64 generator seeded with `seed`, and the level is the number of times it falls below 2^64/M, 2^64/M^2, and so on. That gives P(level >= l) = M^-l, the paper's distribution with mL = 1/ln M.
- **Reason:** hnswlib computes `floor(-ln(u) * mL)`. `std::log` may round its last bit differently between C libraries, which would change a level now and then, and with it the graph and the hash. Drawing from the id rather than from a running generator also means a node's level does not depend on insertion order or thread. A test checks the distribution.

### D-040: How hnswlib is built and run for the comparison
- **Date:** 2026-12-15
- **Question:** How is hnswlib run so that the D-012 comparison is fair?
- **Answer:** In C++, as the header-only library at release v0.8.0, fetched by CMake. It is compiled into the same benchmark program as Lodestone and run through the same loop: the same data in memory, single-threaded search, the same warm-up and repeats, and the same timer. Its translation unit is compiled with `-march=native`, as hnswlib's own Python package is, so it uses AVX-512. Its results are scored like Lodestone's, by recomputing the distances of the ids it returns with Lodestone's kernels (D-035). Both libraries build with the same number of threads. The FAISS HNSW curve moves to Phase 3, next to FAISS ACORN.
- **Reason:** Calling hnswlib from Python would add interpreter overhead to every query, which would understate its speed. Compiling it without its SIMD paths would do the same. In this setup the remaining differences are the two libraries' own code. The benchmark program is a measurement tool, not part of the library, so `-march=native` there doesn't affect Lodestone's portability.

### D-041: The HNSW reproduction protocol
- **Date:** 2026-12-15
- **Question:** Exactly how is D-012 ("within 20% of hnswlib's QPS at equal recall") measured and judged?
- **Answer:** As written in `docs/HNSW_REPRODUCTION.md`, committed before any measurement:
  - SIFT-128 and GloVe-100, k = 10.
  - M ∈ {8, 16, 32, 48} with efConstruction 200 and 8 build threads, the same for both libraries.
  - 14 ef values from 10 to 1024, searched single-threaded on a pinned core, with the median of 5 passes after a warm-up.
  - Each library's points are reduced to their Pareto front, and log QPS is interpolated linearly in recall, with no extrapolation.
  - The verdict passes only if Lodestone's QPS is at least 0.80 × hnswlib's at every recall level from 0.80 to 0.99 that both fronts reach, for every dataset and M. A setting with no shared level counts against the verdict and is still reported.
  - Every point is recorded in the trial registry before the comparison runs, and the report tool refuses unrecorded points.
- **Reason:** It turns D-012 into a rule that can't be bent after the fact. The verdict uses the worst ratio, not an average, and the whole grid of settings is reported, not a chosen one.

### D-042: Fix the parallel build's lost links, and rerun the reproduction
- **Date:** 2026-12-15
- **Question:** The first reproduction run exposed a bug in Lodestone's parallel build. How is it fixed, and what happens to the run?
- **Answer:**
  - **The bug.** A node still being inserted could gain a link from another thread, which the node's own insert then overwrote.
  - **The fix.** The insert now merges such links into its list, with the usual heuristic pruning if the list overflows. That keeps to one node lock at a time and stays clean under ThreadSanitizer. hnswlib's approach, holding the node's lock for the whole insert, nests node locks, and ThreadSanitizer reports that as a lock-order cycle.
  - **The runs.** Run 1 stays in the record with its commit and verdict. The whole protocol is rerun unchanged on the fixed commit as run 2, and both are reported. The README uses run 2.
- **Reason:** One lock at a time is easier to reason about and keeps the TSan build meaningful without suppressions. Rerunning everything, and not only the affected points, keeps the comparison within one session and avoids choosing which results to redo.

### D-043: Interleave the two libraries and log outside load in speed comparisons
- **Date:** 2026-12-15
- **Question:** Runs 1 and 2 of the hnswlib reproduction were each disturbed by changes in the laptop's speed while one library was being timed. How should speed comparisons be measured from now on?
- **Answer:**
  - **Interleaving.** Both libraries are built in one process, and their timed passes alternate in A B, B A order for each ef.
  - **Outside load.** A sampler logs the CPU used by Windows processes other than the WSL2 VM every 5 s.
  - **Remeasuring.** A setting whose search ran under a mean outside load above 1.0 logical CPU is measured once more at the end of the sweep. The second measurement is used, and is listed as still flagged if it is also above the limit.
  - **Run 3.** The reproduction runs again in full under this amendment, and run 3's verdict is the reported one. Runs 1 and 2 stay on record. Everything else in D-041 is unchanged.
- **Reason:**
  - The verdict is a ratio between two libraries. Interleaving makes drift affect numerator and denominator alike, where sequential timing let it fall on one side: run 1 flattered Lodestone, run 2 went either way.
  - Logging the load makes a disturbed setting visible from data that doesn't depend on its result.
  - The rule for which settings to remeasure was fixed before run 3.
  - The 1.0 CPU limit is a judgement. A second heavy job on this laptop measured 3–8 CPUs, but the level with only background apps hasn't been measured yet; run 3's load log will show it, and it is reported. Interleaving, not the limit, is what protects the ratio.

### D-044: Filtered-search method
- **Date:** 2026-12-16
- **Question:** Which filtered-search method does Lodestone build (PLAN.md, Phase 3: "chosen after the survey")?
- **Answer:** A planner that counts the vectors passing the predicate exactly, using a per-query bitset built from inverted label lists and a sorted attribute column. At or below a threshold T it runs an exact scan of the passing vectors; above T it runs an ACORN-1-style traversal of the unchanged HNSW graph. That traversal expands each node to its neighbours' neighbours, and only nodes that pass have their distances computed or enter the queues. T is calibrated on calibration queries only. The design, and the reason the label-only and range-only methods are left out, are in `docs/FILTERED_SEARCH.md`.
- **Reason:** D-009's predicate mixes labels and a range, with any labels per query. Label-only graphs (Filtered-DiskANN, UNG) and range-only graphs (SeRF, iRangeGraph) each cover only half of that. Leaving the graph unchanged keeps the index format, its pinned hash and unfiltered speed as they are. The README states plainly that the method combines known techniques. The authors' ACORN-γ, with its denser graph, is measured as a baseline (D-045), so whatever it gains over Lodestone shows in the results.

### D-045: Where the ACORN and FAISS-HNSW baselines come from
- **Date:** 2026-12-16
- **Question:** D-014 named "FAISS's ACORN index, availability to be confirmed". Is it available?
- **Answer:** No. The FAISS changelog up to 1.16.1 mentions no ACORN index, and the main repository has no `IndexACORN` file. ACORN's reference implementation is the authors' own FAISS fork, `stanford-futuredata/ACORN` (`faiss::IndexACORNFlat`, C++ only). It is built from source in WSL2 at a pinned commit, with OpenBLAS from Ubuntu's packages, as a separate baseline program outside Lodestone's own build. The FAISS HNSW curve with an `IDSelector`, which D-040 moved to Phase 3, comes from the same build, labelled with its FAISS version.
- **Reason:** The authors' code is the fairest ACORN baseline. It is what the paper measured, and running it in C++ avoids the interpreter overhead that D-040 ruled out for hnswlib. Taking FAISS HNSW from the same build adds no second FAISS build. The fork's FAISS is older than the current release, and the report says so.

### D-046: Filtered-search evaluation protocol
- **Date:** 2026-12-16
- **Question:** How is the filtered-search result measured and judged?
- **Answer:** As written in `docs/FILTERED_SEARCH.md` section 5, committed before any filtered-search code:
  - **Workloads.** Seven synthetic workloads on SIFT-1M and GloVe-100: random, positively and negatively correlated labels; the same three for ranges; and a mixed one. Selectivity runs over a nine-level grid from 0.5 to 0.001. YFCC uses a 1M subset with its real tags.
  - **Queries.** A calibration set of queries is separated from the test set by a fixed rule, and every tuning decision uses calibration queries only.
  - **Measurement.** As in Phase 2: interleaved single-threaded timing, logged outside load, Pareto fronts, and QPS at recall 0.90, 0.95 and 0.99.
  - **Criteria.**
    1. Lodestone's planner reaches recall@10 ≥ 0.95 at every workload and level.
    2. At every point where hnswlib's filter callback reaches 0.95, Lodestone's QPS at 0.95 is at least hnswlib's.
    3. ACORN is reported without a pass bar.
  - **Headline.** Fixed now: SIFT-1M `label-rand` at s = 0.01 and 0.001, and `label-neg` at 0.01.
- **Reason:** As with D-041, the rule and the headline are fixed before any measurement, so a result can't move them. The criteria compare against stock HNSW, the baseline the brief names. Correlated workloads are included because they are where post-filtering and result-only filtering fail, and leaving them out would flatter every method.

### D-047: Filter API and attribute file formats
- **Date:** 2026-12-16
- **Question:** What is the C++ filter API, and in what format are attributes stored on disk?
- **Answer:**
  - **Predicate.** D-009's predicate gains an all-of term: any-of labels AND all-of labels AND a closed `int64` range, each part optional. YFCC's queries need it, because every one of a query's tags must be present.
  - **Objects and API.** Attributes live in a `FilterIndex` saved in its own file, separate from `HnswIndex`. The filtered search is an overload of `HnswIndex::search` that takes a `Filter`, a `FilterIndex` and `FilterSearchParams`.
  - **File formats.** Labels are stored in big-ann-benchmarks' `.spmat` CSR format. The attribute is stored as `.i64bin`: a uint32 count and a uint32 dimension of 1, then int64 values. Query predicates are stored as JSON lines.
  - The full API is in `docs/FILTERED_SEARCH.md` section 4.5.
- **Reason:**
  - Adding the all-of term costs one intersection, and without it YFCC couldn't be used as published.
  - A separate file keeps the graph's bytes, and its pinned hash, independent of the attributes, and lets attributes change without rebuilding the graph.
  - `.spmat` is the format YFCC's metadata ships in.
  - `int64` holds dates and ranks exactly, where floats wouldn't.

### D-048: A sample of queries per cell, and one pass for very slow points
- **Date:** 2026-12-16
- **Question:** The test split has 9,000 queries per SIFT and GloVe cell and about 94,000 YFCC queries. hnswlib's filter callback and post-filtering run at tens of queries per second at the lowest selectivities. At those rates the test sweep, with a warm-up and five timed passes per point, would take days. How is it bounded?
- **Answer:** Two changes to `docs/FILTERED_SEARCH.md` section 5, made after the YFCC subset was built and before any calibration or test measurement:
  1. **Sample.** Each cell (dataset, workload, level; for YFCC, each selectivity bucket) uses at most 1,000 queries of its split. When a cell has more, the 1,000 are the lines with the smallest values of a fixed hash of the line number, so every method and every run sees the same queries. The calibration cells of SIFT and GloVe already have 1,000 and are unchanged.
  2. **One pass.** When a point's warm-up pass already takes longer than the 60 s cap, that pass is the point's measurement: it is reported with `passes: 1` and the method climbs no further. Every other point keeps the median of 5 timed passes.
- **Reason:** 1,000 queries give recall@10 to within about ±0.3 percentage points (one standard error), which is enough for a 0.95 bar. A point that already takes over a minute per pass is far from every other method's speed, so repeating it to tighten its median does not change any comparison. The sample is chosen by a rule fixed before any result exists, so it cannot be picked to favour a method.

### D-049: ACORN-γ is reported as built, below its design selectivity too
- **Date:** 2026-12-16
- **Question:** ACORN-γ with γ = 12 is designed for predicates that pass at least 1/γ ≈ 8% of vectors; the paper pre-filters below that. On the 100k smoke set at selectivity 0.001 it reached recall 0.08 at every ef. Should the benchmark add the paper's pre-filter fallback to ACORN?
- **Answer:** No. ACORN-γ and ACORN-1 are measured as the authors' code runs them, with the settings fixed in section 5.6. The report states where each level sits relative to 1/γ, and says that below it the paper's system would pre-filter, which is the exact scan whose curve the report already shows.
- **Reason:** Adding the fallback would mean writing part of ACORN's system ourselves and choosing its threshold, which the paper leaves to the user. Reporting the raw curve next to the exact scan shows the same thing without putting code of ours under ACORN's name.

### D-050: FAISS HNSW from the ACORN fork is dropped
- **Date:** 2026-12-16
- **Question:** D-045 took the FAISS HNSW curve from the FAISS copy inside the ACORN fork. Is that copy a fair stand-in for FAISS?
- **Answer:** No, and the curve is dropped. Built outside the benchmark on the 100k SIFT smoke set (M 32, efConstruction 200), with no filter, the fork's `IndexHNSWFlat` reached recall@10 of 0.45, 0.72 and 0.91 at ef 16, 64 and 256, with 1 or 8 build threads alike. On the same data hnswlib reached 0.95 at ef 16, and Lodestone 0.92. The fork changes FAISS's HNSW code (for example, it limits how many neighbours greedy search visits during construction), so its HNSW is not FAISS as released. hnswlib remains the stock-HNSW baseline (D-040). A curve from a released FAISS would need a separate build, which is left out of Phase 3.
- **Reason:** A baseline that is much weaker than the library it is named after would flatter Lodestone. Reporting the check and dropping the curve is more honest than showing it.

### D-051: The planner thresholds, fitted on calibration queries
- **Date:** 2026-12-18
- **Question:** What threshold T does the rule in `docs/FILTERED_SEARCH.md` section 5.6 give each dataset?
- **Answer:** Fitted by `python -m lodestone.filter_eval calibrate` on the calibration run `results/filtered/calib` (registered as study `filter-calib`, 2,227 points) and now frozen:
  - **SIFT-1M:** T = 50,007, so the exact scan answers any query that at most about 5% of vectors pass.
  - **GloVe-100:** T = 25,577, about 2.2%.
  - **YFCC 1M subset:** T = 10,002, about 1%.
- **Reason:** These are the rule's output, unchanged. On SIFT the threshold is set by a constraint rather than by speed: at `range-neg` levels 0.01, 0.02 and 0.05, the expansion-2 traversal never reaches recall 0.95 (its best is 0.927, 0.922 and 0.942 at ef 4096), so every candidate below 50,000 is ruled out. A smaller T would have been faster elsewhere: at `label-rand` 0.05, for example, the traversal reaches 0.95 at about 2,580 queries per second against the exact scan's 310. A single count threshold cannot tell a negatively correlated range from a random one; the README's Limits section will say so. Per-cell numbers are in `results/filtered/calib/calibration.json`.

### D-052: The test sweep stops at recall 0.99 and runs the ablations at three levels
- **Date:** 2026-12-18
- **Question:** The calibration run took 13.7 hours for two methods. A timing pilot on calibration queries (study `filter-pilot`, 275 points: SIFT `label-rand` at levels 0.5, 0.01 and 0.001, every remaining method) took 2.1 hours. At those rates the test sweep as section 5.6 lists it, eight methods at every level of every workload, would need well over 60 hours of an idle laptop. How is it bounded, before any test query is measured?
- **Answer:** Three changes to section 5.6, made after calibration and the pilot and before any test measurement:
  1. **Stop at 0.99.** A method stops climbing the ef grid at the first point with recall@10 ≥ 0.99. The planner also stops once every query went to the exact scan, since ef then changes nothing.
  2. **Ablations at three levels.** On SIFT and GloVe, the planner and hnswlib, which the criteria compare, run at every level of every workload. The other methods (exact scan, traversal at expansion 1 and 2, post-filtering, ACORN-γ, ACORN-1) run at levels 0.1, 0.01 and 0.001 of every workload. On YFCC every method runs at every bucket.
  3. **Two processes per workload.** The planner and hnswlib are interleaved in one process, as D-043 requires for the pair that is compared; the ablations run in a second process over the same graph.
- **Reason:** No reported number needs a point past the first one at 0.99: the criteria and headline read QPS at 0.95 and the summaries at 0.90, 0.95 and 0.99. In the pilot, 63% of the time went to points after that one (hnswlib at level 0.01 reached 0.99 at ef 10, then spent 22 minutes climbing). Best recall is then reported as "≥ 0.99" where a curve stopped there. The three levels cover the headline cells (0.01, 0.001) and one level where the planner traverses on both datasets (0.1). The full calibration curves of the exact scan and the expansion-2 traversal stay in `results/filtered/calib` for every level. The pilot's timings put the test sweep at roughly 15 to 20 hours.

### D-053: Criterion 2 is revisited with a second planner, judged on fresh test queries
- **Date:** 2026-12-19
- **Question:** The test run failed criterion 2 at 36 of 120 settings (`results/filtered/README.md`). Adi chose to fix it before Phase 4. How can a revised planner be judged without tuning on the test queries that showed the failure?
- **Answer:**
  1. **The first result stands.** Planner v1's test result is kept as recorded and reported as failed, next to the second result.
  2. **Design on calibration queries only.** Planner v2 (D-054) and its parameters (D-055) are chosen on calibration queries. The test run's failures say only *where* v1 lost, which section 5.7 already published.
  3. **Fresh test queries.** v2 is judged once, on lines that the first test run never searched: in each cell, the 1,000 test lines ranked 1,001 to 2,000 by the D-048 hash (`--sample-skip 1000`). Every SIFT, GloVe and YFCC cell has at least 5,380 test lines, so each gets a full 1,000. Ground truth already covers every line.
  4. **Same criteria, same comparison.** Section 5.7 is unchanged. hnswlib is measured again on the same fresh lines, interleaved with v2 in one process (D-043), at every level of every workload, with D-052's stop at recall 0.99.
  5. **Ablations are not rerun.** The exact scan, both traversals, post-filtering and ACORN do not depend on the planner; their test-run curves stand.
- **Reason:** Rerunning v2 on the same 1,000 test lines would judge a design that was made after seeing those lines' results. Fresh lines from the same split keep the judgement held out, at no cost in ground truth or data.

### D-054: Planner v2 adds a navigating search and a local probe
- **Date:** 2026-12-19
- **Question:** Where v1 lost, and why, on calibration evidence: (a) with 10% or more of vectors passing, the two-hop traversal does more work per useful result than hnswlib's callback, which walks through failing nodes (in the pilot at `label-rand` 0.5, hnswlib reached 0.95 at about 5,800 QPS, the traversal at about 2,900, and the one-hop traversal at about 4,200); (b) on SIFT, T had to be 50,007 because `range-neg` at 0.01 to 0.05 never reached 0.95 by traversal (D-051), which sent random and positively correlated filters at the same counts to the slower exact scan. What should v2 change?
- **Answer:** Two additions to the planner of section 4.3, specified in section 4.7:
  1. **A third plan, *navigate*.** hnswlib's filtered search, in Lodestone's code: every neighbour's distance is computed and may enter the candidate list; only passing nodes enter the result.
  2. **A probe.** After the unfiltered descent to level 0, the planner reads the level-0 links of the entry node and of its first 8 neighbours (at most 576 slots with M = 32) and counts the slots that point at passing ids. The smoothed share is the local pass rate r. No distances are computed; the descent is the one the graph plans need anyway.
  3. **The rule.** With c the exact passing count: the exact scan if c ≤ T or c·r ≤ K; otherwise navigate if r ≥ τ; otherwise the two-hop traversal. c·r estimates how many passing vectors the graph search would meet near the query, relative to how many the exact scan must compare. Negatively correlated filters have r near 0 and go to the exact scan; random and positive ones at the same c have larger r and go to the graph.
  4. **Defaults keep v1.** K = 0 and τ > 1 turn the probe off, which is v1. Existing tests and pinned hashes are unchanged.
- **Reason:** Both failures come from information v1 did not have: whether most nodes near the query pass, and whether the passing vectors lie near the query at all. The probe reads exactly that, for a few microseconds per query (about 8 µs on SIFT, descent included, on the smoke test). A cardinality-only planner cannot tell a negatively correlated range from a random one, as D-051 noted.

### D-055: Planner v2's parameters are fitted by replaying calibration queries
- **Date:** 2026-12-19
- **Question:** The rule has three parameters, T, K and τ, and it routes each query on its own. How are they chosen?
- **Answer:**
  1. **Calibration run.** On calibration queries, every cell of SIFT, GloVe and YFCC is measured with the exact scan, the probe alone, the two-hop traversal and navigate, writing each query's hits and median time (`PER_QUERY=1`). Settings: 500 queries per cell (D-048's hash order), 3 timed passes after the warm-up, D-052's stop at recall 0.99, and a 15 s cap per pass (below 33 QPS a plan stops climbing; every plan that matters is far faster). The run is registered as study `filter-calib2`.
  2. **Replay.** `python -m lodestone.filter_replay` replays every (T, K, τ) on the grid T ∈ {0, 1k, 2k, 5k, 10k, 20k, 50k, 100k}, K ∈ {0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000}, τ ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 2}: each query takes its plan's hits and time at each ef, plus the probe's time when it probes. A plan that stopped climbing keeps its last point.
  3. **Choice.** Section 5.6's rule, per dataset: a candidate under which any calibration cell misses recall 0.95 is ruled out; the largest summed log QPS at 0.95 wins; ties go to the smaller T, then K, then the larger τ. All 832 candidates per dataset are recorded in the registry (study `filter-calib2-replay`) before the choice is used, and the parameters are then frozen in a new entry here.
- **Reason:** Measuring the planner itself at each of 832 settings would take weeks; replaying per-query measurements gives each setting's recall and time from one run. The replay is slightly pessimistic about the probe (it pays the descent twice) and slightly optimistic past a plan's last measured ef; neither matters for the criteria, which are judged on v2 measured for real on test queries.

### D-056: Planner v2's parameters, frozen before the second test run
- **Date:** 2026-12-20
- **Question:** What did the replay of D-055 choose, and is anything changed before v2 meets test queries?
- **Answer:** The rule's output, unchanged:

  | Dataset | T | K | τ | Score (summed log QPS at 0.95) | Count-only best (K = 0, τ = 2) |
  |---|---:|---:|---:|---:|---:|
  | SIFT-1M | 2,000 | 200 | 0.1 | 475.6 | 454.9 at T = 50,000 |
  | GloVe-100 | 5,000 | 1,000 | 0.3 | 421.1 | 417.8 at T = 50,000 |
  | YFCC 1M | 1,000 | 50 | 0.5 | 94.5 | 94.1 at T = 10,000 |

  On SIFT, 384 of the 832 candidates miss recall 0.95 somewhere and are ruled out; on GloVe and YFCC, none. The second test run uses these values (`THRESHOLD_*`, `PROBE_LIMIT_*`, `NAVIGATE_RATE_*` in `scripts/filter_sweep.sh`). Per-cell results are in `results/filtered/calib2/replay.json`.
- **Forecast, written before the test run:** hnswlib was not measured on calibration queries, so the only comparison available is rough: v2's replayed QPS at 0.95 on calibration queries against hnswlib's on the first test run's queries, timed per query against per pass. By that comparison v2 trails hnswlib at 4 GloVe and 18 SIFT settings, against v1's 11 and 25, and none on YFCC. Most of these are settings where 10% or more pass and v2 navigates nearly every query, at 0.75 to 0.96 of hnswlib's QPS: navigate is hnswlib's algorithm, and the probe and the count cost a few percent on top. The forecast changes nothing; the verdict is the test run's.
- **Reason:** D-055 fixed the choice before the calibration run; changing the parameters now would make the rule meaningless. Writing the forecast down first keeps the test run a check on it rather than a surprise to explain afterwards.

### D-057: Python bindings
- **Date:** 2026-12-21
- **Question:** What do the Python bindings expose, and how are they built?
- **Answer:** A pybind11 module, `lodestone._core`, with a deliberately small API: `exact_knn` (brute force); `HnswIndex` with `add` (single-threaded by default, which keeps D-015's byte-identical build), `search`, `search_filtered` (one filter for a batch of queries), `search_allowed` (an explicit id list), `save`, `load` and `serialize`; `FilterIndex` (labels in CSR form and one int64 value per vector) and `FilterSearchParams`. Arrays go in as C-contiguous float32 and come back as numpy arrays: ids as int64 with -1 past the last match, distances as float32 with +inf there. Every call that does real work releases the GIL, and batch search spreads queries over threads with results independent of the thread count. The module is built by the CMake option `LODESTONE_BUILD_PYTHON` (off by default, so the C++ builds need no Python); `pyproject.toml` declares scikit-build-core as the build backend, so `uv build` makes a wheel; development builds the module in place (`docs/PYTHON.md`).
- **Reason:** Part B needs only to build, search and save indexes from numpy arrays. A small surface is easy to test against the C++ library and against numpy, and keeping the bindings out of the default build leaves CI's four C++ builds unchanged.

### D-058: Phase 4 dependencies and where the retrieval layer runs
- **Date:** 2026-12-21
- **Question:** Which packages does the retrieval layer add, and on which platform does it run?
- **Answer:** pybind11 and scikit-build-core join the `dev` group. A new `ml` group, not installed by default, holds torch (the CUDA 13.0 build from PyTorch's own index, on Linux), sentence-transformers and pyarrow; `uv sync --group ml` installs it. Embedding, training and retrieval evaluation run in WSL2 (D-010), whose GPU access was confirmed in the interview, from a uv environment at `~/lodestone-venv` (set by `UV_PROJECT_ENVIRONMENT`, so it does not clash with the Windows `.venv` of the same checkout). Adi approved the downloads on 2026-12-21: uv for Linux, these packages, the bge-base model, the three BEIR zips and the arXiv metadata. Every downloaded file is pinned by SHA-256 in `datasets/manifest-phase4.json`, with its source URL at a fixed revision.
- **Reason:** The data lives in WSL2 (D-034) and the headline numbers come from Linux, so the retrieval layer runs beside them. Keeping the ML packages in their own group keeps CI's Python job at its current size.

### D-059: BEIR loading and metric definitions
- **Date:** 2026-12-21
- **Question:** How are the BEIR datasets loaded and scored?
- **Answer:** From the zip files the BEIR authors publish, read directly (`lodestone.beir`); no BEIR package. A document is `title + " " + text`. nDCG@10 and recall@100 follow trec_eval's definitions, as BEIR does through pytrec_eval: linear gain (the graded relevance itself), a log2(rank + 1) discount, and an ideal ranking over every judged document of the query. Only queries with at least one relevant judgment are scored. Results are reported on the official `test` split. Differences between two systems are judged by a paired bootstrap over queries: 10,000 resamples, seed 0, the 2.5% and 97.5% percentiles.
- **Reason:** The BEIR package pulls in Elasticsearch clients and a C build of pytrec_eval for what is three small files and two formulas. Using trec_eval's definitions keeps the numbers comparable with published ones; unit tests pin them on hand-computed cases.

### D-060: How text is embedded
- **Date:** 2026-12-21
- **Question:** Exactly how does bge-base-en-v1.5 embed documents and queries?
- **Answer:** Queries are prefixed with the model's retrieval instruction ("Represent this sentence for searching relevant passages: "), as its model card recommends for short queries against passages; documents get no prefix. Texts are truncated at 512 tokens. Pooling and normalisation come from the model's own sentence-transformers configuration (CLS token, unit length). The model runs in fp16 on the GPU and its outputs are stored as float32 `.fbin` files with their SHA-256. GPU kernels are not guaranteed to repeat bit for bit, so the stored files, not the act of embedding, are the inputs that every later step and every pinned result refers to.
- **Reason:** These are the settings under which the model's published BEIR numbers were measured, so the baseline is the model as its authors meant it to be used. fp16 halves the time to embed a million abstracts at a negligible cost in quality.

### D-061: Phase 4 criterion: retrieval through Lodestone against exact search
- **Date:** 2026-12-21
- **Question:** What does "nDCG@10 and recall@100 through Lodestone equal exact search within a stated tolerance" mean, exactly?
- **Answer:** For each of SciFact, NFCorpus and TREC-COVID, on the test split with off-the-shelf bge-base embeddings: rank the top 100 by exact cosine similarity (brute force), and again through Lodestone's HNSW index built with M = 32, efConstruction = 200, seed 0, single-threaded, searched at ef = 256. The criterion passes on a dataset if the mean difference (Lodestone minus exact) is within ±0.005 for both nDCG@10 and recall@100. The setting is fixed here, before any measurement; the whole sweep ef ∈ {100, 128, 160, 200, 256, 400, 512} is reported with paired bootstrap intervals, and each setting is recorded in the registry before its result is used.
- **Reason:** The engine's approximation should cost the retrieval layer nothing measurable at a reasonable setting; 0.005 is well under the differences that matter between models (BEIR leaderboards move in steps of 0.01 and more). Judging one fixed setting stops the tolerance from being met by searching for a lucky ef; the sweep shows where the cost starts.
- **Sanity check, not a criterion:** exact search with these embeddings should land close to the published results for the same model with flat (exact) indexes in Anserini's BEIR regressions (configs `beir-v1.0.0-<name>.bge-base-en-v1.5.parquet.flat.onnx.yaml`): nDCG@10 / recall@100 of 0.7408 / 0.9667 on SciFact, 0.3735 / 0.3368 on NFCorpus and 0.7815 / 0.1406 on TREC-COVID. Differences of up to about 0.01 are expected from fp16 against fp32 ONNX inference; a larger one means the loader, the metric or the embedding differs and is investigated before anything else.

### D-062: The arXiv 1M set
- **Date:** 2026-12-21
- **Question:** Which arXiv source, which papers, and what are the queries?
- **Answer:** The arXiv metadata snapshot as mirrored on Hugging Face at `librarian-bots/arxiv-metadata-snapshot`, revision `c428226` (11 Parquet files, 2.7 GB, pinned by SHA-256). arXiv releases its metadata, abstracts included, under CC0. Every paper with a title, an abstract, at least one category and a parseable first-version date is ranked by the first 8 bytes of BLAKE2b of its arXiv id; the first 1,000,000 are the base and the next 10,000 the queries. A base vector embeds `title + " " + abstract`; a query embeds another paper's title, with the query instruction (D-060), so queries never appear in the base. Each base paper's labels are its arXiv categories (all of them, not only the primary one), and its value is the date of its first version in days since 1970-01-01. The exact top 100 by cosine similarity is the ground truth.
- **Reason:** The official route (OAI-PMH harvesting) takes hours and returns the same CC0 records; a pinned, hashed mirror makes the set reproducible from one download. Hash order gives a sample spread over all years and fields without choosing them. Titles as queries are realistic short queries against long passages, the shape of the BEIR tasks, and keep queries and base disjoint.

### D-063: Filtered-search workloads from arXiv's own metadata
- **Date:** 2026-12-21
- **Question:** Which filters does the arXiv set carry, so that "arXiv metadata becomes the real filter set" (Phase 4)?
- **Answer:** Four workloads, every predicate built from the papers' real categories and dates, in `lodestone_bench_filter`'s format (`python -m lodestone.arxiv workloads`, seed 20261221):
  1. **`cat-own`:** the query paper's primary category. Naturally positively correlated: a title's nearest abstracts are mostly in its own field.
  2. **`cat-rand`:** a category drawn uniformly from those with at least 10 papers, independent of the query.
  3. **`date-rand`:** for each of Phase 3's nine levels s, a window of first-version dates holding about s of the base, at a random position.
  4. **`date-own`:** the same widths, centred on the query paper's own date (topics drift over time, so weakly correlated).

  As for YFCC (section 5.3 of `docs/FILTERED_SEARCH.md`), a line's `level` is the bucket of its actual selectivity. Queries 0 to 4,999 are the calibration split and 5,000 to 9,999 the test split.
- **Reason:** Real predicates on real data, with one natural correlated and one uncorrelated case for each attribute, the shape of Phase 3's synthetic workloads. Nothing is invented: the labels and values are the papers' own.

### D-064: Fine-tuning protocol, fixed before the first training run
- **Date:** 2026-12-21
- **Question:** Exactly how is bge-base fine-tuned (D-017, D-020), and how is the checkpoint chosen?
- **Answer:** As written in `python/lodestone/finetune.py`'s docstring, summarised:
  1. **Splits (D-020).** SciFact's dev slice is the 20% of its 809 training queries with the smallest BLAKE2b hash of the query id (162 queries); the rest train. NFCorpus trains on its train split and is judged on its dev split. Test splits are never read during training or selection.
  2. **Pairs.** One (query, relevant document) pair per positive judgment. An NFCorpus query keeps at most 4 documents (smallest hash of the document id), since a few have hundreds; each SciFact pair appears 4 times per epoch, so the two datasets weigh about the same (about 10,000 and 3,000 pairs).
  3. **Negatives.** In-batch, with batches of one dataset and no query or document twice. Optionally (the `neg` axis of D-065) one mined hard negative per pair: a document the base model ranks 30th to 100th for the query, never one judged relevant to it in any split.
  4. **Loss and optimiser.** Cached multiple-negatives ranking loss (contrastive with gradient caching), scale 20, batch 128 in mini-batches of 32; AdamW, weight decay 0.01, 10% linear warm-up then linear decay, gradient norm clipped at 1; bf16 autocast; 256 tokens in training (512 when embedding for evaluation); 3 epochs; seed 0.
  5. **Selection.** After every epoch both dev sets are embedded with the current weights and scored by exact search; the score is the mean of the SciFact and NFCorpus dev nDCG@10. Each (run, epoch) is recorded in the registry (study `ft-dev`) as it finishes, before any comparison. The checkpoint with the highest score over the whole grid is the fine-tuned model; ties keep the earlier one.
  6. **Test.** The selected model embeds the SciFact, NFCorpus and TREC-COVID corpora and test queries once. D-021 and D-024 decide the verdict on exact-search nDCG@10 against the base model's, by paired bootstrap; TREC-COVID's interval is reported as a regression check (a regression if it lies entirely below zero). The verdict is reported whichever way it goes.
- **Reason:** Everything that could be tuned is pinned before a number exists. Capping NFCorpus and repeating SciFact keeps the larger dataset from deciding the fine-tune alone, which matters because D-024 needs both to improve. Rank 30 to 100 avoids the top ranks, where unjudged documents are most likely to be relevant (false negatives).

### D-065: Hyperparameter budget
- **Date:** 2026-12-21
- **Question:** How many training configurations may be tried (the Phase 5 open question in `PLAN.md`)?
- **Answer:** Six runs, and no more: learning rate in {1e-5, 2e-5, 5e-5} × hard negatives in {none, one mined}, each 3 epochs, giving 18 checkpoints judged on dev (D-064). Nothing else is varied. If no checkpoint beats the base model's dev score, the best one is still evaluated on test and the result reported.
- **Reason:** Learning rate and negatives are the two choices that matter most for contrastive fine-tuning of a small encoder; six runs take about two hours of GPU time. A fixed, small grid on dev data, recorded as it runs, leaves no room to search on test.

### D-066: The end-to-end loop under filters
- **Date:** 2026-12-21
- **Question:** How is "nDCG as a function of engine recall and filter selectivity against exact search" (Phase 5) measured?
- **Answer:** Engine recall: the ef sweep of D-061, for the base and the fine-tuned embeddings. Filter selectivity (`python -m lodestone.e2e filtered`): for s ∈ {0.5, 0.2, 0.1, 0.05, 0.02, 0.01}, a random s of the corpus is allowed (seed 20261222, the same set for every query), judgments are restricted to allowed documents, and queries left with no relevant allowed document are dropped. Three filtered plans at ef = 256 (M = 32, efConstruction = 200) are scored against exact filtered search by paired bootstrap: planner v2 with T = 2,000, K = 200, τ = 0.3 (between its SIFT and GloVe values in D-056, fixed here before any BEIR measurement), the navigate plan forced (hnswlib's filter callback, stock HNSW filtering) and the two-hop traversal forced. Every (dataset, s, plan) is recorded in the registry before it is reported. TREC-COVID, the largest corpus (171k documents), is the headline; SciFact and NFCorpus are reported too.
- **Reason:** This turns Phase 3's recall result into the question a user asks: how much retrieval quality does a filter cost, with Lodestone and with stock HNSW? Random filters keep the comparison clean (any correlation between filter and relevance would change the exact baseline too, which is the same for all three plans).

### D-067: Product quantization: what is built and how it is measured
- **Date:** 2026-12-21
- **Question:** How does Phase 6 build PQ into the engine (D-028), and how is its memory against recall measured against FAISS IVF-PQ?
- **Answer:**
  - **Engine.** `ProductQuantizer`: m sub-quantizers of 256 centroids (one byte each), trained by Lloyd's k-means (25 iterations) on a seeded sample of 100,000 of the index's own vectors (unit length for cosine), with deterministic initialisation, sums and tie-breaking, so the codebooks are the same for any thread count. `PqIndex` copies an HNSW graph into compact arrays (links, codes, codebooks) and keeps the full vectors apart in a re-rank store. Search walks the graph with asymmetric distances (one m x 256 table per query), then re-scores the best `rerank` candidates of the beam exactly.
  - **Graph.** One HNSW graph per dataset: M = 16, efConstruction = 200, seed 0, built with 8 threads (D-015: parallel builds are not hash-pinned). Full-precision search on the same graph is the reference curve, so the cost of the codes is separated from the cost of the graph.
  - **Settings.** m: SIFT 16, 32, 64 (8, 4, 2 dimensions per sub-quantizer); GloVe 10, 20, 50; arXiv 48, 96, 192. ef in {10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512}; rerank 0 (codes only) and rerank = ef (the whole beam).
  - **Baseline.** FAISS IVF-PQ (`faiss-cpu` from PyPI, pinned in uv.lock), nlist = 4,096, residual encoding, 8 bits, the same m and the same 100,000 training vectors; nprobe in {1, 2, 4, ..., 512}; without and with an exact re-rank of 10k candidates (`IndexRefineFlat`, k_factor 10). Cosine sets are searched as inner product on unit vectors.
  - **Measurement.** Recall@10 against the exact top 10 over all 10,000 queries, single thread on one pinned core (taskset; FAISS with `omp_set_num_threads(1)`), median of 3 passes, laptop idle on AC, outside load sampled as in D-043 with settings over 1.0 CPU re-measured. Memory is counted from the data structures: bytes a search keeps resident (links + codes + codebooks; IVF-PQ: codes + ids + coarse centroids + codebooks) and, separately, the re-rank store (full vectors).
  - **No pass/fail.** The result is the curves; the README states at a few recall levels how many bytes per vector and what QPS each method needs.
- **Reason:** It separates the three costs a reader cares about (graph, codes, re-rank), compares with the standard compressed index on its own terms, and uses only free, pinned software.

### D-068: The registry's own file does not make a code version dirty
- **Date:** 2026-12-21
- **Question:** A run that records several trials (the BEIR baselines record one per ef) marked every trial after its first `-dirty`, because the registry file it had just appended to was an uncommitted change. How is that fixed, and what about the trials already recorded?
- **Answer:** `code_version()` now leaves `registry/trials.jsonl` out of its check; any other uncommitted change to a tracked file still marks the version dirty. The registry is append-only, so the trials already recorded keep their marks. Of the BEIR baseline trials (seq 14836 to 14860), only the first, beir-base-scifact-exact, carries a clean commit; the others are marked `-dirty` because of the registry file alone, and ran the commit they name. The fine-tuning grid (from seq 14861) was started at 6eeb5cc with the old check and keeps it until it ends, so its trials carry `-dirty` too: from the registry file, and for the first of them also from engine and build files edited for Phase 6 while it trained, which the training does not import. Its training code is unchanged at the commit named.
- **Reason:** A version label that is wrong for most trials is worse than none; the fix keeps the label meaningful without rewriting history.

### D-069: Product quantization in the end-to-end loop
- **Date:** 2026-12-21
- **Question:** How is PQ's effect on retrieval quality measured (Phase 6, the last row of the PLAN's Phase 6)?
- **Answer:** On each BEIR test split, the graph of D-061 (M = 32, efConstruction = 200, seed 0, single-threaded build) is searched on PQ codes at ef = 256 with m ∈ {48, 96, 192} (16, 8 and 4 dimensions per sub-quantizer; 48 to 192 bytes per document against 3,072 for the floats), codebooks trained as in D-067 (on the whole corpus where it has fewer than 100,000 documents), with no re-rank and with an exact re-rank of the whole beam. nDCG@10 and recall@100 of the top 100 are compared with exact search by paired bootstrap (D-059); every setting is recorded in the registry. Run for the base and the fine-tuned embeddings. No pass/fail: the table states the cost.
- **Reason:** It asks of PQ the question D-061 asked of the graph: what does the approximation cost the person searching?

### D-070: Shorter timed passes for the slow PQ settings
- **Date:** 2026-12-22
- **Question:** D-067 times three passes over all 10,000 queries at every setting. The slowest settings (IVF-PQ at nprobe 512 on arXiv above all) would take minutes a pass and most of the sweep. Can that be shortened without weakening the result?
- **Answer:** Changed before any setting was measured. Recall is still scored on all 10,000 queries, in an untimed search on several threads (neither library's results depend on the thread count). The single-thread speed is still the median of three passes, but a setting whose first 1,000 queries alone take a second or more is timed on those 1,000 queries instead of all 10,000. The rule is the same for every method, and each point records how many queries were timed (`timed_queries`). The rest of D-067 stands.
- **Reason:** Recall keeps its full precision, and a timed pass on a slow setting still lasts about a second or more, far above the timer's noise.

### D-071: How the arXiv filters of D-063 are measured
- **Date:** 2026-12-22
- **Question:** With which planner parameters, against what, and on which queries is filtered search measured on arXiv's own categories and dates?
- **Answer:** Fixed before the set was embedded:
  - **Planner v2 with the parameters of D-066** (T = 2,000, K = 200, tau = 0.3), not fitted to arXiv. The calibration split is left unused.
  - **Against hnswlib's filter callback**, interleaved in one process on the same allow sets, on graphs with M = 32 and efConstruction = 200, as in `docs/FILTERED_SEARCH.md` section 5.
  - **Queries:** test split only (queries 5,000 to 9,999), up to 500 per cell by D-048's hash order; three timed passes after the warm-up; stop at recall 0.99 (D-052); a 30 s cap per pass. Outside load is sampled and flagged cells are measured again (D-043).
  - **No pass bar**, as for YFCC: the result is QPS at recall@10 0.95 per workload and selectivity level, and which settings never reach it. A level with few queries (rare categories) is reported with its count.
- **Reason:** It asks how the planner does on a new, 768-dimensional set without tuning, which is how someone else would first use it. A smaller sample than Phase 3's keeps four workloads at up to nine levels each to a few hours on one laptop.

### D-072: How a graph is changed while it is searched
- **Date:** 2026-12-22
- **Question:** The service needs inserts and deletes while searches run (PLAN Phase 8, D-029). How do readers and the writer share the graph?
- **Answer:** One writer, any number of readers, no locks on the search path. A link is one 32-bit word, written with release order and read with acquire order, so a reader sees either the old neighbour or the new one, and a new node's vector and links before it sees the node. An insert gives the new node its links on every level first and only then links other nodes to it. The result is the same graph, byte for byte, as `HnswIndex::add` builds. A slot is reused only after a compaction has removed every link to it and every search that was running at that moment has finished; searches are counted in two periods for this, and the writer waits for the older one to empty.
- **Reason:** Searches never wait for a write. Many writers would make the graph depend on thread timing, and then replaying a log could not reproduce it (D-073).

### D-073: What a collection is and how it recovers
- **Date:** 2026-12-22
- **Question:** What does the service store, what does it promise after a crash, and how are deletes applied?
- **Answer:**
  - **Records:** a 64-bit id chosen by the caller, a vector, labels and an optional integer value, with the filters of D-009. Capacity is fixed when the collection is created. Searches use planner v2 with the parameters of D-066.
  - **Atomic batches:** a search sees all of a change or none of it.
  - **Deletes:** hidden at once, still walked through. A compaction runs when hidden nodes pass a tenth of the graph (and 64), when an insert needs the room, or on request. It gives every node that linked to a hidden one a new list chosen from its remaining neighbours and the hidden nodes' neighbours, by the same heuristic as an insert, and reconnects nodes left without links.
  - **Log first:** a change is appended to the log and forced to disk before it is applied and acknowledged. If forcing it fails, the collection refuses further writes, since the system may have dropped the data.
  - **Recovery is replay.** Applying a change depends on nothing but the state before it, so replaying the log rebuilds the same graph. The tests compare a hash of the whole state, not only its contents.
  - **Damage:** an unfinished change at the end of the last log is cut off. Damage anywhere else is an error naming the file and byte, never skipped.
- **Reason:** It is the smallest design whose recovery can be checked exactly: same changes, same bytes.

### D-074: The collection's files
- **Date:** 2026-12-22
- **Question:** What does a collection's directory hold?
- **Answer:** Little-endian throughout, version 1 of both formats:
  - `snapshot-<sequence>.lds`: magic, version, sequence number, configuration, the graph in `HnswIndex`'s own format, then each slot's state, id, value and labels, and an FNV-1a hash of everything before it. Written to a temporary file, forced to disk and renamed into place.
  - `log-<first sequence>.wal`: a 24-byte header (magic, version, first sequence, CRC-32C), then records of length, CRC-32C, sequence number, operation (1 upsert, 2 remove, 3 compact) and payload.
  - `LOCK`: held open while the collection is in use, so that a second process is refused.
  - A new snapshot starts a new log and removes the older files, on request or once the log passes 256 MiB. `docs/SERVICE.md` gives the byte layout.
- **Reason:** The checksums tell an unfinished write from damage, the sequence numbers tell a missing file from a complete history, and the graph's format is already pinned by hash.

### D-075: How the service layer is measured
- **Date:** 2026-12-22
- **Question:** What is measured about collections, and how?
- **Answer:** Fixed before any run at this size (one trial at 10,000 records checked that the program works):
  - The first 200,000 SIFT vectors, M = 16, efConstruction = 200, seed 0, capacity 250,000; the first 1,000 test queries at k = 10, ef = 100. The next 200,000 vectors are the replacements.
  - Load in batches of 1,000 with the log forced to disk; opening from the log alone and from a snapshot, each checked to give the state hash of before; 2,000 single-record writes with and without forcing.
  - Search latency on one core alone, and beside a writer on another core that replaces every record, oldest first, 1,000 at a time.
  - recall@10 against exact search on the live records before, after all are replaced, and on a new collection holding the same records.
  - Three repeats; the median of each number is reported. Outside load is sampled as in D-043 and a flagged repeat is run again.
  - **No pass bar.** Correctness is the tests' job; this states what it costs.
- **Reason:** These are the four questions a user of such a store would ask: what does durability cost, does writing slow reading, does quality decay, how long is a restart.

### D-076: The HTTP server
- **Date:** 2026-12-22
- **Question:** What is the shape of the HTTP API of D-011, and what is it built on?
- **Answer:**
  - **Libraries, approved by Adi:** cpp-httplib v0.72.0 and nlohmann/json v3.12.0, one MIT-licensed header each. CMake downloads them only with `LODESTONE_BUILD_SERVER=ON` and checks them against pinned SHA-256 digests. The library itself depends on neither.
  - **One server, one collection.** JSON under `/v1`: add or replace, fetch, delete, search with a filter, compact, checkpoint and stats (`docs/HTTP.md`).
  - **Strict requests.** Unknown fields, numbers out of range and wrong types are errors; nothing is rounded or ignored.
  - **Local by default.** It listens on 127.0.0.1 and has no login. To keep web pages on the same machine from reaching it, it checks the `Host` header and requires `Content-Type: application/json` on every `POST`.
- **Reason:** It is enough to use the collection from any language and to test it from outside the process. Accounts, encryption and several collections are a deployment's concern, better left to a proxy than half built here.

### D-077: The report site and its in-browser demo
- **Date:** 2026-12-22
- **Question:** What does the site of D-026 show, and what does the browser search?
- **Answer:**
  - **Figures come from the committed result files** at build time. The build fails if a figure on the page and the README disagree.
  - **The demo is 10,000 arXiv papers**, the first of the set's hash order and so a random sample, with 60 preset queries, their real categories and their dates. Vectors are stored as int8 to keep the download at 10 MB, and the index is built from exactly those rounded vectors.
  - **The browser must agree with the native engine.** The WebAssembly build has to arrive at the native index checksum and return the same ids for all 960 preset searches, or the site is not published.
  - **The planner's thresholds in the demo are illustrative**, set for a collection this small and not fitted; the page says that a scan is often quickest at this size.
- **Reason:** A reader can try a filter and see which plan ran, and nothing on the page can drift from what was measured.

### D-078: The arXiv filter sweep is measured again, one index in memory at a time
- **Date:** 2026-12-22
- **Question:** The first arXiv filter run (study `filter-arxiv`) reported Lodestone scanning 1,160 vectors at 9.9 QPS on `date-rand` and at 1,636 QPS on `date-own`. What went wrong, and how is it measured instead?
- **Answer:** Amends D-071; its planner parameters, queries, levels and stopping rules are unchanged.
  - **Cause.** Two 3.3 GB indexes, a second copy of each while loading, and the cached files took WSL2 to its 12 GB limit on a laptop with 15.2 GB. Windows moved WSL2's memory to its compressed store, and a distance took 50 to 230 µs in the affected settings instead of 0.45. WSL2's own counters and the outside CPU load showed nothing. A trial of two of the settings on calibration queries reproduced it, with Windows reading back 5,000 to 50,000 pages a second and 10 GB in its compressed store. The run is invalid for both libraries. Its lines stay in `results/filtered/arxiv-paged/` and in the registry, and none of its figures are reported.
  - **One index at a time.** Each level is measured by one process per library, in alternating order (planner then hnswlib, then hnswlib then planner), each under a 5 GB memory cap that stops the file cache from growing. This gives up D-043's interleaving of passes; drift is shared only from level to level.
  - **An untimed read of the whole index** comes before the warm-up, so a cold start can't trip the 30 s cap.
  - **Paging is logged** beside outside load, and a setting with a mean above 2,000 pages a second read back is measured again. In a trial on calibration queries, settings that ran at normal speed averaged up to about 1,200, and paged ones 5,000 to 50,000.
- **Reason:** The two libraries can't share this laptop's memory at 1M x 768, and a comparison made while one of them is paged out says nothing about either. The earlier sweeps are not affected: SIFT, GloVe and YFCC indexes are under 1 GB each, and the arXiv compression sweep held one index at a time, with speeds that change smoothly from one setting to the next.

### D-079: When an arXiv filter cell is measured again
- **Date:** 2026-12-22
- **Question:** In the sweep of D-078, two of hnswlib's three passes at ef 10 on `date-own` 5% were slow, so its median was 403 QPS against 637 for its fastest pass, and slower than ef 16. The paging check did not flag the cell. Is the rule right?
- **Answer:** No. It averaged the page-in rate over both libraries, although each now runs in its own process. In runs that log paging, a cell is measured again, for both libraries, when either library's own mean is above 2,000 pages a second, or when any point's median is below 80% of its fastest pass. This was decided after seeing the results. It adds two cells, `date-own` at 20% and 5%, to the one already measured again (`cat-rand` 1%). As in D-043, the second measurement is the one used, whichever library it favours, and both are in the registry. The sweep's own check then measured `date-own` 20% a third time, because one of hnswlib's points there (ef 10, at recall 0.88) was slow again; that measurement is not used.
- **Reason:** The disturbed point understates the baseline, and a comparison should not gain from that. A median of three only protects against one slow pass.

### D-080: 3D figures on the report site
- **Date:** 2026-12-23
- **Question:** The author's other reports draw some of their figures as fields of lit pins. Which of Lodestone's should be, and how?
- **Answer:** Two, where the third dimension carries data. Everything else stays a flat chart or a table.
  - **The demo's collection.** One pin per paper, similar papers near each other. Height is similarity to the query, papers the filter rules out lie flat, and the results are orange. Before the engine is loaded it shows the native engine's answer to the first preset search; after that it follows the reader, who can click a paper to search from it.
  - **Every filter setting of SIFT and GloVe.** 120 blocks, whose height is the ratio of the two speeds on a log scale. The 15 settings where hnswlib is faster and the 13 it never reaches have their own colours, and the legend counts them.
  - **The paper layout** (`python/lodestone/demo_map.py`) is a seeded t-SNE moved onto a grid. It is only for looking at: no search or measurement uses it. `map.bin` is committed and not rebuilt in CI, and a test checks it against the native engine's answers.
  - **The same drawing code as the Fulcrum and Praxis reports**, with three.js 0.160.0 as there. Without WebGL the figures are drawn flat, and the numbers are also in the text and tables.
- **Reason:** The map shows what a filter does to a search, which a list of ten titles can't, and the blocks show at a glance where Lodestone wins, where it loses, and where the baseline fails.
