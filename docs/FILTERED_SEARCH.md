# Filtered search: survey, design and evaluation protocol

This note is Phase 3's first step, written before any filtered-search code (PLAN.md, Phase 3). It covers three things:

- the known approaches;
- the one Lodestone builds and why;
- the evaluation protocol that judges it.

The protocol in section 5 is fixed before tuning (house style: pre-declared evaluation). Changing it after a result is seen needs a new entry in `docs/DECISIONS.md` that points back here.

The test results, judged against section 5.7, are in [`results/filtered/`](../results/filtered/README.md).

## 1. The problem

A filtered query asks for the k nearest vectors among those that satisfy a predicate. Lodestone's predicate (D-009, extended by D-047) is:

- any-of a set of labels,
- AND all-of a set of labels,
- AND an integer attribute within a closed range.

Each part is optional.

*Selectivity* is the fraction of the collection that passes the predicate. *Correlation* says whether the passing vectors sit near the query (positive), are spread at random (none), or lie away from it (negative).

Stock HNSW handles a predicate in one of two ways. Both get worse as selectivity falls.

- **Post-filtering.** Search for k' > k neighbours without the filter, then drop those that fail. On average only k'·s of them pass, so k' must grow like k/s. Recall falls apart once k/s exceeds what the search can return. Under negative correlation, even a large k' finds almost nothing, because the vectors that pass are not near the query at all.
- **Filtering inside the traversal (hnswlib's filter callback, FAISS's `IDSelector`).** Every visited node still has its distance computed and still enters the candidate queue. Only the result set checks the predicate (hnswlib v0.8.0 `searchBaseLayerST`: the filter guards the result queue, not the candidate queue). The search stops only when ef results have been found. At selectivity s it therefore visits about ef/s nodes, most of which fail. This is correct but slow, and at very low selectivity it amounts to a slow scan of the whole graph.

The aim in the brief is a result of the form "at X% selectivity, recall@10 is A against B for stock HNSW, at similar QPS".

## 2. Survey

| Approach | Examples | Predicates | Index change | Weak spot |
|---|---|---|---|---|
| Exact pre-filter scan | every system, as a fallback | any | none | Cost is proportional to the number of vectors that pass, so it is slow when many do |
| Post-filter with over-fetch | common in vector databases | any | none | Recall collapses at low selectivity and under negative correlation |
| Result filtering inside the traversal | hnswlib callback, FAISS `IDSelector` | any | none | Visits about ef/s nodes |
| Predicate-subgraph traversal | ACORN-γ, ACORN-1 (Patel et al., SIGMOD 2024); NaviX (2025) | any | ACORN-γ: denser graph; ACORN-1: none | Needs a fallback below a minimum selectivity |
| Label-aware graphs | Filtered-DiskANN (Gollapudi et al., WWW 2023); UNG (SIGMOD 2025); Qdrant's payload edges | label equality or label sets | Build depends on the labels | No ranges; the index must be rebuilt when the labels change |
| Range-aware graphs | SeRF (SIGMOD 2024), iRangeGraph (SIGMOD 2025), window filters (ICML 2024) | one ordered attribute | Special structure for that attribute | No labels |
| Cost-based planner | Qdrant (cardinality estimate, then a full scan below `full_scan_threshold`); ACORN's `s_min` fallback | any | none | Needs a good cardinality estimate and a calibrated threshold |

How ACORN works, in more detail:

- **ACORN-γ** builds level 0 with lists of up to M·γ neighbours, chosen without HNSW's RNG pruning. A compression rule keeps the first M_β of them and drops the rest that are reachable in two hops. At search time it keeps the first M neighbours that pass the predicate. The paper suggests γ = 1/s_min and pre-filters below s_min.
- **ACORN-1** keeps an ordinary graph with M neighbours per node and no pruning. At search time it expands each visited node's neighbours to their neighbours as well (one-hop and two-hop), applies the predicate and truncates to M. The paper reports up to 5× lower QPS than ACORN-γ at a fixed recall, in exchange for 9 to 53× less time to build the index.

Recent benchmarks reach a consistent conclusion: no single method wins everywhere. Label-only methods (Filtered-DiskANN, UNG) are strong on medium-scale data. Range-only methods (SeRF) are strong on their own kind of predicate. See the ETH benchmark (arXiv 2507.21989) and the CUHK study (arXiv 2508.16263).

## 3. What fits Lodestone

Lodestone's predicate mixes labels and a range (D-009), and each query can ask for any set of labels. That rules out the label-only and range-only indexes as the main method: each covers only half of the predicate, and their builds depend on knowing the predicates in advance. What remains is a predicate-agnostic method together with a planner:

1. **Exact scan, when few vectors pass.** Scan only the vectors that pass, using the SIMD kernels. Recall is 1.0, and the cost is proportional to the number that pass.
2. **Predicate-subgraph traversal, otherwise.** An ACORN-1-style search over the existing HNSW graph.
3. **A planner** that counts the passing vectors exactly and picks one of the two using a threshold. The threshold is calibrated on queries kept apart from the test queries (section 5.6).

The graph is the same as Phase 2's. Filtering is a search-time feature, which has four consequences:

- The index format and its pinned hash stay as they are.
- Unfiltered search speed is unaffected.
- One index serves both filtered and unfiltered queries.
- Attributes can change without rebuilding the graph.

ACORN-γ's denser graph is not built in Phase 3. The authors' implementation of it is a baseline (D-045), so the comparison shows what the denser graph would buy.

This combination is not a new algorithm, and the README will say so. The depth of the phase lies in three places:

- a careful implementation on a deterministic engine;
- a planner whose threshold is measured rather than guessed;
- an evaluation that covers correlation, both kinds of predicate and a real tag set, against both stock HNSW and the authors' ACORN.

## 4. Design

### 4.1 Attributes and the filter index

`FilterIndex` is a separate object from `HnswIndex`. It is built from:

- each vector's labels, stored as a compressed sparse row (CSR) list of `uint32` label ids;
- each vector's `int64` attribute, if there is one.

It holds three structures:

- an inverted list per label, a sorted vector of ids;
- the attribute column, plus the ids sorted by attribute value, so a range turns into a contiguous run of ids found by binary search;
- the per-vector label lists, so the predicate can be checked for a single id.

It is saved in its own file next to the graph's file, so the graph's bytes and hash don't change.

### 4.2 Evaluating a predicate

For each query the planner builds an *allow set*: a bitset over the collection's ids, of N/8 bytes (125 KB for 1M vectors).

- any-of: the union of the label lists;
- all-of: their intersection, starting from the shortest list;
- range: the run of ids from the sorted column.

The parts are combined with AND. Counting the bits gives the exact number of passing vectors, so the planner does not need an estimate.

Building the bitset costs time proportional to the total length of the lists involved. For an unselective filter that is close to N bit operations, roughly 0.2–0.5 ms for 1M vectors. That is comparable to a whole search at low ef. An alternative skips the bitset and checks each node's own label list during traversal. Which of the two to use, and above what selectivity, is the first optimisation measured (section 6). Until then the bitset is used everywhere because it is simpler.

### 4.3 Planner

The planner counts the passing vectors, c.

- If c ≤ T, it runs the exact scan over the passing ids. If c = 0, it returns an empty result.
- Otherwise it runs the filtered traversal.

T is a count of vectors, chosen per dataset from the calibration queries (5.6), recorded in the registry and then frozen. The count also caps k: a query never asks for more neighbours than c.

### 4.4 Filtered traversal

The traversal is ACORN-1-style on the Phase 2 graph.

- **Upper levels.** The greedy descent to level 0 ignores the predicate, exactly as in Phase 2. The upper levels only route the search toward the query's region. Filtering there helps only when the passing vectors are far from the query, and the negative-correlation workloads test exactly that case.
- **Level 0.** Expanding a node collects its neighbours that pass. While fewer than M_f of them have been found, the search also goes through the neighbours that failed and collects those neighbours' passing neighbours (two hops). Only passing nodes have their distances computed and enter the candidate and result queues. A visited bitmap prevents duplicate work. M_f defaults to the graph's level-0 degree (2M).
- **Entry.** If the level-0 entry point fails the predicate, the first passing node reached through it becomes the start. If the two-hop neighbourhood holds no passing node, the search seeds from up to ef randomly chosen passing ids, drawn with a seeded generator, so the result stays deterministic.
- **Stopping.** The stopping rule is HNSW's, applied to passing nodes only: the closest unexpanded candidate is farther than the ef-th result.

Parameters: ef, and the expansion depth (1 or 2, default 2). Both are swept rather than hand-set.

### 4.5 Public C++ API (D-047)

```cpp
struct Filter {
    std::vector<std::uint32_t> any_of;   // empty: no any-of term
    std::vector<std::uint32_t> all_of;   // empty: no all-of term
    std::optional<std::pair<std::int64_t, std::int64_t>> range;  // closed [lo, hi]
};

class FilterIndex {
public:
    FilterIndex(LabelSets labels, std::vector<std::int64_t> values);  // either may be empty
    std::size_t count(const Filter&) const;          // exact number of passing ids
    // save / load, size, ...
};

// On HnswIndex:
std::vector<Neighbor> search(std::span<const float> query, std::size_t k, std::size_t ef,
                             const Filter& filter, const FilterIndex& attributes,
                             const FilterSearchParams& params = {}) const;
```

`FilterSearchParams` holds the planner threshold T, the expansion depth and M_f. Python bindings (Phase 4) mirror this API.

### 4.6 Attribute file formats (D-047)

- Labels use the sparse-matrix format of `big-ann-benchmarks` (`.spmat`): int64 rows, columns and non-zeros, then int64 row pointers, int32 column indices and float32 values. Lodestone ignores the values. The YFCC metadata is published in this format, so it loads unchanged.
- The integer attribute is `.i64bin`, in the style of the BigANN files (D-032): a uint32 count and a uint32 dimension (always 1), then little-endian int64 values.
- Each query's predicate is stored as JSON lines, one object per query with the fields `any_of`, `all_of` and `range`. These files are small, and readable in review.

### 4.7 Planner v2: navigate and the probe (D-053 to D-055)

Added after the first test run failed criterion 2. Sections 4.3 and 4.4 describe planner v1, which v2 contains: with the probe off, v2 is v1.

**Navigate.** A third plan, the filtered search hnswlib runs with a filter callback, in Lodestone's code. On level 0 every unvisited neighbour of an expanded node has its distance computed and may enter the candidate list, whether or not it passes; only passing nodes enter the result list, and the stopping bound comes from the result list. The search therefore moves through failing nodes as easily as through passing ones. It is fast when most nodes near the query pass, and slow when few do, because it cannot stop until it has ef passing results.

**Probe.** After the unfiltered descent to level 0, the planner reads the level-0 links of the entry node and of its first 8 neighbours, at most 2M · 9 = 576 slots with M = 32, and counts the slots that point at passing ids. With p passing slots out of n, the local pass rate is r = (p + 1) / (n + 2), smoothed so it is never 0 or 1. The probe computes no distances. The descent it needs is the one either graph plan does anyway, so a graph plan starts from the same entry node.

**Rule.** With c the exact passing count:

1. c ≤ T: the exact scan, with no probe.
2. c · r ≤ K: the exact scan. Few passing vectors are near the query compared with how many the scan must compare, so the graph would have to search far.
3. r ≥ τ: navigate.
4. Otherwise: the two-hop traversal of 4.4.

T, K and τ are fitted per dataset by replaying calibration queries (D-055), then frozen. `FilterSearchParams` gains `probe_limit` (K), `navigate_rate` (τ) and `force`, which runs one plan for the ablations; the defaults K = 0 and τ = 2 keep the probe off.

## 5. Evaluation protocol (pre-declared)

### 5.1 Datasets

- SIFT-1M (128-d, L2) and GloVe-100 (1.18M, angular), with synthetic attributes (5.2).
- A 1M subset of BigANN-2023 YFCC (D-022), with its real tags and its own queries (5.3).
- The real arXiv metadata comes in Phase 4 (D-013). It uses the same protocol, amended by D-063 (workloads), D-071 (parameters and queries), D-078 (one index in memory at a time) and D-079 (what is measured again).

### 5.2 Synthetic workloads

Every generator is seeded and committed. Its outputs (attribute files, query predicates and ground truth) are hashed, and the hashes are recorded.

Selectivity grid: s ∈ {0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001}.

| Workload | Attributes | Query predicate | Correlation |
|---|---|---|---|
| `label-rand` | For each level s, 8 labels, each given to each vector independently with probability s | any-of one label at level s, chosen at random | none |
| `label-pos` | For each level s, k-means with K = round(1/s) clusters (seeded, 10 Lloyd iterations); each vector gets its cluster's label at every level | the label of the query's nearest centroid at level s | positive |
| `label-neg` | as `label-pos` | the label of the query's farthest centroid at level s | negative |
| `range-rand` | one uniform random int64 per vector | a range covering a fraction s, at a random offset | none |
| `range-pos` | the rank of the vector's projection on a fixed random direction | the s·N ranks centred on the query's own projection rank | positive |
| `range-neg` | as `range-pos` | the s·N ranks farthest from the query's projection rank | negative |
| `mixed` | `label-rand` and `range-rand` together | any-of one level-0.1 label AND a `range-rand` interval of fraction 10s, for s ≤ 0.05 | none |

Cluster sizes vary, so the selectivity of each `label-pos` and `label-neg` query is recorded exactly. Results are grouped by nominal level, and the spread of the actual selectivity is reported.

### 5.3 YFCC subset

- **Base.** 1,000,000 rows drawn from the 10M base set with a fixed seed, together with their tags (D-022).
- **Queries.** The 100,000 public queries, each with one or two tags that a result must all have (all-of). Queries with fewer than 10 passing vectors in the subset are reported as a count, then dropped.
- **Grouping.** Results are reported per bucket of actual selectivity, and over all queries together.
- **Comparability.** Like D-022, this is a different set from the 10M benchmark, and the README says so.

### 5.4 Queries and splits

- **SIFT and GloVe.** The first 1,000 of the 10,000 test queries form the *calibration* set; the other 9,000 form the *test* set. Each query gets one predicate per workload and level, drawn with a seed.
- **YFCC.** The calibration set is 5,000 public queries chosen with a seed; the rest are the test set.
- **Rule.** Tuning, including the choice of T, the expansion depth and any optimisation decision, uses calibration queries only. Test queries are run once per final configuration.
- **Sample (D-048).** Each cell uses at most 1,000 queries of its split: the lines with the smallest values of a fixed hash of the line number. For YFCC a cell is a selectivity bucket.

### 5.5 Ground truth and metrics

- **Ground truth.** Exact filtered top-10 from Lodestone's exact scan over the passing ids, scored with tie-aware recall (D-035). A query with c < 10 passing vectors is scored against its c true neighbours.
- **Speed.** Single-threaded QPS on a pinned core, with a warm-up followed by the median of 5 passes. The methods are interleaved and the outside load is logged and checked (D-043).
- **What is timed.** Each query's allow set is built once, before timing, and every method searches with the same set. hnswlib's callback reads it too. QPS therefore measures search alone. The time to build the allow sets is measured separately for each level and reported as `allow_us`, the mean microseconds per query. The README's headline also gives Lodestone's end-to-end QPS with that time added back.
- **Time cap.** A method stops climbing the ef grid once one pass over the queries takes longer than 60 s. Its curve is reported up to that point, and the cap is named wherever a curve ends because of it. When the warm-up pass itself is over the cap, that pass is the point's only measurement and is reported with `passes: 1` (D-048).
- **Exact scan.** The exact scan does not depend on ef, so it is timed once per level.
- **Curves.** Each method's (recall, QPS) points are reduced to a Pareto front for every dataset, workload and level.
- **Reported per level:**
  - QPS at recall 0.90, 0.95 and 0.99, interpolated as in D-041, or "not reached". When even a method's lowest point is above the target, its QPS at the target is that point's QPS. That is a lower bound: the method is at least that fast there;
  - the best recall reached on the ef grid;
  - index size and memory.

### 5.6 Methods and parameter grids

All graphs use M = 32 and efConstruction = 200, built with 8 threads; the reasons are in Phase 2's results. The ef grid is Phase 2's 14 values plus 2048 and 4096.

- **Lodestone (planner):** the headline method.
- **Lodestone parts:** traversal only, at expansion depth 1 and 2; exact scan only.
- **Post-filter with over-fetch:** Lodestone's unfiltered search for k' = ⌈2k/s⌉ neighbours, capped at the ef grid, then filtered. This baseline stands for the classic approach.
- **hnswlib v0.8.0 with its filter callback,** over the same allow set. This is "stock HNSW". It is compiled into the same program as in D-040.
- **ACORN reference (D-045):** ACORN-γ at the paper's SIFT setting (γ = 12, M_β = 64, M = 32), and ACORN-1 (γ = 1). Their search parameter is swept over the same ef grid.
- **FAISS HNSW with an `IDSelector`:** dropped (D-050). The FAISS copy inside the ACORN repository builds a much weaker HNSW graph than FAISS as released, so it is not a fair stand-in.
- **ACORN below 1/γ (D-049):** ACORN-γ and ACORN-1 are reported as the authors' code runs them. Below a selectivity of 1/γ the paper's system would pre-filter instead, which is the exact scan the report already shows.
- **Build of the fork:** commit `c259f11` of `stanford-futuredata/ACORN`, built with `FAISS_OPT_LEVEL=avx2` against Ubuntu's OpenBLAS. The fork reads ef from the index, not from search parameters, so the benchmark sets it there.

**Test-sweep scope (D-052).** On test queries, a method stops climbing the ef grid at its first point with recall@10 ≥ 0.99, and the planner stops once every query went to the exact scan. On SIFT and GloVe, the planner and hnswlib run at every level of every workload, interleaved in one process; the exact scan, both traversals, post-filtering, ACORN-γ and ACORN-1 run at levels 0.1, 0.01 and 0.001 of every workload, in a second process over the same graph. On YFCC every method runs at every bucket. Calibration runs without the 0.99 stop.

**Calibrating T.** T is chosen per dataset from calibration queries only, as follows.

- **Inputs.** For every workload and level, the exact scan's QPS and the expansion-2 traversal's QPS at recall 0.95, together with the mean passing count.
- **Candidates.** 0, the geometric midpoints between neighbouring passing counts, and the largest count.
- **Rule.** Each candidate T sends a cell to the exact scan if its passing count is at most T, and to the traversal otherwise. A candidate that would send any cell to a traversal that never reaches 0.95 is ruled out. Of the remaining candidates, the one with the largest summed log QPS over all cells wins; ties go to the smaller T.
- **After.** T is recorded in the registry and then frozen.

This is `python -m lodestone.filter_eval calibrate`.

### 5.7 Success criteria

These are judged once, on test queries:

1. **Coverage.** Lodestone's planner reaches recall@10 ≥ 0.95 at every workload and level, on SIFT-1M and GloVe-100, within the ef grid.
2. **Against stock HNSW.** At every workload and level where hnswlib's callback reaches 0.95, Lodestone's QPS at 0.95 is at least hnswlib's. Where hnswlib does not reach 0.95 but Lodestone does, that counts for Lodestone, and the gap in best recall is reported.
3. **Against ACORN.** Reported without a pass bar. A slower result is stated as such.

The headline is fixed now: SIFT-1M at s = 0.01 and s = 0.001 on `label-rand`, and at s = 0.01 on `label-neg`. Each reports QPS at recall 0.95 and the best recall reached, for Lodestone and for hnswlib's callback. YFCC appears in the README next to it, whatever the result.

A failed criterion is reported as failed, together with where it fails.

### 5.8 Registry

Every configuration run, whether on calibration or test queries, is recorded in `registry/trials.jsonl` before its result is used, under the studies `filter-calib-*` and `filter-test-*`. The report tool refuses results that aren't registered, as in Phase 2.

### 5.9 Second test run, for planner v2 (D-053 to D-055)

Fixed after the first test run and before any measurement of the planner v2 plans:

- **Calibration.** `results/filtered/calib2`: on calibration queries, every cell of every dataset, with the exact scan, the probe alone, the two-hop traversal and navigate. 500 queries per cell, 3 timed passes after the warm-up, the stop at recall 0.99, a 15 s cap per pass, and per-query hits and times (`PER_QUERY=1`). Study `filter-calib2`.
- **Fit.** `python -m lodestone.filter_replay` chooses T, K and τ per dataset from the grid in D-055, by the rule of 5.6 applied to the replayed planner. Every candidate is registered (study `filter-calib2-replay`); the result is frozen in DECISIONS.md.
- **Test.** `results/filtered/test2`: planner v2 and hnswlib, interleaved, at every level of every workload of every dataset, on the 1,000 test lines per cell ranked 1,001 to 2,000 by the D-048 hash, which the first test run never searched. Otherwise as the first test run: 5 timed passes, the stop at 0.99, the 60 s cap, the load check. Study `filter-test2`.
- **Judgement.** Section 5.7's criteria, unchanged, on `test2`. The first test run's result is reported as well, as planner v1's.

## 6. Optimisations to measure (each with a before and after)

1. Bitset versus checking each node's labels, and the selectivity at which to switch between them.
2. A two-hop expansion budget that adapts to the query's measured selectivity, instead of a fixed M_f.
3. Software prefetch of neighbour vectors during filtered expansion.

Each is decided on calibration queries only. A change that doesn't help is written up and left out.

## 7. Limits known in advance

- ACORN-γ's denser graph is not built in Lodestone. If it is clearly faster, the report says so.
- The planner uses an exact count, which costs a bitset build per query. Without a bitset, that cost would be an estimate's error, paid as extra traversal instead.
- Synthetic workloads are only as realistic as their generators. YFCC and, in Phase 4, the arXiv metadata are the checks against that.
