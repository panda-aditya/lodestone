# Product quantization: memory and speed against recall (Phase 6)

What searching compressed codes instead of full vectors saves in memory and costs in recall and speed, on three sets of about a million vectors, with FAISS IVF-PQ as the baseline. Protocol: D-067 and D-070 in [`docs/DECISIONS.md`](../../docs/DECISIONS.md), fixed before any setting was measured. There is no pass bar: the result is the curves.

## In short

- **Memory.** The part of the index a search reads shrinks 2.8 to 17 times, depending on the set and the code size. On arXiv it goes from 3,210 bytes a vector to 237 with 96-byte codes.
- **Recall needs the full vectors.** On codes alone, no code size reaches recall@10 0.90 on any set. Re-ranking the search's candidates with their full vectors brings recall back close to the uncompressed graph's: 0.990 against 0.994 at best on arXiv with 96-byte codes. The full vectors must therefore stay available, and here they stay in memory.
- **It isn't faster.** At equal recall, search on codes with a re-rank runs at 0.56 to 0.86 times the speed of the same graph on full vectors, taking the best code size at each recall level. What PQ buys is memory, not speed.
- **Against FAISS IVF-PQ the result is mixed.**
  - On SIFT and arXiv at recall 0.95, Lodestone's fastest setting is about 1.9 times as fast as FAISS's.
  - On GloVe, FAISS is faster at every recall level both reach, and it reaches 0.95 where Lodestone's graph (M = 16) stops at 0.92.
  - FAISS's codes and lists take less memory at every code size, because Lodestone's graph links alone take about 140 bytes a vector. On SIFT, FAISS also keeps a precomputed table that these figures leave out; counting it, FAISS needs less only at 16-byte codes.

## Setup

- **Lodestone.** One HNSW graph per set (M = 16, efConstruction = 200). Codebooks of 256 centroids per sub-quantizer, trained in the engine on 100,000 of the set's own vectors. Search walks the graph with asymmetric distances and either stops there ("codes only") or re-scores the whole beam with the full vectors ("re-ranked"). ef runs from 10 to 512. The same graph on full vectors is the reference.
- **FAISS.** `faiss-cpu` IVF-PQ with 4,096 lists, residual codes of the same sizes, the same number of training vectors, and nprobe from 1 to 512. The re-ranked variant re-scores 100 candidates with the full vectors.
- **Measurement.** Recall@10 is scored on all 10,000 queries against exact search. Speed is one thread on one pinned core, the median of three passes, with the laptop on AC. Settings where 1,000 queries take a second or more are timed on those 1,000 (D-070). Outside CPU load was logged, and the 15 of 432 settings that ran under more than 1.0 CPU of it were measured again (D-043).
- **Memory** is counted from the data structures. "Bytes a search reads" is links, codes and codebooks for Lodestone, and codes, ids, coarse centroids and codebooks for FAISS.

## Results

QPS is the fastest setting that reaches the recall level; "–" means that none does.

### SIFT-1M (128-d)

| Method | Code bytes | Bytes a search reads, per vector | Full vectors for re-rank | QPS at 0.80 | at 0.90 | at 0.95 | at 0.99 | Best recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph, full vectors | – | 650 | – | 13,837 | 8,622 | 6,201 | 2,346 | 0.9996 |
| Lodestone graph on codes, codes only | 16 | 157 | – | – | – | – | – | 0.5488 |
| Lodestone graph on codes, re-ranked | 16 | 157 | 512 | 8,219 | 6,724 | 4,763 | 1,999 | 0.9986 |
| Lodestone graph on codes, codes only | 32 | 173 | – | – | – | – | – | 0.7134 |
| Lodestone graph on codes, re-ranked | 32 | 173 | 512 | 9,104 | 5,276 | 4,502 | 1,761 | 0.9994 |
| Lodestone graph on codes, codes only | 64 | 205 | – | 6,825 | – | – | – | 0.8819 |
| Lodestone graph on codes, re-ranked | 64 | 205 | 512 | 6,478 | 5,796 | 3,409 | 1,425 | 0.9996 |
| FAISS IVF-PQ, codes only | 16 | 26 | – | – | – | – | – | 0.5758 |
| FAISS IVF-PQ, re-ranked | 16 | 26 | 512 | 7,281 | 4,474 | 2,507 | – | 0.9816 |
| FAISS IVF-PQ, codes only | 32 | 42 | – | – | – | – | – | 0.7324 |
| FAISS IVF-PQ, re-ranked | 32 | 42 | 512 | 5,304 | 3,105 | 1,741 | 913 | 0.9995 |
| FAISS IVF-PQ, codes only | 64 | 74 | – | 2,122 | – | – | – | 0.8790 |
| FAISS IVF-PQ, re-ranked | 64 | 74 | 512 | 3,555 | 1,950 | 1,042 | 540 | 0.9999 |

### GloVe (1.18M, 100-d)

| Method | Code bytes | Bytes a search reads, per vector | Full vectors for re-rank | QPS at 0.80 | at 0.90 | at 0.95 | at 0.99 | Best recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph, full vectors | – | 538 | – | 3,661 | 1,077 | – | – | 0.9252 |
| Lodestone graph on codes, codes only | 10 | 151 | – | – | – | – | – | 0.1963 |
| Lodestone graph on codes, re-ranked | 10 | 151 | 400 | – | – | – | – | 0.7502 |
| Lodestone graph on codes, codes only | 20 | 161 | – | – | – | – | – | 0.4156 |
| Lodestone graph on codes, re-ranked | 20 | 161 | 400 | 1,890 | – | – | – | 0.8977 |
| Lodestone graph on codes, codes only | 50 | 191 | – | – | – | – | – | 0.7857 |
| Lodestone graph on codes, re-ranked | 50 | 191 | 400 | 2,058 | 675 | – | – | 0.9239 |
| FAISS IVF-PQ, codes only | 10 | 20 | – | – | – | – | – | 0.2529 |
| FAISS IVF-PQ, re-ranked | 10 | 20 | 400 | – | – | – | – | 0.6199 |
| FAISS IVF-PQ, codes only | 20 | 30 | – | – | – | – | – | 0.4772 |
| FAISS IVF-PQ, re-ranked | 20 | 30 | 400 | 2,693 | – | – | – | 0.8913 |
| FAISS IVF-PQ, codes only | 50 | 60 | – | 916 | – | – | – | 0.8485 |
| FAISS IVF-PQ, re-ranked | 50 | 60 | 400 | 1,621 | 870 | 245 | – | 0.9764 |

### arXiv-1M (768-d)

| Method | Code bytes | Bytes a search reads, per vector | Full vectors for re-rank | QPS at 0.80 | at 0.90 | at 0.95 | at 0.99 | Best recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph, full vectors | – | 3,210 | – | 3,933 | 2,221 | 1,312 | 445 | 0.9940 |
| Lodestone graph on codes, codes only | 48 | 189 | – | – | – | – | – | 0.3363 |
| Lodestone graph on codes, re-ranked | 48 | 189 | 3,072 | 1,238 | 719 | – | – | 0.9369 |
| Lodestone graph on codes, codes only | 96 | 237 | – | – | – | – | – | 0.5575 |
| Lodestone graph on codes, re-ranked | 96 | 237 | 3,072 | 2,881 | 1,709 | 962 | – | 0.9897 |
| Lodestone graph on codes, codes only | 192 | 333 | – | – | – | – | – | 0.7626 |
| Lodestone graph on codes, re-ranked | 192 | 333 | 3,072 | 2,796 | 1,798 | 1,127 | 374 | 0.9937 |
| FAISS IVF-PQ, codes only | 48 | 69 | – | – | – | – | – | 0.4257 |
| FAISS IVF-PQ, re-ranked | 48 | 69 | 3,072 | 1,707 | – | – | – | 0.8141 |
| FAISS IVF-PQ, codes only | 96 | 117 | – | – | – | – | – | 0.6100 |
| FAISS IVF-PQ, re-ranked | 96 | 117 | 3,072 | 2,623 | 1,651 | 578 | – | 0.9653 |
| FAISS IVF-PQ, codes only | 192 | 213 | – | 211 | – | – | – | 0.8089 |
| FAISS IVF-PQ, re-ranked | 192 | 213 | 3,072 | 1,238 | 706 | 384 | 112 | 0.9977 |

## Reading the tables

- **Why codes don't speed up Lodestone's search.** With AVX-512, a full 128-dimensional distance is eight vector operations over consecutive memory. A 32-byte code needs 32 table lookups, which Lodestone does one at a time, without SIMD. The full-vector distance only becomes expensive at higher dimensions, and there the codes have to be longer too. Re-ranking then adds a full distance for every candidate in the beam.
- **Small codes need a wide beam.** On arXiv with 48-byte codes (16 dimensions per code byte), codes alone never get past recall 0.34, and re-ranking needs ef 384 to reach 0.90.
- **GloVe is hard for this graph, compressed or not.** With M = 16 the uncompressed graph stops at recall 0.925 at ef 512, so no compressed version of it can do much better. FAISS's inverted lists don't depend on a graph. A denser graph would raise the ceiling, but D-067 fixed M = 16 in advance.
- **FAISS holds one more table on SIFT.** For L2 it precomputes 4,096 × m × 256 floats to speed up its search: 67, 134 and 268 bytes a vector for 16, 32 and 64-byte codes at this size. The memory column follows D-067's definition and leaves that table out, which flatters FAISS on SIFT: with it, FAISS needs about 93, 176 and 343 bytes a vector there, against Lodestone's 157, 173 and 205. It isn't used for inner product, so GloVe and arXiv are unaffected.

## Limits

- **The full vectors were in memory during every re-ranked search.** Keeping them on disk is what would make the smaller index pay off, and that isn't built or measured here.
- **Lodestone's code distances use no SIMD.** Batched lookups could narrow or reverse the speed gap to the full vectors; that wasn't tried.
- **One graph setting and one IVF setting** (M = 16; 4,096 lists). Both libraries could be tuned further on each set.
- **FAISS's faster 4-bit "fast scan" codes weren't tested**, nor was its own HNSW with PQ.
- **Compressed search can't be combined with a metadata filter yet.**
- What compression costs in retrieval quality rather than recall is in [`results/e2e/`](../e2e/README.md).

## Files

- `run1/<dataset>.jsonl`: every setting measured. `run1/remeasure/` holds the settings measured again, which replace the originals.
- `run1/load.csv`: outside CPU load, sampled throughout.
- `run1/summary.json`: each method's best settings and the QPS at each recall level. The tables above come from it.
- Every setting is in the trial registry under study `pq`.

## Reproduce

In WSL2, with the environment of [`docs/PYTHON.md`](../../docs/PYTHON.md) and `uv sync --group bench`, on an idle laptop (about two hours):

```bash
scripts/pq_sweep.sh results/pq/run1
python -m lodestone.pq_bench record results/pq/run1
python -m lodestone.pq_bench report results/pq/run1
```
