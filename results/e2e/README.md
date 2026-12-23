# The end-to-end loop: what the engine's approximations cost retrieval quality

Phase 4 measured one approximation, the HNSW graph, on BEIR ([`results/retrieval/`](../retrieval/README.md)). This page measures the other two the engine makes, filtered search and product quantization, the same way. For each, the question is how much nDCG@10 and recall@100 a person searching loses against exact search over the same embeddings. All intervals are 95% paired bootstrap intervals over queries (10,000 resamples, seed 0). Every setting is recorded in the trial registry before its result was read: studies `e2e-filtered-<tag>` and `e2e-pq-<tag>`.

## Filters (D-066)

**Setup.**

- For each selectivity s from 0.5 down to 0.01, a seeded random s of the corpus is allowed, the same set for every query.
- Relevance judgments are restricted to the allowed documents. Queries left with no relevant allowed document are dropped.
- Exact filtered search (brute force over the allowed documents) is the reference.
- Three plans run at ef 256 on the graph of D-061:
  - planner v2, with parameters fixed in D-066 before any BEIR measurement;
  - hnswlib's filtered walk, forced (the stock HNSW approach);
  - the neighbours-of-neighbours walk, forced.

**Result with bge-base.** TREC-COVID is the only corpus large enough for the question. SciFact (5,183 documents) and NFCorpus (3,633) send almost every filter to the exact scan, and every plan's difference there is 0. Two exceptions: the forced neighbours-of-neighbours walk loses 0.0044 on NFCorpus at 0.5, and its interval reaches zero.

| TREC-COVID, s | Allowed | Exact nDCG@10 | Planner v2 Δ [95% CI] | hnswlib walk Δ | Neighbours-of-neighbours walk Δ |
|---:|---:|---:|---|---|---|
| 0.5 | 85,666 | 0.7500 | +0.0000 [+0.0000, +0.0000] | +0.0000 | −0.0013 [−0.0034, +0.0002] |
| 0.2 | 34,266 | 0.6420 | −0.0026 [−0.0066, +0.0001] | +0.0000 | −0.0026 [−0.0066, +0.0001] |
| 0.1 | 17,133 | 0.5782 | −0.0003 [−0.0048, +0.0040] | +0.0000 | −0.0003 [−0.0048, +0.0040] |
| 0.05 | 8,567 | 0.5189 | −0.0027 [−0.0063, +0.0001] | +0.0000 | −0.0027 [−0.0063, +0.0001] |
| 0.02 | 3,427 | 0.4394 | +0.0000 [+0.0000, +0.0000] | +0.0000 | +0.0005 [−0.0027, +0.0045] |
| 0.01 | 1,713 | 0.3934 | +0.0000 [+0.0000, +0.0000] | +0.0000 | −0.0532 [−0.1032, −0.0102] |

- **The planner's cost is under 0.003 nDCG@10 at every selectivity, and every interval includes zero.**
- At 0.2, 0.1 and 0.05 the planner chose the neighbours-of-neighbours walk. Its ANN recall@100 there was 0.983–0.986, against 0.998–1.000 for hnswlib's walk, which is the same mid-selectivity weakness Phase 3's criterion 2 found.
- At 0.01 the planner scans the allowed documents exactly, and avoids the forced walk's loss of 0.053.
- **These filters are random, so they are not correlated with the query.** Phase 3 showed that this is the easy case for hnswlib's walk; correlated filters are where it fails, and BEIR has no real metadata to build them from. This loop therefore measures the planner's cost to retrieval quality, not its speed advantage.

## Product quantization (D-069)

**Setup.**

- The same graph is searched on PQ codes at ef 256, with m = 48, 96 and 192 one-byte sub-quantizers (16, 8 and 4 dimensions each).
- Two variants: codes only, and an exact re-rank of the whole beam of 256 candidates.
- "Bytes/doc searched" counts what a search keeps in memory: links, codes and codebooks. The full index keeps the 3,072 bytes of floats as well.

| Dataset | m | Bytes/doc searched | Codes only: ANN recall@100 | nDCG@10 Δ [95% CI] | With re-rank: ANN recall@100 | nDCG@10 Δ [95% CI] |
|---|---:|---:|---:|---|---:|---|
| SciFact | 48 | 468 | 0.679 | −0.0813 [−0.1051, −0.0584] | 0.928 | +0.0000 [+0.0000, +0.0000] |
| SciFact | 96 | 516 | 0.776 | −0.0217 [−0.0394, −0.0044] | 0.980 | +0.0000 [+0.0000, +0.0000] |
| SciFact | 192 | 612 | 0.881 | −0.0054 [−0.0145, +0.0030] | 0.998 | +0.0000 [+0.0000, +0.0000] |
| NFCorpus | 48 | 533 | 0.658 | −0.0317 [−0.0436, −0.0198] | 0.902 | −0.0020 [−0.0049, −0.0002] |
| NFCorpus | 96 | 581 | 0.765 | −0.0124 [−0.0206, −0.0042] | 0.969 | −0.0004 [−0.0012, +0.0005] |
| NFCorpus | 192 | 677 | 0.875 | −0.0087 [−0.0143, −0.0034] | 0.991 | −0.0015 [−0.0043, +0.0000] |
| TREC-COVID | 48 | 321 | 0.521 | −0.1154 [−0.1709, −0.0642] | 0.761 | +0.0000 [−0.0082, +0.0076] |
| TREC-COVID | 96 | 369 | 0.682 | −0.0353 [−0.0697, +0.0001] | 0.913 | +0.0000 [+0.0000, +0.0000] |
| TREC-COVID | 192 | 465 | 0.836 | +0.0053 [−0.0180, +0.0283] | 0.991 | +0.0000 [+0.0000, +0.0000] |

The full index takes 3,337 to 3,338 bytes per document. On the small corpora the codebooks (786 KB) add 150–220 bytes per document to the figures above; on TREC-COVID they add under 5.

- **Codes alone cost real quality.** On TREC-COVID, m = 48 (10× less memory searched) loses 0.115 nDCG@10, and m = 96 loses 0.035.
- **Re-ranking the beam recovers nearly all of it.** With the re-rank, the largest loss is 0.0020 (NFCorpus, m = 48), and the re-rank reads 256 full vectors per query.
- **Recall@100 is not fully recovered at m = 48.** TREC-COVID's ANN recall@100 stays at 0.76 with the re-rank: the walk on coarse codes never reaches a quarter of the true top 100. nDCG@10 doesn't notice, because the top 10 are found, but recall@100 drops from 0.1406 to 0.1314 (Δ −0.0093 [−0.0147, −0.0044]).

## The fine-tuned model

The same loop was run on the embeddings of the fine-tuned model ([`results/finetune/`](../finetune/README.md)), each compared with exact search over those same embeddings. The graph alone, at ef 256, changes nDCG@10 by +0.0000 on all three datasets, so Phase 4's criterion holds for this model too (`../retrieval/ft/`).

| TREC-COVID, s | Allowed | Exact nDCG@10 | Planner v2 Δ [95% CI] | hnswlib walk Δ | Neighbours-of-neighbours walk Δ |
|---:|---:|---:|---|---|---|
| 0.5 | 85,666 | 0.6813 | +0.0000 [+0.0000, +0.0000] | +0.0000 | +0.0000 [+0.0000, +0.0000] |
| 0.2 | 34,266 | 0.5913 | +0.0001 [+0.0000, +0.0002] | +0.0000 | +0.0001 [+0.0000, +0.0002] |
| 0.1 | 17,133 | 0.5060 | +0.0005 [+0.0000, +0.0016] | +0.0000 | +0.0005 [+0.0000, +0.0016] |
| 0.05 | 8,567 | 0.4226 | −0.0033 [−0.0086, +0.0000] | +0.0000 | −0.0033 [−0.0086, +0.0000] |
| 0.02 | 3,427 | 0.3972 | +0.0000 [+0.0000, +0.0000] | +0.0000 | −0.0054 [−0.0169, +0.0014] |
| 0.01 | 1,713 | 0.3708 | +0.0000 [+0.0000, +0.0000] | +0.0000 | −0.0678 [−0.1213, −0.0251] |

| Dataset | m | Bytes/doc searched | Codes only: ANN recall@100 | nDCG@10 Δ [95% CI] | With re-rank: ANN recall@100 | nDCG@10 Δ [95% CI] |
|---|---:|---:|---:|---|---:|---|
| SciFact | 48 | 468 | 0.770 | −0.0470 [−0.0677, −0.0278] | 0.976 | +0.0000 [+0.0000, +0.0000] |
| SciFact | 96 | 516 | 0.861 | −0.0164 [−0.0280, −0.0052] | 0.997 | +0.0000 [+0.0000, +0.0000] |
| SciFact | 192 | 612 | 0.928 | −0.0074 [−0.0162, +0.0009] | 1.000 | +0.0000 [+0.0000, +0.0000] |
| NFCorpus | 48 | 533 | 0.748 | −0.0335 [−0.0495, −0.0181] | 0.968 | −0.0002 [−0.0006, +0.0000] |
| NFCorpus | 96 | 581 | 0.843 | −0.0135 [−0.0241, −0.0043] | 0.995 | +0.0000 [+0.0000, +0.0000] |
| NFCorpus | 192 | 677 | 0.922 | −0.0011 [−0.0052, +0.0033] | 0.998 | −0.0003 [−0.0008, +0.0000] |
| TREC-COVID | 48 | 321 | 0.565 | −0.1002 [−0.1569, −0.0466] | 0.797 | +0.0019 [−0.0070, +0.0128] |
| TREC-COVID | 96 | 369 | 0.738 | −0.0194 [−0.0558, +0.0177] | 0.955 | +0.0000 [+0.0000, +0.0000] |
| TREC-COVID | 192 | 465 | 0.875 | +0.0058 [−0.0127, +0.0245] | 0.996 | +0.0000 [+0.0000, +0.0000] |

- **Filters.** On TREC-COVID the planner's largest change is −0.0033, at 0.05, and every interval includes zero. On SciFact and NFCorpus the planner changes nothing at any selectivity.
- **Compression.** Codes alone cost quality again, up to 0.100 at m = 48 on TREC-COVID, and the re-rank recovers it: the largest loss left is 0.0003. As with bge-base, TREC-COVID's recall@100 at m = 48 stays lower after the re-rank (Δ −0.0093 [−0.0153, −0.0041]).
- **These vectors compress a little better.** With codes alone, ANN recall@100 is higher than bge-base's in all nine settings, by 0.04 to 0.09. Why was not tested.
- **The choice of model matters more than the engine's approximations.** On TREC-COVID the fine-tuned model loses 0.069 nDCG@10 to bge-base; with a filter or re-ranked compression, no setting of the planner loses more than 0.0033 to exact search.

## Reproduce

```bash
python -m lodestone.e2e filtered trec-covid --tag base   # likewise scifact, nfcorpus
python -m lodestone.e2e pq trec-covid --tag base
python -m lodestone.e2e report --tag base
```

The fine-tuned model's results use `--tag ft`. Results: `<tag>/<dataset>-filtered.json` and `<tag>/<dataset>-pq.json`.
