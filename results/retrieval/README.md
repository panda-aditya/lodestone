# Retrieval quality through the engine (Phase 4)

What the HNSW graph's approximation costs a person searching, measured on three BEIR test sets with off-the-shelf `bge-base-en-v1.5` embeddings (D-058 to D-061).

## Protocol (fixed before measurement: D-061)

- **Embeddings.** `BAAI/bge-base-en-v1.5` at commit a5beb1e, run locally in fp16 on the RTX 4060: CLS pooling, unit length, 512 tokens, the model's query instruction on queries only (D-060). The stored `.fbin` files are what is measured; their SHA-256 digests are in each result file.
- **Metrics.** nDCG@10 and recall@100 as trec_eval defines them, over test queries with at least one relevant document (D-059).
- **Exact.** Brute-force cosine top 100 (`exact_knn`).
- **Engine.** HNSW with M = 32, efConstruction = 200, seed 0, single-threaded build; ef swept from 100 to 512. ANN recall@100 is the overlap of the engine's top 100 with the exact top 100.
- **Criterion.** At ef = 256 the mean difference (engine minus exact) is within ±0.005 for both nDCG@10 and recall@100 on each dataset. The intervals are 95% paired bootstrap intervals over queries (10,000 resamples, seed 0).

## Result: passed on all three

| Dataset | Documents | Test queries | Exact nDCG@10 | Exact recall@100 | ANN recall@100 at ef 256 | nDCG@10 Δ [95% CI] | Recall@100 Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---|---|
| SciFact | 5,183 | 300 | 0.7416 | 0.9667 | 0.9988 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| NFCorpus | 3,633 | 323 | 0.3742 | 0.3368 | 0.9920 | −0.0016 [−0.0043, +0.0000] | −0.0018 [−0.0053, +0.0002] |
| TREC-COVID | 171,332 | 50 | 0.7794 | 0.1406 | 0.9950 | +0.0000 [+0.0000, +0.0000] | +0.0003 [−0.0001, +0.0006] |

**The baseline matches the published one.** Anserini's regression for the same model, with flat (exact) search, reports nDCG@10 0.7408 on SciFact, 0.3735 on NFCorpus and 0.7815 on TREC-COVID, and recall@100 0.9667, 0.3368 and 0.1406. Lodestone's exact numbers differ from these by 0.0007 to 0.0021 in nDCG@10 and by under 0.0001 in recall@100. Lodestone embeds with PyTorch in fp16 and Anserini runs an ONNX export, so small differences are expected.

**The sweep.** Across ef 100 to 512 the largest nDCG@10 difference from exact search is −0.0020 (NFCorpus, ef 160). At ef 100, ANN recall@100 is 0.94 to 0.98 and nDCG@10 moves by at most 0.0018. A missed neighbour at rank 60 to 100 rarely changes the top 10. On TREC-COVID at ef 100 the engine scores 0.0008 above exact search: a different document in some query's top 10 happened to be judged relevant. This is noise around zero, not a gain.

Per-ef numbers are in `base/<dataset>.json` (`settings`), and every setting is in the trial registry under study `beir-base`.

## Reproduce

In WSL2, with the environment of [`docs/PYTHON.md`](../../docs/PYTHON.md):

```bash
python -m lodestone.manifest check                     # downloads match datasets/manifest-phase4.json
python -m lodestone.embed beir scifact                 # likewise nfcorpus, trec-covid (GPU)
python -m lodestone.retrieval run scifact --threads 4  # likewise nfcorpus, trec-covid
python -m lodestone.retrieval report --tag base
```

Embedding takes 28 s for SciFact, 21 s for NFCorpus and 12 minutes for TREC-COVID on the RTX 4060 laptop GPU. The single-threaded graph build takes 1.6 s, 0.8 s and 212 s.
