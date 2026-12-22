"""How much of TREC-COVID's change under the fine-tuned model is unjudged documents?

Usage (in WSL2, after ``lodestone.ft_verdict``)::

    python -m lodestone.judged

A diagnostic run after the verdict was read; it decides nothing. TREC-COVID's judgments
come from pooling the runs of other systems, and nDCG counts a document nobody judged as
irrelevant, so a model that returns different documents can lose points without returning
worse ones. This reports, for the base and the fine-tuned model, the share of the top 10
that has a judgment, and nDCG@10 over the ranking with unjudged documents removed (a
"condensed list"), compared by the paired bootstrap of the verdict. It applies only to
TREC-COVID: BEIR's SciFact and NFCorpus list relevant documents only.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from lodestone import beir, metrics
from lodestone.binfile import read_bin
from lodestone.ft_verdict import RESULTS
from lodestone.manifest import data_dir
from lodestone.registry import Registry, code_version
from lodestone.retrieval import DEPTH, SEED, SPLIT, rankings

NAME = "trec-covid"
K = 10


def analyse() -> dict[str, Any]:
    from lodestone import _core

    data = beir.load(NAME)
    qrels = data.qrels[SPLIT]
    shares: dict[str, float] = {}
    scores: dict[str, Any] = {}
    for tag in ("base", "ft"):
        folder = data_dir() / "beir" / NAME / tag
        corpus = np.asarray(read_bin(folder / "corpus.fbin"), dtype=np.float32)
        queries = np.asarray(read_bin(folder / "queries.fbin"), dtype=np.float32)
        listed = (folder / "queries.txt").read_text(encoding="utf-8").split()
        row_of = {q: i for i, q in enumerate(listed)}
        qids = [q for q in metrics.scored_queries(qrels) if q in row_of]
        ids, _ = _core.exact_knn(
            corpus, queries[[row_of[q] for q in qids]], _core.Metric.COSINE, DEPTH
        )
        ranking = rankings(ids, data.doc_ids, qids)
        shares[tag] = float(np.mean([[d in qrels[q] for d in ranking[q][:K]] for q in qids]))
        condensed = {q: [d for d in ranking[q] if d in qrels[q]] for q in qids}
        _, scores[tag] = metrics.per_query(condensed, qrels, "ndcg", K)
    return {
        "dataset": NAME,
        "judged@10": shares,
        "condensed_ndcg@10": metrics.paired_bootstrap(scores["base"], scores["ft"], seed=SEED),
        "code_version": code_version(),
    }


def main() -> int:
    result = analyse()
    gain = result["condensed_ndcg@10"]
    Registry().record_run(
        "ft-judged-trec-covid",
        {"study": "ft-judged", "dataset": NAME, "k": K, "role": "diagnostic, after the verdict"},
        {
            "judged@10_base": result["judged@10"]["base"],
            "judged@10_ft": result["judged@10"]["ft"],
            "condensed_ndcg@10_delta": gain["delta"],
            "ci_low": gain["ci_low"],
            "ci_high": gain["ci_high"],
        },
        result["code_version"],
    )
    (RESULTS / "judged.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
