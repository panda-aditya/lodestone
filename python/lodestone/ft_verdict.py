"""The fine-tune's verdict on the test splits, read once (D-021, D-024, D-064 step 6).

Usage (in WSL2, after ``lodestone.finetune grid`` has selected a checkpoint and
``lodestone.embed beir NAME --model $LODESTONE_DATA/models/ft-best --tag ft`` has
embedded each dataset with it)::

    python -m lodestone.ft_verdict

For each dataset, exact search over the base and the fine-tuned embeddings ranks the
test queries' top 100; nDCG@10 and recall@100 are compared per query by paired
bootstrap (10,000 resamples, seed 0). The fine-tune passes when the 95% interval of the
nDCG@10 gain lies above zero on SciFact and, separately, on NFCorpus (D-024).
TREC-COVID, unseen in training, is a regression check: a regression if its interval
lies entirely below zero. Each comparison is recorded in the registry before the
verdict is printed, and the verdict is reported whichever way it goes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from lodestone import beir, metrics
from lodestone.binfile import read_bin
from lodestone.manifest import data_dir
from lodestone.registry import Registry, code_version
from lodestone.retrieval import DEPTH, SEED, SPLIT, rankings

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results" / "finetune"
JUDGED = ("scifact", "nfcorpus")
REGRESSION_CHECK = ("trec-covid",)


def per_query(name: str, tag: str, data: Any) -> tuple[list[str], dict[str, Any]]:
    from lodestone import _core

    folder = data_dir() / "beir" / name / tag
    corpus = np.asarray(read_bin(folder / "corpus.fbin"), dtype=np.float32)
    queries = np.asarray(read_bin(folder / "queries.fbin"), dtype=np.float32)
    qids_all = (folder / "queries.txt").read_text(encoding="utf-8").split()
    row_of = {q: i for i, q in enumerate(qids_all)}
    qrels = data.qrels[SPLIT]
    qids = [q for q in metrics.scored_queries(qrels) if q in row_of]
    ids, _ = _core.exact_knn(corpus, queries[[row_of[q] for q in qids]], _core.Metric.COSINE, DEPTH)
    ranking = rankings(ids, data.doc_ids, qids)
    _, nd = metrics.per_query(ranking, qrels, "ndcg", 10)
    _, rc = metrics.per_query(ranking, qrels, "recall", DEPTH)
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    return qids, {"ndcg@10": nd, "recall@100": rc, "sha256": info["sha256"]["corpus.fbin"]}


def verdict() -> dict[str, Any]:
    selection = json.loads(
        (data_dir() / "models" / "ft-best" / "selection.json").read_text(encoding="utf-8")
    )
    reg = Registry()
    out: dict[str, Any] = {"selection": selection, "split": SPLIT, "datasets": {}}
    for name in JUDGED + REGRESSION_CHECK:
        data = beir.load(name)
        q_base, base = per_query(name, "base", data)
        q_ft, ft = per_query(name, "ft", data)
        assert q_base == q_ft, name
        row: dict[str, Any] = {"queries": len(q_base)}
        for metric in ("ndcg@10", "recall@100"):
            row[metric] = metrics.paired_bootstrap(base[metric], ft[metric], seed=SEED)
        nd = row["ndcg@10"]
        if name in JUDGED:
            row["pass"] = nd["ci_low"] > 0
        else:
            row["regression"] = nd["ci_high"] < 0
        reg.record_run(
            f"ft-test-{name}",
            {
                "study": "ft-test",
                "dataset": name,
                "split": SPLIT,
                "selected_run": selection["run"],
                "selected_epoch": selection["epoch"],
                "base_embeddings_sha256": base["sha256"],
                "ft_embeddings_sha256": ft["sha256"],
                "role": "judged" if name in JUDGED else "regression-check",
            },
            {
                "base_ndcg@10": nd["mean_a"],
                "ft_ndcg@10": nd["mean_b"],
                "delta_ndcg@10": nd["delta"],
                "ci_low": nd["ci_low"],
                "ci_high": nd["ci_high"],
                "delta_recall@100": row["recall@100"]["delta"],
            },
            code_version(),
        )
        out["datasets"][name] = row
    out["pass"] = all(out["datasets"][n]["pass"] for n in JUDGED)
    out["regression"] = any(out["datasets"][n]["regression"] for n in REGRESSION_CHECK)
    out["code_version"] = code_version()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "verdict.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return out


def table(v: dict[str, Any]) -> str:
    lines = [
        "| Dataset | Queries | bge-base nDCG@10 | Fine-tuned | Δ [95% CI] | Recall@100 Δ | Role |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for name, row in v["datasets"].items():
        nd, rc = row["ndcg@10"], row["recall@100"]
        role = (
            ("pass" if row["pass"] else "fail")
            if "pass" in row
            else ("regression" if row["regression"] else "no regression")
        )
        lines.append(
            f"| {name} | {row['queries']} | {nd['mean_a']:.4f} | {nd['mean_b']:.4f} | "
            f"{nd['delta']:+.4f} [{nd['ci_low']:+.4f}, {nd['ci_high']:+.4f}] | "
            f"{rc['delta']:+.4f} | {role} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="store_true", help="print the saved verdict's table")
    args = parser.parse_args(argv)
    if args.table:
        v = json.loads((RESULTS / "verdict.json").read_text(encoding="utf-8"))
    else:
        v = verdict()
    print(table(v))
    print(f"verdict: {'pass' if v['pass'] else 'fail'}; regression: {v['regression']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
