"""Fine-tune bge-base-en-v1.5 on SciFact and NFCorpus (D-017, D-020, D-064, D-065).

Usage (in WSL2, with the ``ml`` group, after ``lodestone.embed`` has embedded both
datasets with the base model)::

    python -m lodestone.finetune grid          # every run of the declared grid
    python -m lodestone.finetune run lr=2e-05,neg=1

The protocol is fixed in D-064 before the first run:

* **Splits.** Training queries are SciFact's train split minus a dev slice (the 20%
  of its train queries with the smallest BLAKE2b hash of the query id) and NFCorpus's
  train split. Checkpoints are judged on that SciFact dev slice and NFCorpus's own dev
  split, by exact search. Test splits are never read here.
* **Pairs.** A (query, relevant document) pair per judgment with relevance > 0. An
  NFCorpus query keeps at most 4 of its documents (smallest hash of the document id),
  since some have hundreds; each SciFact pair appears 4 times per epoch, so the two
  datasets weigh about the same.
* **Negatives.** In-batch negatives always (a batch holds one dataset, never the same
  query or document twice). With ``neg=1`` each pair also carries one mined hard
  negative: a document ranked 30 to 100 for the query by the base model, never one
  judged relevant to it, drawn with a seed.
* **Loss and optimiser.** Cached multiple-negatives ranking loss (contrastive, with
  gradient caching so a batch of 128 fits in 8 GB), scale 20; AdamW, weight decay 0.01,
  10% linear warm-up then linear decay; bf16 autocast; 256 tokens in training; seed 0.
* **Selection.** After each epoch both dev sets are scored; a run's score is the mean of
  the two dev nDCG@10. Every (run, epoch) is recorded in the registry (study
  ``ft-dev``) before it is compared. The best checkpoint over the whole grid is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lodestone import beir, metrics
from lodestone.binfile import read_bin
from lodestone.embed import MAX_TOKENS, QUERY_INSTRUCTION, base_model_dir
from lodestone.manifest import data_dir
from lodestone.registry import Registry, code_version

DATASETS = ("scifact", "nfcorpus")
SEED = 0
DEV_SHARE = 0.2
NF_MAX_POSITIVES = 4
SCIFACT_REPEAT = 4
NEG_RANKS = (30, 100)
BATCH = 128
MINI_BATCH = 32
EPOCHS = 3
TRAIN_TOKENS = 256
WARMUP = 0.1
WEIGHT_DECAY = 0.01
SCALE = 20.0
GRID = [{"lr": lr, "neg": neg} for neg in (0, 1) for lr in (1e-5, 2e-5, 5e-5)]


def h64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def run_name(cfg: dict[str, Any]) -> str:
    return f"lr={cfg['lr']:g},neg={cfg['neg']}"


def best_dir() -> Path:
    return data_dir() / "models" / "ft-best"


@dataclass
class Split:
    data: beir.Beir
    train: dict[str, dict[str, int]]
    dev: dict[str, dict[str, int]]


def splits() -> dict[str, Split]:
    out: dict[str, Split] = {}
    sci = beir.load("scifact")
    train = sci.qrels["train"]
    order = sorted(train, key=lambda q: (h64(q), q))
    n_dev = round(DEV_SHARE * len(order))
    dev_ids = set(order[:n_dev])
    out["scifact"] = Split(
        sci,
        {q: v for q, v in train.items() if q not in dev_ids},
        {q: v for q, v in train.items() if q in dev_ids},
    )
    nf = beir.load("nfcorpus")
    out["nfcorpus"] = Split(nf, nf.qrels["train"], nf.qrels["dev"])
    return out


def mined_negatives(name: str, split: Split) -> dict[str, list[str]]:
    """Base-model ranks 30-100 per training query, minus its judged-relevant documents."""
    from lodestone import _core

    folder = data_dir() / "beir" / name / "base"
    corpus = np.asarray(read_bin(folder / "corpus.fbin"), dtype=np.float32)
    qids_all = (folder / "queries.txt").read_text(encoding="utf-8").split()
    row = {q: i for i, q in enumerate(qids_all)}
    qids = [q for q in sorted(split.train) if q in row]
    queries = np.asarray(read_bin(folder / "queries.fbin"), dtype=np.float32)[
        [row[q] for q in qids]
    ]
    ids, _ = _core.exact_knn(corpus, queries, _core.Metric.COSINE, NEG_RANKS[1], 0)
    out: dict[str, list[str]] = {}
    for q, r in zip(qids, ids, strict=True):
        judged = {d for qrels in split.data.qrels.values() for d in qrels.get(q, {})}
        out[q] = [
            split.data.doc_ids[int(i)]
            for i in r[NEG_RANKS[0] - 1 :]
            if split.data.doc_ids[int(i)] not in judged
        ]
    return out


def training_pairs(sp: dict[str, Split]) -> dict[str, list[tuple[str, str]]]:
    pairs: dict[str, list[tuple[str, str]]] = {}
    for name, split in sp.items():
        rows: list[tuple[str, str]] = []
        for q in sorted(split.train):
            if q not in split.data.queries:
                continue
            docs = sorted(
                (d for d, r in split.train[q].items() if r > 0), key=lambda d: (h64(d), d)
            )
            if name == "nfcorpus":
                docs = docs[:NF_MAX_POSITIVES]
            rows.extend((q, d) for d in docs)
        if name == "scifact":
            rows = rows * SCIFACT_REPEAT
        pairs[name] = rows
    return pairs


def batches(
    pairs: dict[str, list[tuple[str, str]]], rng: random.Random
) -> list[tuple[str, list[tuple[str, str]]]]:
    """Single-dataset batches with no query or document twice; order shuffled."""
    out: list[tuple[str, list[tuple[str, str]]]] = []
    for name, rows in pairs.items():
        pending = rows[:]
        rng.shuffle(pending)
        while pending:
            batch: list[tuple[str, str]] = []
            seen: set[str] = set()
            rest: list[tuple[str, str]] = []
            for q, d in pending:
                if len(batch) < BATCH and q not in seen and d not in seen:
                    batch.append((q, d))
                    seen.update((q, d))
                else:
                    rest.append((q, d))
            if len(batch) < BATCH // 4 and out:
                break  # drop a small tail rather than train on a nearly empty batch
            out.append((name, batch))
            pending = rest
    rng.shuffle(out)
    return out


def dev_score(model: Any, sp: dict[str, Split]) -> dict[str, float]:
    import torch

    from lodestone import _core

    scores: dict[str, float] = {}
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16), torch.inference_mode():
        for name, split in sp.items():
            docs = model.encode(
                split.data.doc_texts,
                batch_size=128,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            qids = [q for q in metrics.scored_queries(split.dev) if q in split.data.queries]
            queries = model.encode(
                [QUERY_INSTRUCTION + split.data.queries[q] for q in qids],
                batch_size=128,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            ids, _ = _core.exact_knn(
                np.asarray(docs, dtype=np.float32),
                np.asarray(queries, dtype=np.float32),
                _core.Metric.COSINE,
                10,
                0,
            )
            ranks = {
                q: [split.data.doc_ids[int(i)] for i in r] for q, r in zip(qids, ids, strict=True)
            }
            _, nd = metrics.per_query(ranks, split.dev, "ndcg", 10)
            scores[f"{name}_dev_ndcg@10"] = float(nd.mean())
    scores["dev_mean"] = float(np.mean([scores[f"{n}_dev_ndcg@10"] for n in sp]))
    return scores


def to_device(value: Any) -> Any:
    """Tensors to the GPU; the tokenizer's other fields (such as text keys) as they are."""
    return value.to("cuda") if hasattr(value, "to") else value


def load_model(path: Path) -> Any:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(path), device="cuda", local_files_only=True)
    model.max_seq_length = MAX_TOKENS
    return model


def baseline(sp: dict[str, Split]) -> dict[str, float]:
    """Dev scores of the off-the-shelf model, recorded once, for comparison."""
    scores = dev_score(load_model(base_model_dir()), sp)
    reg = Registry()
    cfg = {"study": "ft-dev", "model": "bge-base-en-v1.5", "run": "base", "epoch": 0}
    if reg.latest_for(cfg) is None:
        reg.record_run("ft-dev-base", cfg, scores, code_version())
    return scores


def train(
    cfg: dict[str, Any], sp: dict[str, Split], negatives: dict[str, dict[str, list[str]]]
) -> list[dict[str, float]]:
    import torch
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = load_model(base_model_dir())
    model.max_seq_length = TRAIN_TOKENS
    loss_fn = CachedMultipleNegativesRankingLoss(model, scale=SCALE, mini_batch_size=MINI_BATCH)
    pairs = training_pairs(sp)
    epoch_batches = [batches(pairs, random.Random(SEED + e)) for e in range(EPOCHS)]
    total = sum(len(b) for b in epoch_batches)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    warm = max(1, round(WARMUP * total))

    def lr_at(step: int) -> float:
        return step / warm if step < warm else max(0.0, (total - step) / (total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    texts_of = {n: dict(zip(s.data.doc_ids, s.data.doc_texts, strict=True)) for n, s in sp.items()}
    reg = Registry()
    results: list[dict[str, float]] = []
    step = 0
    for epoch in range(EPOCHS):
        model.train()
        t0 = time.perf_counter()
        losses: list[float] = []
        for name, batch in epoch_batches[epoch]:
            qs = [QUERY_INSTRUCTION + sp[name].data.queries[q] for q, _ in batch]
            docs_of = texts_of[name]
            ds = [docs_of[d] for _, d in batch]
            columns = [qs, ds]
            if cfg["neg"]:
                negs = []
                for q, _ in batch:
                    # A query whose mined list is empty draws from the whole corpus.
                    pool = negatives[name].get(q) or sp[name].data.doc_ids
                    negs.append(docs_of[rng.choice(pool)])
                columns.append(negs)
            features = [
                {k: to_device(v) for k, v in model.tokenize(col).items()} for col in columns
            ]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(features, None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss.detach()))
        model.max_seq_length = MAX_TOKENS
        scores = dev_score(model, sp)
        model.max_seq_length = TRAIN_TOKENS
        scores.update(
            {
                "train_loss": float(np.mean(losses)),
                "train_seconds": round(time.perf_counter() - t0, 1),
                "batches": float(len(epoch_batches[epoch])),
            }
        )
        trial_cfg = {
            "study": "ft-dev",
            "model": "bge-base-en-v1.5",
            "run": run_name(cfg),
            "epoch": epoch + 1,
            "lr": cfg["lr"],
            "neg": cfg["neg"],
            "batch": BATCH,
            "train_tokens": TRAIN_TOKENS,
            "seed": SEED,
        }
        reg.record_run(f"ft-dev-{run_name(cfg)}-e{epoch + 1}", trial_cfg, scores, code_version())
        results.append(scores)
        print(json.dumps({"run": run_name(cfg), "epoch": epoch + 1, **scores}), flush=True)
        keep_if_best(model, cfg, epoch + 1, scores)
    del model
    torch.cuda.empty_cache()
    return results


def keep_if_best(model: Any, cfg: dict[str, Any], epoch: int, scores: dict[str, float]) -> None:
    """Save the checkpoint if it has the best dev mean so far; ties keep the earlier one."""
    path = best_dir()
    marker = path / "selection.json"
    if marker.exists():
        prev = json.loads(marker.read_text(encoding="utf-8"))
        if scores["dev_mean"] <= prev["dev_mean"]:
            return
    tmp = path.with_name("ft-best.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save(str(tmp))
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)
    marker.write_text(
        json.dumps({"run": run_name(cfg), "epoch": epoch, **cfg, **scores}, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("grid")
    r = sub.add_parser("run")
    r.add_argument("config", help="e.g. lr=2e-05,neg=1")
    args = parser.parse_args(argv)
    sp = splits()
    print(json.dumps({"base": baseline(sp)}), flush=True)
    negatives = {name: mined_negatives(name, split) for name, split in sp.items()}
    if args.command == "grid":
        configs = GRID
    else:
        kv = dict(item.split("=") for item in args.config.split(","))
        configs = [{"lr": float(kv["lr"]), "neg": int(kv["neg"])}]
    for cfg in configs:
        train(cfg, sp, negatives)
    sel = json.loads((best_dir() / "selection.json").read_text(encoding="utf-8"))
    print(json.dumps({"selected": sel}), flush=True)
    return 0 if math.isfinite(sel["dev_mean"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
