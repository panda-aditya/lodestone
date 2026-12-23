"""Embed BEIR corpora and queries with bge-base-en-v1.5 (D-016, D-060).

Usage (in WSL2, with the ``ml`` dependency group)::

    python -m lodestone.embed beir scifact            # off-the-shelf model, tag "base"
    python -m lodestone.embed beir scifact --model PATH --tag ft-01

Writes ``$LODESTONE_DATA/beir/<name>/<tag>/``::

    corpus.fbin   one row per document, in corpus.jsonl order
    queries.fbin  one row per query id in queries.txt
    queries.txt   the query ids, one per line (every query in queries.jsonl)
    info.json     model, revision, settings, timing and SHA-256 of both .fbin files

How text is embedded, fixed before any result (D-060):

* Documents as ``title + " " + text``; queries prefixed with the model's retrieval
  instruction, as its model card recommends for short queries against passages and as
  its published BEIR numbers were measured.
* At most 512 tokens (the model's limit); longer texts are truncated.
* CLS pooling and unit length, from the model's own sentence-transformers config.
* fp16 on the GPU. Outputs are stored as float32. GPU kernels are not guaranteed to be
  bitwise repeatable, so the stored files, pinned by digest, are the inputs to every
  later step, not the act of embedding.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lodestone import beir
from lodestone.binfile import write_bin
from lodestone.manifest import data_dir, sha256_file

# transformers would otherwise fetch compiled "hub kernels" from Hugging Face when a
# model enters training mode: code downloaded at run time, outside the pinned manifest.
# PyTorch's own kernels are used instead.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

MODEL_DIR_NAME = "bge-base-en-v1.5"
MODEL_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512
F32 = npt.NDArray[np.float32]


def base_model_dir() -> Path:
    return data_dir() / "models" / MODEL_DIR_NAME


class Embedder:
    def __init__(self, model_dir: Path, *, batch_size: int = 128, fp16: bool = True):
        import torch
        from sentence_transformers import SentenceTransformer

        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device: embedding runs on the GPU")
        self.model = SentenceTransformer(str(model_dir), device="cuda", local_files_only=True)
        self.model.max_seq_length = MAX_TOKENS
        if fp16:
            self.model.half()
        self.batch_size = batch_size
        self.fp16 = fp16
        self.device_name = torch.cuda.get_device_name(0)
        self.versions = {
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
            "sentence_transformers": __import__("sentence_transformers").__version__,
            "transformers": __import__("transformers").__version__,
        }

    def encode(self, texts: Sequence[str], *, query: bool, progress: bool = False) -> F32:
        prefix = QUERY_INSTRUCTION if query else ""
        out = self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=progress,
        )
        return np.ascontiguousarray(out, dtype=np.float32)


def embed_beir(name: str, model_dir: Path, tag: str, batch_size: int) -> dict[str, Any]:
    data = beir.load(name)
    out = data_dir() / "beir" / name / tag
    out.mkdir(parents=True, exist_ok=True)
    emb = Embedder(model_dir, batch_size=batch_size)
    query_ids = sorted(data.queries)

    t0 = time.perf_counter()
    docs = emb.encode(data.doc_texts, query=False, progress=True)
    t_docs = time.perf_counter() - t0
    t0 = time.perf_counter()
    queries = emb.encode([data.queries[q] for q in query_ids], query=True)
    t_queries = time.perf_counter() - t0

    write_bin(out / "corpus.fbin", docs)
    write_bin(out / "queries.fbin", queries)
    (out / "queries.txt").write_text("\n".join(query_ids) + "\n", encoding="utf-8", newline="\n")
    info: dict[str, Any] = {
        "dataset": name,
        "tag": tag,
        "model_dir": str(model_dir),
        "base_model_revision": MODEL_REVISION,
        "query_instruction": QUERY_INSTRUCTION,
        "max_tokens": MAX_TOKENS,
        "fp16": emb.fp16,
        "batch_size": batch_size,
        "documents": len(data.doc_ids),
        "queries": len(query_ids),
        "dim": int(docs.shape[1]),
        "seconds_documents": round(t_docs, 1),
        "seconds_queries": round(t_queries, 1),
        "device": emb.device_name,
        "versions": emb.versions,
        "python": platform.python_version(),
        "sha256": {
            "corpus.fbin": sha256_file(out / "corpus.fbin"),
            "queries.fbin": sha256_file(out / "queries.fbin"),
        },
    }
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("beir", help="embed one BEIR dataset")
    b.add_argument("name", choices=beir.NAMES)
    b.add_argument("--model", type=Path, default=None, help="model folder (default: bge-base)")
    b.add_argument("--tag", default="base")
    b.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    model = args.model or base_model_dir()
    info = embed_beir(args.name, model, args.tag, args.batch_size)
    json.dump(info, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
