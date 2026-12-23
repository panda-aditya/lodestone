"""Load the BEIR datasets of D-018 from the zip files their authors publish (D-059).

The zips come from the BEIR authors' server, unchanged; their SHA-256 digests are
pinned in ``datasets/manifest-phase4.json`` and checked on every load. Each zip holds::

    <name>/corpus.jsonl      {"_id", "title", "text", ...} per document
    <name>/queries.jsonl     {"_id", "text", ...} per query
    <name>/qrels/<split>.tsv query-id, corpus-id, score (with a header line)

No BEIR package is used: the format is three small files, and reading them directly
avoids the package's dependencies (Elasticsearch clients, pytrec_eval's C build).

Document text is ``title + " " + text`` (stripped), as the MTEB evaluation of the
embedding model does, so results compare with published ones.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

from lodestone.manifest import data_dir, verified

NAMES = ("scifact", "nfcorpus", "trec-covid")


@dataclass(frozen=True)
class Beir:
    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, dict[str, int]]]  # split -> query -> doc -> relevance

    def split_queries(self, split: str) -> list[str]:
        """Query ids judged in `split` that have text, sorted."""
        return sorted(q for q in self.qrels[split] if q in self.queries)


def zip_path(name: str) -> Path:
    return data_dir() / "raw" / "beir" / f"{name}.zip"


def load(name: str, *, check: bool = True) -> Beir:
    if name not in NAMES:
        raise ValueError(f"unknown BEIR dataset {name!r}; expected one of {NAMES}")
    path = zip_path(name)
    if check:
        verified(path)
    with zipfile.ZipFile(path) as z:
        doc_ids: list[str] = []
        doc_texts: list[str] = []
        with z.open(f"{name}/corpus.jsonl") as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                row = json.loads(line)
                doc_ids.append(str(row["_id"]))
                doc_texts.append(f"{row.get('title') or ''} {row.get('text') or ''}".strip())
        queries: dict[str, str] = {}
        with z.open(f"{name}/queries.jsonl") as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                row = json.loads(line)
                queries[str(row["_id"])] = str(row["text"])
        qrels: dict[str, dict[str, dict[str, int]]] = {}
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) == 3 and parts[1] == "qrels" and parts[2].endswith(".tsv"):
                split = parts[2].removesuffix(".tsv")
                with z.open(info) as f:
                    reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t")
                    next(reader)  # header
                    table: dict[str, dict[str, int]] = {}
                    for row in reader:
                        if len(row) < 3:
                            continue
                        table.setdefault(row[0], {})[row[1]] = int(row[2])
                qrels[split] = table
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError(f"{name}: duplicate document ids in corpus.jsonl")
    return Beir(name, doc_ids, doc_texts, queries, qrels)
