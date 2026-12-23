"""Pinned digests of the Phase 4 downloads: BEIR zips, the embedding model, arXiv metadata.

``datasets/manifest-phase4.json`` maps each file's path under ``$LODESTONE_DATA`` to
its source URL (with the pinned revision) and SHA-256. Loading a file through
:func:`verified` checks the digest first, so every number traces to exact inputs.
Digests are recorded once, by hand, with ``python -m lodestone.manifest record``,
and the result is reviewed and committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "datasets" / "manifest-phase4.json"
CHUNK = 1 << 20

SOURCES = {
    "raw/beir": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets",
    "models/bge-base-en-v1.5": (
        "https://huggingface.co/BAAI/bge-base-en-v1.5/resolve/"
        "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
    ),
    "raw/arxiv": (
        "https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/resolve/"
        "c428226b689a0e17db2cd55265133b9eca15d97f/data"
    ),
}


class ManifestError(RuntimeError):
    pass


def data_dir() -> Path:
    env = os.environ.get("LODESTONE_DATA")
    return Path(env) if env else Path.home() / "lodestone-data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict[str, Any]:
    if not MANIFEST.exists():
        return {}
    data: dict[str, Any] = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return data


def key_for(path: Path) -> str:
    return path.resolve().relative_to(data_dir().resolve()).as_posix()


_checked: set[str] = set()


def verified(path: Path) -> Path:
    """`path`, after checking it against its pinned digest (once per process)."""
    key = key_for(path)
    if key in _checked:
        return path
    entry = load_manifest().get(key)
    if entry is None:
        raise ManifestError(f"{key} has no pinned digest in {MANIFEST.name}")
    actual = sha256_file(path)
    if actual != entry["sha256"]:
        raise ManifestError(f"{key}: SHA-256 {actual} differs from pinned {entry['sha256']}")
    _checked.add(key)
    return path


def record() -> int:
    """Pin every file under the known source folders."""
    root = data_dir()
    out: dict[str, Any] = {}
    for prefix, url in SOURCES.items():
        for p in sorted((root / prefix).rglob("*")):
            if p.is_file() and not p.name.endswith(".part"):
                rel = p.relative_to(root / prefix).as_posix()
                out[f"{prefix}/{rel}"] = {
                    "url": f"{url}/{rel}",
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
    MANIFEST.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"pinned {len(out)} files in {MANIFEST}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["record", "check"])
    args = parser.parse_args(argv)
    if args.command == "record":
        return record()
    bad = 0
    for key in load_manifest():
        try:
            verified(data_dir() / key)
        except (ManifestError, FileNotFoundError) as e:
            print(e)
            bad += 1
    print("ok" if bad == 0 else f"{bad} files failed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
