"""Download the ANN-benchmarks datasets and convert them to BigANN binary files.

Usage::

    uv run python -m lodestone.datasets list
    uv run python -m lodestone.datasets fetch sift-128-euclidean
    uv run python -m lodestone.datasets fetch glove-100-angular

Files go under ``$LODESTONE_DATA`` (default ``~/lodestone-data``, D-034)::

    raw/<name>.hdf5              the download, as published
    <name>/base.fbin             vectors to index ("train" in the HDF5 file)
    <name>/query.fbin            query vectors ("test")
    <name>/gt_annb.ibin          the 100 nearest neighbours ANN-benchmarks ships
    <name>/info.json             metric, sizes and source hash

Every download and every converted file is checked against SHA-256 digests in
``datasets/manifest.json``, which is committed. A dataset with no entry there is
refused unless ``--record`` is given, which records the digests of what was
downloaded; that is done once, by hand, and the result reviewed and committed.
Vectors are stored exactly as published: GloVe is not normalised here, because
the engine normalises for the cosine metric itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lodestone.binfile import read_bin, write_bin

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "datasets" / "manifest.json"
CHUNK = 1 << 20


@dataclass(frozen=True)
class AnnBenchmarksSet:
    name: str
    url: str
    metric: str  # "l2" or "cosine", as the engine names them


ANN_BENCHMARKS: dict[str, AnnBenchmarksSet] = {
    s.name: s
    for s in (
        AnnBenchmarksSet(
            "sift-128-euclidean", "http://ann-benchmarks.com/sift-128-euclidean.hdf5", "l2"
        ),
        AnnBenchmarksSet(
            "glove-100-angular", "http://ann-benchmarks.com/glove-100-angular.hdf5", "cosine"
        ),
    )
}

OUTPUTS = ("base.fbin", "query.fbin", "gt_annb.ibin")


class ManifestError(RuntimeError):
    """A file does not match the digest committed for it."""


def data_dir() -> Path:
    env = os.environ.get("LODESTONE_DATA")
    return Path(env) if env else Path.home() / "lodestone-data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    path = path or MANIFEST_PATH
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def save_manifest(manifest: dict[str, Any], path: Path | None = None) -> None:
    path = path or MANIFEST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def download(url: str, dest: Path) -> None:
    """Stream `url` to `dest` through a .part file, printing progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    # Some hosts refuse urllib's default user agent; send a plain client name.
    request = urllib.request.Request(url, headers={"User-Agent": "lodestone-datasets/0.1"})
    with urllib.request.urlopen(request) as response, part.open("wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        next_report = 0.1
        while chunk := response.read(CHUNK):
            out.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                print(f"  {dest.name}: {done / total:.0%} of {total / 1e6:.0f} MB", flush=True)
                next_report += 0.1
    os.replace(part, dest)


def convert(hdf5_path: Path, out_dir: Path, metric: str) -> dict[str, Any]:
    """Convert one ANN-benchmarks HDF5 file; returns the info written beside it."""
    import h5py  # dev dependency, needed only here

    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf5_path, "r") as f:
        base = np.asarray(f["train"], dtype="<f4")
        query = np.asarray(f["test"], dtype="<f4")
        neighbors = np.asarray(f["neighbors"])
    if neighbors.min() < 0 or neighbors.max() >= base.shape[0]:
        raise ManifestError(f"{hdf5_path}: neighbour ids outside [0, {base.shape[0]})")
    write_bin(out_dir / "base.fbin", base)
    write_bin(out_dir / "query.fbin", query)
    write_bin(out_dir / "gt_annb.ibin", neighbors.astype("<i4"))
    info = {
        "metric": metric,
        "base": list(base.shape),
        "query": list(query.shape),
        "gt_annb_k": int(neighbors.shape[1]),
        "source_sha256": sha256_file(hdf5_path),
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def _check(name: str, path: Path, expected: str | None, recorded: dict[str, str]) -> None:
    actual = sha256_file(path)
    if expected is None:
        recorded[path.name] = actual
    elif actual != expected:
        raise ManifestError(f"{name}: {path.name} has SHA-256 {actual}, manifest says {expected}")


def fetch(name: str, *, record: bool = False, root: Path | None = None) -> Path:
    """Download (if needed), verify and convert one dataset; returns its directory."""
    spec = ANN_BENCHMARKS[name]
    root = root or data_dir()
    manifest = load_manifest()
    entry: dict[str, Any] | None = manifest.get(name)
    if entry is None and not record:
        raise ManifestError(f"{name}: not in {MANIFEST_PATH.name}; run with --record once")

    raw = root / "raw" / f"{name}.hdf5"
    if not raw.exists():
        print(f"downloading {spec.url}", flush=True)
        download(spec.url, raw)
    recorded: dict[str, str] = {}
    _check(name, raw, entry["sha256"] if entry else None, recorded)

    out_dir = root / name
    print(f"converting {raw.name} -> {out_dir}", flush=True)
    convert(raw, out_dir, spec.metric)
    outputs: dict[str, str] = entry.get("outputs", {}) if entry else {}
    for output in OUTPUTS:
        _check(name, out_dir / output, outputs.get(output), recorded)

    if entry is None:
        manifest[name] = {
            "url": spec.url,
            "bytes": raw.stat().st_size,
            "sha256": recorded.pop(raw.name),
            "outputs": recorded,
        }
        save_manifest(manifest)
        print(f"recorded {name} in {MANIFEST_PATH}; review and commit it")
    for output in OUTPUTS:
        shape = read_bin(out_dir / output, mmap=True).shape
        print(f"  {output}: {shape[0]} x {shape[1]}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lodestone.datasets", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the known datasets")
    p_fetch = sub.add_parser("fetch", help="download, verify and convert a dataset")
    p_fetch.add_argument("name", choices=sorted(ANN_BENCHMARKS))
    p_fetch.add_argument(
        "--record", action="store_true", help="record digests for a dataset not yet in the manifest"
    )
    args = parser.parse_args(argv)
    if args.command == "list":
        manifest = load_manifest()
        for name, spec in ANN_BENCHMARKS.items():
            status = "pinned" if name in manifest else "not pinned"
            print(f"{name:24} {spec.metric:7} {status:11} {spec.url}")
        return 0
    try:
        fetch(args.name, record=args.record)
    except ManifestError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
