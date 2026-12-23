"""Lays the demo's papers out on a grid for the report site's 3D field: one pin per paper.

Usage (in WSL2, after ``lodestone.demo`` has written the demo)::

    python -m lodestone.demo_map DEMO_DIR        # normally site/public/demo

t-SNE puts the papers on a plane so that similar ones are near each other, and the plane is
then cut into halves, over and over, until each paper has a cell of its own. The layout is
only for looking at: no search uses it. t-SNE is seeded, but its result can differ between
machines, so the file is committed and not rebuilt in CI.

``map.bin``, for COLS x ROWS cells row by row: the paper in each cell (uint16, little-endian);
that paper's cosine similarity to the first preset query (uint8, 255 = 1, negative = 0); and
whether it fails (0) or passes (1) the query's own category, or is one of the native engine's
results (2). The last two draw the field before the reader loads the index.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

COLS = 125
ROWS = 80
SEED = 0


def to_grid(xy: npt.NDArray[np.float64], cols: int, rows: int) -> npt.NDArray[np.int64]:
    """The point for each cell of a cols x rows grid, row by row, by repeated halving."""
    if len(xy) != cols * rows:
        raise ValueError(f"{len(xy)} points do not fill a {cols} x {rows} grid")
    grid = np.empty((rows, cols), dtype=np.int64)
    todo = [(np.arange(len(xy)), 0, 0, cols, rows)]
    while todo:
        ids, x, y, w, h = todo.pop()
        if w == 1 and h == 1:
            grid[y, x] = ids[0]
            continue
        axis = 0 if w >= h else 1
        # ties are broken by the paper's number, so the same points always give the same grid
        ordered = ids[np.lexsort((ids, xy[ids, axis]))]
        if axis == 0:
            half = w // 2
            todo.append((ordered[: half * h], x, y, half, h))
            todo.append((ordered[half * h :], x + half, y, w - half, h))
        else:
            half = h // 2
            todo.append((ordered[: half * w], x, y, w, half))
            todo.append((ordered[half * w :], x, y + half, w, h - half))
    return grid.ravel()


def layout(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    reduced = PCA(n_components=50, random_state=SEED).fit_transform(vectors)
    tsne = TSNE(n_components=2, perplexity=40, init="pca", random_state=SEED, n_jobs=8)
    return np.asarray(tsne.fit_transform(reduced), dtype=np.float64)


def build(folder: Path) -> dict[str, float]:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    n, dim = meta["papers"], meta["dim"]
    vectors = np.fromfile(folder / "vectors.bin", dtype=np.int8).reshape(n, dim)
    unit = vectors.astype(np.float32)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    query = np.fromfile(folder / "queries.bin", dtype=np.int8, count=dim).astype(np.float32)
    similarity = unit @ (query / np.linalg.norm(query))

    label = meta["queries"][0]["label"]
    offsets, labels = meta["offsets"], meta["labels"]
    state = np.array(
        [int(label in labels[offsets[i] : offsets[i + 1]]) for i in range(n)], dtype=np.uint8
    )
    (first,) = [
        c
        for c in expected["cases"]
        if c["q"] == 0 and c["label"] == label and c["range"] is None and c["plan"] == "auto"
    ]
    state[first["ids"]] = 2

    # mirrored, so that computer science, where the first query is, stands at the front
    grid = to_grid(layout(unit) * [1, -1], COLS, ROWS)
    shown = np.rint(np.clip(similarity, 0, 1) * 255).astype(np.uint8)
    (folder / "map.bin").write_bytes(
        grid.astype("<u2").tobytes() + shown[grid].tobytes() + state[grid].tobytes()
    )

    # how well the grid keeps neighbours together: the cells between a paper and its ten nearest
    cell = np.empty(n, dtype=np.int64)
    cell[grid] = np.arange(n)
    x, y = cell % COLS, cell // COLS
    sims = unit @ unit.T
    np.fill_diagonal(sims, -1)
    near = np.argpartition(-sims, 10, axis=1)[:, :10]
    apart = np.hypot(x[near] - x[:, None], y[near] - y[:, None])
    chance = np.random.default_rng(SEED).integers(0, n, near.shape)
    apart_chance = np.hypot(x[chance] - x[:, None], y[chance] - y[:, None])
    return {
        "median_cells_to_nearest": round(float(np.median(apart)), 2),
        "median_cells_to_random": round(float(np.median(apart_chance)), 2),
        "passing": int((state > 0).sum()),
        "similarity_median": round(float(np.median(similarity)), 3),
        "similarity_p99": round(float(np.quantile(similarity, 0.99)), 3),
        "similarity_max": round(float(similarity.max()), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.demo), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
