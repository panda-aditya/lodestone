# Python bindings and the retrieval layer

The engine is a C++ library; Part B drives it from Python through a pybind11 module,
`lodestone._core` (D-057). This page shows how to build it and run the retrieval layer.

## Environment (WSL2)

The retrieval layer runs in WSL2 next to the data (D-058). The uv environment lives in the
WSL2 home directory, so it does not clash with a Windows `.venv` in the same checkout:

```sh
export UV_PROJECT_ENVIRONMENT=$HOME/lodestone-venv
uv sync --locked --group ml      # torch (CUDA 13.0 build), sentence-transformers, pyarrow
```

Without `--group ml` you get the engine's tools only, as CI does.

## Building the module in place

```sh
cmake -S . -B ~/lodestone-build/py -DLODESTONE_BUILD_PYTHON=ON \
  -DLODESTONE_BUILD_TESTS=OFF -DLODESTONE_BUILD_APPS=OFF \
  -Dpybind11_DIR="$(uv run python -m pybind11 --cmakedir)" \
  -DPython_EXECUTABLE="$(uv run python -c 'import sys; print(sys.executable)')" \
  -DLODESTONE_PYTHON_OUTPUT_DIR="$PWD/python/lodestone"
cmake --build ~/lodestone-build/py -j
uv run pytest python/tests/test_bindings.py
```

The module lands in `python/lodestone/` (git-ignored) and imports as `lodestone._core`.
`uv build --wheel` builds a wheel instead, through scikit-build-core.

## The API

```python
import numpy as np
from lodestone import _core

index = _core.HnswIndex(
    768, _core.Metric.COSINE, M=32, ef_construction=200, seed=0, capacity=len(vectors)
)
index.add(vectors)  # float32 (n, d); threads=1 is byte-identical
ids, dists = index.search(queries, k=10, ef=128)

attrs = _core.FilterIndex(label_offsets, labels, values)  # CSR labels, int64 values
ids, dists = index.search_filtered(queries, 10, 128, attrs, any_of=[3], range=(lo, hi))

ids, dists = _core.exact_knn(vectors, queries, _core.Metric.COSINE, k=100)
index.save("index.lodestone")
same = _core.HnswIndex.load("index.lodestone")

pq = _core.ProductQuantizer.train(index, m=96, seed=0)  # 96 bytes per vector
codes = _core.PqIndex(index, pq)                         # compact links + codes
ids, dists = codes.search(queries, k=10, ef=128, rerank=128)  # rerank=0: codes only
```

Ids come back as int64 with -1 where a filter left fewer than k matches; distances are
float32 (squared L2, negated inner product, or 1 - cosine similarity). The type stub
`python/lodestone/_core.pyi` lists every function.

## The retrieval layer

| Step | Command |
|---|---|
| Check the pinned downloads | `python -m lodestone.manifest check` |
| Embed a BEIR dataset | `python -m lodestone.embed beir scifact` |
| Retrieval through the engine against exact search | `python -m lodestone.retrieval run scifact` |
| Table of results | `python -m lodestone.retrieval report` |
| arXiv 1M: choose papers, embed, exact top-100, filter workloads | `python -m lodestone.arxiv prepare`, `embed`, `truth`, `workloads` |
| Fine-tune bge-base (the declared grid) | `python -m lodestone.finetune grid` |
| Embed with the selected checkpoint | `python -m lodestone.embed beir scifact --model $LODESTONE_DATA/models/ft-best --tag ft` |
| The fine-tune's verdict on the test splits | `python -m lodestone.ft_verdict` |
| Filters and PQ in the end-to-end loop | `python -m lodestone.e2e filtered trec-covid`, `e2e pq trec-covid`, `e2e report` |
| PQ against FAISS IVF-PQ (needs `uv sync --group bench`) | `scripts/pq_sweep.sh OUT_DIR`, then `python -m lodestone.pq_bench report OUT_DIR` |

Run them with `PYTHONPATH=python uv run ...` from the repository root.
