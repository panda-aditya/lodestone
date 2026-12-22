# Commits rewritten on 2026-12-22

Between 2026-12-21 and 2026-12-22, two registry tests wrote their throwaway git identity (`test`) into this repository's own configuration, and 25 commits were made under it. The tests are fixed. The commits were rebuilt with the right author, which gave them, and the four commits built on them, new ids.

Only the author and committer changed. Every commit's files, message and dates are the same as before, so a result recorded at an old id was produced by the code at the new one.

The registry is append-only, so its trials keep the ids they were recorded with: 631 of them name an old id. This table gives the new one. The old commits are kept under the tags `before-author-fix/site` and `before-author-fix/service`.

| Old id | New id | Trials naming the old id | Commit |
|---|---|---:|---|
| `10db033` | `c426d45` | 9 | Record the SciFact and NFCorpus baselines, and add the fine-tuning and end-to-end protocols (D-063 to D-066) |
| `9e14a10` | `d301c27` | – | Record the TREC-COVID baseline and keep transformers from fetching hub kernels |
| `6eeb5cc` | `a7f0264` | 1 | Move only tensors to the GPU in the training step |
| `aeb3346` | `94b0e4b` | – | Add product quantization inside the HNSW index, its bindings and the comparison with FAISS IVF-PQ (D-067) |
| `44fa6c2` | `6f9055c` | 48 | Leave the registry's own file out of the code version's dirty check (D-068) |
| `e8bfe29` | `75b64bc` | 25 | Add PQ to the end-to-end loop (D-069) and the fine-tune's test verdict |
| `031c980` | `b9363f0` | – | Record the base model's end-to-end loop under filters and PQ, and write up the BEIR baselines |
| `957a2a2` | `db77e25` | 16 | Pin a hash of trained codebooks and codes, identical on GCC and MSVC, and draft the end-to-end write-up |
| `912cf01` | `7f3b1d0` | – | Record the fine-tuning grid's dev trials |
| `b7366a6` | `6bb4a38` | – | Time slow PQ settings on fewer queries, score recall on all of them |
| `9aa8e1f` | `393d3de` | 67 | Add the arXiv set to the filter sweep and hold its vectors once |
| `c1aaf85` | `ad86de5` | 1 | Measure how much of TREC-COVID's change is unjudged documents |
| `12bb4ed` | `eb6f101` | 32 | Report the fine-tune's verdict: passes on SciFact, fails on NFCorpus, regresses on TREC-COVID |
| `3cddad1` | `243edc5` | – | Report the end-to-end loop for the fine-tuned model and add Phases 4 and 5 to the README |
| `c9a84f2` | `945bbe7` | – | Let one writer insert, reuse and repair HNSW nodes while searches run |
| `8daab91` | `0d1b936` | – | Add collections: updates and deletes during search, a write-ahead log and crash recovery |
| `0bdc495` | `9ce60fe` | – | Document collections and add their benchmark |
| `a296066` | `36a78f5` | – | Serve a collection over HTTP and JSON |
| `ba14bcd` | `06d644a` | 432 | Write the PQ comparison's summary as JSON beside its table |
| `5d433f6` | `6c2b85b` | – | Measure product quantization against FAISS IVF-PQ on SIFT, GloVe and arXiv |
| `edcab61` | `c720318` | – | Keep the registry tests from writing to the repository GIT_DIR names |
| `57c75da` | `e0587ea` | – | Merge branch 'phase6/pq' into phase8/service |
| `494c035` | `6adbe60` | – | Compile the engine to WebAssembly with bindings for a small filtered-search demo |
| `a045cb5` | `e710c91` | – | Export a small arXiv index for the browser and check WebAssembly answers against native ones |
| `1ec786c` | `ae4b6c3` | – | Add the report site: charts from the result files, the in-browser demo, figure checks and the Pages workflow |
| `4d93f4e` | `7c9db41` | – | Add the compression section and the arXiv filter panel, shown once their results exist |
| `27604e8` | `da2ee6a` | – | Add the demo's arXiv papers and index, and record the site's decisions |
| `c4648bc` | `2640c49` | – | Merge branch 'phase6/pq' into phase7/site |
| `578b737` | `017e6ae` | – | Show the compression results on the site and check them against the write-up |
