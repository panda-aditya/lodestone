# Lodestone

A vector search engine in C++20 with a Python retrieval layer. It is built to answer nearest-neighbour queries that carry a metadata filter, and to measure, against exact search, how much each approximation it makes costs in recall and in end-to-end retrieval quality.

## Status

Phase 1 of 8: repository, CI and the exact-search baseline. Nothing is benchmarked yet. The plan is in [`docs/PLAN.md`](docs/PLAN.md) and every decision behind it in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Build

Requires a C++20 compiler and CMake 3.20 or later. Configuring downloads GoogleTest, so the first configure needs network access.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

With sanitizers (GCC or Clang):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLODESTONE_SANITIZER=address   # ASan + UBSan
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DLODESTONE_SANITIZER=thread    # TSan
```

## Test

```bash
ctest --test-dir build --output-on-failure
```

On Windows with the Visual Studio generator, add `-C Release`.

The Python tools need Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy python && uv run pytest -q
```

CI runs four C++ builds on every push and pull request (GCC Release, GCC with AddressSanitizer and UndefinedBehaviorSanitizer, GCC with ThreadSanitizer, and MSVC) and the Python checks.

## Limits

- Nothing is implemented beyond the build and test setup yet.

## Licence

MIT. See [LICENSE](LICENSE).
