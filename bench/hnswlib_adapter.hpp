#pragma once

// A thin wrapper around hnswlib for the benchmark, so that only
// hnswlib_adapter.cpp includes hnswlib and is compiled with -march=native
// (D-040). The benchmark's own code and Lodestone stay portable.

#include <cstddef>
#include <cstdint>
#include <memory>

namespace lodestone::bench {

class HnswlibIndex {
public:
    // inner_product: hnswlib's InnerProductSpace (distance 1 - <a, b>), used on
    // normalised vectors for cosine, as hnswlib's Python package does.
    HnswlibIndex(std::size_t dim, bool inner_product, std::size_t capacity, std::size_t m,
                 std::size_t ef_construction, std::uint64_t seed);
    ~HnswlibIndex();
    HnswlibIndex(const HnswlibIndex&) = delete;
    HnswlibIndex& operator=(const HnswlibIndex&) = delete;

    // Adds rows 0..n-1 with labels 0..n-1, on `threads` threads, each taking
    // the next row from a shared counter (as hnswlib's Python add_items does).
    void add_all(const float* rows, std::size_t n, unsigned threads);
    void set_ef(std::size_t ef);
    // Writes up to k ids, closest first, and returns how many.
    std::size_t search(const float* query, std::size_t k, std::uint32_t* ids) const;
    [[nodiscard]] std::size_t memory_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lodestone::bench
