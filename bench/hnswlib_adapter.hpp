#pragma once

// A thin wrapper around hnswlib for the benchmark, so that only
// hnswlib_adapter.cpp includes hnswlib and is compiled with -march=native
// (D-040). The benchmark's own code and Lodestone stay portable.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "lodestone/filter.hpp"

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
    // The same, through hnswlib's filter callback: the traversal still visits
    // and scores every node, and only the result list checks `allow`.
    std::size_t search_filtered(const float* query, std::size_t k, const lodestone::AllowSet& allow,
                                std::uint32_t* ids) const;
    [[nodiscard]] std::size_t memory_bytes() const;
    // The stored vector of row `id`, as add_all was given it.
    [[nodiscard]] const float* vector(std::uint32_t id) const;
    // Reads one byte of every page the bottom layer and the vectors occupy.
    [[nodiscard]] std::uint64_t touch() const;
    void save(const std::filesystem::path& path) const;
    // Replaces the graph with one saved by save(); the space must match.
    void load(const std::filesystem::path& path, std::size_t capacity);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lodestone::bench
