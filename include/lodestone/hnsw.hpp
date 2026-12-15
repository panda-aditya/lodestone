#pragma once

// HNSW: a hierarchical navigable small-world graph (Malkov and Yashunin, 2016).
//
// Every vector is a node on level 0; a node also sits on levels 1..L, where L is
// drawn so that P(L >= l) = M^-l. Each level is a proximity graph. A search
// starts at the single node on the top level, walks greedily down to level 1,
// then runs a best-first search with a candidate list of size ef on level 0.
//
// Determinism (D-015): a build that inserts one vector at a time produces the
// same bytes on every machine and compiler. Three things make that so:
//   * distances come from Lodestone's kernels, which return identical bits
//     everywhere (distance.hpp);
//   * each node's level is drawn from (seed, id) with integer arithmetic only,
//     not from std::log, whose last bit may differ between C libraries;
//   * every heap and sort orders by (distance, id), a total order, so which of
//     two equal-distance nodes wins never depends on a library's heap layout.
// A build on several threads (add_all with threads > 1) inserts in whatever
// order the threads reach, so its graph differs from run to run; it is checked
// by recall, not by hash.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "lodestone/bin_io.hpp"
#include "lodestone/distance.hpp"
#include "lodestone/exact_search.hpp"

namespace lodestone {

struct HnswParams {
    // Links per node on levels 1 and up; level 0 allows 2 * M (as in hnswlib).
    std::uint32_t M = 16;
    // Candidate list size while inserting: larger builds a better graph, slower.
    std::uint32_t ef_construction = 200;
    // Seeds the level draw; the only source of randomness in a build.
    std::uint64_t seed = 0;

    friend bool operator==(const HnswParams&, const HnswParams&) = default;
};

// On-disk format version written by save(); load() refuses any other (D-038).
inline constexpr std::uint32_t kHnswFormatVersion = 1;

class HnswIndex {
public:
    // Room for `capacity` vectors of `dim` floats. Memory for all of them is
    // reserved up front, as hnswlib does, so nodes never move.
    HnswIndex(std::size_t dim, Metric metric, HnswParams params, std::size_t capacity);
    ~HnswIndex();
    HnswIndex(HnswIndex&&) noexcept;
    HnswIndex& operator=(HnswIndex&&) noexcept;
    HnswIndex(const HnswIndex&) = delete;
    HnswIndex& operator=(const HnswIndex&) = delete;

    // Inserts one vector and returns its id, which is its insertion number
    // (0, 1, 2, ...). For Metric::Cosine the stored copy is normalised.
    std::uint32_t add(std::span<const float> vector);

    // Inserts every row; row i gets id size() + i. threads == 1 is the
    // deterministic build; 0 means one thread per hardware thread.
    void add_all(const Matrix<float>& vectors, unsigned threads = 1);

    // The k nearest stored vectors found with a level-0 candidate list of
    // max(ef, k), closest first, ties by id. Safe to call from many threads at
    // once, but not while vectors are being added.
    [[nodiscard]] std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                               std::size_t ef) const;

    // The whole index as bytes in the format of kHnswFormatVersion, and back.
    [[nodiscard]] std::vector<std::byte> serialize() const;
    [[nodiscard]] static HnswIndex deserialize(std::span<const std::byte> bytes);
    void save(const std::filesystem::path& path) const;
    [[nodiscard]] static HnswIndex load(const std::filesystem::path& path);

    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] std::size_t dim() const noexcept;
    [[nodiscard]] Metric metric() const noexcept;
    [[nodiscard]] const HnswParams& params() const noexcept;
    // Highest level in the graph, or -1 when empty.
    [[nodiscard]] int max_level() const noexcept;
    [[nodiscard]] std::uint32_t entry_point() const noexcept;
    [[nodiscard]] int level(std::uint32_t id) const;
    // Node `id`'s links on `level` (which must be <= level(id)).
    [[nodiscard]] std::span<const std::uint32_t> links(std::uint32_t id, int level) const;
    // The stored vector (normalised for Metric::Cosine).
    [[nodiscard]] std::span<const float> vector(std::uint32_t id) const;
    // Bytes held for vectors and links, for the size column of the results.
    [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
    struct Impl;
    explicit HnswIndex(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lodestone
