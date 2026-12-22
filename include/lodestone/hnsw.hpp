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
#include "lodestone/filter.hpp"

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

// The three ways a filtered search can run (docs/FILTERED_SEARCH.md 4.3, 4.4
// and 4.7).
enum class FilterPlan : std::uint8_t {
    Auto,      // the planner chooses, from the rule in FilterSearchParams
    Exact,     // compare every passing vector
    Traverse,  // walk only passing nodes on level 0 (ACORN-1 style)
    Navigate,  // walk every node, keep only passing ones (hnswlib's callback)
};

// How a filtered search runs (docs/FILTERED_SEARCH.md section 4).
//
// With FilterPlan::Auto the planner first counts the passing vectors, c:
//   1. c <= exact_threshold: exact scan.
//   2. Otherwise, if the probe is on (probe_limit > 0 or navigate_rate <= 1),
//      it descends to level 0 and estimates the local pass rate r near the
//      query (probe() below). c * r <= probe_limit: exact scan, because few
//      vectors pass near the query and the graph would have to search far.
//   3. r >= navigate_rate: navigate, because most nodes near the query pass.
//   4. Otherwise: traverse.
// The defaults turn the probe off, which is the planner of D-051.
struct FilterSearchParams {
    // T: when at most this many vectors pass, scan them exactly instead of
    // searching the graph. 0 never decides on the count alone; SIZE_MAX
    // always scans.
    std::size_t exact_threshold = 0;
    // K: scan exactly when passing count times local pass rate is at most K.
    // 0 never does.
    double probe_limit = 0.0;
    // tau: navigate when the local pass rate is at least tau. Above 1 never does.
    double navigate_rate = 2.0;
    // Skips the planner and runs one plan; for the benchmark's ablations.
    FilterPlan force = FilterPlan::Auto;
    // Traverse only. 1: a visited node's passing neighbours only. 2: while
    // fewer than max_neighbors passing neighbours are found, also the passing
    // neighbours of its failing neighbours (ACORN-1's two-hop expansion).
    int expansion = 2;
    // Traverse only. Passing neighbours taken per visited node; 0 means the
    // level-0 degree, 2M.
    std::size_t max_neighbors = 0;
};

// What the probe saw: `passing` of the `seen` level-0 link slots it read
// pointed at passing ids (a node reached twice counts twice).
struct FilterProbe {
    std::size_t passing = 0;
    std::size_t seen = 0;
    // The local pass rate, smoothed so it is never 0 or 1: (passing + 1) / (seen + 2).
    [[nodiscard]] double rate() const noexcept {
        return (static_cast<double>(passing) + 1.0) / (static_cast<double>(seen) + 2.0);
    }
};

// Counters from one filtered search, for the write-ups.
struct FilterSearchStats {
    FilterPlan plan = FilterPlan::Auto;  // the plan that ran
    bool exact = false;             // the plan was the exact scan
    bool probed = false;            // the planner ran the probe
    FilterProbe probe{};            // what it saw, if it ran
    std::size_t passing = 0;        // vectors allowed by the filter
    std::size_t distances = 0;      // distance computations on level 0 or in the exact scan
    std::size_t expanded = 0;       // level-0 nodes expanded
    std::size_t reseeds = 0;        // restarts from random passing ids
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

    // The k nearest stored vectors among the ids in `allow` (whose size must be
    // size()), closest first, ties by id; fewer than k if fewer pass. The upper
    // levels are walked without the filter; on level 0 only passing nodes have
    // their distances computed or enter the candidate list. The exact scan
    // returns the true answer. Thread-safety as for the unfiltered search.
    [[nodiscard]] std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                               std::size_t ef, const AllowSet& allow,
                                               const FilterSearchParams& params = {},
                                               FilterSearchStats* stats = nullptr) const;
    // The same, building the allow set from `filter` first.
    [[nodiscard]] std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                               std::size_t ef, const Filter& filter,
                                               const FilterIndex& attributes,
                                               const FilterSearchParams& params = {},
                                               FilterSearchStats* stats = nullptr) const;
    // The planner's probe on its own: the unfiltered descent to level 0, then
    // the level-0 links of the entry node and of its first kProbeFanout
    // neighbours, checked against `allow`. No distances beyond the descent.
    [[nodiscard]] FilterProbe probe(std::span<const float> query, const AllowSet& allow) const;
    static constexpr std::size_t kProbeFanout = 8;

    // --- Changing the index while it is searched (Collection, D-073) ---
    //
    // One thread at a time may call the four functions below that change the
    // graph; search_shared may run on any number of threads meanwhile and never
    // waits. Allow sets cover capacity() ids, not size(), which is changing.
    // Inserting through add_shared alone builds the same graph as add().

    std::uint32_t add_shared(std::span<const float> vector);
    // Puts a new vector into a released slot. No running search may still be
    // able to reach the slot.
    void reuse_shared(std::uint32_t id, std::span<const float> vector);
    // Relinks every node in `live` that links to one in `dead`, so that no
    // search starting afterwards reaches a dead node. Links are found locally,
    // through the dead nodes' own links.
    void repair_shared(const AllowSet& live, const AllowSet& dead);
    // Drops the links of a node that nothing links to any more.
    void release(std::uint32_t id);
    [[nodiscard]] std::vector<Neighbor> search_shared(std::span<const float> query, std::size_t k,
                                                      std::size_t ef, const AllowSet& allow,
                                                      const FilterSearchParams& params = {},
                                                      FilterSearchStats* stats = nullptr) const;

    // A copy of the vector stored for `id`, which must not be a released slot.
    [[nodiscard]] std::vector<float> vector_shared(std::uint32_t id) const;

    // The whole index as bytes in the format of kHnswFormatVersion, and back.
    [[nodiscard]] std::vector<std::byte> serialize() const;
    // The loaded index has room for max(size, capacity) vectors.
    [[nodiscard]] static HnswIndex deserialize(std::span<const std::byte> bytes, std::size_t capacity = 0);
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
