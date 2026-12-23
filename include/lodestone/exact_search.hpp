#pragma once

// Exact k-nearest-neighbour search by brute force: the ground-truth oracle for
// every recall figure Lodestone reports.
//
// Results are deterministic. Distances come from the canonical kernels
// (distance.hpp), so they are the same on every machine, and equal distances
// are ordered by the smaller id, so the answer does not depend on scan order or
// on how many threads split the work.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lodestone/bin_io.hpp"
#include "lodestone/distance.hpp"

namespace lodestone {

struct Neighbor {
    float distance;
    std::uint32_t id;

    // Closer first; equal distances by smaller id.
    friend bool operator<(const Neighbor& a, const Neighbor& b) noexcept {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    }
    friend bool operator==(const Neighbor&, const Neighbor&) = default;
};

// k neighbours for each of `queries` rows, closest first: query q's list is
// neighbors[q * k, (q + 1) * k). If the base has fewer than k rows, k is the
// base size.
struct KnnResult {
    std::size_t queries = 0;
    std::size_t k = 0;
    std::vector<Neighbor> neighbors;

    [[nodiscard]] const Neighbor* row(std::size_t q) const noexcept { return neighbors.data() + q * k; }
};

// Normalises every row in place when the metric is cosine; does nothing for
// the other metrics. Base and query vectors both go through it before search.
void prepare_for_metric(Metric metric, Matrix<float>& vectors) noexcept;

// Scans every base row for every query. `threads` = 0 uses all hardware
// threads. Base and queries must have the same dimension (std::invalid_argument
// otherwise) and must already be prepared for the metric.
[[nodiscard]] KnnResult exact_knn(const Matrix<float>& base, const Matrix<float>& queries,
                                  Metric metric, std::size_t k, unsigned threads = 0);

}  // namespace lodestone
