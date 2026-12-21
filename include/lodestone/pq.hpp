// Product quantization inside the HNSW index (D-028, D-067).
//
// A vector of dimension d is cut into m sub-vectors of d/m dimensions; each
// sub-vector is replaced by the id (one byte) of its nearest centroid in that
// subspace's codebook of 256 centroids. A 768-d float vector (3,072 bytes)
// becomes m bytes. Distances from a full-precision query to a coded vector are
// computed asymmetrically (ADC): for each query, a table of m x 256 partial
// distances is filled once, after which each distance is m table lookups.
//
// The graph is the ordinary HNSW graph, built on full vectors. Search walks it
// with ADC distances over the codes, then re-ranks the best candidates with
// exact distances to their full vectors, which are touched only for those few
// candidates (PqIndex below).
//
// Training is deterministic: a seeded sample, seeded initial centroids, a fixed
// number of Lloyd iterations, sums in a fixed order, and ties broken by id. The
// codebooks, and so the codes, are the same for any thread count.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "lodestone/bin_io.hpp"
#include "lodestone/distance.hpp"
#include "lodestone/exact_search.hpp"
#include "lodestone/hnsw.hpp"

namespace lodestone {

struct PqParams {
    std::uint32_t m = 16;               // number of sub-quantizers; must divide the dimension
    std::uint32_t iterations = 25;      // Lloyd iterations per subspace
    std::uint32_t train_size = 100000;  // vectors sampled for training (all if fewer)
    std::uint64_t seed = 0;
};

class ProductQuantizer {
public:
    static constexpr std::size_t kCentroids = 256;

    // Trains on the index's stored vectors, which are already prepared for its
    // metric (unit length for cosine), so codes and queries agree.
    static ProductQuantizer train(const HnswIndex& index, PqParams params, unsigned threads = 0);
    // Trains on explicit vectors (already prepared for the metric).
    static ProductQuantizer train(const Matrix<float>& vectors, Metric metric, PqParams params,
                                  unsigned threads = 0);

    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] std::size_t m() const noexcept { return m_; }
    [[nodiscard]] std::size_t dsub() const noexcept { return dsub_; }
    [[nodiscard]] Metric metric() const noexcept { return metric_; }
    [[nodiscard]] const std::vector<float>& centroids() const noexcept { return centroids_; }

    void encode(const float* x, std::uint8_t* code) const;
    // Codes for every vector of the index, row-major (size() x m).
    [[nodiscard]] std::vector<std::uint8_t> encode(const HnswIndex& index, unsigned threads = 0) const;
    void decode(const std::uint8_t* code, float* out) const;

    // Fills table (m x 256) for a query already prepared for the metric. For L2
    // an entry is the squared distance of a sub-vector to a centroid; for inner
    // product and cosine it is the negated partial inner product.
    void table(const float* query, float* table) const;
    // The ADC distance, in the same units as the engine's exact distance.
    [[nodiscard]] float adc(const float* table, const std::uint8_t* code) const noexcept;

    [[nodiscard]] std::vector<std::byte> serialize() const;
    [[nodiscard]] static ProductQuantizer deserialize(std::span<const std::byte> bytes);

private:
    ProductQuantizer(std::size_t dim, std::size_t m, Metric metric);
    std::size_t dim_ = 0;
    std::size_t m_ = 0;
    std::size_t dsub_ = 0;
    Metric metric_ = Metric::L2;
    std::vector<float> centroids_;  // m x 256 x dsub
};

struct PqSearchStats {
    std::size_t adc = 0;    // ADC distance computations
    std::size_t exact = 0;  // exact distances in the re-rank
};

// The HNSW graph re-laid for search on codes. Links and codes sit in their own
// compact arrays; the full vectors sit apart in a re-rank store that a search
// reads only for its `rerank` best candidates, so they could live on disk.
// (HnswIndex itself keeps each vector next to its links, which is right for
// full-precision search but would keep every float resident here.)
class PqIndex {
public:
    // Copies the graph and the vectors of `index` and encodes them with `pq`.
    PqIndex(const HnswIndex& index, ProductQuantizer pq, unsigned threads = 0);

    // The k nearest by exact distance among the best `rerank` candidates of an
    // ADC walk with beam width ef (rerank is raised to k and capped at ef).
    // rerank = 0 returns the top k by ADC distance and reads no full vector.
    [[nodiscard]] std::vector<Neighbor> search(std::span<const float> query, std::size_t k,
                                               std::size_t ef, std::size_t rerank,
                                               PqSearchStats* stats = nullptr) const;

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] const ProductQuantizer& quantizer() const noexcept { return pq_; }
    [[nodiscard]] std::span<const std::uint8_t> codes() const noexcept { return codes_; }

    // Bytes a search keeps in memory: links, codes and codebooks.
    [[nodiscard]] std::size_t search_bytes() const noexcept;
    // Bytes of the re-rank store (the full vectors).
    [[nodiscard]] std::size_t rerank_bytes() const noexcept { return full_.size() * sizeof(float); }

private:
    ProductQuantizer pq_;
    Metric metric_;
    std::size_t n_ = 0;
    std::size_t dim_ = 0;
    std::uint32_t m0_ = 0;  // level-0 link slots per node
    std::uint32_t M_ = 0;   // upper-level link slots per node
    std::uint32_t entry_ = 0;
    int max_level_ = -1;
    std::vector<std::uint32_t> links0_;               // n x (1 + m0): [count][links]
    std::vector<std::uint32_t> upper_offset_;         // n + 1 offsets into upper_
    std::vector<std::uint32_t> upper_;                // per node, per level >= 1: [count][M links]
    std::vector<std::uint8_t> codes_;                 // n x m
    std::vector<float> full_;                         // n x dim, prepared for the metric

    [[nodiscard]] std::span<const std::uint32_t> links(std::uint32_t id, int level) const noexcept;
};

}  // namespace lodestone
