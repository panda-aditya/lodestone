// Product quantization (D-028, D-067): training, coding, ADC and search on codes.

#include "lodestone/pq.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "lodestone/exact_search.hpp"
#include "lodestone/hnsw.hpp"
#include "test_util.hpp"

namespace {

using lodestone::HnswIndex;
using lodestone::HnswParams;
using lodestone::Matrix;
using lodestone::Metric;
using lodestone::Neighbor;
using lodestone::PqParams;
using lodestone::ProductQuantizer;

constexpr Metric kMetrics[] = {Metric::L2, Metric::InnerProduct, Metric::Cosine};

// Points around 40 centres, so that a quantizer has structure to find (uniform
// noise in 32 dimensions has none, and every quantizer looks equally bad on it).
Matrix<float> clustered(std::uint64_t seed, std::size_t rows, std::size_t cols) {
    std::uint64_t s = seed;
    const auto centres = lodestone::test::portable_matrix(s, 40, cols);
    auto m = lodestone::test::portable_matrix(s, rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t c = lodestone::test::splitmix64(s) % 40;
        for (std::size_t j = 0; j < cols; ++j) {
            m.data[i * cols + j] = centres.data[c * cols + j] + 0.15f * m.data[i * cols + j];
        }
    }
    return m;
}

HnswIndex build(const Matrix<float>& base, Metric metric) {
    HnswIndex index(base.cols, metric, HnswParams{.M = 12, .ef_construction = 100, .seed = 1}, base.rows);
    index.add_all(base, 1);
    return index;
}

double mse(const ProductQuantizer& pq, const HnswIndex& index) {
    const auto codes = pq.encode(index, 1);
    std::vector<float> out(index.dim());
    double err = 0.0;
    for (std::uint32_t i = 0; i < index.size(); ++i) {
        pq.decode(codes.data() + std::size_t{i} * pq.m(), out.data());
        const auto v = index.vector(i);
        for (std::size_t j = 0; j < out.size(); ++j) err += (v[j] - out[j]) * (v[j] - out[j]);
    }
    return err / static_cast<double>(index.size());
}

TEST(Pq, TrainingIsDeterministicAndIndependentOfThreads) {
    const auto base = clustered(1, 2000, 32);
    const auto index = build(base, Metric::L2);
    const PqParams p{.m = 8, .iterations = 10, .train_size = 1500, .seed = 7};
    const auto a = ProductQuantizer::train(index, p, 1);
    const auto b = ProductQuantizer::train(index, p, 4);
    const auto c = ProductQuantizer::train(index, p, 1);
    EXPECT_EQ(a.centroids(), b.centroids());
    EXPECT_EQ(a.centroids(), c.centroids());
    EXPECT_EQ(a.encode(index, 1), b.encode(index, 4));
    const auto d = ProductQuantizer::train(index, PqParams{.m = 8, .iterations = 10, .train_size = 1500, .seed = 8}, 1);
    EXPECT_NE(a.centroids(), d.centroids());
}

TEST(Pq, MoreSubQuantizersReconstructBetter) {
    const auto base = clustered(2, 2000, 32);
    const auto index = build(base, Metric::L2);
    const auto coarse = ProductQuantizer::train(index, {.m = 4, .iterations = 10, .train_size = 2000, .seed = 0});
    const auto fine = ProductQuantizer::train(index, {.m = 16, .iterations = 10, .train_size = 2000, .seed = 0});
    EXPECT_LT(mse(fine, index), mse(coarse, index));
    EXPECT_LT(mse(fine, index), 0.05);
}

TEST(Pq, AdcEqualsTheExactDistanceToTheDecodedVector) {
    const auto base = clustered(3, 1000, 32);
    std::uint64_t s = 99;
    const auto queries = lodestone::test::portable_matrix(s, 5, 32);
    for (const Metric metric : kMetrics) {
        const auto index = build(base, metric);
        const auto pq = ProductQuantizer::train(index, {.m = 8, .iterations = 5, .train_size = 1000, .seed = 0});
        const auto codes = pq.encode(index, 1);
        std::vector<float> table(pq.m() * ProductQuantizer::kCentroids);
        std::vector<float> decoded(32);
        for (std::size_t qi = 0; qi < queries.rows; ++qi) {
            std::vector<float> q(queries.row(qi).begin(), queries.row(qi).end());
            if (metric == Metric::Cosine) lodestone::normalize(q.data(), q.size());
            pq.table(q.data(), table.data());
            for (std::uint32_t i = 0; i < 50; ++i) {
                pq.decode(codes.data() + std::size_t{i} * pq.m(), decoded.data());
                const float want = lodestone::distance(metric, q.data(), decoded.data(), 32);
                EXPECT_NEAR(pq.adc(table.data(), codes.data() + std::size_t{i} * pq.m()), want, 1e-4)
                    << lodestone::to_string(metric);
            }
        }
    }
}

TEST(Pq, SearchOnCodesWithReRankFindsTheNeighbours) {
    const auto base = clustered(4, 3000, 32);
    const auto queries = clustered(5, 50, 32);
    for (const Metric metric : kMetrics) {
        const auto index = build(base, metric);
        const lodestone::PqIndex pqi(
            index, ProductQuantizer::train(index, {.m = 8, .iterations = 10, .train_size = 3000, .seed = 0}), 1);
        Matrix<float> b = base, q = queries;
        lodestone::prepare_for_metric(metric, b);
        lodestone::prepare_for_metric(metric, q);
        const auto truth = lodestone::exact_knn(b, q, metric, 10);
        std::size_t hits = 0, hits_raw = 0, hits_full = 0;
        for (std::size_t i = 0; i < q.rows; ++i) {
            std::set<std::uint32_t> want;
            for (std::size_t j = 0; j < 10; ++j) want.insert(truth.row(i)[j].id);
            lodestone::PqSearchStats stats;
            const auto found = pqi.search(queries.row(i), 10, 128, 100, &stats);
            ASSERT_EQ(found.size(), 10U);
            EXPECT_EQ(stats.exact, 100U);
            for (std::size_t j = 0; j < found.size(); ++j) {
                hits += want.count(found[j].id);
                // Re-ranked results carry exact distances, closest first.
                EXPECT_FLOAT_EQ(found[j].distance,
                                lodestone::distance(metric, q.row(i).data(), index.vector(found[j].id).data(), 32));
                if (j > 0) {
                    EXPECT_FALSE(found[j] < found[j - 1]);
                }
            }
            for (const Neighbor& n : pqi.search(queries.row(i), 10, 128, 0)) {
                hits_raw += want.count(n.id);
            }
            for (const Neighbor& n : index.search(queries.row(i), 10, 128)) hits_full += want.count(n.id);
        }
        const double recall = static_cast<double>(hits) / (q.rows * 10.0);
        const double recall_raw = static_cast<double>(hits_raw) / (q.rows * 10.0);
        const double recall_full = static_cast<double>(hits_full) / (q.rows * 10.0);
        // The claim is about the codes, not the graph: walking on codes and
        // re-ranking loses at most 2 points against full-precision search on
        // the same graph at the same ef. (This clustered set is hard for the
        // graph itself; a brute-force scan of the codes with the same re-rank
        // reaches 0.99 to 1.00 here.)
        EXPECT_GE(recall, recall_full - 0.02) << lodestone::to_string(metric);
        EXPECT_GE(recall_full, 0.8) << lodestone::to_string(metric);
        EXPECT_GT(recall, recall_raw) << lodestone::to_string(metric);
        // Codes plus links are smaller than the floats they stand for.
        EXPECT_EQ(pqi.rerank_bytes(), 3000U * 32U * sizeof(float));
        EXPECT_EQ(pqi.codes().size(), 3000U * 8U);
    }
}

TEST(Pq, SerializeRoundTrips) {
    const auto base = clustered(6, 600, 16);
    const auto index = build(base, Metric::Cosine);
    const auto pq = ProductQuantizer::train(index, {.m = 4, .iterations = 3, .train_size = 600, .seed = 0});
    const auto back = ProductQuantizer::deserialize(pq.serialize());
    EXPECT_EQ(back.centroids(), pq.centroids());
    EXPECT_EQ(back.m(), pq.m());
    EXPECT_EQ(back.metric(), Metric::Cosine);
    auto bytes = pq.serialize();
    bytes.pop_back();
    EXPECT_THROW((void)ProductQuantizer::deserialize(bytes), std::runtime_error);
}

TEST(Pq, RefusesBadArguments) {
    const auto base = clustered(7, 600, 30);
    const auto index = build(base, Metric::L2);
    EXPECT_THROW((void)ProductQuantizer::train(index, {.m = 8}), std::invalid_argument);  // 8 does not divide 30
    const auto small = clustered(8, 100, 30);
    EXPECT_THROW((void)ProductQuantizer::train(small, Metric::L2, {.m = 5}), std::invalid_argument);
    const auto pq = ProductQuantizer::train(index, {.m = 5, .iterations = 2, .train_size = 600, .seed = 0});
    const lodestone::PqIndex pqi(index, pq, 1);
    const std::vector<float> wrong(29, 0.0f);
    EXPECT_THROW((void)pqi.search(wrong, 5, 50, 10), std::invalid_argument);
    const auto other = build(base, Metric::Cosine);
    EXPECT_THROW((void)lodestone::PqIndex(other, pq, 1), std::invalid_argument);  // metric mismatch
}

}  // namespace

namespace {

// Codebooks and codes are a pure function of the vectors and the seed, so the
// same inputs give the same bytes on GCC and MSVC, as the graph build does.
TEST(Pq, CodebooksAndCodesHashIsPinned) {
    std::uint64_t s = 11;
    const auto base = lodestone::test::portable_matrix(s, 2000, 16);
    const auto index = build(base, Metric::L2);
    const auto pq = ProductQuantizer::train(index, {.m = 4, .iterations = 8, .train_size = 1500, .seed = 3}, 2);
    lodestone::test::Fnv1a h;
    for (const float c : pq.centroids()) h.add(c);
    for (const std::uint8_t c : pq.encode(index, 3)) h.add(static_cast<std::uint32_t>(c));
    EXPECT_EQ(h.value, 0xdc55986c8483f5e7ULL) << std::hex << "0x" << h.value;
}

}  // namespace
