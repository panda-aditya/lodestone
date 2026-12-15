#include "lodestone/exact_search.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "test_util.hpp"

namespace {

using lodestone::KnnResult;
using lodestone::Matrix;
using lodestone::Metric;
using lodestone::Neighbor;

constexpr Metric kMetrics[] = {Metric::L2, Metric::InnerProduct, Metric::Cosine};

// The obvious algorithm, written independently: every distance, one full sort.
std::vector<Neighbor> naive(const Matrix<float>& base, const float* q, Metric metric, std::size_t k) {
    std::vector<Neighbor> all;
    for (std::size_t i = 0; i < base.rows; ++i) {
        all.push_back({lodestone::distance(metric, q, base.row(i).data(), base.cols),
                       static_cast<std::uint32_t>(i)});
    }
    std::sort(all.begin(), all.end());
    all.resize(std::min(k, all.size()));
    return all;
}

Matrix<float> prepared(Metric metric, std::uint64_t seed, std::size_t rows, std::size_t cols) {
    auto m = lodestone::test::portable_matrix(seed, rows, cols);
    lodestone::prepare_for_metric(metric, m);
    return m;
}

TEST(ExactSearch, MatchesTheNaiveSortForEveryMetric) {
    for (const Metric metric : kMetrics) {
        for (const std::size_t dim : {1u, 13u, 100u}) {
            const auto base = prepared(metric, 1, 500, dim);
            const auto queries = prepared(metric, 2, 20, dim);
            for (const std::size_t k : {1u, 10u, 100u}) {
                const KnnResult r = lodestone::exact_knn(base, queries, metric, k, 3);
                ASSERT_EQ(r.k, k);
                for (std::size_t q = 0; q < queries.rows; ++q) {
                    const auto expected = naive(base, queries.row(q).data(), metric, k);
                    const std::vector<Neighbor> got(r.row(q), r.row(q) + k);
                    ASSERT_EQ(got, expected) << lodestone::to_string(metric) << " dim=" << dim
                                             << " k=" << k << " q=" << q;
                }
            }
        }
    }
}

TEST(ExactSearch, ResultDoesNotDependOnTheThreadCount) {
    const auto base = prepared(Metric::L2, 3, 2000, 32);
    const auto queries = prepared(Metric::L2, 4, 37, 32);
    const auto one = lodestone::exact_knn(base, queries, Metric::L2, 10, 1);
    for (const unsigned threads : {2u, 3u, 8u, 64u, 0u}) {
        EXPECT_EQ(lodestone::exact_knn(base, queries, Metric::L2, 10, threads).neighbors,
                  one.neighbors)
            << threads;
    }
}

TEST(ExactSearch, EqualDistancesAreOrderedBySmallerId) {
    // Rows 1, 3 and 4 are identical, so they tie for every query.
    Matrix<float> base{5, 2, {9, 9, 1, 1, 8, 8, 1, 1, 1, 1}};
    Matrix<float> q{1, 2, {1, 1}};
    const auto r = lodestone::exact_knn(base, q, Metric::L2, 3);
    EXPECT_EQ(r.row(0)[0].id, 1u);
    EXPECT_EQ(r.row(0)[1].id, 3u);
    EXPECT_EQ(r.row(0)[2].id, 4u);
    EXPECT_EQ(r.row(0)[0].distance, 0.0f);
}

TEST(ExactSearch, KIsClampedToTheBaseSize) {
    const auto base = prepared(Metric::L2, 5, 4, 3);
    const auto queries = prepared(Metric::L2, 6, 2, 3);
    const auto r = lodestone::exact_knn(base, queries, Metric::L2, 10);
    EXPECT_EQ(r.k, 4u);
    EXPECT_EQ(r.neighbors.size(), 8u);
}

TEST(ExactSearch, EmptyInputsGiveAnEmptyResult) {
    const auto base = prepared(Metric::L2, 7, 10, 3);
    EXPECT_TRUE(lodestone::exact_knn(base, Matrix<float>{0, 3, {}}, Metric::L2, 5).neighbors.empty());
    EXPECT_TRUE(lodestone::exact_knn(Matrix<float>{0, 3, {}}, base, Metric::L2, 5).neighbors.empty());
}

TEST(ExactSearch, DimensionMismatchIsRefused) {
    const auto base = prepared(Metric::L2, 8, 10, 3);
    const auto queries = prepared(Metric::L2, 9, 2, 4);
    EXPECT_THROW((void)lodestone::exact_knn(base, queries, Metric::L2, 5), std::invalid_argument);
}

TEST(ExactSearch, CosinePreparationNormalisesRows) {
    std::uint64_t seed = 10;
    auto m = lodestone::test::portable_matrix(seed, 5, 16);
    lodestone::prepare_for_metric(Metric::Cosine, m);
    for (std::size_t i = 0; i < m.rows; ++i) {
        EXPECT_NEAR(lodestone::inner_product(m.row(i).data(), m.row(i).data(), m.cols), 1.0f, 1e-5f);
    }
    const auto before = m.data;
    lodestone::prepare_for_metric(Metric::L2, m);
    EXPECT_EQ(m.data, before);
}

// A pinned hash of a full ground-truth run, which GCC and MSVC must both give.
TEST(ExactSearch, PinnedHashOfAGroundTruthRun) {
    lodestone::test::Fnv1a hash;
    for (const Metric metric : kMetrics) {
        const auto base = prepared(metric, 100, 3000, 24);
        const auto queries = prepared(metric, 200, 50, 24);
        for (const Neighbor& n : lodestone::exact_knn(base, queries, metric, 20).neighbors) {
            hash.add(n.id);
            hash.add(n.distance);
        }
    }
    EXPECT_EQ(hash.value, 0xC39642312F7DEEA9ull);
}

}  // namespace
