#include "lodestone/hnsw.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <set>
#include <span>
#include <thread>
#include <vector>

#include "lodestone/exact_search.hpp"
#include "test_util.hpp"

namespace {

using lodestone::HnswIndex;
using lodestone::HnswParams;
using lodestone::Matrix;
using lodestone::Metric;
using lodestone::Neighbor;

constexpr Metric kMetrics[] = {Metric::L2, Metric::InnerProduct, Metric::Cosine};

Matrix<float> data(std::uint64_t seed, std::size_t rows, std::size_t cols) {
    return lodestone::test::portable_matrix(seed, rows, cols);
}

HnswIndex build(const Matrix<float>& base, Metric metric, HnswParams params, unsigned threads = 1) {
    HnswIndex index(base.cols, metric, params, base.rows);
    index.add_all(base, threads);
    return index;
}

// Mean fraction of the true k nearest (by exact search) that the index finds.
double recall(const HnswIndex& index, const Matrix<float>& base, const Matrix<float>& queries,
              Metric metric, std::size_t k, std::size_t ef) {
    Matrix<float> b = base;
    Matrix<float> q = queries;
    lodestone::prepare_for_metric(metric, b);
    lodestone::prepare_for_metric(metric, q);
    const auto truth = lodestone::exact_knn(b, q, metric, k);
    std::size_t hits = 0;
    for (std::size_t i = 0; i < q.rows; ++i) {
        std::set<std::uint32_t> want;
        for (std::size_t j = 0; j < k; ++j) want.insert(truth.row(i)[j].id);
        for (const Neighbor& n : index.search(queries.row(i), k, ef)) hits += want.count(n.id);
    }
    return static_cast<double>(hits) / static_cast<double>(q.rows * k);
}

TEST(Hnsw, FindsTheExactNeighboursWithHighRecall) {
    const auto base = data(1, 3000, 16);
    const auto queries = data(2, 100, 16);
    for (const Metric metric : kMetrics) {
        const auto index = build(base, metric, {.M = 12, .ef_construction = 100, .seed = 3});
        EXPECT_GE(recall(index, base, queries, metric, 10, 128), 0.95) << to_string(metric);
    }
}

TEST(Hnsw, RecallGrowsWithEf) {
    const auto base = data(4, 3000, 32);
    const auto queries = data(5, 100, 32);
    const auto index = build(base, Metric::L2, {.M = 8, .ef_construction = 64, .seed = 6});
    const double low = recall(index, base, queries, Metric::L2, 10, 10);
    const double high = recall(index, base, queries, Metric::L2, 10, 200);
    EXPECT_LT(low, high);
    EXPECT_GE(high, 0.95);
}

TEST(Hnsw, ResultsAreSortedClosestFirstAndAtMostK) {
    const auto base = data(7, 500, 8);
    const auto index = build(base, Metric::L2, {.M = 8, .ef_construction = 50, .seed = 1});
    const auto q = data(8, 1, 8);
    const auto found = index.search(q.row(0), 7, 20);
    ASSERT_EQ(found.size(), 7u);
    EXPECT_TRUE(std::is_sorted(found.begin(), found.end()));
    EXPECT_EQ(index.search(q.row(0), 1000, 10).size(), 500u);  // k above size: everything
}

TEST(Hnsw, EmptyAndSingleNodeIndexes) {
    HnswIndex index(4, Metric::L2, {.M = 4, .ef_construction = 8, .seed = 0}, 10);
    const std::vector<float> v{1, 2, 3, 4};
    EXPECT_TRUE(index.search(v, 5, 10).empty());
    EXPECT_EQ(index.max_level(), -1);
    EXPECT_EQ(index.add(v), 0u);
    const auto found = index.search(v, 5, 10);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].id, 0u);
    EXPECT_EQ(found[0].distance, 0.0f);
    EXPECT_TRUE(index.search(v, 0, 10).empty());
}

TEST(Hnsw, RefusesBadArguments) {
    EXPECT_THROW(HnswIndex(0, Metric::L2, {}, 10), std::invalid_argument);
    EXPECT_THROW(HnswIndex(4, Metric::L2, {.M = 1}, 10), std::invalid_argument);
    HnswIndex index(4, Metric::L2, {.M = 4, .ef_construction = 8}, 1);
    EXPECT_THROW(index.add(std::vector<float>{1, 2, 3}), std::invalid_argument);
    EXPECT_THROW(std::ignore = index.search(std::vector<float>{1, 2, 3}, 1, 1), std::invalid_argument);
    index.add(std::vector<float>{1, 2, 3, 4});
    EXPECT_THROW(index.add(std::vector<float>{1, 2, 3, 4}), std::length_error);
    EXPECT_THROW(std::ignore = index.links(1, 0), std::out_of_range);
}

void expect_valid_graph(const HnswIndex& index) {
    const auto n = static_cast<std::uint32_t>(index.size());
    const std::uint32_t m = index.params().M;
    int highest = -1;
    for (std::uint32_t id = 0; id < n; ++id) {
        const int top = index.level(id);
        highest = std::max(highest, top);
        for (int lc = 0; lc <= top; ++lc) {
            const auto links = index.links(id, lc);
            ASSERT_LE(links.size(), lc == 0 ? 2 * m : m);
            const std::set<std::uint32_t> unique(links.begin(), links.end());
            ASSERT_EQ(unique.size(), links.size()) << "duplicate link at node " << id;
            for (const std::uint32_t to : links) {
                ASSERT_LT(to, n);
                ASSERT_NE(to, id) << "self link";
                ASSERT_GE(index.level(to), lc) << "link to a node absent from the level";
            }
            if (n > 1 && lc == 0) {
                ASSERT_GT(links.size(), 0u) << "isolated node " << id;
            }
        }
    }
    EXPECT_EQ(index.max_level(), highest);
    if (n > 0) {
        EXPECT_EQ(index.level(index.entry_point()), highest);
    }
}

TEST(Hnsw, GraphIsWellFormed) {
    const auto base = data(9, 2000, 12);
    for (const unsigned threads : {1u, 4u}) {
        expect_valid_graph(build(base, Metric::L2, {.M = 6, .ef_construction = 40, .seed = 2}, threads));
    }
}

// P(level >= l) = M^-l; with M = 4 and 20,000 nodes, about 5,000 reach level 1
// (standard deviation about 61) and about 1,250 reach level 2.
TEST(Hnsw, LevelsFollowTheGeometricDistribution) {
    const auto base = data(10, 20000, 2);
    const auto index = build(base, Metric::L2, {.M = 4, .ef_construction = 8, .seed = 11});
    std::size_t at_least_1 = 0;
    std::size_t at_least_2 = 0;
    for (std::uint32_t id = 0; id < index.size(); ++id) {
        at_least_1 += index.level(id) >= 1;
        at_least_2 += index.level(id) >= 2;
    }
    EXPECT_NEAR(static_cast<double>(at_least_1), 5000.0, 300.0);
    EXPECT_NEAR(static_cast<double>(at_least_2), 1250.0, 200.0);
}

TEST(Hnsw, SingleThreadedBuildIsByteIdentical) {
    const auto base = data(12, 1500, 20);
    const HnswParams params{.M = 8, .ef_construction = 48, .seed = 5};
    const auto a = build(base, Metric::L2, params).serialize();
    const auto b = build(base, Metric::L2, params).serialize();
    EXPECT_EQ(a, b);

    HnswIndex one_by_one(base.cols, Metric::L2, params, base.rows);
    for (std::size_t i = 0; i < base.rows; ++i) one_by_one.add(base.row(i));
    EXPECT_EQ(one_by_one.serialize(), a);

    const HnswParams other_seed{.M = 8, .ef_construction = 48, .seed = 6};
    EXPECT_NE(build(base, Metric::L2, other_seed).serialize(), a);
}

// The hash of a whole saved index, which every kernel and every compiler must
// reproduce (D-015). If a change to the build alters it on purpose, the new
// value is pinned in the same commit, with the reason in the message.
TEST(Hnsw, PinnedHashOfASavedIndex) {
    const lodestone::Isa original = lodestone::active_isa();
    std::vector<std::uint64_t> per_isa;
    for (const lodestone::Isa isa : {lodestone::Isa::Scalar, lodestone::Isa::Avx2, lodestone::Isa::Avx512}) {
        if (!lodestone::isa_supported(isa)) continue;
        lodestone::set_active_isa(isa);
        lodestone::test::Fnv1a h;
        for (const Metric metric : kMetrics) {
            const auto base = data(13, 2000, 24);
            for (const std::byte b : build(base, metric, {.M = 8, .ef_construction = 64, .seed = 7}).serialize()) {
                h.add(static_cast<std::uint32_t>(b));
            }
        }
        per_isa.push_back(h.value);
    }
    lodestone::set_active_isa(original);
    ASSERT_FALSE(per_isa.empty());
    for (const std::uint64_t v : per_isa) EXPECT_EQ(v, per_isa.front());
    EXPECT_EQ(per_isa.front(), 0x2AE071BECCDA20A0ull);
}

TEST(Hnsw, SerializeRoundTrip) {
    const auto base = data(14, 1000, 10);
    const auto queries = data(15, 20, 10);
    for (const Metric metric : kMetrics) {
        const auto index = build(base, metric, {.M = 6, .ef_construction = 32, .seed = 9});
        const auto bytes = index.serialize();
        const auto copy = HnswIndex::deserialize(bytes);
        EXPECT_EQ(copy.serialize(), bytes);
        EXPECT_EQ(copy.params(), index.params());
        EXPECT_EQ(copy.metric(), metric);
        for (std::size_t i = 0; i < queries.rows; ++i) {
            EXPECT_EQ(copy.search(queries.row(i), 5, 20), index.search(queries.row(i), 5, 20));
        }
    }
    const HnswIndex empty(3, Metric::L2, {.M = 4, .ef_construction = 8}, 5);
    EXPECT_EQ(HnswIndex::deserialize(empty.serialize()).size(), 0u);
}

TEST(Hnsw, SaveAndLoadAFile) {
    const auto base = data(16, 300, 6);
    const auto index = build(base, Metric::Cosine, {.M = 4, .ef_construction = 16, .seed = 1});
    const auto path = std::filesystem::temp_directory_path() /
                      ("lodestone_hnsw_test_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + ".idx");
    index.save(path);
    const auto loaded = HnswIndex::load(path);
    std::filesystem::remove(path);
    EXPECT_EQ(loaded.serialize(), index.serialize());
}

TEST(Hnsw, DamagedFilesAreRefused) {
    const auto base = data(17, 200, 4);
    const auto good = build(base, Metric::L2, {.M = 4, .ef_construction = 16, .seed = 1}).serialize();

    auto flipped = good;
    flipped[good.size() / 2] ^= std::byte{1};
    EXPECT_THROW(std::ignore = HnswIndex::deserialize(flipped), std::runtime_error);

    auto magic = good;
    magic[0] = std::byte{'X'};
    EXPECT_THROW(std::ignore = HnswIndex::deserialize(magic), std::runtime_error);

    auto version = good;
    version[8] = std::byte{99};
    EXPECT_THROW(std::ignore = HnswIndex::deserialize(version), std::runtime_error);

    EXPECT_THROW(std::ignore = HnswIndex::deserialize(std::span(good).first(good.size() - 1)), std::runtime_error);
    EXPECT_THROW(std::ignore = HnswIndex::deserialize(std::span(good).first(20)), std::runtime_error);
}

TEST(Hnsw, ParallelBuildKeepsRecall) {
    const auto base = data(18, 4000, 16);
    const auto queries = data(19, 100, 16);
    const auto index = build(base, Metric::L2, {.M = 12, .ef_construction = 100, .seed = 3}, 4);
    EXPECT_EQ(index.size(), base.rows);
    EXPECT_GE(recall(index, base, queries, Metric::L2, 10, 128), 0.95);
}

// While no list can overflow, nothing is ever pruned, so every link the build
// makes is two-way: if a links to b on a level, b links to a. A parallel build
// once lost links here: a thread reached a node still being inserted, linked
// it both ways, and the node's own insert then wrote its list over the link
// back. With 64 points and M = 32 no level-0 list fills (63 others, capacity
// 64), and the few nodes above level 0 are far fewer than the 32 an upper
// list holds; 16 threads keep many inserts in flight at once.
TEST(Hnsw, ParallelBuildKeepsEveryLinkTwoWayWhenNothingIsPruned) {
    int checked = 0;
    for (std::uint64_t seed = 0; seed < 400; ++seed) {
        const auto base = data(1000 + seed, 64, 4);
        const auto index = build(base, Metric::L2, {.M = 32, .ef_construction = 64, .seed = seed}, 16);
        for (std::uint32_t a = 0; a < index.size(); ++a) {
            for (int level = 0; level <= index.level(a); ++level) {
                for (const std::uint32_t b : index.links(a, level)) {
                    const auto back = index.links(b, level);
                    ASSERT_NE(std::find(back.begin(), back.end(), a), back.end())
                        << "seed " << seed << ": " << a << " -> " << b << " on level " << level
                        << " has no link back";
                    ++checked;
                }
            }
        }
    }
    EXPECT_GT(checked, 0);
}

TEST(Hnsw, ConcurrentSearchesMatchSequentialOnes) {
    const auto base = data(20, 2000, 16);
    const auto queries = data(21, 64, 16);
    const auto index = build(base, Metric::L2, {.M = 8, .ef_construction = 64, .seed = 4});
    std::vector<std::vector<Neighbor>> sequential(queries.rows);
    for (std::size_t i = 0; i < queries.rows; ++i) sequential[i] = index.search(queries.row(i), 10, 50);

    std::vector<std::vector<Neighbor>> parallel(queries.rows);
    {
        std::vector<std::jthread> threads;
        for (std::size_t t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                for (std::size_t i = t; i < queries.rows; i += 4) parallel[i] = index.search(queries.row(i), 10, 50);
            });
        }
    }
    EXPECT_EQ(parallel, sequential);
}

}  // namespace
