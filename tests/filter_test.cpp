#include "lodestone/filter.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <thread>
#include <vector>

#include "lodestone/exact_search.hpp"
#include "lodestone/hnsw.hpp"
#include "test_util.hpp"

namespace {

using lodestone::AllowSet;
using lodestone::Filter;
using lodestone::FilterIndex;
using lodestone::FilterPlan;
using lodestone::FilterSearchParams;
using lodestone::FilterSearchStats;
using lodestone::HnswIndex;
using lodestone::LabelSets;
using lodestone::Matrix;
using lodestone::Metric;
using lodestone::Neighbor;
using lodestone::test::splitmix64;

constexpr std::size_t kAll = std::numeric_limits<std::size_t>::max();

Matrix<float> data(std::uint64_t seed, std::size_t rows, std::size_t cols) {
    return lodestone::test::portable_matrix(seed, rows, cols);
}

// Each of n vectors gets label j (0 <= j < labels) with probability 1 / (j + 2),
// so label 0 is common and the last ones are rare.
LabelSets random_labels(std::uint64_t seed, std::size_t n, std::uint32_t labels) {
    LabelSets out;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::uint32_t j = 0; j < labels; ++j) {
            if (splitmix64(seed) % (j + 2) == 0) out.labels.push_back(j);
        }
        out.offsets.push_back(out.labels.size());
    }
    return out;
}

std::vector<std::int64_t> random_values(std::uint64_t seed, std::size_t n, std::int64_t range) {
    std::vector<std::int64_t> v(n);
    for (auto& x : v) x = static_cast<std::int64_t>(splitmix64(seed) % static_cast<std::uint64_t>(range));
    return v;
}

std::vector<Filter> sample_filters() {
    return {
        {},
        {.any_of = {0}},
        {.any_of = {5, 9}},
        {.all_of = {0, 1}},
        {.all_of = {3}},
        {.range = std::pair<std::int64_t, std::int64_t>{100, 300}},
        {.range = std::pair<std::int64_t, std::int64_t>{300, 100}},  // empty range
        {.any_of = {2, 7}, .all_of = {0}, .range = std::pair<std::int64_t, std::int64_t>{0, 500}},
        {.any_of = {1000}},  // a label no vector has
    };
}

TEST(AllowSet, AllAndEmptySetsOfEverySize) {
    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{63}, std::size_t{64}, std::size_t{65}, std::size_t{200}}) {
        const AllowSet all(n, true);
        EXPECT_EQ(all.count(), n);
        std::size_t seen = 0;
        all.for_each([&](std::uint32_t id) { EXPECT_EQ(id, seen++); });
        EXPECT_EQ(seen, n);
        AllowSet copy = all;
        copy.recount();
        EXPECT_EQ(copy.count(), n) << "bits past the end must stay clear";
        const AllowSet none(n);
        EXPECT_EQ(none.count(), 0U);
        EXPECT_EQ(none.next_from(0), n);
    }
}

TEST(AllowSet, NextFromWrapsAround) {
    AllowSet s(130);
    s.set(5);
    s.set(70);
    s.recount();
    EXPECT_EQ(s.next_from(0), 5U);
    EXPECT_EQ(s.next_from(5), 5U);
    EXPECT_EQ(s.next_from(6), 70U);
    EXPECT_EQ(s.next_from(71), 5U);
    EXPECT_EQ(s.next_from(500), 5U);
}

TEST(FilterIndex, AllowSetAgreesWithCheckingEachId) {
    const std::size_t n = 2000;
    const FilterIndex index(random_labels(1, n, 12), random_values(2, n, 1000));
    for (const Filter& f : sample_filters()) {
        const AllowSet allow = index.allow(f);
        std::size_t expected = 0;
        for (std::uint32_t id = 0; id < n; ++id) {
            const bool m = index.matches(id, f);
            expected += m ? 1 : 0;
            ASSERT_EQ(allow.test(id), m) << "id " << id;
        }
        EXPECT_EQ(allow.count(), expected);
        EXPECT_EQ(index.count(f), expected);
    }
}

TEST(FilterIndex, LabelsAreSortedAndDeduplicated) {
    LabelSets labels;
    labels.labels = {3, 1, 3, 2};
    labels.offsets = {0, 4, 4};
    const FilterIndex index(labels, {});
    EXPECT_EQ(index.size(), 2U);
    EXPECT_EQ(index.label_count(3), 1U);
    EXPECT_EQ(index.count({.all_of = {1, 2, 3}}), 1U);
    EXPECT_EQ(index.count({.any_of = {0}}), 0U);
}

TEST(FilterIndex, RefusesWhatItCannotAnswer) {
    const FilterIndex labels_only(random_labels(3, 10, 4), {});
    EXPECT_THROW((void)labels_only.allow({.range = std::pair<std::int64_t, std::int64_t>{0, 1}}),
                 std::invalid_argument);
    const FilterIndex values_only(LabelSets{}, random_values(4, 10, 5));
    EXPECT_THROW((void)values_only.allow({.any_of = {0}}), std::invalid_argument);
    EXPECT_EQ(values_only.size(), 10U);
    EXPECT_THROW((void)FilterIndex(random_labels(5, 10, 4), random_values(6, 11, 5)), std::invalid_argument);
    LabelSets broken;
    broken.offsets = {0, 3};
    EXPECT_THROW((void)FilterIndex(broken, {}), std::invalid_argument);
}

TEST(FilterFiles, SpmatAndI64binRoundTrip) {
    const auto dir = std::filesystem::temp_directory_path() / "lodestone_filter_test";
    std::filesystem::create_directories(dir);
    const LabelSets labels = random_labels(7, 300, 9);
    lodestone::write_spmat(dir / "l.spmat", labels, 9);
    const LabelSets back = lodestone::read_spmat(dir / "l.spmat");
    EXPECT_EQ(back.offsets, labels.offsets);
    EXPECT_EQ(back.labels, labels.labels);
    EXPECT_THROW(lodestone::write_spmat(dir / "bad.spmat", labels, 5), std::runtime_error);

    const auto values = random_values(8, 300, 1LL << 40);
    lodestone::write_i64bin(dir / "v.i64bin", values);
    EXPECT_EQ(lodestone::read_i64bin(dir / "v.i64bin"), values);
    std::filesystem::resize_file(dir / "v.i64bin", 100);
    EXPECT_THROW((void)lodestone::read_i64bin(dir / "v.i64bin"), std::runtime_error);
    std::filesystem::remove_all(dir);
}

// ---- Filtered search ----------------------------------------------------------

struct Fixture {
    Matrix<float> base = data(11, 3000, 16);
    Matrix<float> queries = data(12, 60, 16);
    HnswIndex index{16, Metric::L2, {.M = 12, .ef_construction = 100, .seed = 3}, 3000};
    Fixture() { index.add_all(base); }

    // The true k nearest passing ids, from exact search over everything.
    std::vector<Neighbor> truth(std::size_t q, std::size_t k, const AllowSet& allow) const {
        Matrix<float> one{1, queries.cols, {}};
        one.data.assign(queries.row(q).begin(), queries.row(q).end());
        const auto all = lodestone::exact_knn(base, one, Metric::L2, base.rows);
        std::vector<Neighbor> out;
        for (std::size_t j = 0; j < base.rows && out.size() < k; ++j) {
            if (allow.test(all.row(0)[j].id)) out.push_back(all.row(0)[j]);
        }
        return out;
    }

    double recall(const AllowSet& allow, std::size_t ef, const FilterSearchParams& params) const {
        std::size_t hits = 0;
        std::size_t total = 0;
        for (std::size_t q = 0; q < queries.rows; ++q) {
            const auto want = truth(q, 10, allow);
            std::set<std::uint32_t> ids;
            for (const auto& n : want) ids.insert(n.id);
            for (const auto& n : index.search(queries.row(q), 10, ef, allow, params)) hits += ids.count(n.id);
            total += want.size();
        }
        return total == 0 ? 1.0 : static_cast<double>(hits) / static_cast<double>(total);
    }
};

// Every `stride`-th id passes: no correlation with the vectors.
AllowSet every(std::size_t n, std::size_t stride) {
    AllowSet s(n);
    for (std::size_t i = 0; i < n; i += stride) s.set(static_cast<std::uint32_t>(i));
    s.recount();
    return s;
}

TEST(FilteredSearch, ExactScanMatchesExactSearchOverThePassingIds) {
    const Fixture f;
    const AllowSet allow = every(3000, 7);
    for (std::size_t q = 0; q < f.queries.rows; ++q) {
        FilterSearchStats st;
        const auto got = f.index.search(f.queries.row(q), 10, 10, allow, {.exact_threshold = kAll}, &st);
        EXPECT_TRUE(st.exact);
        EXPECT_EQ(st.distances, allow.count());
        EXPECT_EQ(got, f.truth(q, 10, allow));
    }
}

TEST(FilteredSearch, TraversalKeepsRecallAsTheFilterNarrows) {
    const Fixture f;
    for (const std::size_t stride : {2, 10, 50}) {
        const AllowSet allow = every(3000, stride);
        EXPECT_GE(f.recall(allow, 64, {}), 0.9) << "1 in " << stride << " passing";
    }
}

TEST(FilteredSearch, ReachesPassingVectorsFarFromTheQuery) {
    // Only vectors whose first coordinate is high pass, and every query asks
    // from the low side: the passing region is away from where the greedy
    // descent lands (negative correlation).
    const Fixture f;
    AllowSet allow(3000);
    for (std::uint32_t i = 0; i < 3000; ++i) {
        if (f.base.row(i)[0] > 0.8f) allow.set(i);
    }
    allow.recount();
    ASSERT_GT(allow.count(), 10U);
    Fixture g;
    for (std::size_t q = 0; q < g.queries.rows; ++q) g.queries.data[q * g.queries.cols] = -1.0f;
    EXPECT_GE(g.recall(allow, 64, {}), 0.9);
}

TEST(FilteredSearch, ResultsPassAreSortedAndUnique) {
    const Fixture f;
    const AllowSet allow = every(3000, 13);
    for (const int expansion : {1, 2}) {
        for (std::size_t q = 0; q < 10; ++q) {
            const auto got = f.index.search(f.queries.row(q), 10, 32, allow, {.expansion = expansion});
            ASSERT_EQ(got.size(), 10U);
            EXPECT_TRUE(std::is_sorted(got.begin(), got.end()));
            std::set<std::uint32_t> ids;
            for (const auto& n : got) {
                EXPECT_TRUE(allow.test(n.id));
                ids.insert(n.id);
            }
            EXPECT_EQ(ids.size(), got.size());
        }
    }
}

TEST(FilteredSearch, FewerThanKPassing) {
    const Fixture f;
    AllowSet three(3000);
    for (const std::uint32_t id : {17U, 900U, 2999U}) three.set(id);
    three.recount();
    for (const std::size_t threshold : {std::size_t{0}, kAll}) {
        const auto got = f.index.search(f.queries.row(0), 10, 32, three, {.exact_threshold = threshold});
        EXPECT_EQ(got.size(), 3U) << "threshold " << threshold;
    }
    EXPECT_TRUE(f.index.search(f.queries.row(0), 10, 32, AllowSet(3000)).empty());
}

TEST(FilteredSearch, FilterOverloadMatchesAllowSetOverload) {
    const Fixture f;
    const FilterIndex attrs(random_labels(21, 3000, 8), random_values(22, 3000, 100));
    const Filter filter{.any_of = {3, 4}, .range = std::pair<std::int64_t, std::int64_t>{10, 60}};
    const AllowSet allow = attrs.allow(filter);
    for (std::size_t q = 0; q < 10; ++q) {
        EXPECT_EQ(f.index.search(f.queries.row(q), 10, 48, filter, attrs),
                  f.index.search(f.queries.row(q), 10, 48, allow));
    }
    const FilterIndex wrong_size(random_labels(23, 10, 8), {});
    EXPECT_THROW((void)f.index.search(f.queries.row(0), 10, 48, filter, wrong_size), std::invalid_argument);
}

TEST(FilteredSearch, DeterministicAcrossRunsAndThreads) {
    const Fixture f;
    const AllowSet allow = every(3000, 97);  // sparse enough to need reseeding sometimes
    std::vector<std::vector<Neighbor>> first(f.queries.rows);
    for (std::size_t q = 0; q < f.queries.rows; ++q) first[q] = f.index.search(f.queries.row(q), 10, 16, allow);
    std::vector<std::thread> pool;
    std::vector<int> mismatches(4, 0);
    for (int t = 0; t < 4; ++t) {
        pool.emplace_back([&, t] {
            for (std::size_t q = 0; q < f.queries.rows; ++q) {
                if (f.index.search(f.queries.row(q), 10, 16, allow) != first[q]) ++mismatches[static_cast<std::size_t>(t)];
            }
        });
    }
    for (auto& th : pool) th.join();
    for (const int m : mismatches) EXPECT_EQ(m, 0);
}

TEST(FilteredSearch, RefusesBadArguments) {
    const Fixture f;
    EXPECT_THROW((void)f.index.search(f.queries.row(0), 10, 32, AllowSet(10)), std::invalid_argument);
    EXPECT_THROW((void)f.index.search(f.queries.row(0), 10, 32, every(3000, 2), {.expansion = 3}),
                 std::invalid_argument);
    EXPECT_THROW((void)f.index.probe(f.queries.row(0), AllowSet(10)), std::invalid_argument);
}

// ---- Planner v2: navigate, probe and routing (section 4.7) ---------------------

constexpr FilterSearchParams kNavigate{.force = FilterPlan::Navigate};

TEST(FilteredSearch, NavigateKeepsRecallWhenMostPass) {
    const Fixture f;
    for (const std::size_t stride : {1, 2, 4}) {
        EXPECT_GE(f.recall(every(3000, stride), 32, kNavigate), 0.9) << "1 in " << stride << " passing";
    }
}

TEST(FilteredSearch, NavigateWithEverythingPassingIsTheUnfilteredSearch) {
    const Fixture f;
    const AllowSet all(3000, true);
    for (std::size_t q = 0; q < f.queries.rows; ++q) {
        EXPECT_EQ(f.index.search(f.queries.row(q), 10, 24, all, kNavigate), f.index.search(f.queries.row(q), 10, 24));
    }
}

TEST(FilteredSearch, NavigateResultsPassAreSortedAndUnique) {
    const Fixture f;
    const AllowSet allow = every(3000, 3);
    for (std::size_t q = 0; q < 10; ++q) {
        FilterSearchStats st;
        const auto got = f.index.search(f.queries.row(q), 10, 32, allow, kNavigate, &st);
        EXPECT_EQ(st.plan, FilterPlan::Navigate);
        EXPECT_FALSE(st.probed);
        ASSERT_EQ(got.size(), 10U);
        EXPECT_TRUE(std::is_sorted(got.begin(), got.end()));
        std::set<std::uint32_t> ids;
        for (const auto& n : got) {
            EXPECT_TRUE(allow.test(n.id));
            ids.insert(n.id);
        }
        EXPECT_EQ(ids.size(), got.size());
    }
    AllowSet three(3000);
    for (const std::uint32_t id : {17U, 900U, 2999U}) three.set(id);
    three.recount();
    EXPECT_EQ(f.index.search(f.queries.row(0), 10, 32, three, kNavigate).size(), 3U);
}

TEST(FilteredSearch, ProbeCountsPassingLinkSlots) {
    const Fixture f;
    const std::size_t most = 2 * 12 * (1 + HnswIndex::kProbeFanout);  // level-0 degree 2M, M = 12
    for (std::size_t q = 0; q < 10; ++q) {
        const auto all = f.index.probe(f.queries.row(q), AllowSet(3000, true));
        EXPECT_GT(all.seen, 0U);
        EXPECT_LE(all.seen, most);
        EXPECT_EQ(all.passing, all.seen);
        const auto none = f.index.probe(f.queries.row(q), AllowSet(3000));
        EXPECT_EQ(none.passing, 0U);
        EXPECT_EQ(none.seen, all.seen);
        EXPECT_GT(none.rate(), 0.0);
        EXPECT_LT(all.rate(), 1.0);
    }
}

TEST(FilteredSearch, PlannerFollowsTheRule) {
    const Fixture f;
    const AllowSet allow = every(3000, 5);  // 600 pass
    const auto run = [&](const FilterSearchParams& p) {
        FilterSearchStats st;
        (void)f.index.search(f.queries.row(4), 10, 32, allow, p, &st);
        return st;
    };
    // Defaults: no probe, so the traversal of D-051's planner.
    auto st = run({});
    EXPECT_FALSE(st.probed);
    EXPECT_EQ(st.plan, FilterPlan::Traverse);
    // Step 1 decides on the count alone, before any probe.
    st = run({.exact_threshold = 600, .probe_limit = 1.0, .navigate_rate = 0.0});
    EXPECT_FALSE(st.probed);
    EXPECT_EQ(st.plan, FilterPlan::Exact);
    EXPECT_TRUE(st.exact);
    // Step 2: count times local rate is at most K.
    st = run({.probe_limit = 600.0});
    EXPECT_TRUE(st.probed);
    EXPECT_EQ(st.plan, FilterPlan::Exact);
    EXPECT_EQ(st.probe.passing, f.index.probe(f.queries.row(4), allow).passing);
    // Step 3: a local rate at or above tau navigates.
    st = run({.navigate_rate = 0.0});
    EXPECT_TRUE(st.probed);
    EXPECT_EQ(st.plan, FilterPlan::Navigate);
    // Step 4: otherwise traverse.
    st = run({.probe_limit = 1e-9, .navigate_rate = 1.0});
    EXPECT_TRUE(st.probed);
    EXPECT_EQ(st.plan, FilterPlan::Traverse);
}

TEST(FilteredSearch, ProbeSeesNegativeCorrelation) {
    // As in ReachesPassingVectorsFarFromTheQuery: the passing vectors are all
    // far from the queries, so the probe finds a local rate well below the
    // global one on average. With K = c * 0.05, each query goes to the exact
    // scan exactly when its own rate is at most 0.05, and most of them do.
    Fixture f;
    AllowSet allow(3000);
    for (std::uint32_t i = 0; i < 3000; ++i) {
        if (f.base.row(i)[0] > 0.8f) allow.set(i);
    }
    allow.recount();
    for (std::size_t q = 0; q < f.queries.rows; ++q) f.queries.data[q * f.queries.cols] = -1.0f;
    const double global = static_cast<double>(allow.count()) / 3000.0;
    double local = 0.0;
    for (std::size_t q = 0; q < f.queries.rows; ++q) local += f.index.probe(f.queries.row(q), allow).rate();
    EXPECT_LT(local / static_cast<double>(f.queries.rows), global / 2);
    const FilterSearchParams p{.probe_limit = static_cast<double>(allow.count()) * 0.05};
    std::size_t exact = 0;
    for (std::size_t q = 0; q < f.queries.rows; ++q) {
        FilterSearchStats st;
        const auto got = f.index.search(f.queries.row(q), 10, 32, allow, p, &st);
        ASSERT_TRUE(st.probed);
        EXPECT_EQ(st.exact, st.probe.rate() <= 0.05) << "query " << q;
        if (st.exact) {
            ++exact;
            EXPECT_EQ(got, f.truth(q, 10, allow));
        }
    }
    EXPECT_GT(exact, f.queries.rows / 2);
}

}  // namespace
