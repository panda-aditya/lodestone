#include "lodestone/collection.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "test_util.hpp"

#ifndef _WIN32
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using lodestone::Collection;
using lodestone::CollectionConfig;
using lodestone::CollectionOptions;
using lodestone::Filter;
using lodestone::FilterPlan;
using lodestone::Hit;
using lodestone::HnswIndex;
using lodestone::Metric;
using lodestone::Record;
using lodestone::RecoveryReport;
using lodestone::test::portable_float;
using lodestone::test::splitmix64;
namespace fs = std::filesystem;

constexpr std::size_t kDim = 12;

CollectionConfig config(std::size_t capacity, Metric metric = Metric::L2) {
    return {.dim = kDim, .metric = metric, .hnsw = {.M = 8, .ef_construction = 60, .seed = 5}, .capacity = capacity};
}

std::vector<float> vector_from(std::uint64_t& rng, std::size_t dim = kDim) {
    std::vector<float> v(dim);
    for (float& x : v) x = portable_float(rng);
    return v;
}

Record record_from(std::uint64_t& rng, std::uint64_t id) {
    Record r{.id = id, .vector = vector_from(rng)};
    const std::uint64_t bits = splitmix64(rng);
    for (std::uint32_t l = 0; l < 6; ++l) {
        if ((bits >> l & 1U) != 0) r.labels.push_back(l);
    }
    if ((bits >> 10 & 3U) != 0) r.value = static_cast<std::int64_t>(bits >> 20 & 0xFF) - 100;
    return r;
}

// An empty directory of the test's own, removed at the end.
class Dir {
public:
    explicit Dir(const std::string& name)
        : path_(fs::temp_directory_path() / ("lodestone-" + name + "-" + std::to_string(
              std::chrono::steady_clock::now().time_since_epoch().count()))) {}
    ~Dir() {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }
    Dir(const Dir&) = delete;
    Dir& operator=(const Dir&) = delete;
    operator const fs::path&() const { return path_; }
    [[nodiscard]] fs::path only(const std::string& extension) const {
        std::vector<fs::path> found;
        for (const auto& e : fs::directory_iterator(path_)) {
            if (e.path().extension() == extension) found.push_back(e.path());
        }
        EXPECT_EQ(found.size(), 1U) << extension;
        return found.at(0);
    }

private:
    fs::path path_;
};

using Model = std::map<std::uint64_t, Record>;

bool passes(const Record& r, const Filter& f) {
    const auto has = [&](std::uint32_t l) { return std::find(r.labels.begin(), r.labels.end(), l) != r.labels.end(); };
    if (!f.any_of.empty() && std::none_of(f.any_of.begin(), f.any_of.end(), has)) return false;
    if (!std::all_of(f.all_of.begin(), f.all_of.end(), has)) return false;
    return !f.range || (r.value && *r.value >= f.range->first && *r.value <= f.range->second);
}

std::vector<std::uint64_t> brute_force(const Model& model, const std::vector<float>& q, std::size_t k, const Filter& f) {
    std::vector<std::pair<float, std::uint64_t>> all;
    for (const auto& [id, r] : model) {
        if (passes(r, f)) all.emplace_back(lodestone::distance(Metric::L2, q.data(), r.vector.data(), kDim), id);
    }
    std::sort(all.begin(), all.end());
    if (all.size() > k) all.resize(k);
    std::vector<std::uint64_t> ids;
    for (const auto& [d, id] : all) ids.push_back(id);
    return ids;
}

std::vector<std::uint64_t> ids_of(const std::vector<Hit>& hits) {
    std::vector<std::uint64_t> ids;
    for (const Hit& h : hits) ids.push_back(h.id);
    return ids;
}

double recall(const Collection& c, const Model& model, std::size_t queries, const Filter& f = {}) {
    std::uint64_t rng = 99;
    std::size_t found = 0;
    std::size_t wanted = 0;
    for (std::size_t i = 0; i < queries; ++i) {
        const auto q = vector_from(rng);
        const auto want = brute_force(model, q, 10, f);
        const auto got = ids_of(c.search(q, 10, 80, f, {.navigate_rate = 0.0}));  // always walks the graph
        for (const std::uint64_t id : want) found += static_cast<std::size_t>(std::count(got.begin(), got.end(), id));
        wanted += want.size();
    }
    return static_cast<double>(found) / static_cast<double>(wanted);
}

// The n-th change of a fixed, endless sequence: mostly inserts, some of them
// replacing a record, some removals, now and then a compaction.
void change(Collection& c, std::uint64_t n, Model* model = nullptr) {
    std::uint64_t rng = 1000 + n * 7919;
    const std::uint64_t kind = splitmix64(rng) % 16;
    if (kind == 15) {
        // Always a change, so that change n has sequence number n.
        if (c.stats().hidden > 0) {
            c.compact();
            return;
        }
    }
    if (kind >= 11 && c.stats().records > 0) {
        std::vector<std::uint64_t> gone;
        for (int i = 0; i < 6; ++i) gone.push_back(splitmix64(rng) % 400);
        if (c.remove(gone) > 0) {
            if (model != nullptr) {
                for (const std::uint64_t id : gone) model->erase(id);
            }
            return;
        }
    }
    std::vector<Record> batch;
    for (std::uint64_t i = 0; i < 1 + kind % 5; ++i) batch.push_back(record_from(rng, splitmix64(rng) % 400));
    c.upsert(batch);
    if (model != nullptr) {
        for (const Record& r : batch) (*model)[r.id] = r;
    }
}

TEST(SharedInsert, BuildsTheSameGraphAsAdd) {
    for (const Metric metric : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        std::uint64_t rng = 3;
        const auto base = lodestone::test::portable_matrix(rng, 1500, kDim);
        HnswIndex plain(kDim, metric, {.M = 6, .ef_construction = 50, .seed = 9}, base.rows);
        HnswIndex shared(kDim, metric, {.M = 6, .ef_construction = 50, .seed = 9}, base.rows);
        for (std::size_t i = 0; i < base.rows; ++i) {
            plain.add(base.row(i));
            shared.add_shared(base.row(i));
        }
        EXPECT_EQ(plain.serialize(), shared.serialize()) << to_string(metric);
    }
}

TEST(Collection, AgreesWithAPlainMapThroughRandomChanges) {
    Collection c(config(600));
    Model model;
    std::uint64_t rng = 17;
    for (std::uint64_t n = 1; n <= 1200; ++n) {
        change(c, n, &model);
        ASSERT_EQ(c.stats().records, model.size()) << n;
        ASSERT_EQ(c.stats().sequence, n);
        if (n % 40 != 0) continue;
        ASSERT_EQ(c.verify(), "") << n;
        const Filter filters[] = {{},
                                  {.any_of = {1, 4}},
                                  {.all_of = {0, 2}},
                                  {.range = std::pair<std::int64_t, std::int64_t>{-20, 60}},
                                  {.any_of = {3}, .all_of = {5}, .range = std::pair<std::int64_t, std::int64_t>{0, 155}},
                                  {.any_of = {77}}};
        for (const Filter& f : filters) {
            const auto q = vector_from(rng);
            EXPECT_EQ(ids_of(c.search(q, 10, 50, f, {.force = FilterPlan::Exact})), brute_force(model, q, 10, f)) << n;
        }
    }
    EXPECT_GT(c.stats().compactions, 10U);
    for (std::uint64_t id = 0; id < 400; ++id) {
        const auto got = c.get(id);
        const auto want = model.find(id);
        ASSERT_EQ(got.has_value(), want != model.end());
        if (!got) continue;
        EXPECT_EQ(got->vector, want->second.vector);
        EXPECT_EQ(got->labels, want->second.labels);
        EXPECT_EQ(got->value, want->second.value);
    }
}

TEST(Collection, KeepsItsRecallThroughHeavyChurn) {
    constexpr std::uint64_t kLive = 2000;
    Collection churned(config(2600));
    Model model;
    std::uint64_t rng = 23;
    std::uint64_t next = 0;
    const auto insert = [&](Collection& c, std::size_t n) {
        std::vector<Record> batch;
        for (std::size_t i = 0; i < n; ++i) batch.push_back(record_from(rng, next++));
        c.upsert(batch);
        for (const Record& r : batch) model[r.id] = r;
    };
    insert(churned, kLive);
    // Replace every record three times over, oldest first.
    while (next < 4 * kLive) {
        std::vector<std::uint64_t> gone;
        for (auto it = model.begin(); gone.size() < 100; ++it) gone.push_back(it->first);
        EXPECT_EQ(churned.remove(gone), 100U);
        for (const std::uint64_t id : gone) model.erase(id);
        insert(churned, 100);
    }
    ASSERT_EQ(churned.verify(), "");
    Collection fresh(config(2600));
    std::vector<Record> all;
    for (const auto& [id, r] : model) all.push_back(r);
    fresh.upsert(all);
    const double after = recall(churned, model, 200);
    const double built = recall(fresh, model, 200);
    RecordProperty("recall_after_churn", std::to_string(after));
    RecordProperty("recall_fresh", std::to_string(built));
    std::printf("[ info     ] recall@10 after churn %.4f, freshly built %.4f\n", after, built);
    EXPECT_GE(after, built - 0.01);
}

TEST(Collection, ARemovedClusterDoesNotCutOffWhatIsLeft) {
    // Two far-apart clusters; the first, which holds the entry point, goes.
    Collection c(config(2000));
    Model model;
    std::uint64_t rng = 31;
    std::vector<Record> batch;
    for (std::uint64_t id = 0; id < 2000; ++id) {
        Record r = record_from(rng, id);
        if (id % 4 != 0) r.vector[0] += 50.0f;
        batch.push_back(r);
        model[id] = r;
    }
    c.upsert(batch);
    std::vector<std::uint64_t> gone;
    for (std::uint64_t id = 0; id < 2000; ++id) {
        if (id % 4 != 0) gone.push_back(id);
    }
    EXPECT_EQ(c.remove(gone), 1500U);
    for (const std::uint64_t id : gone) model.erase(id);
    EXPECT_EQ(c.stats().hidden, 0U);
    ASSERT_EQ(c.verify(), "");
    EXPECT_GE(recall(c, model, 100), 0.97);
}

TEST(Collection, CanBeEmptiedAndFilledAgain) {
    Collection c(config(100));
    std::uint64_t rng = 41;
    const auto q = vector_from(rng);
    EXPECT_TRUE(c.search(q, 5, 20).empty());
    for (int round = 0; round < 3; ++round) {
        std::vector<Record> batch;
        std::vector<std::uint64_t> ids;
        for (std::uint64_t id = 0; id < 100; ++id) {
            batch.push_back(record_from(rng, id));
            ids.push_back(id);
        }
        c.upsert(batch);
        EXPECT_EQ(c.search(q, 100, 100).size(), 100U);
        EXPECT_EQ(c.remove(ids), 100U);
        c.compact();
        EXPECT_EQ(c.verify(), "");
        EXPECT_TRUE(c.search(q, 5, 20).empty());
    }
}

TEST(Collection, RefusesBadInputWithoutChangingAnything) {
    Collection c(config(10, Metric::Cosine));
    std::uint64_t rng = 43;
    std::vector<Record> good;
    for (std::uint64_t id = 0; id < 8; ++id) good.push_back(record_from(rng, id));
    c.upsert(good);
    const std::uint64_t before = c.state_hash();
    const auto refused = [&](std::vector<float> v) {
        const Record both[] = {record_from(rng, 20), {.id = 21, .vector = std::move(v)}};
        EXPECT_THROW(c.upsert(both), std::invalid_argument);
    };
    refused(std::vector<float>(kDim + 1, 1.0f));
    refused(std::vector<float>(kDim, 0.0f));
    std::vector<float> nan(kDim, 1.0f);
    nan[3] = std::numeric_limits<float>::quiet_NaN();
    refused(nan);
    EXPECT_THROW((void)c.search(nan, 1, 10), std::invalid_argument);
    std::vector<Record> many;
    for (std::uint64_t id = 30; id < 33; ++id) many.push_back(record_from(rng, id));
    EXPECT_THROW(c.upsert(many), std::length_error);
    EXPECT_EQ(c.remove(std::vector<std::uint64_t>{99}), 0U);
    EXPECT_EQ(c.state_hash(), before);
    EXPECT_THROW(Collection(config(0)), std::invalid_argument);
}

TEST(CollectionFiles, ReopeningGivesTheSameStateToTheByte) {
    const Dir dir("reopen");
    Collection reference(config(600));
    { auto created = Collection::create(dir, config(600)); }
    std::uint64_t n = 0;
    for (int round = 0; round < 6; ++round) {
        RecoveryReport report;
        auto c = Collection::open(dir, {.sync = false}, &report);
        EXPECT_EQ(report.dropped_bytes, 0U);
        ASSERT_EQ(c.state_hash(), reference.state_hash()) << round;
        for (int i = 0; i < 60; ++i) {
            ++n;
            change(c, n);
            change(reference, n);
        }
        if (round % 2 == 1) c.checkpoint();
        for (int i = 0; i < 20; ++i) {
            ++n;
            change(c, n);
            change(reference, n);
        }
        EXPECT_THROW((void)Collection::open(dir), std::runtime_error) << "opened twice at once";
    }
    EXPECT_THROW((void)Collection::create(dir, config(600)), std::runtime_error);
}

// The same bytes on every machine and compiler (D-015).
TEST(CollectionFiles, StateHashIsPinned) {
    Collection c(config(600, Metric::Cosine));
    for (std::uint64_t n = 1; n <= 300; ++n) change(c, n);
    EXPECT_EQ(c.state_hash(), 0x9C1FA1319AB05627ULL);
}

void copy_with(const fs::path& from, const fs::path& to, const std::string& log_name, const std::string& log_bytes) {
    fs::remove_all(to);
    fs::create_directories(to);
    for (const auto& e : fs::directory_iterator(from)) {
        if (e.path().extension() == ".lds") fs::copy_file(e.path(), to / e.path().filename());
    }
    std::ofstream(to / log_name, std::ios::binary) << log_bytes;
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

TEST(CollectionFiles, ALogCutAnywhereRecoversEveryWholeChange) {
    const Dir dir("cut");
    const Dir copy("cut-copy");
    std::vector<std::uint64_t> hashes;   // after each change
    std::vector<std::uint64_t> ends;     // where each change ends in the log
    {
        auto c = Collection::create(dir, config(100), {.sync = false});
        hashes.push_back(c.state_hash());
        ends.push_back(c.stats().log_bytes);
        for (std::uint64_t n = 1; n <= 8; ++n) {
            change(c, n);
            hashes.push_back(c.state_hash());
            ends.push_back(c.stats().log_bytes);
        }
    }
    const fs::path log = dir.only(".wal");
    const std::string bytes = slurp(log);
    ASSERT_EQ(bytes.size(), ends.back());
    for (std::size_t cut = 0; cut <= bytes.size(); cut += (cut < 30 || cut % 50 == 0 ? 1 : 7)) {
        copy_with(dir, copy, log.filename().string(), bytes.substr(0, cut));
        std::size_t whole = 0;
        while (whole + 1 < ends.size() && ends[whole + 1] <= cut) ++whole;
        RecoveryReport report;
        auto c = Collection::open(copy, {.sync = false}, &report);
        ASSERT_EQ(c.state_hash(), hashes[whole]) << "cut at " << cut;
        ASSERT_EQ(report.replayed, whole);
        // And it goes on from there.
        change(c, whole + 1);
        if (whole + 1 < hashes.size()) {
            ASSERT_EQ(c.state_hash(), hashes[whole + 1]) << "cut at " << cut;
        }
    }
}

TEST(CollectionFiles, DamageBeforeTheEndIsReportedNotSkipped) {
    const Dir dir("damage");
    const Dir copy("damage-copy");
    std::vector<std::uint64_t> ends;
    std::uint64_t before_last = 0;
    {
        auto c = Collection::create(dir, config(100), {.sync = false});
        for (std::uint64_t n = 1; n <= 6; ++n) {
            ends.push_back(c.stats().log_bytes);
            before_last = c.state_hash();
            change(c, n);
        }
    }
    const fs::path log = dir.only(".wal");
    const std::string bytes = slurp(log);
    for (std::size_t at = 0; at < bytes.size(); at += 5) {
        std::string bad = bytes;
        bad[at] = static_cast<char>(bad[at] ^ 0x10);
        copy_with(dir, copy, log.filename().string(), bad);
        if (at < ends.back()) {
            EXPECT_THROW((void)Collection::open(copy), std::runtime_error) << "byte " << at;
        } else {  // the last change can't be told from an unfinished one
            RecoveryReport report;
            const auto c = Collection::open(copy, {}, &report);
            EXPECT_EQ(c.state_hash(), before_last);
            EXPECT_EQ(report.dropped_bytes, bytes.size() - ends.back());
        }
    }
    const fs::path snapshot = dir.only(".lds");
    std::string bad = slurp(snapshot);
    bad[bad.size() / 2] = static_cast<char>(bad[bad.size() / 2] ^ 1);
    copy_with(dir, copy, log.filename().string(), bytes);
    std::ofstream(static_cast<const fs::path&>(copy) / snapshot.filename(), std::ios::binary) << bad;
    EXPECT_THROW((void)Collection::open(copy), std::runtime_error);
}

#ifndef _WIN32
// A child process makes changes and reports each one it was told is done; it is
// killed at a random moment. What it reported must be there when the directory is
// opened again, and the state must be exactly that of some prefix of the changes.
TEST(CollectionFiles, SurvivesBeingKilledInTheMiddleOfAWrite) {
    const Dir dir("kill");
    // A small log limit, so that some kills land in a checkpoint.
    const CollectionOptions options{.sync = false, .checkpoint_bytes = 20000};
    { auto c = Collection::create(dir, config(600), options); }
    Collection reference(config(600));
    std::uint64_t applied = 0;
    std::uint64_t rng = 71;
    std::uint64_t cut_short = 0;
    for (int round = 0; round < 40; ++round) {
        int pipe_ends[2];
        ASSERT_EQ(pipe(pipe_ends), 0);
        const pid_t child = fork();
        ASSERT_GE(child, 0);
        if (child == 0) {
            close(pipe_ends[0]);
            try {
                auto c = Collection::open(dir, options);
                for (std::uint64_t n = c.stats().sequence + 1;; ++n) {
                    change(c, n);
                    if (write(pipe_ends[1], &n, sizeof n) != sizeof n) _exit(3);
                }
            } catch (...) {
                _exit(2);
            }
        }
        close(pipe_ends[1]);
        std::uint64_t acknowledged = 0;
        // Wait for its first change, then a random moment up to 15 ms later.
        ASSERT_EQ(read(pipe_ends[0], &acknowledged, sizeof acknowledged), static_cast<ssize_t>(sizeof acknowledged));
        std::this_thread::sleep_for(std::chrono::microseconds(splitmix64(rng) % 15000));
        kill(child, SIGKILL);
        int status = 0;
        waitpid(child, &status, 0);
        ASSERT_TRUE(WIFSIGNALED(status)) << "the child stopped by itself, exit " << WEXITSTATUS(status);
        for (std::uint64_t n = 0; read(pipe_ends[0], &n, sizeof n) == static_cast<ssize_t>(sizeof n);) acknowledged = n;
        close(pipe_ends[0]);

        RecoveryReport report;
        const auto c = Collection::open(dir, options, &report);
        cut_short += report.dropped_bytes > 0 ? 1 : 0;
        const std::uint64_t now = c.stats().sequence;
        ASSERT_GE(now, acknowledged) << "a change that was reported done is missing";
        ASSERT_LE(now, acknowledged + 1);
        while (applied < now) change(reference, ++applied);
        ASSERT_EQ(c.state_hash(), reference.state_hash()) << "round " << round << ", change " << now;
        ASSERT_EQ(c.verify(), "");
    }
    std::printf("[ info     ] killed 40 times over %llu changes; %llu left an unfinished record\n",
                static_cast<unsigned long long>(applied), static_cast<unsigned long long>(cut_short));
}
#endif

// Run under ThreadSanitizer in CI. Readers search while one writer inserts,
// replaces, removes and compacts.
TEST(CollectionThreads, SearchesStayCorrectWhileTheCollectionChanges) {
    Collection c(config(1500));
    std::uint64_t rng = 53;
    // Records 0 to 299 never change. Label 9 marks them.
    Model steady;
    std::vector<Record> batch;
    for (std::uint64_t id = 0; id < 300; ++id) {
        Record r = record_from(rng, id);
        r.labels.push_back(9);
        steady[id] = r;
        batch.push_back(r);
    }
    c.upsert(batch);

    // Ids at 1000 and up arrive in tens and leave in the same order. All ids in
    // [gone, there) are visible at any moment, and none below `gone` ever again.
    std::atomic<std::uint64_t> gone{1000};
    std::atomic<std::uint64_t> there{1000};
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> searches{0};
    std::atomic<std::uint64_t> misses{0};
    std::vector<std::jthread> readers;
    for (unsigned t = 0; t < 4; ++t) {
        readers.emplace_back([&, t] {
            std::uint64_t mine = 100 + t;
            while (!stop.load()) {
                // A record that never changes is found by its own vector.
                const std::uint64_t id = splitmix64(mine) % 300;
                const std::uint64_t dead_before = gone.load();
                const auto hits = c.search(steady.at(id).vector, 5, 60, {}, {.navigate_rate = 0.0});
                if (hits.empty() || hits[0].id != id) misses.fetch_add(1);
                std::set<std::uint64_t> seen;
                for (const Hit& h : hits) {
                    EXPECT_TRUE(h.id < 300 || h.id >= dead_before) << "a removed record came back: " << h.id;
                    EXPECT_TRUE(seen.insert(h.id).second) << "the same record twice";
                }
                const auto marked = c.search(vector_from(mine), 5, 60, {.all_of = {9}});
                EXPECT_EQ(marked.size(), 5U);
                for (const Hit& h : marked) EXPECT_LT(h.id, 300U);
                const auto r = c.get(id);
                EXPECT_TRUE(r && r->vector == steady.at(id).vector);
                searches.fetch_add(2);
            }
        });
    }
    for (int round = 0; round < 250; ++round) {
        batch.clear();
        for (int i = 0; i < 10; ++i) batch.push_back(record_from(rng, there.load() + static_cast<std::uint64_t>(i)));
        c.upsert(batch);
        there.fetch_add(10);
        if (there.load() - gone.load() > 500) {
            std::vector<std::uint64_t> ids;
            for (std::uint64_t id = gone.load(); ids.size() < 10; ++id) ids.push_back(id);
            EXPECT_EQ(c.remove(ids), 10U);
            gone.fetch_add(10);
        }
    }
    stop.store(true);
    readers.clear();
    EXPECT_EQ(c.verify(), "");
    EXPECT_GT(c.stats().compactions, 5U);
    std::printf("[ info     ] %llu searches during 250 inserts and %llu compactions; %llu missed the exact match\n",
                static_cast<unsigned long long>(searches.load()),
                static_cast<unsigned long long>(c.stats().compactions), static_cast<unsigned long long>(misses.load()));
    EXPECT_LE(misses.load() * 200, searches.load());  // the graph is approximate: at most 1%
}

}  // namespace
