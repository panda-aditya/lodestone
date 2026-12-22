// Measures a collection the way D-075 fixes it: what durability costs a write,
// what a busy writer costs a search, whether recall holds as records are
// replaced, and how long opening after a crash takes. Prints one JSON object.
//
//   lodestone_bench_service --base base.fbin --queries query.fbin --dir EMPTY_DIR
//       [--records 200000] [--metric l2] [--writer-cpu 0] [--reader-cpu 2]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

#include "lodestone/bin_io.hpp"
#include "lodestone/collection.hpp"
#include "lodestone/exact_search.hpp"

namespace {

using namespace lodestone;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr std::size_t kK = 10;
constexpr std::size_t kEf = 100;
constexpr std::size_t kBatch = 1000;

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

void pin([[maybe_unused]] int cpu) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<unsigned>(cpu), &set);
    if (sched_setaffinity(0, sizeof set, &set) != 0) std::fprintf(stderr, "warning: could not pin to CPU %d\n", cpu);
#endif
}

struct Summary {
    std::size_t n = 0;
    double p50 = 0, p99 = 0, max = 0, mean = 0;
};
Summary summarise(std::vector<double> us) {
    Summary s;
    if (us.empty()) return s;
    std::sort(us.begin(), us.end());
    s.n = us.size();
    s.p50 = us[us.size() / 2];
    s.p99 = us[us.size() * 99 / 100];
    s.max = us.back();
    for (const double x : us) s.mean += x / static_cast<double>(us.size());
    return s;
}
void print(const char* name, const Summary& s) {
    std::printf("  \"%s\": {\"n\": %zu, \"p50_us\": %.2f, \"p99_us\": %.2f, \"max_us\": %.2f, \"mean_us\": %.2f},\n", name, s.n,
                s.p50, s.p99, s.max, s.mean);
    std::fflush(stdout);
}
void print(const char* name, double v) {
    std::printf("  \"%s\": %.6g,\n", name, v);
    std::fflush(stdout);
}

struct Bench {
    Matrix<float> base;     // twice as many rows as records
    Matrix<float> queries;
    std::size_t records;
    Metric metric;

    [[nodiscard]] Record record(std::size_t row) const {
        const auto v = base.row(row);
        return {.id = row, .vector = {v.begin(), v.end()}};
    }
    void insert(Collection& c, std::size_t first, std::size_t last) const {
        std::vector<Record> batch;
        for (std::size_t at = first; at < last;) {
            batch.clear();
            for (; at < last && batch.size() < kBatch; ++at) batch.push_back(record(at));
            c.upsert(batch);
        }
    }
    [[nodiscard]] CollectionConfig config() const {
        return {.dim = base.cols, .metric = metric, .hnsw = {.M = 16, .ef_construction = 200, .seed = 0},
                .capacity = records + records / 4};
    }
    // recall@10 over all queries when the live records are rows [first, first + records).
    [[nodiscard]] double recall(const Collection& c, std::size_t first) const {
        const float* from = base.data.data() + first * base.cols;
        Matrix<float> live{records, base.cols, {from, from + records * base.cols}};
        Matrix<float> q = queries;
        prepare_for_metric(metric, live);
        prepare_for_metric(metric, q);
        const KnnResult truth = exact_knn(live, q, metric, kK, 8);
        std::size_t found = 0;
        for (std::size_t i = 0; i < queries.rows; ++i) {
            std::unordered_set<std::uint64_t> want;
            for (std::size_t j = 0; j < kK; ++j) want.insert(truth.row(i)[j].id + first);
            for (const Hit& h : c.search(queries.row(i), kK, kEf)) found += want.count(h.id);
        }
        return static_cast<double>(found) / static_cast<double>(queries.rows * kK);
    }
    // Every query once per pass; stops early once `stop` is set.
    [[nodiscard]] std::vector<double> time_searches(const Collection& c, int passes, const std::atomic<bool>* stop) const {
        std::vector<double> us;
        for (int p = 0; stop != nullptr ? !stop->load() : p < passes; ++p) {
            for (std::size_t i = 0; i < queries.rows; ++i) {
                const auto t = Clock::now();
                const auto hits = c.search(queries.row(i), kK, kEf);
                us.push_back(seconds_since(t) * 1e6);
                if (hits.size() != kK) std::abort();
            }
        }
        return us;
    }
};

std::uint64_t size_of(const fs::path& dir, const char* extension) {
    std::uint64_t n = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() == extension) n += e.file_size();
    }
    return n;
}

int run(int argc, char** argv) {
    fs::path base_path, query_path, dir;
    std::size_t records = 200000;
    Metric metric = Metric::L2;
    int writer_cpu = 0, reader_cpu = 2;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const char* v = argv[i + 1];
        if (flag == "--base") base_path = v;
        else if (flag == "--queries") query_path = v;
        else if (flag == "--dir") dir = v;
        else if (flag == "--records") records = std::strtoull(v, nullptr, 10);
        else if (flag == "--writer-cpu") writer_cpu = std::atoi(v);
        else if (flag == "--reader-cpu") reader_cpu = std::atoi(v);
        else if (flag == "--metric") metric = std::string(v) == "cosine" ? Metric::Cosine : Metric::L2;
        else { std::fprintf(stderr, "unknown flag %s\n", flag.c_str()); return 2; }
    }
    if (base_path.empty() || query_path.empty() || dir.empty()) { std::fprintf(stderr, "need --base, --queries and --dir\n"); return 2; }
    const Bench b{read_fbin(base_path, 0, 2 * records), read_fbin(query_path, 0, 1000), records, metric};
    if (b.base.rows != 2 * records) { std::fprintf(stderr, "the base has too few rows\n"); return 2; }
    const CollectionOptions keep_log{.sync = true, .checkpoint_bytes = 0};
    pin(writer_cpu);

    std::printf("{\n");
    print("records", static_cast<double>(records));
    print("dim", static_cast<double>(b.base.cols));
    print("queries", static_cast<double>(b.queries.rows));

    // 1. Load in batches, each forced to disk.
    std::optional<Collection> c(Collection::create(dir, b.config(), keep_log));
    auto t = Clock::now();
    b.insert(*c, 0, records);
    print("load_seconds", seconds_since(t));
    print("log_bytes", static_cast<double>(size_of(dir, ".wal")));
    const std::uint64_t hash = c->state_hash();

    // 2. Opening: from the log alone, then from a snapshot.
    c.reset();
    t = Clock::now();
    c.emplace(Collection::open(dir, keep_log));
    print("open_from_log_seconds", seconds_since(t));
    if (c->state_hash() != hash) { std::fprintf(stderr, "recovery gave another state\n"); return 1; }
    t = Clock::now();
    c->checkpoint();
    print("checkpoint_seconds", seconds_since(t));
    print("snapshot_bytes", static_cast<double>(size_of(dir, ".lds")));
    std::vector<double> opens;
    for (int i = 0; i < 3; ++i) {
        c.reset();
        t = Clock::now();
        c.emplace(Collection::open(dir, keep_log));
        opens.push_back(seconds_since(t));
    }
    std::sort(opens.begin(), opens.end());
    print("open_from_snapshot_seconds", opens[1]);
    if (c->state_hash() != hash) { std::fprintf(stderr, "the snapshot gave another state\n"); return 1; }

    // 3. One record per change, replacing records in place, with and without
    //    forcing the log to disk.
    for (const bool sync : {true, false}) {
        c.reset();
        c.emplace(Collection::open(dir, {.sync = sync, .checkpoint_bytes = 0}));
        std::vector<double> us;
        for (std::size_t i = 0; i < 2000; ++i) {
            const Record r[] = {b.record((sync ? 0 : 2000) + i)};
            const auto start = Clock::now();
            c->upsert(r);
            us.push_back(seconds_since(start) * 1e6);
        }
        print(sync ? "single_write_synced" : "single_write_unsynced", summarise(us));
    }
    c->compact();

    // 4. Searches on one core, alone and beside a writer that never pauses.
    std::vector<double> alone;
    std::jthread([&] { pin(reader_cpu); (void)b.time_searches(*c, 1, nullptr); alone = b.time_searches(*c, 5, nullptr); }).join();
    print("search_alone", summarise(alone));
    print("recall_before_churn", b.recall(*c, 0));

    // 5. Replace every record, oldest first, 1,000 at a time.
    std::atomic<bool> stop{false};
    std::vector<double> beside;
    std::jthread reader([&] { pin(reader_cpu); beside = b.time_searches(*c, 0, &stop); });
    std::vector<double> removes, inserts;
    t = Clock::now();
    for (std::size_t done = 0; done < records; done += kBatch) {
        std::vector<std::uint64_t> gone;
        for (std::size_t i = 0; i < kBatch; ++i) gone.push_back(done + i);
        auto start = Clock::now();
        if (c->remove(gone) != kBatch) std::abort();
        removes.push_back(seconds_since(start) * 1e6);
        start = Clock::now();
        b.insert(*c, records + done, records + done + kBatch);
        inserts.push_back(seconds_since(start) * 1e6);
    }
    print("churn_seconds", seconds_since(t));
    stop.store(true);
    reader.join();
    print("search_beside_writer", summarise(beside));
    print("remove_1000", summarise(removes));  // the largest include a compaction
    print("insert_1000", summarise(inserts));
    print("compactions", static_cast<double>(c->stats().compactions));
    if (const std::string problem = c->verify(); !problem.empty()) { std::fprintf(stderr, "%s\n", problem.c_str()); return 1; }
    print("recall_after_churn", b.recall(*c, records));

    // 6. The same live records in a new collection.
    Collection fresh(b.config());
    b.insert(fresh, records, 2 * records);
    std::printf("  \"recall_fresh\": %.6g\n}\n", b.recall(fresh, records));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
