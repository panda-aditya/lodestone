// lodestone_bench_hnsw: build an HNSW index with Lodestone or hnswlib, then
// sweep ef and measure recall@k and single-threaded queries per second, by
// the method in docs/BENCHMARKING.md.
//
//   lodestone_bench_hnsw --data DIR --metric l2|cosine --lib lodestone|hnswlib
//       --M 16 --ef-construction 200 [--seed 0] [--build-threads 8]
//       [--ef 10,20,40] [--k 10] [--repeats 5] [--search-cpu 2]
//
// DIR holds base.fbin, query.fbin, gt.ibin and gt_dist.fbin (from
// lodestone_ground_truth). Output is JSON lines on stdout: one "build" line,
// then one "search" line per ef.
//
// Recall@k follows D-035: a returned id counts if its distance to the query,
// recomputed with Lodestone's kernels, is at most the k-th exact distance.
// Both libraries are scored this way, from the ids they return.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include "hnswlib_adapter.hpp"
#include "lodestone/bin_io.hpp"
#include "lodestone/build_info.hpp"
#include "lodestone/distance.hpp"
#include "lodestone/exact_search.hpp"
#include "lodestone/hnsw.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Args {
    std::filesystem::path data;
    lodestone::Metric metric = lodestone::Metric::L2;
    std::string lib;
    std::uint32_t m = 16;
    std::uint32_t ef_construction = 200;
    std::uint64_t seed = 0;
    unsigned build_threads = 8;
    std::vector<std::size_t> efs{10, 20, 40, 80, 160};
    std::size_t k = 10;
    int repeats = 5;
    int search_cpu = -1;
};

[[noreturn]] void usage(const char* error) {
    std::fprintf(stderr,
                 "error: %s\nusage: lodestone_bench_hnsw --data DIR --metric l2|cosine "
                 "--lib lodestone|hnswlib --M M --ef-construction EF [--seed S] "
                 "[--build-threads N] [--ef 10,20,...] [--k K] [--repeats R] [--search-cpu C]\n",
                 error);
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (i + 1 >= argc) usage("missing value after a flag");
        const std::string value = argv[++i];
        if (flag == "--data") a.data = value;
        else if (flag == "--lib") a.lib = value;
        else if (flag == "--M") a.m = static_cast<std::uint32_t>(std::stoul(value));
        else if (flag == "--ef-construction") a.ef_construction = static_cast<std::uint32_t>(std::stoul(value));
        else if (flag == "--seed") a.seed = std::stoull(value);
        else if (flag == "--build-threads") a.build_threads = static_cast<unsigned>(std::stoul(value));
        else if (flag == "--k") a.k = std::stoul(value);
        else if (flag == "--repeats") a.repeats = std::stoi(value);
        else if (flag == "--search-cpu") a.search_cpu = std::stoi(value);
        else if (flag == "--ef") {
            a.efs.clear();
            std::stringstream ss(value);
            for (std::string item; std::getline(ss, item, ',');) a.efs.push_back(std::stoul(item));
        } else if (flag == "--metric") {
            if (value == "l2") a.metric = lodestone::Metric::L2;
            else if (value == "cosine") a.metric = lodestone::Metric::Cosine;
            else usage("metric must be l2 or cosine");
        } else {
            usage("unknown flag");
        }
    }
    if (a.data.empty()) usage("--data is required");
    if (a.lib != "lodestone" && a.lib != "hnswlib") usage("--lib must be lodestone or hnswlib");
    if (a.repeats < 1 || a.efs.empty() || a.k == 0) usage("need k >= 1, repeats >= 1 and at least one ef");
    return a;
}

// Runs the search phase on one core, so the timed thread never migrates.
void pin_to_cpu(int cpu) {
    if (cpu < 0) return;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
        std::fprintf(stderr, "error: cannot pin to cpu %d\n", cpu);
        std::exit(1);
    }
#else
    std::fprintf(stderr, "warning: --search-cpu is only supported on Linux; not pinned\n");
#endif
}

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

const char* metric_name(lodestone::Metric m) { return m == lodestone::Metric::L2 ? "l2" : "cosine"; }

int run(const Args& a) {
    const auto base_raw = lodestone::read_fbin(a.data / "base.fbin");
    const auto queries_raw = lodestone::read_fbin(a.data / "query.fbin");
    const auto gt = lodestone::read_ibin(a.data / "gt.ibin");
    const auto gt_dist = lodestone::read_fbin(a.data / "gt_dist.fbin");
    if (gt.rows != queries_raw.rows || gt.cols < a.k || gt_dist.cols != gt.cols) {
        std::fprintf(stderr, "error: ground truth does not match the queries or has fewer than k columns\n");
        return 1;
    }
    // Normalised copies for cosine, exactly as lodestone_ground_truth makes them.
    auto base = base_raw;
    auto queries = queries_raw;
    lodestone::prepare_for_metric(a.metric, base);
    lodestone::prepare_for_metric(a.metric, queries);
    const std::size_t dim = base.cols;
    const std::size_t nq = queries.rows;

    // Build.
    std::optional<lodestone::HnswIndex> ours;
    std::optional<lodestone::bench::HnswlibIndex> theirs;
    const auto t0 = Clock::now();
    if (a.lib == "lodestone") {
        ours.emplace(dim, a.metric, lodestone::HnswParams{a.m, a.ef_construction, a.seed}, base.rows);
        ours->add_all(base_raw, a.build_threads);
    } else {
        theirs.emplace(dim, a.metric == lodestone::Metric::Cosine, base.rows, a.m, a.ef_construction, a.seed);
        theirs->add_all(base.data.data(), base.rows, a.build_threads);
    }
    const double build_s = seconds_since(t0);
    const std::size_t memory = ours ? ours->memory_bytes() : theirs->memory_bytes();
    const auto info = lodestone::build_info();
    std::printf(
        "{\"type\":\"build\",\"lib\":\"%s\",\"dataset\":\"%s\",\"metric\":\"%s\",\"n\":%zu,\"dim\":%zu,"
        "\"M\":%u,\"ef_construction\":%u,\"seed\":%llu,\"build_threads\":%u,\"build_seconds\":%.3f,"
        "\"index_bytes\":%zu,\"lodestone_kernels\":\"%s\",\"compiler\":\"%s\",\"build_type\":\"%s\"}\n",
        a.lib.c_str(), a.data.filename().string().c_str(), metric_name(a.metric), base.rows, dim, a.m,
        a.ef_construction, static_cast<unsigned long long>(a.seed), a.build_threads, build_s, memory,
        std::string(lodestone::to_string(lodestone::active_isa())).c_str(), std::string(info.compiler).c_str(),
        std::string(info.build_type).c_str());
    std::fflush(stdout);

    // Search: one thread, pinned.
    pin_to_cpu(a.search_cpu);
    std::vector<std::uint32_t> ids(nq * a.k);
    std::vector<std::uint32_t> found(nq);
    std::uint64_t checksum = 0;  // keeps the compiler from dropping a pass
    const auto pass = [&](std::size_t ef) {
        const auto start = Clock::now();
        if (ours) {
            for (std::size_t q = 0; q < nq; ++q) {
                const auto r = ours->search(queries_raw.row(q), a.k, ef);
                found[q] = static_cast<std::uint32_t>(r.size());
                for (std::size_t j = 0; j < r.size(); ++j) ids[q * a.k + j] = r[j].id;
            }
        } else {
            theirs->set_ef(ef);
            for (std::size_t q = 0; q < nq; ++q) {
                found[q] = static_cast<std::uint32_t>(theirs->search(queries.row(q).data(), a.k, ids.data() + q * a.k));
            }
        }
        const double s = seconds_since(start);
        checksum += ids[0] + found[nq - 1];
        return s;
    };

    for (const std::size_t ef : a.efs) {
        pass(ef);  // warm-up, discarded
        std::vector<double> qps;
        for (int r = 0; r < a.repeats; ++r) qps.push_back(static_cast<double>(nq) / pass(ef));
        // Recall of the last pass (every pass returns the same ids: search is deterministic).
        std::size_t hits = 0;
        for (std::size_t q = 0; q < nq; ++q) {
            const float kth = gt_dist.row(q)[a.k - 1];
            for (std::size_t j = 0; j < found[q]; ++j) {
                const std::uint32_t id = ids[q * a.k + j];
                hits += lodestone::distance(a.metric, queries.row(q).data(), base.row(id).data(), dim) <= kth;
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(nq * a.k);
        std::printf(
            "{\"type\":\"search\",\"lib\":\"%s\",\"dataset\":\"%s\",\"M\":%u,\"ef_construction\":%u,"
            "\"ef\":%zu,\"k\":%zu,\"queries\":%zu,\"recall\":%.6f,\"qps_median\":%.1f,\"qps_min\":%.1f,"
            "\"qps_max\":%.1f,\"repeats\":%d,\"search_cpu\":%d}\n",
            a.lib.c_str(), a.data.filename().string().c_str(), a.m, a.ef_construction, ef, a.k, nq, recall,
            median(qps), *std::min_element(qps.begin(), qps.end()), *std::max_element(qps.begin(), qps.end()),
            a.repeats, a.search_cpu);
        std::fflush(stdout);
    }
    std::fprintf(stderr, "checksum %llu\n", static_cast<unsigned long long>(checksum));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
