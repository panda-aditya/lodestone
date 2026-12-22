// The filtered-search benchmark (docs/FILTERED_SEARCH.md section 5).
//
//   lodestone_bench_filter gt --data DIR --metric l2|cosine --workload W [--values NAME] [--k 10]
//       Exact filtered ground truth for every line of DIR/filters/W.jsonl:
//       W.gt.ibin (ids, -1 where fewer than k pass), W.gt_dist.fbin and
//       W.count.i64bin (how many vectors pass each line's filter).
//
//   lodestone_bench_filter search --data DIR --metric l2|cosine --workload W [--values NAME]
//       --split calib|test [--levels 0.01,0.001] [--methods planner,traverse2,hnswlib,...]
//       [--ef 10,16,...] [--threshold T] [--probe-limit K] [--navigate-rate R]
//       [--expansion 2] [--m 32] ...
//       Times each method on the selected lines, one JSON line per (level,
//       method, ef). Methods:
//         planner     Lodestone's planner: exact-scan threshold T, and with
//                     --probe-limit or --navigate-rate the probe rule of
//                     section 4.7 (planner v2)
//         traverse1/2 Lodestone's traversal only, expansion 1 or 2
//         navigate    Lodestone's navigating search only (section 4.7)
//         exact       Lodestone's exact scan only (once per level; ef unused)
//         probe       the planner's descent and probe alone, to time them
//                     (once per level; returns nothing, so its recall is 0)
//         postfilter  Lodestone's unfiltered search for k' = ceil(2k / s) ids, then filtered
//         hnswlib     hnswlib v0.8.0 with its filter callback over the same allow set
//         acorn-gamma, acorn-1
//                     the ACORN authors' FAISS fork (D-045), when built with
//                     LODESTONE_ACORN_DIR; their filter map is filled outside the timing
//       --stop-recall R stops a method climbing ef once a point reaches recall R
//       (D-052); the planner also stops once every query went to the exact scan.
//       Timed passes rotate the method order (D-043). Allow sets are built
//       before timing and shared by every method; the time to build them is
//       reported separately per level, as allow_us.
//       --sample-skip N passes over the first N lines of each level in the
//       D-048 hash order before taking --max-queries, so a second test run can
//       use lines the first never ran (D-053).
//       --per-query FILE also writes, for the calibration replay (D-055), each
//       query's hits and median search time for every (level, method, ef),
//       and per level each query's passing count and probe.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "hnswlib_adapter.hpp"
#if defined(LODESTONE_WITH_FAISS)
#include "faiss_adapter.hpp"
#endif
#include "lodestone/bin_io.hpp"
#include "lodestone/build_info.hpp"
#include "lodestone/distance.hpp"
#include "lodestone/exact_search.hpp"
#include "lodestone/filter.hpp"
#include "lodestone/hnsw.hpp"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using lodestone::AllowSet;
using lodestone::Filter;
using lodestone::FilterIndex;
using lodestone::Matrix;
using lodestone::Metric;
using lodestone::Neighbor;

// ---- Arguments ----------------------------------------------------------------

std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream in(s);
    for (std::string item; std::getline(in, item, ',');) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

struct Args {
    std::string mode;
    fs::path data;
    Metric metric = Metric::L2;
    std::string workload;
    std::string values;  // values file stem in DIR/filters, e.g. values-rand; empty for none
    std::size_t k = 10;
    unsigned threads = 0;
    std::string split = "calib";
    std::size_t calib = 1000;  // queries with index below this are the calibration set
    std::vector<double> levels;  // empty: every level in the file
    std::vector<std::string> methods{"planner", "hnswlib"};
    std::vector<std::size_t> efs{10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096};
    std::size_t threshold = 0;
    double probe_limit = 0.0;    // planner v2's K; 0 = off
    double navigate_rate = 2.0;  // planner v2's tau; above 1 = never
    std::size_t sample_skip = 0;
    fs::path per_query;
    int expansion = 2;
    std::uint32_t m = 32;
    std::uint32_t ef_construction = 200;
    std::uint64_t seed = 0;
    unsigned build_threads = 8;
    int repeats = 5;
    int search_cpu = -1;
    double max_pass_seconds = 60.0;  // a method stops climbing ef once a pass takes longer
    std::size_t max_queries = 0;     // per level; 0 keeps every line of the split (D-048)
    // D-052: a method stops climbing ef once a point reaches this recall (0 = never). No
    // reported figure needs a point beyond the first one at or above 0.99.
    double stop_recall = 0.0;
    double settle_seconds = 0.0;  // idle time between loading and the first timed point (D-078)
};

Args parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("usage: lodestone_bench_filter gt|search --data DIR ...");
    Args a;
    a.mode = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const std::string value = argv[i + 1];
        if (flag == "--data") a.data = value;
        else if (flag == "--metric") {
            if (value == "l2") a.metric = Metric::L2;
            else if (value == "cosine") a.metric = Metric::Cosine;
            else throw std::invalid_argument("--metric must be l2 or cosine");
        } else if (flag == "--workload") a.workload = value;
        else if (flag == "--values") a.values = value;
        else if (flag == "--k") a.k = std::stoul(value);
        else if (flag == "--threads") a.threads = static_cast<unsigned>(std::stoul(value));
        else if (flag == "--split") a.split = value;
        else if (flag == "--calib") a.calib = std::stoul(value);
        else if (flag == "--levels") {
            a.levels.clear();
            for (const auto& s : split_list(value)) a.levels.push_back(std::stod(s));
        } else if (flag == "--methods") a.methods = split_list(value);
        else if (flag == "--ef") {
            a.efs.clear();
            for (const auto& s : split_list(value)) a.efs.push_back(std::stoul(s));
        } else if (flag == "--threshold") a.threshold = std::stoul(value);
        else if (flag == "--probe-limit") a.probe_limit = std::stod(value);
        else if (flag == "--navigate-rate") a.navigate_rate = std::stod(value);
        else if (flag == "--sample-skip") a.sample_skip = std::stoul(value);
        else if (flag == "--per-query") a.per_query = value;
        else if (flag == "--expansion") a.expansion = std::stoi(value);
        else if (flag == "--m") a.m = static_cast<std::uint32_t>(std::stoul(value));
        else if (flag == "--ef-construction") a.ef_construction = static_cast<std::uint32_t>(std::stoul(value));
        else if (flag == "--seed") a.seed = std::stoull(value);
        else if (flag == "--build-threads") a.build_threads = static_cast<unsigned>(std::stoul(value));
        else if (flag == "--repeats") a.repeats = std::stoi(value);
        else if (flag == "--search-cpu") a.search_cpu = std::stoi(value);
        else if (flag == "--max-pass-seconds") a.max_pass_seconds = std::stod(value);
        else if (flag == "--max-queries") a.max_queries = std::stoul(value);
        else if (flag == "--stop-recall") a.stop_recall = std::stod(value);
        else if (flag == "--settle-seconds") a.settle_seconds = std::stod(value);
        else throw std::invalid_argument("unknown flag " + flag);
    }
    if (a.data.empty() || a.workload.empty()) throw std::invalid_argument("--data and --workload are required");
    if (a.split != "calib" && a.split != "test" && a.split != "all") {
        throw std::invalid_argument("--split must be calib, test or all");
    }
    return a;
}

// ---- Workload lines -----------------------------------------------------------

struct Line {
    std::size_t q = 0;
    double level = 0;
    Filter filter;
    std::string key;  // the predicate as text, for sharing allow sets
};

// Parses the fixed shape the generator writes:
// {"q":1,"level":0.01,"any_of":[3],"all_of":[1,2],"range":[lo,hi]}
std::vector<std::int64_t> int_list(const std::string& s, const std::string& name) {
    std::vector<std::int64_t> out;
    const auto at = s.find("\"" + name + "\":[");
    if (at == std::string::npos) return out;
    std::size_t p = at + name.size() + 4;
    const std::size_t end = s.find(']', p);
    std::stringstream in(s.substr(p, end - p));
    for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoll(item));
    return out;
}

double number(const std::string& s, const std::string& name) {
    const auto at = s.find("\"" + name + "\":");
    if (at == std::string::npos) throw std::runtime_error("workload line without " + name + ": " + s);
    return std::stod(s.substr(at + name.size() + 3));
}

std::vector<Line> read_lines(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::vector<Line> out;
    for (std::string s; std::getline(in, s);) {
        if (s.empty()) continue;
        Line l;
        l.q = static_cast<std::size_t>(number(s, "q"));
        l.level = number(s, "level");
        for (const auto v : int_list(s, "any_of")) l.filter.any_of.push_back(static_cast<std::uint32_t>(v));
        for (const auto v : int_list(s, "all_of")) l.filter.all_of.push_back(static_cast<std::uint32_t>(v));
        const auto r = int_list(s, "range");
        if (r.size() == 2) l.filter.range = std::pair<std::int64_t, std::int64_t>{r[0], r[1]};
        const auto brace = s.find("\"level\"");
        const auto after = s.find(',', brace);
        l.key = s.substr(after + 1);
        out.push_back(std::move(l));
    }
    return out;
}

// ---- Helpers -------------------------------------------------------------------

void pin_to_cpu(int cpu) {
#if defined(__linux__)
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) throw std::runtime_error("cannot pin to the search CPU");
#else
    (void)cpu;
#endif
}

// Asks the system to forget its cached copy of a file already loaded. An index over
// 1M x 768 takes 3.3 GB, and a cached copy of its file doubles that; past what the
// laptop has free, Windows pages WSL2's memory out (D-078).
void drop_file_cache(const fs::path& path) {
#if defined(__linux__)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
#else
    (void)path;
#endif
}

// HnswIndex::load without its private copy of the file: the pages stay the
// system's to reclaim, so loading fits under a memory cap (D-078).
lodestone::HnswIndex load_index(const fs::path& path) {
#if defined(__linux__)
    const std::size_t size = fs::file_size(path);
    const int fd = ::open(path.c_str(), O_RDONLY);
    void* const map = fd < 0 ? MAP_FAILED : ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (fd >= 0) ::close(fd);
    if (map == MAP_FAILED) throw std::runtime_error("cannot map " + path.string());
    const std::unique_ptr<void, std::function<void(void*)>> unmap(map, [size](void* p) { ::munmap(p, size); });
    return lodestone::HnswIndex::deserialize({static_cast<const std::byte*>(map), size});
#else
    return lodestone::HnswIndex::load(path);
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

std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

FilterIndex load_attributes(const Args& a) {
    const fs::path dir = a.data / "filters";
    std::vector<std::int64_t> values;
    if (!a.values.empty()) values = lodestone::read_i64bin(dir / (a.values + ".i64bin"));
    return FilterIndex(lodestone::read_spmat(dir / "labels.spmat"), std::move(values));
}

// The k nearest passing ids by exact comparison, ties by id.
std::vector<Neighbor> exact_filtered(const Matrix<float>& base, const float* q, Metric metric, std::size_t k,
                                     const AllowSet& allow) {
    std::vector<Neighbor> top;
    top.reserve(k + 1);
    allow.for_each([&](std::uint32_t id) {
        const Neighbor nb{lodestone::distance(metric, q, base.row(id).data(), base.cols), id};
        if (top.size() < k) {
            top.push_back(nb);
            std::push_heap(top.begin(), top.end());
        } else if (nb < top.front()) {
            std::pop_heap(top.begin(), top.end());
            top.back() = nb;
            std::push_heap(top.begin(), top.end());
        }
    });
    std::sort(top.begin(), top.end());
    return top;
}

// ---- gt -------------------------------------------------------------------------

int run_gt(const Args& a) {
    auto base = lodestone::read_fbin(a.data / "base.fbin");
    auto queries = lodestone::read_fbin(a.data / "query.fbin");
    lodestone::prepare_for_metric(a.metric, base);
    lodestone::prepare_for_metric(a.metric, queries);
    const FilterIndex attrs = load_attributes(a);
    if (attrs.size() != base.rows) throw std::runtime_error("attributes and base differ in size");
    const auto lines = read_lines(a.data / "filters" / (a.workload + ".jsonl"));

    Matrix<std::int32_t> ids{lines.size(), a.k, std::vector<std::int32_t>(lines.size() * a.k, -1)};
    Matrix<float> dists{lines.size(), a.k,
                        std::vector<float>(lines.size() * a.k, std::numeric_limits<float>::infinity())};
    std::vector<std::int64_t> counts(lines.size());
    std::atomic<std::size_t> next{0};
    const unsigned threads = a.threads != 0 ? a.threads : std::max(1U, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (std::size_t i = next.fetch_add(1); i < lines.size(); i = next.fetch_add(1)) {
                const AllowSet allow = attrs.allow(lines[i].filter);
                counts[i] = static_cast<std::int64_t>(allow.count());
                const auto top = exact_filtered(base, queries.row(lines[i].q).data(), a.metric, a.k, allow);
                for (std::size_t j = 0; j < top.size(); ++j) {
                    ids.data[i * a.k + j] = static_cast<std::int32_t>(top[j].id);
                    dists.data[i * a.k + j] = top[j].distance;
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    const fs::path stem = a.data / "filters" / a.workload;
    lodestone::write_ibin(fs::path(stem.string() + ".gt.ibin"), ids);
    lodestone::write_fbin(fs::path(stem.string() + ".gt_dist.fbin"), dists);
    lodestone::write_i64bin(fs::path(stem.string() + ".count.i64bin"), counts);
    std::fprintf(stderr, "%zu lines\n", lines.size());
    return 0;
}

// ---- search ---------------------------------------------------------------------

int run_search(const Args& a) {
    const auto queries_raw = lodestone::read_fbin(a.data / "query.fbin");
    auto queries = queries_raw;
    lodestone::prepare_for_metric(a.metric, queries);
    // The indexes keep their own copy of the vectors, so the file is read only
    // to build one and freed straight after: at 1M x 768 a copy is 3 GB.
    const auto header = lodestone::read_bin_header(a.data / "base.fbin", sizeof(float));
    const std::size_t n = header.rows;
    const std::size_t dim = header.cols;
    const auto prepared_base = [&] {
        auto base = lodestone::read_fbin(a.data / "base.fbin");
        lodestone::prepare_for_metric(a.metric, base);
        return base;
    };
    const FilterIndex attrs = load_attributes(a);
    if (attrs.size() != n) throw std::runtime_error("attributes and base differ in size");

    const fs::path stem = a.data / "filters" / a.workload;
    const auto all_lines = read_lines(stem.string() + ".jsonl");
    const auto gt_ids = lodestone::read_ibin(fs::path(stem.string() + ".gt.ibin"));
    const auto gt_dist = lodestone::read_fbin(fs::path(stem.string() + ".gt_dist.fbin"));
    const auto counts = lodestone::read_i64bin(fs::path(stem.string() + ".count.i64bin"));
    if (gt_ids.rows != all_lines.size() || gt_ids.cols < a.k || counts.size() != all_lines.size()) {
        throw std::runtime_error("ground truth does not match the workload; run gt first");
    }

    // Indexes are built once per setting and cached next to the data, so
    // every workload is searched on the same graph.
    const auto wants = [&](const char* m) { return std::find(a.methods.begin(), a.methods.end(), m) != a.methods.end(); };
    const bool want_ours = wants("planner") || wants("traverse1") || wants("traverse2") || wants("exact") ||
                           wants("postfilter") || wants("navigate") || wants("probe");
    const bool want_theirs = wants("hnswlib");
    const std::string tag = "M" + std::to_string(a.m) + "-efc" + std::to_string(a.ef_construction) + "-seed" +
                            std::to_string(a.seed);
    std::optional<lodestone::HnswIndex> ours;
    std::optional<lodestone::bench::HnswlibIndex> theirs;
    if (want_ours) {
        const fs::path p = a.data / "filters" / ("index-lodestone-" + tag + ".ldst");
        if (fs::exists(p)) {
            ours.emplace(load_index(p));
            drop_file_cache(p);
        } else {
            const auto t0 = Clock::now();
            ours.emplace(dim, a.metric, lodestone::HnswParams{a.m, a.ef_construction, a.seed}, n);
            ours->add_all(lodestone::read_fbin(a.data / "base.fbin"), a.build_threads);
            std::fprintf(stderr, "lodestone build %.1f s\n", seconds_since(t0));
            ours->save(p);
        }
    }
    if (want_theirs) {
        const fs::path p = a.data / "filters" / ("index-hnswlib-" + tag + ".bin");
        theirs.emplace(dim, a.metric == Metric::Cosine, n, a.m, a.ef_construction, a.seed);
        if (fs::exists(p)) {
            theirs->load(p, n);
            drop_file_cache(p);
        } else {
            const auto t0 = Clock::now();
            theirs->add_all(prepared_base().data.data(), n, a.build_threads);
            std::fprintf(stderr, "hnswlib build %.1f s\n", seconds_since(t0));
            theirs->save(p);
        }
    }

    // The ACORN fork's indexes (D-045), cached like the others.
#if defined(LODESTONE_WITH_FAISS)
    std::map<std::string, lodestone::bench::FaissIndex> faiss;
    for (const auto& mth : a.methods) {
        if (mth != "acorn-gamma" && mth != "acorn-1") continue;
        const auto kind = lodestone::bench::FaissIndex::kind_of(mth);
        const fs::path p = a.data / "filters" /
                           ("index-" + lodestone::bench::FaissIndex::tag(kind) + "-seed" + std::to_string(a.seed) + ".faiss");
        auto [it, inserted] = faiss.emplace(mth, lodestone::bench::FaissIndex(kind, dim, n));
        if (fs::exists(p)) {
            it->second.load(p);
        } else {
            const auto t0 = Clock::now();
            it->second.add_all(prepared_base().data.data(), n, a.build_threads);
            std::fprintf(stderr, "%s build %.1f s\n", mth.c_str(), seconds_since(t0));
            it->second.save(p);
        }
    }
#else
    for (const auto& mth : a.methods) {
        if (mth == "acorn-gamma" || mth == "acorn-1") {
            throw std::invalid_argument(mth + " needs a build configured with LODESTONE_ACORN_DIR");
        }
    }
#endif

    // Results are scored by their own distance to the query, read from whichever
    // index is loaded (each holds the same bits as the prepared base).
    std::optional<Matrix<float>> scoring;
    if (!ours && !theirs) scoring.emplace(prepared_base());
    const auto stored = [&](std::uint32_t id) -> const float* {
        if (ours) return ours->vector(id).data();
        return theirs ? theirs->vector(id) : scoring->row(id).data();
    };

    // Lines of the chosen split, grouped by level.
    std::map<double, std::vector<std::size_t>> by_level;
    for (std::size_t i = 0; i < all_lines.size(); ++i) {
        const bool calib = all_lines[i].q < a.calib;
        if (a.split == "calib" && !calib) continue;
        if (a.split == "test" && calib) continue;
        const double lv = all_lines[i].level;
        if (!a.levels.empty() &&
            std::none_of(a.levels.begin(), a.levels.end(), [&](double x) { return std::abs(x - lv) < 1e-12; })) {
            continue;
        }
        by_level[lv].push_back(i);
    }
    // D-048: at most max_queries lines per level, chosen by a fixed hash of
    // the line number so every method and every run sees the same sample.
    if (a.max_queries > 0 || a.sample_skip > 0) {
        const auto hash = [](std::uint64_t x) {  // SplitMix64's finaliser
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        };
        for (auto& [lv, rows] : by_level) {
            if (a.sample_skip == 0 && rows.size() <= a.max_queries) continue;  // max_queries > 0 here
            std::sort(rows.begin(), rows.end(), [&](std::size_t x, std::size_t y) {
                return std::pair{hash(x), x} < std::pair{hash(y), y};
            });
            // D-053: a second sample starts where the first one ended.
            rows.erase(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(std::min(a.sample_skip, rows.size())));
            if (a.max_queries > 0 && rows.size() > a.max_queries) rows.resize(a.max_queries);
            std::sort(rows.begin(), rows.end());
        }
    }

    pin_to_cpu(a.search_cpu);
    std::uint64_t checksum = 0;
    bool settled = false;
    std::ofstream pq;
    if (!a.per_query.empty()) {
        pq.open(a.per_query, std::ios::app);
        if (!pq) throw std::runtime_error("cannot open " + a.per_query.string());
    }
    const std::string dataset = a.data.filename().string();
    // The fields every per-query line starts with.
    const auto pq_head = [&](const char* type, double level) {
        std::ostringstream o;
        o << "{\"type\":\"" << type << "\",\"dataset\":\"" << dataset << "\",\"workload\":\"" << a.workload
          << "\",\"split\":\"" << a.split << "\",\"sample_skip\":" << a.sample_skip << ",\"level\":" << level;
        return o.str();
    };
    const auto pq_list = [](std::ostringstream& o, const char* name, const auto& xs) {
        o << ",\"" << name << "\":[";
        for (std::size_t i = 0; i < xs.size(); ++i) o << (i ? "," : "") << xs[i];
        o << "]";
    };
    for (auto it = by_level.rbegin(); it != by_level.rend(); ++it) {  // least selective first
        const double level = it->first;
        const auto& rows = it->second;
        const std::size_t nq = rows.size();

        // Allow sets: timed once without sharing, then shared by predicate.
        double allow_seconds = 0;
        {
            const auto t0 = Clock::now();
            for (const std::size_t i : rows) checksum += attrs.allow(all_lines[i].filter).count();
            allow_seconds = seconds_since(t0);
        }
        std::map<std::string, AllowSet> cache;
        std::vector<const AllowSet*> allow(nq);
        double passing_sum = 0;
        for (std::size_t j = 0; j < nq; ++j) {
            const Line& l = all_lines[rows[j]];
            auto found = cache.find(l.key);
            if (found == cache.end()) found = cache.emplace(l.key, attrs.allow(l.filter)).first;
            allow[j] = &found->second;
            passing_sum += static_cast<double>(found->second.count());
        }

        // Per query: how many of the true neighbours could be found.
        std::vector<std::size_t> want(nq);
        for (std::size_t j = 0; j < nq; ++j) {
            want[j] = std::min<std::size_t>(a.k, static_cast<std::size_t>(counts[rows[j]]));
        }
        if (pq.is_open()) {
            // D-055: what the planner's rule reads, per query: the passing
            // count and the probe, computed once outside any timing.
            std::vector<std::size_t> passing(nq);
            std::vector<std::size_t> probe_passing(nq);
            std::vector<std::size_t> probe_seen(nq);
            for (std::size_t j = 0; j < nq; ++j) {
                passing[j] = allow[j]->count();
                if (ours) {
                    const auto pr = ours->probe(queries_raw.row(all_lines[rows[j]].q), *allow[j]);
                    probe_passing[j] = pr.passing;
                    probe_seen[j] = pr.seen;
                }
            }
            std::ostringstream o;
            o << pq_head("per_query_level", level);
            pq_list(o, "lines", rows);
            pq_list(o, "want", want);
            pq_list(o, "passing", passing);
            pq_list(o, "probe_passing", probe_passing);
            pq_list(o, "probe_seen", probe_seen);
            o << "}\n";
            pq << o.str();
        }

        std::vector<std::uint32_t> ids(nq * a.k);
        std::vector<std::uint32_t> got(nq);
        std::vector<double> last_us(nq);  // per-query search time of the last pass, with --per-query
        double distances = 0;
        double exact_share = 0;
        double navigate_share = 0;

        // One query of one method; its result goes to ids/got.
        const auto one = [&](const std::string& method, std::size_t ef, std::size_t j) {
            const Line& l = all_lines[rows[j]];
            const auto q = queries_raw.row(l.q);
            std::uint32_t* out = ids.data() + j * a.k;
            if (method == "hnswlib") {
                got[j] = static_cast<std::uint32_t>(theirs->search_filtered(queries.row(l.q).data(), a.k, *allow[j], out));
                return;
            }
            if (method == "probe") {
                checksum += ours->probe(q, *allow[j]).passing;
                got[j] = 0;
                return;
            }
            std::vector<Neighbor> r;
            if (method == "postfilter") {
                const auto want_k = static_cast<std::size_t>(std::ceil(2.0 * static_cast<double>(a.k) / level));
                const std::size_t kk = std::min(want_k, a.efs.back());
                for (const Neighbor& nb : ours->search(q, kk, std::max(ef, kk))) {
                    if (allow[j]->test(nb.id)) {
                        r.push_back(nb);
                        if (r.size() == a.k) break;
                    }
                }
            } else {
                lodestone::FilterSearchParams p;
                if (method == "planner") {
                    p.exact_threshold = a.threshold;
                    p.probe_limit = a.probe_limit;
                    p.navigate_rate = a.navigate_rate;
                    p.expansion = a.expansion;
                } else if (method == "traverse1") {
                    p.expansion = 1;
                } else if (method == "traverse2") {
                    p.expansion = 2;
                } else if (method == "navigate") {
                    p.force = lodestone::FilterPlan::Navigate;
                } else if (method == "exact") {
                    p.exact_threshold = std::numeric_limits<std::size_t>::max();
                } else {
                    throw std::invalid_argument("unknown method " + method);
                }
                lodestone::FilterSearchStats st;
                r = ours->search(q, a.k, ef, *allow[j], p, &st);
                distances += static_cast<double>(st.distances);
                exact_share += st.exact ? 1.0 : 0.0;
                navigate_share += st.plan == lodestone::FilterPlan::Navigate ? 1.0 : 0.0;
            }
            got[j] = static_cast<std::uint32_t>(r.size());
            for (std::size_t x = 0; x < r.size(); ++x) out[x] = r[x].id;
        };

        const auto pass = [&](const std::string& method, std::size_t ef) {
            distances = 0;
            exact_share = 0;
            navigate_share = 0;
            // hnswlib keeps ef on the index rather than taking it per query.
            if (method == "hnswlib") theirs->set_ef(std::max(ef, a.k));
#if defined(LODESTONE_WITH_FAISS)
            if (const auto f = faiss.find(method); f != faiss.end()) {
                // ACORN reads its filter as a byte per base vector. Filling that
                // map is setup, like building the allow set, so each query's
                // search is timed on its own and the map is filled outside it.
                f->second.set_ef(std::max(ef, a.k));
                double searching = 0;
                for (std::size_t j = 0; j < nq; ++j) {
                    const Line& l = all_lines[rows[j]];
                    f->second.prepare(*allow[j]);
                    const auto t = Clock::now();
                    got[j] = static_cast<std::uint32_t>(
                        f->second.search(queries.row(l.q).data(), a.k, *allow[j], ids.data() + j * a.k));
                    const double sq = seconds_since(t);
                    searching += sq;
                    last_us[j] = 1e6 * sq;
                }
                checksum += ids[0] + got[nq - 1];
                return searching;
            }
#endif
            const auto start = Clock::now();
            if (pq.is_open()) {
                // Each query timed on its own too; the pass is still timed as a whole.
                for (std::size_t j = 0; j < nq; ++j) {
                    const auto t = Clock::now();
                    one(method, ef, j);
                    last_us[j] = 1e6 * seconds_since(t);
                }
            } else {
                for (std::size_t j = 0; j < nq; ++j) one(method, ef, j);
            }
            const double s = seconds_since(start);
            checksum += ids[0] + got[nq - 1];
            return s;
        };
        // Tie-aware recall against the filtered ground truth: a returned id
        // counts if it passes and is no farther than the k-th true neighbour.
        // Also fills `hits`, per query.
        std::vector<std::uint32_t> hits(nq);
        const auto recall = [&] {
            std::size_t total_hits = 0;
            std::size_t wanted = 0;
            for (std::size_t j = 0; j < nq; ++j) {
                hits[j] = 0;
                wanted += want[j];
                if (want[j] == 0) continue;
                const std::size_t line = rows[j];
                const float kth = gt_dist.row(line)[want[j] - 1];
                const auto q = queries.row(all_lines[line].q);
                for (std::size_t x = 0; x < got[j]; ++x) {
                    const std::uint32_t id = ids[j * a.k + x];
                    if (!allow[j]->test(id)) continue;
                    hits[j] += lodestone::distance(a.metric, q.data(), stored(static_cast<std::uint32_t>(id)), dim) <= kth ? 1 : 0;
                }
                total_hits += hits[j];
            }
            return wanted == 0 ? 1.0 : static_cast<double>(total_hits) / static_cast<double>(wanted);
        };

        // Methods whose result does not depend on ef run once per level.
        std::vector<std::string> per_ef;
        std::vector<std::string> once;
        for (const auto& mth : a.methods) (mth == "exact" || mth == "probe" ? once : per_ef).push_back(mth);
        std::set<std::string> capped;

        const auto report = [&](const std::string& method, std::size_t ef, const std::vector<double>& qps, double rec,
                                const std::string& t0, const std::string& t1) {
            const bool planner = method == "planner";
            std::printf(
                "{\"type\":\"filter_search\",\"dataset\":\"%s\",\"workload\":\"%s\",\"values\":\"%s\",\"split\":\"%s\","
                "\"level\":%g,\"method\":\"%s\",\"ef\":%zu,\"k\":%zu,\"queries\":%zu,\"passing_mean\":%.1f,"
                "\"allow_us\":%.2f,\"recall\":%.6f,\"qps_median\":%.1f,\"qps_min\":%.1f,\"qps_max\":%.1f,"
                "\"distances_mean\":%.1f,\"exact_share\":%.4f,\"threshold\":%zu,\"expansion\":%d,\"M\":%u,"
                "\"ef_construction\":%u,\"repeats\":%d,\"passes\":%zu,\"search_cpu\":%d,\"utc_start\":\"%s\",\"utc_end\":\"%s\"",
                dataset.c_str(), a.workload.c_str(), a.values.c_str(), a.split.c_str(), level,
                method.c_str(), ef, a.k, nq, passing_sum / static_cast<double>(nq),
                1e6 * allow_seconds / static_cast<double>(nq), rec, median(qps),
                *std::min_element(qps.begin(), qps.end()), *std::max_element(qps.begin(), qps.end()),
                distances / static_cast<double>(nq), exact_share / static_cast<double>(nq),
                planner ? a.threshold : 0, a.expansion, a.m, a.ef_construction, a.repeats, qps.size(),
                a.search_cpu,
                t0.c_str(), t1.c_str());
            // Fields added with planner v2 (D-054), only where they say something, so
            // earlier lines and their registry entries keep their exact shape.
            if (planner && (a.probe_limit > 0.0 || a.navigate_rate <= 1.0)) {
                std::printf(",\"probe_limit\":%g,\"navigate_rate\":%g,\"navigate_share\":%.4f", a.probe_limit,
                            a.navigate_rate, navigate_share / static_cast<double>(nq));
            }
            if (a.sample_skip > 0) std::printf(",\"sample_skip\":%zu", a.sample_skip);
            std::printf("}\n");
            std::fflush(stdout);
        };
        // D-055: each query's hits and its median time over the timed passes.
        const auto report_pq = [&](const std::string& method, std::size_t ef,
                                   const std::vector<std::vector<double>>& times) {
            if (!pq.is_open() || times.empty()) return;
            std::vector<double> us(nq);
            std::vector<double> col(times.size());
            for (std::size_t j = 0; j < nq; ++j) {
                for (std::size_t r = 0; r < times.size(); ++r) col[r] = times[r][j];
                us[j] = std::round(10.0 * median(col)) / 10.0;
            }
            std::ostringstream o;
            o << pq_head("per_query", level) << ",\"method\":\"" << method << "\",\"ef\":" << ef;
            pq_list(o, "hits", hits);
            pq_list(o, "us", us);
            o << "}\n";
            pq << o.str();
            pq.flush();
        };

        // Untimed: brings every vector back into memory before the warm-up, whose
        // time decides whether a method stops at --max-pass-seconds (D-078). The wait
        // keeps the paging that loading causes out of the first point's load samples.
        if (theirs) checksum += theirs->touch();
        if (ours) {
            double sum = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto v = ours->vector(static_cast<std::uint32_t>(i));
                sum += static_cast<double>(v.front()) + static_cast<double>(v.back());
            }
            checksum += sum > 0 ? 1 : 0;
        }
        if (!settled) std::this_thread::sleep_for(std::chrono::duration<double>(a.settle_seconds));
        settled = true;

        for (const auto& mth : once) {
            const std::string t0 = utc_now();
            const double warm = pass(mth, a.k);
            std::vector<double> qps;
            std::vector<std::vector<double>> times;
            if (warm > a.max_pass_seconds) {
                qps.push_back(static_cast<double>(nq) / warm);  // D-048: the warm-up is the measurement
                times.push_back(last_us);
            } else {
                for (int r = 0; r < a.repeats; ++r) {
                    qps.push_back(static_cast<double>(nq) / pass(mth, a.k));
                    times.push_back(last_us);
                }
            }
            const double rec = recall();
            report(mth, 0, qps, rec, t0, utc_now());
            report_pq(mth, 0, times);
        }
        for (const std::size_t ef : a.efs) {
            std::vector<std::string> active;
            for (const auto& mth : per_ef) {
                if (capped.count(mth) == 0) active.push_back(mth);
            }
            if (active.empty()) break;
            const std::string t0 = utc_now();
            std::map<std::string, std::vector<double>> qps;
            std::map<std::string, std::vector<std::vector<double>>> times;
            std::map<std::string, double> rec;
            std::map<std::string, std::vector<std::uint32_t>> per_hits;
            std::map<std::string, double> dist;
            std::map<std::string, double> share;
            std::map<std::string, double> nav;
            for (const auto& mth : active) {  // warm-up, also gives recall and counters
                const double s = pass(mth, ef);
                rec[mth] = recall();
                per_hits[mth] = hits;
                dist[mth] = distances;
                share[mth] = exact_share;
                nav[mth] = navigate_share;
                if (s > a.max_pass_seconds) {
                    // D-048: the warm-up pass is this point's only measurement,
                    // and the method climbs no further.
                    capped.insert(mth);
                    qps[mth].push_back(static_cast<double>(nq) / s);
                    times[mth].push_back(last_us);
                }
            }
            for (int r = 0; r < a.repeats; ++r) {
                // Rotate the order each repeat so drift falls on every method alike.
                for (std::size_t x = 0; x < active.size(); ++x) {
                    const auto& mth = active[(x + static_cast<std::size_t>(r)) % active.size()];
                    if (capped.count(mth) != 0) continue;
                    qps[mth].push_back(static_cast<double>(nq) / pass(mth, ef));
                    times[mth].push_back(last_us);
                }
            }
            const std::string t1 = utc_now();
            for (const auto& mth : active) {
                distances = dist[mth];
                exact_share = share[mth];
                navigate_share = nav[mth];
                hits = per_hits[mth];
                report(mth, ef, qps[mth], rec[mth], t0, t1);
                report_pq(mth, ef, times[mth]);
                // D-052: stop once the recall bar is met, and stop the planner once every
                // query went to the exact scan, since then ef changes nothing.
                if (a.stop_recall > 0.0 && rec[mth] >= a.stop_recall) capped.insert(mth);
                if (mth == "planner" && share[mth] >= static_cast<double>(nq)) capped.insert(mth);
            }
        }
    }
    std::fprintf(stderr, "checksum %llu\n", static_cast<unsigned long long>(checksum));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        if (a.mode == "gt") return run_gt(a);
        if (a.mode == "search") return run_search(a);
        throw std::invalid_argument("mode must be gt or search");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
