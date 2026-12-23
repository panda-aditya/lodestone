// Browser bindings for Lodestone's core: a small prebuilt index, searched with
// a filter by each of the engine's plans.
//
// The page downloads the vectors as int8 and the graph without its vectors.
// Demo rebuilds the index file from the two (the float vectors are the int8
// values normalised by the engine's own kernel, as when the graph was built)
// and hands it to HnswIndex::deserialize, which checks every link and the
// checksum. So the browser searches the same bytes as the native build.
//
// Every call returns a plain object with `ok`; the core's exceptions become
// { ok: false, message }.

#include "lodestone/distance.hpp"
#include "lodestone/filter.hpp"
#include "lodestone/hnsw.hpp"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using emscripten::val;
using namespace lodestone;

namespace {

constexpr std::size_t kHeader = 56;

val failure(const std::string& message) {
    val out = val::object();
    out.set("ok", false);
    out.set("message", message);
    return out;
}

std::uint32_t u32(const std::vector<std::uint8_t>& b, std::size_t at) {
    if (at + 4 > b.size()) throw std::invalid_argument("graph file is truncated");
    std::uint32_t v = 0;
    std::memcpy(&v, b.data() + at, 4);
    return v;
}

const char* plan_name(FilterPlan p) {
    switch (p) {
        case FilterPlan::Auto: return "auto";
        case FilterPlan::Exact: return "exact";
        case FilterPlan::Traverse: return "traverse";
        case FilterPlan::Navigate: return "navigate";
    }
    return "unknown";
}

FilterPlan parse_plan(const std::string& s) {
    for (const FilterPlan p : {FilterPlan::Auto, FilterPlan::Exact, FilterPlan::Traverse, FilterPlan::Navigate}) {
        if (s == plan_name(p)) return p;
    }
    throw std::invalid_argument("unknown plan: " + s);
}

class Demo {
public:
    // graph: header, then each node's level-0 links, the levels and the upper
    // links (an index file with its vectors and checksum taken out).
    // vectors: n x dim int8. offsets/labels: CSR labels. values: one per vector.
    val load(const val& graph_js, const val& vectors_js, const val& offsets_js, const val& labels_js,
             const val& values_js) {
        try {
            const auto graph = emscripten::convertJSArrayToNumberVector<std::uint8_t>(graph_js);
            const auto quantized = emscripten::convertJSArrayToNumberVector<std::int8_t>(vectors_js);
            const auto offsets = emscripten::convertJSArrayToNumberVector<std::uint32_t>(offsets_js);
            const auto labels = emscripten::convertJSArrayToNumberVector<std::uint32_t>(labels_js);
            const auto values = emscripten::convertJSArrayToNumberVector<std::int32_t>(values_js);
            dim_ = u32(graph, 12);
            const std::size_t links = 4 * (1 + std::size_t{u32(graph, 24)});
            const std::size_t n = u32(graph, 40);
            if (dim_ == 0 || quantized.size() != n * dim_ || offsets.size() != n + 1 || values.size() != n ||
                graph.size() < kHeader + n * links) {
                throw std::invalid_argument("the demo's files do not fit together");
            }
            std::vector<std::byte> file;
            file.reserve(graph.size() + n * dim_ * 4 + 8);
            const auto* g = reinterpret_cast<const std::byte*>(graph.data());
            file.insert(file.end(), g, g + kHeader);
            std::vector<float> v(dim_);
            for (std::size_t i = 0; i < n; ++i) {
                const std::byte* l = g + kHeader + i * links;
                file.insert(file.end(), l, l + links);
                for (std::size_t j = 0; j < dim_; ++j) v[j] = static_cast<float>(quantized[i * dim_ + j]);
                normalize(v.data(), dim_);
                const auto* p = reinterpret_cast<const std::byte*>(v.data());
                file.insert(file.end(), p, p + dim_ * 4);
            }
            file.insert(file.end(), g + kHeader + n * links, g + graph.size());
            std::uint64_t h = 0xcbf29ce484222325ULL;
            for (const std::byte b : file) h = (h ^ static_cast<std::uint64_t>(b)) * 0x100000001b3ULL;
            const auto* hp = reinterpret_cast<const std::byte*>(&h);
            file.insert(file.end(), hp, hp + 8);
            index_ = std::make_unique<HnswIndex>(HnswIndex::deserialize(file));

            LabelSets sets;
            sets.offsets.assign(offsets.begin(), offsets.end());
            sets.labels = labels;
            attributes_ = std::make_unique<FilterIndex>(std::move(sets),
                                                        std::vector<std::int64_t>(values.begin(), values.end()));
            val out = val::object();
            out.set("ok", true);
            out.set("size", static_cast<double>(index_->size()));
            out.set("dim", static_cast<double>(dim_));
            char hex[19];
            std::snprintf(hex, sizeof hex, "0x%016llx", static_cast<unsigned long long>(h));
            out.set("checksum", std::string(hex));
            return out;
        } catch (const std::exception& e) {
            return failure(e.what());
        }
    }

    // request: { k, ef, plan, label (or -1), from, to (or null) }
    val search(const val& query_js, const val& request) {
        try {
            if (!index_) throw std::logic_error("no index loaded");
            const auto raw = emscripten::convertJSArrayToNumberVector<std::int8_t>(query_js);
            if (raw.size() != dim_) throw std::invalid_argument("query has the wrong dimension");
            std::vector<float> q(raw.begin(), raw.end());
            Filter filter;
            const int label = request["label"].as<int>();
            if (label >= 0) filter.any_of = {static_cast<std::uint32_t>(label)};
            if (!request["from"].isNull()) {
                filter.range = {request["from"].as<int>(), request["to"].as<int>()};
            }
            const AllowSet allow = attributes_->allow(filter);
            FilterSearchParams params;
            // The planner's thresholds, scaled to a small collection.
            params.exact_threshold = request["exactThreshold"].as<unsigned>();
            params.probe_limit = request["probeLimit"].as<double>();
            params.navigate_rate = request["navigateRate"].as<double>();
            params.force = parse_plan(request["plan"].as<std::string>());
            FilterSearchStats stats;
            const auto t0 = std::chrono::steady_clock::now();
            const auto hits = index_->search(q, request["k"].as<unsigned>(), request["ef"].as<unsigned>(), allow,
                                             params, &stats);
            const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - t0;
            val ids = val::array();
            val distances = val::array();
            for (std::size_t i = 0; i < hits.size(); ++i) {
                ids.set(i, hits[i].id);
                distances.set(i, hits[i].distance);
            }
            val out = val::object();
            out.set("ok", true);
            out.set("ids", ids);
            out.set("distances", distances);
            out.set("plan", std::string(plan_name(stats.plan)));
            out.set("passing", static_cast<double>(stats.passing));
            out.set("compared", static_cast<double>(stats.distances));
            out.set("micros", took.count());
            return out;
        } catch (const std::exception& e) {
            return failure(e.what());
        }
    }

private:
    std::size_t dim_ = 0;
    std::unique_ptr<HnswIndex> index_;
    std::unique_ptr<FilterIndex> attributes_;
};

}  // namespace

EMSCRIPTEN_BINDINGS(lodestone) {
    emscripten::class_<Demo>("Demo")
        .constructor<>()
        .function("load", &Demo::load)
        .function("search", &Demo::search);
}
