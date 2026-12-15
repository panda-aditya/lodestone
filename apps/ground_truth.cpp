// lodestone_ground_truth: exact k nearest neighbours of every query, by brute
// force, written as BigANN files.
//
//   lodestone_ground_truth --base base.fbin --query query.fbin --metric l2
//       --k 100 --out gt.ibin [--distances gt_dist.fbin] [--threads N]
//
// Metrics: l2, inner_product, cosine (vectors are normalised first).

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "lodestone/bin_io.hpp"
#include "lodestone/build_info.hpp"
#include "lodestone/distance.hpp"
#include "lodestone/exact_search.hpp"

namespace {

struct Args {
    std::filesystem::path base, query, out, distances;
    lodestone::Metric metric = lodestone::Metric::L2;
    std::size_t k = 100;
    unsigned threads = 0;
};

[[noreturn]] void usage(const char* error) {
    std::fprintf(stderr,
                 "error: %s\nusage: lodestone_ground_truth --base FILE.fbin --query FILE.fbin "
                 "--metric l2|inner_product|cosine --k K --out FILE.ibin "
                 "[--distances FILE.fbin] [--threads N]\n",
                 error);
    std::exit(2);
}

std::optional<lodestone::Metric> parse_metric(std::string_view s) {
    for (const auto m : {lodestone::Metric::L2, lodestone::Metric::InnerProduct, lodestone::Metric::Cosine}) {
        if (s == lodestone::to_string(m)) return m;
    }
    return std::nullopt;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (i + 1 >= argc) usage("missing value after a flag");
        const std::string value = argv[++i];
        if (flag == "--base") a.base = value;
        else if (flag == "--query") a.query = value;
        else if (flag == "--out") a.out = value;
        else if (flag == "--distances") a.distances = value;
        else if (flag == "--k") a.k = std::stoul(value);
        else if (flag == "--threads") a.threads = static_cast<unsigned>(std::stoul(value));
        else if (flag == "--metric") {
            const auto m = parse_metric(value);
            if (!m) usage("unknown metric");
            a.metric = *m;
        } else {
            usage("unknown flag");
        }
    }
    if (a.base.empty() || a.query.empty() || a.out.empty()) usage("--base, --query and --out are required");
    if (a.k == 0) usage("--k must be at least 1");
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse(argc, argv);
        auto base = lodestone::read_fbin(args.base);
        auto query = lodestone::read_fbin(args.query);
        lodestone::prepare_for_metric(args.metric, base);
        lodestone::prepare_for_metric(args.metric, query);

        const auto info = lodestone::build_info();
        std::printf("base %zu x %zu, queries %zu, metric %s, k %zu, kernels %s, %.*s\n", base.rows,
                    base.cols, query.rows, std::string(lodestone::to_string(args.metric)).c_str(),
                    args.k, std::string(lodestone::to_string(lodestone::active_isa())).c_str(),
                    static_cast<int>(info.compiler.size()), info.compiler.data());

        const auto start = std::chrono::steady_clock::now();
        const auto result = lodestone::exact_knn(base, query, args.metric, args.k, args.threads);
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;

        lodestone::Matrix<std::int32_t> ids{result.queries, result.k, {}};
        lodestone::Matrix<float> dists{result.queries, result.k, {}};
        ids.data.reserve(result.neighbors.size());
        dists.data.reserve(result.neighbors.size());
        for (const auto& n : result.neighbors) {
            ids.data.push_back(static_cast<std::int32_t>(n.id));
            dists.data.push_back(n.distance);
        }
        lodestone::write_ibin(args.out, ids);
        if (!args.distances.empty()) lodestone::write_fbin(args.distances, dists);
        std::printf("wrote %s (%zu x %zu) in %.1f s\n", args.out.string().c_str(), ids.rows, ids.cols,
                    took.count());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
