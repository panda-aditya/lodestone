#include "lodestone/exact_search.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace lodestone {
namespace {

// The k best of one query, kept as a max-heap on (distance, id) so the worst
// kept neighbour is at the front and a candidate is compared with it once.
void search_one(const Matrix<float>& base, const float* query, Metric metric, std::size_t k,
                const Kernels& kern, Neighbor* out) {
    const std::size_t dim = base.cols;
    std::vector<Neighbor> heap;
    heap.reserve(k);
    for (std::size_t i = 0; i < base.rows; ++i) {
        const float* v = base.data.data() + i * dim;
        float d = 0.0f;
        switch (metric) {
            case Metric::L2: d = kern.l2_squared(query, v, dim); break;
            case Metric::InnerProduct: d = -kern.inner_product(query, v, dim); break;
            case Metric::Cosine: d = 1.0f - kern.inner_product(query, v, dim); break;
        }
        const Neighbor cand{d, static_cast<std::uint32_t>(i)};
        if (heap.size() < k) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end());
        } else if (cand < heap.front()) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end());
        }
    }
    std::sort_heap(heap.begin(), heap.end());
    std::copy(heap.begin(), heap.end(), out);
}

}  // namespace

void prepare_for_metric(Metric metric, Matrix<float>& vectors) noexcept {
    if (metric != Metric::Cosine) return;
    for (std::size_t i = 0; i < vectors.rows; ++i) normalize(vectors.row(i).data(), vectors.cols);
}

KnnResult exact_knn(const Matrix<float>& base, const Matrix<float>& queries, Metric metric,
                    std::size_t k, unsigned threads) {
    if (base.cols != queries.cols && base.rows > 0 && queries.rows > 0) {
        throw std::invalid_argument("exact_knn: base has dimension " + std::to_string(base.cols) +
                                    ", queries " + std::to_string(queries.cols));
    }
    if (base.rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("exact_knn: more than 2^32 - 1 base rows");
    }
    KnnResult result;
    result.queries = queries.rows;
    result.k = std::min(k, base.rows);
    result.neighbors.resize(result.queries * result.k);
    if (result.neighbors.empty()) return result;

    const Kernels kern = active_kernels();
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, queries.rows));

    // Each query is independent and writes only its own slice of the output, so
    // queries are handed out in contiguous blocks with no shared state.
    auto worker = [&](std::size_t begin, std::size_t end) {
        for (std::size_t q = begin; q < end; ++q) {
            search_one(base, queries.data.data() + q * queries.cols, metric, result.k, kern,
                       result.neighbors.data() + q * result.k);
        }
    };
    std::vector<std::thread> pool;
    const std::size_t per = (queries.rows + threads - 1) / threads;
    for (unsigned t = 1; t < threads; ++t) {
        const std::size_t begin = t * per;
        const std::size_t end = std::min(queries.rows, begin + per);
        if (begin < end) pool.emplace_back(worker, begin, end);
    }
    worker(0, std::min(queries.rows, per));
    for (auto& th : pool) th.join();
    return result;
}

}  // namespace lodestone
