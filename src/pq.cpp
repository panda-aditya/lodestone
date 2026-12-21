#include "lodestone/pq.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace lodestone {

namespace {

// SplitMix64, written out so that sampling is identical on every compiler
// (std::uniform_int_distribution is not specified bit for bit).
struct SplitMix64 {
    std::uint64_t state;
    std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Uniform in [0, n) by rejection, so no modulo bias.
    std::uint64_t below(std::uint64_t n) noexcept {
        const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() -
                                    std::numeric_limits<std::uint64_t>::max() % n;
        std::uint64_t x;
        do {
            x = next();
        } while (x >= limit);
        return x % n;
    }
};

// The first `count` entries of a seeded Fisher-Yates shuffle of [0, n).
std::vector<std::uint32_t> sample(std::size_t n, std::size_t count, std::uint64_t seed) {
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<std::uint32_t>(i);
    count = std::min(count, n);
    SplitMix64 rng{seed};
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t j = i + static_cast<std::size_t>(rng.below(n - i));
        std::swap(ids[i], ids[j]);
    }
    ids.resize(count);
    return ids;
}

float sq_l2(const float* a, const float* b, std::size_t d) noexcept {
    float s = 0.0f;
    for (std::size_t i = 0; i < d; ++i) {
        const float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

float dot(const float* a, const float* b, std::size_t d) noexcept {
    float s = 0.0f;
    for (std::size_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

template <typename F>
void parallel_for(std::size_t n, unsigned threads, F&& body) {
    if (threads == 0) threads = std::max(1U, std::thread::hardware_concurrency());
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, std::max<std::size_t>(n, 1)));
    if (threads <= 1) {
        for (std::size_t i = 0; i < n; ++i) body(i);
        return;
    }
    std::vector<std::jthread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (std::size_t i = t; i < n; i += threads) body(i);
        });
    }
}

// Lloyd's k-means with 256 centroids on `points` (count x dsub), deterministic.
std::vector<float> kmeans(const std::vector<float>& points, std::size_t count, std::size_t dsub,
                          std::uint32_t iterations, std::uint64_t seed) {
    constexpr std::size_t K = ProductQuantizer::kCentroids;
    std::vector<float> c(K * dsub);
    const auto init = sample(count, K, seed);
    for (std::size_t k = 0; k < K; ++k) {
        std::copy_n(points.data() + std::size_t{init[k]} * dsub, dsub, c.data() + k * dsub);
    }
    std::vector<std::uint32_t> assign(count);
    std::vector<float> dist(count);
    std::vector<double> sums(K * dsub);
    std::vector<std::size_t> sizes(K);
    for (std::uint32_t it = 0; it < iterations; ++it) {
        for (std::size_t i = 0; i < count; ++i) {
            const float* p = points.data() + i * dsub;
            std::uint32_t best = 0;
            float bd = std::numeric_limits<float>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
                const float d = sq_l2(p, c.data() + k * dsub, dsub);
                if (d < bd) {  // strict: ties keep the smaller centroid id
                    bd = d;
                    best = static_cast<std::uint32_t>(k);
                }
            }
            assign[i] = best;
            dist[i] = bd;
        }
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(sizes.begin(), sizes.end(), 0);
        for (std::size_t i = 0; i < count; ++i) {
            const float* p = points.data() + i * dsub;
            double* s = sums.data() + std::size_t{assign[i]} * dsub;
            for (std::size_t t = 0; t < dsub; ++t) s[t] += p[t];
            ++sizes[assign[i]];
        }
        // An empty cluster restarts at the point farthest from its centroid
        // (ties to the smaller id), each such point used once.
        std::vector<std::uint32_t> far;
        for (std::size_t k = 0; k < K; ++k) {
            if (sizes[k] != 0) continue;
            if (far.empty()) {
                far.resize(count);
                for (std::size_t i = 0; i < count; ++i) far[i] = static_cast<std::uint32_t>(i);
                std::stable_sort(far.begin(), far.end(),
                                 [&](std::uint32_t a, std::uint32_t b) { return dist[a] > dist[b]; });
                std::reverse(far.begin(), far.end());  // pop from the back
            }
            const std::uint32_t p = far.back();
            far.pop_back();
            std::copy_n(points.data() + std::size_t{p} * dsub, dsub, c.data() + k * dsub);
        }
        for (std::size_t k = 0; k < K; ++k) {
            if (sizes[k] == 0) continue;
            for (std::size_t t = 0; t < dsub; ++t) {
                c[k * dsub + t] = static_cast<float>(sums[k * dsub + t] / static_cast<double>(sizes[k]));
            }
        }
    }
    return c;
}

template <typename T>
void put(std::vector<std::byte>& out, T v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
T get(std::span<const std::byte> in, std::size_t& at) {
    if (at + sizeof(T) > in.size()) throw std::runtime_error("PQ: truncated data");
    T v;
    std::memcpy(&v, in.data() + at, sizeof(T));
    at += sizeof(T);
    return v;
}

constexpr std::uint32_t kMagic = 0x51504C4C;  // "LLPQ"
constexpr std::uint32_t kVersion = 1;

// A visited set reused across searches on one thread: a node is visited when
// its stamp equals the current generation.
struct Visited {
    std::vector<std::uint32_t> stamp;
    std::uint32_t generation = 0;
    void reset(std::size_t n) {
        if (stamp.size() < n) stamp.assign(n, 0);
        if (++generation == 0) {
            std::fill(stamp.begin(), stamp.end(), 0);
            generation = 1;
        }
    }
    bool test_and_set(std::uint32_t id) noexcept {
        if (stamp[id] == generation) return true;
        stamp[id] = generation;
        return false;
    }
};

}  // namespace

ProductQuantizer::ProductQuantizer(std::size_t dim, std::size_t m, Metric metric)
    : dim_(dim), m_(m), dsub_(m == 0 ? 0 : dim / m), metric_(metric) {
    if (m == 0 || dim == 0 || dim % m != 0) {
        throw std::invalid_argument("PQ: m must be positive and divide the dimension");
    }
    centroids_.assign(m_ * kCentroids * dsub_, 0.0f);
}

ProductQuantizer ProductQuantizer::train(const Matrix<float>& vectors, Metric metric, PqParams params,
                                         unsigned threads) {
    ProductQuantizer pq(vectors.cols, params.m, metric);
    const auto ids = sample(vectors.rows, params.train_size, params.seed);
    if (ids.size() < kCentroids) throw std::invalid_argument("PQ: need at least 256 training vectors");
    // Subspaces are trained independently, so they can run on separate threads
    // without changing the result.
    parallel_for(pq.m_, threads, [&](std::size_t j) {
        std::vector<float> pts(ids.size() * pq.dsub_);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            std::copy_n(vectors.data.data() + std::size_t{ids[i]} * pq.dim_ + j * pq.dsub_, pq.dsub_,
                        pts.data() + i * pq.dsub_);
        }
        const auto c = kmeans(pts, ids.size(), pq.dsub_, params.iterations,
                              params.seed ^ (0xA24BAED4963EE407ULL * (j + 1)));
        std::copy(c.begin(), c.end(), pq.centroids_.begin() + static_cast<std::ptrdiff_t>(j * kCentroids * pq.dsub_));
    });
    return pq;
}

ProductQuantizer ProductQuantizer::train(const HnswIndex& index, PqParams params, unsigned threads) {
    const auto ids = sample(index.size(), params.train_size, params.seed);
    Matrix<float> v;
    v.rows = ids.size();
    v.cols = index.dim();
    v.data.resize(v.rows * v.cols);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto row = index.vector(ids[i]);
        std::copy(row.begin(), row.end(), v.data.begin() + static_cast<std::ptrdiff_t>(i * v.cols));
    }
    // The sample is already drawn: train on all of it.
    params.train_size = static_cast<std::uint32_t>(v.rows);
    return train(v, index.metric(), params, threads);
}

void ProductQuantizer::encode(const float* x, std::uint8_t* code) const {
    for (std::size_t j = 0; j < m_; ++j) {
        const float* sub = x + j * dsub_;
        const float* cj = centroids_.data() + j * kCentroids * dsub_;
        std::size_t best = 0;
        float bd = std::numeric_limits<float>::infinity();
        for (std::size_t k = 0; k < kCentroids; ++k) {
            const float d = sq_l2(sub, cj + k * dsub_, dsub_);
            if (d < bd) {
                bd = d;
                best = k;
            }
        }
        code[j] = static_cast<std::uint8_t>(best);
    }
}

std::vector<std::uint8_t> ProductQuantizer::encode(const HnswIndex& index, unsigned threads) const {
    if (index.dim() != dim_) throw std::invalid_argument("PQ: dimension mismatch");
    std::vector<std::uint8_t> codes(index.size() * m_);
    parallel_for(index.size(), threads, [&](std::size_t i) {
        encode(index.vector(static_cast<std::uint32_t>(i)).data(), codes.data() + i * m_);
    });
    return codes;
}

void ProductQuantizer::decode(const std::uint8_t* code, float* out) const {
    for (std::size_t j = 0; j < m_; ++j) {
        std::copy_n(centroids_.data() + (j * kCentroids + code[j]) * dsub_, dsub_, out + j * dsub_);
    }
}

void ProductQuantizer::table(const float* query, float* table) const {
    for (std::size_t j = 0; j < m_; ++j) {
        const float* sub = query + j * dsub_;
        const float* cj = centroids_.data() + j * kCentroids * dsub_;
        float* row = table + j * kCentroids;
        if (metric_ == Metric::L2) {
            for (std::size_t k = 0; k < kCentroids; ++k) row[k] = sq_l2(sub, cj + k * dsub_, dsub_);
        } else {
            for (std::size_t k = 0; k < kCentroids; ++k) row[k] = -dot(sub, cj + k * dsub_, dsub_);
        }
    }
}

float ProductQuantizer::adc(const float* table, const std::uint8_t* code) const noexcept {
    float s = 0.0f;
    for (std::size_t j = 0; j < m_; ++j) s += table[j * kCentroids + code[j]];
    return metric_ == Metric::Cosine ? 1.0f + s : s;
}

std::vector<std::byte> ProductQuantizer::serialize() const {
    std::vector<std::byte> out;
    put(out, kMagic);
    put(out, kVersion);
    put(out, static_cast<std::uint64_t>(dim_));
    put(out, static_cast<std::uint64_t>(m_));
    put(out, static_cast<std::uint32_t>(metric_));
    const auto* p = reinterpret_cast<const std::byte*>(centroids_.data());
    out.insert(out.end(), p, p + centroids_.size() * sizeof(float));
    return out;
}

ProductQuantizer ProductQuantizer::deserialize(std::span<const std::byte> bytes) {
    std::size_t at = 0;
    if (get<std::uint32_t>(bytes, at) != kMagic) throw std::runtime_error("PQ: not a codebook file");
    if (get<std::uint32_t>(bytes, at) != kVersion) throw std::runtime_error("PQ: unknown version");
    const auto dim = static_cast<std::size_t>(get<std::uint64_t>(bytes, at));
    const auto m = static_cast<std::size_t>(get<std::uint64_t>(bytes, at));
    const auto metric = get<std::uint32_t>(bytes, at);
    if (metric > static_cast<std::uint32_t>(Metric::Cosine)) throw std::runtime_error("PQ: unknown metric");
    ProductQuantizer pq(dim, m, static_cast<Metric>(metric));
    const std::size_t want = pq.centroids_.size() * sizeof(float);
    if (bytes.size() - at != want) throw std::runtime_error("PQ: wrong codebook size");
    std::memcpy(pq.centroids_.data(), bytes.data() + at, want);
    return pq;
}

PqIndex::PqIndex(const HnswIndex& index, ProductQuantizer pq, unsigned threads)
    : pq_(std::move(pq)),
      metric_(index.metric()),
      n_(index.size()),
      dim_(index.dim()),
      m0_(2 * index.params().M),
      M_(index.params().M),
      entry_(index.entry_point()),
      max_level_(index.max_level()) {
    if (pq_.dim() != dim_) throw std::invalid_argument("PQ index: dimension mismatch");
    if (pq_.metric() != metric_) throw std::invalid_argument("PQ index: metric mismatch");
    links0_.assign(n_ * (1 + std::size_t{m0_}), 0);
    upper_offset_.assign(n_ + 1, 0);
    for (std::uint32_t i = 0; i < n_; ++i) {
        const auto l0 = index.links(i, 0);
        std::uint32_t* row = links0_.data() + std::size_t{i} * (1 + m0_);
        row[0] = static_cast<std::uint32_t>(l0.size());
        std::copy(l0.begin(), l0.end(), row + 1);
        upper_offset_[i + 1] = upper_offset_[i] + static_cast<std::uint32_t>(index.level(i)) * (1 + M_);
    }
    upper_.assign(upper_offset_[n_], 0);
    for (std::uint32_t i = 0; i < n_; ++i) {
        for (int l = 1; l <= index.level(i); ++l) {
            const auto ll = index.links(i, l);
            std::uint32_t* row = upper_.data() + upper_offset_[i] + static_cast<std::size_t>(l - 1) * (1 + M_);
            row[0] = static_cast<std::uint32_t>(ll.size());
            std::copy(ll.begin(), ll.end(), row + 1);
        }
    }
    full_.resize(n_ * dim_);
    for (std::uint32_t i = 0; i < n_; ++i) {
        const auto v = index.vector(i);
        std::copy(v.begin(), v.end(), full_.begin() + static_cast<std::ptrdiff_t>(std::size_t{i} * dim_));
    }
    codes_ = pq_.encode(index, threads);
}

std::span<const std::uint32_t> PqIndex::links(std::uint32_t id, int level) const noexcept {
    const std::uint32_t* row = level == 0
                                   ? links0_.data() + std::size_t{id} * (1 + m0_)
                                   : upper_.data() + upper_offset_[id] + static_cast<std::size_t>(level - 1) * (1 + M_);
    return {row + 1, row[0]};
}

std::vector<Neighbor> PqIndex::search(std::span<const float> query, std::size_t k, std::size_t ef,
                                      std::size_t rerank, PqSearchStats* stats) const {
    if (query.size() != dim_) throw std::invalid_argument("PQ search: wrong dimension");
    if (n_ == 0 || k == 0) return {};
    ef = std::max(ef, k);
    const std::size_t m = pq_.m();

    std::vector<float> q(query.begin(), query.end());
    if (metric_ == Metric::Cosine) normalize(q.data(), q.size());
    thread_local std::vector<float> table;
    table.resize(m * ProductQuantizer::kCentroids);
    pq_.table(q.data(), table.data());
    std::size_t adc_count = 0;
    const auto adc = [&](std::uint32_t id) {
        ++adc_count;
        return pq_.adc(table.data(), codes_.data() + std::size_t{id} * m);
    };

    // Greedy descent on the upper levels, ties to the smaller id.
    std::uint32_t cur = entry_;
    float cur_d = adc(cur);
    for (int level = max_level_; level >= 1; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (const std::uint32_t nb : links(cur, level)) {
                const float d = adc(nb);
                if (d < cur_d || (d == cur_d && nb < cur)) {
                    cur_d = d;
                    cur = nb;
                    changed = true;
                }
            }
        }
    }

    // Beam search on level 0 with ADC distances.
    thread_local Visited visited;
    visited.reset(n_);
    using Item = std::pair<float, std::uint32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> candidates;  // nearest first
    std::priority_queue<Item> best;                                           // farthest first
    visited.test_and_set(cur);
    candidates.emplace(cur_d, cur);
    best.emplace(cur_d, cur);
    while (!candidates.empty()) {
        const auto [d, id] = candidates.top();
        if (best.size() >= ef && d > best.top().first) break;
        candidates.pop();
        for (const std::uint32_t nb : links(id, 0)) {
            if (visited.test_and_set(nb)) continue;
            const float nd = adc(nb);
            if (best.size() < ef || nd < best.top().first) {
                candidates.emplace(nd, nb);
                best.emplace(nd, nb);
                if (best.size() > ef) best.pop();
            }
        }
    }
    std::vector<Neighbor> found;
    found.reserve(best.size());
    while (!best.empty()) {
        found.push_back(Neighbor{best.top().first, best.top().second});
        best.pop();
    }
    std::sort(found.begin(), found.end());

    std::size_t exact_count = 0;
    if (rerank > 0) {
        found.resize(std::min(std::max(rerank, k), found.size()));
        for (auto& nb : found) {
            nb.distance = distance(metric_, q.data(), full_.data() + std::size_t{nb.id} * dim_, dim_);
            ++exact_count;
        }
        std::sort(found.begin(), found.end());
    }
    if (found.size() > k) found.resize(k);
    if (stats) {
        stats->adc += adc_count;
        stats->exact += exact_count;
    }
    return found;
}

std::size_t PqIndex::search_bytes() const noexcept {
    return links0_.size() * sizeof(std::uint32_t) + upper_.size() * sizeof(std::uint32_t) +
           upper_offset_.size() * sizeof(std::uint32_t) + codes_.size() +
           pq_.centroids().size() * sizeof(float);
}

}  // namespace lodestone
