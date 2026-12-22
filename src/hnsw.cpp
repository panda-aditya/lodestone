#include "lodestone/hnsw.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#define LODESTONE_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#elif defined(__GNUC__) || defined(__clang__)
#define LODESTONE_PREFETCH(p) __builtin_prefetch(p)
#else
#define LODESTONE_PREFETCH(p) ((void)(p))
#endif

namespace lodestone {
namespace {

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
constexpr char kMagic[8] = {'L', 'D', 'S', 'T', 'H', 'N', 'S', 'W'};
constexpr std::size_t kHeaderBytes = 56;

// SplitMix64's output function. mix64(seed + n * kGolden) is the n-th output
// of a SplitMix64 generator seeded with `seed`.
constexpr std::uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
constexpr std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// A node's level, with P(level >= l) = M^-l as in the paper (mL = 1 / ln M).
// hnswlib computes floor(-ln(u) * mL); std::log may round its last bit
// differently between C libraries, which would change a level now and then and
// with it the whole graph. Counting how many times a uniform 64-bit draw falls
// below 2^64 / M, 2^64 / M^2, ... gives the same distribution with integer
// arithmetic only. The draw depends on (seed, id) alone, so a node's level
// does not depend on the order or the thread in which nodes are inserted.
int draw_level(std::uint64_t seed, std::uint32_t id, std::uint32_t m) noexcept {
    const std::uint64_t r = mix64(seed + kGolden * (std::uint64_t{id} + 1));
    int level = 0;
    std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() / m;
    while (r < limit) {
        ++level;
        limit /= m;
    }
    return level;
}

// Orders a std heap so that its front is the closest element (the heap
// functions build a max-heap with respect to the comparator).
struct CloserFirst {
    bool operator()(const Neighbor& a, const Neighbor& b) const noexcept { return b < a; }
};

// Which nodes a search has already seen. Instead of clearing the array before
// every search, each search takes a new mark and a node counts as visited when
// its tag equals the mark; the array is only cleared when the 16-bit mark wraps.
class VisitedList {
public:
    void begin(std::size_t n) {
        if (tags_.size() != n) {
            tags_.assign(n, 0);
            mark_ = 0;
        }
        if (++mark_ == 0) {
            std::fill(tags_.begin(), tags_.end(), std::uint16_t{0});
            mark_ = 1;
        }
    }
    // True if `id` was already visited; marks it visited either way.
    bool test_and_mark(std::uint32_t id) noexcept {
        if (tags_[id] == mark_) return true;
        tags_[id] = mark_;
        return false;
    }
    [[nodiscard]] const std::uint16_t* tag(std::uint32_t id) const noexcept { return tags_.data() + id; }

private:
    std::vector<std::uint16_t> tags_;
    std::uint16_t mark_ = 0;
};

class VisitedPool {
public:
    std::unique_ptr<VisitedList> take() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (free_.empty()) return std::make_unique<VisitedList>();
        auto list = std::move(free_.back());
        free_.pop_back();
        return list;
    }
    void give(std::unique_ptr<VisitedList> list) {
        const std::lock_guard<std::mutex> lock(mutex_);
        free_.push_back(std::move(list));
    }

private:
    std::mutex mutex_;
    std::vector<std::unique_ptr<VisitedList>> free_;
};

class VisitedLease {
public:
    VisitedLease(VisitedPool& pool, std::size_t n) : pool_(pool), list_(pool.take()) { list_->begin(n); }
    ~VisitedLease() { pool_.give(std::move(list_)); }
    VisitedLease(const VisitedLease&) = delete;
    VisitedLease& operator=(const VisitedLease&) = delete;
    VisitedList* operator->() const noexcept { return list_.get(); }

private:
    VisitedPool& pool_;
    std::unique_ptr<VisitedList> list_;
};

void put_u32(std::vector<std::byte>& out, std::uint32_t v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    out.insert(out.end(), p, p + 4);
}
void put_u64(std::vector<std::byte>& out, std::uint64_t v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    out.insert(out.end(), p, p + 8);
}
template <typename T>
T read_le(std::span<const std::byte> bytes, std::size_t offset) {
    T v;
    std::memcpy(&v, bytes.data() + offset, sizeof(T));
    return v;
}

std::uint64_t fnv1a(std::span<const std::byte> bytes) noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    for (const std::byte b : bytes) {
        h ^= static_cast<std::uint64_t>(b);
        h *= 0x100000001B3ULL;
    }
    return h;
}

[[noreturn]] void corrupt(const std::string& what) {
    throw std::runtime_error("not a valid Lodestone HNSW index: " + what);
}

// How a graph operation shares the graph with other threads.
enum class Mode : std::uint8_t {
    Single,  // nothing else touches the graph
    Locked,  // a parallel build: many writers, one lock per node
    Shared,  // one writer, any number of readers, no locks (see below)
};

// Shared mode. Links are 32-bit words read with acquire and written with
// release, which on x86 are ordinary loads and stores. A reader that overlaps a
// rewrite of a list may see some old and some new links. Both are safe to follow:
//   * a node is written in full (vector, level, links on every level) before the
//     first link to it is stored;
//   * a list's words are stored before its count, so a count never covers a slot
//     older than itself;
//   * a removed node's slot is reused only after every search that could have
//     seen a link to it has finished (Collection waits for them).
template <Mode Md>
std::uint32_t get_link(const std::uint32_t* p) noexcept {
    if constexpr (Md == Mode::Shared) {
        return std::atomic_ref<std::uint32_t>(*const_cast<std::uint32_t*>(p)).load(std::memory_order_acquire);
    } else {
        return *p;
    }
}
template <Mode Md>
void set_link(std::uint32_t* p, std::uint32_t v) noexcept {
    if constexpr (Md == Mode::Shared) {
        std::atomic_ref<std::uint32_t>(*p).store(v, std::memory_order_release);
    } else {
        *p = v;
    }
}

}  // namespace

struct HnswIndex::Impl {
    std::size_t dim;
    Metric metric;
    HnswParams params;
    std::size_t capacity;
    std::uint32_t m0;  // link capacity on level 0
    // Level 0 keeps, for each node, [link count][m0 link slots][vector] in one
    // block, so a search reads a node's links and then its neighbours' vectors
    // from a few contiguous cache lines, as in hnswlib.
    std::size_t links0_bytes;
    std::size_t stride;
    Kernels kernels;
    std::vector<std::byte> level0;
    std::vector<std::uint8_t> levels;
    // Levels 1 and up, for the few nodes that have them: level l at offset
    // (l - 1) * (1 + M), laid out as [count][M link slots].
    std::vector<std::vector<std::uint32_t>> upper;
    std::uint32_t count = 0;
    std::uint32_t entry = kNone;
    int max_level = -1;

    // Only for a parallel build: one lock per node's links, one for the entry point.
    std::mutex global;
    std::unique_ptr<std::mutex[]> locks;
    mutable VisitedPool visited;

    Impl(std::size_t dim_, Metric metric_, HnswParams params_, std::size_t capacity_)
        : dim(dim_),
          metric(metric_),
          params(params_),
          capacity(capacity_),
          m0(2 * params_.M),
          links0_bytes(sizeof(std::uint32_t) * (1 + std::size_t{2} * params_.M)),
          stride(links0_bytes + sizeof(float) * dim_),
          kernels(active_kernels()),
          level0(capacity_ * stride),
          levels(capacity_, 0),
          upper(capacity_) {
        if (dim == 0) throw std::invalid_argument("HNSW: dimension must be positive");
        if (params.M < 2) throw std::invalid_argument("HNSW: M must be at least 2");
        if (params.ef_construction == 0) throw std::invalid_argument("HNSW: ef_construction must be positive");
        if (capacity >= kNone) throw std::invalid_argument("HNSW: capacity must fit a 32-bit id");
    }

    [[nodiscard]] std::uint32_t* links_ptr(std::uint32_t id, int level) noexcept {
        if (level == 0) return reinterpret_cast<std::uint32_t*>(level0.data() + id * stride);
        return upper[id].data() + static_cast<std::size_t>(level - 1) * (1 + params.M);
    }
    [[nodiscard]] const std::uint32_t* links_ptr(std::uint32_t id, int level) const noexcept {
        return const_cast<Impl*>(this)->links_ptr(id, level);
    }
    [[nodiscard]] float* vec(std::uint32_t id) noexcept {
        return reinterpret_cast<float*>(level0.data() + id * stride + links0_bytes);
    }
    [[nodiscard]] const float* vec(std::uint32_t id) const noexcept {
        return reinterpret_cast<const float*>(level0.data() + id * stride + links0_bytes);
    }

    // Same values, to the bit, as lodestone::distance() and so as exact search.
    [[nodiscard]] float dist(const float* a, const float* b) const noexcept {
        switch (metric) {
            case Metric::L2: return kernels.l2_squared(a, b, dim);
            case Metric::InnerProduct: return -kernels.inner_product(a, b, dim);
            case Metric::Cosine: return 1.0f - kernels.inner_product(a, b, dim);
        }
        return 0.0f;
    }

    // Holds node `id`'s lock during a parallel build; does nothing otherwise.
    template <Mode Md>
    struct Guard {
        Guard(const Impl&, std::uint32_t) noexcept {}
    };

    // Copies a vector into slot `id` and draws its level. Links start empty.
    void store(std::uint32_t id, const float* v) {
        float* dst = vec(id);
        std::memcpy(dst, v, sizeof(float) * dim);
        if (metric == Metric::Cosine) normalize(dst, dim);
        const int level = draw_level(params.seed, id, params.M);
        levels[id] = static_cast<std::uint8_t>(level);
        if (level > 0) upper[id].assign(static_cast<std::size_t>(level) * (1 + params.M), 0);
    }

    template <Mode Md>
    void write_links(std::uint32_t id, int level, const std::vector<Neighbor>& to) noexcept {
        std::uint32_t* l = links_ptr(id, level);
        for (std::size_t j = 0; j < to.size(); ++j) set_link<Md>(l + 1 + j, to[j].id);
        // Unused slots are zeroed so the bytes depend only on the graph. Not in
        // Shared mode, where a reader holding the old, longer count would take
        // the zeros for links to node 0; serialize() zeroes its copy.
        if constexpr (Md != Mode::Shared) {
            const std::uint32_t cap = level == 0 ? m0 : params.M;
            std::fill(l + 1 + to.size(), l + 1 + cap, std::uint32_t{0});
        }
        set_link<Md>(l, static_cast<std::uint32_t>(to.size()));
    }

    // Moves `cur` to whichever neighbour on `level` is closer to q, until none is.
    template <Mode Md>
    void greedy(const float* q, std::uint32_t& cur, float& cur_d, int level) const {
        bool changed = true;
        while (changed) {
            changed = false;
            const Guard<Md> guard(*this, cur);
            const std::uint32_t* l = links_ptr(cur, level);
            const std::uint32_t n = get_link<Md>(l);
            for (std::uint32_t j = 1; j <= n; ++j) {
                const std::uint32_t id = get_link<Md>(l + j);
                const float d = dist(q, vec(id));
                if (d < cur_d) {
                    cur_d = d;
                    cur = id;
                    changed = true;
                }
            }
        }
    }

    // Best-first search of one level from `ep` keeping the ef closest nodes
    // found; returns them as a max-heap (farthest at the front).
    template <Mode Md>
    std::vector<Neighbor> search_layer(std::uint32_t ep, const float* q, std::size_t ef,
                                       int level) const {
        const VisitedLease seen(visited, capacity);
        std::vector<Neighbor> top;
        std::vector<Neighbor> candidates;
        top.reserve(ef + 1);
        candidates.reserve(ef + 1);

        const Neighbor first{dist(q, vec(ep)), ep};
        seen->test_and_mark(ep);
        top.push_back(first);
        candidates.push_back(first);
        float bound = first.distance;  // distance of the farthest node kept

        while (!candidates.empty()) {
            const Neighbor c = candidates.front();
            // Every remaining candidate is farther than everything kept: stop.
            if (c.distance > bound && top.size() >= ef) break;
            std::pop_heap(candidates.begin(), candidates.end(), CloserFirst{});
            candidates.pop_back();

            const Guard<Md> guard(*this, c.id);
            const std::uint32_t* l = links_ptr(c.id, level);
            const std::uint32_t n = get_link<Md>(l);
            if (n > 0) {
                const std::uint32_t first_id = get_link<Md>(l + 1);
                LODESTONE_PREFETCH(seen->tag(first_id));
                LODESTONE_PREFETCH(vec(first_id));
            }
            for (std::uint32_t j = 1; j <= n; ++j) {
                const std::uint32_t id = get_link<Md>(l + j);
                if (j < n) {  // fetch the next neighbour while this one is compared
                    const std::uint32_t ahead = get_link<Md>(l + j + 1);
                    LODESTONE_PREFETCH(seen->tag(ahead));
                    LODESTONE_PREFETCH(vec(ahead));
                }
                if (seen->test_and_mark(id)) continue;
                const float d = dist(q, vec(id));
                if (top.size() < ef || d < bound) {
                    const Neighbor nb{d, id};
                    candidates.push_back(nb);
                    std::push_heap(candidates.begin(), candidates.end(), CloserFirst{});
                    LODESTONE_PREFETCH(vec(candidates.front().id));
                    top.push_back(nb);
                    std::push_heap(top.begin(), top.end());
                    if (top.size() > ef) {
                        std::pop_heap(top.begin(), top.end());
                        top.pop_back();
                    }
                    bound = top.front().distance;
                }
            }
        }
        return top;
    }

    // The exact answer among the ids in `allow`: every passing vector is
    // compared, and a max-heap keeps the k closest by (distance, id), so the
    // result is the same as exact search over the passing subset.
    std::vector<Neighbor> exact_scan(const float* q, std::size_t k, const AllowSet& allow,
                                     FilterSearchStats& st) const {
        std::vector<Neighbor> top;
        top.reserve(k + 1);
        allow.for_each([&](std::uint32_t id) {
            const Neighbor nb{dist(q, vec(id)), id};
            ++st.distances;
            if (top.size() < k) {
                top.push_back(nb);
                std::push_heap(top.begin(), top.end());
            } else if (nb < top.front()) {
                std::pop_heap(top.begin(), top.end());
                top.back() = nb;
                std::push_heap(top.begin(), top.end());
            }
        });
        return top;
    }

    // Filtered best-first search of level 0 (docs/FILTERED_SEARCH.md 4.4),
    // in the manner of ACORN-1. Only nodes in `allow` have their distances
    // computed or enter the queues. Expanding a node takes its passing
    // neighbours; with expansion 2, while fewer than `mf` have been found, it
    // also looks through its failing neighbours to their passing neighbours, so
    // the search can cross regions where little passes. `ep` may fail the
    // filter: it then only serves as the first node to expand. If the search
    // ends with fewer than min(ef, passing) results, it restarts once from up
    // to ef passing ids drawn with the index's seed, so the result stays
    // deterministic.
    template <Mode Md>
    std::vector<Neighbor> search_filtered(std::uint32_t ep, float ep_d, const float* q, std::size_t ef,
                                          const AllowSet& allow, std::size_t mf, int expansion,
                                          FilterSearchStats& st) const {
        const VisitedLease seen(visited, capacity);
        std::vector<Neighbor> top;
        std::vector<Neighbor> candidates;
        top.reserve(ef + 1);
        candidates.reserve(ef + 1);
        std::vector<std::uint32_t> next;
        std::vector<std::uint32_t> failing;
        next.reserve(mf);
        failing.reserve(m0);
        float bound = std::numeric_limits<float>::infinity();

        auto push_candidate = [&](const Neighbor& nb) {
            candidates.push_back(nb);
            std::push_heap(candidates.begin(), candidates.end(), CloserFirst{});
        };
        // Scores a passing, newly seen node and keeps it if it is among the ef closest.
        auto offer = [&](std::uint32_t id) {
            const float d = dist(q, vec(id));
            ++st.distances;
            if (top.size() < ef || d < bound) {
                const Neighbor nb{d, id};
                push_candidate(nb);
                top.push_back(nb);
                std::push_heap(top.begin(), top.end());
                if (top.size() > ef) {
                    std::pop_heap(top.begin(), top.end());
                    top.pop_back();
                }
                bound = top.front().distance;
            }
        };
        // Records a passing neighbour; true once mf of them have been found.
        auto take = [&](std::uint32_t id, std::size_t& found) {
            ++found;
            if (!seen->test_and_mark(id)) next.push_back(id);
            return found >= mf;
        };

        seen->test_and_mark(ep);
        if (allow.test(ep)) {
            ++st.distances;  // ep_d was computed on the way down; count it once here
            const Neighbor nb{ep_d, ep};
            push_candidate(nb);
            top.push_back(nb);
            bound = ep_d;
        } else {
            push_candidate(Neighbor{ep_d, ep});
        }

        auto run = [&] {
            while (!candidates.empty()) {
                const Neighbor c = candidates.front();
                if (c.distance > bound && top.size() >= ef) break;
                std::pop_heap(candidates.begin(), candidates.end(), CloserFirst{});
                candidates.pop_back();
                ++st.expanded;

                next.clear();
                failing.clear();
                std::size_t found = 0;
                const std::uint32_t* l = links_ptr(c.id, 0);
                const std::uint32_t n = get_link<Md>(l);
                bool full = false;
                for (std::uint32_t j = 1; j <= n && !full; ++j) {
                    const std::uint32_t id = get_link<Md>(l + j);
                    if (allow.test(id)) {
                        full = take(id, found);
                    } else if (expansion >= 2) {
                        failing.push_back(id);
                    }
                }
                for (std::size_t f = 0; f < failing.size() && !full; ++f) {
                    const std::uint32_t* l2 = links_ptr(failing[f], 0);
                    const std::uint32_t n2 = get_link<Md>(l2);
                    for (std::uint32_t j = 1; j <= n2 && !full; ++j) {
                        const std::uint32_t id = get_link<Md>(l2 + j);
                        if (allow.test(id)) full = take(id, found);
                    }
                }
                for (std::size_t j = 0; j < next.size(); ++j) {
                    if (j + 1 < next.size()) LODESTONE_PREFETCH(vec(next[j + 1]));
                    offer(next[j]);
                }
            }
        };
        run();

        const std::size_t wanted = std::min(ef, allow.count());
        if (top.size() < wanted) {
            ++st.reseeds;
            // Expand again from everything kept so far, plus new seeds: each
            // is the first passing id at or after a position drawn from the
            // index's seed.
            candidates.clear();
            for (const Neighbor& nb : top) push_candidate(nb);
            std::size_t added = 0;
            for (std::uint64_t draw = 0; draw < 4 * ef && added < ef; ++draw) {
                const std::uint64_t r = mix64(params.seed + kGolden * (draw + 1) + 0x5EED);
                const std::size_t id = allow.next_from(static_cast<std::size_t>(r % allow.size()));
                if (id >= allow.size()) break;
                if (seen->test_and_mark(static_cast<std::uint32_t>(id))) continue;
                offer(static_cast<std::uint32_t>(id));
                ++added;
            }
            run();
        }
        return top;
    }

    // Filtered best-first search of level 0 that walks every node, as hnswlib
    // does with a filter callback (docs/FILTERED_SEARCH.md 4.7). Every
    // neighbour has its distance computed and may enter the candidate list, so
    // the search moves through failing nodes as easily as through passing
    // ones; only passing nodes enter the result. The stopping rule is
    // search_layer's, with the bound taken from the passing results: until ef
    // of them are found the search does not stop, which is why this plan is
    // only chosen where most nodes near the query pass.
    template <Mode Md>
    std::vector<Neighbor> search_navigate(std::uint32_t ep, float ep_d, const float* q, std::size_t ef,
                                          const AllowSet& allow, FilterSearchStats& st) const {
        const VisitedLease seen(visited, capacity);
        std::vector<Neighbor> top;
        std::vector<Neighbor> candidates;
        top.reserve(ef + 1);
        candidates.reserve(ef + 1);

        seen->test_and_mark(ep);
        ++st.distances;  // ep_d was computed on the way down; count it once here
        candidates.push_back(Neighbor{ep_d, ep});
        float bound = std::numeric_limits<float>::infinity();
        if (allow.test(ep)) {
            top.push_back(Neighbor{ep_d, ep});
            bound = ep_d;
        }

        while (!candidates.empty()) {
            const Neighbor c = candidates.front();
            if (c.distance > bound && top.size() >= ef) break;
            std::pop_heap(candidates.begin(), candidates.end(), CloserFirst{});
            candidates.pop_back();
            ++st.expanded;

            const std::uint32_t* l = links_ptr(c.id, 0);
            const std::uint32_t n = get_link<Md>(l);
            if (n > 0) {
                const std::uint32_t first_id = get_link<Md>(l + 1);
                LODESTONE_PREFETCH(seen->tag(first_id));
                LODESTONE_PREFETCH(vec(first_id));
            }
            for (std::uint32_t j = 1; j <= n; ++j) {
                const std::uint32_t id = get_link<Md>(l + j);
                if (j < n) {
                    const std::uint32_t ahead = get_link<Md>(l + j + 1);
                    LODESTONE_PREFETCH(seen->tag(ahead));
                    LODESTONE_PREFETCH(vec(ahead));
                }
                if (seen->test_and_mark(id)) continue;
                const float d = dist(q, vec(id));
                ++st.distances;
                if (top.size() < ef || d < bound) {
                    candidates.push_back(Neighbor{d, id});
                    std::push_heap(candidates.begin(), candidates.end(), CloserFirst{});
                    LODESTONE_PREFETCH(vec(candidates.front().id));
                    if (allow.test(id)) {
                        top.push_back(Neighbor{d, id});
                        std::push_heap(top.begin(), top.end());
                        if (top.size() > ef) {
                            std::pop_heap(top.begin(), top.end());
                            top.pop_back();
                        }
                        bound = top.front().distance;
                    }
                }
            }
        }
        return top;
    }

    // The planner's probe (docs/FILTERED_SEARCH.md 4.7): reads the level-0
    // links of `ep` and of its first `fanout` neighbours and counts how many
    // of those slots point at passing ids. No distances, no visited marks:
    // a few hundred bit tests on link lists that the search reads anyway.
    template <Mode Md>
    [[nodiscard]] FilterProbe probe_at(std::uint32_t ep, const AllowSet& allow, std::size_t fanout) const {
        FilterProbe p;
        const std::uint32_t* l = links_ptr(ep, 0);
        const std::uint32_t n = get_link<Md>(l);
        for (std::uint32_t j = 1; j <= n; ++j) p.passing += allow.test(get_link<Md>(l + j)) ? 1U : 0U;
        p.seen += n;
        for (std::uint32_t j = 1; j <= n && j <= fanout; ++j) {
            const std::uint32_t* l2 = links_ptr(get_link<Md>(l + j), 0);
            const std::uint32_t n2 = get_link<Md>(l2);
            for (std::uint32_t i = 1; i <= n2; ++i) p.passing += allow.test(get_link<Md>(l2 + i)) ? 1U : 0U;
            p.seen += n2;
        }
        return p;
    }

    // The paper's neighbour-selection heuristic (hnswlib's
    // getNeighborsByHeuristic2). `sorted` is ordered closest first. A candidate
    // is kept only if it is closer to the base point than to every candidate
    // already kept, which spreads links across directions instead of spending
    // them all on one tight cluster. Fewer than m candidates are all kept.
    [[nodiscard]] std::vector<Neighbor> select(const std::vector<Neighbor>& sorted,
                                               std::size_t m) const {
        if (sorted.size() < m) return sorted;
        std::vector<Neighbor> kept;
        kept.reserve(m);
        for (const Neighbor& c : sorted) {
            if (kept.size() >= m) break;
            bool good = true;
            for (const Neighbor& s : kept) {
                if (dist(vec(s.id), vec(c.id)) < c.distance) {
                    good = false;
                    break;
                }
            }
            if (good) kept.push_back(c);
        }
        return kept;
    }

    // Links node `id` on `level` to the selected candidates and each of them
    // back to it; a neighbour whose list is full re-selects among its old links
    // plus the new node. Returns the closest selected node, where the search on
    // the next level down starts.
    template <Mode Md>
    std::uint32_t connect(std::uint32_t id, const std::vector<Neighbor>& sorted, int level) {
        const std::vector<Neighbor> selected = select(sorted, params.M);
        const std::uint32_t cap = level == 0 ? m0 : params.M;
        {
            const Guard<Md> guard(*this, id);
            std::uint32_t* own = links_ptr(id, level);
            if (own[0] == 0) {
                write_links<Md>(id, level, selected);
            } else {
                // Parallel build only. Another thread's search reached this
                // node from the level above before this insert got here, chose
                // it as a neighbour and already added its link back to this
                // list. Writing `selected` over the list would drop that link
                // and leave the graph one-way there, so merge instead, pruning
                // with the heuristic if the list overflows, exactly as when a
                // link arrives at a full list later. (hnswlib holds the node's
                // lock for its whole insert to the same end, which needs two
                // node locks at once; this keeps to one.)
                std::vector<Neighbor> pool = selected;
                for (std::uint32_t j = 1; j <= own[0]; ++j) {
                    const std::uint32_t other = own[j];
                    const bool known = std::any_of(selected.begin(), selected.end(),
                                                   [other](const Neighbor& s) { return s.id == other; });
                    if (!known) pool.push_back({dist(vec(id), vec(other)), other});
                }
                if (pool.size() > cap) {
                    std::sort(pool.begin(), pool.end());
                    pool = select(pool, cap);
                }
                write_links<Md>(id, level, pool);
            }
        }
        link_back<Md>(id, selected, level);
        return selected.front().id;
    }

    // Adds a link to `id` to each node in `selected`; a full list re-selects.
    template <Mode Md>
    void link_back(std::uint32_t id, const std::vector<Neighbor>& selected, int level) {
        const std::uint32_t cap = level == 0 ? m0 : params.M;
        for (const Neighbor& s : selected) {
            const Guard<Md> guard(*this, s.id);
            std::uint32_t* l = links_ptr(s.id, level);
            if (l[0] < cap) {
                set_link<Md>(l + 1 + l[0], id);
                set_link<Md>(l, l[0] + 1);
                continue;
            }
            std::vector<Neighbor> pool;
            pool.reserve(cap + 1);
            pool.push_back({dist(vec(id), vec(s.id)), id});
            for (std::uint32_t j = 1; j <= l[0]; ++j) pool.push_back({dist(vec(l[j]), vec(s.id)), l[j]});
            std::sort(pool.begin(), pool.end());
            write_links<Md>(s.id, level, select(pool, cap));
        }
    }

    template <Mode Md>
    void insert(std::uint32_t id) {
        const int level = levels[id];
        std::unique_lock<std::mutex> top_lock(global, std::defer_lock);
        if constexpr (Md == Mode::Locked) top_lock.lock();
        const int top_level = max_level;
        const std::uint32_t ep = entry;
        // A node that becomes the new top keeps the lock for its whole insert,
        // as in hnswlib, so two nodes cannot both become the entry point.
        if constexpr (Md == Mode::Locked) {
            if (level <= top_level) top_lock.unlock();
        }
        if (ep == kNone) {
            entry = id;
            max_level = level;
            return;
        }
        const float* q = vec(id);
        std::uint32_t cur = ep;
        float cur_d = dist(q, vec(cur));
        for (int lc = top_level; lc > level; --lc) greedy<Md>(q, cur, cur_d, lc);
        for (int lc = std::min(level, top_level); lc >= 0; --lc) {
            std::vector<Neighbor> found = search_layer<Md>(cur, q, params.ef_construction, lc);
            std::sort(found.begin(), found.end());
            cur = connect<Md>(id, found, lc);
        }
        if (level > top_level) {
            entry = id;
            max_level = level;
        }
    }

    // Shared mode's insert. It builds the graph insert<Mode::Single> would, in
    // an order that is safe to watch: the new node gets its links on every level
    // first, then the links to it are added from level 0 up, so a search that
    // reaches it can always go on from it.
    void insert_shared(std::uint32_t id) {
        const int level = levels[id];
        const std::uint32_t ep = entry;
        if (ep == kNone) {
            max_level = level;
            set_link<Mode::Shared>(&entry, id);
            return;
        }
        const int top_level = levels[ep];
        const float* q = vec(id);
        std::uint32_t cur = ep;
        float cur_d = dist(q, vec(cur));
        for (int lc = top_level; lc > level; --lc) greedy<Mode::Shared>(q, cur, cur_d, lc);
        const int from = std::min(level, top_level);
        std::vector<std::vector<Neighbor>> chosen(static_cast<std::size_t>(from) + 1);
        for (int lc = from; lc >= 0; --lc) {
            std::vector<Neighbor> found = search_layer<Mode::Shared>(cur, q, params.ef_construction, lc);
            std::sort(found.begin(), found.end());
            auto& own = chosen[static_cast<std::size_t>(lc)];
            own = select(found, params.M);
            write_links<Mode::Shared>(id, lc, own);
            cur = own.front().id;
        }
        for (int lc = 0; lc <= from; ++lc) link_back<Mode::Shared>(id, chosen[static_cast<std::size_t>(lc)], lc);
        if (level > top_level) {
            max_level = level;
            set_link<Mode::Shared>(&entry, id);
        }
    }

    // Replaces a live node's links to dead nodes. The candidates are its live
    // neighbours and the live nodes reached by walking on through the dead ones,
    // and the usual heuristic picks among them (as FreshDiskANN's delete
    // consolidation does, which looks one dead node deep).
    void bypass(std::uint32_t u, int level, const AllowSet& dead) {
        const std::uint32_t* l = links_ptr(u, level);
        std::vector<std::uint32_t> through;
        std::vector<Neighbor> pool;
        std::vector<std::uint32_t> met{u};
        const auto meet = [&](std::uint32_t id) {
            if (std::find(met.begin(), met.end(), id) != met.end()) return;
            met.push_back(id);
            if (dead.test(id)) {
                through.push_back(id);
            } else {
                pool.push_back({dist(vec(u), vec(id)), id});
            }
        };
        for (std::uint32_t j = 1; j <= l[0]; ++j) meet(l[j]);
        if (through.empty()) return;
        const std::size_t enough = std::max<std::size_t>(params.ef_construction, m0);
        for (std::size_t i = 0; i < through.size() && pool.size() < enough; ++i) {
            const std::uint32_t* l2 = links_ptr(through[i], level);
            for (std::uint32_t j = 1; j <= l2[0]; ++j) meet(l2[j]);
        }
        std::sort(pool.begin(), pool.end());
        write_links<Mode::Shared>(u, level, select(pool, level == 0 ? m0 : params.M));
    }

    // Links a node that lost all links in one direction as an insert would.
    void reattach(std::uint32_t u, int level) {
        const float* q = vec(u);
        std::uint32_t cur = entry;
        float cur_d = dist(q, vec(cur));
        for (int lc = levels[entry]; lc > level; --lc) greedy<Mode::Shared>(q, cur, cur_d, lc);
        std::vector<Neighbor> found = search_layer<Mode::Shared>(cur, q, params.ef_construction, level);
        std::erase_if(found, [u](const Neighbor& n) { return n.id == u; });
        if (found.empty()) return;
        std::sort(found.begin(), found.end());
        const std::vector<Neighbor> chosen = select(found, params.M);
        std::vector<Neighbor> own = chosen;
        const std::uint32_t* l = links_ptr(u, level);
        for (std::uint32_t j = 1; j <= l[0]; ++j) {
            const std::uint32_t id = l[j];
            if (std::none_of(chosen.begin(), chosen.end(), [id](const Neighbor& n) { return n.id == id; })) {
                own.push_back({dist(q, vec(id)), id});
            }
        }
        std::sort(own.begin(), own.end());
        const std::uint32_t cap = level == 0 ? m0 : params.M;
        write_links<Mode::Shared>(u, level, own.size() > cap ? select(own, cap) : own);
        std::vector<Neighbor> back;
        for (const Neighbor& n : chosen) {
            const std::uint32_t* theirs = links_ptr(n.id, level);
            if (std::find(theirs + 1, theirs + 1 + theirs[0], u) == theirs + 1 + theirs[0]) back.push_back(n);
        }
        link_back<Mode::Shared>(u, back, level);
    }

    void repair(const AllowSet& live, const AllowSet& dead) {
        if (entry != kNone && dead.test(entry)) {
            // The highest live node, lowest id first, so a replay picks the same.
            std::uint32_t best = kNone;
            live.for_each([&](std::uint32_t id) {
                if (best == kNone || levels[id] > levels[best]) best = id;
            });
            max_level = best == kNone ? -1 : levels[best];
            set_link<Mode::Shared>(&entry, best);
        }
        live.for_each([&](std::uint32_t u) {
            for (int lc = 0; lc <= levels[u]; ++lc) bypass(u, lc, dead);
        });
        for (int lc = max_level; lc >= 0; --lc) {
            std::vector<std::uint8_t> reached(count, 0);
            live.for_each([&](std::uint32_t u) {
                if (levels[u] < lc) return;
                const std::uint32_t* l = links_ptr(u, lc);
                for (std::uint32_t j = 1; j <= l[0]; ++j) reached[l[j]] = 1;
            });
            live.for_each([&](std::uint32_t u) {
                if (levels[u] < lc || u == entry) return;
                if (reached[u] == 0 || links_ptr(u, lc)[0] == 0) reattach(u, lc);
            });
        }
    }

    // One filtered search, `q` already normalised where the metric asks for it.
    // Steps 1 to 4 of the rule in FilterSearchParams. The descent to level 0 is
    // done at most once: the probe and the graph plans start from the same node.
    template <Mode Md>
    std::vector<Neighbor> run_filtered(const float* q, std::size_t k, std::size_t ef, const AllowSet& allow,
                                       const FilterSearchParams& p, FilterSearchStats& st) const {
        const std::uint32_t ep = get_link<Md>(&entry);
        if (ep == kNone) return {};
        FilterPlan plan = p.force;
        if (plan == FilterPlan::Auto && st.passing <= p.exact_threshold) plan = FilterPlan::Exact;
        std::uint32_t cur = ep;
        float cur_d = 0.0f;
        bool descended = false;
        const auto descend = [&] {
            cur_d = dist(q, vec(cur));
            // The entry node's own level is the graph's top level.
            for (int lc = levels[ep]; lc > 0; --lc) greedy<Md>(q, cur, cur_d, lc);
            descended = true;
        };
        if (plan == FilterPlan::Auto) {
            const bool probe_on = p.probe_limit > 0.0 || p.navigate_rate <= 1.0;
            plan = FilterPlan::Traverse;
            if (probe_on) {
                descend();
                st.probed = true;
                st.probe = probe_at<Md>(cur, allow, kProbeFanout);
                const double rate = st.probe.rate();
                if (static_cast<double>(st.passing) * rate <= p.probe_limit) {
                    plan = FilterPlan::Exact;
                } else if (rate >= p.navigate_rate) {
                    plan = FilterPlan::Navigate;
                }
            }
        }
        st.plan = plan;

        std::vector<Neighbor> found;
        if (plan == FilterPlan::Exact) {
            st.exact = true;
            found = exact_scan(q, k, allow, st);
        } else {
            if (!descended) descend();
            if (plan == FilterPlan::Navigate) {
                found = search_navigate<Md>(cur, cur_d, q, std::max(ef, k), allow, st);
            } else {
                const std::size_t mf = p.max_neighbors != 0 ? p.max_neighbors : std::size_t{m0};
                found = search_filtered<Md>(cur, cur_d, q, std::max(ef, k), allow, mf, p.expansion, st);
            }
        }
        std::sort(found.begin(), found.end());
        if (found.size() > k) found.resize(k);
        return found;
    }

    template <Mode Md>
    std::vector<Neighbor> filtered(std::span<const float> query, std::size_t k, std::size_t ef,
                                   const AllowSet& allow, const FilterSearchParams& p,
                                   FilterSearchStats* stats) const {
        if (query.size() != dim) throw std::invalid_argument("HNSW search: wrong dimension");
        if (p.expansion != 1 && p.expansion != 2) throw std::invalid_argument("HNSW search: expansion must be 1 or 2");
        FilterSearchStats local;
        FilterSearchStats& st = stats != nullptr ? *stats : local;
        st = FilterSearchStats{};
        st.passing = allow.count();
        if (k == 0 || st.passing == 0) return {};
        std::vector<float> unit;
        const float* q = query.data();
        if (metric == Metric::Cosine) {
            unit.assign(query.begin(), query.end());
            normalize(unit.data(), dim);
            q = unit.data();
        }
        return run_filtered<Md>(q, k, ef, allow, p, st);
    }
};

template <>
struct HnswIndex::Impl::Guard<Mode::Locked> {
    Guard(const Impl& impl, std::uint32_t id) : lock(impl.locks[id]) {}
    std::lock_guard<std::mutex> lock;
};

HnswIndex::HnswIndex(std::size_t dim, Metric metric, HnswParams params, std::size_t capacity)
    : impl_(std::make_unique<Impl>(dim, metric, params, capacity)) {}
HnswIndex::HnswIndex(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
HnswIndex::~HnswIndex() = default;
HnswIndex::HnswIndex(HnswIndex&&) noexcept = default;
HnswIndex& HnswIndex::operator=(HnswIndex&&) noexcept = default;

std::uint32_t HnswIndex::add(std::span<const float> vector) {
    Impl& d = *impl_;
    if (vector.size() != d.dim) throw std::invalid_argument("HNSW add: wrong dimension");
    if (d.count >= d.capacity) throw std::length_error("HNSW add: index is full");
    const std::uint32_t id = d.count;
    d.store(id, vector.data());
    ++d.count;
    d.insert<Mode::Single>(id);
    return id;
}

void HnswIndex::add_all(const Matrix<float>& vectors, unsigned threads) {
    Impl& d = *impl_;
    if (vectors.rows == 0) return;
    if (vectors.cols != d.dim) throw std::invalid_argument("HNSW add_all: wrong dimension");
    if (vectors.rows > d.capacity - d.count) throw std::length_error("HNSW add_all: not enough capacity");
    const std::uint32_t first = d.count;
    const auto n = static_cast<std::uint32_t>(vectors.rows);
    // Every vector and level is written before any insert starts, so during a
    // parallel build the only shared state that changes is links (under the
    // node locks) and the entry point (under the global lock).
    for (std::uint32_t i = 0; i < n; ++i) d.store(first + i, vectors.row(i).data());
    d.count = first + n;

    if (threads == 0) threads = std::max(1U, std::thread::hardware_concurrency());
    threads = std::min<unsigned>(threads, n);
    if (threads <= 1) {
        for (std::uint32_t i = 0; i < n; ++i) d.insert<Mode::Single>(first + i);
        return;
    }

    d.locks = std::make_unique<std::mutex[]>(d.capacity);
    std::atomic<std::uint32_t> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    {
        std::vector<std::jthread> pool;
        pool.reserve(threads);
        for (unsigned t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                try {
                    for (std::uint32_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
                        d.insert<Mode::Locked>(first + i);
                    }
                } catch (...) {
                    const std::lock_guard<std::mutex> lock(failure_mutex);
                    if (!failure) failure = std::current_exception();
                    next.store(n);
                }
            });
        }
    }
    d.locks.reset();
    if (failure) std::rethrow_exception(failure);
}

std::vector<Neighbor> HnswIndex::search(std::span<const float> query, std::size_t k,
                                        std::size_t ef) const {
    const Impl& d = *impl_;
    if (query.size() != d.dim) throw std::invalid_argument("HNSW search: wrong dimension");
    if (d.count == 0 || k == 0) return {};
    const float* q = query.data();
    std::vector<float> unit;
    if (d.metric == Metric::Cosine) {
        unit.assign(query.begin(), query.end());
        normalize(unit.data(), d.dim);
        q = unit.data();
    }
    std::uint32_t cur = d.entry;
    float cur_d = d.dist(q, d.vec(cur));
    for (int lc = d.max_level; lc > 0; --lc) d.greedy<Mode::Single>(q, cur, cur_d, lc);
    std::vector<Neighbor> found = d.search_layer<Mode::Single>(cur, q, std::max(ef, k), 0);
    std::sort(found.begin(), found.end());
    if (found.size() > k) found.resize(k);
    return found;
}

std::vector<Neighbor> HnswIndex::search(std::span<const float> query, std::size_t k, std::size_t ef,
                                        const AllowSet& allow, const FilterSearchParams& params,
                                        FilterSearchStats* stats) const {
    if (allow.size() != impl_->count) throw std::invalid_argument("HNSW search: allow set size differs from the index size");
    return impl_->filtered<Mode::Single>(query, k, ef, allow, params, stats);
}

std::uint32_t HnswIndex::add_shared(std::span<const float> vector) {
    Impl& d = *impl_;
    if (vector.size() != d.dim) throw std::invalid_argument("HNSW add: wrong dimension");
    if (d.count >= d.capacity) throw std::length_error("HNSW add: index is full");
    const std::uint32_t id = d.count;
    d.store(id, vector.data());
    ++d.count;
    d.insert_shared(id);
    return id;
}

void HnswIndex::reuse_shared(std::uint32_t id, std::span<const float> vector) {
    Impl& d = *impl_;
    if (vector.size() != d.dim) throw std::invalid_argument("HNSW add: wrong dimension");
    if (id >= d.count) throw std::out_of_range("HNSW: no such node");
    d.store(id, vector.data());
    d.insert_shared(id);
}

void HnswIndex::repair_shared(const AllowSet& live, const AllowSet& dead) {
    if (live.size() != impl_->capacity || dead.size() != impl_->capacity) {
        throw std::invalid_argument("HNSW repair: sets must cover the index's capacity");
    }
    impl_->repair(live, dead);
}

void HnswIndex::release(std::uint32_t id) {
    Impl& d = *impl_;
    if (id >= d.count) throw std::out_of_range("HNSW: no such node");
    for (int lc = 0; lc <= d.levels[id]; ++lc) set_link<Mode::Shared>(d.links_ptr(id, lc), 0);
}

std::vector<float> HnswIndex::vector_shared(std::uint32_t id) const {
    // Bounded by the capacity: the count belongs to the writer.
    if (id >= impl_->capacity) throw std::out_of_range("HNSW: no such node");
    const float* v = impl_->vec(id);
    return {v, v + impl_->dim};
}

std::vector<Neighbor> HnswIndex::search_shared(std::span<const float> query, std::size_t k, std::size_t ef,
                                               const AllowSet& allow, const FilterSearchParams& params,
                                               FilterSearchStats* stats) const {
    if (allow.size() != impl_->capacity) {
        throw std::invalid_argument("HNSW search: allow set must cover the index's capacity");
    }
    return impl_->filtered<Mode::Shared>(query, k, ef, allow, params, stats);
}

FilterProbe HnswIndex::probe(std::span<const float> query, const AllowSet& allow) const {
    const Impl& d = *impl_;
    if (query.size() != d.dim) throw std::invalid_argument("HNSW probe: wrong dimension");
    if (allow.size() != d.count) throw std::invalid_argument("HNSW probe: allow set size differs from the index size");
    if (d.count == 0) return {};
    const float* q = query.data();
    std::vector<float> unit;
    if (d.metric == Metric::Cosine) {
        unit.assign(query.begin(), query.end());
        normalize(unit.data(), d.dim);
        q = unit.data();
    }
    std::uint32_t cur = d.entry;
    float cur_d = d.dist(q, d.vec(cur));
    for (int lc = d.max_level; lc > 0; --lc) d.greedy<Mode::Single>(q, cur, cur_d, lc);
    return d.probe_at<Mode::Single>(cur, allow, kProbeFanout);
}

std::vector<Neighbor> HnswIndex::search(std::span<const float> query, std::size_t k, std::size_t ef,
                                        const Filter& filter, const FilterIndex& attributes,
                                        const FilterSearchParams& params, FilterSearchStats* stats) const {
    if (attributes.size() != impl_->count) {
        throw std::invalid_argument("HNSW search: the filter index describes a different number of vectors");
    }
    return search(query, k, ef, attributes.allow(filter), params, stats);
}

// Format version 1, all little-endian (D-038):
//   header (56 bytes): magic "LDSTHNSW", u32 version, u32 dim, u32 metric,
//     u32 M, u32 M0, u32 ef_construction, u64 seed, u64 count, u32 entry point,
//     i32 max level
//   level 0: count blocks of [u32 link count][M0 x u32 links][dim x f32 vector]
//   levels: count x u8
//   upper levels: for each node with level L > 0, L x [u32 count][M x u32 links]
//   u64 FNV-1a hash of every byte before it
std::vector<std::byte> HnswIndex::serialize() const {
    const Impl& d = *impl_;
    std::size_t upper_words = 0;
    for (std::uint32_t i = 0; i < d.count; ++i) upper_words += d.upper[i].size();
    std::vector<std::byte> out;
    out.reserve(kHeaderBytes + d.count * d.stride + d.count + 4 * upper_words + 8);
    out.insert(out.end(), reinterpret_cast<const std::byte*>(kMagic),
               reinterpret_cast<const std::byte*>(kMagic) + 8);
    put_u32(out, kHnswFormatVersion);
    put_u32(out, static_cast<std::uint32_t>(d.dim));
    put_u32(out, static_cast<std::uint32_t>(d.metric));
    put_u32(out, d.params.M);
    put_u32(out, d.m0);
    put_u32(out, d.params.ef_construction);
    put_u64(out, d.params.seed);
    put_u64(out, d.count);
    put_u32(out, d.entry);
    put_u32(out, static_cast<std::uint32_t>(d.max_level));
    // A list changed in Shared mode leaves old links in its unused slots; the
    // file has zeros there, so that its bytes depend only on the graph.
    const auto zero_unused = [&out](std::size_t list, std::uint32_t cap) {
        const auto n = read_le<std::uint32_t>(out, list);
        std::memset(out.data() + list + 4 * (std::size_t{1} + n), 0, 4 * std::size_t{cap - n});
    };
    out.insert(out.end(), d.level0.begin(), d.level0.begin() + static_cast<std::ptrdiff_t>(d.count * d.stride));
    for (std::uint32_t i = 0; i < d.count; ++i) zero_unused(kHeaderBytes + i * d.stride, d.m0);
    const auto* lv = reinterpret_cast<const std::byte*>(d.levels.data());
    out.insert(out.end(), lv, lv + d.count);
    for (std::uint32_t i = 0; i < d.count; ++i) {
        const auto* p = reinterpret_cast<const std::byte*>(d.upper[i].data());
        const std::size_t at = out.size();
        out.insert(out.end(), p, p + 4 * d.upper[i].size());
        for (std::size_t w = 0; w < d.upper[i].size(); w += 1 + d.params.M) zero_unused(at + 4 * w, d.params.M);
    }
    put_u64(out, fnv1a(out));
    return out;
}

HnswIndex HnswIndex::deserialize(std::span<const std::byte> bytes, std::size_t capacity) {
    if (bytes.size() < kHeaderBytes + 8) corrupt("too short");
    if (std::memcmp(bytes.data(), kMagic, 8) != 0) corrupt("wrong magic");
    const auto version = read_le<std::uint32_t>(bytes, 8);
    if (version != kHnswFormatVersion) {
        corrupt("format version " + std::to_string(version) + ", this build reads " +
                std::to_string(kHnswFormatVersion));
    }
    const std::span<const std::byte> body = bytes.first(bytes.size() - 8);
    if (fnv1a(body) != read_le<std::uint64_t>(bytes, bytes.size() - 8)) corrupt("checksum mismatch");

    const auto dim = read_le<std::uint32_t>(bytes, 12);
    const auto metric = read_le<std::uint32_t>(bytes, 16);
    HnswParams params;
    params.M = read_le<std::uint32_t>(bytes, 20);
    const auto m0 = read_le<std::uint32_t>(bytes, 24);
    params.ef_construction = read_le<std::uint32_t>(bytes, 28);
    params.seed = read_le<std::uint64_t>(bytes, 32);
    const auto count = read_le<std::uint64_t>(bytes, 40);
    const auto entry = read_le<std::uint32_t>(bytes, 48);
    const auto max_level = static_cast<int>(read_le<std::uint32_t>(bytes, 52));
    if (metric > static_cast<std::uint32_t>(Metric::Cosine)) corrupt("unknown metric");
    if (params.M < 2 || m0 != 2 * params.M) corrupt("bad M");
    if (dim == 0 || params.ef_construction == 0 || count >= kNone) corrupt("bad sizes");

    auto impl = std::make_unique<Impl>(dim, static_cast<Metric>(metric), params,
                                       std::max(static_cast<std::size_t>(count), capacity));
    Impl& d = *impl;
    const auto n = static_cast<std::size_t>(count);
    const std::size_t level0_bytes = n * d.stride;
    std::size_t at = kHeaderBytes;
    if (body.size() < at + level0_bytes + n) corrupt("truncated");
    if (n > 0) {  // memcpy with a null pointer is undefined even for 0 bytes
        std::memcpy(d.level0.data(), body.data() + at, level0_bytes);
        std::memcpy(d.levels.data(), body.data() + at + level0_bytes, n);
    }
    at += level0_bytes + n;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::size_t words = std::size_t{d.levels[i]} * (1 + params.M);
        if (body.size() < at + 4 * words) corrupt("truncated");
        d.upper[i].resize(words);
        if (words > 0) std::memcpy(d.upper[i].data(), body.data() + at, 4 * words);
        at += 4 * words;
    }
    if (at != body.size()) corrupt("trailing bytes");

    // Check every link before trusting it, so a damaged file fails here
    // instead of sending a search out of bounds.
    d.count = static_cast<std::uint32_t>(count);
    bool any_links = false;
    for (std::uint32_t i = 0; i < d.count; ++i) {
        for (int lc = 0; lc <= d.levels[i]; ++lc) {
            const std::uint32_t* l = d.links_ptr(i, lc);
            if (l[0] > (lc == 0 ? d.m0 : params.M)) corrupt("too many links");
            for (std::uint32_t j = 1; j <= l[0]; ++j) {
                if (l[j] >= d.count) corrupt("link out of range");
                if (d.levels[l[j]] < lc) corrupt("link to a node that is not on that level");
            }
            // A freed slot may have a higher level than the graph, but no links.
            if (l[0] > 0 && lc > max_level) corrupt("max level does not match the nodes");
            any_links = any_links || l[0] > 0;
        }
    }
    if (entry == kNone) {  // empty, or every node was removed
        if (max_level != -1 || any_links) corrupt("bad entry point");
    } else if (entry >= d.count || d.levels[entry] != max_level) {
        corrupt("bad entry point");
    }
    d.entry = entry;
    d.max_level = max_level;
    return HnswIndex(std::move(impl));
}

void HnswIndex::save(const std::filesystem::path& path) const {
    const std::vector<std::byte> bytes = serialize();
    std::filesystem::path part = path;
    part += ".part";
    {
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write " + part.string());
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) throw std::runtime_error("write failed: " + part.string());
    }
    std::filesystem::rename(part, path);
}

HnswIndex HnswIndex::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    const auto size = static_cast<std::size_t>(std::filesystem::file_size(path));
    std::vector<std::byte> bytes(size);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("read failed: " + path.string());
    return deserialize(bytes);
}

std::size_t HnswIndex::size() const noexcept { return impl_->count; }
std::size_t HnswIndex::capacity() const noexcept { return impl_->capacity; }
std::size_t HnswIndex::dim() const noexcept { return impl_->dim; }
Metric HnswIndex::metric() const noexcept { return impl_->metric; }
const HnswParams& HnswIndex::params() const noexcept { return impl_->params; }
int HnswIndex::max_level() const noexcept { return impl_->max_level; }
std::uint32_t HnswIndex::entry_point() const noexcept { return impl_->entry; }

int HnswIndex::level(std::uint32_t id) const {
    if (id >= impl_->count) throw std::out_of_range("HNSW: no such node");
    return impl_->levels[id];
}

std::span<const std::uint32_t> HnswIndex::links(std::uint32_t id, int level) const {
    if (id >= impl_->count || level < 0 || level > impl_->levels[id]) {
        throw std::out_of_range("HNSW: no such node or level");
    }
    const std::uint32_t* l = impl_->links_ptr(id, level);
    return {l + 1, l[0]};
}

std::span<const float> HnswIndex::vector(std::uint32_t id) const {
    if (id >= impl_->count) throw std::out_of_range("HNSW: no such node");
    return {impl_->vec(id), impl_->dim};
}

std::size_t HnswIndex::memory_bytes() const noexcept {
    const Impl& d = *impl_;
    std::size_t bytes = d.level0.size() + d.levels.size();
    for (const auto& u : d.upper) bytes += sizeof(std::uint32_t) * u.size();
    return bytes;
}

}  // namespace lodestone
