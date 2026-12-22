#include "hnswlib_adapter.hpp"

#include <hnswlib/hnswlib.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace lodestone::bench {

struct HnswlibIndex::Impl {
    std::unique_ptr<hnswlib::SpaceInterface<float>> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index;
};

HnswlibIndex::HnswlibIndex(std::size_t dim, bool inner_product, std::size_t capacity, std::size_t m,
                           std::size_t ef_construction, std::uint64_t seed)
    : impl_(std::make_unique<Impl>()) {
    if (inner_product) {
        impl_->space = std::make_unique<hnswlib::InnerProductSpace>(dim);
    } else {
        impl_->space = std::make_unique<hnswlib::L2Space>(dim);
    }
    impl_->index = std::make_unique<hnswlib::HierarchicalNSW<float>>(
        impl_->space.get(), capacity, m, ef_construction, static_cast<std::size_t>(seed));
}

HnswlibIndex::~HnswlibIndex() = default;

void HnswlibIndex::add_all(const float* rows, std::size_t n, unsigned threads) {
    const std::size_t dim = *static_cast<const std::size_t*>(impl_->space->get_dist_func_param());
    if (threads <= 1) {
        for (std::size_t i = 0; i < n; ++i) impl_->index->addPoint(rows + i * dim, i);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (std::size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
                impl_->index->addPoint(rows + i * dim, i);
            }
        });
    }
    for (auto& th : pool) th.join();
}

void HnswlibIndex::set_ef(std::size_t ef) { impl_->index->setEf(ef); }

std::size_t HnswlibIndex::search(const float* query, std::size_t k, std::uint32_t* ids) const {
    auto result = impl_->index->searchKnn(query, k);
    // A max-heap: farthest first. Fill from the back so ids[0] is the closest.
    const std::size_t n = result.size();
    for (std::size_t i = n; i-- > 0;) {
        ids[i] = static_cast<std::uint32_t>(result.top().second);
        result.pop();
    }
    return n;
}

namespace {
// hnswlib asks its filter functor about labels; ours are the row ids.
class AllowFilter final : public hnswlib::BaseFilterFunctor {
public:
    explicit AllowFilter(const lodestone::AllowSet& allow) : allow_(allow) {}
    bool operator()(hnswlib::labeltype id) override { return allow_.test(static_cast<std::uint32_t>(id)); }

private:
    const lodestone::AllowSet& allow_;
};
}  // namespace

std::size_t HnswlibIndex::search_filtered(const float* query, std::size_t k, const lodestone::AllowSet& allow,
                                          std::uint32_t* ids) const {
    AllowFilter filter(allow);
    auto result = impl_->index->searchKnn(query, k, &filter);
    const std::size_t n = result.size();
    for (std::size_t i = n; i-- > 0;) {
        ids[i] = static_cast<std::uint32_t>(result.top().second);
        result.pop();
    }
    return n;
}

void HnswlibIndex::save(const std::filesystem::path& path) const { impl_->index->saveIndex(path.string()); }

void HnswlibIndex::load(const std::filesystem::path& path, std::size_t capacity) {
    impl_->index = std::make_unique<hnswlib::HierarchicalNSW<float>>(impl_->space.get(), path.string(), false,
                                                                     capacity);
}

const float* HnswlibIndex::vector(std::uint32_t id) const {
    const auto& h = *impl_->index;
    return reinterpret_cast<const float*>(h.getDataByInternalId(h.label_lookup_.at(id)));
}

std::uint64_t HnswlibIndex::touch() const {
    const auto& h = *impl_->index;
    const std::size_t bytes = h.cur_element_count * h.size_data_per_element_;
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < bytes; i += 1024) sum += static_cast<unsigned char>(h.data_level0_memory_[i]);
    return sum;
}

std::size_t HnswlibIndex::memory_bytes() const {
    const auto& h = *impl_->index;
    std::size_t bytes = h.max_elements_ * h.size_data_per_element_;
    const std::size_t n = h.cur_element_count;
    for (std::size_t i = 0; i < n; ++i) {
        bytes += static_cast<std::size_t>(std::max(0, h.element_levels_[i])) * h.size_links_per_element_;
    }
    return bytes;
}

}  // namespace lodestone::bench
